//! Standalone `DeepSeek-V4.1-Flash-1214-DSpine2-b8` safetensors weight loader on Metal.
//! Loads all 2,456 tensors from a standalone checkpoint directory (`TF_DSV41_DSPINE2_DIR`) alongside
//! BOTH Native 5.35 bpw (`release_fp8`) AND EXL3 2.5 bpw mcg (`exl3`) target models, without
//! modifying target weights and bypassing `admission.checkDrafts`'s EXL3 draft refusal.

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const dspark_head = @import("dspark_head.zig");
const pipelines = @import("pipelines.zig");
const glue = @import("glue.zig");
const dp = @import("dspine2_pipelines.zig");
const environment = @import("sys").environment;

const Config = host.config.Config;
const DSpine2Config = host.dspine2_config.DSpine2Config;
const Pack = host.pack.Pack;
const Info = host.pack.Info;
const Ref = weights.Ref;
const Allocator = std.mem.Allocator;

pub const max_aux = 8;
pub const max_hops = 4;
pub const max_block_minus_1 = 15;
pub const quantizeFp8Block = dspark_head.quantize;

pub const SwaStageWeights = struct {
    in_norm: Ref, // F32 [H]
    wkv: Ref, // BF16 [D, H]
    kv_norm: Ref, // F32 [D]
    gate: ?Ref = null, // F32 [D] (residual mode)
};

pub const AuxFusionWeights = struct {
    l40_norm: Ref, // F32 [H]
    aux_norms: [max_aux]Ref = undefined, // F32 [H] each
    num_aux: u32,
    rank: u32,
    down: Ref, // BF16 [rank, num_aux * H]
    down_fp8: ?weights.Fp8 = null,
    gate_w: Ref, // BF16 [rank, H]
    gate_w_fp8: ?weights.Fp8 = null,
    gate_b: Ref, // F32 [rank]
    up: Ref, // BF16 [H, rank]
    up_fp8: ?weights.Fp8 = null,
};

pub const EntryFusionWeights = struct {
    has_mtp: bool,
    has_slot_embed: bool,
    has_ctx_init: bool,
    // mtp.0.mtp_fusion.*
    mtp_enorm: Ref = undefined, // F32 [H]
    mtp_hnorm: Ref = undefined, // F32 [H]
    mtp_eh_proj: Ref = undefined, // BF16 [H, 2*H]
    mtp_eh_proj_fp8: ?weights.Fp8 = null,
    mtp_gate: Ref = undefined, // F32 [H]
    // mtp.0.slot_conv.slot_embed: BF16 [H, B-1]
    slot_embed: Ref = undefined,
    // mtp.0.ctx_slot_init.*
    ctx_enorm: Ref = undefined, // F32 [H]
    ctx_hnorm: Ref = undefined, // F32 [H]
    ctx_down: Ref = undefined, // BF16 [(B-1)*rank, 2*H]
    ctx_down_fp8: ?weights.Fp8 = null,
    ctx_up: [max_block_minus_1]Ref = undefined, // BF16 [H, rank] each
    ctx_up_fp8: [max_block_minus_1]?weights.Fp8 = @splat(null),
};

pub const SpineHopWeights = struct {
    read_norm: Ref, // F32 [H]
    read_gate: Ref, // BF16 [rank, H]
    read_gate_fp8: ?weights.Fp8 = null,
    read_down: Ref, // BF16 [rank, H]
    read_down_fp8: ?weights.Fp8 = null,
    read_up: Ref, // BF16 [H, rank]
    read_up_fp8: ?weights.Fp8 = null,
    emb_norm: Ref, // F32 [H]
    state_norm: Ref, // F32 [H]
    write_proj: Ref, // BF16 [H, spine_dim]
    write_proj_fp8: ?weights.Fp8 = null,
};

pub const Controls = struct {
    read_res_scales: [max_hops]f32 = @splat(0.25),
    raw_inv_temp: [max_hops]f32 = @splat(-1.897),
    write_scales: [max_hops]f32 = @splat(0.10),
    tail_scales: [3]f32 = .{ 0.10, 0.10, 0.10 },
    rec_gate_biases: []f32 = &.{}, // len = spine_dim (owned)
};

pub const BridgeWeights = struct {
    core_ids_host: []u32, // [core_k]
    core_ids: Ref, // u32 [core_k] on device
    alibi_slopes: Ref, // F32 [spine_heads] on device
    rec_gate_biases: Ref, // F32 [spine_dim] on device
    controls: Controls,
    hops: [max_hops]SpineHopWeights = undefined,
    num_hops: u32,
    spine_pfx_q: Ref, // BF16 [spine_dim, H]
    spine_pfx_q_fp8: ?weights.Fp8 = null,
    spine_pfx_k: Ref, // BF16 [spine_dim, H]
    spine_pfx_k_fp8: ?weights.Fp8 = null,
    spine_pfx_v: Ref, // BF16 [spine_dim, H]
    spine_pfx_v_fp8: ?weights.Fp8 = null,
    // Tail corrector (with split h/e halves for zero-stride hoisting!)
    tail_h_norm: Ref, // F32 [H]
    tail_embed_norm: Ref, // F32 [H]
    tail_gate_h: Ref, // BF16 [I, H]
    tail_gate_h_fp8: ?weights.Fp8 = null,
    tail_gate_e: Ref, // BF16 [I, H]
    tail_gate_e_fp8: ?weights.Fp8 = null,
    tail_up_h: Ref, // BF16 [I, H]
    tail_up_h_fp8: ?weights.Fp8 = null,
    tail_up_e: Ref, // BF16 [I, H]
    tail_up_e_fp8: ?weights.Fp8 = null,
    tail_down_proj: Ref, // BF16 [H, I]
    tail_down_proj_fp8: ?weights.Fp8 = null,
    // Pre-gathered target Core-8192 slices for zero-gather Spine GEMV & soft-emb
    emb_core: Ref, // BF16 [core_k, H]
    lm_core: Ref, // BF16 [core_k, H]
    lm_core_fp8: ?weights.Fp8 = null,
};

pub const Weights = struct {
    a: Allocator,
    dc: DSpine2Config,
    stage_cfg: Config,
    /// 3x `weights.Layer` (`mtp.0..2` FP8 attn/shared + MXFP4 128 routed experts + 4-stream mHC)
    stages: []weights.Layer,
    swa: []SwaStageWeights,
    arena: mtl.Buffer,
    core_buf: mtl.Buffer,
    /// Shared 32x32 FP8 quantized dense bridge/entry/aux weights (TF_DSV41_DSPINE2_FP8_BRIDGE, default on)
    fp8_bridge_buf: ?mtl.Buffer = null,
    aux_fusion: ?AuxFusionWeights = null,
    entry: EntryFusionWeights,
    /// Exit norm `mtp.{num_stages-1}.norm.weight` widened to F32 [H]
    norm: Ref,
    bridge: BridgeWeights,
    /// Fast FP8 copy of target `lm_head` for Pass-1 Top-1024 (null when EXL3 target has no bf16 head)
    head: ?dspark_head.Head = null,
    /// Row-wise FP8 (codes [V, H] u8 + scales [V] f32) copy of target `lm_head` for Tail 1024-cand scoring
    rep_lm_fp8_buf: ?mtl.Buffer = null,
    rep_lm_fp8_scales_off: usize = 0,
    /// Precomputed row-wise FP8 `[V, 2*I]` cache of `tail_{gate,up}_e(tail_embed_norm(E[v]))`
    /// + `[V, 2]` f32 scales (`TF_DSV41_DSPINE2_TAIL_CACHE`, default on; eliminates 7x104 MB GEMVs/pass!)
    tail_gu_e_buf: ?mtl.Buffer = null,
    tail_gu_e_scales_off: usize = 0,

    pub fn deinit(w: *Weights) void {
        if (w.tail_gu_e_buf) |b| b.deinit();
        if (w.rep_lm_fp8_buf) |b| b.deinit();
        if (w.head) |*h| h.deinit();
        if (w.fp8_bridge_buf) |b| b.deinit();
        w.a.free(w.bridge.core_ids_host);
        if (w.bridge.controls.rec_gate_biases.len > 0) w.a.free(w.bridge.controls.rec_gate_biases);
        w.core_buf.deinit();
        w.arena.deinit();
        w.a.free(w.swa);
        for (w.stages) |*s| s.deinit();
        w.a.free(w.stages);
    }

    pub fn appendBuffers(w: *const Weights, a: Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.append(a, w.arena);
        try out.append(a, w.core_buf);
        if (w.fp8_bridge_buf) |b| try out.append(a, b);
        for (w.stages) |*l| {
            try out.append(a, l.arena);
            try out.append(a, l.table);
            for (l.backing()) |b| try out.append(a, b);
        }
        if (w.head) |h| try out.append(a, h.buf);
        if (w.rep_lm_fp8_buf) |b| try out.append(a, b);
        if (w.tail_gu_e_buf) |b| try out.append(a, b);
    }
};

/// Verify that every required DSpine2-b8 tensor exists in `pack` with exact expected dtype and shape
/// before any GPU memory is allocated. Pure CPU — zero Metal dependency.
pub fn validatePack(pack: *const Pack, dc: *const DSpine2Config) !void {
    var nb: [160]u8 = undefined;
    const H: usize = dc.hidden_size;
    const D: usize = dc.head_dim;
    const B: usize = dc.block_size;

    // 1. Stages mtp.0..num_stages-1 + hybrid SWA
    for (0..dc.num_stages) |s| {
        if (dc.hybrid_swa != .none) {
            try needNorm(pack, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_in_norm.weight", .{s}), H);
            try needHalfMat(pack, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_wkv.weight", .{s}), D, H);
            try needNorm(pack, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_kv_norm.weight", .{s}), D);
            if (dc.hybrid_swa == .residual) {
                try needNorm(pack, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_gate", .{s}), D);
            }
        }
    }
    try needNorm(pack, try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{dc.num_stages - 1}), H);

    // 2. Aux hidden fusion
    if (dc.aux_hidden_fusion) {
        const na = dc.target_layer_ids.len;
        const R: usize = dc.aux_fusion_rank;
        try needNorm(pack, "aux_hidden_fusion.l40_norm.weight", H);
        for (0..na) |i| try needNorm(pack, try std.fmt.bufPrint(&nb, "aux_hidden_fusion.aux_norms.{d}.weight", .{i}), H);
        try needHalfMat(pack, "aux_hidden_fusion.down.weight", R, na * H);
        try needHalfMat(pack, "aux_hidden_fusion.gate.weight", R, H);
        try needNorm(pack, "aux_hidden_fusion.gate.bias", R);
        try needHalfMat(pack, "aux_hidden_fusion.up.weight", H, R);
    }

    // 3. Stage 0 entry fusion
    if (dc.mtp_fusion == .slot0) {
        try needNorm(pack, "mtp.0.mtp_fusion.enorm.weight", H);
        try needNorm(pack, "mtp.0.mtp_fusion.hnorm.weight", H);
        try needNorm(pack, "mtp.0.mtp_fusion.gate", H);
        try needHalfMat(pack, "mtp.0.mtp_fusion.eh_proj.weight", H, 2 * H);
    }
    if (dc.slot_embed_only) {
        try needHalfMat(pack, "mtp.0.slot_conv.slot_embed", H, B - 1);
    }
    if (dc.ctx_slot_init) {
        const cr: usize = dc.ctx_slot_rank;
        try needNorm(pack, "mtp.0.ctx_slot_init.enorm.weight", H);
        try needNorm(pack, "mtp.0.ctx_slot_init.hnorm.weight", H);
        try needHalfMat(pack, "mtp.0.ctx_slot_init.down.weight", (B - 1) * cr, 2 * H);
        for (0..B - 1) |j| try needHalfMat(pack, try std.fmt.bufPrint(&nb, "mtp.0.ctx_slot_init.up.{d}.weight", .{j}), H, cr);
    }

    // 4. Token Spine & Tail Bridge
    const cid_info = try pack.need("selected_prefix_bridge.core_ids");
    if (cid_info.rank != 1 or cid_info.dims()[0] != dc.qsp_core_k) return error.BadNativeTensor;
    if (cid_info.dtype != .i64 and cid_info.dtype != .i32) return error.BadNativeTensor;

    const S: usize = dc.qsp_spine_dim;
    const tr: usize = dc.qsp_translator_rank;
    for (0..dc.qsp_num_hops) |h| {
        try needNorm(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_norms.{d}.weight", .{h}), H);
        try needHalfMat(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_gate.{d}.weight", .{h}), tr, H);
        try needHalfMat(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_down.{d}.weight", .{h}), tr, H);
        try needHalfMat(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_up.{d}.weight", .{h}), H, tr);
        try needNorm(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.emb_norms.{d}.weight", .{h}), H);
        try needNorm(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.state_norms.{d}.weight", .{h}), H);
        try needHalfMat(pack, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.write_projs.{d}.weight", .{h}), H, S);
    }
    try needHalfMat(pack, "selected_prefix_bridge.spine_pfx_q.weight", S, H);
    try needHalfMat(pack, "selected_prefix_bridge.spine_pfx_k.weight", S, H);
    try needHalfMat(pack, "selected_prefix_bridge.spine_pfx_v.weight", S, H);

    const I: usize = dc.tail_intermediate_size;
    try needNorm(pack, "selected_prefix_bridge.tail_h_norm.weight", H);
    try needNorm(pack, "selected_prefix_bridge.tail_embed_norm.weight", H);
    try needHalfMat(pack, "selected_prefix_bridge.tail_gate_proj.weight", I, 2 * H);
    try needHalfMat(pack, "selected_prefix_bridge.tail_up_proj.weight", I, 2 * H);
    try needHalfMat(pack, "selected_prefix_bridge.tail_down_proj.weight", H, I);

    // FP32 controls
    for ([_][]const u8{
        "selected_prefix_bridge.fp32_controls.read_res_scales",
        "selected_prefix_bridge.fp32_controls.raw_inv_temp",
        "selected_prefix_bridge.fp32_controls.write_scales",
        "selected_prefix_bridge.fp32_controls.rec_gate_biases",
        "selected_prefix_bridge.fp32_controls.tail_scales",
    }) |cname| {
        const ci = try pack.need(cname);
        if (ci.dtype != .f32 and ci.dtype != .bf16 and ci.dtype != .f16) return error.BadNativeTensor;
    }
}

fn needNorm(pack: *const Pack, name: []const u8, len: usize) !void {
    const info = try pack.need(name);
    if (!(info.is(.bf16, &.{len}) or info.is(.f32, &.{len}) or info.is(.f16, &.{len}))) return error.BadNativeTensor;
}

fn needHalfMat(pack: *const Pack, name: []const u8, rows: usize, cols: usize) !void {
    const info = try pack.need(name);
    if (!(info.is(.bf16, &.{ rows, cols }) or info.is(.f16, &.{ rows, cols }) or info.is(.f32, &.{ rows, cols }))) return error.BadNativeTensor;
}

/// Read `selected_prefix_bridge.core_ids` (`I64` or `I32`) as clamped `[]u32`. Pure CPU.
pub fn readCoreIds(a: Allocator, io: std.Io, pack: *const Pack, core_k: u32, vocab: u32) ![]u32 {
    const info = try pack.need("selected_prefix_bridge.core_ids");
    if (info.rank != 1 or info.dims()[0] != core_k) return error.BadNativeTensor;
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, raw);
    const out = try a.alloc(u32, core_k);
    errdefer a.free(out);
    for (0..core_k) |i| {
        const v: i64 = switch (info.dtype) {
            .i64 => std.mem.readInt(i64, raw[8 * i ..][0..8], .little),
            .i32 => std.mem.readInt(i32, raw[4 * i ..][0..4], .little),
            else => return error.BadNativeTensor,
        };
        out[i] = @intCast(std.math.clamp(v, 0, @as(i64, @intCast(vocab - 1))));
    }
    return out;
}

fn readF32Tensor(a: Allocator, io: std.Io, pack: *const Pack, name: []const u8) !struct { vals: []f32, info: Info } {
    const info = try pack.need(name);
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, raw);
    const count = @as(usize, @intCast(info.nbytes)) / info.dtype.size();
    const out = try a.alloc(f32, count);
    errdefer a.free(out);
    for (0..count) |i| {
        out[i] = switch (info.dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little)),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[2 * i ..][0..2], .little)) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little)))),
            else => return error.BadNativeTensor,
        };
    }
    return .{ .vals = out, .info = info };
}

/// Read and fold all 5 `selected_prefix_bridge.fp32_controls.*` tensors. Pure CPU.
pub fn readControls(a: Allocator, io: std.Io, pack: *const Pack, dc: *const DSpine2Config) !Controls {
    var ctrl: Controls = .{};
    const nh: usize = dc.qsp_num_hops;
    const S: usize = dc.qsp_spine_dim;
    ctrl.rec_gate_biases = try a.alloc(f32, S);
    errdefer a.free(ctrl.rec_gate_biases);
    @memset(ctrl.rec_gate_biases, 0.0);

    const loadOne = struct {
        fn run(alloc: Allocator, io_: std.Io, p: *const Pack, name: []const u8, exp_ndim: usize, dst: []f32) !void {
            const got = try readF32Tensor(alloc, io_, p, name);
            defer alloc.free(got.vals);
            var dims_u: [4]usize = undefined;
            for (0..got.info.rank) |ri| dims_u[ri] = @intCast(got.info.dims()[ri]);
            try host.dspine2_config.collapseControlF32(got.vals, dims_u[0..got.info.rank], exp_ndim, dst);
        }
    }.run;

    try loadOne(a, io, pack, "selected_prefix_bridge.fp32_controls.read_res_scales", 1, ctrl.read_res_scales[0..nh]);
    try loadOne(a, io, pack, "selected_prefix_bridge.fp32_controls.raw_inv_temp", 1, ctrl.raw_inv_temp[0..nh]);
    try loadOne(a, io, pack, "selected_prefix_bridge.fp32_controls.write_scales", 1, ctrl.write_scales[0..nh]);
    try loadOne(a, io, pack, "selected_prefix_bridge.fp32_controls.tail_scales", 1, ctrl.tail_scales[0..3]);
    try loadOne(a, io, pack, "selected_prefix_bridge.fp32_controls.rec_gate_biases", 2, ctrl.rec_gate_biases);
    return ctrl;
}

/// Split a `[rows, 2*H]` BF16 matrix into contiguous left `[rows, H]` and right `[rows, H]` matrices. Pure CPU.
pub fn splitHalfMatrixBf16(src: []const u16, rows: usize, half_cols: usize, left: []u16, right: []u16) void {
    std.debug.assert(src.len == rows * 2 * half_cols and left.len == rows * half_cols and right.len == rows * half_cols);
    for (0..rows) |r| {
        const row = src[r * 2 * half_cols ..][0 .. 2 * half_cols];
        @memcpy(left[r * half_cols ..][0..half_cols], row[0..half_cols]);
        @memcpy(right[r * half_cols ..][0..half_cols], row[half_cols .. 2 * half_cols]);
    }
}

/// Quantize a BF16 `[vocab, hidden]` matrix row-wise to E4M3FN (`codes [vocab, hidden]` u8 + `scales [vocab]` f32)
/// matching `DeepseekV4DSpine2DraftModel.ensure_vocab_and_fp8_caches` (`deepseek_v4_dspine2.py:919-928`). Pure CPU.
pub fn quantizeRowwiseFp8(src: []const u16, vocab: usize, hidden: usize, codes: []u8, scales: []f32) void {
    std.debug.assert(src.len == vocab * hidden and codes.len == vocab * hidden and scales.len == vocab);
    for (0..vocab) |r| {
        const row = src[r * hidden ..][0..hidden];
        var amax: f32 = 0.0;
        for (row) |b| amax = @max(amax, @abs(host.dspine2_ref.bf16ToF32(b)));
        const sc = @max(amax, 1.0e-12) * (1.0 / 448.0);
        const inv = 1.0 / sc;
        scales[r] = sc;
        const dst = codes[r * hidden ..][0..hidden];
        for (row, dst) |b, *q| {
            const v = std.math.clamp(host.dspine2_ref.bf16ToF32(b) * inv, -448.0, 448.0);
            q.* = host.dspine2_ref.e4m3Encode(v);
        }
    }
}

fn readBf16Tensor(a: Allocator, io: std.Io, pack: *const Pack, name: []const u8, expect_count: usize) ![]u16 {
    const info = try pack.need(name);
    const count = @as(usize, @intCast(info.nbytes)) / info.dtype.size();
    if (count != expect_count) return error.BadNativeTensor;
    const out = try a.alloc(u16, count);
    errdefer a.free(out);
    if (info.dtype == .bf16) {
        try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(out));
        return out;
    }
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, raw);
    for (0..count) |i| {
        const v: f32 = switch (info.dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little)),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little)))),
            else => return error.BadNativeTensor,
        };
        out[i] = weights.bf16Round(v);
    }
    return out;
}

/// Load the standalone `DeepSeek-V4.1-Flash-1214-DSpine2-b8` checkpoint from `draft_dir` onto `device`,
/// binding Target's frozen `embed` and `head` (supporting both Native 5.35 bpw and EXL3 2.5 bpw mcg!).
/// When `target_pipes` is provided, also builds:
///   - EXL3 `lm_core` + row-wise FP8 tail head (when `target_c.format == .exl3`),
///   - Shared 32x32 FP8 dense bridge weights (`TF_DSV41_DSPINE2_FP8_BRIDGE`, default on),
///   - Precomputed row-wise FP8 `tail_gu_e_cache` (`TF_DSV41_DSPINE2_TAIL_CACHE`, default on).
pub fn load(
    a: Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    draft_dir: []const u8,
    target_pack: *const Pack,
    target_c: *const Config,
    top: *const weights.Top,
    target_pipes: ?*const pipelines.Pipelines,
) !Weights {
    const x3_pipes: ?*const pipelines.exl3.Pipes = if (target_pipes) |tp| if (tp.x3) |*xp| xp else null else null;
    const dc = try DSpine2Config.read(a, io, draft_dir);
    try dc.validateAgainstTarget(target_c);
    var draft_pack = try Pack.open(a, io, draft_dir);
    defer draft_pack.deinit();
    try validatePack(&draft_pack, &dc);

    const stage_cfg = dc.draftStageConfig(target_c);
    const H: usize = dc.hidden_size;
    const B: usize = dc.block_size;
    const I: usize = dc.tail_intermediate_size;

    // 1. Load 3x `mtp.{0..2}` stages via TensorFold's native FP8/MXFP4 `weights.loadFromWith`!
    const stages = try a.alloc(weights.Layer, dc.num_stages);
    errdefer a.free(stages);
    var made: usize = 0;
    errdefer for (stages[0..made]) |*s| s.deinit();
    for (stages, 0..) |*s, i| {
        s.* = try weights.loadFromWith(a, io, device, &draft_pack, &stage_cfg, stage_cfg.layers + @as(u32, @intCast(i)), null, false);
        made = i + 1;
    }

    // 2. Queue all DSpine2-specific weights into one arena buffer
    var l: weights.Loader = .{ .a = a, .pack = &draft_pack };
    defer l.items.deinit(a);
    var nb: [160]u8 = undefined;

    const addNorm = struct {
        fn run(ld: *weights.Loader, name: []const u8) !weights.Place {
            const info = try ld.pack.need(name);
            return ld.add(info, .f32, 8);
        }
    }.run;
    const addBf16 = struct {
        fn run(ld: *weights.Loader, name: []const u8) !weights.Place {
            const info = try ld.pack.need(name);
            const into: weights.Into = if (info.dtype == .bf16) .raw else .bf16;
            return ld.add(info, into, 16);
        }
    }.run;

    const SwaPlaces = struct { in_norm: weights.Place, wkv: weights.Place, kv_norm: weights.Place, gate: ?weights.Place = null };
    const swa_places = try a.alloc(SwaPlaces, dc.num_stages);
    defer a.free(swa_places);
    if (dc.hybrid_swa != .none) {
        for (0..dc.num_stages) |s| {
            swa_places[s] = .{
                .in_norm = try addNorm(&l, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_in_norm.weight", .{s})),
                .wkv = try addBf16(&l, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_wkv.weight", .{s})),
                .kv_norm = try addNorm(&l, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_kv_norm.weight", .{s})),
                .gate = if (dc.hybrid_swa == .residual) try addNorm(&l, try std.fmt.bufPrint(&nb, "mtp.{d}.attn.swa_gate", .{s})) else null,
            };
        }
    }
    const norm_p = try addNorm(&l, try std.fmt.bufPrint(&nb, "mtp.{d}.norm.weight", .{dc.num_stages - 1}));

    const AuxPlaces = struct { l40: weights.Place, aux: [max_aux]weights.Place = undefined, down: weights.Place, gw: weights.Place, gb: weights.Place, up: weights.Place };
    var aux_p: ?AuxPlaces = null;
    if (dc.aux_hidden_fusion) {
        var ap: AuxPlaces = .{
            .l40 = try addNorm(&l, "aux_hidden_fusion.l40_norm.weight"),
            .down = try addBf16(&l, "aux_hidden_fusion.down.weight"),
            .gw = try addBf16(&l, "aux_hidden_fusion.gate.weight"),
            .gb = try addNorm(&l, "aux_hidden_fusion.gate.bias"),
            .up = try addBf16(&l, "aux_hidden_fusion.up.weight"),
        };
        for (0..dc.target_layer_ids.len) |i| {
            ap.aux[i] = try addNorm(&l, try std.fmt.bufPrint(&nb, "aux_hidden_fusion.aux_norms.{d}.weight", .{i}));
        }
        aux_p = ap;
    }

    var mtp_enorm_p: weights.Place = undefined;
    var mtp_hnorm_p: weights.Place = undefined;
    var mtp_eh_p: weights.Place = undefined;
    var mtp_gate_p: weights.Place = undefined;
    if (dc.mtp_fusion == .slot0) {
        mtp_enorm_p = try addNorm(&l, "mtp.0.mtp_fusion.enorm.weight");
        mtp_hnorm_p = try addNorm(&l, "mtp.0.mtp_fusion.hnorm.weight");
        mtp_eh_p = try addBf16(&l, "mtp.0.mtp_fusion.eh_proj.weight");
        mtp_gate_p = try addNorm(&l, "mtp.0.mtp_fusion.gate");
    }
    var slot_embed_p: weights.Place = undefined;
    if (dc.slot_embed_only) slot_embed_p = try addBf16(&l, "mtp.0.slot_conv.slot_embed");
    var ctx_enorm_p: weights.Place = undefined;
    var ctx_hnorm_p: weights.Place = undefined;
    var ctx_down_p: weights.Place = undefined;
    var ctx_up_p: [max_block_minus_1]weights.Place = undefined;
    if (dc.ctx_slot_init) {
        ctx_enorm_p = try addNorm(&l, "mtp.0.ctx_slot_init.enorm.weight");
        ctx_hnorm_p = try addNorm(&l, "mtp.0.ctx_slot_init.hnorm.weight");
        ctx_down_p = try addBf16(&l, "mtp.0.ctx_slot_init.down.weight");
        for (0..B - 1) |j| ctx_up_p[j] = try addBf16(&l, try std.fmt.bufPrint(&nb, "mtp.0.ctx_slot_init.up.{d}.weight", .{j}));
    }

    const HopPlaces = struct { rn: weights.Place, rg: weights.Place, rd: weights.Place, ru: weights.Place, en: weights.Place, sn: weights.Place, wp: weights.Place };
    var hop_p: [max_hops]HopPlaces = undefined;
    for (0..dc.qsp_num_hops) |h| {
        hop_p[h] = .{
            .rn = try addNorm(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_norms.{d}.weight", .{h})),
            .rg = try addBf16(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_gate.{d}.weight", .{h})),
            .rd = try addBf16(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_down.{d}.weight", .{h})),
            .ru = try addBf16(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.read_up.{d}.weight", .{h})),
            .en = try addNorm(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.emb_norms.{d}.weight", .{h})),
            .sn = try addNorm(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.state_norms.{d}.weight", .{h})),
            .wp = try addBf16(&l, try std.fmt.bufPrint(&nb, "selected_prefix_bridge.write_projs.{d}.weight", .{h})),
        };
    }
    const pfx_q_p = try addBf16(&l, "selected_prefix_bridge.spine_pfx_q.weight");
    const pfx_k_p = try addBf16(&l, "selected_prefix_bridge.spine_pfx_k.weight");
    const pfx_v_p = try addBf16(&l, "selected_prefix_bridge.spine_pfx_v.weight");
    const tail_hn_p = try addNorm(&l, "selected_prefix_bridge.tail_h_norm.weight");
    const tail_en_p = try addNorm(&l, "selected_prefix_bridge.tail_embed_norm.weight");
    const tail_dn_p = try addBf16(&l, "selected_prefix_bridge.tail_down_proj.weight");

    // Reserve aligned space inside `arena` for split Tail gate/up [I, H] halves + controls + ALiBi + core_ids
    const reserve = struct {
        fn take(sz: *usize, bytes: usize) usize {
            const at = std.mem.alignForward(usize, sz.*, 256);
            sz.* = at + @max(bytes, 256);
            return at;
        }
    }.take;
    const half_tail_bytes = I * H * 2;
    const tgh_off = reserve(&l.size, half_tail_bytes);
    const tge_off = reserve(&l.size, half_tail_bytes);
    const tuh_off = reserve(&l.size, half_tail_bytes);
    const tue_off = reserve(&l.size, half_tail_bytes);
    const cid_off = reserve(&l.size, @as(usize, dc.qsp_core_k) * 4);
    const alibi_off = reserve(&l.size, @as(usize, dc.qsp_spine_heads) * 4);
    const rec_off = reserve(&l.size, @as(usize, dc.qsp_spine_dim) * 4);

    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);

    // Split tail_gate_proj & tail_up_proj [I, 2*H] -> contiguous [I, H] h/e halves
    {
        const tg_raw = try readBf16Tensor(a, io, &draft_pack, "selected_prefix_bridge.tail_gate_proj.weight", I * 2 * H);
        defer a.free(tg_raw);
        const dst_gh: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (arena.contents() + tgh_off)[0..half_tail_bytes]));
        const dst_ge: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (arena.contents() + tge_off)[0..half_tail_bytes]));
        splitHalfMatrixBf16(tg_raw, I, H, dst_gh, dst_ge);

        const tu_raw = try readBf16Tensor(a, io, &draft_pack, "selected_prefix_bridge.tail_up_proj.weight", I * 2 * H);
        defer a.free(tu_raw);
        const dst_uh: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (arena.contents() + tuh_off)[0..half_tail_bytes]));
        const dst_ue: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (arena.contents() + tue_off)[0..half_tail_bytes]));
        splitHalfMatrixBf16(tu_raw, I, H, dst_uh, dst_ue);
    }

    const core_ids_host = try readCoreIds(a, io, &draft_pack, dc.qsp_core_k, dc.vocab_size);
    errdefer a.free(core_ids_host);
    @memcpy(@as([]u32, @alignCast(std.mem.bytesAsSlice(u32, (arena.contents() + cid_off)[0 .. @as(usize, dc.qsp_core_k) * 4]))), core_ids_host);

    const alibi_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, (arena.contents() + alibi_off)[0 .. @as(usize, dc.qsp_spine_heads) * 4]));
    host.dspine2_config.buildAlibiSlopes(dc.qsp_spine_heads, alibi_dst);

    const controls = try readControls(a, io, &draft_pack, &dc);
    errdefer if (controls.rec_gate_biases.len > 0) a.free(controls.rec_gate_biases);
    @memcpy(@as([]f32, @alignCast(std.mem.bytesAsSlice(f32, (arena.contents() + rec_off)[0 .. @as(usize, dc.qsp_spine_dim) * 4]))), controls.rec_gate_biases);

    // 3. Gather Core-8192 slices from frozen Target `embed` (always BF16) and `lm_head` (Native BF16 or EXL3 dequantized!)
    const core_slice_bytes = std.mem.alignForward(usize, @as(usize, dc.qsp_core_k) * H * 2, 256);
    const core_buf = try device.buffer(2 * core_slice_bytes, mtl.ResourceOptions.shared);
    errdefer core_buf.deinit();
    const emb_core_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, core_buf.contents()[0 .. @as(usize, dc.qsp_core_k) * H * 2]));
    const lm_core_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (core_buf.contents() + core_slice_bytes)[0 .. @as(usize, dc.qsp_core_k) * H * 2]));
    const embed_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (top.embed.buf.contents() + top.embed.off)[0 .. @as(usize, dc.vocab_size) * H * 2]));
    for (core_ids_host, 0..) |tid, ci| {
        @memcpy(emb_core_dst[ci * H ..][0..H], embed_src[@as(usize, tid) * H ..][0..H]);
    }

    // Native BF16 head vs EXL3 trellis head: extract BF16 head for Core-8192 + Row-FP8 Tail scorer
    var head: ?dspark_head.Head = null;
    errdefer if (head) |*h| h.deinit();
    var rep_lm_fp8_buf: ?mtl.Buffer = null;
    errdefer if (rep_lm_fp8_buf) |b| b.deinit();
    var rep_lm_scales_off: usize = 0;

    if (target_c.format == .release_fp8 and top.head_x3 == null) {
        head = try dspark_head.load(a, io, device, target_pack, target_c);
        const head_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (top.head.buf.contents() + top.head.off)[0 .. @as(usize, dc.vocab_size) * H * 2]));
        for (core_ids_host, 0..) |tid, ci| {
            @memcpy(lm_core_dst[ci * H ..][0..H], head_src[@as(usize, tid) * H ..][0..H]);
        }
        const codes_bytes = std.mem.alignForward(usize, @as(usize, dc.vocab_size) * H, 256);
        const scales_bytes = @as(usize, dc.vocab_size) * 4;
        const fp8_b = try device.buffer(codes_bytes + scales_bytes, mtl.ResourceOptions.shared);
        errdefer fp8_b.deinit();
        const scales_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, (fp8_b.contents() + codes_bytes)[0..scales_bytes]));
        quantizeRowwiseFp8(head_src, dc.vocab_size, H, fp8_b.contents()[0 .. @as(usize, dc.vocab_size) * H], scales_dst);
        rep_lm_fp8_buf = fp8_b;
        rep_lm_scales_off = codes_bytes;
    } else if (top.head_x3) |hx3| {
        // EXL3 target compatibility: dequantize `head_x3` ONCE on load via identity-chunk matmul into
        // host-visible BF16 rows -> gather `lm_core` + build row-wise FP8 Tail head + FP8 Pass-1 head!
        if (x3_pipes) |xp| {
            const deq = try dequantExl3Head(a, device, queue, xp, hx3, dc.vocab_size, H);
            defer a.free(deq);
            for (core_ids_host, 0..) |tid, ci| {
                @memcpy(lm_core_dst[ci * H ..][0..H], deq[@as(usize, tid) * H ..][0..H]);
            }
            const codes_bytes = std.mem.alignForward(usize, @as(usize, dc.vocab_size) * H, 256);
            const scales_bytes = @as(usize, dc.vocab_size) * 4;
            const fp8_b = try device.buffer(codes_bytes + scales_bytes, mtl.ResourceOptions.shared);
            errdefer fp8_b.deinit();
            const scales_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, (fp8_b.contents() + codes_bytes)[0..scales_bytes]));
            quantizeRowwiseFp8(deq, dc.vocab_size, H, fp8_b.contents()[0 .. @as(usize, dc.vocab_size) * H], scales_dst);
            rep_lm_fp8_buf = fp8_b;
            rep_lm_scales_off = codes_bytes;
        } else {
            @memset(lm_core_dst, 0);
        }
    } else {
        @memset(lm_core_dst, 0);
    }

    const swa = try a.alloc(SwaStageWeights, dc.num_stages);
    errdefer a.free(swa);
    for (0..dc.num_stages) |s| {
        if (dc.hybrid_swa != .none) {
            swa[s] = .{
                .in_norm = swa_places[s].in_norm.ref(arena),
                .wkv = swa_places[s].wkv.ref(arena),
                .kv_norm = swa_places[s].kv_norm.ref(arena),
                .gate = if (swa_places[s].gate) |gp| gp.ref(arena) else null,
            };
        } else {
            swa[s] = .{ .in_norm = .{ .buf = arena }, .wkv = .{ .buf = arena }, .kv_norm = .{ .buf = arena }, .gate = null };
        }
    }

    var aux_fusion: ?AuxFusionWeights = null;
    if (aux_p) |ap| {
        var af: AuxFusionWeights = .{
            .l40_norm = ap.l40.ref(arena),
            .num_aux = @intCast(dc.target_layer_ids.len),
            .rank = dc.aux_fusion_rank,
            .down = ap.down.ref(arena),
            .gate_w = ap.gw.ref(arena),
            .gate_b = ap.gb.ref(arena),
            .up = ap.up.ref(arena),
        };
        for (0..dc.target_layer_ids.len) |i| af.aux_norms[i] = ap.aux[i].ref(arena);
        aux_fusion = af;
    }

    var entry: EntryFusionWeights = .{
        .has_mtp = dc.mtp_fusion == .slot0,
        .has_slot_embed = dc.slot_embed_only,
        .has_ctx_init = dc.ctx_slot_init,
    };
    if (entry.has_mtp) {
        entry.mtp_enorm = mtp_enorm_p.ref(arena);
        entry.mtp_hnorm = mtp_hnorm_p.ref(arena);
        entry.mtp_eh_proj = mtp_eh_p.ref(arena);
        entry.mtp_gate = mtp_gate_p.ref(arena);
    }
    if (entry.has_slot_embed) entry.slot_embed = slot_embed_p.ref(arena);
    if (entry.has_ctx_init) {
        entry.ctx_enorm = ctx_enorm_p.ref(arena);
        entry.ctx_hnorm = ctx_hnorm_p.ref(arena);
        entry.ctx_down = ctx_down_p.ref(arena);
        for (0..B - 1) |j| entry.ctx_up[j] = ctx_up_p[j].ref(arena);
    }

    var bridge: BridgeWeights = .{
        .core_ids_host = core_ids_host,
        .core_ids = .{ .buf = arena, .off = cid_off },
        .alibi_slopes = .{ .buf = arena, .off = alibi_off },
        .rec_gate_biases = .{ .buf = arena, .off = rec_off },
        .controls = controls,
        .num_hops = dc.qsp_num_hops,
        .spine_pfx_q = pfx_q_p.ref(arena),
        .spine_pfx_k = pfx_k_p.ref(arena),
        .spine_pfx_v = pfx_v_p.ref(arena),
        .tail_h_norm = tail_hn_p.ref(arena),
        .tail_embed_norm = tail_en_p.ref(arena),
        .tail_gate_h = .{ .buf = arena, .off = tgh_off },
        .tail_gate_e = .{ .buf = arena, .off = tge_off },
        .tail_up_h = .{ .buf = arena, .off = tuh_off },
        .tail_up_e = .{ .buf = arena, .off = tue_off },
        .tail_down_proj = tail_dn_p.ref(arena),
        .emb_core = .{ .buf = core_buf, .off = 0 },
        .lm_core = .{ .buf = core_buf, .off = core_slice_bytes },
    };
    for (0..dc.qsp_num_hops) |h| {
        bridge.hops[h] = .{
            .read_norm = hop_p[h].rn.ref(arena),
            .read_gate = hop_p[h].rg.ref(arena),
            .read_down = hop_p[h].rd.ref(arena),
            .read_up = hop_p[h].ru.ref(arena),
            .emb_norm = hop_p[h].en.ref(arena),
            .state_norm = hop_p[h].sn.ref(arena),
            .write_proj = hop_p[h].wp.ref(arena),
        };
    }

    var out: Weights = .{
        .a = a,
        .dc = dc,
        .stage_cfg = stage_cfg,
        .stages = stages,
        .swa = swa,
        .arena = arena,
        .core_buf = core_buf,
        .aux_fusion = aux_fusion,
        .entry = entry,
        .norm = norm_p.ref(arena),
        .bridge = bridge,
        .head = head,
        .rep_lm_fp8_buf = rep_lm_fp8_buf,
        .rep_lm_fp8_scales_off = rep_lm_scales_off,
    };
    errdefer if (out.fp8_bridge_buf) |b| b.deinit();
    errdefer if (out.tail_gu_e_buf) |b| b.deinit();

    // 4. Optional 32x32 FP8 quantization of all large dense BF16 matrices in aux_fusion / entry / spine / tail
    if (try environment.read(bool, "TF_DSV41_DSPINE2_FP8_BRIDGE", true)) {
        try buildFp8Bridge(device, &out);
    }

    // 5. Optional one-shot GPU precomputation of `tail_gu_e_cache` ([V, 2*I] row-wise FP8 + [V, 2] f32 scales)
    if (target_pipes) |tp| {
        if (try environment.read(bool, "TF_DSV41_DSPINE2_TAIL_CACHE", true)) {
            try buildTailGuECache(device, queue, tp, top, &out);
        }
    }

    return out;
}

/// Whether a dense `[n, k]` BF16 matrix fits TensorFold's 32x32 block FP8 projection kernels.
pub fn fitsFp8Bridge(n: u32, k: u32) bool {
    return n >= 32 and k >= 32 and n % 32 == 0 and k % 32 == 0 and
        pipelines.fp8.tilesOf(k, pipelines.fp8.splitOf(k)) <= pipelines.fp8.max_tiles;
}

/// Quantize all eligible dense BF16 matrices on `w` into one shared 32x32 FP8 buffer on CPU (~0.15s).
fn buildFp8Bridge(device: mtl.Device, w: *Weights) !void {
    const Entry = struct { src: Ref, n: u32, k: u32, dst: *?weights.Fp8 };
    var items: [48]Entry = undefined;
    var count: usize = 0;
    const add = struct {
        fn push(list: *[48]Entry, cnt: *usize, src: Ref, n: u32, k: u32, dst: *?weights.Fp8) void {
            if (!fitsFp8Bridge(n, k)) return;
            list[cnt.*] = .{ .src = src, .n = n, .k = k, .dst = dst };
            cnt.* += 1;
        }
    }.push;

    const dc = &w.dc;
    const H = dc.hidden_size;
    const B = dc.block_size;
    const I = dc.tail_intermediate_size;
    const S = dc.qsp_spine_dim;
    const TR = dc.qsp_translator_rank;

    if (w.aux_fusion) |*af| {
        add(&items, &count, af.down, af.rank, af.num_aux * H, &af.down_fp8);
        add(&items, &count, af.gate_w, af.rank, H, &af.gate_w_fp8);
        add(&items, &count, af.up, H, af.rank, &af.up_fp8);
    }
    // Keep `entry.mtp_eh_proj` in exact BF16 (0.01 ms, preserves lossless Slot-0 MTP fusion);
    // quantize `entry.ctx_down` + `ctx_up` (slots 1..7 init deltas) to FP8 for faster entry wave.
    if (w.entry.has_ctx_init) {
        const cr = dc.ctx_slot_rank;
        add(&items, &count, w.entry.ctx_down, (B - 1) * cr, 2 * H, &w.entry.ctx_down_fp8);
        for (0..B - 1) |j| add(&items, &count, w.entry.ctx_up[j], H, cr, &w.entry.ctx_up_fp8[j]);
    }
    for (0..w.bridge.num_hops) |h| {
        const hp = &w.bridge.hops[h];
        add(&items, &count, hp.read_gate, TR, H, &hp.read_gate_fp8);
        add(&items, &count, hp.read_down, TR, H, &hp.read_down_fp8);
        add(&items, &count, hp.read_up, H, TR, &hp.read_up_fp8);
        add(&items, &count, hp.write_proj, H, S, &hp.write_proj_fp8);
    }
    add(&items, &count, w.bridge.spine_pfx_q, S, H, &w.bridge.spine_pfx_q_fp8);
    add(&items, &count, w.bridge.spine_pfx_k, S, H, &w.bridge.spine_pfx_k_fp8);
    add(&items, &count, w.bridge.spine_pfx_v, S, H, &w.bridge.spine_pfx_v_fp8);
    add(&items, &count, w.bridge.lm_core, dc.qsp_core_k, H, &w.bridge.lm_core_fp8);
    add(&items, &count, w.bridge.tail_gate_h, I, H, &w.bridge.tail_gate_h_fp8);
    add(&items, &count, w.bridge.tail_gate_e, I, H, &w.bridge.tail_gate_e_fp8);
    add(&items, &count, w.bridge.tail_up_h, I, H, &w.bridge.tail_up_h_fp8);
    add(&items, &count, w.bridge.tail_up_e, I, H, &w.bridge.tail_up_e_fp8);
    add(&items, &count, w.bridge.tail_down_proj, H, I, &w.bridge.tail_down_proj_fp8);

    if (count == 0) return;

    var w_offs: [48]usize = undefined;
    var s_offs: [48]usize = undefined;
    var total: usize = 0;
    for (items[0..count], 0..) |it, i| {
        const w_bytes = @as(usize, it.n) * it.k;
        const s_bytes = (@as(usize, it.n) / 32) * (@as(usize, it.k) / 32);
        w_offs[i] = std.mem.alignForward(usize, total, 256);
        total = w_offs[i] + w_bytes;
        s_offs[i] = std.mem.alignForward(usize, total, 256);
        total = s_offs[i] + s_bytes;
    }

    const buf = try device.buffer(@max(total, 256), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const base = buf.contents();
    for (items[0..count], 0..) |it, i| {
        const w_bytes = @as(usize, it.n) * it.k;
        const s_bytes = (@as(usize, it.n) / 32) * (@as(usize, it.k) / 32);
        const src_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (it.src.buf.contents() + it.src.off)[0 .. w_bytes * 2]));
        dspark_head.quantize(src_u16, it.n, it.k, base[w_offs[i]..][0..w_bytes], base[s_offs[i]..][0..s_bytes]);
        it.dst.* = .{
            .w = .{ .buf = buf, .off = w_offs[i] },
            .s = .{ .buf = buf, .off = s_offs[i] },
            .k = it.k,
            .n = it.n,
        };
    }
    w.fp8_bridge_buf = buf;
    std.log.info("dsv41 dspine2-b8: FP8 dense bridge quantized ({d} matrices, {d} MiB)", .{ count, total >> 20 });
}

/// One-shot GPU boot precomputation of row-wise FP8 `[vocab, 2*I]` cache of
/// `[tail_gate_e(tail_embed_norm(E[v])) | tail_up_e(tail_embed_norm(E[v]))]` + `[vocab, 2]` f32 scales.
fn buildTailGuECache(
    device: mtl.Device,
    queue: mtl.Queue,
    tp: *const pipelines.Pipelines,
    top: *const weights.Top,
    w: *Weights,
) !void {
    const dc = &w.dc;
    const V: usize = dc.vocab_size;
    const H: usize = dc.hidden_size;
    const I: usize = dc.tail_intermediate_size;
    const codes_bytes = std.mem.alignForward(usize, V * 2 * I, 256);
    const scales_bytes = V * 2 * 4;
    const out_buf = try device.buffer(codes_bytes + scales_bytes, mtl.ResourceOptions.shared);
    errdefer out_buf.deinit();

    const q_pipe = try dp.Pipelines.loadQuantRowwise(device);
    defer q_pipe.deinit();

    const chunk: usize = @min(V, 1024);
    const en_bytes = std.mem.alignForward(usize, chunk * H * 2, 256);
    const ge_bytes = std.mem.alignForward(usize, chunk * I * 2, 256);
    const tmp = try device.buffer(en_bytes + 2 * ge_bytes, mtl.ResourceOptions.shared);
    defer tmp.deinit();
    const en_ref: Ref = .{ .buf = tmp, .off = 0 };
    const ge_ref: Ref = .{ .buf = tmp, .off = en_bytes };
    const ue_ref: Ref = .{ .buf = tmp, .off = en_bytes + ge_bytes };

    const use_mma = H >= 32 and I >= 16;
    var v0: usize = 0;
    while (v0 < V) : (v0 += chunk) {
        const n: u32 = @intCast(@min(chunk, V - v0));
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const emb_slice: Ref = .{ .buf = top.embed.buf, .off = top.embed.off + v0 * H * 2 };
        glue.rmsnorm(&tp.glue, e, emb_slice, w.bridge.tail_embed_norm, en_ref, n, @intCast(H), dc.bridge_rms_norm_eps);
        e.barrier();
        if (use_mma and n >= 16) {
            try pipelines.mv_mma.encode(&tp.mv_mma, e, .{ .buf = en_ref.buf, .off = en_ref.off }, .{ .buf = w.bridge.tail_gate_e.buf, .off = w.bridge.tail_gate_e.off }, .{ .buf = ge_ref.buf, .off = ge_ref.off }, .{ .k = @intCast(H), .n = @intCast(I), .rows = n, .out = .bf16 });
            try pipelines.mv_mma.encode(&tp.mv_mma, e, .{ .buf = en_ref.buf, .off = en_ref.off }, .{ .buf = w.bridge.tail_up_e.buf, .off = w.bridge.tail_up_e.off }, .{ .buf = ue_ref.buf, .off = ue_ref.off }, .{ .k = @intCast(H), .n = @intCast(I), .rows = n, .out = .bf16 });
        } else {
            try glue.mv(&tp.glue, e, en_ref, w.bridge.tail_gate_e, ge_ref, n, @intCast(H), @intCast(I), false);
            try glue.mv(&tp.glue, e, en_ref, w.bridge.tail_up_e, ue_ref, n, @intCast(H), @intCast(I), false);
        }
        e.barrier();
        const codes_at: Ref = .{ .buf = out_buf, .off = v0 * 2 * I };
        const scales_at: Ref = .{ .buf = out_buf, .off = codes_bytes + v0 * 2 * 4 };
        dp.encodeQuantRowwiseFp8(q_pipe, e, ge_ref, codes_at, scales_at, .{
            .rows = n,
            .dim = @intCast(I),
            .out_stride = @intCast(2 * I),
            .out_col0 = 0,
            .scale_stride = 2,
            .scale_col0 = 0,
        });
        dp.encodeQuantRowwiseFp8(q_pipe, e, ue_ref, codes_at, scales_at, .{
            .rows = n,
            .dim = @intCast(I),
            .out_stride = @intCast(2 * I),
            .out_col0 = @intCast(I),
            .scale_stride = 2,
            .scale_col0 = 1,
        });
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("dspine2 tail_gu_e_cache build failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
    }

    w.tail_gu_e_buf = out_buf;
    w.tail_gu_e_scales_off = codes_bytes;
    std.log.info("dsv41 dspine2-b8: precomputed tail_gu_e_cache ({d} MiB, {d} tokens x 2x{d} FP8)", .{ (codes_bytes + scales_bytes) >> 20, V, I });
}

/// One-time boot helper for EXL3 targets: materialize BF16 `[vocab, hidden]` from EXL3 `head_x3`
/// by projecting chunks of 16 standard basis vectors (`e_k`) through `head_x3` on GPU.
fn dequantExl3Head(
    a: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    xp: *const pipelines.exl3.Pipes,
    hx3: weights.X3Matrix,
    vocab: usize,
    hidden: usize,
) ![]u16 {
    const out = try a.alloc(u16, vocab * hidden);
    errdefer a.free(out);
    const chunk: usize = 16;
    const x_buf = try device.buffer(chunk * hidden * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    const y_buf = try device.buffer(chunk * vocab * 2, mtl.ResourceOptions.shared);
    defer y_buf.deinit();
    const sc_bytes = try @import("exl3_proj").exl3_projection.scratchBytes(hidden, vocab, chunk);
    const sc_buf = try device.buffer(@max(sc_bytes, 256), mtl.ResourceOptions.shared);
    defer sc_buf.deinit();

    var col: usize = 0;
    while (col < hidden) : (col += chunk) {
        const n = @min(chunk, hidden - col);
        const xs = x_buf.slice(u16, n * hidden);
        @memset(xs, 0);
        for (0..n) |r| xs[r * hidden + (col + r)] = 0x3f80; // BF16 1.0
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try pipelines.exl3.proj(xp, e, hx3, .{ .buf = x_buf }, .{ .buf = y_buf }, @intCast(n), false, .{ .buf = sc_buf });
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.Exl3HeadDequantFailed;
        const ys = y_buf.slice(u16, n * vocab);
        for (0..n) |r| {
            const c_idx = col + r;
            for (0..vocab) |v| out[v * hidden + c_idx] = ys[r * vocab + v];
        }
    }
    return out;
}

// --- Pure CPU tests (synthetic safetensors pack validation, controls, core_ids, split, rowwise FP8) ---

const testing = std.testing;

test "dspine2 weights: synthetic safetensors validation, core_ids, fp32 controls, split halves, rowwise FP8" {
    const a = testing.allocator;
    const dc: DSpine2Config = .{
        .hidden_size = 32,
        .vocab_size = 64,
        .num_stages = 2,
        .block_size = 4,
        .gamma = 4,
        .verify_num_draft_tokens = 5,
        .target_layer_ids = host.config.Ids.of(&.{ 1, 2 }),
        .window_kv_layers = host.config.Ids.of(&.{ 1, 2 }),
        .global_kv_layer = 0,
        .sliding_window = 16,
        .sparse_topk = 8,
        .aux_fusion_rank = 8,
        .ctx_slot_rank = 8,
        .qsp_num_hops = 2,
        .qsp_hop_stages = host.config.Ids.of(&.{ 0, 1 }),
        .qsp_core_k = 16,
        .qsp_top_m = 4,
        .qsp_translator_rank = 8,
        .qsp_spine_dim = 16,
        .qsp_spine_heads = 4,
        .tail_intermediate_size = 32,
        .pass1_topk_cand = 16,
        .head_dim = 16,
        .num_heads = 4,
        .rope_dim = 8,
        .q_lora_rank = 16,
        .o_lora_rank = 16,
        .o_groups = 2,
        .expert_width = 32,
        .n_routed_experts = 8,
        .num_experts_per_tok = 2,
    };

    var specs = std.ArrayList(host.pack.Spec).empty;
    defer specs.deinit(a);
    const H: usize = dc.hidden_size;
    const D: usize = dc.head_dim;
    const B: usize = dc.block_size;
    const S: usize = dc.qsp_spine_dim;
    const I: usize = dc.tail_intermediate_size;
    const R: usize = dc.aux_fusion_rank;
    const CR: usize = dc.ctx_slot_rank;
    const TR: usize = dc.qsp_translator_rank;

    const addS = struct {
        fn push(al: Allocator, list: *std.ArrayList(host.pack.Spec), name: []const u8, dtype: []const u8, shape: []const usize) !void {
            try list.append(al, .{ .name = name, .dtype = dtype, .shape = shape });
        }
    }.push;

    try addS(a, &specs, "mtp.0.attn.swa_in_norm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.attn.swa_wkv.weight", "BF16", &.{ D, H });
    try addS(a, &specs, "mtp.0.attn.swa_kv_norm.weight", "BF16", &.{D});
    try addS(a, &specs, "mtp.0.attn.swa_gate", "BF16", &.{D});
    try addS(a, &specs, "mtp.1.attn.swa_in_norm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.1.attn.swa_wkv.weight", "BF16", &.{ D, H });
    try addS(a, &specs, "mtp.1.attn.swa_kv_norm.weight", "BF16", &.{D});
    try addS(a, &specs, "mtp.1.attn.swa_gate", "BF16", &.{D});
    try addS(a, &specs, "mtp.1.norm.weight", "BF16", &.{H});

    try addS(a, &specs, "aux_hidden_fusion.l40_norm.weight", "BF16", &.{H});
    try addS(a, &specs, "aux_hidden_fusion.aux_norms.0.weight", "BF16", &.{H});
    try addS(a, &specs, "aux_hidden_fusion.aux_norms.1.weight", "BF16", &.{H});
    try addS(a, &specs, "aux_hidden_fusion.down.weight", "BF16", &.{ R, 2 * H });
    try addS(a, &specs, "aux_hidden_fusion.gate.weight", "BF16", &.{ R, H });
    try addS(a, &specs, "aux_hidden_fusion.gate.bias", "BF16", &.{R});
    try addS(a, &specs, "aux_hidden_fusion.up.weight", "BF16", &.{ H, R });

    try addS(a, &specs, "mtp.0.mtp_fusion.enorm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.mtp_fusion.hnorm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.mtp_fusion.gate", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.mtp_fusion.eh_proj.weight", "BF16", &.{ H, 2 * H });
    try addS(a, &specs, "mtp.0.slot_conv.slot_embed", "BF16", &.{ H, B - 1 });
    try addS(a, &specs, "mtp.0.ctx_slot_init.enorm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.ctx_slot_init.hnorm.weight", "BF16", &.{H});
    try addS(a, &specs, "mtp.0.ctx_slot_init.down.weight", "BF16", &.{ (B - 1) * CR, 2 * H });
    try addS(a, &specs, "mtp.0.ctx_slot_init.up.0.weight", "BF16", &.{ H, CR });
    try addS(a, &specs, "mtp.0.ctx_slot_init.up.1.weight", "BF16", &.{ H, CR });
    try addS(a, &specs, "mtp.0.ctx_slot_init.up.2.weight", "BF16", &.{ H, CR });

    try addS(a, &specs, "selected_prefix_bridge.core_ids", "I64", &.{dc.qsp_core_k});
    try addS(a, &specs, "selected_prefix_bridge.fp32_controls.read_res_scales", "F32", &.{2});
    try addS(a, &specs, "selected_prefix_bridge.fp32_controls.raw_inv_temp", "F32", &.{2});
    try addS(a, &specs, "selected_prefix_bridge.fp32_controls.write_scales", "F32", &.{2});
    try addS(a, &specs, "selected_prefix_bridge.fp32_controls.rec_gate_biases", "F32", &.{ 1, S });
    try addS(a, &specs, "selected_prefix_bridge.fp32_controls.tail_scales", "F32", &.{3});
    inline for (.{ "0", "1" }) |hs| {
        try addS(a, &specs, "selected_prefix_bridge.read_norms." ++ hs ++ ".weight", "BF16", &.{H});
        try addS(a, &specs, "selected_prefix_bridge.read_gate." ++ hs ++ ".weight", "BF16", &.{ TR, H });
        try addS(a, &specs, "selected_prefix_bridge.read_down." ++ hs ++ ".weight", "BF16", &.{ TR, H });
        try addS(a, &specs, "selected_prefix_bridge.read_up." ++ hs ++ ".weight", "BF16", &.{ H, TR });
        try addS(a, &specs, "selected_prefix_bridge.emb_norms." ++ hs ++ ".weight", "BF16", &.{H});
        try addS(a, &specs, "selected_prefix_bridge.state_norms." ++ hs ++ ".weight", "BF16", &.{H});
        try addS(a, &specs, "selected_prefix_bridge.write_projs." ++ hs ++ ".weight", "BF16", &.{ H, S });
    }
    try addS(a, &specs, "selected_prefix_bridge.spine_pfx_q.weight", "BF16", &.{ S, H });
    try addS(a, &specs, "selected_prefix_bridge.spine_pfx_k.weight", "BF16", &.{ S, H });
    try addS(a, &specs, "selected_prefix_bridge.spine_pfx_v.weight", "BF16", &.{ S, H });
    try addS(a, &specs, "selected_prefix_bridge.tail_h_norm.weight", "BF16", &.{H});
    try addS(a, &specs, "selected_prefix_bridge.tail_embed_norm.weight", "BF16", &.{H});
    try addS(a, &specs, "selected_prefix_bridge.tail_gate_proj.weight", "BF16", &.{ I, 2 * H });
    try addS(a, &specs, "selected_prefix_bridge.tail_up_proj.weight", "BF16", &.{ I, 2 * H });
    try addS(a, &specs, "selected_prefix_bridge.tail_down_proj.weight", "BF16", &.{ H, I });

    const img = try host.pack.image(a, specs.items);
    defer a.free(img);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, testing.io, dir);
    defer p.deinit();

    try validatePack(&p, &dc);
    const cids = try readCoreIds(a, testing.io, &p, dc.qsp_core_k, dc.vocab_size);
    defer a.free(cids);
    try testing.expectEqual(@as(usize, dc.qsp_core_k), cids.len);

    const ctrls = try readControls(a, testing.io, &p, &dc);
    defer a.free(ctrls.rec_gate_biases);
    try testing.expectEqual(@as(usize, S), ctrls.rec_gate_biases.len);

    // Split half matrix test
    const src_m = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var lm: [4]u16 = undefined;
    var rm: [4]u16 = undefined;
    splitHalfMatrixBf16(&src_m, 2, 2, &lm, &rm);
    try testing.expectEqualSlices(u16, &.{ 1, 2, 5, 6 }, &lm);
    try testing.expectEqualSlices(u16, &.{ 3, 4, 7, 8 }, &rm);

    // Rowwise FP8 round-trip cosine test
    var mat: [4 * 64]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(99);
    for (&mat) |*v| v.* = weights.bf16Round((prng.random().float(f32) * 2.0 - 1.0) * 0.5);
    var codes: [4 * 64]u8 = undefined;
    var scales: [4]f32 = undefined;
    quantizeRowwiseFp8(&mat, 4, 64, &codes, &scales);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb_: f64 = 0;
    for (0..4) |r| {
        for (0..64) |c| {
            const orig: f64 = host.dspine2_ref.bf16ToF32(mat[r * 64 + c]);
            const rec: f64 = @as(f64, host.engram_rows.e4m3(codes[r * 64 + c])) * scales[r];
            dot += orig * rec;
            na += orig * orig;
            nb_ += rec * rec;
        }
    }
    try testing.expect(dot / (@sqrt(na) * @sqrt(nb_)) > 0.998);

    // FP8 bridge shape eligibility checks
    try testing.expect(fitsFp8Bridge(1024, 20480));
    try testing.expect(fitsFp8Bridge(5120, 10240));
    try testing.expect(fitsFp8Bridge(3584, 10240));
    try testing.expect(fitsFp8Bridge(8192, 5120));
    try testing.expect(fitsFp8Bridge(5120, 5120));
    try testing.expect(!fitsFp8Bridge(16, 5120));
    try testing.expect(!fitsFp8Bridge(5120, 32800));
}
