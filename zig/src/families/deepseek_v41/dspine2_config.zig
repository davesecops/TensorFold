//! DeepSeek-V4.1 DSpine2-b8 drafter configuration (`tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8`).
//! Parses `config.json` (`dspine2_config`, `dflash_config`, `text_config`), validates architecture
//! identity, builds a `.release_fp8` stage `Config` compatible with both Native FP8/MXFP4 and EXL3
//! targets, and provides exact ALiBi slopes and FP32 control folding helpers.

const std = @import("std");
const cfg = @import("config.zig");
const Config = cfg.Config;
const Ids = cfg.Ids;

pub const arch_name = "DeepseekV4DSpine2DraftModel";
pub const config_tag = "deepseek_v4_dspine2";

pub const MultiIndex = enum {
    l36_only,
    union_l32_l36,
};

pub const HybridSwa = enum {
    none,
    residual,
    replace,
};

pub const MtpFusion = enum {
    none,
    slot0,
};

pub const DSpine2Config = struct {
    hidden_size: u32 = 5120,
    vocab_size: u32 = 129280,
    num_stages: u32 = 3,
    block_size: u32 = 8,
    gamma: u32 = 8,
    verify_num_draft_tokens: u32 = 9,
    sample_from_anchor: bool = true,
    rms_norm_eps: f32 = 1e-20,
    bridge_rms_norm_eps: f32 = 1e-6,
    // Pillar 1: Shared Target MLA + Hybrid Own-SWA + Entry Fusion
    target_layer_ids: Ids = Ids.of(&.{ 21, 37, 38, 39 }),
    window_kv_layers: Ids = Ids.of(&.{ 37, 38, 39 }),
    global_kv_layer: u32 = 20,
    multi_index: MultiIndex = .union_l32_l36,
    sliding_window: u32 = 128,
    sparse_topk: u32 = 768,
    causal_block: bool = true,
    hybrid_swa: HybridSwa = .residual,
    mtp_fusion: MtpFusion = .slot0,
    aux_hidden_fusion: bool = true,
    aux_fusion_rank: u32 = 1024,
    slot_embed_only: bool = true,
    ctx_slot_init: bool = true,
    ctx_slot_rank: u32 = 512,
    // Pillar 2: Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine
    qsp_num_hops: u32 = 2,
    qsp_hop_stages: Ids = Ids.of(&.{ 1, 2 }),
    qsp_core_k: u32 = 8192,
    qsp_top_m: u32 = 16,
    qsp_translator_rank: u32 = 512,
    qsp_spine_dim: u32 = 512,
    qsp_spine_heads: u32 = 8,
    protect_slot0: bool = true,
    // Pillar 3: Single-Vocab E 1-Hop SwiGLU Tail Corrector
    tail_intermediate_size: u32 = 5120,
    tail_protect_slot0: bool = true,
    pass1_topk_cand: u32 = 1024,
    // Stage geometry & tokens
    mask_token_id: u32 = 128815,
    n_routed_experts: u32 = 128,
    num_experts_per_tok: u32 = 3,
    head_dim: u32 = 512,
    num_heads: u32 = 64,
    rope_dim: u32 = 64,
    q_lora_rank: u32 = 1280,
    o_lora_rank: u32 = 1024,
    o_groups: u32 = 8,
    expert_width: u32 = 2304,

    pub fn spineHeadDim(dc: *const DSpine2Config) u32 {
        return dc.qsp_spine_dim / dc.qsp_spine_heads;
    }

    /// Hop index (0..qsp_num_hops-1) for stage `stage_id`, or null if that stage has no spine hop.
    pub fn hopForStage(dc: *const DSpine2Config, stage_id: u32) ?u32 {
        for (dc.qsp_hop_stages.items(), 0..) |st, hi| {
            if (st == stage_id) return @intCast(hi);
        }
        return null;
    }

    /// Build a `.release_fp8` `Config` for loading `mtp.0..num_stages-1` via `weights.loadFromWith`,
    /// regardless of whether the target model is Native FP8/MXFP4 or EXL3 2.5 bpw mcg.
    pub fn draftStageConfig(dc: *const DSpine2Config, target: *const Config) Config {
        var c = target.*;
        c.format = .release_fp8;
        c.tfq6_moe = false;
        c.mtp_layers = dc.num_stages;
        c.dspark_block = dc.block_size;
        c.dspark_noise_token = dc.mask_token_id;
        c.dspark_targets = dc.target_layer_ids;
        c.dspark_experts = dc.n_routed_experts;
        c.dspark_topk = dc.num_experts_per_tok;
        c.window = dc.sliding_window;
        return c;
    }

    pub fn validate(dc: *const DSpine2Config) !void {
        if (dc.num_stages == 0 or dc.num_stages > 8) return error.BadDSpine2Config;
        if (dc.block_size < 2 or dc.block_size > 16) return error.BadDSpine2Config;
        if (dc.gamma == 0 or dc.gamma != dc.block_size) return error.BadDSpine2Config;
        if (dc.verify_num_draft_tokens != dc.gamma + 1) return error.BadDSpine2Config;
        if (dc.hidden_size == 0 or dc.vocab_size == 0 or dc.head_dim == 0) return error.BadDSpine2Config;
        if (dc.qsp_spine_heads == 0 or dc.qsp_spine_dim % dc.qsp_spine_heads != 0) return error.BadDSpine2Config;
        if (dc.qsp_hop_stages.len != dc.qsp_num_hops) return error.BadDSpine2Config;
        if (dc.qsp_core_k == 0 or dc.qsp_core_k > dc.vocab_size) return error.BadDSpine2Config;
        if (dc.qsp_top_m == 0 or dc.qsp_top_m > dc.qsp_core_k) return error.BadDSpine2Config;
        if (dc.pass1_topk_cand == 0 or dc.pass1_topk_cand > dc.vocab_size) return error.BadDSpine2Config;
        if (dc.hybrid_swa != .none and dc.window_kv_layers.len != dc.num_stages) return error.BadDSpine2Config;
        if (dc.aux_hidden_fusion and dc.target_layer_ids.len == 0) return error.BadDSpine2Config;
        if (!std.math.isFinite(dc.rms_norm_eps) or dc.rms_norm_eps <= 0) return error.BadDSpine2Config;
        if (!std.math.isFinite(dc.bridge_rms_norm_eps) or dc.bridge_rms_norm_eps <= 0) return error.BadDSpine2Config;
        if (dc.n_routed_experts == 0 or dc.n_routed_experts % 8 != 0) return error.BadDSpine2Config;
        if (dc.num_experts_per_tok == 0 or dc.num_experts_per_tok > dc.n_routed_experts) return error.BadDSpine2Config;
    }

    pub fn validateAgainstTarget(dc: *const DSpine2Config, target: *const Config) !void {
        try dc.validate();
        if (dc.hidden_size != target.hidden or dc.vocab_size != target.vocab) return error.DSpine2TargetMismatch;
        if (dc.head_dim != target.head_dim or dc.num_heads != target.heads or dc.rope_dim != target.rope_dim) return error.DSpine2TargetMismatch;
        if (dc.q_lora_rank != target.q_lora or dc.o_lora_rank != target.o_lora or dc.o_groups != target.o_groups) return error.DSpine2TargetMismatch;
        if (dc.expert_width != target.expert_width or dc.sliding_window != target.window) return error.DSpine2TargetMismatch;
        if (dc.global_kv_layer >= target.layers or !target.isKvSource(dc.global_kv_layer)) return error.DSpine2TargetMismatch;
        for (dc.target_layer_ids.items()) |lid| if (lid >= target.layers) return error.DSpine2TargetMismatch;
        for (dc.window_kv_layers.items()) |lid| if (lid >= target.layers) return error.DSpine2TargetMismatch;
    }

    /// Detect whether a parsed JSON config belongs to `DeepseekV4DSpine2DraftModel` (rejecting Qwen4/GLM53).
    pub fn isDSpine2Json(gpa: std.mem.Allocator, json_bytes: []const u8) bool {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{ .parse_numbers = false }) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        return isDSpine2Object(parsed.value.object);
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !DSpine2Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }

    pub fn parse(gpa: std.mem.Allocator, json_bytes: []const u8) !DSpine2Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{ .parse_numbers = false });
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDSpine2Config;
        const top = parsed.value.object;
        if (!isDSpine2Object(top)) return error.NotDeepSeekV4DSpine2;

        const text = if (top.get("text_config")) |t| (if (t == .object) t.object else return error.BadDSpine2Config) else top;
        const raw_top = if (top.get("dspine2_config")) |v| (if (v == .object) v.object else null) else null;
        const raw_txt = if (text.get("dspine2_config")) |v| (if (v == .object) v.object else null) else null;
        const raw = raw_top orelse raw_txt;
        const df_top = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;
        const df_txt = if (text.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;
        const df = df_top orelse df_txt;

        var dc: DSpine2Config = .{};
        if (lookup(raw, df, text, top, &.{ "block_size", "dspark_block_size" })) |v| dc.block_size = try parseU32(v);
        dc.gamma = if (lookup(raw, df, text, top, &.{"gamma"})) |v| try parseU32(v) else dc.block_size;
        dc.verify_num_draft_tokens = dc.gamma + 1;
        if (lookup(raw, df, text, top, &.{"sample_from_anchor"})) |v| dc.sample_from_anchor = try parseBool(v);
        if (lookup(raw, df, text, top, &.{ "num_stages", "num_nextn_predict_layers" })) |v| dc.num_stages = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"hidden_size"})) |v| dc.hidden_size = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"vocab_size"})) |v| dc.vocab_size = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"rms_norm_eps"})) |v| dc.rms_norm_eps = @floatCast(try parseF64(v));
        if (lookup(raw, df, text, top, &.{"bridge_rms_norm_eps"})) |v| dc.bridge_rms_norm_eps = @floatCast(try parseF64(v));
        if (lookup(raw, df, text, top, &.{"target_layer_ids"})) |v| dc.target_layer_ids = try parseIds(v);
        if (lookup(raw, df, text, top, &.{"window_kv_layers"})) |v| dc.window_kv_layers = try parseIds(v);
        if (lookup(raw, df, text, top, &.{"global_kv_layer"})) |v| dc.global_kv_layer = try parseU32(v);
        if (lookup(raw, df, text, top, &.{ "multi_index", "dspine_multi_index" })) |v| {
            if (v != .string) return error.BadDSpine2Config;
            dc.multi_index = if (std.ascii.eqlIgnoreCase(v.string, "union_l32_l36")) .union_l32_l36 else if (std.ascii.eqlIgnoreCase(v.string, "l36") or std.ascii.eqlIgnoreCase(v.string, "l36_only") or std.ascii.eqlIgnoreCase(v.string, "none")) .l36_only else return error.BadDSpine2Config;
        }
        if (lookup(raw, df, text, top, &.{ "sliding_window", "window_size" })) |v| dc.sliding_window = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"sparse_topk"})) |v| dc.sparse_topk = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"block_attention_mode"})) |v| {
            if (v != .string) return error.BadDSpine2Config;
            dc.causal_block = std.ascii.eqlIgnoreCase(v.string, "causal");
        }
        if (lookup(raw, df, text, top, &.{ "hybrid_swa", "dspine_hybrid_swa" })) |v| {
            if (v != .string) return error.BadDSpine2Config;
            dc.hybrid_swa = if (std.ascii.eqlIgnoreCase(v.string, "residual")) .residual else if (std.ascii.eqlIgnoreCase(v.string, "replace")) .replace else if (std.ascii.eqlIgnoreCase(v.string, "none")) .none else return error.BadDSpine2Config;
        }
        if (lookup(raw, df, text, top, &.{"mtp_fusion"})) |v| {
            if (v != .string) return error.BadDSpine2Config;
            dc.mtp_fusion = if (std.ascii.eqlIgnoreCase(v.string, "slot0")) .slot0 else if (std.ascii.eqlIgnoreCase(v.string, "none")) .none else return error.BadDSpine2Config;
        }
        if (lookup(raw, df, text, top, &.{ "aux_hidden_fusion", "dspine_aux_hidden_fusion" })) |v| dc.aux_hidden_fusion = try parseBool(v);
        if (lookup(raw, df, text, top, &.{"aux_fusion_rank"})) |v| dc.aux_fusion_rank = try parseU32(v);
        if (lookup(raw, df, text, top, &.{ "slot_embed_only", "dspine_slot_embed_only" })) |v| dc.slot_embed_only = try parseBool(v);
        if (lookup(raw, df, text, top, &.{ "ctx_slot_init", "dspine_ctx_slot_init" })) |v| dc.ctx_slot_init = try parseBool(v);
        if (lookup(raw, df, text, top, &.{ "ctx_slot_rank", "dspine_ctx_slot_rank" })) |v| dc.ctx_slot_rank = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_hop_stages"})) |v| {
            dc.qsp_hop_stages = try parseIds(v);
            dc.qsp_num_hops = @intCast(dc.qsp_hop_stages.len);
        }
        if (lookup(raw, df, text, top, &.{"qsp_num_hops"})) |v| dc.qsp_num_hops = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_core_k"})) |v| dc.qsp_core_k = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_top_m"})) |v| dc.qsp_top_m = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_translator_rank"})) |v| dc.qsp_translator_rank = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_spine_dim"})) |v| dc.qsp_spine_dim = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"qsp_spine_heads"})) |v| dc.qsp_spine_heads = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"protect_slot0"})) |v| dc.protect_slot0 = try parseBool(v);
        if (lookup(raw, df, text, top, &.{"tail_intermediate_size"})) |v| dc.tail_intermediate_size = try parseU32(v);
        if (lookup(raw, df, text, top, &.{"tail_protect_slot0"})) |v| dc.tail_protect_slot0 = try parseBool(v);
        if (lookup(raw, df, text, top, &.{ "pass1_topk_cand", "dspine_head_topk" })) |v| dc.pass1_topk_cand = try parseU32(v);
        // Official Tencent/DSpine `config.py:190`: `_get("mask_token_id", 128815, "dspark_noise_token_id")`.
        // On `DeepSeek-V4.1-Flash-1214-DSpine2-b8`, `mask_token_id` is omitted so `text_config.dspark_noise_token_id` (128799) wins!
        if (lookup(raw, df, text, top, &.{ "mask_token_id", "dspark_noise_token_id" })) |v| dc.mask_token_id = try parseU32(v);
        if (lookup(null, null, text, top, &.{"dspark_n_routed_experts"})) |v| dc.n_routed_experts = try parseU32(v);
        if (lookup(null, null, text, top, &.{"dspark_num_experts_per_tok"})) |v| dc.num_experts_per_tok = try parseU32(v);
        if (lookup(null, null, text, top, &.{"head_dim"})) |v| dc.head_dim = try parseU32(v);
        if (lookup(null, null, text, top, &.{"num_attention_heads"})) |v| dc.num_heads = try parseU32(v);
        if (lookup(null, null, text, top, &.{"qk_rope_head_dim"})) |v| dc.rope_dim = try parseU32(v);
        if (lookup(null, null, text, top, &.{"q_lora_rank"})) |v| dc.q_lora_rank = try parseU32(v);
        if (lookup(null, null, text, top, &.{"o_lora_rank"})) |v| dc.o_lora_rank = try parseU32(v);
        if (lookup(null, null, text, top, &.{"o_groups"})) |v| dc.o_groups = try parseU32(v);
        if (lookup(null, null, text, top, &.{"moe_intermediate_size"})) |v| dc.expert_width = try parseU32(v);
        try dc.validate();
        return dc;
    }
};

/// Exact multi-scale ALiBi slopes matching `Tencent/DSpine` (`runtime.py:build_alibi_slopes`).
pub const alibi_8_slopes = [8]f32{ 0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0 };

pub fn buildAlibiSlopes(num_heads: u32, out: []f32) void {
    std.debug.assert(out.len == num_heads);
    if (num_heads == 8) {
        @memcpy(out, &alibi_8_slopes);
        return;
    }
    if (num_heads <= 1) {
        if (num_heads == 1) out[0] = 0.5;
        return;
    }
    const denom: f32 = @floatFromInt(num_heads - 1);
    for (out, 0..) |*v, i| v.* = 4.0 * (@as(f32, @floatFromInt(i)) / denom);
}

/// Collapse an FP32 control tensor from `[pad, ...]` (mean over axis 0) or folded `[...]` into `dst`.
/// Mirrors `DeepseekV4DSpine2FP32Controls._collapse_pad`.
pub fn collapseControlF32(src: []const f32, dims: []const usize, expected_ndim: usize, dst: []f32) !void {
    if (dims.len == expected_ndim + 1) {
        const pad = dims[0];
        if (pad == 0) return error.BadControlShape;
        var inner: usize = 1;
        for (dims[1..]) |d| inner *= d;
        if (inner != dst.len or pad * inner != src.len) return error.BadControlShape;
        @memset(dst, 0.0);
        for (0..pad) |p| {
            const row = src[p * inner ..][0..inner];
            for (dst, row) |*acc, x| acc.* += x;
        }
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(pad));
        for (dst) |*acc| acc.* *= inv;
        return;
    }
    if (dims.len == expected_ndim or (expected_ndim == 2 and dims.len == 1)) {
        if (src.len != dst.len) return error.BadControlShape;
        @memcpy(dst, src);
        return;
    }
    return error.BadControlShape;
}

fn isDSpine2Object(top: std.json.ObjectMap) bool {
    const text = if (top.get("text_config")) |t| (if (t == .object) t.object else top) else top;
    if (top.get("architectures")) |a| if (a == .array) {
        for (a.array.items) |it| if (it == .string) {
            if (std.mem.eql(u8, it.string, arch_name)) return true;
            if (std.mem.eql(u8, it.string, "Qwen4DSpine2DraftModel") or std.mem.eql(u8, it.string, "Glm53DSpine2DraftModel")) return false;
        };
    };
    const raw = (if (top.get("dspine2_config")) |v| (if (v == .object) v.object else null) else null) orelse
        (if (text.get("dspine2_config")) |v| (if (v == .object) v.object else null) else null);
    if (raw) |r| {
        if (r.get("arch")) |arch| if (arch == .string) {
            if (std.ascii.eqlIgnoreCase(arch.string, config_tag) or std.ascii.eqlIgnoreCase(arch.string, "deepseek_v4")) return true;
        };
        const mt = (if (top.get("model_type")) |v| (if (v == .string) v.string else "") else "") ;
        const mt2 = if (mt.len > 0) mt else (if (text.get("model_type")) |v| (if (v == .string) v.string else "") else "");
        if (std.ascii.eqlIgnoreCase(mt2, "deepseek_v4") or std.ascii.eqlIgnoreCase(mt2, "deepseek_v41")) return true;
    }
    return false;
}

fn lookup(
    raw: ?std.json.ObjectMap,
    df: ?std.json.ObjectMap,
    text: ?std.json.ObjectMap,
    top: ?std.json.ObjectMap,
    keys: []const []const u8,
) ?std.json.Value {
    const objs = [_]?std.json.ObjectMap{ raw, df, text, top };
    for (objs) |om| if (om) |m| {
        for (keys) |k| if (m.get(k)) |v| if (v != .null) return v;
    };
    return null;
}

fn parseU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else error.BadDSpine2Config,
        .number_string => |s| std.fmt.parseInt(u32, s, 10) catch return error.BadDSpine2Config,
        else => error.BadDSpine2Config,
    };
}

fn parseF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return error.BadDSpine2Config,
        else => error.BadDSpine2Config,
    };
}

fn parseBool(v: std.json.Value) !bool {
    return if (v == .bool) v.bool else error.BadDSpine2Config;
}

fn parseIds(v: std.json.Value) !Ids {
    if (v != .array) return error.BadDSpine2Config;
    var out: Ids = .{};
    for (v.array.items) |it| try out.push(try parseU32(it));
    return out;
}

const testing = std.testing;

test "dspine2 config: parses official DeepSeek-V4.1-Flash-1214-DSpine2-b8 schema and rejects Qwen4" {
    const dsv4_json =
        \\{
        \\  "architectures": ["DeepseekV4DSpine2DraftModel"],
        \\  "model_type": "deepseek_v41",
        \\  "text_config": {
        \\    "vocab_size": 129280,
        \\    "hidden_size": 5120,
        \\    "rms_norm_eps": 1e-20,
        \\    "dspark_noise_token_id": 128799,
        \\    "dspark_n_routed_experts": 128,
        \\    "dspark_num_experts_per_tok": 3,
        \\    "dspine2_config": {
        \\      "arch": "deepseek_v4_dspine2",
        \\      "num_stages": 3,
        \\      "block_size": 8,
        \\      "gamma": 8,
        \\      "verify_num_draft_tokens": 9,
        \\      "target_layer_ids": [21, 37, 38, 39],
        \\      "window_kv_layers": [37, 38, 39],
        \\      "global_kv_layer": 20,
        \\      "multi_index": "union_l32_l36",
        \\      "sliding_window": 128,
        \\      "sparse_topk": 768,
        \\      "block_attention_mode": "causal",
        \\      "hybrid_swa": "residual",
        \\      "mtp_fusion": "slot0",
        \\      "aux_hidden_fusion": true,
        \\      "aux_fusion_rank": 1024,
        \\      "slot_embed_only": true,
        \\      "ctx_slot_init": true,
        \\      "ctx_slot_rank": 512,
        \\      "qsp_num_hops": 2,
        \\      "qsp_hop_stages": [1, 2],
        \\      "qsp_core_k": 8192,
        \\      "qsp_top_m": 16,
        \\      "qsp_translator_rank": 512,
        \\      "qsp_spine_dim": 512,
        \\      "qsp_spine_heads": 8,
        \\      "protect_slot0": true,
        \\      "tail_intermediate_size": 5120,
        \\      "tail_protect_slot0": true,
        \\      "pass1_topk_cand": 1024
        \\    }
        \\  }
        \\}
    ;
    const qwen4_json =
        \\{
        \\  "architectures": ["Qwen4DSpine2DraftModel"],
        \\  "model_type": "qwen4_exp",
        \\  "dspine2_config": {"block_size": 8}
        \\}
    ;
    try testing.expect(DSpine2Config.isDSpine2Json(testing.allocator, dsv4_json));
    try testing.expect(!DSpine2Config.isDSpine2Json(testing.allocator, qwen4_json));
    try testing.expectError(error.NotDeepSeekV4DSpine2, DSpine2Config.parse(testing.allocator, qwen4_json));

    const dc = try DSpine2Config.parse(testing.allocator, dsv4_json);
    try testing.expectEqual(@as(u32, 3), dc.num_stages);
    try testing.expectEqual(@as(u32, 8), dc.block_size);
    try testing.expectEqual(@as(u32, 8), dc.gamma);
    try testing.expectEqual(@as(u32, 9), dc.verify_num_draft_tokens);
    try testing.expectEqual(@as(u32, 128799), dc.mask_token_id);
    try testing.expectEqual(@as(u32, 768), dc.sparse_topk);
    try testing.expectEqual(@as(u32, 1024), dc.pass1_topk_cand);
    try testing.expectEqual(@as(f32, 1e-20), dc.rms_norm_eps);
    try testing.expectEqual(@as(f32, 1e-6), dc.bridge_rms_norm_eps);
    try testing.expectEqual(@as(?u32, null), dc.hopForStage(0));
    try testing.expectEqual(@as(?u32, 0), dc.hopForStage(1));
    try testing.expectEqual(@as(?u32, 1), dc.hopForStage(2));

    // When neither `mask_token_id` nor `dspark_noise_token_id` is set, default falls back to 128815;
    // explicit `dspine2_config.mask_token_id` overrides `text_config.dspark_noise_token_id`.
    const default_mask_json =
        \\{"architectures": ["DeepseekV4DSpine2DraftModel"], "model_type": "deepseek_v41", "dspine2_config": {"arch": "deepseek_v4_dspine2"}}
    ;
    const dc_def = try DSpine2Config.parse(testing.allocator, default_mask_json);
    try testing.expectEqual(@as(u32, 128815), dc_def.mask_token_id);
    const override_mask_json =
        \\{"architectures": ["DeepseekV4DSpine2DraftModel"], "model_type": "deepseek_v41", "text_config": {"dspark_noise_token_id": 128799}, "dspine2_config": {"arch": "deepseek_v4_dspine2", "mask_token_id": 42}}
    ;
    const dc_ovr = try DSpine2Config.parse(testing.allocator, override_mask_json);
    try testing.expectEqual(@as(u32, 42), dc_ovr.mask_token_id);

    // Compatible with both EXL3 and Native FP8 targets via draftStageConfig
    var exl3_target: Config = .{};
    exl3_target.format = .exl3;
    try dc.validateAgainstTarget(&exl3_target);
    const stage_c = dc.draftStageConfig(&exl3_target);
    try testing.expectEqual(cfg.Format.release_fp8, stage_c.format);
    try testing.expectEqual(@as(u32, 128), stage_c.dspark_experts);
    try testing.expectEqual(@as(u32, 3), stage_c.dspark_topk);
    try testing.expectEqual(@as(u32, 8), stage_c.dspark_block);
    try testing.expectEqual(@as(u32, 128799), stage_c.dspark_noise_token);
    try testing.expectEqualSlices(u32, &.{ 21, 37, 38, 39 }, stage_c.dspark_targets.items());
}

test "dspine2 config: alibi slopes and fp32 control collapsing match Tencent/DSpine" {
    var slopes: [8]f32 = undefined;
    buildAlibiSlopes(8, &slopes);
    try testing.expectEqualSlices(f32, &.{ 0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0 }, &slopes);

    // Folded [2]
    var out2: [2]f32 = undefined;
    try collapseControlF32(&.{ 0.25, 0.5 }, &.{2}, 1, &out2);
    try testing.expectEqualSlices(f32, &.{ 0.25, 0.5 }, &out2);

    // Padded [4, 2] -> mean over axis 0
    const padded = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try collapseControlF32(&padded, &.{ 4, 2 }, 1, &out2);
    try testing.expectApproxEqAbs(@as(f32, 4.0), out2[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 5.0), out2[1], 1e-6);
}
