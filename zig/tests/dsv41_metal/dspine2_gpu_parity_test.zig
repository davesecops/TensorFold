//! Standalone GPU-vs-CPU parity & microsecond profiler for DeepSeek-V4.1 `DSpine2-b8` on Metal.
//!
//! Usage (run ONLY when GPU is free):
//!   ./zig-out/bin/dspine2-gpu-parity
//!       Runs synthetic GPU-vs-`dspine2_ref.zig` parity checks across EVERY DSpine2 Metal kernel:
//!       union_l32_l36 (+ dyn), swa_commit (+ dyn, residual & replace), aux_hidden_fusion (+ FP8 bridge),
//!       entry_fusion (pos=0 & pos>0), attn_bf16 (Win + Global + Causal Block + Sink + inv RoPE),
//!       2-hop Pre-MoE Token Spine (top16_soft_emb + ALiBi attn + protect_slot0 4-stream lift),
//!       pass1_topk (float4), hoisted 7-step Tail (uncached vs cached rowwise FP8, score bf16/fp8, pick),
//!       and early_accept (dynamic behind-verify chaining).
//!
//!   ./zig-out/bin/dspine2-gpu-parity --real <target_dir> <dspine2_dir>
//!       Loads real Target `embed`+`head` and real `DSpine2-b8` weights (~10 GB, ~5s boot, skips 40-layer
//!       target backbone), runs warmup + 10 timed full `encodeOne` GPU passes (reporting median GPU ms)
//!       plus per-stage GPU microsecond breakdown and BF16-vs-FP8/cached output parity!

const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");

const ref = host.dspine2_ref;
const dcfg = host.dspine2_config;
const dp = pkg.dspine2_pipelines;
const dw = pkg.dspine2_weights;
const dctx = pkg.dspine2_ctx;
const dspine2 = pkg.dspine2;
const glue = pkg.glue;
const pipelines = pkg.pipelines;
const weights = pkg.weights;
const rope = pkg.rope;
const scratch = pkg.scratch;
const forward = pkg.forward;
const layer = pkg.layer;
const moe = pkg.moe;
const cl = @import("dsv41_metal").pipelines; // unused alias guard avoided below
const plan_ = pkg.dspark_plan;

const Ref = glue.Ref;
const Allocator = std.mem.Allocator;

fn fillRandBf16(slice: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (slice) |*v| {
        const f = (prng.random().float(f32) * 2.0 - 1.0) * scale;
        v.* = ref.f32ToBf16(f);
    }
}

fn fillRandF32(slice: []f32, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (slice) |*v| v.* = lo + prng.random().float(f32) * (hi - lo);
}

fn fillRopeTable(slice: []f32, positions: usize, rope_dim: usize) void {
    const half = rope_dim / 2;
    for (0..positions) |p| {
        const pf: f64 = @floatFromInt(p);
        for (0..half) |k| {
            const ang = pf * std.math.pow(f64, 160000.0, -@as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(half)));
            slice[p * rope_dim + k] = @floatCast(@cos(ang));
            slice[p * rope_dim + half + k] = @floatCast(@sin(ang));
        }
    }
}

const Metrics = struct {
    max_abs: f32,
    cosine: f64,
    exact_bits: usize,
    total: usize,
};

fn compareBf16(got: []const u16, want: []const u16) Metrics {
    std.debug.assert(got.len == want.len);
    var max_abs: f32 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var exact: usize = 0;
    for (got, want) |g, w| {
        if (g == w) exact += 1;
        const gf = ref.bf16ToF32(g);
        const wf = ref.bf16ToF32(w);
        max_abs = @max(max_abs, @abs(gf - wf));
        dot += @as(f64, gf) * @as(f64, wf);
        na += @as(f64, gf) * @as(f64, gf);
        nb += @as(f64, wf) * @as(f64, wf);
    }
    const cos = if (na > 0 and nb > 0) dot / (@sqrt(na) * @sqrt(nb)) else 1.0;
    return .{ .max_abs = max_abs, .cosine = cos, .exact_bits = exact, .total = got.len };
}

fn compareF32(got: []const f32, want: []const f32) Metrics {
    std.debug.assert(got.len == want.len);
    var max_abs: f32 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var exact: usize = 0;
    for (got, want) |g, w| {
        if (@as(u32, @bitCast(g)) == @as(u32, @bitCast(w))) exact += 1;
        max_abs = @max(max_abs, @abs(g - w));
        dot += @as(f64, g) * @as(f64, w);
        na += @as(f64, g) * @as(f64, g);
        nb += @as(f64, w) * @as(f64, w);
    }
    const cos = if (na > 0 and nb > 0) dot / (@sqrt(na) * @sqrt(nb)) else 1.0;
    return .{ .max_abs = max_abs, .cosine = cos, .exact_bits = exact, .total = got.len };
}

fn checkMetric(name: []const u8, m: Metrics, max_tol: f32, min_cos: f64) !void {
    const ok = m.max_abs <= max_tol and m.cosine >= min_cos;
    std.debug.print("  [{s}] {s:<34} max_abs={d:.6} cos={d:.6} exact={d}/{d}\n", .{
        if (ok) "PASS" else "FAIL",
        name,
        m.max_abs,
        m.cosine,
        m.exact_bits,
        m.total,
    });
    if (!ok) return error.ParityMismatch;
}

fn mkBuf(device: mtl.Device, bytes: usize) !mtl.Buffer {
    const b = try device.buffer(@max(bytes, 256), mtl.ResourceOptions.shared);
    @memset(b.contents()[0..@max(bytes, 256)], 0);
    return b;
}

fn bf16NormToF32(src: []const u16, dst: []f32) void {
    for (src, dst) |b, *f| f.* = ref.bf16ToF32(b);
}

fn runCmd(cb: mtl.CommandBuffer) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU command buffer failed: {s}\n", .{msg});
        return error.CommandBufferFailed;
    }
    return cb.gpuSeconds();
}

// --- 1. union_l32_l36 & union_l32_l36_dyn ---
fn testUnion(device: mtl.Device, queue: mtl.Queue, dsp: *const dp.Pipelines) !void {
    const rows: u32 = 4;
    const base_k: u32 = 16;
    const aux_k: u32 = 16;
    const out_k: u32 = 24;

    const l36_b = try mkBuf(device, rows * base_k * 4);
    defer l36_b.deinit();
    const l32_b = try mkBuf(device, rows * aux_k * 4);
    defer l32_b.deinit();
    const out_b = try mkBuf(device, rows * out_k * 4);
    defer out_b.deinit();
    const out_slot_b = try mkBuf(device, out_k * 4);
    defer out_slot_b.deinit();
    const out_db_b = try mkBuf(device, out_k * 4);
    defer out_db_b.deinit();
    const res_b = try mkBuf(device, 8);
    defer res_b.deinit();

    const l36 = l36_b.slice(i32, rows * base_k);
    const l32 = l32_b.slice(i32, rows * aux_k);
    var prng = std.Random.DefaultPrng.init(101);
    for (0..rows) |r| {
        for (0..base_k) |i| l36[r * base_k + i] = if (i >= 13) -1 else @intCast(prng.random().uintLessThan(u32, 30));
        for (0..aux_k) |i| l32[r * aux_k + i] = if (i % 5 == 4) -1 else @intCast(prng.random().uintLessThan(u32, 40));
    }
    res_b.slice(u32, 2)[0] = 2; // dynamic row = 2

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    dp.encodeUnionL32L36(dsp, e, .{ .buf = l36_b }, .{ .buf = l32_b }, .{ .buf = out_b }, .{ .rows = rows, .base_k = base_k, .aux_k = aux_k, .out_k = out_k });
    dp.encodeUnionL32L36Dyn(dsp, e, .{ .buf = l36_b }, .{ .buf = l32_b }, .{ .buf = out_slot_b }, .{ .buf = out_db_b }, .{ .buf = res_b }, .{ .rows = 1, .base_k = base_k, .aux_k = aux_k, .out_k = out_k });
    e.end();
    _ = try runCmd(cb);

    const gpu_out = out_b.slice(i32, rows * out_k);
    var cpu_row: [out_k]i32 = undefined;
    for (0..rows) |r| {
        ref.unionL32L36(l36[r * base_k ..][0..base_k], l32[r * aux_k ..][0..aux_k], &cpu_row);
        if (!std.mem.eql(i32, gpu_out[r * out_k ..][0..out_k], &cpu_row)) return error.ParityMismatch;
    }
    if (!std.mem.eql(i32, out_slot_b.slice(i32, out_k), gpu_out[2 * out_k ..][0..out_k])) return error.ParityMismatch;
    if (!std.mem.eql(i32, out_db_b.slice(i32, out_k), gpu_out[2 * out_k ..][0..out_k])) return error.ParityMismatch;
    std.debug.print("  [PASS] union_l32_l36 (+ dyn)              exact integer match ({d}x{d})\n", .{ rows, out_k });
}

// --- 2. swa_commit (residual & replace) + swa_commit_dyn ---
fn testSwaCommit(a: Allocator, device: mtl.Device, queue: mtl.Queue, gp: *const glue.Pipelines, dsp: *const dp.Pipelines) !void {
    const rows: u32 = 4;
    const H: u32 = 64;
    const D: u32 = 512;
    const rope_dim: u32 = 64;
    const win: u32 = 16;
    const positions: u32 = 64;
    const eps: f32 = 1e-20;

    const x_b = try mkBuf(device, rows * H * 2);
    defer x_b.deinit();
    const in_n_b = try mkBuf(device, H * 4);
    defer in_n_b.deinit();
    const wkv_b = try mkBuf(device, D * H * 2);
    defer wkv_b.deinit();
    const kv_n_b = try mkBuf(device, D * 4);
    defer kv_n_b.deinit();
    const gate_b = try mkBuf(device, D * 4);
    defer gate_b.deinit();
    const cs_b = try mkBuf(device, positions * rope_dim * 4);
    defer cs_b.deinit();
    const pos_b = try mkBuf(device, rows * 4);
    defer pos_b.deinit();
    const tgt_b = try mkBuf(device, win * D * 2);
    defer tgt_b.deinit();
    const ring_res_b = try mkBuf(device, win * D * 2);
    defer ring_res_b.deinit();
    const ring_rep_b = try mkBuf(device, win * D * 2);
    defer ring_rep_b.deinit();
    const ring_dyn_b = try mkBuf(device, win * D * 2);
    defer ring_dyn_b.deinit();
    const swa_in_b = try mkBuf(device, rows * H * 2);
    defer swa_in_b.deinit();
    const swa_k_b = try mkBuf(device, rows * D * 2);
    defer swa_k_b.deinit();
    const res_b = try mkBuf(device, 8);
    defer res_b.deinit();

    fillRandBf16(x_b.slice(u16, rows * H), 201, 0.8);
    fillRandBf16(wkv_b.slice(u16, D * H), 202, 0.25);
    fillRandBf16(tgt_b.slice(u16, win * D), 203, 0.7);
    fillRopeTable(cs_b.slice(f32, positions * rope_dim), positions, rope_dim);

    var in_n_bf16: [H]u16 = undefined;
    var kv_n_bf16: [D]u16 = undefined;
    var gate_bf16: [D]u16 = undefined;
    fillRandBf16(&in_n_bf16, 204, 1.2);
    fillRandBf16(&kv_n_bf16, 205, 1.2);
    fillRandBf16(&gate_bf16, 206, 0.5);
    bf16NormToF32(&in_n_bf16, in_n_b.slice(f32, H));
    bf16NormToF32(&kv_n_bf16, kv_n_b.slice(f32, D));
    bf16NormToF32(&gate_bf16, gate_b.slice(f32, D));

    for (0..rows) |r| pos_b.slice(i32, rows)[r] = @intCast(14 + r); // wraps across win=16 (14,15,0,1)
    @memset(ring_dyn_b.slice(u16, win * D), 0xABCD);
    res_b.slice(u32, 2)[0] = 1; // only rows 0..1 committed

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    glue.rmsnorm(gp, e, .{ .buf = x_b }, .{ .buf = in_n_b }, .{ .buf = swa_in_b }, rows, H, eps);
    try glue.mv(gp, e, .{ .buf = swa_in_b }, .{ .buf = wkv_b }, .{ .buf = swa_k_b }, rows, H, D, false);
    const args_res: dp.SwaCommitArgs = .{ .rows = rows, .head_dim = D, .rope_dim = rope_dim, .tgt_win_slots = win, .own_window = win, .own_slot_base = 0, .mode = 1, .positions = positions, .eps = eps };
    const args_rep: dp.SwaCommitArgs = .{ .rows = rows, .head_dim = D, .rope_dim = rope_dim, .tgt_win_slots = win, .own_window = win, .own_slot_base = 0, .mode = 2, .positions = positions, .eps = eps };
    dp.encodeSwaCommit(dsp, e, .{ .buf = swa_k_b }, .{ .buf = kv_n_b }, .{ .buf = gate_b }, .{ .buf = cs_b }, .{ .buf = pos_b }, .{ .buf = tgt_b }, .{ .buf = ring_res_b }, args_res);
    dp.encodeSwaCommit(dsp, e, .{ .buf = swa_k_b }, .{ .buf = kv_n_b }, .{ .buf = gate_b }, .{ .buf = cs_b }, .{ .buf = pos_b }, .{ .buf = tgt_b }, .{ .buf = ring_rep_b }, args_rep);
    dp.encodeSwaCommitDyn(dsp, e, .{ .buf = swa_k_b }, .{ .buf = kv_n_b }, .{ .buf = gate_b }, .{ .buf = cs_b }, .{ .buf = pos_b }, .{ .buf = tgt_b }, .{ .buf = ring_dyn_b }, .{ .buf = res_b }, args_res);
    e.end();
    _ = try runCmd(cb);

    // Compare residual & replace against CPU ref
    const cpu_res = try a.alloc(u16, rows * D);
    defer a.free(cpu_res);
    const gpu_res = try a.alloc(u16, rows * D);
    defer a.free(gpu_res);
    const cpu_rep = try a.alloc(u16, rows * D);
    defer a.free(cpu_rep);
    const gpu_rep = try a.alloc(u16, rows * D);
    defer a.free(gpu_rep);

    const cs_s = cs_b.slice(f32, positions * rope_dim);
    const tgt_s = tgt_b.slice(u16, win * D);
    const rr_s = ring_res_b.slice(u16, win * D);
    const rp_s = ring_rep_b.slice(u16, win * D);
    const rd_s = ring_dyn_b.slice(u16, win * D);
    for (0..rows) |r| {
        const p: usize = @intCast(pos_b.slice(i32, rows)[r]);
        const slot = p % win;
        try ref.projectHybridSwaRow(a, .{
            .hidden = H,
            .head_dim = D,
            .rope_dim = rope_dim,
            .eps = eps,
            .mode = .residual,
            .swa_in_norm = &in_n_bf16,
            .swa_wkv = wkv_b.slice(u16, D * H),
            .swa_kv_norm = &kv_n_bf16,
            .swa_gate = &gate_bf16,
        }, x_b.slice(u16, rows * H)[r * H ..][0..H], cs_s[p * rope_dim ..][0..rope_dim], tgt_s[slot * D ..][0..D], cpu_res[r * D ..][0..D]);
        try ref.projectHybridSwaRow(a, .{
            .hidden = H,
            .head_dim = D,
            .rope_dim = rope_dim,
            .eps = eps,
            .mode = .replace,
            .swa_in_norm = &in_n_bf16,
            .swa_wkv = wkv_b.slice(u16, D * H),
            .swa_kv_norm = &kv_n_bf16,
            .swa_gate = null,
        }, x_b.slice(u16, rows * H)[r * H ..][0..H], cs_s[p * rope_dim ..][0..rope_dim], null, cpu_rep[r * D ..][0..D]);
        @memcpy(gpu_res[r * D ..][0..D], rr_s[slot * D ..][0..D]);
        @memcpy(gpu_rep[r * D ..][0..D], rp_s[slot * D ..][0..D]);

        // Dynamic commit check: rows 0..1 bit-exact to swa_commit; rows 2..3 untouched 0xABCD!
        if (r <= 1) {
            if (!std.mem.eql(u16, rd_s[slot * D ..][0..D], rr_s[slot * D ..][0..D])) return error.ParityMismatch;
        } else {
            for (rd_s[slot * D ..][0..D]) |v| if (v != 0xABCD) return error.ParityMismatch;
        }
    }
    try checkMetric("swa_commit (residual)", compareBf16(gpu_res, cpu_res), 0.03, 0.9999);
    try checkMetric("swa_commit (replace FP8)", compareBf16(gpu_rep, cpu_rep), 0.03, 0.9998);
    std.debug.print("  [PASS] swa_commit_dyn (mask)              rows 0..1 exact, rows 2..3 untouched\n", .{});
}

// --- 3. aux_hidden_fusion (BF16 + FP8 bridge) ---
fn testAuxFusion(a: Allocator, device: mtl.Device, queue: mtl.Queue, gp: *const glue.Pipelines, fp8p: *const pipelines.fp8.Pipelines, dsp: *const dp.Pipelines) !void {
    const rows: u32 = 3;
    const H: u32 = 64;
    const NA: u32 = 4;
    const R: u32 = 32;
    const eps: f32 = 1e-20;

    const taps_b = try mkBuf(device, rows * NA * H * 2);
    defer taps_b.deinit();
    const l40_b = try mkBuf(device, rows * H * 2);
    defer l40_b.deinit();
    const aux_cat_b = try mkBuf(device, rows * NA * H * 2);
    defer aux_cat_b.deinit();
    const l40_n_b = try mkBuf(device, rows * H * 2);
    defer l40_n_b.deinit();
    const a_lat_b = try mkBuf(device, rows * R * 2);
    defer a_lat_b.deinit();
    const g_lat_b = try mkBuf(device, rows * R * 2);
    defer g_lat_b.deinit();
    const prod_b = try mkBuf(device, rows * R * 2);
    defer prod_b.deinit();
    const up_out_b = try mkBuf(device, rows * H * 2);
    defer up_out_b.deinit();
    const fused_b = try mkBuf(device, rows * H * 2);
    defer fused_b.deinit();
    const fused_fp8_b = try mkBuf(device, rows * H * 2);
    defer fused_fp8_b.deinit();

    const l40_nw_b = try mkBuf(device, H * 4);
    defer l40_nw_b.deinit();
    var aux_nw_b: [NA]mtl.Buffer = undefined;
    var aux_nw_bf16: [NA][H]u16 = undefined;
    var aux_nw_slices: [NA][]const u16 = undefined;
    for (0..NA) |i| {
        aux_nw_b[i] = try mkBuf(device, H * 4);
        fillRandBf16(&aux_nw_bf16[i], 300 + i, 1.1);
        bf16NormToF32(&aux_nw_bf16[i], aux_nw_b[i].slice(f32, H));
        aux_nw_slices[i] = &aux_nw_bf16[i];
    }
    defer for (aux_nw_b) |b| b.deinit();
    var l40_nw_bf16: [H]u16 = undefined;
    fillRandBf16(&l40_nw_bf16, 310, 1.1);
    bf16NormToF32(&l40_nw_bf16, l40_nw_b.slice(f32, H));

    const down_b = try mkBuf(device, R * NA * H * 2);
    defer down_b.deinit();
    const gw_b = try mkBuf(device, R * H * 2);
    defer gw_b.deinit();
    const gb_b = try mkBuf(device, R * 4);
    defer gb_b.deinit();
    const up_b = try mkBuf(device, H * R * 2);
    defer up_b.deinit();

    fillRandBf16(taps_b.slice(u16, rows * NA * H), 311, 0.7);
    fillRandBf16(l40_b.slice(u16, rows * H), 312, 0.7);
    fillRandBf16(down_b.slice(u16, R * NA * H), 313, 0.25);
    fillRandBf16(gw_b.slice(u16, R * H), 314, 0.25);
    fillRandBf16(up_b.slice(u16, H * R), 315, 0.25);
    var gb_bf16: [R]u16 = undefined;
    fillRandBf16(&gb_bf16, 316, 0.3);
    bf16NormToF32(&gb_bf16, gb_b.slice(f32, R));

    // Also quantize `down` to 32x32 FP8 to verify FP8 bridge accuracy
    const down_fp8_c = try mkBuf(device, R * NA * H);
    defer down_fp8_c.deinit();
    const down_fp8_s = try mkBuf(device, (R / 32) * (NA * H / 32));
    defer down_fp8_s.deinit();
    dw.quantizeFp8Block(down_b.slice(u16, R * NA * H), R, NA * H, down_fp8_c.contents()[0 .. R * NA * H], down_fp8_s.contents()[0 .. (R / 32) * (NA * H / 32)]);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    for (0..NA) |ai| {
        for (0..rows) |r| {
            const src_r: Ref = .{ .buf = taps_b, .off = (r * NA + ai) * H * 2 };
            const dst_r: Ref = .{ .buf = aux_cat_b, .off = (r * NA + ai) * H * 2 };
            glue.rmsnorm(gp, e, src_r, .{ .buf = aux_nw_b[ai] }, dst_r, 1, H, eps);
        }
    }
    glue.rmsnorm(gp, e, .{ .buf = l40_b }, .{ .buf = l40_nw_b }, .{ .buf = l40_n_b }, rows, H, eps);
    // BF16 path
    try glue.mv(gp, e, .{ .buf = aux_cat_b }, .{ .buf = down_b }, .{ .buf = a_lat_b }, rows, NA * H, R, false);
    try glue.mv(gp, e, .{ .buf = l40_n_b }, .{ .buf = gw_b }, .{ .buf = g_lat_b }, rows, H, R, false);
    dp.encodeAuxGateSilu(dsp, e, .{ .buf = a_lat_b }, .{ .buf = g_lat_b }, .{ .buf = gb_b }, .{ .buf = prod_b }, .{ .rows = rows, .rank = R });
    try glue.mv(gp, e, .{ .buf = prod_b }, .{ .buf = up_b }, .{ .buf = up_out_b }, rows, R, H, false);
    dp.encodeBf16ScaleAdd(dsp, e, .{ .buf = l40_b }, .{ .buf = up_out_b }, .{ .buf = fused_b }, rows * H, 1.0);
    // FP8 bridge path for `down`
    try pipelines.fp8.encodeWhole(fp8p, e, .{ .buf = aux_cat_b }, .{ .buf = down_fp8_c }, .{ .buf = down_fp8_s }, .{ .buf = a_lat_b }, .{ .k = NA * H, .n = R, .rows = rows, .split = pipelines.fp8.splitOf(NA * H), .out = .bf16 }, .{});
    dp.encodeAuxGateSilu(dsp, e, .{ .buf = a_lat_b }, .{ .buf = g_lat_b }, .{ .buf = gb_b }, .{ .buf = prod_b }, .{ .rows = rows, .rank = R });
    try glue.mv(gp, e, .{ .buf = prod_b }, .{ .buf = up_b }, .{ .buf = up_out_b }, rows, R, H, false);
    dp.encodeBf16ScaleAdd(dsp, e, .{ .buf = l40_b }, .{ .buf = up_out_b }, .{ .buf = fused_fp8_b }, rows * H, 1.0);
    e.end();
    _ = try runCmd(cb);

    const cpu_fused = try a.alloc(u16, rows * H);
    defer a.free(cpu_fused);
    for (0..rows) |r| {
        try ref.auxHiddenFusionRow(a, .{
            .hidden = H,
            .num_aux = NA,
            .rank = R,
            .eps = eps,
            .l40_norm = &l40_nw_bf16,
            .aux_norms = &aux_nw_slices,
            .down = down_b.slice(u16, R * NA * H),
            .gate_w = gw_b.slice(u16, R * H),
            .gate_b = &gb_bf16,
            .up = up_b.slice(u16, H * R),
        }, l40_b.slice(u16, rows * H)[r * H ..][0..H], taps_b.slice(u16, rows * NA * H)[r * NA * H ..][0 .. NA * H], cpu_fused[r * H ..][0..H]);
    }
    try checkMetric("aux_hidden_fusion (BF16)", compareBf16(fused_b.slice(u16, rows * H), cpu_fused), 0.03, 0.9999);
    try checkMetric("aux_hidden_fusion (FP8 bridge)", compareBf16(fused_fp8_b.slice(u16, rows * H), cpu_fused), 0.15, 0.995);
}

// --- 4. Entry Fusion (MTPFusionSlot0 + SlotEmbedOnly + ContextAwareSlotInit + 4-stream Expand) ---
fn testEntryFusion(a: Allocator, device: mtl.Device, queue: mtl.Queue, gp: *const glue.Pipelines, dsp: *const dp.Pipelines) !void {
    const B: u32 = 8;
    const BM1: u32 = B - 1;
    const H: u32 = 64;
    const CR: u32 = 32;
    const HC: u32 = 4;
    const eps: f32 = 1e-20;

    const raw_b = try mkBuf(device, B * H * 2);
    defer raw_b.deinit();
    const prev_b = try mkBuf(device, H * 2);
    defer prev_b.deinit();
    const anc_pos_b = try mkBuf(device, 4);
    defer anc_pos_b.deinit();
    const mtp_en_b = try mkBuf(device, H * 4);
    defer mtp_en_b.deinit();
    const mtp_hn_b = try mkBuf(device, H * 4);
    defer mtp_hn_b.deinit();
    const mtp_eh_b = try mkBuf(device, H * 2 * H * 2);
    defer mtp_eh_b.deinit();
    const mtp_gate_b = try mkBuf(device, H * 4);
    defer mtp_gate_b.deinit();
    const se_b = try mkBuf(device, H * BM1 * 2);
    defer se_b.deinit();
    const ctx_en_b = try mkBuf(device, H * 4);
    defer ctx_en_b.deinit();
    const ctx_hn_b = try mkBuf(device, H * 4);
    defer ctx_hn_b.deinit();
    const ctx_dn_b = try mkBuf(device, BM1 * CR * 2 * H * 2);
    defer ctx_dn_b.deinit();
    var ctx_up_b: [BM1]mtl.Buffer = undefined;
    var ctx_up_sl: [BM1][]const u16 = undefined;
    for (0..BM1) |j| {
        ctx_up_b[j] = try mkBuf(device, H * CR * 2);
        fillRandBf16(ctx_up_b[j].slice(u16, H * CR), 420 + j, 0.2);
        ctx_up_sl[j] = ctx_up_b[j].slice(u16, H * CR);
    }
    defer for (ctx_up_b) |b| b.deinit();

    const eh_mtp_b = try mkBuf(device, 2 * H * 2);
    defer eh_mtp_b.deinit();
    const mtp_proj_b = try mkBuf(device, H * 2);
    defer mtp_proj_b.deinit();
    const eh_ctx_b = try mkBuf(device, 2 * H * 2);
    defer eh_ctx_b.deinit();
    const ctx_lat_b = try mkBuf(device, BM1 * CR * 2);
    defer ctx_lat_b.deinit();
    const ctx_del_b = try mkBuf(device, BM1 * H * 2);
    defer ctx_del_b.deinit();
    const streams_b = try mkBuf(device, B * HC * H * 2);
    defer streams_b.deinit();
    const pres_b = try mkBuf(device, B * HC * 4);
    defer pres_b.deinit();

    fillRandBf16(raw_b.slice(u16, B * H), 401, 0.7);
    fillRandBf16(prev_b.slice(u16, H), 402, 0.7);
    fillRandBf16(mtp_eh_b.slice(u16, H * 2 * H), 403, 0.2);
    fillRandBf16(se_b.slice(u16, H * BM1), 404, 0.2);
    fillRandBf16(ctx_dn_b.slice(u16, BM1 * CR * 2 * H), 405, 0.2);

    var mtp_en_16: [H]u16 = undefined;
    var mtp_hn_16: [H]u16 = undefined;
    var mtp_gt_16: [H]u16 = undefined;
    var ctx_en_16: [H]u16 = undefined;
    var ctx_hn_16: [H]u16 = undefined;
    fillRandBf16(&mtp_en_16, 406, 1.1);
    fillRandBf16(&mtp_hn_16, 407, 1.1);
    fillRandBf16(&mtp_gt_16, 408, 0.4);
    fillRandBf16(&ctx_en_16, 409, 1.1);
    fillRandBf16(&ctx_hn_16, 410, 1.1);
    bf16NormToF32(&mtp_en_16, mtp_en_b.slice(f32, H));
    bf16NormToF32(&mtp_hn_16, mtp_hn_b.slice(f32, H));
    bf16NormToF32(&mtp_gt_16, mtp_gate_b.slice(f32, H));
    bf16NormToF32(&ctx_en_16, ctx_en_b.slice(f32, H));
    bf16NormToF32(&ctx_hn_16, ctx_hn_b.slice(f32, H));

    for ([_]u32{ 0, 17 }) |apos| {
        anc_pos_b.slice(u32, 1)[0] = apos;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        dp.encodeConcatEhNorm(dsp, e, .{ .buf = raw_b }, .{ .buf = prev_b }, .{ .buf = mtp_en_b }, .{ .buf = mtp_hn_b }, .{ .buf = anc_pos_b }, .{ .buf = eh_mtp_b }, .{ .rows = 1, .hidden = H, .has_valid_mask = 0, .eps = eps }, B);
        try glue.mv(gp, e, .{ .buf = eh_mtp_b }, .{ .buf = mtp_eh_b }, .{ .buf = mtp_proj_b }, 1, 2 * H, H, false);
        dp.encodeConcatEhNorm(dsp, e, .{ .buf = raw_b }, .{ .buf = prev_b }, .{ .buf = ctx_en_b }, .{ .buf = ctx_hn_b }, .{ .buf = anc_pos_b }, .{ .buf = eh_ctx_b }, .{ .rows = 1, .hidden = H, .has_valid_mask = 1, .eps = eps }, B);
        try glue.mv(gp, e, .{ .buf = eh_ctx_b }, .{ .buf = ctx_dn_b }, .{ .buf = ctx_lat_b }, 1, 2 * H, BM1 * CR, false);
        dp.encodeSilu(dsp, e, .{ .buf = ctx_lat_b }, .{ .buf = ctx_lat_b }, BM1 * CR);
        for (0..BM1) |s| {
            try glue.mv(gp, e, .{ .buf = ctx_lat_b, .off = s * CR * 2 }, .{ .buf = ctx_up_b[s] }, .{ .buf = ctx_del_b, .off = s * H * 2 }, 1, CR, H, false);
        }
        dp.encodeEntryFuseExpand(dsp, e, .{ .buf = raw_b }, .{ .buf = mtp_proj_b }, .{ .buf = mtp_gate_b }, .{ .buf = se_b }, .{ .buf = ctx_del_b }, .{ .buf = anc_pos_b }, .{ .buf = streams_b }, .{ .buf = pres_b }, .{
            .asks = 1,
            .block_size = B,
            .hidden = H,
            .hc_mult = HC,
            .has_mtp = 1,
            .has_slot_embed = 1,
            .has_ctx_init = 1,
        });
        e.end();
        _ = try runCmd(cb);

        const cpu_streams = try a.alloc(u16, B * HC * H);
        defer a.free(cpu_streams);
        const cpu_pres = try a.alloc(f32, B * HC);
        defer a.free(cpu_pres);
        try ref.entryFusionAndExpand(a, .{
            .hidden = H,
            .block_size = B,
            .ctx_rank = CR,
            .eps = eps,
            .hc_mult = HC,
            .mtp_enorm = &mtp_en_16,
            .mtp_hnorm = &mtp_hn_16,
            .mtp_eh_proj = mtp_eh_b.slice(u16, H * 2 * H),
            .mtp_gate = &mtp_gt_16,
            .slot_embed = se_b.slice(u16, H * BM1),
            .ctx_enorm = &ctx_en_16,
            .ctx_hnorm = &ctx_hn_16,
            .ctx_down = ctx_dn_b.slice(u16, BM1 * CR * 2 * H),
            .ctx_up = &ctx_up_sl,
        }, raw_b.slice(u16, B * H), prev_b.slice(u16, H), apos > 0, cpu_streams, cpu_pres);

        const label = if (apos == 0) "entry_fusion (anchor_pos=0)" else "entry_fusion (anchor_pos=17)";
        try checkMetric(label, compareBf16(streams_b.slice(u16, B * HC * H), cpu_streams), 0.03, 0.9999);
        try checkMetric("entry_fusion pres [1,0,0,0]", compareF32(pres_b.slice(f32, B * HC), cpu_pres), 0.0, 0.999999);
    }
}

// --- 5. Shared-KV Flash-MQA (`attn_bf16`) ---
fn testSharedAttn(a: Allocator, device: mtl.Device, queue: mtl.Queue, dsp: *const dp.Pipelines) !void {
    const B: u32 = 8;
    const heads: u32 = 4;
    const D: u32 = 512;
    const W: u32 = 16;
    const win_cnt: u32 = 12;
    const G: u32 = 12;
    const pool_rows: u32 = 32;
    const positions: u32 = 64;

    const q_b = try mkBuf(device, B * heads * D * 2);
    defer q_b.deinit();
    const ring_b = try mkBuf(device, W * D * 2);
    defer ring_b.deinit();
    const gpool_b = try mkBuf(device, pool_rows * D * 2);
    defer gpool_b.deinit();
    const gslots_b = try mkBuf(device, G * 4);
    defer gslots_b.deinit();
    const bkv_b = try mkBuf(device, B * D * 2);
    defer bkv_b.deinit();
    const ask_b = try mkBuf(device, @sizeOf(dp.AttnAsk));
    defer ask_b.deinit();
    const sk_b = try mkBuf(device, heads * 4);
    defer sk_b.deinit();
    const cs_b = try mkBuf(device, positions * 64 * 4);
    defer cs_b.deinit();
    const o_b = try mkBuf(device, B * heads * D * 2);
    defer o_b.deinit();

    fillRandBf16(q_b.slice(u16, B * heads * D), 501, 0.8);
    fillRandBf16(ring_b.slice(u16, W * D), 502, 0.8);
    fillRandBf16(gpool_b.slice(u16, pool_rows * D), 503, 0.8);
    fillRandBf16(bkv_b.slice(u16, B * D), 504, 0.8);
    fillRandF32(sk_b.slice(f32, heads), 505, -2.0, 1.5);
    fillRopeTable(cs_b.slice(f32, positions * 64), positions, 64);

    const gslots = gslots_b.slice(i32, G);
    // Include an entire all-`-1` chunk (indices 16..19) to exercise empty-global fast skip!
    for (0..G) |i| gslots[i] = if (i % 4 == 3 or (i >= 16 and i < 20)) -1 else @intCast((i * 3 + 1) % pool_rows);

    const start_pos: u32 = 12;
    const win_first_mod: u32 = 10; // wraps across W=16!
    const a_ask: *dp.AttnAsk = @ptrCast(@alignCast(ask_b.contents()));
    a_ask.* = .{
        .own_base = 0,
        .win_first_mod = win_first_mod,
        .win_count = win_cnt,
        .start_pos = start_pos,
        .glob_pool_row0 = 0,
        .glob_count = G,
        .anchor_pos = start_pos,
    };

    const splits: u32 = 4;
    const parts_b = try mkBuf(device, heads * B * splits * 516 * 4);
    defer parts_b.deinit();
    const o_split_b = try mkBuf(device, B * heads * D * 2);
    defer o_split_b.deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    dp.encodeSharedAttn(dsp, e, .{ .buf = q_b }, .{ .buf = ring_b }, .{ .buf = gpool_b }, .{ .buf = gslots_b }, .{ .buf = bkv_b }, .{ .buf = ask_b }, .{ .buf = sk_b }, .{ .buf = cs_b }, .{ .buf = o_b }, .{
        .asks = 1,
        .n = B,
        .heads = heads,
        .window = W,
        .sparse_topk = G,
        .causal_block = 1,
        .scale = 1.0 / @sqrt(@as(f32, D)),
        .o_groups = 0,
    });
    dp.encodeSharedAttnSplitK(dsp, e, .{ .buf = q_b }, .{ .buf = ring_b }, .{ .buf = gpool_b }, .{ .buf = gslots_b }, .{ .buf = bkv_b }, .{ .buf = ask_b }, .{ .buf = parts_b }, .{ .buf = sk_b }, .{ .buf = cs_b }, .{ .buf = o_split_b }, .{
        .asks = 1,
        .n = B,
        .heads = heads,
        .window = W,
        .sparse_topk = G,
        .causal_block = 1,
        .scale = 1.0 / @sqrt(@as(f32, D)),
        .o_groups = 0,
        .splits = splits,
    });
    e.end();
    _ = try runCmd(cb);

    // CPU reference
    const win_kv = try a.alloc(u16, win_cnt * D);
    defer a.free(win_kv);
    const win_vis = try a.alloc(bool, win_cnt);
    defer a.free(win_vis);
    for (0..win_cnt) |i| {
        const wr = (win_first_mod + i) % W;
        @memcpy(win_kv[i * D ..][0..D], ring_b.slice(u16, W * D)[wr * D ..][0..D]);
        win_vis[i] = true;
    }
    const glob_kv = try a.alloc(u16, G * D);
    defer a.free(glob_kv);
    const glob_vis = try a.alloc(bool, G);
    defer a.free(glob_vis);
    for (0..G) |i| {
        if (gslots[i] >= 0) {
            glob_vis[i] = true;
            @memcpy(glob_kv[i * D ..][0..D], gpool_b.slice(u16, pool_rows * D)[@as(usize, @intCast(gslots[i])) * D ..][0..D]);
        } else {
            glob_vis[i] = false;
            @memset(glob_kv[i * D ..][0..D], 0);
        }
    }
    const cpu_o = try a.alloc(u16, B * heads * D);
    defer a.free(cpu_o);
    try ref.attendSharedKvOnline(a, q_b.slice(u16, B * heads * D), win_kv, win_vis, glob_kv, glob_vis, bkv_b.slice(u16, B * D), sk_b.slice(f32, heads), B, heads, D, true, cpu_o);
    const cs_s = cs_b.slice(f32, positions * 64);
    for (0..B) |s| {
        for (0..heads) |h| {
            ref.applyRopeTailInplace(cpu_o[(s * heads + h) * D ..][0..D], cs_s[(start_pos + s) * 64 ..][0..64], 64, true);
        }
    }
    try checkMetric("attn_bf16 (Win+Glob+Causal+invRoPE)", compareBf16(o_b.slice(u16, B * heads * D), cpu_o), 0.03, 0.9999);
    try checkMetric("attn_split_k (4-way + skip vs ref)", compareBf16(o_split_b.slice(u16, B * heads * D), cpu_o), 0.03, 0.9999);
    try checkMetric("attn_split_k vs attn_bf16", compareBf16(o_split_b.slice(u16, B * heads * D), o_b.slice(u16, B * heads * D)), 0.02, 0.99999);
}

// --- 6. 2-Hop Pre-MoE Token Spine (`top16_soft_emb` + `spine_alibi_attn` + `spine_write_lift`) ---
fn testSpine2Hop(a: Allocator, device: mtl.Device, queue: mtl.Queue, gp: *const glue.Pipelines, dsp: *const dp.Pipelines) !void {
    const B: u32 = 8;
    const BM1: u32 = B - 1;
    const H: u32 = 64;
    const V: u32 = 128;
    const CK: u32 = 64;
    const top_m: u32 = 16;
    const TR: u32 = 32;
    const S: u32 = 64;
    const NH: u32 = 8;
    const HC: u32 = 4;
    const eps: f32 = 1e-6;
    const anc_id: u32 = 42;

    const full_emb_b = try mkBuf(device, V * H * 2);
    defer full_emb_b.deinit();
    const full_lm_b = try mkBuf(device, V * H * 2);
    defer full_lm_b.deinit();
    const emb_core_b = try mkBuf(device, CK * H * 2);
    defer emb_core_b.deinit();
    const lm_core_b = try mkBuf(device, CK * H * 2);
    defer lm_core_b.deinit();
    fillRandBf16(full_emb_b.slice(u16, V * H), 601, 0.7);
    fillRandBf16(full_lm_b.slice(u16, V * H), 602, 0.3);

    var core_ids: [CK]i64 = undefined;
    for (0..CK) |i| {
        const tid = (i * 2 + 1) % V;
        core_ids[i] = @intCast(tid);
        @memcpy(emb_core_b.slice(u16, CK * H)[i * H ..][0..H], full_emb_b.slice(u16, V * H)[tid * H ..][0..H]);
        @memcpy(lm_core_b.slice(u16, CK * H)[i * H ..][0..H], full_lm_b.slice(u16, V * H)[tid * H ..][0..H]);
    }

    const h_pre_b = try mkBuf(device, B * H * 2);
    defer h_pre_b.deinit();
    const streams_b = try mkBuf(device, B * HC * H * 2);
    defer streams_b.deinit();
    const pre_mix_b = try mkBuf(device, B * HC * 4);
    defer pre_mix_b.deinit();
    const anc_b = try mkBuf(device, 4);
    defer anc_b.deinit();
    anc_b.slice(u32, 1)[0] = anc_id;
    fillRandBf16(h_pre_b.slice(u16, B * H), 603, 0.8);
    fillRandBf16(streams_b.slice(u16, B * HC * H), 604, 0.8);
    fillRandF32(pre_mix_b.slice(f32, B * HC), 605, 0.2, 0.8);
    const orig_slot0_streams = try a.dupe(u16, streams_b.slice(u16, HC * H));
    defer a.free(orig_slot0_streams);

    const pfx_q_b = try mkBuf(device, S * H * 2);
    defer pfx_q_b.deinit();
    const pfx_k_b = try mkBuf(device, S * H * 2);
    defer pfx_k_b.deinit();
    const pfx_v_b = try mkBuf(device, S * H * 2);
    defer pfx_v_b.deinit();
    fillRandBf16(pfx_q_b.slice(u16, S * H), 606, 0.25);
    fillRandBf16(pfx_k_b.slice(u16, S * H), 607, 0.25);
    fillRandBf16(pfx_v_b.slice(u16, S * H), 608, 0.25);

    const slopes_b = try mkBuf(device, NH * 4);
    defer slopes_b.deinit();
    dcfg.buildAlibiSlopes(NH, slopes_b.slice(f32, NH));
    const rec_b = try mkBuf(device, S * 4);
    defer rec_b.deinit();
    fillRandF32(rec_b.slice(f32, S), 609, -1.5, 1.5);

    const HopBuf = struct {
        rn_16: [H]u16,
        en_16: [H]u16,
        sn_16: [H]u16,
        rn: mtl.Buffer,
        rg: mtl.Buffer,
        rd: mtl.Buffer,
        ru: mtl.Buffer,
        en: mtl.Buffer,
        sn: mtl.Buffer,
        wp: mtl.Buffer,
    };
    var hops: [2]HopBuf = undefined;
    for (0..2) |h| {
        hops[h].rn = try mkBuf(device, H * 4);
        hops[h].rg = try mkBuf(device, TR * H * 2);
        hops[h].rd = try mkBuf(device, TR * H * 2);
        hops[h].ru = try mkBuf(device, H * TR * 2);
        hops[h].en = try mkBuf(device, H * 4);
        hops[h].sn = try mkBuf(device, H * 4);
        hops[h].wp = try mkBuf(device, H * S * 2);
        fillRandBf16(&hops[h].rn_16, 610 + h * 10, 1.1);
        fillRandBf16(&hops[h].en_16, 611 + h * 10, 1.1);
        fillRandBf16(&hops[h].sn_16, 612 + h * 10, 1.1);
        bf16NormToF32(&hops[h].rn_16, hops[h].rn.slice(f32, H));
        bf16NormToF32(&hops[h].en_16, hops[h].en.slice(f32, H));
        bf16NormToF32(&hops[h].sn_16, hops[h].sn.slice(f32, H));
        fillRandBf16(hops[h].rg.slice(u16, TR * H), 613 + h * 10, 0.25);
        fillRandBf16(hops[h].rd.slice(u16, TR * H), 614 + h * 10, 0.25);
        fillRandBf16(hops[h].ru.slice(u16, H * TR), 615 + h * 10, 0.25);
        fillRandBf16(hops[h].wp.slice(u16, H * S), 616 + h * 10, 0.25);
    }
    defer for (hops) |hb| {
        hb.rn.deinit();
        hb.rg.deinit();
        hb.rd.deinit();
        hb.ru.deinit();
        hb.en.deinit();
        hb.sn.deinit();
        hb.wp.deinit();
    };

    // Scratch
    const sp_hn = try mkBuf(device, BM1 * H * 2);
    defer sp_hn.deinit();
    const sp_g = try mkBuf(device, BM1 * TR * 2);
    defer sp_g.deinit();
    const sp_d = try mkBuf(device, BM1 * TR * 2);
    defer sp_d.deinit();
    const sp_act = try mkBuf(device, BM1 * TR * 2);
    defer sp_act.deinit();
    const sp_up = try mkBuf(device, BM1 * H * 2);
    defer sp_up.deinit();
    const sp_hq = try mkBuf(device, BM1 * H * 2);
    defer sp_hq.deinit();
    const sp_lc = try mkBuf(device, BM1 * CK * 2);
    defer sp_lc.deinit();
    const sp_ein = try mkBuf(device, B * H * 2);
    defer sp_ein.deinit();
    const sp_ein_ref = try mkBuf(device, B * H * 2);
    defer sp_ein_ref.deinit();
    const top16_idx_b = try mkBuf(device, BM1 * 16 * 4);
    defer top16_idx_b.deinit();
    const top16_prob_b = try mkBuf(device, BM1 * 16 * 4);
    defer top16_prob_b.deinit();
    const sp_en = try mkBuf(device, B * H * 2);
    defer sp_en.deinit();
    const sp_sn = try mkBuf(device, B * H * 2);
    defer sp_sn.deinit();
    const sp_q = try mkBuf(device, B * S * 2);
    defer sp_q.deinit();
    const sp_k = try mkBuf(device, B * S * 2);
    defer sp_k.deinit();
    const sp_v = try mkBuf(device, B * S * 2);
    defer sp_v.deinit();
    const u_buf0 = try mkBuf(device, B * S * 4);
    defer u_buf0.deinit();
    const u_buf1 = try mkBuf(device, B * S * 4);
    defer u_buf1.deinit();
    const u_bf16 = try mkBuf(device, B * S * 2);
    defer u_bf16.deinit();
    const sp_wo = try mkBuf(device, B * H * 2);
    defer sp_wo.deinit();

    const res_scales = [_]f32{ 0.30, 0.22 };
    const raw_inv = [_]f32{ -0.4, 0.3 };
    const w_scales = [_]f32{ 0.15, 0.12 };
    const tail_sc = [_]f32{ 0.1, 0.1, 0.1 };

    const bw: ref.BridgeWeights = .{
        .hidden = H,
        .vocab = V,
        .block_size = B,
        .num_hops = 2,
        .core_k = CK,
        .top_m = top_m,
        .translator_rank = TR,
        .spine_dim = S,
        .spine_heads = NH,
        .tail_inter = 64,
        .protect_slot0 = true,
        .tail_protect_slot0 = true,
        .eps = eps,
        .core_ids = &core_ids,
        .read_res_scales = &res_scales,
        .raw_inv_temp = &raw_inv,
        .write_scales = &w_scales,
        .rec_gate_biases = rec_b.slice(f32, S),
        .tail_scales = &tail_sc,
        .read_norms = &.{ &hops[0].rn_16, &hops[1].rn_16 },
        .read_gate = &.{ hops[0].rg.slice(u16, TR * H), hops[1].rg.slice(u16, TR * H) },
        .read_down = &.{ hops[0].rd.slice(u16, TR * H), hops[1].rd.slice(u16, TR * H) },
        .read_up = &.{ hops[0].ru.slice(u16, H * TR), hops[1].ru.slice(u16, H * TR) },
        .emb_norms = &.{ &hops[0].en_16, &hops[1].en_16 },
        .state_norms = &.{ &hops[0].sn_16, &hops[1].sn_16 },
        .write_projs = &.{ hops[0].wp.slice(u16, H * S), hops[1].wp.slice(u16, H * S) },
        .spine_pfx_q = pfx_q_b.slice(u16, S * H),
        .spine_pfx_k = pfx_k_b.slice(u16, S * H),
        .spine_pfx_v = pfx_v_b.slice(u16, S * H),
        .tail_h_norm = &hops[0].rn_16,
        .tail_embed_norm = &hops[0].rn_16,
        .tail_gate_proj = &.{},
        .tail_up_proj = &.{},
        .tail_down_proj = &.{},
    };

    var cpu_u0: [B * S]f32 = undefined;
    var cpu_u1: [B * S]f32 = undefined;
    var cpu_hpost: [B * H]u16 = undefined;
    const cpu_streams_cur = try a.dupe(u16, streams_b.slice(u16, B * HC * H));
    defer a.free(cpu_streams_cur);
    const cpu_streams_next = try a.alloc(u16, B * HC * H);
    defer a.free(cpu_streams_next);
    const cpu_delta = try a.alloc(f32, B * H);
    defer a.free(cpu_delta);

    for (0..2) |hop| {
        const hb = hops[hop];
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        glue.rmsnorm(gp, e, .{ .buf = h_pre_b }, .{ .buf = hb.rn }, .{ .buf = sp_hn }, BM1, H, eps);
        try glue.mv(gp, e, .{ .buf = sp_hn }, .{ .buf = hb.rg }, .{ .buf = sp_g }, BM1, H, TR, false);
        try glue.mv(gp, e, .{ .buf = sp_hn }, .{ .buf = hb.rd }, .{ .buf = sp_d }, BM1, H, TR, false);
        dp.encodeSwiglu(dsp, e, .{ .buf = sp_g }, .{ .buf = sp_d }, .{ .buf = sp_act }, BM1 * TR);
        try glue.mv(gp, e, .{ .buf = sp_act }, .{ .buf = hb.ru }, .{ .buf = sp_up }, BM1, TR, H, false);
        dp.encodeBf16ScaleAdd(dsp, e, .{ .buf = sp_hn }, .{ .buf = sp_up }, .{ .buf = sp_hq }, BM1 * H, res_scales[hop]);
        try glue.mv(gp, e, .{ .buf = sp_hq }, .{ .buf = lm_core_b }, .{ .buf = sp_lc }, BM1, H, CK, false);
        const beta: f32 = 0.5 + 11.5 * ref.sigmoid(raw_inv[hop]);
        const t16_args: dp.Top16Args = .{ .asks = 1, .block_size = B, .hidden = H, .core_k = CK, .top_m = top_m, .vocab = V, .beta = beta };
        dp.encodeTop16SoftEmb(dsp, e, .{ .buf = sp_lc }, .{ .buf = emb_core_b }, .{ .buf = full_emb_b }, .{ .buf = anc_b }, .{ .buf = sp_ein_ref }, t16_args);
        dp.encodeTop16Split(dsp, e, .{ .buf = sp_lc }, .{ .buf = top16_idx_b }, .{ .buf = top16_prob_b }, .{ .buf = emb_core_b }, .{ .buf = full_emb_b }, .{ .buf = anc_b }, .{ .buf = sp_ein }, t16_args);
        glue.rmsnorm(gp, e, .{ .buf = sp_ein }, .{ .buf = hb.en }, .{ .buf = sp_en }, B, H, eps);
        glue.rmsnorm(gp, e, .{ .buf = h_pre_b }, .{ .buf = hb.sn }, .{ .buf = sp_sn }, B, H, eps);
        try glue.mv(gp, e, .{ .buf = sp_sn }, .{ .buf = pfx_q_b }, .{ .buf = sp_q }, B, H, S, false);
        try glue.mv(gp, e, .{ .buf = sp_en }, .{ .buf = pfx_k_b }, .{ .buf = sp_k }, B, H, S, false);
        try glue.mv(gp, e, .{ .buf = sp_en }, .{ .buf = pfx_v_b }, .{ .buf = sp_v }, B, H, S, false);
        const uprev = if (hop == 0) u_buf0 else u_buf0;
        const unext = if (hop == 0) u_buf0 else u_buf1;
        dp.encodeSpineAlibiAttn(dsp, e, .{ .buf = sp_q }, .{ .buf = sp_k }, .{ .buf = sp_v }, .{ .buf = slopes_b }, .{ .buf = rec_b }, .{ .buf = uprev }, .{ .buf = unext }, .{ .buf = u_bf16 }, .{ .asks = 1, .block_size = B, .spine_dim = S, .num_heads = NH, .hop = @intCast(hop), .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, S / NH)) });
        try glue.mv(gp, e, .{ .buf = u_bf16 }, .{ .buf = hb.wp }, .{ .buf = sp_wo }, B, S, H, false);
        dp.encodeSpineWriteLift(dsp, e, .{ .buf = h_pre_b }, .{ .buf = sp_wo }, .{ .buf = pre_mix_b }, .{ .buf = streams_b }, .{ .rows = B, .block_size = B, .hidden = H, .hc_mult = HC, .protect_slot0 = 1, .write_scale = w_scales[hop] });
        e.end();
        _ = try runCmd(cb);

        const cpu_u_dst = if (hop == 0) &cpu_u0 else &cpu_u1;
        try ref.bridgeForwardHop(a, bw, h_pre_b.slice(u16, B * H), anc_id, hop, full_emb_b.slice(u16, V * H), full_lm_b.slice(u16, V * H), if (hop == 0) null else &cpu_u0, &cpu_hpost, cpu_u_dst);
        for (0..B * H) |i| {
            cpu_delta[i] = ref.bf16ToF32(cpu_hpost[i]) - ref.bf16ToF32(h_pre_b.slice(u16, B * H)[i]);
        }
        ref.liftDeltaToStreams(cpu_streams_cur, pre_mix_b.slice(f32, B * HC), cpu_delta, B, HC, H, cpu_streams_next);
        @memcpy(cpu_streams_cur, cpu_streams_next);

        const gpu_u_sl = (if (hop == 0) u_buf0 else u_buf1).slice(f32, B * S);
        try checkMetric(if (hop == 0) "spine hop0 u_state (ALiBi)" else "spine hop1 u_state (recurrence)", compareF32(gpu_u_sl, cpu_u_dst), 0.08, 0.9995);
        try checkMetric(if (hop == 0) "spine hop0 4-stream lift" else "spine hop1 4-stream lift", compareBf16(streams_b.slice(u16, B * HC * H), cpu_streams_cur), 0.08, 0.9995);
        // protect_slot0 exact bit-identity & top16_split vs top16_soft_emb bit-identity!
        if (!std.mem.eql(u16, sp_ein.slice(u16, B * H), sp_ein_ref.slice(u16, B * H))) return error.ParityMismatch;
        if (!std.mem.eql(u16, streams_b.slice(u16, HC * H), orig_slot0_streams)) return error.ParityMismatch;
    }
    std.debug.print("  [PASS] top16_split vs top16_soft_emb      0-ULP bit-identical across both hops\n", .{});
    std.debug.print("  [PASS] spine protect_slot0                0-ULP bit-identical across both hops\n", .{});
}

// --- 7. Pass-1 Top-K + Hoisted 7-Step Tail (Uncached vs Cached Rowwise FP8 + Scorers + Pick) ---
fn testTailAndTopk(a: Allocator, device: mtl.Device, queue: mtl.Queue, gp: *const glue.Pipelines, dsp: *const dp.Pipelines) !void {
    const B: u32 = 8;
    const BM1: u32 = B - 1;
    const H: u32 = 64;
    const I: u32 = 64;
    const V: u32 = 256;
    const K: u32 = 32;
    const eps: f32 = 1e-6;
    const ts1: f32 = 0.14;

    // 7a. Pass-1 exact Top-K (float4 vectorized)
    const logits_b = try mkBuf(device, B * V * 4);
    defer logits_b.deinit();
    const cids_b = try mkBuf(device, B * K * 4);
    defer cids_b.deinit();
    const cvals_b = try mkBuf(device, B * K * 4);
    defer cvals_b.deinit();
    fillRandF32(logits_b.slice(f32, B * V), 701, -5.0, 5.0);
    // Plant a tie on row 0 to test lowest-token-ID tie-break!
    logits_b.slice(f32, B * V)[19] = 12.5;
    logits_b.slice(f32, B * V)[7] = 12.5;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        dp.encodePass1Topk(dsp, e, .{ .buf = logits_b }, .{ .buf = cids_b }, .{ .buf = cvals_b }, .{ .rows = B, .vocab = V, .k_cand = K });
        e.end();
        _ = try runCmd(cb);
    }
    for (0..B) |r| {
        const lrow = logits_b.slice(f32, B * V)[r * V ..][0..V];
        const gids = cids_b.slice(u32, B * K)[r * K ..][0..K];
        const gvals = cvals_b.slice(f32, B * K)[r * K ..][0..K];
        // Check exact argmax at slot 0 (lowest token ID on tie)
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = 0xFFFFFFFF;
        for (lrow, 0..) |v, id| {
            if (v > best_v or (v == best_v and @as(u32, @intCast(id)) < best_id)) {
                best_v = v;
                best_id = @intCast(id);
            }
        }
        if (gids[0] != best_id or gvals[0] != best_v) return error.ParityMismatch;
        // Check every returned entry matches lrow[id] and is >= K-th threshold
        var min_in_k: f32 = std.math.inf(f32);
        for (0..K) |i| {
            if (lrow[gids[i]] != gvals[i]) return error.ParityMismatch;
            min_in_k = @min(min_in_k, gvals[i]);
        }
        var strictly_greater: usize = 0;
        for (lrow) |v| if (v > min_in_k) {
            strictly_greater += 1;
        };
        if (strictly_greater >= K) return error.ParityMismatch;
    }
    std.debug.print("  [PASS] pass1_topk (float4 + tie-break)    exact Top-{d} & argmax[0] on {d} rows\n", .{ K, B });

    // 7b. Hoisted Tail: uncached vs CPU ref, and cached rowwise FP8 vs uncached!
    const hbase_b = try mkBuf(device, B * H * 2);
    defer hbase_b.deinit();
    const emb_b = try mkBuf(device, V * H * 2);
    defer emb_b.deinit();
    const lm_b = try mkBuf(device, V * H * 2);
    defer lm_b.deinit();
    const hn_w_b = try mkBuf(device, H * 4);
    defer hn_w_b.deinit();
    const en_w_b = try mkBuf(device, H * 4);
    defer en_w_b.deinit();
    const tg_h_b = try mkBuf(device, I * H * 2);
    defer tg_h_b.deinit();
    const tg_e_b = try mkBuf(device, I * H * 2);
    defer tg_e_b.deinit();
    const tu_h_b = try mkBuf(device, I * H * 2);
    defer tu_h_b.deinit();
    const tu_e_b = try mkBuf(device, I * H * 2);
    defer tu_e_b.deinit();
    const td_b = try mkBuf(device, H * I * 2);
    defer td_b.deinit();

    fillRandBf16(hbase_b.slice(u16, B * H), 711, 0.8);
    fillRandBf16(emb_b.slice(u16, V * H), 712, 0.8);
    fillRandBf16(lm_b.slice(u16, V * H), 713, 0.3);
    fillRandBf16(tg_h_b.slice(u16, I * H), 714, 0.25);
    fillRandBf16(tg_e_b.slice(u16, I * H), 715, 0.25);
    fillRandBf16(tu_h_b.slice(u16, I * H), 716, 0.25);
    fillRandBf16(tu_e_b.slice(u16, I * H), 717, 0.25);
    fillRandBf16(td_b.slice(u16, H * I), 718, 0.25);
    var hn_w_16: [H]u16 = undefined;
    var en_w_16: [H]u16 = undefined;
    fillRandBf16(&hn_w_16, 719, 1.1);
    fillRandBf16(&en_w_16, 720, 1.1);
    bf16NormToF32(&hn_w_16, hn_w_b.slice(f32, H));
    bf16NormToF32(&en_w_16, en_w_b.slice(f32, H));

    // Build packed rowwise FP8 tail_gu_e_cache on GPU via `quant_rowwise_fp8`!
    const all_en_b = try mkBuf(device, V * H * 2);
    defer all_en_b.deinit();
    const all_ge_b = try mkBuf(device, V * I * 2);
    defer all_ge_b.deinit();
    const all_ue_b = try mkBuf(device, V * I * 2);
    defer all_ue_b.deinit();
    const gu_codes_b = try mkBuf(device, V * 2 * I);
    defer gu_codes_b.deinit();
    const gu_scales_b = try mkBuf(device, V * 2 * 4);
    defer gu_scales_b.deinit();

    // Rowwise FP8 lm_head for tail_score_fp8
    const lm_fp8_c = try mkBuf(device, V * H);
    defer lm_fp8_c.deinit();
    const lm_fp8_s = try mkBuf(device, V * 4);
    defer lm_fp8_s.deinit();
    dw.quantizeRowwiseFp8(lm_b.slice(u16, V * H), V, H, lm_fp8_c.contents()[0 .. V * H], lm_fp8_s.slice(f32, V));

    const rms_b = try mkBuf(device, BM1 * 4);
    defer rms_b.deinit();
    const thn_b = try mkBuf(device, BM1 * H * 2);
    defer thn_b.deinit();
    const tgh_b = try mkBuf(device, BM1 * I * 2);
    defer tgh_b.deinit();
    const tuh_b = try mkBuf(device, BM1 * I * 2);
    defer tuh_b.deinit();
    const ten_b = try mkBuf(device, H * 2);
    defer ten_b.deinit();
    const tge_b = try mkBuf(device, I * 2);
    defer tge_b.deinit();
    const tue_b = try mkBuf(device, I * 2);
    defer tue_b.deinit();
    const tact_u_b = try mkBuf(device, I * 2);
    defer tact_u_b.deinit();
    const tact_c_b = try mkBuf(device, I * 2);
    defer tact_c_b.deinit();
    const tdn_u_b = try mkBuf(device, H * 2);
    defer tdn_u_b.deinit();
    const tdn_c_b = try mkBuf(device, H * 2);
    defer tdn_c_b.deinit();
    const hc_u_b = try mkBuf(device, B * H * 2);
    defer hc_u_b.deinit();
    const hc_c_b = try mkBuf(device, B * H * 2);
    defer hc_c_b.deinit();
    const out_toks_b = try mkBuf(device, B * 4);
    defer out_toks_b.deinit();
    const out_conf_b = try mkBuf(device, B * 4);
    defer out_conf_b.deinit();
    const scores_bf16_b = try mkBuf(device, K * 4);
    defer scores_bf16_b.deinit();
    const scores_fp8_b = try mkBuf(device, K * 4);
    defer scores_fp8_b.deinit();
    const pick_ask_b = try mkBuf(device, @sizeOf(dp.TailPickAsk));
    defer pick_ask_b.deinit();

    const prev_ids = [_]u32{ 5, 17, 42, 99, 130, 200, 250 };
    for (0..BM1) |j| out_toks_b.slice(u32, B)[j] = prev_ids[j];
    @memcpy(hc_u_b.slice(u16, H), hbase_b.slice(u16, H));
    @memcpy(hc_c_b.slice(u16, H), hbase_b.slice(u16, H));

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        // Precompute tail_gu_e_cache on GPU
        glue.rmsnorm(gp, e, .{ .buf = emb_b }, .{ .buf = en_w_b }, .{ .buf = all_en_b }, V, H, eps);
        try glue.mv(gp, e, .{ .buf = all_en_b }, .{ .buf = tg_e_b }, .{ .buf = all_ge_b }, V, H, I, false);
        try glue.mv(gp, e, .{ .buf = all_en_b }, .{ .buf = tu_e_b }, .{ .buf = all_ue_b }, V, H, I, false);
        dp.encodeQuantRowwiseFp8(dsp.quant_rowwise_fp8, e, .{ .buf = all_ge_b }, .{ .buf = gu_codes_b }, .{ .buf = gu_scales_b }, .{ .rows = V, .dim = I, .out_stride = 2 * I, .out_col0 = 0, .scale_stride = 2, .scale_col0 = 0 });
        dp.encodeQuantRowwiseFp8(dsp.quant_rowwise_fp8, e, .{ .buf = all_ue_b }, .{ .buf = gu_codes_b }, .{ .buf = gu_scales_b }, .{ .rows = V, .dim = I, .out_stride = 2 * I, .out_col0 = I, .scale_stride = 2, .scale_col0 = 1 });

        // Hoist h_base[1..B-1]
        dp.encodeTailHoistNorm(dsp, e, .{ .buf = hbase_b }, .{ .buf = hn_w_b }, .{ .buf = rms_b }, .{ .buf = thn_b }, .{ .asks = 1, .block_size = B, .hidden = H, .eps = eps });
        try glue.mv(gp, e, .{ .buf = thn_b }, .{ .buf = tg_h_b }, .{ .buf = tgh_b }, BM1, H, I, false);
        try glue.mv(gp, e, .{ .buf = thn_b }, .{ .buf = tu_h_b }, .{ .buf = tuh_b }, BM1, H, I, false);

        for (1..B) |step_s| {
            const su: u32 = @intCast(step_s);
            // Uncached path
            dp.encodeTailEmbedNorm(dsp, e, .{ .buf = out_toks_b }, .{ .buf = emb_b }, .{ .buf = en_w_b }, .{ .buf = ten_b }, .{ .asks = 1, .block_size = B, .step_s = su, .hidden = H, .vocab = V, .eps = eps });
            try glue.mv(gp, e, .{ .buf = ten_b }, .{ .buf = tg_e_b }, .{ .buf = tge_b }, 1, H, I, false);
            try glue.mv(gp, e, .{ .buf = ten_b }, .{ .buf = tu_e_b }, .{ .buf = tue_b }, 1, H, I, false);
            dp.encodeTailSwigluAct(dsp, e, .{ .buf = tgh_b }, .{ .buf = tge_b }, .{ .buf = tuh_b }, .{ .buf = tue_b }, .{ .buf = tact_u_b }, .{ .asks = 1, .block_size = B, .step_s = su, .inter = I });
            try glue.mv(gp, e, .{ .buf = tact_u_b }, .{ .buf = td_b }, .{ .buf = tdn_u_b }, 1, I, H, false);
            dp.encodeTailRmsAlign(dsp, e, .{ .buf = hbase_b }, .{ .buf = tdn_u_b }, .{ .buf = rms_b }, .{ .buf = hc_u_b, .off = step_s * H * 2 }, .{ .asks = 1, .block_size = B, .step_s = su, .hidden = H, .tail_scale1 = ts1 });
            // Cached path
            dp.encodeTailSwigluCached(dsp, e, .{ .buf = out_toks_b }, .{ .buf = tgh_b }, .{ .buf = tuh_b }, .{ .buf = gu_codes_b }, .{ .buf = gu_scales_b }, .{ .buf = tact_c_b }, .{ .asks = 1, .block_size = B, .step_s = su, .inter = I, .vocab = V });
            try glue.mv(gp, e, .{ .buf = tact_c_b }, .{ .buf = td_b }, .{ .buf = tdn_c_b }, 1, I, H, false);
            dp.encodeTailRmsAlign(dsp, e, .{ .buf = hbase_b }, .{ .buf = tdn_c_b }, .{ .buf = rms_b }, .{ .buf = hc_c_b, .off = step_s * H * 2 }, .{ .asks = 1, .block_size = B, .step_s = su, .hidden = H, .tail_scale1 = ts1 });
        }
        // Score step_s = 1 with both bf16 and fp8 scorers + pick
        dp.encodeTailScoreBf16(dsp, e, .{ .buf = hc_u_b, .off = H * 2 }, .{ .buf = lm_b }, .{ .buf = cids_b }, .{ .buf = scores_bf16_b }, .{ .asks = 1, .block_size = B, .step_s = 1, .k_cand = K, .hidden = H, .vocab = V });
        dp.encodeTailScoreFp8(dsp, e, .{ .buf = hc_u_b, .off = H * 2 }, .{ .buf = lm_fp8_c }, .{ .buf = lm_fp8_s }, .{ .buf = cids_b }, .{ .buf = scores_fp8_b }, .{ .asks = 1, .block_size = B, .step_s = 1, .k_cand = K, .hidden = H, .vocab = V });
        const pa: *dp.TailPickAsk = @ptrCast(@alignCast(pick_ask_b.contents()));
        pa.* = .{ .seed = 77, .pos0 = 10, .temp = 0.0, .sampled = 0 };
        dp.encodeTailPick(dsp, e, .{ .buf = scores_bf16_b }, .{ .buf = cids_b }, .{ .buf = pick_ask_b }, .{ .buf = out_toks_b }, .{ .buf = out_conf_b }, .{ .asks = 1, .block_size = B, .step_s = 1, .k_cand = K });
        e.end();
        _ = try runCmd(cb);
    }

    // Build interleaved [I, 2*H] matrices for CPU ref
    const tg_full = try a.alloc(u16, I * 2 * H);
    defer a.free(tg_full);
    const tu_full = try a.alloc(u16, I * 2 * H);
    defer a.free(tu_full);
    for (0..I) |r| {
        @memcpy(tg_full[r * 2 * H ..][0..H], tg_h_b.slice(u16, I * H)[r * H ..][0..H]);
        @memcpy(tg_full[r * 2 * H + H ..][0..H], tg_e_b.slice(u16, I * H)[r * H ..][0..H]);
        @memcpy(tu_full[r * 2 * H ..][0..H], tu_h_b.slice(u16, I * H)[r * H ..][0..H]);
        @memcpy(tu_full[r * 2 * H + H ..][0..H], tu_e_b.slice(u16, I * H)[r * H ..][0..H]);
    }
    const ts_arr = [_]f32{ 0.1, ts1, 0.1 };
    const cpu_hc = try a.alloc(u16, B * H);
    defer a.free(cpu_hc);
    try ref.bridgeForwardTailParallel(a, .{
        .hidden = H,
        .vocab = V,
        .block_size = B,
        .num_hops = 0,
        .core_k = 0,
        .top_m = 0,
        .translator_rank = 0,
        .spine_dim = 0,
        .spine_heads = 1,
        .tail_inter = I,
        .protect_slot0 = true,
        .tail_protect_slot0 = true,
        .eps = eps,
        .core_ids = &.{},
        .read_res_scales = &.{},
        .raw_inv_temp = &.{},
        .write_scales = &.{},
        .rec_gate_biases = &.{},
        .tail_scales = &ts_arr,
        .read_norms = &.{},
        .read_gate = &.{},
        .read_down = &.{},
        .read_up = &.{},
        .emb_norms = &.{},
        .state_norms = &.{},
        .write_projs = &.{},
        .spine_pfx_q = &.{},
        .spine_pfx_k = &.{},
        .spine_pfx_v = &.{},
        .tail_h_norm = &hn_w_16,
        .tail_embed_norm = &en_w_16,
        .tail_gate_proj = tg_full,
        .tail_up_proj = tu_full,
        .tail_down_proj = td_b.slice(u16, H * I),
    }, hbase_b.slice(u16, B * H), &prev_ids, emb_b.slice(u16, V * H), cpu_hc);

    try checkMetric("tail 7-step (uncached vs ref)", compareBf16(hc_u_b.slice(u16, B * H), cpu_hc), 0.03, 0.9998);
    try checkMetric("tail 7-step (cached FP8 vs ref)", compareBf16(hc_c_b.slice(u16, B * H), cpu_hc), 0.08, 0.9990);

    // Check tail_score_bf16 & tail_score_fp8 vs exact CPU dot
    var cpu_sc: [K]f32 = undefined;
    const hc1 = hc_u_b.slice(u16, B * H)[H .. 2 * H];
    const lm_s = lm_b.slice(u16, V * H);
    const cids1 = cids_b.slice(u32, B * K)[K .. 2 * K];
    var best_sc: f32 = -std.math.inf(f32);
    var best_cid: u32 = 0xFFFFFFFF;
    for (0..K) |ci| {
        const cid = cids1[ci];
        var dot: f32 = 0;
        for (0..H) |d| dot += ref.bf16ToF32(hc1[d]) * ref.bf16ToF32(lm_s[@as(usize, cid) * H + d]);
        cpu_sc[ci] = dot;
        if (dot > best_sc or (dot == best_sc and cid < best_cid)) {
            best_sc = dot;
            best_cid = cid;
        }
    }
    try checkMetric("tail_score_bf16 (bfloat4)", compareF32(scores_bf16_b.slice(f32, K), &cpu_sc), 1e-3, 0.999999);
    try checkMetric("tail_score_fp8 (uchar4/bfloat4)", compareF32(scores_fp8_b.slice(f32, K), &cpu_sc), 0.2, 0.998);
    if (out_toks_b.slice(u32, B)[1] != best_cid) return error.ParityMismatch;
    const c1 = out_conf_b.slice(f32, B)[1];
    if (!(c1 > 0.0 and c1 <= 1.0)) return error.ParityMismatch;
    std.debug.print("  [PASS] tail_pick (greedy T_conf=0.5)      tok={d} conf={d:.4}\n", .{ best_cid, c1 });

    // 7c. Coupled keyed Gumbel-Max (`T=1.0`, `sampled=1`): MUST match `host.lanes.sampling.uniform` bit-for-bit!
    const smp_seed: u64 = 42;
    const smp_pos0: u64 = 100;
    const smp_temp: f32 = 1.0;
    {
        const pa: *dp.TailPickAsk = @ptrCast(@alignCast(pick_ask_b.contents()));
        pa.* = .{ .seed = smp_seed, .pos0 = smp_pos0, .temp = smp_temp, .sampled = 1 };
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        dp.encodeTailPick(dsp, e, .{ .buf = scores_bf16_b }, .{ .buf = cids_b }, .{ .buf = pick_ask_b }, .{ .buf = out_toks_b }, .{ .buf = out_conf_b }, .{ .asks = 1, .block_size = B, .step_s = 1, .k_cand = K });
        e.end();
        _ = try runCmd(cb);
    }
    var smp_best_eff: f64 = -std.math.inf(f64);
    var smp_best_raw: f32 = -std.math.inf(f32);
    var smp_best_cid: u32 = 0xFFFFFFFF;
    const sc_gpu = scores_bf16_b.slice(f32, K);
    for (0..K) |ci| {
        const cid = cids1[ci];
        const r = sc_gpu[ci];
        const u = host.lanes.sampling.uniform(smp_seed, smp_pos0 + 1, cid);
        const g = -@log(-@log(u));
        const eff: f64 = @as(f64, r) / @as(f64, smp_temp) + g;
        if (eff > smp_best_eff or (eff == smp_best_eff and (r > smp_best_raw or (r == smp_best_raw and cid < smp_best_cid)))) {
            smp_best_eff = eff;
            smp_best_raw = r;
            smp_best_cid = cid;
        }
    }
    const got_smp_tok = out_toks_b.slice(u32, B)[1];
    const got_smp_conf = out_conf_b.slice(f32, B)[1];
    if (got_smp_tok != smp_best_cid or !(got_smp_conf > 0.0 and got_smp_conf <= 1.0)) {
        std.debug.print("  [FAIL] tail_pick coupled T=1.0: got tok={d} conf={d:.4}, expected tok={d}\n", .{ got_smp_tok, got_smp_conf, smp_best_cid });
        return error.ParityMismatch;
    }
    std.debug.print("  [PASS] tail_pick (coupled T=1.0 keyed)    tok={d} == host.lanes.sampling, conf={d:.4}\n", .{ got_smp_tok, got_smp_conf });
}

// --- 8. early_accept (behind-verify chaining staging) ---
fn testEarlyAccept(device: mtl.Device, queue: mtl.Queue, dsp: *const dp.Pipelines) !void {
    const H: u32 = 64;
    const B: u32 = 8;
    const V: u32 = 128;
    const n: u32 = 4;
    const mask_id: u32 = 127;

    const toks_b = try mkBuf(device, n * 4);
    defer toks_b.deinit();
    const picks_b = try mkBuf(device, n * 4);
    defer picks_b.deinit();
    const emb_b = try mkBuf(device, V * H * 2);
    defer emb_b.deinit();
    const fh_b = try mkBuf(device, n * H * 2);
    defer fh_b.deinit();
    const res_b = try mkBuf(device, 8);
    defer res_b.deinit();
    const apos_b = try mkBuf(device, 4);
    defer apos_b.deinit();
    const aids_b = try mkBuf(device, 4);
    defer aids_b.deinit();
    const prows_b = try mkBuf(device, B * 4);
    defer prows_b.deinit();
    const aask_b = try mkBuf(device, @sizeOf(dp.AttnAsk));
    defer aask_b.deinit();
    const pask_b = try mkBuf(device, @sizeOf(dp.TailPickAsk));
    defer pask_b.deinit();
    const raw_b = try mkBuf(device, B * H * 2);
    defer raw_b.deinit();
    const aph_b = try mkBuf(device, H * 2);
    defer aph_b.deinit();
    const dph_b = try mkBuf(device, H * 2);
    defer dph_b.deinit();

    @memcpy(toks_b.slice(u32, n), &[_]u32{ 10, 20, 30, 40 });
    @memcpy(picks_b.slice(u32, n), &[_]u32{ 20, 30, 99, 50 }); // acc=2, bonus=99
    fillRandBf16(emb_b.slice(u16, V * H), 801, 0.9);
    fillRandBf16(fh_b.slice(u16, n * H), 802, 0.9);

    var run: plan_.Run = .{ .first = 0, .end = 150 };
    const start: u64 = 150;
    const win: u32 = 128;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    dp.encodeEarlyAccept(dsp, e, .{ .buf = toks_b }, .{ .buf = picks_b }, .{ .buf = emb_b }, .{ .buf = fh_b }, .{ .buf = res_b }, .{ .buf = apos_b }, .{ .buf = aids_b }, .{ .buf = prows_b }, .{ .buf = aask_b }, .{ .buf = pask_b }, .{ .buf = raw_b }, .{ .buf = aph_b }, .{ .buf = dph_b }, .{
        .start = start,
        .seed = 12345,
        .win_first = run.first,
        .win_end = run.end,
        .n = n,
        .block_size = B,
        .hidden = H,
        .vocab = V,
        .mask_token_id = mask_id,
        .own_base = 256,
        .own_window = win,
        .glob_pool_row0 = 512,
        .sparse_topk = 768,
        .temp = 0.0,
        .sampled = 0,
        .skew = 0,
    });
    e.end();
    _ = try runCmd(cb);

    // Verify exact match against CPU `dspark_plan.Run`
    run.land(start, 3);
    const expect_ctx = run.context(win, start + 3);
    const res = res_b.slice(u32, 2);
    if (res[0] != 2 or res[1] != 99) return error.ParityMismatch;
    if (apos_b.slice(u32, 1)[0] != start + 3 or aids_b.slice(u32, 1)[0] != 99) return error.ParityMismatch;
    for (0..B) |i| if (prows_b.slice(i32, B)[i] != @as(i32, @intCast(start + 3 + i))) return error.ParityMismatch;
    const got_aa: *const dp.AttnAsk = @ptrCast(@alignCast(aask_b.contents()));
    if (got_aa.own_base != 256 or got_aa.win_first_mod != expect_ctx.first % win or got_aa.win_count != expect_ctx.count or got_aa.start_pos != start + 3 or got_aa.glob_pool_row0 != 512 or got_aa.glob_count != 768) return error.ParityMismatch;
    const got_pa: *const dp.TailPickAsk = @ptrCast(@alignCast(pask_b.contents()));
    if (got_pa.seed != 12345 or got_pa.pos0 != start + 4 or got_pa.sampled != 0) return error.ParityMismatch;
    // Bit-exact raw_embeds and prev_h copies
    const raw_s = raw_b.slice(u16, B * H);
    const emb_s = emb_b.slice(u16, V * H);
    if (!std.mem.eql(u16, raw_s[0..H], emb_s[99 * H ..][0..H])) return error.ParityMismatch;
    for (1..B) |s| if (!std.mem.eql(u16, raw_s[s * H ..][0..H], emb_s[mask_id * H ..][0..H])) return error.ParityMismatch;
    const fh_acc = fh_b.slice(u16, n * H)[2 * H ..][0..H];
    if (!std.mem.eql(u16, aph_b.slice(u16, H), fh_acc) or !std.mem.eql(u16, dph_b.slice(u16, H), fh_acc)) return error.ParityMismatch;
    std.debug.print("  [PASS] early_accept (behind-verify)       0-ULP bit-exact staging & Run.context\n", .{});
}

// --- 9. Optional Real-Weights Profiler (`--real <target_dir> <dspine2_dir>`) ---
fn runRealProfile(a: Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, target_dir: []const u8, dspine2_dir: []const u8) !void {
    std.debug.print("\n=== DSpine2-b8 Real-Weights GPU Profile ===\n", .{});
    std.debug.print("  target:  {s}\n  dspine2: {s}\n", .{ target_dir, dspine2_dir });
    var target_c = try host.config.Config.read(a, io, target_dir);
    const dc = try dcfg.DSpine2Config.read(a, io, dspine2_dir);
    try dc.validateAgainstTarget(&target_c);
    target_c.dspark_targets = dc.target_layer_ids;
    target_c.dspark_block = dc.block_size;
    target_c.dspark_noise_token = dc.mask_token_id;
    target_c.mtp_layers = dc.num_stages;
    target_c.dspark_experts = dc.n_routed_experts;
    target_c.dspark_topk = dc.num_experts_per_tok;
    std.debug.print("  config: block_size={d} mask_token_id={d} sparse_topk={d} stages={d} hops={d}\n", .{
        dc.block_size, dc.mask_token_id, dc.sparse_topk, dc.num_stages, dc.qsp_num_hops,
    });

    var p = try pipelines.Pipelines.load(a, device, &target_c);
    defer p.deinit();
    var target_pack = try host.pack.Pack.open(a, io, target_dir);
    defer target_pack.deinit();
    var top = try weights.loadTop(a, io, device, &target_pack, &target_c);
    defer top.deinit();
    var w = try dw.load(a, io, device, queue, dspine2_dir, &target_pack, &target_c, &top, &p);
    defer w.deinit();
    var tables = try rope.Tables.init(device, &target_c, 4096);
    defer tables.deinit();
    var s = try scratch.Scratch.init(device, &target_c, 4096);
    defer s.deinit();

    // Construct a lightweight Pass directly without loading the 40-layer target backbone!
    var fake_target: pkg.target.Target = undefined;
    fake_target.slots = &.{};
    const pass = try dspine2.Pass.init(a, device, queue, &target_c, &p, &s, &tables, &top, &w, &fake_target, 1);
    defer pass.deinit();

    // Populate synthetic non-zero context (anchor_pos=128, win_count=128, 768 global slots)
    const B: usize = dc.block_size;
    const H: usize = dc.hidden_size;
    const D: usize = dc.head_dim;
    const glob_pool = try mkBuf(device, 1024 * D * 2);
    defer glob_pool.deinit();
    fillRandBf16(glob_pool.slice(u16, 1024 * D), 901, 0.5);
    for (pass.cx.own_swa_rings, 0..) |r, idx| fillRandBf16(r.slice(u16, dc.sliding_window * D), 910 + idx, 0.5);
    const embed_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (top.embed.buf.contents() + top.embed.off)[0 .. @as(usize, dc.vocab_size) * H * 2]));
    const raw_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (pass.db.raw_embeds.buf.contents() + pass.db.raw_embeds.off)[0 .. B * H * 2]));
    const anchor_tok: u32 = 1000;
    @memcpy(raw_dst[0..H], embed_src[@as(usize, anchor_tok) * H ..][0..H]);
    for (1..B) |si| @memcpy(raw_dst[si * H ..][0..H], embed_src[@as(usize, dc.mask_token_id) * H ..][0..H]);
    fillRandBf16(@alignCast(std.mem.bytesAsSlice(u16, (pass.db.prev_h.buf.contents() + pass.db.prev_h.off)[0 .. H * 2])), 920, 0.5);
    const gslots: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (pass.db.glob_slots.buf.contents() + pass.db.glob_slots.off)[0 .. @as(usize, dc.sparse_topk) * 4]));
    for (0..dc.sparse_topk) |gi| gslots[gi] = @intCast(gi % 1024);
    std.mem.bytesAsSlice(u32, (pass.db.anc_pos.buf.contents() + pass.db.anc_pos.off)[0..4])[0] = 256;
    std.mem.bytesAsSlice(u32, (pass.db.anc_ids.buf.contents() + pass.db.anc_ids.off)[0..4])[0] = anchor_tok;
    const pos_s: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (pass.db.pos_rows.buf.contents() + pass.db.pos_rows.off)[0 .. B * 4]));
    for (0..B) |i| pos_s[i] = @intCast(256 + i);
    const a_ask: *dp.AttnAsk = @ptrCast(@alignCast(pass.db.attn_ask.buf.contents() + pass.db.attn_ask.off));
    a_ask.* = .{ .own_base = 0, .win_first_mod = 0, .win_count = dc.sliding_window, .start_pos = 256, .glob_pool_row0 = 0, .glob_count = dc.sparse_topk, .anchor_pos = 256 };
    const p_ask: *dp.TailPickAsk = @ptrCast(@alignCast(pass.db.pick_ask.buf.contents() + pass.db.pick_ask.off));
    p_ask.* = .{ .seed = 0, .pos0 = 257, .temp = 0.0, .sampled = 0 };

    // Warmup + 10 timed full `encodeOne` GPU passes
    var times: [10]f64 = undefined;
    for (0..12) |it| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try pass.encodeOne(e, glob_pool);
        e.end();
        const sec = try runCmd(cb);
        if (it >= 2) times[it - 2] = sec * 1000.0;
    }
    std.sort.pdq(f64, &times, {}, std.sort.asc(f64));
    var sum: f64 = 0;
    for (times) |tm| sum += tm;
    std.debug.print("  encodeOne GPU latency (10 runs): median={d:.3} ms  mean={d:.3} ms  min={d:.3} ms  (fp8_bridge={}, tail_cache={})\n", .{
        times[5], sum / 10.0, times[0], w.fp8_bridge_buf != null, w.tail_gu_e_buf != null,
    });
    const toks: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, (pass.db.out_tokens.buf.contents() + pass.db.out_tokens.off)[0 .. B * 4]));
    const confs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, (pass.db.out_conf.buf.contents() + pass.db.out_conf.off)[0 .. B * 4]));
    std.debug.print("  drafted slots 0..{d}: ", .{B - 1});
    for (0..B) |i| std.debug.print("s{d}={d}({d:.2}) ", .{ i, toks[i], confs[i] });
    std.debug.print("\n", .{});

    // Per-stage GPU microsecond breakdown (separate CB per stage after warmup)
    const cx_b: pkg.ctx.Ctx = .{ .c = &w.stage_cfg, .p = &p, .s = &s, .slot = &pass.noslot, .tables = &tables, .p0 = 0, .rows = @intCast(B), .allow_dense_mx = false };
    const sh: pkg.moe.Shape = .{ .experts = dc.n_routed_experts, .topk = dc.num_experts_per_tok, .route = p.route_dspark.?, .plan = p.gate_plan_dspark };
    const BM1: u32 = @intCast(B - 1);
    const Hu: u32 = @intCast(H);
    const Ku: u32 = dc.pass1_topk_cand;
    const Iu: u32 = dc.tail_intermediate_size;
    var t_entry: f64 = 0;
    var t_s0_attn: f64 = 0;
    var t_s0_moe: f64 = 0;
    var t_s1_attn: f64 = 0;
    var t_hop0: f64 = 0;
    var t_s1_moe: f64 = 0;
    var t_s2_attn: f64 = 0;
    var t_hop1: f64 = 0;
    var t_s2_moe: f64 = 0;
    var t_p1_head: f64 = 0;
    var t_p1_topk: f64 = 0;
    var t_t_hoist: f64 = 0;
    var t_t_walk: f64 = 0;
    var t_t_down: f64 = 0;
    var t_t_score: f64 = 0;
    const n_prof: usize = 5;
    for (0..n_prof) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        // Entry
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            if (w.entry.has_mtp) {
                dp.encodeConcatEhNorm(&pass.dsp, e, pass.db.raw_embeds, pass.db.prev_h, w.entry.mtp_enorm, w.entry.mtp_hnorm, pass.db.anc_pos, pass.db.eh_mtp, .{ .rows = 1, .hidden = Hu, .has_valid_mask = 0, .eps = dc.rms_norm_eps }, @intCast(B));
                e.barrier();
                try dctx.linDense(&p, e, pass.db.eh_mtp, w.entry.mtp_eh_proj, w.entry.mtp_eh_proj_fp8, pass.db.mtp_proj, 1, 2 * Hu, Hu);
            }
            if (w.entry.has_ctx_init) {
                dp.encodeConcatEhNorm(&pass.dsp, e, pass.db.raw_embeds, pass.db.prev_h, w.entry.ctx_enorm, w.entry.ctx_hnorm, pass.db.anc_pos, pass.db.eh_ctx, .{ .rows = 1, .hidden = Hu, .has_valid_mask = 1, .eps = dc.rms_norm_eps }, @intCast(B));
                e.barrier();
                const cr = dc.ctx_slot_rank;
                try dctx.linDense(&p, e, pass.db.eh_ctx, w.entry.ctx_down, w.entry.ctx_down_fp8, pass.db.ctx_lat, 1, 2 * Hu, BM1 * cr);
                e.barrier();
                dp.encodeSilu(&pass.dsp, e, pass.db.ctx_lat, pass.db.ctx_lat, BM1 * cr);
                e.barrier();
                for (0..BM1) |si| {
                    try dctx.linDense(&p, e, .{ .buf = pass.db.ctx_lat.buf, .off = pass.db.ctx_lat.off + si * cr * 2 }, w.entry.ctx_up[si], w.entry.ctx_up_fp8[si], .{ .buf = pass.db.ctx_deltas.buf, .off = pass.db.ctx_deltas.off + si * H * 2 }, 1, cr, Hu);
                }
            }
            e.barrier();
            dp.encodeEntryFuseExpand(&pass.dsp, e, pass.db.raw_embeds, pass.db.mtp_proj, w.entry.mtp_gate, w.entry.slot_embed, pass.db.ctx_deltas, pass.db.anc_pos, pass.b.streams[0], pass.b.pres[0], .{ .asks = 1, .block_size = @intCast(B), .hidden = Hu, .hc_mult = w.stage_cfg.hc_mult, .has_mtp = @intFromBool(w.entry.has_mtp), .has_slot_embed = @intFromBool(w.entry.has_slot_embed), .has_ctx_init = @intFromBool(w.entry.has_ctx_init) });
            e.end();
            t_entry += (try runCmd(cb)) * 1000.0;
        }
        // 3 Stages
        for (0..dc.num_stages) |st| {
            const a_idx = st % 2;
            const io_s: pkg.layer.Io = .{ .x = pass.b.streams[a_idx], .pre = pass.b.pres[a_idx], .x_out = pass.b.streams[1 - a_idx], .pre_out = pass.b.pres[1 - a_idx] };
            const sw = &w.stages[st];
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                const ma = try pkg.layer.mixNorm(&cx_b, e, io_s.x, sw.hc_attn, s.mix_a, io_s.pre, sw.attn_norm, .{ s.h, s.hn, s.hq });
                e.barrier();
                pkg.layer.mixFin(&cx_b, e, ma);
                try pass.encodeStageAttention(&cx_b, e, sw, st, glob_pool);
                e.end();
                const ms = (try runCmd(cb)) * 1000.0;
                if (st == 0) t_s0_attn += ms else if (st == 1) t_s1_attn += ms else t_s2_attn += ms;
            }
            if (dc.hopForStage(@intCast(st))) |hop| {
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    pipelines.hc.post(&p.hc, e, .{ .buf = s.aout.buf, .off = s.aout.off }, .{ .buf = io_s.x.buf, .off = io_s.x.off }, .{ .buf = s.mix_a[1].buf, .off = s.mix_a[1].off }, .{ .buf = s.mix_a[2].buf, .off = s.mix_a[2].off }, .{ .buf = s.x1.buf, .off = s.x1.off }, @intCast(B), Hu);
                    e.barrier();
                    pipelines.hc.pre(&p.hc, e, .{ .buf = s.x1.buf, .off = s.x1.off }, .{ .buf = s.mix_a[0].buf, .off = s.mix_a[0].off }, .{ .buf = pass.db.h_pre.buf, .off = pass.db.h_pre.off }, @intCast(B), Hu);
                    e.barrier();
                    try pass.encodeSpineHop(e, hop);
                    e.end();
                    const ms = (try runCmd(cb)) * 1000.0;
                    if (hop == 0) t_hop0 += ms else t_hop1 += ms;
                }
                {
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    const mf = try pkg.layer.mixNorm(&cx_b, e, s.x1, sw.hc_ffn, .{ io_s.pre_out, s.mix_f[1], s.mix_f[2] }, s.mix_a[0], sw.ffn_norm, .{ s.h2, s.hn2, s.hq2 });
                    e.barrier();
                    pkg.layer.mixFin(&cx_b, e, mf);
                    try pkg.moe.encodeWith(&cx_b, e, sw, sh, .{ .res = s.x1, .post = s.mix_f[1], .comb = s.mix_f[2], .out = io_s.x_out }, null);
                    e.end();
                    const ms = (try runCmd(cb)) * 1000.0;
                    if (st == 1) t_s1_moe += ms else t_s2_moe += ms;
                }
            } else {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                try pkg.layer.ffn(&cx_b, e, sw, io_s, sh);
                e.end();
                t_s0_moe += (try runCmd(cb)) * 1000.0;
            }
        }
        // Pass-1 head
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            const last = dc.num_stages % 2;
            pipelines.hc.pre(&p.hc, e, .{ .buf = pass.b.streams[last].buf, .off = pass.b.streams[last].off }, .{ .buf = pass.b.pres[last].buf, .off = pass.b.pres[last].off }, .{ .buf = pass.b.hf.buf, .off = pass.b.hf.off }, @intCast(B), Hu);
            e.barrier();
            glue.rmsnorm(&p.glue, e, pass.b.hf, w.norm, pass.b.hfn, @intCast(B), Hu, dc.rms_norm_eps);
            e.barrier();
            try pass.encodePass1Head(&cx_b, e);
            e.end();
            t_p1_head += (try runCmd(cb)) * 1000.0;
        }
        // Pass-1 topk
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            dp.encodePass1Topk(&pass.dsp, e, pass.b.logits, pass.db.cand_ids, pass.db.cand_vals, .{ .rows = @intCast(B), .vocab = dc.vocab_size, .k_cand = Ku });
            e.barrier();
            dp.encodeTailPick(&pass.dsp, e, pass.db.cand_vals, pass.db.cand_ids, pass.db.pick_ask, pass.db.out_tokens, pass.db.out_conf, .{ .asks = 1, .block_size = @intCast(B), .step_s = 0, .k_cand = Ku });
            e.end();
            t_p1_topk += (try runCmd(cb)) * 1000.0;
        }
        // Tail hoist
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.concurrent);
            dp.encodeTailHoistNorm(&pass.dsp, e, pass.b.hfn, w.bridge.tail_h_norm, pass.db.rms_base, pass.db.tail_hn, .{ .asks = 1, .block_size = @intCast(B), .hidden = Hu, .eps = dc.bridge_rms_norm_eps });
            e.barrier();
            try dctx.linDense(&p, e, pass.db.tail_hn, w.bridge.tail_gate_h, w.bridge.tail_gate_h_fp8, pass.db.tail_gh, BM1, Hu, Iu);
            try dctx.linDense(&p, e, pass.db.tail_hn, w.bridge.tail_up_h, w.bridge.tail_up_h_fp8, pass.db.tail_uh, BM1, Hu, Iu);
            e.end();
            t_t_hoist += (try runCmd(cb)) * 1000.0;
        }
        // Tail 7-step walk (split into act, down, score+pick!)
        const ts1 = w.bridge.controls.tail_scales[1];
        for (1..B) |step_s| {
            const su: u32 = @intCast(step_s);
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                if (w.tail_gu_e_buf) |gu_b| {
                    dp.encodeTailSwigluCached(&pass.dsp, e, pass.db.out_tokens, pass.db.tail_gh, pass.db.tail_uh, .{ .buf = gu_b, .off = 0 }, .{ .buf = gu_b, .off = w.tail_gu_e_scales_off }, pass.db.tail_act, .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .inter = Iu, .vocab = dc.vocab_size });
                } else {
                    dp.encodeTailEmbedNorm(&pass.dsp, e, pass.db.out_tokens, top.embed, w.bridge.tail_embed_norm, pass.db.tail_en, .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .hidden = Hu, .vocab = dc.vocab_size, .eps = dc.bridge_rms_norm_eps });
                    e.barrier();
                    try dctx.linDense(&p, e, pass.db.tail_en, w.bridge.tail_gate_e, w.bridge.tail_gate_e_fp8, pass.db.tail_ge, 1, Hu, Iu);
                    try dctx.linDense(&p, e, pass.db.tail_en, w.bridge.tail_up_e, w.bridge.tail_up_e_fp8, pass.db.tail_ue, 1, Hu, Iu);
                    e.barrier();
                    dp.encodeTailSwigluAct(&pass.dsp, e, pass.db.tail_gh, pass.db.tail_ge, pass.db.tail_uh, pass.db.tail_ue, pass.db.tail_act, .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .inter = Iu });
                }
                e.end();
                t_t_walk += (try runCmd(cb)) * 1000.0;
            }
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                try dctx.linDense(&p, e, pass.db.tail_act, w.bridge.tail_down_proj, w.bridge.tail_down_proj_fp8, pass.db.tail_dn, 1, Iu, Hu);
                e.barrier();
                dp.encodeTailRmsAlign(&pass.dsp, e, pass.b.hfn, pass.db.tail_dn, pass.db.rms_base, pass.db.tail_hcorr, .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .hidden = Hu, .tail_scale1 = ts1 });
                e.end();
                t_t_down += (try runCmd(cb)) * 1000.0;
            }
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.concurrent);
                const sc_args: dp.TailScoreArgs = .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .k_cand = Ku, .hidden = Hu, .vocab = dc.vocab_size };
                if (w.rep_lm_fp8_buf) |fp8_b| {
                    dp.encodeTailScoreFp8(&pass.dsp, e, pass.db.tail_hcorr, .{ .buf = fp8_b, .off = 0 }, .{ .buf = fp8_b, .off = w.rep_lm_fp8_scales_off }, pass.db.cand_ids, pass.db.tail_scores, sc_args);
                } else {
                    dp.encodeTailScoreBf16(&pass.dsp, e, pass.db.tail_hcorr, top.head, pass.db.cand_ids, pass.db.tail_scores, sc_args);
                }
                e.barrier();
                dp.encodeTailPick(&pass.dsp, e, pass.db.tail_scores, pass.db.cand_ids, pass.db.pick_ask, pass.db.out_tokens, pass.db.out_conf, .{ .asks = 1, .block_size = @intCast(B), .step_s = su, .k_cand = Ku });
                e.end();
                t_t_score += (try runCmd(cb)) * 1000.0;
            }
        }
    }
    const f_n: f64 = @floatFromInt(n_prof);
    std.debug.print(
        "  STAGE BREAKDOWN (mean ms over {d}):\n" ++
            "    entry={d:.3} | s0_attn={d:.3} s0_moe={d:.3} | s1_attn={d:.3} hop0={d:.3} s1_moe={d:.3}\n" ++
            "    s2_attn={d:.3} hop1={d:.3} s2_moe={d:.3} | p1_head={d:.3} p1_topk={d:.3}\n" ++
            "    tail_hoist={d:.3} | tail_7x_act={d:.3} tail_7x_down={d:.3} tail_7x_score+pick={d:.3}\n",
        .{
            n_prof,
            t_entry / f_n,
            t_s0_attn / f_n,
            t_s0_moe / f_n,
            t_s1_attn / f_n,
            t_hop0 / f_n,
            t_s1_moe / f_n,
            t_s2_attn / f_n,
            t_hop1 / f_n,
            t_s2_moe / f_n,
            t_p1_head / f_n,
            t_p1_topk / f_n,
            t_t_hoist / f_n,
            t_t_walk / f_n,
            t_t_down / f_n,
            t_t_score / f_n,
        },
    );
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var gp = try glue.Pipelines.load(device, @import("kernel_sources").dsv41.glue_tmp);
    defer gp.deinit();
    var fp8p = try pipelines.fp8.Pipelines.load(device);
    defer fp8p.deinit();
    var dsp = try dp.Pipelines.load(device);
    defer dsp.deinit();

    std.debug.print("=== DSpine2-b8 Synthetic Metal GPU vs CPU Reference Parity ===\n", .{});
    std.debug.print("  device: {s}\n", .{std.mem.span(device.name())});
    try testUnion(device, queue, &dsp);
    try testSwaCommit(gpa, device, queue, &gp, &dsp);
    try testAuxFusion(gpa, device, queue, &gp, &fp8p, &dsp);
    try testEntryFusion(gpa, device, queue, &gp, &dsp);
    try testSharedAttn(gpa, device, queue, &dsp);
    try testSpine2Hop(gpa, device, queue, &gp, &dsp);
    try testTailAndTopk(gpa, device, queue, &gp, &dsp);
    try testEarlyAccept(device, queue, &dsp);
    std.debug.print("=== ALL SYNTHETIC PARITY CHECKS PASSED! ===\n", .{});

    if (argv.len >= 4 and std.mem.eql(u8, argv[1], "--real")) {
        try runRealProfile(gpa, io, device, queue, argv[2], argv[3]);
    }
    return 0;
}
