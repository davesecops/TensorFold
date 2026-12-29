//! DeepSeek-V4.1 EXL3 Metal lane: exact TwoSum kernels, fast indirect MoE, opt-in TensorOps prefill, fast decode.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
pub const x3_fast = @import("exl3_proj").exl3_fast;
pub const x3_to = @import("exl3_proj").exl3_tensorops;
pub const x3_to_moe = @import("exl3_proj").exl3_tensorops_moe;
const x3_fd = @import("exl3_proj").exl3_fast_decode;
const x3_wave = @import("exl3_proj").exl3_projection_wave;
const xe = @import("experts_exl3.zig");
const reglean = @import("exl3_reglean.zig");
const glue = @import("glue.zig");
const lane_fast = @import("exl3_lane_fast.zig");
const x3_dec = @import("exl3_decode_lane.zig");
pub const exact_dense = @import("exl3_exact_dense.zig");
const x3_oz_lane = @import("exl3_ozaki_lane.zig");
pub const ozaki_moe_lane = @import("exl3_ozaki_moe_lane.zig");
pub const x3_oz = @import("exl3_proj").exl3_ozaki;
pub const x3_oz_moe = @import("exl3_proj").exl3_ozaki_moe;

pub const Mode = x3_to.Mode;

const Ref = glue.Ref;

/// #7911's tensor-unit MoE reads the same expert tables the exact kernels do.
pub const ExpertTables = xe.Tables;
pub const Matrix = x3.Matrix;

pub const max_rows = lane_fast.max_rows;
pub const head_max_rows = lane_fast.head_max_rows;
pub const xe_max_rows = lane_fast.xe_max_rows;
pub const fast_max_rows = lane_fast.fast_max_rows;
pub const max_groups = lane_fast.max_groups;

/// Startup capability banner for Apple9 fast-path load (routed dispatch is logged per table by logBoundDispatch).
pub const apple9_fast_banner = "dsv41 metal: EXL3 Apple9 fast path loaded (dense register MMA + FMA fallback + grouped SGMM MoE; routed dispatch logged per table)";

pub const LoadOptions = struct {
    /// Enable the pure Metal 3.2 fast MoE path (indirect bucketing + fused epilogues).
    fast_moe: bool = false,
    /// Optional `TF_EXL3_FAST_MOE128={0,1}` override; `null` uses chip-aware auto-dispatch.
    moe128: ?bool = null,
    /// Split-K Compensated TwoSum slices; 0 keeps tf_exl3_matmul_row (the server passes TF_EXL3_ROW_SPLIT_K).
    split_k: u32 = 0,
    prefill_tensorops: Mode = .off,
    /// TF_EXL3_PREFILL_OZAKI: exact-rounded dense/shared EXL3 across rows = 1..N.
    prefill_ozaki: bool = false,
    /// Optional `TF_EXL3_OZAKI_MOE_SMALL={0,1}` override (`null` inherits `prefill_ozaki`).
    ozaki_moe_small: ?bool = null,
    /// TF_DSV41_EXL3_REGLEAN: the register-lean exact slot kernels on Apple10+ GPUs (default off).
    reglean: bool = false,
    /// TF_EXL3_FAST_DECODE: compensated-TwoSum mul1 SWAR 1-8-row decode; default on; =0 exact.
    fast_decode: bool = true,
    /// TF_DSV41_EXL3_EXACT: decode's dense mcg sums on the tensor units in the default walk's bits (default off).
    exact: bool = false,
    /// TF_EXL3_APPLE9_FAST: pure Metal 3.2 SGMM prefill (dense + grouped MoE) and plain-FMA fast decode on M1-M4.
    apple9_fast: bool = false,
};

pub const Pipes = struct {
    proj: x3.Pipelines,
    gate_up: x3.gate_up.Pipelines,
    experts: xe.Pipelines,
    fast: ?x3_fast.Pipelines = null,
    /// Apple9 (non-NAX) h5 MCG fast routed MoE MMA + fused rotations/epilogues.
    a9_h5_moe: ?xe.A9H5Pipelines = null,
    tensorops: ?x3_to.Pipelines = null,
    tensorops_moe: ?x3_to_moe.Pipelines = null,
    ozaki: ?x3_oz.Pipelines = null,
    ozaki_moe: ?x3_oz_moe.Pipelines = null,
    ozaki_moe_small: ?x3_oz_moe.small.Pipelines = null,
    ozaki_moe_small_on: bool = false,
    fast_decode: ?x3_fd.Pipelines = null,
    /// the opt-in bit-exact tensor-unit lane with its copies and column norms; null leaves every launch as it was
    exact: ?exact_dense.Lane = null,
    apple9_fast: bool = false,

    pub fn load(device: mtl.Device) !Pipes {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOptions) !Pipes {
        return loadWithChecked(device, opts, false);
    }

    /// The same load with a switch that fails after the fast MoE and tensor paths are acquired.
    pub fn loadWithChecked(device: mtl.Device, opts: LoadOptions, fail_after_fast: bool) !Pipes {
        var rows = try x3.Pipelines.loadWith(device, .{ .split_k = opts.split_k });
        errdefer rows.deinit();
        if (rows.split_k > x3.max_split_k) return error.InvalidExl3SplitK;
        // One partials buffer for the widest served shape: 32768 columns x at most max_split_k slices x 2 floats.
        if (rows.split_k > 1) {
            const widest: u32 = 32768;
            const bytes = std.math.mul(usize, rows.split_k, @as(usize, widest) * @sizeOf(f32) * 2) catch return error.InvalidExl3SplitK;
            rows.split_partials = try device.buffer(bytes, mtl.ResourceOptions.shared);
            rows.split_n = widest;
        }
        var pair = try x3.gate_up.Pipelines.load(device);
        errdefer pair.deinit();
        var ex_p = try xe.Pipelines.loadWith(device, .{ .lean = reglean.chosen(opts.reglean, device) });
        errdefer ex_p.deinit();
        var fp: ?x3_fast.Pipelines = if (opts.fast_moe)
            try x3_fast.Pipelines.loadWith(device, .{ .moe128 = opts.moe128, .apple9_fast = opts.apple9_fast and !device.tensorUnits() })
        else
            null;
        errdefer if (fp) |*q| q.deinit();
        var a9_h5: ?xe.A9H5Pipelines = if (opts.fast_moe and opts.apple9_fast and !device.tensorUnits())
            try xe.A9H5Pipelines.load(device)
        else
            null;
        errdefer if (a9_h5) |*q| q.deinit();
        var to: ?x3_to.Pipelines = if (opts.prefill_tensorops != .off and device.tensorUnits())
            try x3_to.Pipelines.loadWith(device, opts.prefill_tensorops)
        else
            null;
        errdefer if (to) |*tp| tp.deinit();
        var tom: ?x3_to_moe.Pipelines = if (opts.prefill_tensorops != .off and device.tensorUnits())
            try x3_to_moe.Pipelines.loadWith(device, opts.prefill_tensorops)
        else if (opts.apple9_fast and !device.tensorUnits())
            try x3_to_moe.Pipelines.loadSgmm(device)
        else
            null;
        errdefer if (tom) |*tp| tp.deinit();
        var ozl = try x3_oz_lane.load(device, opts.prefill_ozaki, opts.prefill_tensorops == .off, opts.ozaki_moe_small);
        errdefer ozl.deinit();
        if (fail_after_fast) return error.InjectedLoadFailure;
        var fd: ?x3_fd.Pipelines = null;
        if (opts.fast_decode) {
            const load_res = if (opts.apple9_fast and !device.tensorUnits())
                x3_fd.Pipelines.loadFastFma(device)
            else
                x3_fd.Pipelines.load(device);
            fd = load_res catch |err| switch (err) {
                error.UnsupportedExl3Simd => blk: {
                    std.log.warn("dsv41 metal: fast decode kernels unavailable; using the exact EXL3 lane", .{});
                    break :blk null;
                },
                else => return err,
            };
        }
        errdefer if (fd) |*q| q.deinit();
        const xl: ?exact_dense.Lane = if (opts.exact) try exact_dense.Lane.load(device, &rows) else null;
        if (opts.apple9_fast and !device.tensorUnits())
            std.log.info("{s}", .{apple9_fast_banner});
        return .{ .proj = rows, .gate_up = pair, .experts = ex_p, .fast = fp, .a9_h5_moe = a9_h5, .tensorops = to, .tensorops_moe = tom, .ozaki = ozl.oz, .ozaki_moe = ozl.ozm, .ozaki_moe_small = ozl.ozms, .ozaki_moe_small_on = ozl.expose_moe_small, .fast_decode = fd, .exact = xl, .apple9_fast = opts.apple9_fast and !device.tensorUnits() };
    }

    pub fn ozakiSmall(p: *const Pipes) ?*const x3_oz.small.Pipelines {
        return if (p.ozaki) |*o| &o.small_pipes else null;
    }

    pub fn ozakiMoeSmall(p: *const Pipes) ?*const x3_oz_moe.small.Pipelines {
        if (!p.ozaki_moe_small_on) return null;
        if (p.ozaki_moe_small) |*q| return q;
        return if (p.ozaki_moe) |*o| &o.small_pipes else null;
    }

    pub fn deinit(p: *Pipes) void {
        if (p.exact) |*l| l.deinit();
        if (p.ozaki_moe_small) |*q| q.deinit();
        if (p.ozaki_moe) |*q| q.deinit();
        if (p.ozaki) |*q| q.deinit();
        if (p.a9_h5_moe) |*q| q.deinit();
        if (p.fast) |*fp| fp.deinit();
        if (p.tensorops_moe) |*tp| tp.deinit();
        if (p.tensorops) |*tp| tp.deinit();
        if (p.fast_decode) |*fd| fd.deinit();
        p.proj.deinit();
        p.gate_up.deinit();
        p.experts.deinit();
    }
};

pub const fastMaxRows = lane_fast.fastMaxRows;
pub const canFastExperts = lane_fast.canFastExperts;
pub const shapes = lane_fast.shapes;
pub const check = lane_fast.check;
pub const scratchBytes = lane_fast.scratchBytes;
pub const scratchBytesForced = lane_fast.scratchBytesForced;
pub const chunkRows = lane_fast.chunkRows;

pub fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Largest chunk height fitting `x3_fast.partialsOffset(k, n, step)` in `scratch_bytes` for SGMM prefill.
fn fastDenseStep(k: usize, n: usize, rows: u32, scratch_bytes: usize) ?u32 {
    // The widest matrix sets the scratch budget. Narrow matrices can fit much taller prompt chunks.
    const cap: u32 = if (n > 32768) @min(rows, head_max_rows) else @min(rows, 4096);
    for ([_]u32{ cap, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 64, 32, 16 }) |cand| {
        const step = @min(cand, cap);
        if (step == 0) continue;
        const need = x3_fast.partialsOffset(k, n, step) catch continue;
        if (need <= scratch_bytes) return step;
    }
    return null;
}

/// Pure Metal 3.2 SGMM / Apple9 register-direct dense EXL3 prefill/verify chunked inside `scratch` (64-row split).
fn projFastDense(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !bool {
    if (m.k % 128 != 0 or m.n % 64 != 0) return false;
    const cap_bytes = scratch.buf.length() -| scratch.off;
    const ob: usize = if (f32_out) 4 else 2;
    var r: u32 = 0;
    if (fp.apple9 != null and rows >= 64) {
        const main_rows = (rows / 64) * 64;
        var step = fastDenseStep(m.k, m.n, main_rows, cap_bytes) orelse return false;
        if (step >= 64) step = (step / 64) * 64;
        if (x3_fast.encode.apple9Eligible(fp, m, @min(step, main_rows))) {
            while (r < main_rows) : (r += step) {
                const n = @min(step, main_rows - r);
                const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
                try x3_fast.encode.encodeDense(fp, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs, .{});
            }
            if (r == rows) return true;
        }
    }
    const rem = rows - r;
    const step = fastDenseStep(m.k, m.n, rem, cap_bytes) orelse return false;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        try x3_fast.encode.encodeDense(fp, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs, .{});
    }
    return true;
}

/// Concurrent prompt dense wave: partitions `scratch` across items, rotating in, running a9/sgmm64 sums, rotating out.
pub fn projFastWave(p: *const Pipes, e: mtl.ComputeEncoder, items: []const Wave, rows: u32, scratch: Ref, trail_barrier: bool) !void {
    if (rows == 0 or items.len == 0) return;
    const fp = if (p.apple9_fast) (if (p.fast) |*q| q else null) else null;
    if (fp == null or rows < 33) {
        for (items) |it| try proj(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
        if (trail_barrier) e.barrier();
        return;
    }
    const f = fp.?;
    const cap_bytes = scratch.buf.length() -| scratch.off;

    var start: usize = 0;
    while (start < items.len) {
        var rot: [8]x3.View = undefined;
        var sums: [8]x3.View = undefined;
        var use_a9: [8]bool = undefined;
        var bytes: usize = 0;
        var count: usize = 0;
        while (start + count < items.len and count < 8) {
            const it = items[start + count];
            if (it.m.k % 128 != 0 or it.m.n % 128 != 0) break;
            const r_bytes = x3_fast.sumsOffset(it.m.k, rows) catch break;
            const s_bytes = x3_fast.align16(@as(usize, rows) * it.m.n * 4);
            if (bytes + r_bytes + s_bytes > cap_bytes) break;
            rot[count] = view(at(scratch, bytes));
            bytes += r_bytes;
            sums[count] = view(at(scratch, bytes));
            bytes += s_bytes;
            use_a9[count] = x3_fast.encode.apple9Eligible(f, it.m, rows);
            count += 1;
        }
        if (count <= 1) {
            const it = items[start];
            try proj(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
            start += 1;
            continue;
        }
        const slice = items[start .. start + count];
        for (slice, 0..) |it, i| try x3_fast.encode.apple9Rotate(f, e, it.m, view(it.in), rot[i], rows);
        e.barrier();
        for (slice, 0..) |it, i| {
            if (use_a9[i]) {
                try x3_fast.encode.apple9Sums(f, e, it.m, rot[i], sums[i], rows);
            } else {
                try x3_fast.encode.sgmm64Sums(f, e, it.m, rot[i], sums[i], rows);
            }
        }
        e.barrier();
        for (slice, 0..) |it, i| try x3_fast.encode.apple9RotateOut(f, e, it.m, sums[i], view(it.out), rows, it.f32_out);
        if (trail_barrier or start + count < items.len) e.barrier();
        start += count;
    }
}

/// x [rows][k] bf16 through `m` into y [rows][n] (bf16 or fp32); `scratch` holds one launch.
pub fn proj(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    if (rows == 0) return;
    if (p.tensorops) |*to| {
        if (try x3_to.encodeDense(to, e, m, view(in), view(out), .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 })) return;
    }
    if (p.ozakiSmall()) |ozs| if (try x3_oz_lane.proj(if (p.ozaki) |*o| o else null, ozs, &p.proj, e, m, in, out, rows, f32_out, scratch, true)) return;
    // One narrow row benefits from the fused input rotation. Wider products amortize a separate rotation.
    if (p.apple9_fast) if (p.fast) |*fp| {
        if (rows >= 9 or (p.fast_decode != null and (rows > 1 or m.n >= x3_fd.narrow_max_n) and x3_fast.encode.apple9Eligible(fp, m, rows))) {
            if (try projFastDense(fp, e, m, in, out, rows, f32_out, scratch)) return;
        }
    };
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(m, rows) and m.n % 128 == 0) {
            try x3_fd.encodeHybrid(&fd, &p.proj, e, m, view(in), view(out), view(scratch), rows, f32_out, true);
            return;
        }
    }
    try projExact(p, e, m, in, out, rows, f32_out, scratch);
}

/// The exact lane: rotate_in, the row kernels and rotate_out through `scratch`, its trailing barrier kept.
fn projExact(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    const ob: usize = if (f32_out) 4 else 2;
    const step = try chunkRows(m.k, m.n, rows, scratch.buf.length() -| scratch.off);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = if (f32_out) .f32 else .bf16 };
        try x3.encode(&p.proj, e, m, view(at(in, r * m.k * 2)), view(at(out, r * m.n * ob)), view(scratch), rs);
        if (r + step < rows) e.barrier();
    }
}

/// `proj` for a wave the caller closes: the fused launch writes `out` with no scratch and no trailing barrier.
pub fn projWave(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, out: Ref, rows: u32, f32_out: bool, scratch: Ref) !void {
    // A subsequent single projection can reuse this scratch before the caller closes the wave.
    if (p.apple9_fast) return proj(p, e, m, in, out, rows, f32_out, scratch);
    if (rows == 0) return;
    if (p.tensorops) |*to| {
        const rs: x3.Rows = .{
            .count = rows,
            .x_stride = m.k,
            .y_stride = m.n,
            .output = if (f32_out) .f32 else .bf16,
        };
        if (try x3_to.encodeDense(to, e, m, view(in), view(out), rs)) return;
    }
    if (p.ozakiSmall()) |ozs| if (try x3_oz_lane.proj(if (p.ozaki) |*o| o else null, ozs, &p.proj, e, m, in, out, rows, f32_out, scratch, true)) return;
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(m, rows) and m.n % 128 == 0) {
            try x3_fd.encodeHybrid(&fd, &p.proj, e, m, view(in), view(out), view(scratch), rows, f32_out, false);
            return;
        }
    }
    try projExact(p, e, m, in, out, rows, f32_out, scratch);
}

/// Batched dense projections sharing shape `(K, N)` on Ozaki V2; false lets the caller loop per group.
pub fn projBatch(p: *const Pipes, e: mtl.ComputeEncoder, mats: []const Matrix, ins: []const Ref, outs: []const Ref, rows: u32, f32_out: bool) !bool {
    if (p.ozaki) |*oz| return x3_oz_lane.projBatch(oz, e, mats, ins, outs, rows, f32_out);
    return false;
}

/// One projection of a wave the caller closes: its matrix, its input and the output it lands in.
pub const Wave = struct { m: Matrix, in: Ref, out: Ref, f32_out: bool = false };

/// A wave of one to eight projections: every sums launch back to back, one barrier, every rotate_out.
pub fn projWaveBatch(p: *const Pipes, e: mtl.ComputeEncoder, items: []const Wave, rows: u32, scratch: Ref, trail_barrier: bool) !void {
    if (rows == 0 or items.len == 0) return;
    if (p.ozakiSmall()) |ozs| if (try x3_oz_lane.projWaveBatch(ozs, &p.proj, e, items, rows, scratch, trail_barrier)) return;
    if (p.apple9_fast and p.fast_decode != null and rows > 1) if (p.fast) |*fp| {
        if (try x3_dec.apple9Wave(fp, &p.proj, e, items, rows, scratch, trail_barrier)) return;
    };
    if (p.fast_decode) |fd| {
        var fast = items.len <= 8;
        for (items) |it| if (!x3_fd.eligible(it.m, rows) or it.m.n % 128 != 0 or (p.ozakiSmall() != null and x3_oz.small.eligible(it.m, rows))) {
            fast = false;
            break;
        };
        if (fast) {
            var v: [8]x3_fd.WaveItem = undefined;
            for (items, 0..) |it, i| v[i] = .{ .m = it.m, .in = view(it.in), .out = view(it.out), .f32_out = it.f32_out };
            try x3_fd.encodeWave(&fd, &p.proj, e, v[0..items.len], rows, view(scratch), trail_barrier);
            return;
        }
    }
    if (try walkWave(p, e, items, rows, scratch, trail_barrier)) return;
    for (items) |it| try proj(p, e, it.m, it.in, it.out, rows, it.f32_out, scratch);
}

/// Rows of a wave on the exact lane (decode's verify launches); the scratch of 256 rows holds eight such launches.
pub const wave_max_rows = 16;
/// A wave no fast kernel takes, its stages side by side on the exact lane in `proj`'s bytes; false: not taken.
pub fn walkWave(p: *const Pipes, e: mtl.ComputeEncoder, items: []const Wave, rows: u32, scratch: Ref, trail_barrier: bool) !bool {
    // tensorops cannot take fewer than 16 rows so the independent walks can share barriers (PR #12049)
    if ((p.tensorops != null and rows >= 16) or rows > wave_max_rows or items.len > x3_wave.max_items) return false;
    var v: [x3_wave.max_items]x3_wave.Item = undefined;
    for (items, 0..) |it, i| {
        if (p.fast_decode != null and x3_fd.eligible(it.m, rows) and it.m.n % 128 == 0) return false;
        if (p.ozakiSmall() != null and x3_oz.small.eligible(it.m, rows)) return false;
        v[i] = .{ .m = it.m, .x = view(it.in), .y = view(it.out), .f32_out = it.f32_out };
    }
    return x3_wave.encode(&p.proj, e, v[0..items.len], rows, view(scratch), trail_barrier);
}

/// The shared expert's w1 and w3 on x [rows][k], its clamped SwiGLU into y and that SwiGLU's act_quant into yq.
pub fn gateUp(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    if (p.tensorops) |*to| {
        if (p.tensorops_moe) |*moe| {
            const rs: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
            if (rows >= 16 and x3_to.supports(w1, rows, rs) and x3_to.supports(w3, rows, rs)) {
                _ = try x3_to.encodeDense(to, e, w1, view(in), view(y), rs);
                _ = try x3_to.encodeDense(to, e, w3, view(in), view(yq), rs);
                e.barrier();
                x3_to_moe.encodeSwigluActq(moe, e, view(y), view(yq), view(y), view(yq), rows, @intCast(w1.n), limit);
                return;
            }
        }
    }
    if (p.ozakiSmall()) |ozs| if (try x3_oz_lane.gateUp(ozs, &p.gate_up, e, w1, w3, in, y, yq, rows, limit, scratch)) return;
    if (p.fast_decode) |fd| {
        if (x3_fd.eligible(w1, rows) and x3_fd.eligible(w3, rows) and w1.n % 128 == 0 and w1.n == w3.n) {
            try x3_fd.encodeGateUp(&fd, &p.gate_up, e, w1, w3, view(in), view(y), view(yq), rows, limit, view(scratch));
            return;
        }
    }
    if (p.apple9_fast and rows >= 9 and w1.n % 128 == 0 and w1.n == w3.n) {
        if (p.fast != null) if (p.tensorops_moe) |*moe| {
            try projFastWave(p, e, &.{
                .{ .m = w1, .in = in, .out = y },
                .{ .m = w3, .in = in, .out = yq },
            }, rows, scratch, true);
            x3_to_moe.encodeSwigluActq(moe, e, view(y), view(yq), view(y), view(yq), rows, @intCast(w1.n), limit);
            return;
        };
    }
    var r: u32 = 0;
    while (r < rows) : (r += max_rows) {
        const n = @min(max_rows, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = w1.k, .y_stride = w1.n };
        const yo = r * w1.n * 2;
        try x3.gate_up.encode(&p.proj, &p.gate_up, e, w1, w3, view(at(in, r * w1.k * 2)), view(at(y, yo)), view(at(yq, yo)), view(scratch), rs, limit);
        if (r + max_rows < rows) e.barrier();
    }
}

/// Exact TwoSum routed experts up to 16 rows: gate and up include the route weight, then down into `out`.
pub fn experts(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, r: xe.Route, act: Ref, out: Ref, scratch: Ref, c: xe.Call, limit: f32) !void {
    try xe.check(c, t);
    xe.up(&p.experts, e, cast(in), t, r, cast(act), cast(scratch), c, limit);
    e.barrier();
    xe.down(&p.experts, e, cast(act), t, r, cast(out), cast(scratch), c);
}

/// True when the loaded MoE tensor path can take this call; its descriptors must hold the five served widths.
pub fn canTensorOpsMoE(p: *const Pipes, t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (p.tensorops_moe == null or t.count == 0 or t.count > x3_to_moe.max_experts) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.gate.buf, .offset = t.gate.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.up.buf, .offset = t.up.off }, t.count)) return false;
    if (!x3_to_moe.descriptorsSupported(.{ .buffer = t.down.buf, .offset = t.down.off }, t.count)) return false;
    return x3_to_moe.supports(.{ .scratch = .{ .act_bytes = 0, .eout_bytes = 0 }, .rows = rows, .experts = t.count, .picks = topk, .hidden = hidden, .width = expert_width, .limit = 10.0 });
}

/// Count a loaded MoE lane's call that stayed on the exact kernels.
pub fn noteMoeFallback() void {
    x3_to_moe.noteFallback();
}

pub const MoeScratch = x3_to_moe.Scratch;

/// Routed MoE through the plan and six TensorOps buckets, then the fused act_quant and combine.
pub fn expertsTensorOps(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, picks: Ref, wts: Ref, shared_down: Ref, out: Ref, act: Ref, eout: Ref, scratch: MoeScratch, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool) !bool {
    const moe = if (p.tensorops_moe) |*m| m else {
        x3_to_moe.noteFallback();
        return false;
    };
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const up_desc = x3.View{ .buffer = t.up.buf, .offset = t.up.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    return x3_to_moe.encodeMoE(moe, e, gate_desc, up_desc, down_desc, view(picks), view(wts), view(shared_down), view(in), view(act), view(eout), view(out), .{
        .scratch = scratch,
        .rows = rows,
        .experts = t.count,
        .picks = topk,
        .hidden = hidden,
        .width = expert_width,
        .limit = limit,
        .has_shared = has_shared,
    });
}

/// A combine's hyper-connection post, written by the same launch as the combine (see expertsFastPost).
pub const HcPost = x3_fast.encode.HcPost;
pub const expertsFast = lane_fast.expertsFast;
pub const expertsFastPost = lane_fast.expertsFastPost;

/// The shared expert and the routed experts in six overlapped stages (exl3_decode_lane.zig holds the schedule).
pub fn moeFastDecode(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, w2: Matrix, t: xe.Tables, in: Ref, picks: Ref, wts: Ref, sact: Ref, sactq: Ref, sout: Ref, out: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32) !void {
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    const os = p.ozakiSmall();
    return x3_dec.moeFastDecodeWith(fd, os, fp, &p.proj, &p.gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit);
}
/// The overlap schedule's pure gate: fast pipelines plus every shape and scratch constraint.
pub fn fastDecodeEligible(p: *const Pipes, w1: Matrix, w3: Matrix, w2: Matrix, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32) bool {
    if (p.fast == null or p.fast_decode == null) return false;
    return x3_dec.eligible(w1, w3, w2, rows, hidden, expert_width, topk, scratch);
}

/// The shared w1/w3 sum slices for the overlap schedule's first two waves.
pub fn fastDecodeSharedViews(w1: Matrix, w2: Matrix, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32) !x3_dec.SharedViews {
    return x3_dec.sharedViews(w1, w2, rows, hidden, expert_width, topk, scratch);
}

/// Whether shared w1 and w3 can use concurrent Apple9 Wave 1 rotate + Wave 2 sums.
pub fn fastDecodeSharedApple9(p: *const Pipes, w1: Matrix, w3: Matrix, rows: u32) bool {
    const fp = if (p.fast) |*q| q else return false;
    return x3_dec.apple9SharedEligible(fp, w1, w3, rows);
}

/// Concurrent Wave 1 input rotations for shared w1 and w3 (caller closes the wave).
pub fn fastDecodeSharedRotate(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, in: Ref, sv: x3_dec.SharedViews, rows: u32) !void {
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    return x3_dec.apple9SharedRotate(fp, e, w1, w3, view(in), sv, rows);
}

/// Concurrent Wave 2 sums for shared w1 and w3 (caller closes the wave).
pub fn fastDecodeSharedSums(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, sv: x3_dec.SharedViews, rows: u32) !void {
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    return x3_dec.apple9SharedSums(fp, e, w1, w3, sv, rows);
}

/// One shared projection's fast-decode sums; the caller places the barrier for the wave.
pub fn fastDecodeSums(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, sums: x3.View, rows: u32) !void {
    if (p.ozakiSmall()) |ozs| if (x3_oz.small.eligible(m, rows)) return x3_oz.small.encodeSums(ozs, e, m, view(in), sums, rows);
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    if (p.apple9_fast and rows > 1) if (p.fast) |*fp| return x3_dec.sharedSums(fp, fd, e, m, view(in), sums, rows);
    try x3_fd.encodeSums(fd, e, m, view(in), sums, rows);
}
pub fn fastDecodeSumsStart(p: *const Pipes, e: mtl.ComputeEncoder, m: Matrix, in: Ref, sums: x3.View, rows: u32, slot: usize, allow_ozaki: bool) !u32 {
    if (p.ozakiSmall()) |ozs| {
        const ep = try x3_oz_lane.fastSumsStart(ozs, e, m, in, sums, rows, slot, allow_ozaki);
        if (ep != 0) return ep;
    }
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    try x3_fd.encodeSums(fd, e, m, view(in), sums, rows);
    return 0;
}

/// The overlap schedule after its first two waves (exl3_decode_lane.zig holds the stages).
pub fn moeFastDecodeRest(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, w2: Matrix, t: xe.Tables, in: Ref, picks: Ref, wts: Ref, sact: Ref, sactq: Ref, sout: Ref, out: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32) !void {
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    return x3_dec.moeFastDecodeRest(fd, fp, &p.proj, &p.gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit);
}

/// moeFastDecodeRest whose combine, given `hc`, also writes the hyper-connection post of its output.
pub fn moeFastDecodeRestPost(p: *const Pipes, e: mtl.ComputeEncoder, w1: Matrix, w3: Matrix, w2: Matrix, t: xe.Tables, in: Ref, picks: Ref, wts: Ref, sact: Ref, sactq: Ref, sout: Ref, out: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, hc: ?x3_fast.encode.HcPost) !void {
    const os = p.ozakiSmall();
    errdefer if (os) |o| o.clearSharedEpochs();
    const fd = if (p.fast_decode) |*q| q else return error.UnsupportedExl3FastDecode;
    const fp = if (p.fast) |*q| q else return error.UnsupportedExl3FastDecode;
    return x3_dec.moeFastDecodeRestPostWith(fd, os, fp, &p.proj, &p.gate_up, e, w1, w3, w2, t, in, picks, wts, sact, sactq, sout, out, scratch, rows, hidden, expert_width, topk, limit, hc);
}

fn cast(r: Ref) xe.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

test {
    _ = @import("exl3_lane_test.zig");
}
