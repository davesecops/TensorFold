//! TF-13B: Dual-ANE (2 x 16-core on Ultra, single-ANE fallback) shared-expert MLP pool for DeepSeek-V4.1 prefill.
const std = @import("std");
const mtl = @import("metal");
const ane = @import("prefill_ane.zig");
const host = @import("dsv41");
const weights = @import("weights.zig");

const Config = host.config.Config;

/// Rows processed per ANE invocation (512 gives ~12.8 TFLOPS dual-ANE with tiny tail padding and 20 MiB total IOSurfaces).
pub const slice_rows: u32 = 512;

extern "c" fn tf_dsv41_bf16_to_ane_f16(src: [*]const u16, dst: [*]u16, R_valid: u32, H: u32, S: u32) void;
extern "c" fn tf_dsv41_ane_f16_to_bf16(src: [*]const u16, dst: [*]u16, R_valid: u32, H: u32, S: u32, inv_scale: f32) void;

/// Decode one FP8 E4M3 code (sign + 4-bit exp bias 7 + 3-bit mantissa) to float32.
fn e4m3Val(code: u8) f32 {
    const hbits: u16 = (@as(u16, code & 0x7F) << 7) | (@as(u16, code & 0x80) << 8);
    const h: f16 = @bitCast(hbits);
    return @as(f32, h) * 256.0;
}

/// Decode one E8M0 scale byte to float32.
fn e8m0Val(sc: u8) f32 {
    if (sc == 255) return std.math.nan(f32);
    const bits: u32 = if (sc == 0) 0x0040_0000 else (@as(u32, sc) << 23);
    return @bitCast(bits);
}

/// Fill dst [N][K] fp16 with true FP8 weights multiplied by `mul_scale`, for one shared projection.
fn extractFp8(p: weights.Fp8, dst: []f16, mul_scale: f32) void {
    const N: usize = p.n;
    const K: usize = p.k;
    if (p.f16) |hf| {
        const src: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, (hf.buf.contents() + hf.off)[0 .. N * K * 2]));
        const factor: f32 = p.f16_inv_scale * mul_scale;
        for (src, dst) |v, *d| d.* = @floatCast(@as(f32, v) * factor);
        return;
    }
    const wb = (p.w.buf.contents() + p.w.off)[0 .. N * K];
    const sb = (p.s.buf.contents() + p.s.off)[0 .. (N / 32) * (K / 32)];
    const G: usize = K / 32;
    for (0..N) |row| {
        const srow = (row / 32) * G;
        for (0..G) |g| {
            const sc = e8m0Val(sb[srow + g]) * mul_scale;
            const base = row * K + g * 32;
            for (0..32) |j| dst[base + j] = @floatCast(e4m3Val(wb[base + j]) * sc);
        }
    }
}

const LayerProg = struct {
    progs: [2]?ane.Program = .{ null, null },
    reqs: [2]?ane.Request = .{ null, null },
    w2_inv_scale: f32 = 1.0,
    ready: bool = false,
};

const DieJob = struct {
    layer_idx: usize = 0,
    hq2_bf16: [*]const u16 = undefined,
    sout_bf16: [*]u16 = undefined,
    R: u32 = 0,
    H: u32 = 0,
    n_slices: u32 = 0,
};

const DieWorker = struct {
    pool: *Pool,
    die: usize,
    seq: std.atomic.Value(u64) = .init(0),
    done: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn loop(dw: *DieWorker) void {
        var cur: u64 = 0;
        while (true) {
            var spins: u64 = 0;
            while (dw.seq.load(.acquire) <= cur) : (spins += 1) {
                if (dw.stop.load(.acquire)) return;
                if (spins < 1_000_000) {
                    std.atomic.spinLoopHint();
                } else {
                    const ts: std.c.timespec = .{ .sec = 0, .nsec = 50_000 };
                    _ = std.c.nanosleep(&ts, null);
                }
            }
            cur += 1;
            const job = dw.pool.cur_job;
            const lp = &dw.pool.layers[job.layer_idx];
            const stride: u32 = dw.pool.num_dies;
            const in_ptr: [*]u16 = @ptrCast(@alignCast(dw.pool.in_surfs[dw.die].?.buffer.contents()));
            const out_ptr: [*]const u16 = @ptrCast(@alignCast(dw.pool.out_surfs[dw.die].?.buffer.contents()));
            const req = lp.reqs[dw.die].?;
            var s: u32 = @intCast(dw.die);
            while (s < job.n_slices) : (s += stride) {
                const r0 = s * slice_rows;
                const r_valid = @min(slice_rows, job.R - r0);
                tf_dsv41_bf16_to_ane_f16(job.hq2_bf16 + @as(usize, r0) * job.H, in_ptr, r_valid, job.H, slice_rows);
                req.run() catch |err| {
                    req.run() catch |err2| {
                        std.log.err("dsv41 ANE die {d} layer {d} slice {d} failed: {t}/{t}", .{ dw.die, job.layer_idx, s, err, err2 });
                        dw.failed.store(true, .release);
                        break;
                    };
                    std.log.warn("dsv41 ANE die {d} layer {d} slice {d} recovered on single retry after {t}", .{ dw.die, job.layer_idx, s, err });
                };
                tf_dsv41_ane_f16_to_bf16(out_ptr, job.sout_bf16 + @as(usize, r0) * job.H, r_valid, job.H, slice_rows, lp.w2_inv_scale);
            }
            dw.done.store(cur, .release);
        }
    }
};

pub const Pool = struct {
    allocator: std.mem.Allocator,
    first_layer: u32,
    num_dies: u32,
    H: u32,
    W: u32,
    in_surfs: [2]?ane.Surface = .{ null, null },
    out_surfs: [2]?ane.Surface = .{ null, null },
    layers: []LayerProg,
    cur_job: DieJob = .{},
    workers: [2]DieWorker = undefined,
    workers_started: usize = 0,
    dispatches: u64 = 0,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, layers: []const weights.Layer, first_layer: u32, c: *const Config) !*Pool {
        if (layers.len == 0 or !ane.available()) return error.NoNeuralEngine;
        const p = try a.create(Pool);
        errdefer a.destroy(p);
        const lprogs = try a.alloc(LayerProg, layers.len);
        errdefer a.free(lprogs);
        for (lprogs) |*lp| lp.* = .{};

        const surf_bytes = @as(usize, c.hidden) * slice_rows * 2;
        p.* = .{
            .allocator = a,
            .first_layer = first_layer,
            .num_dies = 2,
            .H = c.hidden,
            .W = c.expert_width,
            .layers = lprogs,
        };
        errdefer p.deinitPartial();

        for (0..2) |d| {
            p.in_surfs[d] = try ane.Surface.init(device, surf_bytes);
            p.out_surfs[d] = try ane.Surface.init(device, surf_bytes);
        }

        // Probe dual-ANE support on layer 0 first so single-ANE Macs fall back cleanly to num_dies = 1.
        try p.buildLayer(0, &layers[0], c, true);

        if (layers.len > 1) {
            const n_threads = @min(@as(usize, 8), layers.len - 1);
            var ctx = BuildCtx{ .p = p, .layers = layers, .c = c };
            var threads: [8]std.Thread = undefined;
            var started: usize = 0;
            for (0..n_threads) |ti| {
                threads[ti] = std.Thread.spawn(.{}, BuildCtx.run, .{&ctx}) catch |err| {
                    ctx.failed.store(true, .release);
                    for (threads[0..started]) |t| t.join();
                    return err;
                };
                started += 1;
            }
            for (threads[0..started]) |t| t.join();
            if (ctx.failed.load(.acquire)) return error.AneSharedBuildFailed;
        }

        for (0..p.num_dies) |d| {
            p.workers[d] = .{ .pool = p, .die = d };
            p.workers[d].thread = try std.Thread.spawn(.{}, DieWorker.loop, .{&p.workers[d]});
            p.workers_started += 1;
        }
        return p;
    }

    fn buildLayer(p: *Pool, idx: usize, w: *const weights.Layer, c: *const Config, probe_dual: bool) !void {
        if (w.x3 != null) return error.Exl3NotSupported;
        const H: usize = c.hidden;
        const W: usize = c.expert_width;
        const blob = try ane.Blob.init(p.allocator, &.{ 2 * W * H, H * W });
        defer blob.deinit(p.allocator);
        const w13 = blob.values(0, 2 * W * H);
        // Keep unscaled true weights (1.0x) on ANE so real DeepSeek-V4.1 pre-clip gate/up outliers never overflow FP16.
        extractFp8(w.shared[0], w13[0 .. W * H], 1.0);
        extractFp8(w.shared[2], w13[W * H .. 2 * W * H], 1.0);
        extractFp8(w.shared[1], blob.values(1, H * W), 1.0);

        const mil = try ane.mlpSliceClamped(p.allocator, H, W, slice_rows, blob.offsets[0], blob.offsets[1], c.swiglu_limit);
        defer p.allocator.free(mil);

        var lp: LayerProg = .{ .w2_inv_scale = 1.0 };
        errdefer {
            for (lp.reqs) |req| if (req) |r| r.deinit();
            for (lp.progs) |prog| if (prog) |pr| pr.deinit();
        }
        if (probe_dual) {
            if (ane.Program.initAt(mil, blob.bytes, 1)) |p1| {
                lp.progs[0] = p1;
                lp.reqs[0] = try p1.request(p.in_surfs[0].?, p.out_surfs[0].?);
                if (ane.Program.initAt(mil, blob.bytes, 2)) |p2| {
                    lp.progs[1] = p2;
                    lp.reqs[1] = try p2.request(p.in_surfs[1].?, p.out_surfs[1].?);
                    p.num_dies = 2;
                } else |_| {
                    p.num_dies = 1;
                }
            } else |_| {
                const p0 = try ane.Program.initAt(mil, blob.bytes, 0);
                lp.progs[0] = p0;
                lp.reqs[0] = try p0.request(p.in_surfs[0].?, p.out_surfs[0].?);
                p.num_dies = 1;
            }
        } else {
            const inst0: u32 = if (p.num_dies == 2) 1 else 0;
            const p0 = try ane.Program.initAt(mil, blob.bytes, inst0);
            lp.progs[0] = p0;
            lp.reqs[0] = try p0.request(p.in_surfs[0].?, p.out_surfs[0].?);
            if (p.num_dies == 2) {
                const p1 = try ane.Program.initAt(mil, blob.bytes, 2);
                lp.progs[1] = p1;
                lp.reqs[1] = try p1.request(p.in_surfs[1].?, p.out_surfs[1].?);
            }
        }
        lp.ready = true;
        p.layers[idx] = lp;
    }

    /// Launch Dual-ANE shared MLP asynchronously; caller MUST call `wait()` before reading `sout_bf16`.
    pub fn start(p: *Pool, layer: u32, hq2_bf16: [*]const u16, sout_bf16: [*]u16, R: u32) bool {
        if (layer < p.first_layer) return false;
        const idx: usize = layer - p.first_layer;
        if (idx >= p.layers.len or !p.layers[idx].ready or R == 0) return false;
        const n_slices = (R + slice_rows - 1) / slice_rows;
        p.cur_job = .{
            .layer_idx = idx,
            .hq2_bf16 = hq2_bf16,
            .sout_bf16 = sout_bf16,
            .R = R,
            .H = p.H,
            .n_slices = n_slices,
        };
        p.dispatches += 1;
        const seq = p.dispatches;
        for (0..p.num_dies) |d| p.workers[d].seq.store(seq, .release);
        return true;
    }

    /// Block until both ANE dies finish the last `start()`. Returns true on error.
    pub fn wait(p: *Pool) bool {
        const seq = p.dispatches;
        var failed = false;
        for (0..p.num_dies) |d| {
            while (p.workers[d].done.load(.acquire) < seq) std.atomic.spinLoopHint();
            if (p.workers[d].failed.swap(false, .acq_rel)) failed = true;
        }
        return failed;
    }

    fn deinitPartial(p: *Pool) void {
        for (0..p.workers_started) |d| {
            if (p.workers[d].thread) |t| {
                p.workers[d].stop.store(true, .release);
                t.join();
                p.workers[d].thread = null;
            }
        }
        p.workers_started = 0;
        for (p.layers) |*lp| {
            for (&lp.reqs) |*r| if (r.*) |v| {
                v.deinit();
                r.* = null;
            };
            for (&lp.progs) |*pr| if (pr.*) |v| {
                v.deinit();
                pr.* = null;
            };
        }
        for (&p.in_surfs) |*s| if (s.*) |v| {
            v.deinit();
            s.* = null;
        };
        for (&p.out_surfs) |*s| if (s.*) |v| {
            v.deinit();
            s.* = null;
        };
    }

    pub fn deinit(p: *Pool) void {
        p.deinitPartial();
        p.allocator.free(p.layers);
        p.allocator.destroy(p);
    }
};

const BuildCtx = struct {
    p: *Pool,
    layers: []const weights.Layer,
    c: *const Config,
    next: std.atomic.Value(usize) = .init(1),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(ctx: *BuildCtx) void {
        while (!ctx.failed.load(.acquire)) {
            const i = ctx.next.fetchAdd(1, .monotonic);
            if (i >= ctx.layers.len) return;
            ctx.p.buildLayer(i, &ctx.layers[i], ctx.c, false) catch |err| {
                std.log.err("dsv41 ANE shared build layer {d}: {s}", .{ ctx.layers[i].layer, @errorName(err) });
                ctx.failed.store(true, .release);
                return;
            };
        }
    }
};
