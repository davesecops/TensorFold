//! Dense FP8 prefill/decode shadow views for a DeepSeek-V4.1 layer (`weights.Layer.buildViews` / `buildF16Shadow`).
const std = @import("std");
const mtl = @import("metal");
const fp8_mma = @import("fp8_mma.zig");

/// In FP16 mode reserve only the original compact FP8 decode bytes, no BF16 prompt copy.
pub fn buildViews(l: anytype, device: mtl.Device, queue: mtl.Queue, lp: fp8_mma.Lane, bf: bool) !usize {
    const Fp8 = @TypeOf(l.wq_a);
    if (l.x3 != null or l.lane_shadow != null) return 0;
    const matrices = [_]?*Fp8{
        &l.wq_a,                           &l.wkv,                                  &l.wq_b, &l.wo_a, &l.wo_b, &l.shared[0], &l.shared[1], &l.shared[2],
        if (l.ix_wq_b) |*ix| ix else null, if (l.engram) |*eng| &eng.wkv else null,
    };
    var decode_offsets: [matrices.len]?usize = @splat(null);
    var offsets: [matrices.len]?usize = @splat(null);
    var size: usize = 0;
    for (matrices, 0..) |opt, i| {
        const w = opt orelse continue;
        if (!fp8_mma.Lane.eligible(w.k, w.n)) continue;
        if (bf) {
            offsets[i] = size;
            size += @as(usize, w.k) * w.n * 2;
        }
        if (w.mx == null and lp.decode != null and fp8_mma.Decode.minRows(w.k, w.n) != null) {
            decode_offsets[i] = size;
            size += @as(usize, w.k) * w.n;
        }
    }
    if (size == 0) return 0;
    const buf = try device.buffer(size, mtl.ResourceOptions.shared_untracked);
    errdefer buf.deinit();
    const flags = try device.buffer(4 * matrices.len, mtl.ResourceOptions.shared);
    defer flags.deinit();
    const invalid = flags.slice(u32, matrices.len);
    @memset(invalid, 0);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(lp.pack);
    for (offsets, 0..) |offset, i| {
        const off = offset orelse continue;
        const w = matrices[i].?;
        e.setBuffer(w.w.buf, w.w.off, 0);
        e.setBuffer(w.s.buf, w.s.off, 1);
        e.setBuffer(buf, off, 2);
        e.setBuffer(flags, 4 * i, 3);
        e.setValue(w.k, 4);
        e.dispatchThreads(mtl.Size.of(w.k * w.n / 2, 1, 1), mtl.Size.of(256, 1, 1));
    }
    if (lp.decode) |d| {
        e.setPipeline(d.pack);
        for (decode_offsets, 0..) |offset, i| {
            const off = offset orelse continue;
            const w = matrices[i].?;
            e.setBuffer(w.w.buf, w.w.off, 0);
            e.setBuffer(w.s.buf, w.s.off, 1);
            e.setBuffer(buf, off, 2);
            e.setBuffer(flags, 4 * i, 3);
            e.setValue(w.k, 4);
            e.dispatchThreads(mtl.Size.of(w.k * w.n / 8, 1, 1), mtl.Size.of(256, 1, 1));
        }
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.LanePackingFailed;
    var n: usize = 0;
    for (offsets, 0..) |offset, i| {
        if (invalid[i] != 0 or (offset == null and decode_offsets[i] == null)) continue;
        if (decode_offsets[i]) |at| matrices[i].?.decode = .{ .buf = buf, .off = at };
        if (offset) |off| matrices[i].?.lane = .{ .buf = buf, .off = off };
        n += 1;
    }
    if (n > 0) l.lane_shadow = buf else buf.deinit();
    return n;
}

/// Build a pre-scaled FP16 shadow buffer for this layer's dense FP8 projections on GPU (TF-12).
pub fn buildF16Shadow(l: anytype, device: mtl.Device, queue: mtl.Queue, unpack: mtl.Pipeline) !void {
    const Fp8 = @TypeOf(l.wq_a);
    if (l.x3 != null or l.f16_shadow != null) return;
    var targets: [10]*Fp8 = undefined;
    var nt: usize = 0;
    const base = [_]*Fp8{ &l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b, &l.shared[0], &l.shared[1], &l.shared[2] };
    for (base) |p| if (p.n > 0 and p.k >= 32 and p.k % 32 == 0 and p.n % 32 == 0) {
        targets[nt] = p;
        nt += 1;
    };
    if (l.ix_wq_b) |*ix| if (ix.n > 0 and ix.k >= 32 and ix.k % 32 == 0 and ix.n % 32 == 0) {
        targets[nt] = ix;
        nt += 1;
    };
    if (l.engram) |*eng| if (eng.wkv.n > 0 and eng.wkv.k >= 32 and eng.wkv.k % 32 == 0 and eng.wkv.n % 32 == 0) {
        targets[nt] = &eng.wkv;
        nt += 1;
    };
    var shifts: [10]i32 = undefined;
    var offs: [10]usize = undefined;
    var eligible: [10]bool = @splat(false);
    var total: usize = 0;
    for (targets[0..nt], 0..) |p, idx| {
        const sc_len = @as(usize, p.n / 32) * @as(usize, p.k / 32);
        const sc_bytes = p.s.buf.contents()[p.s.off..][0..sc_len];
        var s_min: u8 = 254;
        var s_max: u8 = 0;
        var has_nan = false;
        for (sc_bytes) |b| {
            if (b == 255) {
                has_nan = true;
                break;
            }
            if (b < s_min) s_min = b;
            if (b > s_max) s_max = b;
        }
        if (has_nan or s_min < 10 or s_max > 246 or @as(i32, s_max) - @as(i32, s_min) > 11) continue;
        // Max E4M3 = 448; shift <= 133 - s_max keeps max <= 28672 << 65504 and min >= 2^-14 for spread <= 11.
        shifts[idx] = 133 - @as(i32, s_max);
        total = std.mem.alignForward(usize, total, 16);
        offs[idx] = total;
        total += @as(usize, p.n) * @as(usize, p.k) * 2;
        eligible[idx] = true;
    }
    if (total == 0) return;
    const buf = try device.buffer(total, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    for (targets[0..nt], 0..) |p, idx| {
        if (!eligible[idx]) continue;
        const scale_mul: f32 = std.math.ldexp(@as(f32, 1.0), shifts[idx]);
        enc.setPipeline(unpack);
        enc.setBuffer(p.w.buf, p.w.off, 0);
        enc.setBuffer(p.s.buf, p.s.off, 1);
        enc.setBuffer(buf, offs[idx], 2);
        enc.setValue([3]u32{ p.k, p.n, @bitCast(scale_mul) }, 3);
        enc.dispatchThreads(mtl.Size.of(p.k / 32, p.n, 1), mtl.Size.of(@min(p.k / 32, 16), @min(p.n, 16), 1));
    }
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.F16ShadowUnpackFailed;
    l.f16_shadow = buf;
    for (targets[0..nt], 0..) |p, idx| {
        if (!eligible[idx]) continue;
        p.f16 = .{ .buf = buf, .off = offs[idx] };
        p.f16_inv_scale = std.math.ldexp(@as(f32, 1.0), -shifts[idx]);
    }
}
