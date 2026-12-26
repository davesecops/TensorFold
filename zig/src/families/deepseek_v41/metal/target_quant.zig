//! Lossy target vocabulary projections only. The draft owns its own head.
const std = @import("std");
const mtl = @import("metal");
const src = @import("kernel_sources").dsv41;
const shape = @import("fp8_mma_shape.zig");
const Ref = @import("glue.zig").Ref;
pub const named = @import("dsv41").named_mxfp4;

pub const Head = struct {
    buf: mtl.Buffer,
    pipe: mtl.Pipeline,
    scale_off: usize,
    k: u32,
    n: u32,
    mode: named.HeadMode,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, w: Ref, k: u32, n: u32, mode: named.HeadMode) !Head {
        // The FP8 reduction covers at most 16 SIMD groups x 16 groups of 32.
        if (mode == .bf16 or n == 0 or n % 32 != 0 or k == 0 or k % 128 != 0 or k > 8192)
            return error.BadTargetHead;
        const count = try std.math.mul(u32, n, k);
        try shape.span(w.off, w.buf.length(), @as(usize, count) * 2, 2);
        const raw = w.buf.contents()[w.off..][0 .. @as(usize, count) * 2];
        const bf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
        // Bound the logarithm and the squared-error search on corrupt inputs.
        for (bf) |bits| {
            const mag = bits & 0x7fff;
            if (mag > (180 << 7) or (mag != 0 and mag < (27 << 7))) return error.BadTargetHead;
        }
        const fp4 = mode == .mxfp4;
        const source: []const u8 = if (fp4) src.dspark_head else "#define TF_DSV41_TARGET_128 1\n" ++ src.fp8_decode;
        const lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, if (fp4) "tf_dsv41_draft_fp4" else "tf_dsv41_lane8_16_16", false);
        errdefer pipe.deinit();
        const off: usize = if (fp4) count / 2 else count;
        const buf = try device.buffer(off + (if (fp4) count / 32 else count / 128), mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const dst = buf.contents()[0..buf.length()];
        if (fp4) {
            const pair = try named.quantBf16ToMxfp4(a, raw, n, k);
            defer a.free(pair.w);
            defer a.free(pair.s);
            interleave(pair, dst, n, k);
        } else {
            parallelTiles(n / 8, Fp8Pack{ .bf = bf, .dst = dst, .off = off, .k = k });
        }
        return .{ .buf = buf, .pipe = pipe, .scale_off = off, .k = k, .n = n, .mode = mode };
    }

    pub fn deinit(h: Head) void {
        h.pipe.deinit();
        h.buf.deinit();
    }

    pub fn encode(h: Head, e: mtl.ComputeEncoder, x: Ref, y: Ref, rows: u32) !void {
        if (rows == 0 or rows > std.math.maxInt(u32) / @max(h.n, h.k)) return error.BadTargetHead;
        try shape.span(x.off, x.buf.length(), @as(usize, rows) * h.k * 2, 4);
        try shape.span(y.off, y.buf.length(), @as(usize, rows) * h.n * 4, 8);
        e.setPipeline(h.pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(h.buf, 0, 1);
        e.setBuffer(h.buf, h.scale_off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue([4]u32{ h.k, h.n, rows, 0 }, 4);
        e.dispatchGroups(mtl.Size.of(h.n / 8, (rows + 7) / 8, 1), mtl.Size.of(if (h.mode == .mxfp4) 128 else 512, 1, 1));
    }
};

fn parallelTiles(tiles: usize, job: anytype) void {
    const workers = @min(tiles, 16);
    var threads: [16]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, @TypeOf(job).run, .{ job, tiles * i / workers, tiles * (i + 1) / workers }) catch null;
    job.run(0, tiles / workers);
    for (1..workers) |i| if (threads[i]) |t| t.join() else job.run(tiles * i / workers, tiles * (i + 1) / workers);
}

const Cell = struct { m: usize, n: usize };
fn cell(lane: usize) Cell {
    return .{ .m = (lane / 4 & 4) + lane / 2 % 4, .n = (lane / 4 & 2) * 2 + lane % 2 * 2 };
}

/// Transpose the named helper's row-major 1x32 pairs into DSpark fragment order.
pub fn interleave(pair: named.QuantPair, dst: []u8, n: usize, k: usize) void {
    std.debug.assert(n > 0 and n % 8 == 0 and k % 32 == 0 and pair.w.len == n * k / 2 and pair.s.len == n * k / 32 and dst.len >= pair.w.len + pair.s.len);
    parallelTiles(n / 8, Fp4Pack{ .pair = pair, .dst = dst, .groups = k / 32 });
}

const Fp4Pack = struct {
    pair: named.QuantPair,
    dst: []u8,
    groups: usize,

    fn run(p: @This(), start: usize, end: usize) void {
        for (start..end) |tile| for (0..p.groups) |g| {
            const block = tile * p.groups + g;
            const base = tile * 8 * p.groups + g;
            for (0..8) |c| p.dst[p.pair.w.len + block * 8 + c] = p.pair.s[base + c * p.groups];
            for (0..32) |lane| {
                const pos = cell(lane);
                const shift: u3 = @intCast((pos.m & 1) * 4);
                const at = (base + pos.n * p.groups) * 16 + pos.m / 2;
                for (0..4) |j| {
                    const lo = p.pair.w[at + j * 4] >> shift;
                    const hi = p.pair.w[at + p.groups * 16 + j * 4] >> shift;
                    p.dst[block * 128 + lane * 4 + j] = (lo & 15) | (hi << 4);
                }
            }
        };
    }
};

/// Each 128-wide group holds four lane8 fragments. Unlike native dense FP8,
/// the eight output columns each have their own E8M0 scale.
const Fp8Pack = struct {
    bf: []const u16,
    dst: []u8,
    off: usize,
    k: usize,

    fn run(p: @This(), start: usize, end: usize) void {
        for (start..end) |tile| for (0..p.k / 128) |group| {
            var codes: [8][128]u8 = undefined;
            const block = tile * (p.k / 128) + group;
            for (0..8) |col| {
                const vals = p.bf[(tile * 8 + col) * p.k + group * 128 ..][0..128];
                var peak: u16 = 0;
                for (vals) |v| peak = @max(peak, v & 0x7fff);
                // 448 = 1.75 * 2^8. Round the required power of two up.
                const sc: u8 = if (peak == 0) 127 else @intCast((peak >> 7) - 8 + @as(u16, @intFromBool((peak & 127) > 96)));
                p.dst[p.off + block * 8 + col] = sc;
                const inv = named.ue8m0ToF32(254 - sc);
                for (vals, &codes[col]) |v, *q| q.* = named.f32ToE4M3(@as(f32, @bitCast(@as(u32, v) << 16)) * inv);
            }
            for (0..4) |g| for (0..32) |lane| {
                const pos = cell(lane);
                const at = (block * 4 + g) * 256 + lane * 8;
                for (0..4) |j| {
                    const i = 32 * g + pos.m + 8 * j;
                    const dst = at + j / 2 * 4 + j % 2;
                    p.dst[dst] = codes[pos.n][i];
                    p.dst[dst + 2] = codes[pos.n + 1][i];
                }
            };
        };
    }
};
