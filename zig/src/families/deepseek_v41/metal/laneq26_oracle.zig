//! Host LQ26 contract for the C packer, Apple9 scalar decode and padded simdgroup tiles.
const std = @import("std");
const t = std.testing;
const aq = @import("laneq3_oracle.zig");
const bf = aq.bf16ToF32;
const round = aq.bf16Round;
const Packed = extern struct {
    n: u32,
    k: u32,
    slabs: u32,
    count: u32,
    qw: [*]const u32,
    tails: [*]const u16,
    tags: [*]const u8,
    offsets: [*]const u32,
    entries: ?[*]const u32,
};

extern fn laneq2p6_pack_mxfp4([*]const u8, [*]const u8, u32, u32, c_int, *Packed) c_int;
extern fn laneq2p6_free(*Packed) void;
extern fn laneq2p6_gemm_bf16_oracle(*const Packed, [*]const u16, u32, [*]f32) c_int;
extern fn laneq2p6_w13_swiglu_oracle(*const Packed, *const Packed, [*]const u16, [*]const f32, u32, f32, u32, [*]u16) c_int;
extern fn laneq_f32_to_bf16(f32) u16;
extern fn laneq_apply_swiglu_bf16([*]const f32, [*]const f32, [*]const f32, u32, u32, f32, u32, [*]u16) void;

const book = [_]u32{
    0xbd8c42ee, 0x4224b0b4, 0xc2fa371b, 0x37c440b9, 0xabefc620, 0x345bbd12, 0xc665c27e, 0x42b8c627,
    0x4666c081, 0x3bde43e0, 0x44003f7d, 0xc2e2bdb5, 0xc6664281, 0xc293433c, 0x382c3746, 0xc09d466a,
    0x3fbbbf83, 0xbcfd3e64, 0x37a9c2ee, 0x4294c293, 0xc1e1c66a, 0x3d09c81d, 0xbde8bde9, 0xc3304058,
    0xbe6d337b, 0x4096400a, 0x3bc14673, 0xbdebc2ee, 0x46703d83, 0xc2eec2ef, 0xc65f993e, 0x440044c7,
};
const modes = [_]f32{ 1, 0.5, 0.25, 0.125, 2, 4, 8, 16, 32, -1, -0.5, -2, -4, -8, -16, -32 };

fn half(bits: u32) f32 {
    return @as(f16, @bitCast(@as(u16, @truncate(bits))));
}

fn scalar(w: Packed, x: []const u16, y: []f32) void {
    for (0..w.n) |n| {
        var q: [4]f32 = @splat(0);
        for (0..w.k / 128) |g| {
            for (0..4) |l| {
                const i = ((n / 8) * (w.k / 128) + g) * 32 + n % 8 * 4 + l;
                const scale = modes[(w.tags[i / 2] >> @intCast((l & 1) * 4)) & 15] / 128;
                var lo: f32 = 0;
                var hi: f32 = 0;
                for (0..16) |j| {
                    const idx = aq.lq3Get5(w.qw[2 * i], w.qw[2 * i + 1], w.tails[i], @intCast(j));
                    const k = g * 128 + l * 32 + j * 2;
                    lo = @mulAdd(f32, half(book[idx]), bf(x[k]), lo);
                    hi = @mulAdd(f32, half(book[idx] >> 16), bf(x[k + 1]), hi);
                }
                q[l] = @mulAdd(f32, lo + hi, scale, q[l]);
            }
        }
        var sum = (q[0] + q[1]) + (q[2] + q[3]);
        for (w.offsets[n / 8]..w.offsets[n / 8 + 1]) |i| {
            const v = w.entries.?[i];
            if ((v >> 13) & 7 == n % 8) sum = @mulAdd(f32, half(v >> 16), bf(x[v & 8191]), sum);
        }
        y[n] = sum;
    }
}

// Unpack 80 bits per lane and accumulate 8x8 FP32 tiles including zero-padded rows.
fn mma(w: Packed, x: []const u16, pairs: ?[]const u32, hits: usize, topk: u32, out: []f32) void {
    for (0..w.n / 8) |strip| {
        var y = std.mem.zeroes([32][8]f32);
        for (0..w.k / 128) |g| {
            var tile: [8][136]f16 = undefined;
            var tokens = std.mem.zeroes([32][136]f16);
            for (0..hits) |r| {
                const tok = if (pairs) |ps| ps[r] / topk else r;
                for (0..128) |k| tokens[r][k] = @floatCast(bf(x[tok * w.k + g * 128 + k]));
            }
            for (0..32) |lane| {
                const i = (strip * (w.k / 128) + g) * 32 + lane;
                var bits = @as(u80, w.qw[i * 2]) | (@as(u80, w.qw[i * 2 + 1]) << 32) | (@as(u80, w.tails[i]) << 64);
                const tag = w.tags[i >> 1];
                const scale = modes[if (i % 2 == 0) tag & 15 else tag >> 4] / 128;
                for (0..16) |j| {
                    const pair: [2]f16 = @bitCast(book[@as(u5, @truncate(bits))]);
                    bits >>= 5;
                    for (pair, 0..) |value, d| tile[lane / 4][lane % 4 * 32 + 2 * j + d] = @floatCast(@as(f32, value) * scale);
                }
            }
            for (0..16) |block| for (0..32) |r| {
                for (0..8) |n| {
                    var dot: f32 = 0;
                    for (block * 8..block * 8 + 8) |k| dot += @as(f32, tile[n][k]) * @as(f32, tokens[r][k]);
                    y[r][n] += dot;
                }
            };
        }
        for (0..hits) |r| {
            const tok = if (pairs) |ps| ps[r] / topk else r;
            for (w.offsets[strip]..w.offsets[strip + 1]) |i| {
                const v = w.entries.?[i];
                const n = (v >> 13) & 7;
                y[r][n] = @mulAdd(f32, half(v >> 16), bf(x[tok * w.k + (v & 8191)]), y[r][n]);
            }
            @memcpy(out[r * w.n + strip * 8 ..][0..8], &y[r]);
        }
    }
}

// A single output in K8 order, independent of the tile unpack, token gather and scatter.
fn referenceMmaStore(w: Packed, n: usize, x: []const u16) u16 {
    var sum: f32 = 0;
    for (0..w.k / 8) |b| {
        var dot: f32 = 0;
        const lane = ((n / 8) * (w.k / 128) + b / 16) * 32 + (n % 8) * 4 + b / 4 % 4;
        const mode = (w.tags[lane / 2] >> @intCast(4 * (lane % 2))) & 15;
        for (0..8) |j| {
            const k = b * 8 + j;
            const code = aq.lq3Get5(w.qw[lane * 2], w.qw[lane * 2 + 1], w.tails[lane], @intCast(k / 2 % 16));
            const value = half(book[code] >> @intCast((j % 2) * 16));
            const weight: f16 = @floatCast(value * (modes[mode] / 128));
            const input: f16 = @floatCast(bf(x[k]));
            dot += @as(f32, weight) * @as(f32, input);
        }
        sum += dot;
    }
    for (w.offsets[n / 8]..w.offsets[n / 8 + 1]) |i| {
        const v = w.entries.?[i];
        if ((v >> 13) & 7 == n % 8) sum = @mulAdd(f32, half(v >> 16), bf(x[v & 8191]), sum);
    }
    return laneq_f32_to_bf16(sum);
}

fn activate(g: []const f32, u: []const f32, rw: f32, out: []u16) void {
    for (0..out.len / 32) |b| {
        var vals: [32]f32 = undefined;
        for (&vals, 0..) |*v, j| {
            const i = b * 32 + j;
            const gate = bf(round(g[i]));
            const up = bf(round(u[i]));
            const gc = if (std.math.isNan(gate)) gate else @min(10, gate);
            const uc = if (std.math.isNan(up)) up else std.math.clamp(up, -10, 10);
            v.* = (gc / (1 + @exp(-gc))) * uc * rw;
        }
        aq.actQuantBlock32(&vals);
        for (vals, 0..) |v, j| out[b * 32 + j] = round(v);
    }
}

fn packFixture(rng: std.Random, comptime n: u32, comptime k: u32) !Packed {
    var data: [n * k / 2]u8 = undefined;
    var scale: [n * k / 32]u8 = undefined;
    rng.bytes(&data);
    for (&scale) |*s| s.* = 118 + @as(u8, rng.int(u2));
    scale[1] = 126;
    var w: Packed = undefined;
    try t.expectEqual(0, laneq2p6_pack_mxfp4(&data, &scale, n, k, 1, &w));
    errdefer laneq2p6_free(&w);
    try t.expect(w.count > 0);
    return w;
}

test "laneq26 independent padded MMA versus C and Zig scalar W13, SwiGLU, AQ and W2" {
    const h = 256;
    const n = 128;
    const topk = 6;
    const pairs = [_]u32{ 95, 13, 0, 33, 58, 46, 84, 54, 67, 9, 26 };
    const hits = pairs.len;
    var prng = std.Random.DefaultPrng.init(174);
    const rng = prng.random();
    var w1 = try packFixture(rng, n, h);
    defer laneq2p6_free(&w1);
    var w3 = try packFixture(rng, n, h);
    defer laneq2p6_free(&w3);
    var w2 = try packFixture(rng, h, n);
    defer laneq2p6_free(&w2);
    var x: [16 * h]u16 = undefined;
    for (&x) |*v| v.* = round(rng.float(f32) * 2 - 1);
    var act: [hits * n]u16 = undefined;
    var tiled: [hits * n]u16 = undefined;
    var gate: [hits * n + 1]f32 = @splat(42);
    var up: [hits * n + 1]f32 = @splat(42);
    mma(w1, &x, &pairs, hits, topk, &gate);
    mma(w3, &x, &pairs, hits, topk, &up);
    try t.expect(gate[hits * n] == 42 and up[hits * n] == 42);
    for (pairs, 0..) |p, i| {
        const input = x[p / topk * h ..][0..h];
        var g: [n]f32 = undefined;
        var u: [n]f32 = undefined;
        var ref: [n]f32 = undefined;
        var c_act: [n]u16 = undefined;
        const rw = [_]f32{rng.float(f32)};
        scalar(w1, input, &g);
        scalar(w3, input, &u);
        try t.expectEqual(0, laneq2p6_gemm_bf16_oracle(&w1, input, 1, &ref));
        try t.expectEqualSlices(u8, std.mem.asBytes(&ref), std.mem.asBytes(&g));
        const start = i * n;
        activate(&g, &u, rw[0], act[start..][0..n]);
        try t.expectEqual(0, laneq2p6_w13_swiglu_oracle(&w1, &w3, input, &rw, 1, 10, 1, &c_act));
        try t.expectEqualSlices(u16, &c_act, act[start..][0..n]);
        activate(gate[start..], up[start..], rw[0], tiled[start..][0..n]);
    }
    try t.expectEqualSlices(u16, &act, &tiled);
    var y: [hits * h + 1]f32 = @splat(42);
    mma(w2, &tiled, null, hits, topk, &y);
    try t.expectEqual(@as(f32, 42), y[hits * h]);
    var ref: [hits * h]f32 = undefined;
    try t.expectEqual(0, laneq2p6_gemm_bf16_oracle(&w2, &act, hits, &ref));
    for (0..hits) |r| {
        var down: [h]f32 = undefined;
        scalar(w2, act[r * n ..], &down);
        try t.expectEqualSlices(f32, ref[r * h ..][0..h], &down);
    }
    for (ref, y[0 .. hits * h], 0..) |a, b, i| {
        try t.expectApproxEqAbs(a, b, 0.00001);
        try t.expectEqual(laneq_f32_to_bf16(a), round(a));
        try t.expectEqual(referenceMmaStore(w2, i % h, tiled[i / h * n ..]), round(b));
        // The K8 and four-lane sums straddle three BF16 midpoints in this fixed fixture.
        const bits: [2]u16 = switch (i) {
            115 => .{ 0xb63d, 0xb63e },
            1085 => .{ 0xc002, 0xc001 },
            1200 => .{ 0xbb34, 0xbb35 },
            else => .{ round(a), round(a) },
        };
        try t.expectEqual(bits, [2]u16{ round(a), round(b) });
    }
    // Only corrupt the MMA activation. W2 must observe the different buffer.
    @memset(&tiled, round(1));
    mma(w2, &tiled, null, hits, topk, &y);
    try t.expect(@abs(y[0] - ref[0]) > 0.01);
}

test "laneq26 E4M3 rounds halfway down and up to even with unit scale" {
    var vals: [32]f32 = @splat(0);
    vals[0] = 448;
    vals[1] = 1.0625;
    vals[2] = 1.1875;
    vals[3] = -0.0;
    vals[4] = -1.1875;
    aq.actQuantBlock32(&vals);
    for ([_]u16{ 0x43e0, 0x3f80, 0x3fa0, 0x8000, 0xbfa0 }, 0..) |bits, i| try t.expectEqual(bits, round(vals[i]));
}

test "laneq26 AQ matches C signed zero and block-wide NaN" {
    var up: [32]f32 = @splat(0);
    const gate: [32]f32 = @splat(1);
    up[0] = -0.0;
    up[1] = 1.0625;
    up[2] = 1.1875;
    up[3] = 448;
    var actual: [32]u16 = undefined;
    var c: [32]u16 = undefined;
    for ([_]f32{ 0, std.math.nan(f32) }) |v| {
        up[31] = v;
        activate(&gate, &up, 1, &actual);
        laneq_apply_swiglu_bf16(&gate, &up, &.{1}, 1, 32, 10, 1, &c);
        try t.expectEqualSlices(u16, &c, &actual);
        if (std.math.isNan(v)) try t.expect(std.mem.allEqual(u16, &actual, 0x7fc0)) else try t.expectEqual(0x8000, actual[0]);
    }
}
