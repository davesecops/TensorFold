//! DSpark's private vocabulary head. FP8 is the default. MXFP4 is a draft-only opt-in.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;

/// Codes then scales in one buffer. FP8 scales 32 by 32 blocks, MXFP4 scales 32 values per column.
pub const Head = struct {
    buf: mtl.Buffer,
    fp8: ?weights.Fp8 = null,
    fp4: ?mtl.Pipeline = null,
    scale_offset: usize = 0,

    pub fn deinit(h: *Head) void {
        if (h.fp4) |pipe| pipe.deinit();
        h.buf.deinit();
    }
};

/// The release's bf16 head quantized for the drafter; null without a bf16 head.weight (EXL3 keeps a trellis).
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !?Head {
    const n: usize = c.vocab;
    const k: usize = c.hidden;
    if (n % 32 != 0 or k % 32 != 0) return null;
    const info = pack.get("head.weight") orelse return null;
    if (!info.is(.bf16, &.{ n, k })) return error.BadNativeTensor;
    const src = try a.alloc(u16, n * k);
    defer a.free(src);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(src));
    if (try @import("sys").environment.read(bool, "TF_DSV41_DSPARK_HEAD_FP4", false))
        return try loadFp4(device, src, n, k);
    const soff = std.mem.alignForward(usize, n * k, 256);
    const sbytes = n / 32 * (k / 32);
    const buf = try device.buffer(soff + sbytes, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const out = buf.contents();
    quantize(src, n, k, out[0 .. n * k], out[soff..][0..sbytes]);
    return .{ .buf = buf, .fp8 = .{ .w = .{ .buf = buf }, .s = .{ .buf = buf, .off = soff }, .k = @intCast(k), .n = @intCast(n) } };
}

const max_workers = 16;

/// bf16 w [n][k] into E4M3 codes [n][k] and E8M0 scales [n / 32][k / 32]; workers take whole block rows.
pub fn quantize(w: []const u16, n: usize, k: usize, codes: []u8, scales: []u8) void {
    const rows = n / 32;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
    const per = (rows + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, blockRows, .{ w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per) }) catch null;
    blockRows(w, k, codes, scales, 0, @min(rows, per));
    for (1..workers) |i| if (threads[i]) |t| t.join() else blockRows(w, k, codes, scales, @min(rows, i * per), @min(rows, (i + 1) * per));
}

/// Block rows [first, last): each 32x32 block's scale, then its codes.
fn blockRows(w: []const u16, k: usize, codes: []u8, scales: []u8, first: usize, last: usize) void {
    for (first..last) |br| for (0..k / 32) |bc| {
        var amax: f32 = 0;
        for (0..32) |r| for (w[(br * 32 + r) * k + bc * 32 ..][0..32]) |b| {
            amax = @max(amax, @abs(bf16(b)));
        };
        const e = scaleExp(amax);
        scales[br * (k / 32) + bc] = @intCast(e + 127);
        for (0..32) |r| {
            const at = (br * 32 + r) * k + bc * 32;
            for (w[at..][0..32], codes[at..][0..32]) |b, *q| q.* = e4m3(std.math.ldexp(bf16(b), -e));
        }
    };
}

const bf16 = @import("bf16_round").value;

/// The least power of two 2^e with amax <= 448 * 2^e, e in [-126, 120] (E8M0 codes 1 to 247; 0 for a zero block).
fn scaleExp(amax: f32) i32 {
    if (!(amax > 0) or !std.math.isFinite(amax)) return 0;
    var e: i32 = @intFromFloat(@ceil(std.math.log2(amax / 448.0)));
    while (e < 120 and amax > std.math.ldexp(@as(f32, 448), e)) e += 1;
    while (e > -126 and amax <= std.math.ldexp(@as(f32, 448), e - 1)) e -= 1;
    return std.math.clamp(e, -126, 120);
}

/// E4M3 (the fn form: no infinity, 0x7F NaN) of v, nearest even, saturating at 448.
pub fn e4m3(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a >= 0x43E00000) return sign | 0x7E; // 448 and past it (and NaN, never in a finite head)
    if (a < 0x3C800000) {
        // under 2^-6: steps of 2^-9, so a * 512 rounded to even (8 is 2^-6 itself, code 0x08)
        const x = @as(f32, @bitCast(a)) * 512.0;
        const f = @floor(x);
        const d = x - f;
        const q: u8 = @intFromFloat(f);
        return sign | (q + @intFromBool(d > 0.5 or (d == 0.5 and q & 1 == 1)));
    }
    // three mantissa bits kept, nearest even; a carry moves the exponent up exactly
    const r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20;
    const code = ((r >> 3) - (127 - 7) * 1) << 3 | (r & 7);
    return sign | @as(u8, @intCast(@min(code, 0x7E)));
}

test "E4M3 codes round-trip every finite code and round ties to even" {
    const dec = host.engram_rows.e4m3;
    for (0..256) |i| {
        const code: u8 = @intCast(i);
        if (code & 0x7F == 0x7F) continue;
        try std.testing.expectEqual(code, e4m3(dec(code)));
    }
    try std.testing.expectEqual(@as(u8, 0x38), e4m3(1.0625)); // between 1 and 1.125: to 1
    try std.testing.expectEqual(@as(u8, 0x3A), e4m3(1.1875)); // between 1.125 and 1.25: to 1.25
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3(1000));
    try std.testing.expectEqual(@as(u8, 0x00), e4m3(0x1p-11)); // a quarter step: 0
    try std.testing.expectEqual(@as(u8, 0x02), e4m3(0x1p-9 * 2.5)); // 2.5 steps: to 2
    try std.testing.expectEqual(@as(u8, 0x81), e4m3(-0x1p-9));
}

test "a block's scale puts its largest magnitude at or under 448, and the codes decode within half a step" {
    const a = std.testing.allocator;
    const n = 64;
    const k = 96;
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    var prng = std.Random.DefaultPrng.init(3);
    for (w, 0..) |*b, i| {
        const v = (prng.random().float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), @as(i32, @intCast(i % 7)) - 9);
        b.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    const codes = try a.alloc(u8, n * k);
    defer a.free(codes);
    var scales: [(n / 32) * (k / 32)]u8 = undefined;
    quantize(w, n, k, codes, &scales);
    const one = try a.alloc(u8, n * k);
    defer a.free(one);
    var s1: [(n / 32) * (k / 32)]u8 = undefined;
    blockRows(w, k, one, &s1, 0, n / 32);
    try std.testing.expectEqualSlices(u8, one, codes);
    try std.testing.expectEqualSlices(u8, &s1, &scales);
    for (0..n) |r| for (0..k) |i| {
        const e = @as(i32, scales[(r / 32) * (k / 32) + i / 32]) - 127;
        const got = host.engram_rows.e4m3(codes[r * k + i]) * std.math.ldexp(@as(f32, 1), e);
        const want = bf16(w[r * k + i]);
        try std.testing.expect(@abs(want) <= 448 * std.math.ldexp(@as(f32, 1), e));
        try std.testing.expect(@abs(got - want) <= @max(@abs(want) / 16, std.math.ldexp(@as(f32, 1), e - 10)));
    };
}

/// Nearest-even E2M1. Preserve the sign of zero, including rounded zeros.
fn fp4Code(v: f32) u8 {
    const x = @abs(v);
    const mag: u8 = if (x <= 0.25) 0 else if (x < 0.75) 1 else if (x <= 1.25) 2 else if (x < 1.75) 3 else if (x <= 2.5) 4 else if (x < 3.5) 5 else if (x <= 5) 6 else 7;
    return mag | @as(u8, @intFromBool(std.math.signbit(v))) << 3;
}

fn packFp4(src: []const u16, k: usize, codes: []u8, scales: []u8, first: usize, last: usize) void {
    for (first..last) |tile| for (0..k / 32) |g| {
        var q: [8][32]u8 = undefined;
        const block = tile * (k / 32) + g;
        for (0..8) |col| {
            const w = src[(tile * 8 + col) * k + g * 32 ..][0..32];
            var max_bits: u16 = 0;
            for (w) |b| max_bits = @max(max_bits, b & 0x7fff);
            // Smallest normal power of two covering the block at magnitude 6.
            const bias = @max(1, @as(i32, max_bits >> 7) - 2 + @as(i32, @intFromBool(max_bits & 127 > 64)));
            scales[block * 8 + col] = @intCast(bias);
            const inv = bf16(@intCast((254 - bias) * 128));
            for (w, &q[col]) |b, *out| out.* = fp4Code(bf16(b) * inv);
        }
        for (0..32) |lane| {
            const m = (lane / 4 & 4) + lane / 2 % 4;
            const n = (lane / 4 & 2) * 2 + lane % 2 * 2;
            for (0..4) |j| {
                const i = m + 8 * j;
                codes[block * 128 + 4 * lane + j] = q[n][i] | (q[n + 1][i] << 4);
            }
        }
    };
}

fn loadFp4(device: mtl.Device, src: []const u16, n: usize, k: usize) !Head {
    if (src.len > std.math.maxInt(u32)) return error.BadNativeTensor;
    for (src) |b| if (b & 0x7f80 == 0x7f80) return error.BadNativeTensor;
    const lib = try mtl.Library.fromSource(device, @import("kernel_sources").dsv41.dspark_head, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_draft_fp4", false);
    errdefer pipe.deinit();
    const off = n * k / 2;
    const buf = try device.buffer(off + n * k / 32, mtl.ResourceOptions.shared);
    const codes = buf.contents()[0..off];
    const scales = buf.contents()[off..][0 .. n * k / 32];
    const tiles = n / 8;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, tiles);
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, packFp4, .{ src, k, codes, scales, tiles * i / workers, tiles * (i + 1) / workers }) catch null;
    packFp4(src, k, codes, scales, 0, tiles / workers);
    for (1..workers) |i| if (threads[i]) |t| t.join() else packFp4(src, k, codes, scales, tiles * i / workers, tiles * (i + 1) / workers);
    std.log.info("dsv41 MXFP4 draft head {d} bytes", .{buf.length()});
    return .{ .buf = buf, .fp4 = pipe, .scale_offset = off };
}

test "draft FP4 uses signed zero, ties to even, and one scale per column per group" {
    const eq = std.testing.expectEqual;
    const x = [_]f32{ -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6 };
    for (x, [_]u8{ 8, 0, 2, 2, 4, 4, 6, 6, 15 }) |v, c| try eq(c, fp4Code(v));
    var w: [8 * 32]u16 = undefined;
    for (&w, 0..) |*b, i| b.* = @intCast((127 + i / 32) * 128 + if (i % 32 == 31) @as(usize, 64) else 0);
    var codes: [128]u8 = undefined;
    var scales: [8]u8 = undefined;
    packFp4(&w, 32, &codes, &scales, 0, 1);
    for (scales, 0..) |b, i| try eq(@as(u8, @intCast(125 + i)), b);
    for (codes, 0..) |v, i| try eq(@as(u8, if ((i / 4 & 16) != 0 and (i / 8 % 4) == 3 and i % 4 == 3) 0x77 else 0x66), v);
}
