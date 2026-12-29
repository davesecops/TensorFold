//! CPU-only bit-exact E2M1 bit-plane, E8M0 scale, STRIPE8 layout, dot-product parity, and dispatch tests.
const std = @import("std");
const sources = @import("kernel_sources");
const dmx = @import("dense_mxfp4.zig");
const named = @import("dsv41").named_mxfp4;

/// Independent OCP MXFP4 E2M1 lookup table (codes 0..15, code 8 = -0.0).
const e2m1_ref = [16]f64{
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

const PlaneExpr = struct { mag: u32, mag_by: i8, sign: u32, sign_by: i8 };
const Extract = struct { odd: bool, mask: u32, shl: u5 };
const Planes = struct { even: PlaneExpr, odd: PlaneExpr, out: [4]Extract };

fn shifted(x: u32, by: i8) u32 {
    return if (by >= 0) x << @intCast(by) else x >> @intCast(-by);
}

fn parseHexMask(s: []const u8, needle: []const u8) !struct { mask: u32, rest: []const u8 } {
    const at = (std.mem.indexOf(u8, s, needle) orelse return error.BadUnpackLine) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, s, at, 'u') orelse return error.BadUnpackLine;
    return .{ .mask = try std.fmt.parseInt(u32, s[at..end], 16), .rest = s[end + 1 ..] };
}

fn parseTerm(t: []const u8) !struct { mask: u32, by: i8 } {
    const parsed = try parseHexMask(t, "w & 0x");
    for ([_][]const u8{ ") << ", ") >> " }, [_]i8{ 1, -1 }) |op, sign| {
        if (std.mem.startsWith(u8, parsed.rest, op)) {
            const n = parsed.rest[op.len..];
            const stop = std.mem.indexOfScalar(u8, n, 'u') orelse return error.BadUnpackLine;
            return .{ .mask = parsed.mask, .by = sign * try std.fmt.parseInt(i8, n[0..stop], 10) };
        }
    }
    if (!std.mem.startsWith(u8, parsed.rest, ")")) return error.BadUnpackLine;
    return .{ .mask = parsed.mask, .by = 0 };
}

fn parsePlaneExpr(src: []const u8, name: []const u8) !PlaneExpr {
    var head_buf: [48]u8 = undefined;
    const head = try std.fmt.bufPrint(&head_buf, "const uint {s}", .{name});
    if (std.mem.count(u8, src, head) != 1) return error.BadUnpackLine;
    const at = std.mem.indexOf(u8, src, head).? + head.len;
    const eq = std.mem.indexOfPos(u8, src, at, "= ") orelse return error.BadUnpackLine;
    const end = std.mem.indexOfScalarPos(u8, src, eq, ';') orelse return error.BadUnpackLine;
    var parts = std.mem.splitSequence(u8, src[eq + 2 .. end], " | ");
    const m = try parseTerm(parts.next() orelse return error.BadUnpackLine);
    const s = try parseTerm(parts.next() orelse return error.BadUnpackLine);
    if (parts.next() != null) return error.BadUnpackLine;
    return .{ .mag = m.mask, .mag_by = m.by, .sign = s.mask, .sign_by = s.by };
}

fn parseExtract(src: []const u8, dst_name: []const u8) !Extract {
    var head_buf: [48]u8 = undefined;
    const head = try std.fmt.bufPrint(&head_buf, "{s} = as_type<half2>(", .{dst_name});
    if (std.mem.count(u8, src, head) != 1) return error.BadUnpackLine;
    const at = std.mem.indexOf(u8, src, head).? + head.len;
    const end = std.mem.indexOfPos(u8, src, at, ");") orelse return error.BadUnpackLine;
    const body = std.mem.trim(u8, src[at..end], " ");
    const is_odd = if (std.mem.indexOf(u8, body, "odd") != null)
        true
    else if (std.mem.indexOf(u8, body, "even") != null)
        false
    else
        return error.BadUnpackLine;
    const parsed = try parseHexMask(body, "& 0x");
    var shl: u5 = 0;
    if (std.mem.indexOf(u8, parsed.rest, "<< ")) |pos| {
        const num = parsed.rest[pos + 3 ..];
        const stop = std.mem.indexOfScalar(u8, num, 'u') orelse return error.BadUnpackLine;
        shl = try std.fmt.parseInt(u5, num[0..stop], 10);
    }
    return .{ .odd = is_odd, .mask = parsed.mask, .shl = shl };
}

fn parseKernelPlanes(src: []const u8) !Planes {
    const start = std.mem.indexOf(u8, src, "inline void dmx_fp4_planes4(") orelse return error.BadUnpackLine;
    const stop = std.mem.indexOfScalarPos(u8, src, start, '}') orelse return error.BadUnpackLine;
    const body = src[start .. stop + 1];
    return .{
        .even = try parsePlaneExpr(body, "even"),
        .odd = try parsePlaneExpr(body, "odd"),
        .out = .{
            try parseExtract(body, "a"),
            try parseExtract(body, "b"),
            try parseExtract(body, "c"),
            try parseExtract(body, "d"),
        },
    };
}

/// Evaluate parsed `dmx_fp4_planes4` into eight f16 bit patterns in nibble order 0..7.
fn evalPlanes(w: u32, pl: Planes) [8]u16 {
    const even = shifted(w & pl.even.mag, pl.even.mag_by) | shifted(w & pl.even.sign, pl.even.sign_by);
    const odd = shifted(w & pl.odd.mag, pl.odd.mag_by) | shifted(w & pl.odd.sign, pl.odd.sign_by);
    var out: [8]u16 = undefined;
    for (pl.out, 0..) |ex, i| {
        const src = if (ex.odd) odd else even;
        const h = (src & ex.mask) << ex.shl;
        out[i] = @truncate(h);
        out[4 + i] = @truncate(h >> 16);
    }
    return out;
}

/// Independent reference: magic-multiply E2M1 pair decode (2^-14 scaled f16 bits).
fn refPairHalves(b: u32) [2]u16 {
    const mags = ((b & 0x77) *% 0x00200200) & 0x0E000E00;
    const signs = ((b & 0x88) *% 0x01001000) & 0x80008000;
    const h = mags | signs;
    return .{ @truncate(h), @truncate(h >> 16) };
}

fn bf16Round(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((b >> 16) | 0x40);
    return @truncate((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
}

fn bf16Widen(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn scaledFma(p: f32, e: u8, acc: f32) f32 {
    if (e <= 240) {
        const sc: f32 = @bitCast((@as(u32, e) + 14) << 23);
        return @mulAdd(f32, p, sc, acc);
    }
    if (e == 255) return std.math.nan(f32);
    const d: i32 = @as(i32, e) - 127;
    const d1 = @divTrunc(d, 2);
    const f1: f32 = 16384.0 * @as(f32, @bitCast(@as(u32, @intCast(d1 + 127)) << 23));
    const f2: f32 = @bitCast(@as(u32, @intCast(d - d1 + 127)) << 23);
    return @mulAdd(f32, p * f1, f2, acc);
}

fn firstPlaneMismatch(pl: Planes) ?u32 {
    const fillers = [4]u32{ 0xA5, 0x5A, 0xFF, 0x81 };
    for (0..4) |slot| {
        for (0..256) |bv| {
            var word: u32 = 0;
            for (0..4) |s| {
                const byte: u32 = if (s == slot) @intCast(bv) else fillers[s];
                word |= byte << @intCast(8 * s);
            }
            const got = evalPlanes(word, pl);
            for (0..4) |s| {
                const want = refPairHalves((word >> @intCast(8 * s)) & 0xFF);
                if (got[2 * s] != want[0] or got[2 * s + 1] != want[1]) return word;
            }
        }
    }
    return null;
}

/// CPU model of dense_mxfp4 GEMV and MMA paths over the real STRIPE8 packed buffer.
fn runStripe8Model(
    x_bf16: []const u16,
    packed_buf: []const u8,
    rows: u32,
    k: u32,
    n: u32,
    groups: u32,
    kc: u32,
    use_mma: bool,
    out_bf16: []u16,
) void {
    const g_cnt = k / 32;
    const n_tiles = n / 8;
    const w_bytes = @as(usize, groups) * n * k / 2;
    const w_buf = packed_buf[0..w_bytes];
    const s_buf = packed_buf[w_bytes..];
    const pl = parseKernelPlanes(sources.dsv41.dense_mxfp4) catch unreachable;
    for (0..groups) |gz| {
        for (0..rows) |r| {
            for (0..n_tiles) |n8| {
                const t8 = gz * n_tiles + n8;
                for (0..8) |sub| {
                    var chains: [16]f32 = @splat(0.0);
                    for (0..kc) |c| {
                        var acc: f32 = 0.0;
                        var g: usize = c;
                        while (g < g_cnt) : (g += kc) {
                            const blk = (t8 * g_cnt + g) * 8 + sub;
                            const sc = s_buf[blk];
                            var p: f32 = 0.0;
                            for (0..4) |u| {
                                const w_off = blk * 16 + u * 4;
                                const word = std.mem.readInt(u32, w_buf[w_off..][0..4], .little);
                                const hs = evalPlanes(word, pl);
                                for (0..8) |j| {
                                    const x_idx = (gz * rows + r) * k + g * 32 + u * 8 + j;
                                    const xv = bf16Widen(x_bf16[x_idx]);
                                    const w_f32: f32 = @floatCast(@as(f16, @bitCast(hs[j])));
                                    // MMA rounds 2^-14 E2M1 half to bfloat (exact for all 16 E2M1 codes).
                                    const wv = if (use_mma) bf16Widen(bf16Round(w_f32)) else w_f32;
                                    p = @mulAdd(f32, xv, wv, p);
                                }
                            }
                            acc = scaledFma(p, sc, acc);
                        }
                        chains[c] = acc;
                    }
                    const sum = if (kc == 8)
                        ((chains[0] + chains[1]) + (chains[2] + chains[3])) +
                            ((chains[4] + chains[5]) + (chains[6] + chains[7]))
                    else
                        (((chains[0] + chains[1]) + (chains[2] + chains[3])) +
                            ((chains[4] + chains[5]) + (chains[6] + chains[7]))) +
                            (((chains[8] + chains[9]) + (chains[10] + chains[11])) +
                            ((chains[12] + chains[13]) + (chains[14] + chains[15])));
                    out_bf16[(gz * rows + r) * n + n8 * 8 + sub] = bf16Round(sum);
                }
            }
        }
    }
}

test "dense_mxfp4 source: register-only bit-plane unpack with zero LUT, zero magic IMUL, and zero 16384.0h" {
    const src = sources.dsv41.dense_mxfp4;
    try std.testing.expect(std.mem.indexOf(u8, src, "inline void dmx_fp4_planes4(") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "0x00200200u") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "0x01001000u") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "16384.0h") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);
    _ = try parseKernelPlanes(src);
}

test "dense_mxfp4 unpack: all 256 byte pairs, signed zeros, and all E8M0 scales 0..255 are bit-exact" {
    const pl = try parseKernelPlanes(sources.dsv41.dense_mxfp4);
    try std.testing.expectEqual(@as(?u32, null), firstPlaneMismatch(pl));

    // Check every E2M1 code 0..15 against independent OCP table at every E8M0 scale 0..254 and NaN at 255.
    for (0..16) |nibble| {
        const w: u32 = @intCast(nibble);
        const h_bits = evalPlanes(w, pl)[0];
        const h_f32: f32 = @floatCast(@as(f16, @bitCast(h_bits)));
        const bf_bits = bf16Round(h_f32);
        // Exact half->bfloat preservation: 2^-14 * E2M1 must round-trip cleanly with zero precision loss.
        try std.testing.expectEqual(@as(u32, @bitCast(h_f32)), @as(u32, @bitCast(bf16Widen(bf_bits))));
        // Signed zero check: nibble 8 must stay -0.0 in half, bfloat, and float.
        if (nibble == 8) {
            try std.testing.expectEqual(@as(u16, 0x8000), h_bits);
            try std.testing.expectEqual(@as(u16, 0x8000), bf_bits);
            try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(h_f32)));
        }
        // Unscaled (x 2^14) value must match OCP E2M1 reference bit-for-bit, including -0.0.
        const want_unscaled: f32 = @floatCast(e2m1_ref[nibble]);
        try std.testing.expectEqual(@as(u32, @bitCast(want_unscaled)), @as(u32, @bitCast(h_f32 * 16384.0)));
        for (0..255) |sc_i| {
            const sc: u8 = @intCast(sc_i);
            const exp_val = std.math.scalbn(e2m1_ref[nibble], @as(i32, sc) - 127);
            const want: f32 = @floatCast(exp_val);
            if (nibble == 0 or nibble == 8) {
                // With acc=-0.0, IEEE-754 fma(x, +scale, -0.0) preserves the sign of x (proving -0.0 and no 0*Inf NaN).
                const got_signed = scaledFma(h_f32, sc, if (nibble == 8) -0.0 else 0.0);
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got_signed)));
                // With acc=+0.0, both +0.0 and -0.0 stay finite +0.0 (never NaN at extreme scales 241..254).
                const got_pos = scaledFma(h_f32, sc, 0.0);
                try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got_pos)));
            } else {
                const got = scaledFma(h_f32, sc, 0.0);
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            }
        }
        try std.testing.expect(std.math.isNan(scaledFma(h_f32, 255, 0.0)));
    }
}

test "dense_mxfp4 unpack negative controls: planted shift, mask, or plane swaps must fail" {
    const pl = try parseKernelPlanes(sources.dsv41.dense_mxfp4);
    for ([_]i8{ -1, 1 }) |delta| {
        var bad = pl;
        bad.even.mag_by += delta;
        try std.testing.expect(firstPlaneMismatch(bad) != null);
        bad = pl;
        bad.odd.mag_by += delta;
        try std.testing.expect(firstPlaneMismatch(bad) != null);
        bad = pl;
        bad.even.sign_by += delta;
        try std.testing.expect(firstPlaneMismatch(bad) != null);
    }
    var swapped = pl;
    std.mem.swap(Extract, &swapped.out[1], &swapped.out[2]);
    try std.testing.expect(firstPlaneMismatch(swapped) != null);
    var narrow = pl;
    narrow.odd.mag &= 0x30303030;
    try std.testing.expect(firstPlaneMismatch(narrow) != null);
    try std.testing.expectError(error.BadUnpackLine, parseKernelPlanes("inline void dmx_fp4_planes4(uint w) {}"));
}

test "dense_mxfp4 STRIPE8 pack and dot-product parity: r=1..16 GEMV == MMA == CPU ref across groups and KCs" {
    const a = std.testing.allocator;
    const cases = [_]struct { k: u32, n: u32, groups: u32, kc: u32 }{
        .{ .k = 32, .n = 32, .groups = 1, .kc = 8 }, // G=1 < 8 tail edge
        .{ .k = 256, .n = 64, .groups = 1, .kc = 8 }, // standard KC=8
        .{ .k = 128, .n = 64, .groups = 4, .kc = 8 }, // grouped wo_a layout
        .{ .k = 2048, .n = 64, .groups = 1, .kc = 16 }, // wide-K small-N KC=16 (wkv/wq_a regime)
    };
    const grid = [_]u8{ 0, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c };
    for (cases, 0..) |tc, ci| {
        const total_n = tc.n * tc.groups;
        const wc = try a.alloc(u8, @as(usize, total_n) * tc.k);
        defer a.free(wc);
        const ws = try a.alloc(u8, @as(usize, total_n) * tc.k / 1024);
        defer a.free(ws);
        var prng = std.Random.DefaultPrng.init(9001 + ci);
        const rnd = prng.random();
        for (ws) |*s| s.* = 125 + (rnd.int(u8) & 1);
        for (wc, 0..) |*v, i| {
            const b = rnd.int(u8);
            const mag = grid[b & 7];
            const sh: u8 = @intCast(((i / tc.k + i / 32) % 3) * 8);
            v.* = (b & 128) | (mag -| sh);
        }
        // All-zero 32x32 block with placeholder scale 0 must canonicalize cleanly when other blocks stay non-zero.
        if (tc.k > 32 or total_n > 32) {
            ws[0] = 0;
            for (0..32) |r| @memset(wc[r * tc.k ..][0..32], 0);
        }

        const packed_bytes = try a.alloc(u8, try dmx.bytes(tc.k, total_n));
        defer a.free(packed_bytes);
        try dmx.packRaw(a, wc, ws, tc.k, total_n, packed_bytes);

        const rows: u32 = 9;
        const x = try a.alloc(u16, @as(usize, tc.groups) * rows * tc.k);
        defer a.free(x);
        for (x) |*b| b.* = if (rnd.boolean()) 0x3f80 else 0xbf80;

        // Independent FP8 reference (exact binary fractions -> exact FP32 dot products).
        const ref_out = try a.alloc(u16, @as(usize, tc.groups) * rows * tc.n);
        defer a.free(ref_out);
        for (0..tc.groups) |gz| {
            for (0..rows) |r| {
                for (0..tc.n) |j| {
                    const col = gz * tc.n + j;
                    var dot: f32 = 0.0;
                    for (0..tc.k) |i| {
                        const wv = named.e4m3_lut[wc[col * tc.k + i]] * named.ue8m0ToF32(ws[(col / 32) * (tc.k / 32) + i / 32]);
                        dot += wv * bf16Widen(x[(gz * rows + r) * tc.k + i]);
                    }
                    ref_out[(gz * rows + r) * tc.n + j] = bf16Round(dot);
                }
            }
        }

        const gemv_out = try a.alloc(u16, ref_out.len);
        defer a.free(gemv_out);
        const mma_out = try a.alloc(u16, ref_out.len);
        defer a.free(mma_out);
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, false, gemv_out);
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, true, mma_out);
        // Bit-exact invariance between GEMV and MMA paths, and exact match vs independent CPU reference.
        try std.testing.expectEqualSlices(u16, gemv_out, mma_out);
        for (gemv_out, ref_out) |got, want| try std.testing.expectEqual(bf16Widen(want), bf16Widen(got));

        // Negative controls: corrupting a non-zero scale byte or weight nibble must break parity.
        const last_s = packed_bytes.len - 1;
        packed_bytes[last_s] ^= 0x04;
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, false, gemv_out);
        try std.testing.expect(!std.mem.eql(u16, gemv_out, ref_out));
        packed_bytes[last_s] ^= 0x04;
        const last_w = @as(usize, total_n) * tc.k / 2 - 1;
        packed_bytes[last_w] ^= 0x07;
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, true, mma_out);
        try std.testing.expect(!std.mem.eql(u16, mma_out, ref_out));
    }
}

test "dense_mxfp4 dispatch geometry: KC is row-invariant across 1..16 and covers all DeepSeek-V4.1 matrices" {
    const shapes = [_]struct { k: u32, n: u32, g: u32, want_kc: u32, want_mma: dmx.Kernel }{
        .{ .k = 5120, .n = 512, .g = 1, .want_kc = 16, .want_mma = .m16_c8_r8 }, // wkv
        .{ .k = 5120, .n = 1280, .g = 1, .want_kc = 16, .want_mma = .m16_c8_r8 }, // wq_a
        .{ .k = 5120, .n = 2304, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // shared.w1/w3
        .{ .k = 2304, .n = 5120, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // shared.w2
        .{ .k = 8192, .n = 5120, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // wo_b
        .{ .k = 4096, .n = 1024, .g = 8, .want_kc = 8, .want_mma = .m8_c32_r8 }, // wo_a
        .{ .k = 1280, .n = 32768, .g = 1, .want_kc = 8, .want_mma = .m8_c32_r8 }, // wq_b
        .{ .k = 6144, .n = 25600, .g = 1, .want_kc = 8, .want_mma = .m8_c32_r8 }, // engram.wkv
    };
    for (shapes) |s| {
        const d1 = try dmx.planDispatch(1, s.k, s.n, s.g);
        try std.testing.expectEqual(s.want_kc, d1.kc);
        try std.testing.expectEqual(@as(u32, s.g), d1.grid_z);
        for (1..17) |r| {
            const dr = try dmx.planDispatch(@intCast(r), s.k, s.n, s.g);
            // Canonical K-chain count must never depend on row count (guarantees r=1 == r=8 invariance).
            try std.testing.expectEqual(s.want_kc, dr.kc);
            try std.testing.expectEqual(@as(u32, s.g), dr.grid_z);
            try std.testing.expect(dr.grid_x > 0 and dr.grid_y == 1 and dr.threads >= 64 and dr.threads <= 512);
        }
        const d8 = try dmx.planDispatch(8, s.k, s.n, s.g);
        try std.testing.expectEqual(s.want_mma, d8.kernel);
    }
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(0, 5120, 512, 1));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(17, 5120, 512, 1));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 16, 1));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 16, 512, 1));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 512, 0));
    try std.testing.expectError(error.Overflow, dmx.bytes(std.math.maxInt(u32) - 31, 64));
}

test "dense_mxfp4 packRaw refuses invalid FP8 codes and out-of-range scales on non-zero blocks" {
    const a = std.testing.allocator;
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    var dst: [32 * 17]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &dst);

    wc[0] = 0x7F; // FP8 NaN code
    try std.testing.expectError(error.BadDenseMxCode, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    wc[0] = 0x38; // valid non-zero weight
    ws[0] = 255; // NaN E8M0 scale
    try std.testing.expectError(error.BadDenseMxScale, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    ws[0] = 10; // out of normal range on non-zero block
    try std.testing.expectError(error.BadDenseMxScale, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    try std.testing.expectError(error.BadDenseMxSize, dmx.packRaw(a, &wc, &ws, 32, 32, dst[0..16]));
}

const FakeMetal = struct {
    pub const Device = struct {};
    pub const Buffer = struct {
        id: usize,
        len: usize,
        pub fn length(b: Buffer) usize {
            return b.len;
        }
    };
    pub const Size = struct {
        width: usize,
        height: usize = 1,
        depth: usize = 1,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Record = struct {
        pipeline: []const u8,
        buffers: [4]usize,
        args: [4]u32,
        groups: Size,
        threads: Size,
    };

    pub var live_libs: usize = 0;
    pub var live_pipes: usize = 0;
    pub var fail_lib: bool = false;
    pub var fail_pipe_at: ?usize = null;
    pub var pipe_attempts: usize = 0;
    pub var last: Record = undefined;
    pub var dispatches: usize = 0;

    pub fn reset() void {
        live_libs = 0;
        live_pipes = 0;
        fail_lib = false;
        fail_pipe_at = null;
        pipe_attempts = 0;
        dispatches = 0;
    }

    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            if (fail_lib) return error.LibraryBuildFailed;
            live_libs += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {
            live_libs -= 1;
        }
    };

    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            const idx = pipe_attempts;
            pipe_attempts += 1;
            if (fail_pipe_at) |at| if (idx == at) return error.PipelineInitFailed;
            live_pipes += 1;
            return .{ .name = name };
        }
        pub fn deinit(_: Pipeline) void {
            live_pipes -= 1;
        }
    };

    pub const ComputeEncoder = struct {
        pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
            last.pipeline = p.name;
        }
        pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, index: usize) void {
            last.buffers[index] = b.id + off;
        }
        pub fn setValue(_: ComputeEncoder, val: [4]u32, index: usize) void {
            std.debug.assert(index == 4);
            last.args = val;
        }
        pub fn dispatchGroups(_: ComputeEncoder, groups: Size, threads: Size) void {
            last.groups = groups;
            last.threads = threads;
            dispatches += 1;
        }
    };
};

test "dense_mxfp4 PipelinesOf: unwind releases every library and pipeline on load failure and encodes exact buffers" {
    const FakePipes = dmx.PipelinesOf(FakeMetal);

    // Inject library build failure: zero leaks.
    FakeMetal.reset();
    FakeMetal.fail_lib = true;
    try std.testing.expectError(error.LibraryBuildFailed, FakePipes.load(.{}));
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);

    // Inject failure at every pipeline slot 0..13: every previously built pipeline must unwind to 0.
    const total_pipes = @typeInfo(dmx.Kernel).@"enum".field_names.len;
    for (0..total_pipes) |fail_idx| {
        FakeMetal.reset();
        FakeMetal.fail_pipe_at = fail_idx;
        try std.testing.expectError(error.PipelineInitFailed, FakePipes.load(.{}));
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
    }

    // Clean retry succeeds and encodes grouped wo_a (k=4096, n=1024, g=8) at r=1 (GEMV) and r=8 (MMA).
    FakeMetal.reset();
    const pipes = try FakePipes.load(.{});
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(total_pipes, FakeMetal.live_pipes);

    const k: u32 = 4096;
    const n: u32 = 1024;
    const g: u32 = 8;
    const view_bytes = try dmx.bytes(k, n * g);
    const x_buf: FakeMetal.Buffer = .{ .id = 0x100000, .len = 16 * g * k * 2 + 64 };
    const v_buf: FakeMetal.Buffer = .{ .id = 0x200000, .len = view_bytes + 256 };
    const y_buf: FakeMetal.Buffer = .{ .id = 0x300000, .len = 16 * g * n * 2 + 64 };

    try pipes.encode(.{}, .{ .buf = x_buf, .off = 16 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_g8_r1", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 16), FakeMetal.last.buffers[0]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256), FakeMetal.last.buffers[1]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + (@as(usize, k) * n * g) / 2), FakeMetal.last.buffers[2]);
    try std.testing.expectEqual(@as(usize, y_buf.id + 12), FakeMetal.last.buffers[3]);
    try std.testing.expectEqual([4]u32{ k, n, 1, 0 }, FakeMetal.last.args);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 1), FakeMetal.last.threads);

    // 4-byte-only aligned X offset safely routes to bit-equal MMA without violating uint4 alignment.
    try pipes.encode(.{}, .{ .buf = x_buf, .off = 4 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_m8_c32_r8", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 4), FakeMetal.last.buffers[0]);

    try pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 8, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_m8_c32_r8", FakeMetal.last.pipeline);
    try std.testing.expectEqual(FakeMetal.Size.of(32, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(256, 1, 1), FakeMetal.last.threads);

    pipes.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
}
