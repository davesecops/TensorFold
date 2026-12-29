//! CPU-only bit-exact E2M1 bit-plane, E8M0 scale, STRIPE8 layout, and dot-product parity tests.
const std = @import("std");
const sources = @import("kernel_sources");
const dmx = @import("dense_mxfp4.zig");
const named = @import("dsv41").named_mxfp4;

test {
    _ = @import("dense_mxfp4_dispatch_test.zig");
}

/// Independent OCP MXFP4 E2M1 lookup table (codes 0..15, code 8 = -0.0).
const e2m1_ref = [16]f64{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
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

const ScaleSpec = struct { max_fast: u8, fold_exp: u8, nan_code: u8 };

fn parseUintAfter(src: []const u8, needle: []const u8) !u8 {
    const at = (std.mem.indexOf(u8, src, needle) orelse return error.BadScaleLine) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, src, at, 'u') orelse return error.BadScaleLine;
    return try std.fmt.parseInt(u8, src[at..end], 10);
}

fn parseKernelScale(src: []const u8) !ScaleSpec {
    const start = std.mem.indexOf(u8, src, "inline float dmx_scaled_fma(") orelse return error.BadScaleLine;
    const stop = std.mem.indexOfScalarPos(u8, src, start, '}') orelse return error.BadScaleLine;
    const body = src[start .. stop + 1];
    if (std.mem.indexOf(u8, body, "16384.0f") == null) return error.BadScaleLine;
    return .{
        .max_fast = try parseUintAfter(body, "if (e <= "),
        .fold_exp = try parseUintAfter(body, "(uint(e) + "),
        .nan_code = try parseUintAfter(body, "if (e == "),
    };
}

fn scaledFmaWith(p: f32, e: u8, acc: f32, spec: ScaleSpec) f32 {
    if (e <= spec.max_fast) {
        const sc: f32 = @bitCast((@as(u32, e) + spec.fold_exp) << 23);
        return @mulAdd(f32, p, sc, acc);
    }
    if (e == spec.nan_code) return std.math.nan(f32);
    const d: i32 = @as(i32, e) - 127;
    const d1 = @divTrunc(d, 2);
    const f1: f32 = 16384.0 * @as(f32, @bitCast(@as(u32, @intCast(d1 + 127)) << 23));
    const f2: f32 = @bitCast(@as(u32, @intCast(d - d1 + 127)) << 23);
    return @mulAdd(f32, p * f1, f2, acc);
}

fn firstScaleMismatch(pl: Planes, spec: ScaleSpec) ?u16 {
    for (0..16) |nibble| {
        const h_bits = evalPlanes(@intCast(nibble), pl)[0];
        const h_f32: f32 = @floatCast(@as(f16, @bitCast(h_bits)));
        for (0..255) |sc_i| {
            const sc: u8 = @intCast(sc_i);
            const want: f32 = @floatCast(std.math.scalbn(e2m1_ref[nibble], @as(i32, sc) - 127));
            const got = scaledFmaWith(h_f32, sc, if (nibble == 8) -0.0 else 0.0, spec);
            if (@as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) return @intCast((sc_i << 4) | nibble);
            if ((nibble == 0 or nibble == 8) and @as(u32, @bitCast(scaledFmaWith(h_f32, sc, 0.0, spec))) != 0)
                return @intCast((sc_i << 4) | nibble);
        }
        if (!std.math.isNan(scaledFmaWith(h_f32, 255, 0.0, spec))) return 0xFFFF;
    }
    return null;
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
    const sc_spec = parseKernelScale(sources.dsv41.dense_mxfp4) catch unreachable;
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
                            acc = scaledFmaWith(p, sc, acc, sc_spec);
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
    const sc_spec = try parseKernelScale(sources.dsv41.dense_mxfp4);
    try std.testing.expectEqual(@as(?u32, null), firstPlaneMismatch(pl));
    try std.testing.expectEqual(@as(?u16, null), firstScaleMismatch(pl, sc_spec));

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
    }
}

test "dense_mxfp4 unpack negative controls: planted shift, mask, plane swap, or scale fold fault must fail" {
    const pl = try parseKernelPlanes(sources.dsv41.dense_mxfp4);
    const sc_spec = try parseKernelScale(sources.dsv41.dense_mxfp4);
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

    // Scale negative controls: wrong fold exponent or fast-path cap past 240 (0*Inf NaN at e=241) must fail.
    for ([_]ScaleSpec{
        .{ .max_fast = sc_spec.max_fast, .fold_exp = sc_spec.fold_exp - 1, .nan_code = sc_spec.nan_code },
        .{ .max_fast = sc_spec.max_fast, .fold_exp = sc_spec.fold_exp + 1, .nan_code = sc_spec.nan_code },
        .{ .max_fast = 241, .fold_exp = sc_spec.fold_exp, .nan_code = sc_spec.nan_code },
    }) |bad_sc| {
        try std.testing.expect(firstScaleMismatch(pl, bad_sc) != null);
    }
    try std.testing.expectError(error.BadScaleLine, parseKernelScale("inline float dmx_scaled_fma() {}"));
}

test "dense_mxfp4 STRIPE8 pack and dot-product parity: r=1..16 GEMV == MMA == CPU ref across groups and KCs" {
    const a = std.testing.allocator;
    const cases = [_]struct { k: u32, n: u32, groups: u32, kc: u32 }{
        .{ .k = 32, .n = 32, .groups = 1, .kc = 8 }, // G=1 < 8 tail edge
        .{ .k = 288, .n = 64, .groups = 1, .kc = 8 }, // G=9 (G % 8 != 0)
        .{ .k = 128, .n = 64, .groups = 4, .kc = 8 }, // grouped wo_a layout
        .{ .k = 2080, .n = 64, .groups = 1, .kc = 16 }, // G=65 (G % 16 != 0, wkv/wq_a KC=16 regime)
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
        // Verify row-count invariance across representative GEMV (1,4) and MMA (5,8,9) row slices.
        for ([_]u32{ 1, 4, 5, 8, 9 }) |r_slice| {
            const x_sub = try a.alloc(u16, @as(usize, tc.groups) * r_slice * tc.k);
            defer a.free(x_sub);
            for (0..tc.groups) |gz| {
                const src = x[gz * rows * tc.k ..][0 .. r_slice * tc.k];
                @memcpy(x_sub[gz * r_slice * tc.k ..][0 .. r_slice * tc.k], src);
            }
            const sub_len = @as(usize, tc.groups) * r_slice * tc.n;
            runStripe8Model(x_sub, packed_bytes, r_slice, tc.k, tc.n, tc.groups, tc.kc, false, gemv_out[0..sub_len]);
            runStripe8Model(x_sub, packed_bytes, r_slice, tc.k, tc.n, tc.groups, tc.kc, true, mma_out[0..sub_len]);
            try std.testing.expectEqualSlices(u16, gemv_out[0..sub_len], mma_out[0..sub_len]);
            for (0..tc.groups) |gz| for (0..r_slice) |r| {
                const got_row = gemv_out[(gz * r_slice + r) * tc.n ..][0..tc.n];
                const want_row = ref_out[(gz * rows + r) * tc.n ..][0..tc.n];
                for (got_row, want_row) |got, want| try std.testing.expectEqual(bf16Widen(want), bf16Widen(got));
            };
        }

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
