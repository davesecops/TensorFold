//! CPU-only bit-exact E2M1 bit-plane, E8M0 scale, MMA shuffle, STRIPE8 layout, and base parity tests.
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
const ScaleSpec = struct {
    max_fast: u8,
    fold_exp: u8,
    exp_shift: u5,
    nan_code: u8,
    exp_bias: i32,
    div_k: i32,
    bias1: i32,
    bias2: i32,
};
const MmaShuffle = struct { stride0: usize, off0: usize, stride1: usize, off1: usize };

fn shifted(x: u32, by: i8) u32 {
    return if (by >= 0) x << @intCast(by) else x >> @intCast(-by);
}

fn fnBody(src: []const u8, sig: []const u8) ![]const u8 {
    if (std.mem.count(u8, src, sig) != 1) return error.BadKernelSource;
    const start = std.mem.indexOf(u8, src, sig).?;
    const open = std.mem.indexOfScalarPos(u8, src, start, '{') orelse return error.BadKernelSource;
    var depth: usize = 0;
    for (src[open..], open..) |ch, idx| {
        if (ch == '{') depth += 1 else if (ch == '}') {
            depth -= 1;
            if (depth == 0) return src[start .. idx + 1];
        }
    }
    return error.BadKernelSource;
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
    const body = fnBody(src, "inline void dmx_fp4_planes4(") catch return error.BadUnpackLine;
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

pub fn bf16Round(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((b >> 16) | 0x40);
    return @truncate((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
}

pub fn bf16Widen(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn parseIntAfter(src: []const u8, needle: []const u8, stop_ch: u8) !i32 {
    const at = (std.mem.indexOf(u8, src, needle) orelse return error.BadScaleLine) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, src, at, stop_ch) orelse return error.BadScaleLine;
    return try std.fmt.parseInt(i32, src[at..end], 10);
}

/// Parse single-source hot scale fold, full cold split-scale formula, and verify no kernel duplicates raw `<< 23u`.
fn parseKernelScale(src: []const u8) !ScaleSpec {
    // Reject any inline raw exponent shift outside dmx_fast_scale (1) and dmx_scaled_fma split-scale (2).
    if (std.mem.count(u8, src, "<< 23u") != 3) return error.BadScaleLine;
    const fast_body = fnBody(src, "inline float dmx_fast_scale(") catch return error.BadScaleLine;
    const fold_exp = try parseIntAfter(fast_body, "(uint(e) + ", 'u');
    const exp_shift = try parseIntAfter(fast_body, ") << ", 'u');

    const cold_body = fnBody(src, "inline float dmx_scaled_fma(") catch return error.BadScaleLine;
    if (std.mem.indexOf(u8, cold_body, "dmx_fast_scale(e)") == null) return error.BadScaleLine;
    if (std.mem.indexOf(u8, cold_body, "* 16384.0f *") == null) return error.BadScaleLine;
    if (std.mem.indexOf(u8, cold_body, "return NAN;") == null) return error.BadScaleLine;
    const max_fast = try parseIntAfter(cold_body, "if (e <= ", 'u');
    const nan_code = try parseIntAfter(cold_body, "if (e == ", 'u');
    const exp_bias = try parseIntAfter(cold_body, "int(e) - ", ',');
    const div_k = try parseIntAfter(cold_body, "d1 = d / ", ';');
    const bias1 = try parseIntAfter(cold_body, "uint(d1 + ", ')');
    const bias2 = try parseIntAfter(cold_body, "uint(d - d1 + ", ')');

    // Pin shared GEMV hot scaling path across both g4 and g16 kernels.
    const gemv_sc = fnBody(src, "inline void dmx_gemv_scale_acc(") catch return error.BadScaleLine;
    if (try parseIntAfter(gemv_sc, "if (sc <= ", 'u') != max_fast) return error.BadScaleLine;
    if (std.mem.indexOf(u8, gemv_sc, "dmx_fast_scale(sc)") == null) return error.BadScaleLine;
    if (std.mem.indexOf(u8, gemv_sc, "fma(pv[r], sf, acc[r])") == null) return error.BadScaleLine;
    if (std.mem.indexOf(u8, gemv_sc, "dmx_scaled_fma(pv[r], sc, acc[r])") == null) return error.BadScaleLine;
    const gemv_grp = fnBody(src, "inline void dmx_gemv_group(") catch return error.BadScaleLine;
    if (std.mem.indexOf(u8, gemv_grp, "dmx_gemv_scale_acc<RP>(acc[j], pv[j], sc[j])") == null) return error.BadScaleLine;
    const g4_body = fnBody(src, "void tf_dsv41_dense_mx_g4(") catch return error.BadScaleLine;
    const g16_body = fnBody(src, "void tf_dsv41_dense_mx_g16(") catch return error.BadScaleLine;
    if (std.mem.indexOf(u8, g4_body, "dmx_gemv_group<RP, 2>(") == null) return error.BadScaleLine;
    if (std.mem.indexOf(u8, g16_body, "dmx_gemv_group<RP, NT>(") == null) return error.BadScaleLine;

    return .{
        .max_fast = @intCast(max_fast),
        .fold_exp = @intCast(fold_exp),
        .exp_shift = @intCast(exp_shift),
        .nan_code = @intCast(nan_code),
        .exp_bias = exp_bias,
        .div_k = div_k,
        .bias1 = bias1,
        .bias2 = bias2,
    };
}

fn parseShuffleLane(body: []const u8, var_name: []const u8) !struct { stride: usize, off: usize } {
    var head_buf: [64]u8 = undefined;
    const head = try std.fmt.bufPrint(&head_buf, "const uchar {s} = uchar(simd_shuffle(uint(sc_b), ", .{var_name});
    if (std.mem.count(u8, body, head) != 1) return error.BadShuffleLine;
    const at = std.mem.indexOf(u8, body, head).? + head.len;
    const end = std.mem.indexOfPos(u8, body, at, "));") orelse return error.BadShuffleLine;
    const expr = std.mem.trim(u8, body[at..end], " ");
    const u_pos = std.mem.indexOf(u8, expr, "u * j + fn") orelse return error.BadShuffleLine;
    const stride = try std.fmt.parseInt(usize, expr[0..u_pos], 10);
    const rest = expr[u_pos + "u * j + fn".len ..];
    if (rest.len == 0) return .{ .stride = stride, .off = 0 };
    if (!std.mem.startsWith(u8, rest, " + ") or !std.mem.endsWith(u8, rest, "u")) return error.BadShuffleLine;
    const off = try std.fmt.parseInt(usize, rest[3 .. rest.len - 1], 10);
    return .{ .stride = stride, .off = off };
}

/// Parse live MMA scale-broadcast shuffle indices and verify hot/cold scale calls in `dmx_mma_scale_acc`.
fn parseMmaShuffle(src: []const u8, max_fast: u8) !MmaShuffle {
    const body = fnBody(src, "inline void dmx_mma_scale_acc(") catch return error.BadShuffleLine;
    if ((parseIntAfter(body, "simd_all(sc_b <= ", 'u') catch return error.BadShuffleLine) != max_fast)
        return error.BadShuffleLine;
    if (std.mem.indexOf(u8, body, "f0 = dmx_fast_scale(s0)") == null or
        std.mem.indexOf(u8, body, "f1 = dmx_fast_scale(s1)") == null)
        return error.BadShuffleLine;
    if (std.mem.indexOf(u8, body, "thread_elements()[0], f0, acc[rt][j][0]") == null or
        std.mem.indexOf(u8, body, "thread_elements()[1], f1, acc[rt][j][1]") == null)
        return error.BadShuffleLine;
    if (std.mem.indexOf(u8, body, "s0, acc[rt][j][0]") == null or std.mem.indexOf(u8, body, "s1, acc[rt][j][1]") == null)
        return error.BadShuffleLine;
    const l0 = try parseShuffleLane(body, "s0");
    const l1 = try parseShuffleLane(body, "s1");
    for ([_][]const u8{ "void tf_dsv41_dense_mx_m4_c32(", "void tf_dsv41_dense_mx_m16_c8(", "void tf_dsv41_dense_mx_m16_c16(", "void tf_dsv41_dense_mx_m16_c32(" }) |sig| {
        const kb = fnBody(src, sig) catch return error.BadShuffleLine;
        if (std.mem.indexOf(u8, kb, "dmx_mma_scale_acc<") == null) return error.BadShuffleLine;
    }
    return .{ .stride0 = l0.stride, .off0 = l0.off, .stride1 = l1.stride, .off1 = l1.off };
}

fn scaledFmaWith(p: f32, e: u8, acc: f32, spec: ScaleSpec) f32 {
    if (e <= spec.max_fast) {
        const sc: f32 = @bitCast((@as(u32, e) + spec.fold_exp) << spec.exp_shift);
        return @mulAdd(f32, p, sc, acc);
    }
    if (e == spec.nan_code) return std.math.nan(f32);
    const d: i32 = @as(i32, e) - spec.exp_bias;
    const d1 = @divTrunc(d, spec.div_k);
    const f1: f32 = 16384.0 * @as(f32, @bitCast(@as(u32, @intCast(d1 + spec.bias1)) << spec.exp_shift));
    const f2: f32 = @bitCast(@as(u32, @intCast(d - d1 + spec.bias2)) << spec.exp_shift);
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

fn reduceChains(chains: [16]f32, kc: u32) f32 {
    return switch (kc) {
        4 => (chains[0] + chains[1]) + (chains[2] + chains[3]),
        16 => (((chains[0] + chains[1]) + (chains[2] + chains[3])) +
            ((chains[4] + chains[5]) + (chains[6] + chains[7]))) +
            (((chains[8] + chains[9]) + (chains[10] + chains[11])) +
                ((chains[12] + chains[13]) + (chains[14] + chains[15]))),
        else => unreachable,
    };
}

pub const EvalCtx = struct {
    pl: Planes,
    sc: ScaleSpec,
    shuf: MmaShuffle,
};

pub fn parseEvalCtx(src: []const u8) !EvalCtx {
    const sc = try parseKernelScale(src);
    return .{ .pl = try parseKernelPlanes(src), .sc = sc, .shuf = try parseMmaShuffle(src, sc.max_fast) };
}

/// Evaluate one STRIPE8 output element using parsed planes, scale formula, and MMA shuffle broadcast.
pub fn evalStripe8Elem(
    x_bf16: []const u16,
    packed_buf: []const u8,
    rows: u32,
    k: u32,
    n: u32,
    groups: u32,
    gz: usize,
    r: usize,
    col: usize,
    kc: u32,
    use_mma: bool,
    ctx: EvalCtx,
) u16 {
    const g_cnt = k / 32;
    const n_tiles = n / 8;
    const w_bytes = @as(usize, groups) * n * k / 2;
    const w_buf = packed_buf[0..w_bytes];
    const s_buf = packed_buf[w_bytes..];
    const n8 = col / 8;
    const t8 = gz * n_tiles + n8;
    const sub = col % 8;
    const tile_j = n8 % @min(n_tiles, 4);
    const sub_even = sub & ~@as(usize, 1);
    const src_lane = if ((sub & 1) == 0)
        ctx.shuf.stride0 * tile_j + sub_even + ctx.shuf.off0
    else
        ctx.shuf.stride1 * tile_j + sub_even + ctx.shuf.off1;
    const sc_t8 = (t8 - tile_j) + (src_lane / 8);
    const sc_sub = src_lane % 8;
    var chains: [16]f32 = @splat(0.0);
    for (0..kc) |c| {
        var acc: f32 = 0.0;
        var g: usize = c;
        while (g < g_cnt) : (g += kc) {
            const blk = (t8 * g_cnt + g) * 8 + sub;
            const sc = if (use_mma) s_buf[(sc_t8 * g_cnt + g) * 8 + sc_sub] else s_buf[blk];
            var p: f32 = 0.0;
            for (0..4) |u| {
                const word = std.mem.readInt(u32, w_buf[blk * 16 + u * 4 ..][0..4], .little);
                const hs = evalPlanes(word, ctx.pl);
                for (0..8) |j| {
                    const xv = bf16Widen(x_bf16[(gz * rows + r) * k + g * 32 + u * 8 + j]);
                    const w_f32: f32 = @floatCast(@as(f16, @bitCast(hs[j])));
                    p = @mulAdd(f32, xv, if (use_mma) bf16Widen(bf16Round(w_f32)) else w_f32, p);
                }
            }
            acc = scaledFmaWith(p, sc, acc, ctx.sc);
        }
        chains[c] = acc;
    }
    return bf16Round(reduceChains(chains, kc));
}

fn runStripe8Model(
    x_bf16: []const u16,
    packed_buf: []const u8,
    rows: u32,
    k: u32,
    n: u32,
    groups: u32,
    kc: u32,
    use_mma: bool,
    ctx: EvalCtx,
    out_bf16: []u16,
) void {
    for (0..groups) |gz| for (0..rows) |r| for (0..n) |col| {
        out_bf16[(gz * rows + r) * n + col] = evalStripe8Elem(x_bf16, packed_buf, rows, k, n, groups, gz, r, col, kc, use_mma, ctx);
    };
}

test "dense_mxfp4 source: register-only bit-plane unpack, single-source scale, and live mutation controls" {
    const a = std.testing.allocator;
    const src = sources.dsv41.dense_mxfp4;
    try std.testing.expect(std.mem.indexOf(u8, src, "0x00200200u") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "0x01001000u") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "16384.0h") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);

    const pl = try parseKernelPlanes(src);
    const sc_spec = try parseKernelScale(src);
    const shuf = try parseMmaShuffle(src, sc_spec.max_fast);
    try std.testing.expectEqual(@as(?u32, null), firstPlaneMismatch(pl));
    try std.testing.expectEqual(@as(?u16, null), firstScaleMismatch(pl, sc_spec));

    // Distinct consecutive column scales (sub 0..7 and across 4 tiles) via real packRaw.
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    const col_fp8 = [_]u8{ 0x38, 0x40, 0x48, 0x50, 0x3c, 0x44, 0x4c, 0x54 }; // distinct per-row magnitudes
    for (0..32) |col| wc[col * 32] = col_fp8[(col + col / 8) % col_fp8.len];
    var packed_32: [32 * 17]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &packed_32);
    // Confirm consecutive column scales are genuinely distinct in the packed STRIPE8 buffer.
    const s_slice = packed_32[32 * 16 ..];
    try std.testing.expect(s_slice[0] != s_slice[1] and s_slice[0] != s_slice[8]);
    var x_ones: [32]u16 = @splat(bf16Round(1.0));
    var got_gemv: [32]u16 = undefined;
    var got_mma: [32]u16 = undefined;
    const ctx: EvalCtx = .{ .pl = pl, .sc = sc_spec, .shuf = shuf };
    runStripe8Model(&x_ones, &packed_32, 1, 32, 32, 1, 4, false, ctx, &got_gemv);
    runStripe8Model(&x_ones, &packed_32, 1, 32, 32, 1, 4, true, ctx, &got_mma);
    try std.testing.expectEqualSlices(u16, &got_gemv, &got_mma);

    // Live-shader mutation 1 (QA P3 #1): cold split-scale `d - d1 + 127` -> `d - d1 + 126` must fail at e=241.
    const m1 = try std.mem.replaceOwned(u8, a, src, "d - d1 + 127", "d - d1 + 126");
    defer a.free(m1);
    try std.testing.expect(!std.mem.eql(u8, src, m1));
    try std.testing.expect(firstScaleMismatch(pl, try parseKernelScale(m1)) != null);

    // Live-shader mutation 2a (QA P3 #2): single-source hot fold `+ 14u` -> `+ 13u` must fail.
    const m2a = try std.mem.replaceOwned(u8, a, src, "(uint(e) + 14u)", "(uint(e) + 13u)");
    defer a.free(m2a);
    try std.testing.expect(!std.mem.eql(u8, src, m2a));
    try std.testing.expect(firstScaleMismatch(pl, try parseKernelScale(m2a)) != null);

    // Live-shader mutation 2b (QA P3 #2): bypassing dmx_gemv_group in g16 with raw `<< 23u` must fail parser.
    const m2b = try std.mem.replaceOwned(u8, a, src, "dmx_gemv_group<RP, NT>(xp, q, sc, g, acc);", "const float sf = as_type<float>((uint(sc[0]) + 13u) << 23u);");
    defer a.free(m2b);
    try std.testing.expect(!std.mem.eql(u8, src, m2b));
    try std.testing.expectError(error.BadScaleLine, parseKernelScale(m2b));

    // Live-shader mutation 3 (QA P3 #3): MMA shuffle `fn + 1u` -> `fn` must break distinct-scale parity.
    const m3 = try std.mem.replaceOwned(u8, a, src, "8u * j + fn + 1u", "8u * j + fn");
    defer a.free(m3);
    try std.testing.expect(!std.mem.eql(u8, src, m3));
    const bad_ctx: EvalCtx = .{ .pl = pl, .sc = sc_spec, .shuf = try parseMmaShuffle(m3, sc_spec.max_fast) };
    var bad_mma: [32]u16 = undefined;
    runStripe8Model(&x_ones, &packed_32, 1, 32, 32, 1, 4, true, bad_ctx, &bad_mma);
    try std.testing.expect(!std.mem.eql(u16, &got_gemv, &bad_mma));

    // Live-shader mutation 4 (QA R2 P3): swapping f0/f1 scale bindings must fail parser.
    const m4 = try std.mem.replaceOwned(
        u8,
        a,
        src,
        "f0 = dmx_fast_scale(s0), f1 = dmx_fast_scale(s1)",
        "f0 = dmx_fast_scale(s1), f1 = dmx_fast_scale(s0)",
    );
    defer a.free(m4);
    try std.testing.expect(!std.mem.eql(u8, src, m4));
    try std.testing.expectError(error.BadShuffleLine, parseMmaShuffle(m4, sc_spec.max_fast));
}

test "dense_mxfp4 unpack: all 256 byte pairs, signed zeros, E8M0 0..255, and fault controls" {
    const pl = try parseKernelPlanes(sources.dsv41.dense_mxfp4);
    const sc_spec = try parseKernelScale(sources.dsv41.dense_mxfp4);
    for (0..16) |nibble| {
        const h_bits = evalPlanes(@intCast(nibble), pl)[0];
        const h_f32: f32 = @floatCast(@as(f16, @bitCast(h_bits)));
        const bf_bits = bf16Round(h_f32);
        try std.testing.expectEqual(@as(u32, @bitCast(h_f32)), @as(u32, @bitCast(bf16Widen(bf_bits))));
        if (nibble == 8) {
            try std.testing.expectEqual(@as(u16, 0x8000), h_bits);
            try std.testing.expectEqual(@as(u16, 0x8000), bf_bits);
            try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(h_f32)));
        }
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(e2m1_ref[nibble])))), @as(u32, @bitCast(h_f32 * 16384.0)));
    }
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
    var bad_cap = sc_spec;
    bad_cap.max_fast = 241;
    try std.testing.expect(firstScaleMismatch(pl, bad_cap) != null);
    try std.testing.expectError(error.BadUnpackLine, parseKernelPlanes("inline void dmx_fp4_planes4(uint w) {}"));
    try std.testing.expectError(error.BadScaleLine, parseKernelScale("inline float dmx_scaled_fma() {}"));
}

test "dense_mxfp4 STRIPE8 pack and dot-product parity across KCs, groups, and tail group counts" {
    const a = std.testing.allocator;
    const ctx = try parseEvalCtx(sources.dsv41.dense_mxfp4);
    const cases = [_]struct { k: u32, n: u32, groups: u32, kc: u32 }{
        .{ .k = 32, .n = 32, .groups = 1, .kc = 4 }, // G=1 < 4 tail edge
        .{ .k = 288, .n = 64, .groups = 1, .kc = 4 }, // G=9 (G % 4 != 0)
        .{ .k = 128, .n = 64, .groups = 4, .kc = 4 }, // grouped K < 2048
        .{ .k = 2080, .n = 64, .groups = 1, .kc = 16 }, // G=65 (G % 16 != 0, K >= 2048)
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

        const ref_out = try a.alloc(u16, @as(usize, tc.groups) * rows * tc.n);
        defer a.free(ref_out);
        for (0..tc.groups) |gz| for (0..rows) |r| for (0..tc.n) |j| {
            const col = gz * tc.n + j;
            var dot: f32 = 0.0;
            for (0..tc.k) |i| {
                const wv = named.e4m3_lut[wc[col * tc.k + i]] * named.ue8m0ToF32(ws[(col / 32) * (tc.k / 32) + i / 32]);
                dot += wv * bf16Widen(x[(gz * rows + r) * tc.k + i]);
            }
            ref_out[(gz * rows + r) * tc.n + j] = bf16Round(dot);
        };

        const gemv_out = try a.alloc(u16, ref_out.len);
        defer a.free(gemv_out);
        const mma_out = try a.alloc(u16, ref_out.len);
        defer a.free(mma_out);
        for ([_]u32{ 1, 4, 5, 8, 9 }) |r_slice| {
            const x_sub = try a.alloc(u16, @as(usize, tc.groups) * r_slice * tc.k);
            defer a.free(x_sub);
            for (0..tc.groups) |gz| @memcpy(x_sub[gz * r_slice * tc.k ..][0 .. r_slice * tc.k], x[gz * rows * tc.k ..][0 .. r_slice * tc.k]);
            const sub_len = @as(usize, tc.groups) * r_slice * tc.n;
            runStripe8Model(x_sub, packed_bytes, r_slice, tc.k, tc.n, tc.groups, tc.kc, false, ctx, gemv_out[0..sub_len]);
            runStripe8Model(x_sub, packed_bytes, r_slice, tc.k, tc.n, tc.groups, tc.kc, true, ctx, mma_out[0..sub_len]);
            try std.testing.expectEqualSlices(u16, gemv_out[0..sub_len], mma_out[0..sub_len]);
            for (0..tc.groups) |gz| for (0..r_slice) |r| {
                const got_row = gemv_out[(gz * r_slice + r) * tc.n ..][0..tc.n];
                const want_row = ref_out[(gz * rows + r) * tc.n ..][0..tc.n];
                for (got_row, want_row) |got, want| try std.testing.expectEqual(bf16Widen(want), bf16Widen(got));
            };
        }
        const last_s = packed_bytes.len - 1;
        packed_bytes[last_s] ^= 0x04;
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, false, ctx, gemv_out);
        try std.testing.expect(!std.mem.eql(u16, gemv_out, ref_out));
        packed_bytes[last_s] ^= 0x04;
        packed_bytes[@as(usize, total_n) * tc.k / 2 - 1] ^= 0x07;
        runStripe8Model(x, packed_bytes, rows, tc.k, tc.n, tc.groups, tc.kc, true, ctx, mma_out);
        try std.testing.expect(!std.mem.eql(u16, mma_out, ref_out));
    }
}
