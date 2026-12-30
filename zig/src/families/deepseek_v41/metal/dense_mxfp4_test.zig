//! CPU-only bit-exact E2M1 bit-plane, E8M0 scale, MMA shuffle, STRIPE8 layout, and base parity tests.
const std = @import("std");
const sources = @import("kernel_sources");
const dmx = @import("dense_mxfp4.zig");
const named = @import("dsv41").named_mxfp4;

test {
    _ = @import("dense_mxfp4_dispatch_test.zig");
}

/// Independent OCP MXFP4 E2M1 lookup table (codes 0..15, code 8 = -0.0).
const e2m1_ref = [16]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

const PlaneExpr = struct { mag: u32, mag_by: i8, sign: u32, sign_by: i8 };
const Extract = struct { odd: bool, mask: u32, shl: u5 };
const Planes = struct { even: PlaneExpr, odd: PlaneExpr, out: [4]Extract };
const PairSpec = struct { nib_mask: u32, hi_shl: u5, mag_mask: u32, mag_shl: u5, sign_mask: u32, sign_shl: u5 };
const ScaleSpec = struct { max_fast: u8, fold_exp: u8, exp_shift: u5, nan_code: u8, exp_bias: i32, div_k: i32, bias1: i32, bias2: i32 };
const MmaShuffle = struct { fn2_shr: u5, fm_shl: u5, l0_shl: u5, l1_off: usize, scale_tile: ?usize };

fn hasAll(src: []const u8, needles: []const []const u8) bool {
    for (needles) |needle| if (std.mem.indexOf(u8, src, needle) == null) return false;
    return true;
}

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
    for ([_][]const u8{ ") << ", ") >> " }, [_]i8{ 1, -1 }) |op, sign| if (std.mem.startsWith(u8, parsed.rest, op)) {
        const n = parsed.rest[op.len..];
        return .{ .mask = parsed.mask, .by = sign * try std.fmt.parseInt(i8, n[0 .. std.mem.indexOfScalar(u8, n, 'u') orelse return error.BadUnpackLine], 10) };
    };
    return if (std.mem.startsWith(u8, parsed.rest, ")")) .{ .mask = parsed.mask, .by = 0 } else error.BadUnpackLine;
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
    const is_odd = if (std.mem.indexOf(u8, body, "odd") != null) true else if (std.mem.indexOf(u8, body, "even") != null) false else return error.BadUnpackLine;
    const parsed = try parseHexMask(body, "& 0x");
    var shl: u5 = 0;
    if (std.mem.indexOf(u8, parsed.rest, "<< ")) |pos| {
        const num = parsed.rest[pos + 3 ..];
        shl = try std.fmt.parseInt(u5, num[0 .. std.mem.indexOfScalar(u8, num, 'u') orelse return error.BadUnpackLine], 10);
    }
    return .{ .odd = is_odd, .mask = parsed.mask, .shl = shl };
}

fn parseKernelPlanes(src: []const u8) !Planes {
    const body = fnBody(src, "inline void dmx_fp4_planes4(") catch return error.BadUnpackLine;
    return .{ .even = try parsePlaneExpr(body, "even"), .odd = try parsePlaneExpr(body, "odd"), .out = .{ try parseExtract(body, "a"), try parseExtract(body, "b"), try parseExtract(body, "c"), try parseExtract(body, "d") } };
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

fn parseKernelPair(src: []const u8) !PairSpec {
    const body = fnBody(src, "inline half2 dmx_fp4_pair(") catch return error.BadUnpackLine;
    const nib = try parseHexMask(body, "(w0 >> sh) & 0x");
    const nib1 = try parseHexMask(body, "(w1 >> sh) & 0x");
    if (nib.mask != nib1.mask) return error.BadUnpackLine;
    const hi_shl: u5 = @intCast(try parseIntAfter(nib1.rest, ") << ", 'u'));
    const mag = try parseHexMask(body, "(b & 0x");
    const mag_shl: u5 = @intCast(try parseIntAfter(mag.rest, ") << ", 'u'));
    const sign = try parseHexMask(mag.rest, "(b & 0x");
    const sign_shl: u5 = @intCast(try parseIntAfter(sign.rest, ") << ", 'u'));
    return .{ .nib_mask = nib.mask, .hi_shl = hi_shl, .mag_mask = mag.mask, .mag_shl = mag_shl, .sign_mask = sign.mask, .sign_shl = sign_shl };
}

/// Evaluate parsed `dmx_fp4_pair` into two f16 bit patterns for nibbles at shift `sh` of (w0, w1).
fn evalPair(w0: u32, w1: u32, sh: u5, ps: PairSpec) [2]u16 {
    const b = ((w0 >> sh) & ps.nib_mask) | (((w1 >> sh) & ps.nib_mask) << ps.hi_shl);
    const h = ((b & ps.mag_mask) << ps.mag_shl) | ((b & ps.sign_mask) << ps.sign_shl);
    return .{ @truncate(h), @truncate(h >> 16) };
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
    if (!hasAll(cold_body, &.{ "dmx_fast_scale(e)", "* 16384.0f *", "return NAN;" })) return error.BadScaleLine;
    const max_fast = try parseIntAfter(cold_body, "if (e <= ", 'u');
    const nan_code = try parseIntAfter(cold_body, "if (e == ", 'u');
    const exp_bias = try parseIntAfter(cold_body, "int(e) - ", ',');
    const div_k = try parseIntAfter(cold_body, "d1 = d / ", ';');
    const bias1 = try parseIntAfter(cold_body, "uint(d1 + ", ')');
    const bias2 = try parseIntAfter(cold_body, "uint(d - d1 + ", ')');

    // Pin shared GEMV hot scaling path across both g4 and g16 kernels.
    const gemv_sc = fnBody(src, "inline void dmx_gemv_scale_acc(") catch return error.BadScaleLine;
    if (try parseIntAfter(gemv_sc, "if (sc <= ", 'u') != max_fast or
        !hasAll(gemv_sc, &.{ "dmx_fast_scale(sc)", "fma(pv[r], sf, acc[r])", "dmx_scaled_fma(pv[r], sc, acc[r])" }))
        return error.BadScaleLine;
    const gemv_grp = fnBody(src, "inline void dmx_gemv_group(") catch return error.BadScaleLine;
    const g4_body = fnBody(src, "void tf_dsv41_dense_mx_g4(") catch return error.BadScaleLine;
    const g16_body = fnBody(src, "void tf_dsv41_dense_mx_g16(") catch return error.BadScaleLine;
    if (!hasAll(gemv_grp, &.{"dmx_gemv_scale_acc<RP>(acc[j], pv[j], sc[j])"}) or
        !hasAll(g4_body, &.{"dmx_gemv_group<RP, 2>("}) or
        !hasAll(g16_body, &.{"dmx_gemv_group<RP, NT>("}))
        return error.BadScaleLine;

    return .{ .max_fast = @intCast(max_fast), .fold_exp = @intCast(fold_exp), .exp_shift = @intCast(exp_shift), .nan_code = @intCast(nan_code), .exp_bias = exp_bias, .div_k = div_k, .bias1 = bias1, .bias2 = bias2 };
}

/// Parse live register-shuffle MMA lane/fn2 mapping, scale-tile binding, store address, and K-loop guards.
fn parseMmaShuffle(src: []const u8, max_fast: u8) !MmaShuffle {
    const sc_body = fnBody(src, "inline void dmx_mma_scale_pair(") catch return error.BadShuffleLine;
    if ((parseIntAfter(sc_body, "sc.x <= ", 'u') catch return error.BadShuffleLine) != max_fast or
        (parseIntAfter(sc_body, "sc.y <= ", 'u') catch return error.BadShuffleLine) != max_fast or
        !hasAll(sc_body, &.{ "acc.x = fma(p.x, dmx_fast_scale(sc.x), acc.x);", "acc.y = fma(p.y, dmx_fast_scale(sc.y), acc.y);", "acc.x = dmx_scaled_fma(p.x, sc.x, acc.x);", "acc.y = dmx_scaled_fma(p.y, sc.y, acc.y);" }))
        return error.BadShuffleLine;
    const red4 = fnBody(src, "dmx_red_ns<4u>(") catch return error.BadShuffleLine;
    const red16 = fnBody(src, "dmx_red_ns<16u>(") catch return error.BadShuffleLine;
    if (!hasAll(red4, &.{"return dmx_red4(p, stride);"}) or !hasAll(red16, &.{"return dmx_red16(p, stride);"}))
        return error.BadShuffleLine;
    const kb = fnBody(src, "void tf_dsv41_dense_mx_m(") catch return error.BadShuffleLine;
    if (std.mem.indexOf(u8, kb, "simdgroup_barrier") != null) return error.BadShuffleLine;
    if (!hasAll(kb, &.{ "fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);", "fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);", "r = tile.y * 8u + fm", "t0 = tile.x * TN;", "base0 = ulong(tile.z * (a.y >> 3u) + t0) * ulong(G);", "* ulong(a.x >> 1u) + fn2;", "threadgroup float2 parts[", "parts[(t * NS + sg) * 32u + lane] = sum[t];", "if (sg < TN && r < a.z)", "Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(t0 + sg) * 4ul + fn2] = bfloat2(dmx_red_ns<NS>(p, 32u));" })) return error.BadShuffleLine;
    const kloop = fnBody(kb, "for (uint g = sg; g < G; g += NS)") catch return error.BadShuffleLine;
    if (std.mem.indexOf(u8, kloop, "threadgroup") != null or std.mem.indexOf(u8, kloop, "barrier") != null) return error.BadShuffleLine;
    if (!hasAll(kloop, &.{ "base0 + ulong(t) * ulong(G) + ulong(g)", "words[t] = W[bg * 32ul + lane];", "scales[t] = S2[bg * 4ul + fn2];", "word = words[t];", "simd_shuffle(word, l0 + s)", "simd_shuffle(word, l1 + s)", "dmx_fp4_pair(w0, w1, fm_sh)" })) return error.BadShuffleLine;
    const sc_call = "dmx_mma_scale_pair(sum[t], float2(dot.thread_elements()[0], dot.thread_elements()[1]), scales[";
    const sc_at = (std.mem.indexOf(u8, kloop, sc_call) orelse return error.BadShuffleLine) + sc_call.len;
    const sc_end = std.mem.indexOfPos(u8, kloop, sc_at, "]);") orelse return error.BadShuffleLine;
    const sc_tok = kloop[sc_at..sc_end];
    const scale_tile: ?usize = if (std.mem.eql(u8, sc_tok, "t")) null else std.fmt.parseInt(usize, sc_tok, 10) catch return error.BadShuffleLine;
    const fn2_shr: u5 = @intCast(parseIntAfter(kb, "fn2 = fn >> ", 'u') catch return error.BadShuffleLine);
    const fm_shl: u5 = @intCast(parseIntAfter(kb, "fm_sh = fm << ", 'u') catch return error.BadShuffleLine);
    const l0_shl: u5 = @intCast(parseIntAfter(kb, "l0 = fn << ", 'u') catch return error.BadShuffleLine);
    const l1_off: usize = @intCast(parseIntAfter(kb, "l1 = l0 + ", 'u') catch return error.BadShuffleLine);
    return .{ .fn2_shr = fn2_shr, .fm_shl = fm_shl, .l0_shl = l0_shl, .l1_off = l1_off, .scale_tile = scale_tile };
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
    for (0..4) |slot| for (0..256) |bv| {
        var word: u32 = 0;
        for (0..4) |s| word |= (if (s == slot) @as(u32, @intCast(bv)) else fillers[s]) << @intCast(8 * s);
        const got = evalPlanes(word, pl);
        for (0..4) |s| {
            const want = refPairHalves((word >> @intCast(8 * s)) & 0xFF);
            if (got[2 * s] != want[0] or got[2 * s + 1] != want[1]) return word;
        }
    };
    return null;
}

fn firstPairMismatch(ps: PairSpec) ?u32 {
    for (0..8) |slot| {
        const sh: u5 = @intCast(slot * 4);
        for (0..256) |bv| {
            const w0: u32 = (0xA5A5A5A5 & ~(@as(u32, 0xF) << sh)) | (@as(u32, @intCast(bv & 0xF)) << sh);
            const w1: u32 = (0x5A5A5A5A & ~(@as(u32, 0xF) << sh)) | (@as(u32, @intCast((bv >> 4) & 0xF)) << sh);
            const got = evalPair(w0, w1, sh, ps);
            const want = refPairHalves(@intCast(bv));
            if (got[0] != want[0] or got[1] != want[1]) return (@as(u32, @intCast(slot)) << 8) | @as(u32, @intCast(bv));
        }
    }
    return null;
}

fn replaceOnce(a: std.mem.Allocator, src: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const out = try std.mem.replaceOwned(u8, a, src, from, to);
    errdefer a.free(out);
    try std.testing.expect(!std.mem.eql(u8, src, out));
    return out;
}

fn reduceChains(chains: [16]f32, kc: u32) f32 {
    return switch (kc) {
        4 => (chains[0] + chains[1]) + (chains[2] + chains[3]),
        16 => (((chains[0] + chains[1]) + (chains[2] + chains[3])) + ((chains[4] + chains[5]) + (chains[6] + chains[7]))) +
            (((chains[8] + chains[9]) + (chains[10] + chains[11])) + ((chains[12] + chains[13]) + (chains[14] + chains[15]))),
        else => unreachable,
    };
}

pub const EvalCtx = struct { pl: Planes, pair: PairSpec, sc: ScaleSpec, shuf: MmaShuffle };

pub fn parseEvalCtx(src: []const u8) !EvalCtx {
    const sc = try parseKernelScale(src);
    return .{ .pl = try parseKernelPlanes(src), .pair = try parseKernelPair(src), .sc = sc, .shuf = try parseMmaShuffle(src, sc.max_fast) };
}

/// Bundled STRIPE8 host evaluation view for GEMV and register-shuffle MMA parity checks.
pub const EvalView = struct {
    x_bf16: []const u16,
    packed_buf: []const u8,
    rows: u32,
    k: u32,
    n: u32,
    groups: u32,
    kc: u32,
    use_mma: bool,
    ctx: EvalCtx,

    pub fn elem(v: EvalView, gz: usize, r: usize, col: usize) u16 {
        const g_cnt = v.k / 32;
        const n_tiles = v.n / 8;
        const w_bytes = @as(usize, v.groups) * v.n * v.k / 2;
        const w_buf = v.packed_buf[0..w_bytes];
        const s_buf = v.packed_buf[w_bytes..];
        const t_in_g = col / 8;
        const t8 = gz * n_tiles + t_in_g;
        const sub = col % 8;
        const fn_col = sub & ~@as(usize, 1);
        const is_hi = (sub & 1) != 0;
        const fn2 = fn_col >> v.ctx.shuf.fn2_shr;
        const l0 = fn_col << v.ctx.shuf.l0_shl;
        const l1 = l0 + v.ctx.shuf.l1_off;
        const tn: usize = if (v.kc == 4) 4 else if (@as(u64, v.n) * v.groups < 1024) 1 else 2;
        const sc_t8 = gz * n_tiles + (if (v.ctx.shuf.scale_tile) |st| (t_in_g - (t_in_g % tn)) + st else t_in_g);
        var chains: [16]f32 = @splat(0.0);
        for (0..v.kc) |c| {
            var acc: f32 = 0.0;
            var g: usize = c;
            while (g < g_cnt) : (g += v.kc) {
                const blk = (t8 * g_cnt + g) * 8 + sub;
                var p: f32 = 0.0;
                if (v.use_mma) {
                    const bg32 = (t8 * g_cnt + g) * 32;
                    for (0..4) |s| {
                        const w0 = std.mem.readInt(u32, w_buf[(bg32 + ((l0 + s) & 31)) * 4 ..][0..4], .little);
                        const w1 = std.mem.readInt(u32, w_buf[(bg32 + ((l1 + s) & 31)) * 4 ..][0..4], .little);
                        for (0..8) |fm| {
                            const sh: u5 = @intCast((fm << v.ctx.shuf.fm_shl) & 31);
                            const w_f32: f32 = @floatCast(@as(f16, @bitCast(evalPair(w0, w1, sh, v.ctx.pair)[@intFromBool(is_hi)])));
                            p = @mulAdd(f32, bf16Widen(v.x_bf16[(gz * v.rows + r) * v.k + g * 32 + s * 8 + fm]), bf16Widen(bf16Round(w_f32)), p);
                        }
                    }
                    acc = scaledFmaWith(p, s_buf[(sc_t8 * g_cnt + g) * 8 + ((fn2 * 2 + @intFromBool(is_hi)) & 7)], acc, v.ctx.sc);
                } else {
                    for (0..4) |u| {
                        const hs = evalPlanes(std.mem.readInt(u32, w_buf[blk * 16 + u * 4 ..][0..4], .little), v.ctx.pl);
                        for (0..8) |j| {
                            const w_f32: f32 = @floatCast(@as(f16, @bitCast(hs[j])));
                            p = @mulAdd(f32, bf16Widen(v.x_bf16[(gz * v.rows + r) * v.k + g * 32 + u * 8 + j]), w_f32, p);
                        }
                    }
                    acc = scaledFmaWith(p, s_buf[blk], acc, v.ctx.sc);
                }
            }
            chains[c] = acc;
        }
        return bf16Round(reduceChains(chains, v.kc));
    }

    fn run(v: EvalView, out_bf16: []u16) void {
        for (0..v.groups) |gz| for (0..v.rows) |r| for (0..v.n) |col| {
            out_bf16[(gz * v.rows + r) * v.n + col] = v.elem(gz, r, col);
        };
    }

    /// Replay tf_dsv41_dense_mx_m per-lane S2 reads, scale-tile binding, and Y pair stores with write counts.
    fn replayMmaStore(v: EvalView, out_bf16: []u16, pair_writes: []u32) void {
        @memset(out_bf16, 0xFFFF);
        @memset(pair_writes, 0);
        const tn: usize = if (v.kc == 4) 4 else if (@as(u64, v.n) * v.groups < 1024) 1 else 2;
        const grid_x = v.n / (8 * tn);
        const grid_y = (v.rows + 7) / 8;
        for (0..v.groups) |tz| for (0..grid_y) |ty| for (0..grid_x) |tx| for (0..tn) |sg| for (0..32) |lane| {
            const fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
            const fn_col = ((lane >> 1) & 4) | ((lane & 1) << 1);
            const r = ty * 8 + fm;
            if (r >= v.rows) continue;
            const fn2 = fn_col >> v.ctx.shuf.fn2_shr;
            const t_tile = tx * tn + sg;
            const pair_idx = (tz * v.rows + r) * (v.n / 2) + t_tile * 4 + fn2;
            if (pair_idx < pair_writes.len) {
                pair_writes[pair_idx] += 1;
                out_bf16[2 * pair_idx] = v.elem(tz, r, t_tile * 8 + fn_col);
                out_bf16[2 * pair_idx + 1] = v.elem(tz, r, t_tile * 8 + fn_col + 1);
            }
        };
    }
};

test "dense_mxfp4 source: register-only E2M1, zero K-loop TGSM MMA, and live mutation controls" {
    const a = std.testing.allocator;
    const src = sources.dsv41.dense_mxfp4;
    for ([_][]const u8{ "0x00200200u", "0x01001000u", "16384.0h", "dmx_stage8", "simdgroup_barrier" }) |banned|
        try std.testing.expect(std.mem.indexOf(u8, src, banned) == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);

    const ctx = try parseEvalCtx(src);
    try std.testing.expectEqual(@as(?u32, null), firstPlaneMismatch(ctx.pl));
    try std.testing.expectEqual(@as(?u32, null), firstPairMismatch(ctx.pair));
    try std.testing.expectEqual(@as(?u16, null), firstScaleMismatch(ctx.pl, ctx.sc));

    // Distinct consecutive column weights and scales via real packRaw prove GEMV == register-shuffle MMA.
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    const col_fp8 = [_]u8{ 0x38, 0x40, 0x48, 0x50, 0x3c, 0x44, 0x4c, 0x54 };
    for (0..32) |col| wc[col * 32] = col_fp8[(col + col / 8) % col_fp8.len];
    var packed_32: [32 * 17]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &packed_32);
    try std.testing.expect(packed_32[32 * 16] != packed_32[32 * 16 + 1] and packed_32[32 * 16] != packed_32[32 * 16 + 8]);
    var x_ones: [32]u16 = @splat(bf16Round(1.0));
    var got_gemv: [32]u16 = undefined;
    var got_mma: [32]u16 = undefined;
    var v32: EvalView = .{ .x_bf16 = &x_ones, .packed_buf = &packed_32, .rows = 1, .k = 32, .n = 32, .groups = 1, .kc = 4, .use_mma = false, .ctx = ctx };
    v32.run(&got_gemv);
    v32.use_mma = true;
    v32.run(&got_mma);
    try std.testing.expectEqualSlices(u16, &got_gemv, &got_mma);

    // Live-shader scale mutations (cold split-scale, hot +14u fold, raw << 23u bypass) must all fail.
    for ([_][2][]const u8{ .{ "d - d1 + 127", "d - d1 + 126" }, .{ "(uint(e) + 14u)", "(uint(e) + 13u)" } }) |pair| {
        const mut = try replaceOnce(a, src, pair[0], pair[1]);
        defer a.free(mut);
        try std.testing.expect(firstScaleMismatch(ctx.pl, try parseKernelScale(mut)) != null);
    }
    const m2b = try replaceOnce(a, src, "dmx_gemv_group<RP, NT>(xp, q, sc, g, acc);", "const float sf = as_type<float>((uint(sc[0]) + 13u) << 23u);");
    defer a.free(m2b);
    try std.testing.expectError(error.BadScaleLine, parseKernelScale(m2b));

    // Live-shader MMA shuffle offset and dmx_fp4_pair shift mutations must break parity / unpack checks.
    const m3 = try replaceOnce(a, src, "l1 = l0 + 4u", "l1 = l0 + 0u");
    defer a.free(m3);
    v32.ctx.shuf = try parseMmaShuffle(m3, ctx.sc.max_fast);
    var bad_mma: [32]u16 = undefined;
    v32.run(&bad_mma);
    try std.testing.expect(!std.mem.eql(u16, &got_gemv, &bad_mma));
    const m5 = try replaceOnce(a, src, "(b & 0x00070007u) << 9u", "(b & 0x00070007u) << 8u");
    defer a.free(m5);
    try std.testing.expect(firstPairMismatch(try parseKernelPair(m5)) != null);

    // Live-shader parser-rejecting mutations (scale swap, K-loop TGSM, dropped S2 fn2, tile-0 word) must fail.
    for ([_][2][]const u8{
        .{ "dmx_fast_scale(sc.x)", "dmx_fast_scale(sc.y)" },
        .{ "bfloat2 z[4];", "threadgroup bfloat tmp[8]; bfloat2 z[4];" },
        .{ "S2[bg * 4ul + fn2]", "S2[bg * 4ul]" },
        .{ "word = words[t];", "word = words[0];" },
    }) |pair| {
        const mut = try replaceOnce(a, src, pair[0], pair[1]);
        defer a.free(mut);
        try std.testing.expectError(error.BadShuffleLine, parseMmaShuffle(mut, ctx.sc.max_fast));
    }

    // K=N=32, r=3, X=e0, W[:,0]=+1 with distinct stripe scales 127/128/129/130 -> 1/2/4/8 and 1 write/pair.
    var raw_w: [32 * 16]u8 align(16) = @splat(0);
    var raw_s: [32]u8 align(16) = undefined;
    for (0..32) |col| {
        raw_w[col * 16] = 0x02;
        raw_s[col] = @intCast(127 + col / 8);
    }
    var stripe_buf: [32 * 17]u8 = undefined;
    dmx.packStripe8(.{ .w = &raw_w, .s = &raw_s }, &stripe_buf, 32, 32);
    var x_e0: [3 * 32]u16 = @splat(0);
    for (0..3) |r| x_e0[r * 32] = bf16Round(1.0);
    var store_out: [3 * 32]u16 = undefined;
    var pair_writes: [3 * 16]u32 = undefined;
    var vm: EvalView = .{ .x_bf16 = &x_e0, .packed_buf = &stripe_buf, .rows = 3, .k = 32, .n = 32, .groups = 1, .kc = 4, .use_mma = true, .ctx = ctx };
    vm.replayMmaStore(&store_out, &pair_writes);
    for (pair_writes) |w| try std.testing.expectEqual(@as(u32, 1), w);
    const want_stripes = [4]u16{ bf16Round(1.0), bf16Round(2.0), bf16Round(4.0), bf16Round(8.0) };
    for (0..3) |r| for (0..4) |st| try std.testing.expectEqual(want_stripes[st], store_out[r * 32 + st * 8]);

    // QA P3 negative control 1: scales[t] -> scales[0] collapses stripe leaders to 1/1/1/1.
    const m8 = try replaceOnce(a, src, "scales[t]);", "scales[0]);");
    defer a.free(m8);
    vm.ctx.shuf = try parseMmaShuffle(m8, ctx.sc.max_fast);
    vm.replayMmaStore(&store_out, &pair_writes);
    for (0..3) |r| for (0..4) |st| try std.testing.expectEqual(bf16Round(1.0), store_out[r * 32 + st * 8]);

    // QA P3 negative control 2: fn2 = fn >> 1u -> fn >> 2u double-writes 24 pairs and skips 24 pairs.
    const m9 = try replaceOnce(a, src, "fn2 = fn >> 1u", "fn2 = fn >> 2u");
    defer a.free(m9);
    vm.ctx.shuf = try parseMmaShuffle(m9, ctx.sc.max_fast);
    vm.replayMmaStore(&store_out, &pair_writes);
    try std.testing.expectEqual(@as(usize, 24), std.mem.count(u32, &pair_writes, &.{0}));
    try std.testing.expectEqual(@as(usize, 24), std.mem.count(u32, &pair_writes, &.{2}));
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
        var b0 = pl;
        b0.even.mag_by += delta;
        var b1 = pl;
        b1.odd.mag_by += delta;
        var b2 = pl;
        b2.even.sign_by += delta;
        for ([_]Planes{ b0, b1, b2 }) |bad| try std.testing.expect(firstPlaneMismatch(bad) != null);
    }
    var swapped = pl;
    std.mem.swap(Extract, &swapped.out[1], &swapped.out[2]);
    var narrow = pl;
    narrow.odd.mag &= 0x30303030;
    try std.testing.expect(firstPlaneMismatch(swapped) != null and firstPlaneMismatch(narrow) != null);
    var bad_cap = sc_spec;
    bad_cap.max_fast = 241;
    try std.testing.expect(firstScaleMismatch(pl, bad_cap) != null);
    try std.testing.expectError(error.BadUnpackLine, parseKernelPlanes("inline void dmx_fp4_planes4(uint w) {}"));
    try std.testing.expectError(error.BadUnpackLine, parseKernelPair("inline half2 dmx_fp4_pair(uint w0, uint w1, uint sh) {}"));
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
            v.* = (b & 128) | (grid[b & 7] -| @as(u8, @intCast(((i / tc.k + i / 32) % 3) * 8)));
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
            for (0..tc.k) |i| dot += named.e4m3_lut[wc[col * tc.k + i]] * named.ue8m0ToF32(ws[(col / 32) * (tc.k / 32) + i / 32]) * bf16Widen(x[(gz * rows + r) * tc.k + i]);
            ref_out[(gz * rows + r) * tc.n + j] = bf16Round(dot);
        };
        const gemv_out = try a.alloc(u16, ref_out.len);
        defer a.free(gemv_out);
        const mma_out = try a.alloc(u16, ref_out.len);
        defer a.free(mma_out);
        for ([_]u32{ 1, 2, 3, 4, 8, 9 }) |r_slice| {
            const x_sub = try a.alloc(u16, @as(usize, tc.groups) * r_slice * tc.k);
            defer a.free(x_sub);
            for (0..tc.groups) |gz| @memcpy(x_sub[gz * r_slice * tc.k ..][0 .. r_slice * tc.k], x[gz * rows * tc.k ..][0 .. r_slice * tc.k]);
            const sub_len = @as(usize, tc.groups) * r_slice * tc.n;
            var ev: EvalView = .{ .x_bf16 = x_sub, .packed_buf = packed_bytes, .rows = r_slice, .k = tc.k, .n = tc.n, .groups = tc.groups, .kc = tc.kc, .use_mma = false, .ctx = ctx };
            ev.run(gemv_out[0..sub_len]);
            ev.use_mma = true;
            ev.run(mma_out[0..sub_len]);
            try std.testing.expectEqualSlices(u16, gemv_out[0..sub_len], mma_out[0..sub_len]);
            for (0..tc.groups) |gz| for (0..r_slice) |r| {
                for (gemv_out[(gz * r_slice + r) * tc.n ..][0..tc.n], ref_out[(gz * rows + r) * tc.n ..][0..tc.n]) |got, want|
                    try std.testing.expectEqual(bf16Widen(want), bf16Widen(got));
            };
        }
        var ev_full: EvalView = .{ .x_bf16 = x, .packed_buf = packed_bytes, .rows = rows, .k = tc.k, .n = tc.n, .groups = tc.groups, .kc = tc.kc, .use_mma = false, .ctx = ctx };
        packed_bytes[packed_bytes.len - 1] ^= 0x04;
        ev_full.run(gemv_out);
        try std.testing.expect(!std.mem.eql(u16, gemv_out, ref_out));
        packed_bytes[packed_bytes.len - 1] ^= 0x04;
        packed_bytes[@as(usize, total_n) * tc.k / 2 - 1] ^= 0x07;
        ev_full.use_mma = true;
        ev_full.run(mma_out);
        try std.testing.expect(!std.mem.eql(u16, mma_out, ref_out));
    }
}
