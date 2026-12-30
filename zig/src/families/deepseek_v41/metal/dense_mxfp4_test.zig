//! CPU-only bit-exact E2M1 bit-plane, E8M0 scale, dual-layout STRIPE8/interleaved MMA, and parity tests.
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
const ScaleSpec = struct { max_fast: u8, fold_exp: u8, exp_shift: u5, nan_code: u8, exp_bias: i32, div_k: i32, bias1: i32, bias2: i32 };
const MmaSpec = struct { fn2_shr: u5, mag_mul: u32, sign_mul: u32, scale_tile: ?usize };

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

/// Parse GEMV single-source hot scale fold and cold split-scale formula; reject raw `<< 23u` bypasses in GEMV.
fn parseKernelScale(src: []const u8) !ScaleSpec {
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

/// Parse live pre-interleaved MMA kernel: 32-bit uint indexing, inline E2M1 unpack, shared S2, and 0-alloca tree.
fn parseMmaInterleaved(src: []const u8) !MmaSpec {
    const red4 = fnBody(src, "dmx_red_ns<4u>(") catch return error.BadMmaLine;
    const red16 = fnBody(src, "dmx_red_ns<16u>(") catch return error.BadMmaLine;
    if (!hasAll(red4, &.{"return dmx_red4(p, stride);"}) or !hasAll(red16, &.{"return dmx_red16(p, stride);"}))
        return error.BadMmaLine;
    const kb = fnBody(src, "void tf_dsv41_dense_mx(") catch return error.BadMmaLine;
    if (std.mem.indexOf(u8, kb, "simd_shuffle") != null or std.mem.indexOf(u8, kb, "simdgroup_barrier") != null)
        return error.BadMmaLine;
    if (!hasAll(kb, &.{ "fm = (lane / 4 & 4) + lane / 2 % 4;", "fn = (lane / 4 & 2) * 2 + lane % 2 * 2;", "r = tile.y * 8 + fm, G = a.x / 32;", "t0 = tile.x * TN;", "base0 = (tile.z * (a.y / 8) + t0) * G;", "* (a.x / 2) + fn2;", "threadgroup float2 parts[TN * NS * 32];", "parts[(t * NS + sg) * 32 + lane] = sum[t];", "if (sg < TN && r < a.z)", "Y[(tile.z * a.z + r) * (a.y / 2) + (t0 + sg) * 4 + fn2] = bfloat2(dmx_red_ns<NS>(p, 32u));" }))
        return error.BadMmaLine;
    const kloop = fnBody(kb, "for (uint g = sg; g < G; g += NS)") catch return error.BadMmaLine;
    if (std.mem.indexOf(u8, kloop, "threadgroup") != null or std.mem.indexOf(u8, kloop, "barrier") != null)
        return error.BadMmaLine;
    if (!hasAll(kloop, &.{ "const uint bg = base0 + t * G + g;", "words[t] = W[bg * 32 + lane];", "const uchar2 sc = S2[bg * 4 + fn2];", "scales[t] = as_type<float2>(uint2(sc.x, sc.y) << 23);", "const uint word = words[t];", "const uint b = (word >> (8 * i)) & 255u;", "const half2 v = as_type<half2>(m | s) * 16384.0h;", "xa.thread_elements()[0] = z[i].x;", "xa.thread_elements()[1] = z[i].y;", "wb.thread_elements()[0] = bfloat(v.x);", "wb.thread_elements()[1] = bfloat(v.y);", "simdgroup_multiply_accumulate(dot, xa, wb, dot);" }))
        return error.BadMmaLine;
    const mag_mul = (parseHexMask(kloop, "((b & 0x77u) * 0x") catch return error.BadMmaLine).mask;
    const sign_mul = (parseHexMask(kloop, "((b & 0x88u) * 0x") catch return error.BadMmaLine).mask;
    const sc_call = "sum[t] = fma(float2(dot.thread_elements()[0], dot.thread_elements()[1]), scales[";
    const sc_at = (std.mem.indexOf(u8, kloop, sc_call) orelse return error.BadMmaLine) + sc_call.len;
    const sc_end = std.mem.indexOfPos(u8, kloop, sc_at, "], sum[t]);") orelse return error.BadMmaLine;
    const sc_tok = kloop[sc_at..sc_end];
    const scale_tile: ?usize = if (std.mem.eql(u8, sc_tok, "t")) null else std.fmt.parseInt(usize, sc_tok, 10) catch return error.BadMmaLine;
    const fn2_shr: u5 = @intCast(parseIntAfter(kb, "fn2 = fn >> ", ';') catch return error.BadMmaLine);
    return .{ .fn2_shr = fn2_shr, .mag_mul = mag_mul, .sign_mul = sign_mul, .scale_tile = scale_tile };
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

pub const EvalCtx = struct { pl: Planes, sc: ScaleSpec, mma: MmaSpec };

pub fn parseEvalCtx(src: []const u8) !EvalCtx {
    return .{ .pl = try parseKernelPlanes(src), .sc = try parseKernelScale(src), .mma = try parseMmaInterleaved(src) };
}

/// Dual-layout host evaluator for STRIPE8 GEMV (`[0..w)`) and interleaved MMA (`[w..2w)`) sharing `[2w..)` scales.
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
        const w_stripe = v.packed_buf[0..w_bytes];
        const w_inter = v.packed_buf[w_bytes .. 2 * w_bytes];
        const s_buf = v.packed_buf[2 * w_bytes ..];
        const t_in_g = col / 8;
        const t8 = gz * n_tiles + t_in_g;
        const sub = col % 8;
        const fn_col = sub & ~@as(usize, 1);
        const is_hi = (sub & 1) != 0;
        const fn2 = fn_col >> v.ctx.mma.fn2_shr;
        const tn: usize = if (v.kc == 4) 4 else if (@as(u64, v.n) * v.groups < 1024) 1 else 2;
        const sc_t8 = gz * n_tiles + (if (v.ctx.mma.scale_tile) |st| (t_in_g - (t_in_g % tn)) + st else t_in_g);
        var chains: [16]f32 = @splat(0.0);
        for (0..v.kc) |c| {
            var acc: f32 = 0.0;
            var g: usize = c;
            while (g < g_cnt) : (g += v.kc) {
                const blk = (t8 * g_cnt + g) * 8 + sub;
                var p: f32 = 0.0;
                if (v.use_mma) {
                    const bg32 = (t8 * g_cnt + g) * 32;
                    // Replay DSpark 8x8 MMA lane coords: lane (fm, fn_col) holds word for (k=8*s+fm, fn_col+{0,1}).
                    for (0..4) |s| {
                        for (0..8) |fm| {
                            const lane = ((fm & 4) << 2) | ((fn_col & 4) << 1) | ((fm & 3) << 1) | ((fn_col >> 1) & 1);
                            const word = std.mem.readInt(u32, w_inter[(bg32 + lane) * 4 ..][0..4], .little);
                            const b = (word >> @intCast(8 * s)) & 0xFF;
                            const m = ((b & 0x77) *% v.ctx.mma.mag_mul) & 0x0E00_0E00;
                            const sg_m = ((b & 0x88) *% v.ctx.mma.sign_mul) & 0x8000_8000;
                            const h_raw: u16 = @truncate((m | sg_m) >> @as(u5, if (is_hi) 16 else 0));
                            const w_f16: f16 = @as(f16, @bitCast(h_raw)) * @as(f16, 16384.0);
                            const w_f32: f32 = @floatCast(w_f16);
                            p = @mulAdd(f32, bf16Widen(v.x_bf16[(gz * v.rows + r) * v.k + g * 32 + s * 8 + fm]), bf16Widen(bf16Round(w_f32)), p);
                        }
                    }
                    const sc_u8 = s_buf[(sc_t8 * g_cnt + g) * 8 + ((fn2 * 2 + @intFromBool(is_hi)) & 7)];
                    const sc_f32: f32 = @bitCast(@as(u32, sc_u8) << 23);
                    acc = @mulAdd(f32, p, sc_f32, acc);
                } else {
                    for (0..4) |u| {
                        const hs = evalPlanes(std.mem.readInt(u32, w_stripe[blk * 16 + u * 4 ..][0..4], .little), v.ctx.pl);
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

    pub fn run(v: EvalView, out_bf16: []u16) void {
        for (0..v.groups) |gz| for (0..v.rows) |r| for (0..v.n) |col| {
            out_bf16[(gz * v.rows + r) * v.n + col] = v.elem(gz, r, col);
        };
    }

    /// Replay tf_dsv41_dense_mx per-lane S2 reads, scale-tile binding, and Y pair stores with write counts.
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
            const fn2 = fn_col >> v.ctx.mma.fn2_shr;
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

test "dense_mxfp4 source: register-only GEMV E2M1, zero-shuffle interleaved MMA, and live mutation controls" {
    const a = std.testing.allocator;
    const src = sources.dsv41.dense_mxfp4;
    for ([_][]const u8{ "dmx_stage8", "simdgroup_barrier", "dmx_fp4_pair", "tf_dsv41_dense_mx_m" }) |banned|
        try std.testing.expect(std.mem.indexOf(u8, src, banned) == null);
    for ([_][]const u8{ "inline void dmx_fp4_planes4(", "void tf_dsv41_dense_mx_g4(", "void tf_dsv41_dense_mx_g16(" }) |sig| {
        const body = try fnBody(src, sig);
        for ([_][]const u8{ "0x00200200u", "0x01001000u", "16384.0h" }) |banned|
            try std.testing.expect(std.mem.indexOf(u8, body, banned) == null);
    }
    try std.testing.expect(std.mem.indexOf(u8, src, "#pragma clang fp contract(off)") != null);

    const ctx = try parseEvalCtx(src);
    try std.testing.expectEqual(@as(?u32, null), firstPlaneMismatch(ctx.pl));
    try std.testing.expectEqual(@as(?u16, null), firstScaleMismatch(ctx.pl, ctx.sc));

    // Distinct consecutive column weights and scales via real packRaw prove STRIPE8 GEMV == interleaved MMA.
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    const col_fp8 = [_]u8{ 0x38, 0x40, 0x48, 0x50, 0x3c, 0x44, 0x4c, 0x54 };
    for (0..32) |col| wc[col * 32] = col_fp8[(col + col / 8) % col_fp8.len];
    var packed_32: [32 * 33]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &packed_32);
    const sc_off = 32 * 32;
    try std.testing.expect(packed_32[sc_off] != packed_32[sc_off + 1] and packed_32[sc_off] != packed_32[sc_off + 8]);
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

    // Live-shader MMA magic-multiplier mutation must break GEMV == interleaved MMA parity.
    const m3 = try replaceOnce(a, src, "0x00200200u", "0x00400200u");
    defer a.free(m3);
    v32.ctx.mma = try parseMmaInterleaved(m3);
    var bad_mma: [32]u16 = undefined;
    v32.run(&bad_mma);
    try std.testing.expect(!std.mem.eql(u16, &got_gemv, &bad_mma));

    // Live-shader parser-rejecting mutations (scale swap, K-loop shuffle/TGSM, dropped S2 fn2, tile-0 word) must fail.
    for ([_][2][]const u8{
        .{ "uint2(sc.x, sc.y) << 23", "uint2(sc.y, sc.x) << 23" },
        .{ "bfloat2 z[4];", "threadgroup bfloat tmp[8]; bfloat2 z[4];" },
        .{ "words[t] = W[bg * 32 + lane];", "words[t] = simd_shuffle(W[bg * 32 + lane], lane);" },
        .{ "S2[bg * 4 + fn2]", "S2[bg * 4]" },
        .{ "const uint word = words[t];", "const uint word = words[0];" },
    }) |pair| {
        const mut = try replaceOnce(a, src, pair[0], pair[1]);
        defer a.free(mut);
        try std.testing.expectError(error.BadMmaLine, parseMmaInterleaved(mut));
    }

    // K=N=32, r=3, X=e0, W[:,0]=+1 with distinct stripe scales 127/128/129/130 -> 1/2/4/8 and 1 write/pair.
    var raw_w: [32 * 16]u8 align(16) = @splat(0);
    var raw_s: [32]u8 align(16) = undefined;
    for (0..32) |col| {
        raw_w[col * 16] = 0x02;
        raw_s[col] = @intCast(127 + col / 8);
    }
    var dual_buf: [32 * 33]u8 = undefined;
    try dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32);
    // Verify shared [N/8, G, 8] scale buffer matches STRIPE8 scale order byte-for-byte (no duplicate scale buffer).
    for (0..4) |tile| for (0..8) |sub| try std.testing.expectEqual(raw_s[tile * 8 + sub], dual_buf[32 * 32 + tile * 8 + sub]);
    var x_e0: [3 * 32]u16 = @splat(0);
    for (0..3) |r| x_e0[r * 32] = bf16Round(1.0);
    var store_out: [3 * 32]u16 = undefined;
    var pair_writes: [3 * 16]u32 = undefined;
    var vm: EvalView = .{ .x_bf16 = &x_e0, .packed_buf = &dual_buf, .rows = 3, .k = 32, .n = 32, .groups = 1, .kc = 4, .use_mma = true, .ctx = ctx };
    vm.replayMmaStore(&store_out, &pair_writes);
    for (pair_writes) |w| try std.testing.expectEqual(@as(u32, 1), w);
    const want_stripes = [4]u16{ bf16Round(1.0), bf16Round(2.0), bf16Round(4.0), bf16Round(8.0) };
    for (0..3) |r| for (0..4) |st| try std.testing.expectEqual(want_stripes[st], store_out[r * 32 + st * 8]);

    // Negative control 1: scales[t] -> scales[0] collapses stripe leaders to 1/1/1/1.
    const m8 = try replaceOnce(a, src, "scales[t], sum[t]);", "scales[0], sum[t]);");
    defer a.free(m8);
    vm.ctx.mma = try parseMmaInterleaved(m8);
    vm.replayMmaStore(&store_out, &pair_writes);
    for (0..3) |r| for (0..4) |st| try std.testing.expectEqual(bf16Round(1.0), store_out[r * 32 + st * 8]);

    // Negative control 2: fn2 = fn >> 1 -> fn >> 2 double-writes 24 pairs and skips 24 pairs.
    const m9 = try replaceOnce(a, src, "fn2 = fn >> 1;", "fn2 = fn >> 2;");
    defer a.free(m9);
    vm.ctx.mma = try parseMmaInterleaved(m9);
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
    try std.testing.expectError(error.BadScaleLine, parseKernelScale("inline float dmx_scaled_fma() {}"));
}

test "dense_mxfp4 dual-layout pack and dot-product parity across KCs, groups, and tail group counts" {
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
        // Corrupt shared scales, STRIPE8 codes, and interleaved codes independently to prove every slice matters.
        const w_bytes = @as(usize, total_n) * tc.k / 2;
        var ev_full: EvalView = .{ .x_bf16 = x, .packed_buf = packed_bytes, .rows = rows, .k = tc.k, .n = tc.n, .groups = tc.groups, .kc = tc.kc, .use_mma = false, .ctx = ctx };
        packed_bytes[packed_bytes.len - 1] ^= 0x04;
        ev_full.run(gemv_out);
        try std.testing.expect(!std.mem.eql(u16, gemv_out, ref_out));
        ev_full.use_mma = true;
        ev_full.run(mma_out);
        try std.testing.expect(!std.mem.eql(u16, mma_out, ref_out));
        packed_bytes[packed_bytes.len - 1] ^= 0x04;

        packed_bytes[w_bytes - 1] ^= 0x07;
        ev_full.use_mma = false;
        ev_full.run(gemv_out);
        try std.testing.expect(!std.mem.eql(u16, gemv_out, ref_out));
        packed_bytes[w_bytes - 1] ^= 0x07;

        packed_bytes[2 * w_bytes - 1] ^= 0x07;
        ev_full.use_mma = true;
        ev_full.run(mma_out);
        try std.testing.expect(!std.mem.eql(u16, mma_out, ref_out));
    }
}

test "dense_mxfp4 parity domain: finite intermediate dots match; unscaled MMA overflows at X=2^126, w=+4, s=1/4" {
    const a = std.testing.allocator;
    const ctx = try parseEvalCtx(sources.dsv41.dense_mxfp4);
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    wc[0] = 0x38; // FP8 +1.0 -> MXFP4 nibble +4.0 with E8M0 scale 125 (1/4).
    var dual_buf: [32 * 33]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &dual_buf);
    try std.testing.expectEqual(@as(u8, 125), dual_buf[32 * 32]);
    // Parity holds whenever unscaled 32-element dots stay finite in FP32 (e.g. 2^124 * 4 = 2^126 -> 0x7d80).
    var x_ok: [32]u16 = @splat(0);
    x_ok[0] = 0x7d80;
    var ev: EvalView = .{ .x_bf16 = &x_ok, .packed_buf = &dual_buf, .rows = 1, .k = 32, .n = 32, .groups = 1, .kc = 4, .use_mma = false, .ctx = ctx };
    try std.testing.expectEqual(@as(u16, 0x7d80), ev.elem(0, 0, 0));
    ev.use_mma = true;
    try std.testing.expectEqual(@as(u16, 0x7d80), ev.elem(0, 0, 0));
    // At X=2^126 (0x7e80), unscaled MMA dot (2^128) overflows FP32 before * 1/4 (0x7f80), while GEMV stays 0x7e80.
    x_ok[0] = 0x7e80;
    ev.use_mma = false;
    try std.testing.expectEqual(@as(u16, 0x7e80), ev.elem(0, 0, 0));
    ev.use_mma = true;
    try std.testing.expectEqual(@as(u16, 0x7f80), ev.elem(0, 0, 0));
}
