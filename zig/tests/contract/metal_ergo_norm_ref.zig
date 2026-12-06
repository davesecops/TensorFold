//! Float64 reference math and accumulator simulation for ergo.metal target norm kernel contract probes.
const std = @import("std");
const contract = @import("contract");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;

pub const ergo_eps: f32 = 1e-12;

pub fn normDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 10;
}

pub fn sphericalCoefs64(s: f64) [2]f64 {
    const sig: f64 = if (s >= 0.0) 1.0 / (1.0 + @exp(-s)) else blk: {
        const ep = @exp(s);
        break :blk ep / (1.0 + ep);
    };
    const res_coef: f64 = if (s < 1.0)
        @sqrt(@max(1.0 - sig * sig, 0.0))
    else blk: {
        const es = @exp(-s);
        break :blk sig * @sqrt(2.0 * es + es * es);
    };
    return .{ sig, res_coef };
}

pub inline fn bf16Round64(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

pub fn embedRef(shape: c.Shape, x: []const f64, w: []const f32, want: []f64, mag: []f64) void {
    const k = shape.k;
    const kf: f64 = @floatFromInt(k);
    for (0..shape.rows) |r| {
        const base = r * k;
        var sq: f64 = 0.0;
        for (0..k) |col| sq += x[base + col] * x[base + col];
        const inv = 1.0 / @sqrt(sq / kf + ergo_eps);
        for (0..k) |col| {
            const y = x[base + col] * inv * w[col];
            want[base + col] = y;
            mag[base + col] = @abs(y) * 0.5;
        }
    }
}

pub fn embedSimulate(a: std.mem.Allocator, shape: c.Shape, x: []const f64, w: []const f32, acc: c.Accum, order: g.Order, out: []f64) !void {
    const k = shape.k;
    const kf: f64 = @floatFromInt(k);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    for (0..shape.rows) |r| {
        const base = r * k;
        for (0..k) |col| terms[col] = x[base + col] * x[base + col];
        const sq = rows_mod.sumIn(acc, order, terms);
        const inv = 1.0 / @sqrt(sq / kf + ergo_eps);
        for (0..k) |col| out[base + col] = x[base + col] * inv * w[col];
    }
}

pub const ResidualInputs = struct {
    shape: c.Shape,
    has_shared: bool,
    br: []const u16,
    sh: []const u16,
    sh_sc: []const f32,
    post_w: []const f32,
    res_sc: []const f32,
    next_w: []const f32,
    res_init: []const f32,
};

pub fn residualRef(
    a: std.mem.Allocator,
    inp: ResidualInputs,
    res_out: []f64,
    res_mag: []f64,
    res_tie: ?[]f64,
    next_out: ?[]f64,
    next_mag: ?[]f64,
    next_tie: ?[]f64,
) !void {
    const k = inp.shape.k;
    const kf: f64 = @floatFromInt(k);
    const b_comb = try a.alloc(f64, k);
    defer a.free(b_comb);
    const b_spread = try a.alloc(f64, k);
    defer a.free(b_spread);
    const delta = c.gamma(@floatFromInt(normDepth(inp.shape)), c.unit(.f32)) + 16.0 * c.unit(.f32);

    for (0..inp.shape.rows) |r| {
        const base = r * k;
        var inv_s: f64 = 0.0;
        if (inp.has_shared) {
            var sq_s: f64 = 0.0;
            for (0..k) |col| {
                const sv: f64 = c.fromBf16(inp.sh[base + col]);
                sq_s += sv * sv;
            }
            inv_s = 1.0 / @sqrt(sq_s / kf + ergo_eps);
        }
        var sq_b: f64 = 0.0;
        var d_sq_b: f64 = 0.0;
        for (0..k) |col| {
            const bv0: f64 = c.fromBf16(inp.br[base + col]);
            var bv = bv0;
            var sp: f64 = 0.0;
            if (inp.has_shared) {
                const raw = @as(f64, c.fromBf16(inp.sh[base + col])) * inv_s * inp.sh_sc[col];
                const sn = bf16Round64(raw);
                bv = bf16Round64(bv0 + sn);
                if (std.math.isFinite(raw)) {
                    const sn_lo = bf16Round64(raw * (1.0 - delta));
                    const sn_hi = bf16Round64(raw * (1.0 + delta));
                    const bc_lo = bf16Round64(bv0 + @min(sn_lo, sn_hi));
                    const bc_hi = bf16Round64(bv0 + @max(sn_lo, sn_hi));
                    sp = @abs(bc_hi - bc_lo);
                }
            }
            b_comb[col] = bv;
            b_spread[col] = sp;
            sq_b += bv * bv;
            d_sq_b += 2.0 * @abs(bv) * sp + sp * sp;
        }
        const inv_b = 1.0 / @sqrt(sq_b / kf + ergo_eps);
        const inv_b_tie_rel = if (d_sq_b > 0.0 and sq_b > 0.0) 0.5 * (d_sq_b / sq_b) else 0.0;

        var sq_r: f64 = 0.0;
        for (0..k) |col| {
            const b_norm = b_comb[col] * inv_b * inp.post_w[col];
            const coefs = sphericalCoefs64(inp.res_sc[col]);
            const t_br = coefs[0] * b_norm;
            const t_res = coefs[1] * @as(f64, inp.res_init[base + col]);
            const r_new = t_br + t_res;
            res_out[base + col] = r_new;
            res_mag[base + col] = @abs(t_br) * 0.5;
            if (res_tie) |rt| {
                const ops_err = 24.0 * c.unit(.f32) * (@abs(t_br) + @abs(t_res));
                const tie_err = @abs(coefs[0] * b_spread[col] * inv_b * inp.post_w[col]) + inv_b_tie_rel * @abs(t_br);
                rt[base + col] = tie_err + ops_err;
            }
            sq_r += r_new * r_new;
        }
        if (next_out) |no| {
            const nm = next_mag.?;
            const inv_r = 1.0 / @sqrt(sq_r / kf + ergo_eps);
            const g_sum = c.gamma(@floatFromInt(normDepth(inp.shape)), c.unit(.f32));
            for (0..k) |col| {
                const y = res_out[base + col] * inv_r * inp.next_w[col];
                no[base + col] = y;
                nm[base + col] = @abs(y) * 0.5;
                if (next_tie) |nt| {
                    const rt_val = if (res_tie) |rt| rt[base + col] else 0.0;
                    const dr_val = g_sum * res_mag[base + col] + rt_val;
                    nt[base + col] = @abs(dr_val * inv_r * inp.next_w[col]);
                }
            }
        }
    }
}

pub fn residualSimulate(a: std.mem.Allocator, inp: ResidualInputs, acc: c.Accum, order: g.Order, out: []f64) !void {
    const k = inp.shape.k;
    const kf: f64 = @floatFromInt(k);
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    const b_comb = try a.alloc(f64, k);
    defer a.free(b_comb);

    for (0..inp.shape.rows) |r| {
        const base = r * k;
        var inv_s: f64 = 0.0;
        if (inp.has_shared) {
            for (0..k) |col| {
                const sv: f64 = c.fromBf16(inp.sh[base + col]);
                terms[col] = sv * sv;
            }
            const sq_s = rows_mod.sumIn(acc, order, terms);
            inv_s = 1.0 / @sqrt(sq_s / kf + ergo_eps);
        }
        for (0..k) |col| {
            var bv: f64 = c.fromBf16(inp.br[base + col]);
            if (inp.has_shared) {
                const sn = bf16Round64(@as(f64, c.fromBf16(inp.sh[base + col])) * inv_s * inp.sh_sc[col]);
                bv = bf16Round64(bv + sn);
            }
            b_comb[col] = bv;
            terms[col] = bv * bv;
        }
        const sq_b = rows_mod.sumIn(acc, order, terms);
        const inv_b = 1.0 / @sqrt(sq_b / kf + ergo_eps);
        for (0..k) |col| {
            const b_norm = b_comb[col] * inv_b * inp.post_w[col];
            const coefs = sphericalCoefs64(inp.res_sc[col]);
            out[base + col] = coefs[0] * b_norm + coefs[1] * @as(f64, inp.res_init[base + col]);
        }
    }
}
