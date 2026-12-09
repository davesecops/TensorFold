//! Float64 reference, trellis decode, FWHT-128, and accumulator simulation for mlx_tf `tfq5_gemm_bf16`.
const std = @import("std");
const contract = @import("contract");
const tfq5_tables = @import("mlx_tf_tfq5_tables");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;

pub const lut_fp16 = &tfq5_tables.canonical_lut_fp16;
const mul_const: u32 = 0x61C88647;
const lut_shift: u5 = 21;
const seed_init: u32 = 0x5A5A;
const inv_sqrt_128: f64 = 1.0 / @sqrt(128.0);
const fp16_max: f64 = 65504.0;

pub fn depth(s: c.Shape) usize {
    return s.k + 24;
}

inline fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn f64ToF16Bits(v: f64) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

inline fn f64RoundF16(v: f64) f64 {
    const h: f16 = @floatCast(v);
    return @floatCast(h);
}

fn tileWords(rate_x2: u32) usize {
    return @as(usize, rate_x2) * 4;
}

fn decodeLane8(words: []const u32, rate_x2: u32, lane: u32) [8]u16 {
    const ke: u32 = rate_x2 >> 1;
    const ko: u32 = (rate_x2 + 1) >> 1;
    const nw: u32 = 4 * rate_x2;
    const b0: u32 = 16 + 4 * lane * rate_x2 + ke;
    const widx: u32 = b0 >> 5;
    const off: u6 = @intCast(b0 & 31);
    const t0: u32 = if (widx == 0) seed_init else if (widx <= nw) words[widx - 1] else 0;
    const t1: u32 = if (widx + 1 <= nw) words[widx] else 0;
    const t2: u32 = if (widx + 2 <= nw) words[widx + 1] else 0;
    const hi: u64 = (@as(u64, t0) << 32) | @as(u64, t1);
    const bits: u64 = (hi << off) | ((@as(u64, t2) << off) >> 32);

    var out: [8]u16 = undefined;
    for (0..4) |pair| {
        const sh_e: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2);
        const sh_o: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2 - ko);
        const se: u32 = @truncate((bits >> sh_e) & 0xFFFF);
        const so: u32 = @truncate((bits >> sh_o) & 0xFFFF);
        out[2 * pair + 0] = lut_fp16[(se *% mul_const) >> lut_shift];
        out[2 * pair + 1] = lut_fp16[(so *% mul_const) >> lut_shift];
    }
    return out;
}

fn decodeBlock128(blk_words: []const u32, rate_x2: u32, out_w: *[128 * 128]f64) void {
    const tw = tileWords(rate_x2);
    for (0..8) |tc8| {
        for (0..8) |tr| {
            const tile = blk_words[(8 * tc8 + tr) * tw ..][0..tw];
            for (0..32) |lane_usize| {
                const lane: u32 = @intCast(lane_usize);
                const wv = decodeLane8(tile, rate_x2, lane);
                const out_r0 = tr * 16 + (lane >> 2);
                const out_r1 = out_r0 + 8;
                const col0 = tc8 * 16 + ((lane & 3) << 1);
                out_w[out_r0 * 128 + col0 + 0] = f16BitsToF64(wv[0]);
                out_w[out_r0 * 128 + col0 + 1] = f16BitsToF64(wv[1]);
                out_w[out_r0 * 128 + col0 + 8] = f16BitsToF64(wv[2]);
                out_w[out_r0 * 128 + col0 + 9] = f16BitsToF64(wv[3]);
                out_w[out_r1 * 128 + col0 + 0] = f16BitsToF64(wv[4]);
                out_w[out_r1 * 128 + col0 + 1] = f16BitsToF64(wv[5]);
                out_w[out_r1 * 128 + col0 + 8] = f16BitsToF64(wv[6]);
                out_w[out_r1 * 128 + col0 + 9] = f16BitsToF64(wv[7]);
            }
        }
    }
}

fn fwht128_64(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (i..i + h) |j| {
                const a = v[j];
                const b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (v) |*e| e.* *= inv_sqrt_128;
}

pub const Data = struct {
    a: std.mem.Allocator,
    shape: c.Shape,
    is_mixed: bool,
    rate_x2: u32,
    fill: g.Fill,
    words: []u32,
    scales: []u16,
    su: []u16,
    sv: []u16,
    rb_rates: []u8,
    rb_woffs: []u64,
    x: []u16,

    pub fn init(a: std.mem.Allocator, shape: c.Shape, is_mixed: bool, rate_x2: u32, fill: g.Fill, seed: u64) !Data {
        const n_rb = shape.n / 128;
        const n_bc = shape.k / 128;
        const rb_rates = try a.alloc(u8, @max(n_rb, 1));
        errdefer a.free(rb_rates);
        const rb_woffs = try a.alloc(u64, @max(n_rb + 1, 2));
        errdefer a.free(rb_woffs);

        const mixed_cycle = [_]u8{ 3, 10, 6, 5, 8, 4, 7, 9 };
        var total_words: usize = 0;
        if (is_mixed) {
            var off: u64 = 0;
            for (0..n_rb) |rb| {
                const r2: u8 = mixed_cycle[rb % mixed_cycle.len];
                rb_rates[rb] = r2;
                rb_woffs[rb] = off;
                off += @as(u64, n_bc) * 256 * @as(u64, r2);
            }
            rb_woffs[n_rb] = off;
            total_words = @intCast(off);
        } else {
            @memset(rb_rates, 0);
            @memset(rb_woffs, 0);
            total_words = n_rb * n_bc * 256 * @as(usize, rate_x2);
        }

        const words = try a.alloc(u32, total_words);
        errdefer a.free(words);
        const scales = try a.alloc(u16, n_rb * n_bc);
        errdefer a.free(scales);
        const su = try a.alloc(u16, shape.k);
        errdefer a.free(su);
        const sv = try a.alloc(u16, shape.n);
        errdefer a.free(sv);
        const x = try a.alloc(u16, shape.rows * shape.k);
        errdefer a.free(x);

        var d = Data{
            .a = a,
            .shape = shape,
            .is_mixed = is_mixed,
            .rate_x2 = rate_x2,
            .fill = fill,
            .words = words,
            .scales = scales,
            .su = su,
            .sv = sv,
            .rb_rates = rb_rates,
            .rb_woffs = rb_woffs,
            .x = x,
        };
        try d.populate(seed);
        return d;
    }

    pub fn deinit(self: Data) void {
        self.a.free(self.words);
        self.a.free(self.scales);
        self.a.free(self.su);
        self.a.free(self.sv);
        self.a.free(self.rb_rates);
        self.a.free(self.rb_woffs);
        self.a.free(self.x);
    }

    pub fn outputs(self: Data) usize {
        return self.shape.rows * self.shape.n;
    }

    fn rowblkRate(self: Data, rb: usize) u32 {
        return if (self.is_mixed) self.rb_rates[rb] else self.rate_x2;
    }

    fn rowblkWordOff(self: Data, rb: usize) usize {
        const n_bc = self.shape.k / 128;
        if (self.is_mixed) return @intCast(self.rb_woffs[rb]);
        return rb * n_bc * 256 * @as(usize, self.rate_x2);
    }

    fn populate(self: *Data, seed: u64) !void {
        const n_rb = self.shape.n / 128;
        const n_bc = self.shape.k / 128;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x7F05BEEF);
        const rng = prng.random();

        if (self.fill == .stress) {
            if (n_bc < 4) return error.StressNeedsFourKBlocks;
            for (0..n_rb) |rb| {
                const r2 = self.rowblkRate(rb);
                const blk_words = 256 * @as(usize, r2);
                const base = self.rowblkWordOff(rb);
                for (self.words[base..][0..blk_words]) |*w| w.* = rng.int(u32);
                for (1..n_bc) |bc| {
                    @memcpy(self.words[base + bc * blk_words ..][0..blk_words], self.words[base..][0..blk_words]);
                }
                const half_bc = (n_bc - 2) / 2;
                for (0..n_bc) |bc| {
                    const sc: f64 = if (bc < half_bc) 128.0 else if (bc < 2 * half_bc) -128.0 else if (bc == 2 * half_bc) 0.0 else 0.5;
                    self.scales[rb * n_bc + bc] = f64ToF16Bits(sc);
                }
            }
            @memset(self.su, f64ToF16Bits(1.0));
            @memset(self.sv, f64ToF16Bits(1.0));
            // Constant rows chosen so half(128 * v / sqrt(128)) is an exact power of two (256, 128, 64, 32).
            const exact_row_vals = [_]u16{ c.toBf16(22.625), c.toBf16(11.3125), c.toBf16(5.65625), c.toBf16(2.828125) };
            for (0..self.shape.rows) |r| {
                @memset(self.x[r * self.shape.k ..][0..self.shape.k], exact_row_vals[r % exact_row_vals.len]);
            }
            return;
        }

        for (self.words) |*w| w.* = rng.int(u32);
        for (self.scales) |*s| s.* = f64ToF16Bits(0.25 + 0.5 * rng.float(f64));
        for (self.su) |*v| v.* = f64ToF16Bits(0.75 + 0.5 * rng.float(f64));
        for (self.sv) |*v| v.* = f64ToF16Bits(0.75 + 0.5 * rng.float(f64));
        for (self.x) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);

        if (self.fill == .nonfinite) {
            if (n_rb < 2) return error.NonfiniteNeedsTwoRowBlocks;
            const n = self.outputs();
            const pre = try self.a.alloc(f64, n);
            defer self.a.free(pre);
            const dummy_mag = try self.a.alloc(f64, n);
            defer self.a.free(dummy_mag);
            try self.reference(pre, dummy_mag, null);

            // Plant NaN in rb=0 scale to exercise MMA/drain/invFWHT propagation across all rows.
            self.scales[0] = f64ToF16Bits(std.math.nan(f64));

            // Plant NaN, +Inf, and -Inf in rb=1 sv at columns bounded away from zero across every row.
            const plant_vals = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            var planted: usize = 0;
            for (128..256) |col| {
                if (planted == plant_vals.len) break;
                var min_abs: f64 = std.math.inf(f64);
                for (0..self.shape.rows) |r| {
                    min_abs = @min(min_abs, @abs(pre[r * self.shape.n + col]));
                }
                if (min_abs > 0.05) {
                    self.sv[col] = f64ToF16Bits(plant_vals[planted]);
                    planted += 1;
                }
            }
            if (planted < plant_vals.len) return error.NonfinitePlantShort;
        }
    }

    pub fn reference(self: Data, want: []f64, mag: []f64, tie_out: ?[]f64) !void {
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const n_rb = n / 128;
        const n_bc = k / 128;

        const x_rot = try self.a.alloc(f64, rows * k);
        defer self.a.free(x_rot);
        const dx_rot = try self.a.alloc(f64, rows * k);
        defer self.a.free(dx_rot);
        const fwht_eps = c.gamma(12.0, c.unit(.f32));

        for (0..rows) |r| {
            for (0..n_bc) |bc| {
                var vx: [128]f64 = undefined;
                var abs_in: f64 = 0.0;
                for (0..128) |j| {
                    const col = bc * 128 + j;
                    const v = @as(f64, c.fromBf16(self.x[r * k + col])) * f16BitsToF64(self.su[col]);
                    vx[j] = v;
                    abs_in += @abs(v);
                }
                fwht128_64(&vx);
                const err_x = fwht_eps * abs_in * inv_sqrt_128;
                for (0..128) |j| {
                    const clamped = std.math.clamp(vx[j], -fp16_max, fp16_max);
                    x_rot[r * k + bc * 128 + j] = f64RoundF16(clamped);
                    const lo = f64RoundF16(std.math.clamp(vx[j] - err_x, -fp16_max, fp16_max));
                    const hi = f64RoundF16(std.math.clamp(vx[j] + err_x, -fp16_max, fp16_max));
                    dx_rot[r * k + bc * 128 + j] = @abs(hi - lo);
                }
            }
        }

        const y_rot = try self.a.alloc(f64, rows * 128);
        defer self.a.free(y_rot);
        const y_mag = try self.a.alloc(f64, rows * 128);
        defer self.a.free(y_mag);
        const y_tie = try self.a.alloc(f64, rows * 128);
        defer self.a.free(y_tie);
        var w_blk: [128 * 128]f64 = undefined;

        for (0..n_rb) |rb| {
            const r2 = self.rowblkRate(rb);
            const blk_words = 256 * @as(usize, r2);
            const w_rb_off = self.rowblkWordOff(rb);
            @memset(y_rot, 0.0);
            @memset(y_mag, 0.0);
            @memset(y_tie, 0.0);

            for (0..n_bc) |bc| {
                const fsc = f16BitsToF64(self.scales[rb * n_bc + bc]);
                const fsc_abs = @abs(fsc);
                const blk_slice = self.words[w_rb_off + bc * blk_words ..][0..blk_words];
                decodeBlock128(blk_slice, r2, &w_blk);

                for (0..rows) |r| {
                    const xr = x_rot[r * k + bc * 128 ..][0..128];
                    const dx = dx_rot[r * k + bc * 128 ..][0..128];
                    for (0..128) |ir| {
                        var sum: f64 = 0.0;
                        var m_sum: f64 = 0.0;
                        var t_sum: f64 = 0.0;
                        const wrow = w_blk[ir * 128 ..][0..128];
                        for (0..128) |ic| {
                            const wv = wrow[ic];
                            const prod = wv * xr[ic];
                            sum += prod;
                            m_sum += @abs(prod);
                            t_sum += @abs(wv) * dx[ic];
                        }
                        y_rot[r * 128 + ir] += sum * fsc;
                        y_mag[r * 128 + ir] += m_sum * fsc_abs;
                        y_tie[r * 128 + ir] += t_sum * fsc_abs;
                    }
                }
            }

            for (0..rows) |r| {
                var vy: [128]f64 = undefined;
                @memcpy(&vy, y_rot[r * 128 ..][0..128]);
                fwht128_64(&vy);
                var sum_m: f64 = 0.0;
                var sum_t: f64 = 0.0;
                for (0..128) |ir| {
                    sum_m += y_mag[r * 128 + ir];
                    sum_t += y_tie[r * 128 + ir];
                }
                for (0..128) |j| {
                    const col = rb * 128 + j;
                    const sv_v = f16BitsToF64(self.sv[col]);
                    const out_idx = r * n + col;
                    want[out_idx] = vy[j] * sv_v;
                    mag[out_idx] = sum_m * inv_sqrt_128 * @abs(sv_v);
                    if (tie_out) |to| to[out_idx] = sum_t * inv_sqrt_128 * @abs(sv_v);
                }
            }
        }
    }

    pub fn simulate(self: Data, acc: c.Accum, order: g.Order, out: []f64) !void {
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const n_rb = n / 128;
        const n_bc = k / 128;

        const x_rot = try self.a.alloc(f64, rows * k);
        defer self.a.free(x_rot);
        for (0..rows) |r| {
            for (0..n_bc) |bc| {
                var vx: [128]f64 = undefined;
                for (0..128) |j| {
                    const col = bc * 128 + j;
                    vx[j] = @as(f64, c.fromBf16(self.x[r * k + col])) * f16BitsToF64(self.su[col]);
                }
                fwht128_64(&vx);
                for (0..128) |j| {
                    x_rot[r * k + bc * 128 + j] = f64RoundF16(std.math.clamp(vx[j], -fp16_max, fp16_max));
                }
            }
        }

        const blk_terms = try self.a.alloc(f64, rows * 128 * n_bc);
        defer self.a.free(blk_terms);
        var w_blk: [128 * 128]f64 = undefined;

        for (0..n_rb) |rb| {
            const r2 = self.rowblkRate(rb);
            const blk_words = 256 * @as(usize, r2);
            const w_rb_off = self.rowblkWordOff(rb);
            for (0..n_bc) |bc| {
                const fsc = f16BitsToF64(self.scales[rb * n_bc + bc]);
                const blk_slice = self.words[w_rb_off + bc * blk_words ..][0..blk_words];
                decodeBlock128(blk_slice, r2, &w_blk);
                for (0..rows) |r| {
                    const xr = x_rot[r * k + bc * 128 ..][0..128];
                    for (0..128) |ir| {
                        var dot: f64 = 0.0;
                        const wrow = w_blk[ir * 128 ..][0..128];
                        for (0..128) |ic| {
                            if (xr[ic] != 0.0) dot += wrow[ic] * xr[ic];
                        }
                        blk_terms[(r * 128 + ir) * n_bc + bc] = dot * fsc;
                    }
                }
            }
            for (0..rows) |r| {
                var vy: [128]f64 = undefined;
                for (0..128) |ir| {
                    vy[ir] = rows_mod.sumIn(acc, order, blk_terms[(r * 128 + ir) * n_bc ..][0..n_bc]);
                }
                fwht128_64(&vy);
                for (0..128) |j| {
                    const col = rb * 128 + j;
                    out[r * n + col] = vy[j] * f16BitsToF64(self.sv[col]);
                }
            }
        }
    }
};
