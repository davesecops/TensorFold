//! Pure-CPU reference oracle for LaneQ-3.0 64-centroid antipodal 2D Pair-LUT packing, FWHT-128, E4M3 AQ, and MMA tiles.
const std = @import("std");

/// Exact 32-entry 2D antipodal Pair-LUT (64 centroids) matching `laneq3p0.c` / `laneq3p0_routed.metal`.
pub const lq3_book = [32]u32{
    0x32c52d17, 0xaf153689, 0xb81f32a8, 0x35a33804, 0x3a1a3220, 0xb8593981, 0xadee3aff, 0xbb913558,
    0x35cb3bc9, 0x3a6739e9, 0x3cd237d0, 0xb7e63cf7, 0x3d5d2628, 0xbc063b67, 0x2d483dab, 0x39f83d47,
    0xbdbd3838, 0x3d693c32, 0xbc2c3e41, 0x3f513864, 0xb5853f83, 0xbfd53235, 0x37a13fae, 0xbea73c4d,
    0x3d153ed0, 0x40503da4, 0xbbec40dc, 0xc10b3aad, 0x2d4c4150, 0xbfa33f66, 0x4157363d, 0x3d124104,
};

pub fn bookPair(idx: usize, neg: bool) [2]f16 {
    const word = lq3_book[idx] ^ (if (neg) @as(u32, 0x80008000) else 0);
    return .{ @bitCast(@as(u16, @truncate(word))), @bitCast(@as(u16, @truncate(word >> 16))) };
}

pub fn lq3Get5(w0: u32, w1: u32, z: u32, j: u32) u32 {
    const bit = j * 5;
    if (bit < 28) return (w0 >> @intCast(bit)) & 31;
    if (bit < 32) return ((w0 >> @intCast(bit)) | (w1 << @intCast(32 - bit))) & 31;
    if (bit < 60) return (w1 >> @intCast(bit - 32)) & 31;
    if (bit < 64) return ((w1 >> @intCast(bit - 32)) | (z << @intCast(64 - bit))) & 31;
    return (z >> @intCast(bit - 64)) & 31;
}

pub fn bf16Round(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return if (std.math.isNan(v)) 0x7fc0 else @truncate((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact 128-pt FWHT with Rademacher signs matching `tf_dsv41_lq3_k_h128_bf16` and `laneq3p0.c`.
pub fn kH128(in: []const f32, signs: []const u32, out: []f32) void {
    const inv_sqrt128: f32 = 0.08838834764831845;
    var blk: [128]f32 = undefined;
    var base: usize = 0;
    while (base < in.len) : (base += 128) {
        for (0..128) |i| {
            const idx = base + i;
            const s: f32 = if (((signs[idx >> 5] >> @intCast(idx & 31)) & 1) != 0) -1.0 else 1.0;
            blk[i] = in[idx] * s;
        }
        var step: usize = 1;
        while (step < 128) : (step <<= 1) {
            var i: usize = 0;
            while (i < 128) : (i += step * 2) {
                for (0..step) |j| {
                    const a = blk[i + j];
                    const b = blk[i + j + step];
                    blk[i + j] = a + b;
                    blk[i + j + step] = a - b;
                }
            }
        }
        for (0..128) |i| out[base + i] = blk[i] * inv_sqrt128;
    }
}

fn e4m3Exp(amax: f32) i32 {
    const x: f32 = @max(amax, 1e-4) * (1.0 / 448.0);
    const b: u32 = @bitCast(x);
    return @as(i32, @intCast((b >> 23) & 0xFF)) - 127 + @as(i32, if ((b & 0x7FFFFF) != 0) 1 else 0);
}

fn e4m3Pow2(e: i32) f32 {
    return @bitCast(@as(u32, @intCast(e + 127)) << 23);
}

fn rintEvenU32(x: f32) u32 {
    const f = @floor(x);
    const d = x - f;
    const fi: u32 = @intFromFloat(f);
    if (d > 0.5) return fi + 1;
    if (d < 0.5) return fi;
    return if ((fi & 1) != 0) fi + 1 else fi;
}

fn e4m3Code(a: f32, neg: bool) u32 {
    const b: u32 = @bitCast(a);
    const br: u32 = b +% 0x7FFFF +% ((b >> 20) & 1);
    const c: u32 = if (a < 0.015625)
        rintEvenU32(a * 512.0)
    else
        (((br >> 23) - 120) << 3) | ((br >> 20) & 7);
    return if (neg) (c | 0x80) else c;
}

fn e4m3Val(c: u32) f32 {
    const hbits: u16 = @intCast(((c & 0x7F) << 7) | ((c & 0x80) << 8));
    const h: f16 = @bitCast(hbits);
    return @as(f32, @floatCast(h)) * 256.0;
}

/// Bit-exact block-32 E4M3 activation quantization matching `lq3_e4m3_quant_bf16` & `laneq_apply_swiglu_bf16`.
pub fn actQuantBlock32(vals: *[32]f32) void {
    var vq: [32]f32 = undefined;
    var amax: f32 = 0.0;
    var bad = false;
    for (vals.*, 0..) |raw, j| {
        const v = bf16ToF32(bf16Round(raw));
        vq[j] = v;
        if (std.math.isFinite(v)) {
            amax = @max(amax, @abs(v));
        } else {
            bad = true;
        }
    }
    if (bad) {
        const nan_bf = bf16ToF32(0x7fc0);
        for (vals) |*vp| vp.* = nan_bf;
        return;
    }
    const e = e4m3Exp(amax);
    const inv_sc = e4m3Pow2(-e);
    const sc = e4m3Pow2(e);
    for (vals, 0..) |*vp, j| {
        const scaled = @min(@abs(vq[j]) * inv_sc, 448.0);
        const q = e4m3Val(e4m3Code(scaled, std.math.signbit(vq[j]))) * sc;
        vp.* = bf16ToF32(bf16Round(q));
    }
}

/// Exact LaneQ-3.0 64-centroid 2D Pair-LUT packer matching `laneq3p0.c` (`lq30_pack_16x6` + least-squares scale).
pub fn packMatrix(a: std.mem.Allocator, w: []const f32, N: usize, K: usize, signs: []const u32, q_lo: []u8, q_hi_sgn: []u8, row_scale: []f32) !void {
    const rot = try a.alloc(f32, K);
    defer a.free(rot);
    @memset(q_lo, 0);
    @memset(q_hi_sgn, 0);
    const qlo_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, q_lo));
    const qhs_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, q_hi_sgn));
    const n_kb = K / 128;
    for (0..N) |row| {
        kH128(w[row * K ..][0..K], signs, rot);
        var s2: f64 = 0.0;
        for (rot) |v| s2 += @as(f64, v) * @as(f64, v);
        if (s2 <= 0.0) {
            row_scale[row] = 0.0;
            continue;
        }
        const inv_rms: f32 = @floatCast(1.0 / @sqrt(s2 / @as(f64, @floatFromInt(K))));
        var dot_wq: f64 = 0.0;
        var sum_q2: f64 = 0.0;
        const nb = row / 8;
        const rn = row & 7;
        for (0..n_kb) |kb| {
            const slab = nb * n_kb + kb;
            for (0..4) |g32| {
                const k_off = kb * 128 + g32 * 32;
                var q64: u64 = 0;
                var t16: u16 = 0;
                var sgn_mask: u16 = 0;
                for (0..16) |j| {
                    const w0 = rot[k_off + 2 * j];
                    const w1 = rot[k_off + 2 * j + 1];
                    const z0 = w0 * inv_rms;
                    const z1 = w1 * inv_rms;
                    var best_i: usize = 0;
                    var best_s = false;
                    var best_d: f32 = std.math.inf(f32);
                    for (0..32) |ci| {
                        const cp = bookPair(ci, false);
                        const c0: f32 = @floatCast(cp[0]);
                        const c1: f32 = @floatCast(cp[1]);
                        const dp = (z0 - c0) * (z0 - c0) + (z1 - c1) * (z1 - c1);
                        if (dp < best_d) {
                            best_d = dp;
                            best_i = ci;
                            best_s = false;
                        }
                        const dn = (z0 + c0) * (z0 + c0) + (z1 + c1) * (z1 + c1);
                        if (dn < best_d) {
                            best_d = dn;
                            best_i = ci;
                            best_s = true;
                        }
                    }
                    const qp = bookPair(best_i, best_s);
                    const q0: f64 = @floatCast(qp[0]);
                    const q1: f64 = @floatCast(qp[1]);
                    dot_wq += @as(f64, w0) * q0 + @as(f64, w1) * q1;
                    sum_q2 += q0 * q0 + q1 * q1;
                    if (best_s) sgn_mask |= @as(u16, 1) << @intCast(j);
                    const bit: u7 = @intCast(j * 5);
                    const v: u64 = @intCast(best_i & 31);
                    if (bit <= 59) {
                        q64 |= v << @intCast(bit);
                    } else if (bit < 64) {
                        q64 |= v << @intCast(bit);
                        t16 |= @intCast(v >> @intCast(64 - bit));
                    } else {
                        t16 |= @intCast(v << @intCast(bit - 64));
                    }
                }
                const lane = (rn << 2) | g32;
                qlo_u32[slab * 64 + 2 * lane] = @truncate(q64);
                qlo_u32[slab * 64 + 2 * lane + 1] = @truncate(q64 >> 32);
                qhs_u32[slab * 32 + lane] = @as(u32, t16) | (@as(u32, sgn_mask) << 16);
            }
        }
        row_scale[row] = if (sum_q2 > 0.0) @floatCast(dot_wq / sum_q2) else 0.0;
    }
}

/// Scalar decode matvec mirroring `lq3_project` (BF16 X input, half2 W, FP32 acc).
pub fn matvecPacked(x_rot: []const f32, q_lo: []const u8, q_hi_sgn: []const u8, row_scale: []const f32, N: usize, K: usize, out: []f32) void {
    const qlo_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, q_lo));
    const qhs_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, q_hi_sgn));
    const n_kb = K / 128;
    for (0..N / 8) |nb| {
        var acc = std.mem.zeroes([8][4][2]f32);
        for (0..n_kb) |kb| {
            const slab = nb * n_kb + kb;
            for (0..8) |rn| for (0..4) |g32| {
                const lane = (rn << 2) | g32;
                const w0 = qlo_u32[slab * 64 + 2 * lane];
                const w1 = qlo_u32[slab * 64 + 2 * lane + 1];
                const hi = qhs_u32[slab * 32 + lane];
                const k_off = kb * 128 + g32 * 32;
                for (0..16) |j| {
                    const id = lq3Get5(w0, w1, hi, @intCast(j));
                    const neg = ((hi >> @intCast(16 + j)) & 1) != 0;
                    const wp = bookPair(id, neg);
                    const x0 = bf16ToF32(bf16Round(x_rot[k_off + 2 * j]));
                    const x1 = bf16ToF32(bf16Round(x_rot[k_off + 2 * j + 1]));
                    const pair = &acc[rn][g32];
                    pair[0] = @mulAdd(f32, wp[0], x0, pair[0]);
                    pair[1] = @mulAdd(f32, wp[1], x1, pair[1]);
                }
            };
        }
        for (0..8) |rn| {
            var q: [4]f32 = undefined;
            for (&q, acc[rn]) |*sum, pair| sum.* = pair[0] + pair[1];
            out[nb * 8 + rn] = ((q[0] + q[1]) + (q[2] + q[3])) * row_scale[nb * 8 + rn];
        }
    }
}

/// Tiled MMA prefill oracle mirroring `tf_dsv41_lq3_prefill_{w13,w2}_mma` (BM=32 stride 136, gather, 8x8 FP16->FP32).
pub fn mmaTileMatmul(
    x_buf: []const f32,
    pairs: ?[]const u32,
    out_base: u32,
    nhits: u32,
    topk: u32,
    q_lo: []const u8,
    q_hi_sgn: []const u8,
    row_scale: []const f32,
    N: usize,
    K: usize,
    out: []f32,
) void {
    const qlo_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, q_lo));
    const qhs_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, q_hi_sgn));
    const blocks = K / 128;
    const rows = @min(nhits, 32);
    var tg_x: [32 * 136]f16 = undefined;
    var tg_w: [32 * 136]f16 = undefined;
    var tg_acc: [32 * 32]f32 = undefined;

    var n_tile: usize = 0;
    while (n_tile < N) : (n_tile += 32) {
        @memset(&tg_acc, 0.0);
        for (0..blocks) |g| {
            @memset(&tg_x, @as(f16, 0.0));
            for (0..rows) |r| {
                const tok: usize = if (pairs) |ps| ps[out_base + r] / topk else out_base + r;
                for (0..128) |kk| {
                    const xv = bf16ToF32(bf16Round(x_buf[tok * K + g * 128 + kk]));
                    tg_x[r * 136 + kk] = @floatCast(xv);
                }
            }
            @memset(&tg_w, @as(f16, 0.0));
            for (0..4) |sg| {
                const nb = (n_tile / 8) + sg;
                if (nb * 8 >= N) break;
                const slab = nb * blocks + g;
                for (0..8) |rn| for (0..4) |g32| {
                    const lane = (rn << 2) | g32;
                    const w0 = qlo_u32[slab * 64 + 2 * lane];
                    const w1 = qlo_u32[slab * 64 + 2 * lane + 1];
                    const hi = qhs_u32[slab * 32 + lane];
                    for (0..16) |j| {
                        const wp = bookPair(lq3Get5(w0, w1, hi, @intCast(j)), ((hi >> @intCast(16 + j)) & 1) != 0);
                        const w_row = sg * 8 + rn;
                        tg_w[w_row * 136 + g32 * 32 + 2 * j] = wp[0];
                        tg_w[w_row * 136 + g32 * 32 + 2 * j + 1] = wp[1];
                    }
                };
            }
            var kk: usize = 0;
            while (kk < 128) : (kk += 8) {
                for (0..4) |sg| {
                    for (0..32) |m| {
                        for (0..8) |dn| {
                            var s: f32 = 0.0;
                            for (0..8) |dk| {
                                s += @as(f32, tg_x[m * 136 + kk + dk]) * @as(f32, tg_w[(sg * 8 + dn) * 136 + kk + dk]);
                            }
                            tg_acc[m * 32 + sg * 8 + dn] += s;
                        }
                    }
                }
            }
        }
        for (0..rows) |r| {
            for (0..32) |dn| {
                const n = n_tile + dn;
                if (n < N) out[(out_base + r) * N + n] = tg_acc[r * 32 + dn] * row_scale[n];
            }
        }
    }
}
