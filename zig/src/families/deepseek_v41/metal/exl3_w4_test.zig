//! Exhaustive CPU oracles for Wave 4 zero-repack exact MCG: neighbor-shuffle (294,912 states), r1..r4, W2 N64, presort.
const std = @import("std");
const xe = @import("experts_exl3_a9h5.zig");
const experts_x3 = @import("experts_exl3.zig");
const x3_lane = @import("exl3_lane.zig");
const s_h5 = @import("exl3_scalar_h5_lane.zig");
const diag = @import("exl3_routed_diag.zig");
const x3w = @import("weights_exl3.zig");
const x3 = @import("exl3_proj").exl3_projection;
const mtl = @import("metal");
const sources = @import("kernel_sources");

fn refBit16(ring: []const u8, start_bit: u32) u16 {
    var out: u16 = 0;
    for (0..16) |b| {
        const pos = (start_bit + @as(u32, @intCast(b))) % 640;
        const word = pos >> 5;
        const bit_in_word = 31 - (pos & 31);
        const w = std.mem.readInt(u32, ring[word * 4 ..][0..4], .little);
        out = (out << 1) | @as(u16, @intCast((w >> @intCast(bit_in_word)) & 1));
    }
    return out;
}

fn refRingState(ring: []const u8, li: u32, j: u32) u16 {
    const p: u32 = li * 8 + j;
    const end_bit: u32 = ((p + 1) * 5 - ((p + 1) & 1)) / 2;
    const start_bit: u32 = (end_bit + 640 - 16) % 640;
    return refBit16(ring, start_bit);
}

fn extractBits(v: u32, offset: u32, bits: u32) u32 {
    const mask: u32 = if (bits == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(bits)) - 1;
    return (v >> @intCast(offset)) & mask;
}

fn insertBits(base: u32, ins: u32, offset: u32, bits: u32) u32 {
    const mask: u32 = ((@as(u32, 1) << @intCast(bits)) - 1) << @intCast(offset);
    return (base & ~mask) | ((ins << @intCast(offset)) & mask);
}

fn shuffleStates8(p0: u32, p1: u32, bit: u32, sh32: u32, sh30: u32) [8]u16 {
    const head: u32 = (p0 << @intCast(bit)) | (p1 >> @intCast(sh32));
    const s7: u32 = insertBits(extractBits(p1, sh30, 2), head, 2, 14);
    return .{
        @truncate(extractBits(head, 16, 16)), @truncate(extractBits(head, 13, 16)),
        @truncate(extractBits(head, 11, 16)), @truncate(extractBits(head, 8, 16)),
        @truncate(extractBits(head, 6, 16)),  @truncate(extractBits(head, 3, 16)),
        @truncate(extractBits(head, 1, 16)),  @truncate(s7),
    };
}

test "EXL3 scratch caps Wave 4 neighbor-shuffle + extract_bits bit-exact across 294,912 Arm A and Arm B states" {
    var inv_seen: [32]bool = @splat(false);
    for (0..32) |lane_u| {
        const lane: u32 = @intCast(lane_u);
        const li = xe.a9H5Lane(lane);
        try std.testing.expectEqual(lane, xe.a9H5InvLane(li));
        try std.testing.expect(!inv_seen[li]);
        inv_seen[li] = true;
        const wk = xe.a9H5Walk(li);
        try std.testing.expect(wk.bit >= 2 and wk.bit <= 30);
        try std.testing.expectEqual(@as(u32, 32 - wk.bit), wk.shift);
        try std.testing.expectEqual(@as(u32, 30 - wk.bit), wk.sh30);
        const peer_li = xe.a9H5Lane(wk.peer);
        try std.testing.expectEqual(wk.w1, xe.a9H5Walk(peer_li).w0);
    }
    var prng = std.Random.DefaultPrng.init(0xD541_0004);
    const rng = prng.random();
    var ring: [80]u8 = undefined;
    var checked: usize = 0;
    // 640 one-hot bit rings + 512 random rings = 1,152 rings x 32 lanes x 8 states = 294,912 states per arm.
    for (0..640 + 512) |case_i| {
        if (case_i < 640) {
            @memset(&ring, 0);
            const word = case_i >> 5;
            const bit_in_word: u5 = @intCast(31 - (case_i & 31));
            std.mem.writeInt(u32, ring[word * 4 ..][0..4], @as(u32, 1) << bit_in_word, .little);
        } else {
            rng.bytes(&ring);
        }
        var p0_b: [32]u32 = undefined;
        var p0_a: [32]u32 = undefined;
        for (0..32) |ln| {
            const wb = xe.a9H5Walk(@intCast(ln));
            p0_b[ln] = std.mem.readInt(u32, ring[wb.w0 * 4 ..][0..4], .little);
            const wa = xe.a9H5Walk(xe.a9H5Lane(@intCast(ln)));
            p0_a[ln] = std.mem.readInt(u32, ring[wa.w0 * 4 ..][0..4], .little);
        }
        for (0..32) |ln_u| {
            const ln: u32 = @intCast(ln_u);
            // Arm B: logical index == physical lane.
            const wb = xe.a9H5Walk(ln);
            const peer_b: usize = (ln_u + 1 + @as(usize, @intFromBool(wb.bit < 12))) & 31;
            const st_b = shuffleStates8(p0_b[ln_u], p0_b[peer_b], wb.bit, wb.shift, wb.sh30);
            // Arm A: physical lane -> logical index via a9H5Lane, peer via a9H5InvLane.
            const li = xe.a9H5Lane(ln);
            const wa = xe.a9H5Walk(li);
            const st_a = shuffleStates8(p0_a[ln_u], p0_a[wa.peer], wa.bit, wa.shift, wa.sh30);
            for (0..8) |j| {
                const want_b = refRingState(&ring, ln, @intCast(j));
                const want_a = refRingState(&ring, li, @intCast(j));
                try std.testing.expectEqual(want_b, st_b[j]);
                try std.testing.expectEqual(want_a, st_a[j]);
                checked += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 294_912), checked);
    // Planted negative controls: wrong sh30 shift, wrong peer threshold, or missing Arm A inv_lane must diverge.
    var shift_diffs: usize = 0;
    var peer_diffs: usize = 0;
    var inv_diffs: usize = 0;
    for (0..32) |ln_u| {
        const ln: u32 = @intCast(ln_u);
        const wb = xe.a9H5Walk(ln);
        const p0: u32 = 0x5A5A_A5A5;
        const p1: u32 = 0x96C3_3C69;
        const head: u32 = (p0 << @intCast(wb.bit)) | (p1 >> @intCast(wb.shift));
        const good_s7: u16 = @truncate(insertBits(extractBits(p1, wb.sh30, 2), head, 2, 14));
        const bad_s7: u16 = @truncate(insertBits(extractBits(p1, wb.shift, 2), head, 2, 14));
        if (good_s7 != bad_s7) shift_diffs += 1;
        const bad_peer: u32 = (ln + 1) & 31;
        if (xe.a9H5Walk(bad_peer).w0 != wb.w1) peer_diffs += 1;
        const li = xe.a9H5Lane(ln);
        const wa = xe.a9H5Walk(li);
        const raw_peer: u32 = (li + 1 + @as(u32, @intFromBool(wa.bit < 12))) & 31;
        if (xe.a9H5Walk(xe.a9H5Lane(raw_peer)).w0 != wa.w1) inv_diffs += 1;
    }
    try std.testing.expect(shift_diffs >= 16);
    try std.testing.expect(peer_diffs > 0);
    try std.testing.expect(inv_diffs > 0);
}

fn loadU32At(bytes: []const u8, off: usize, aligned4: bool) u32 {
    if (aligned4) return std.mem.readInt(u32, bytes[off..][0..4], .little);
    const lo: u32 = std.mem.readInt(u16, bytes[off..][0..2], .little);
    const hi: u32 = std.mem.readInt(u16, bytes[off + 2 ..][0..2], .little);
    return lo | (hi << 16);
}

fn simArmBRows(
    comptime R_JOB: usize,
    comptime T_TILES: usize,
    x_rows: []const [256]f16,
    trellis: []const u8,
    ks: usize,
    ns: usize,
    n: usize,
    aligned4: bool,
    use_w4: bool,
    out: [][64]f32,
) void {
    const blocks: usize = 256 / 16;
    const ntgs = n / (T_TILES * 16);
    for (0..ntgs) |tgx| {
        var red: [R_JOB][8][T_TILES * 16]f32 = @splat(@splat(@splat(0.0)));
        for (0..8) |sg| {
            const b0 = (blocks * sg) / 8;
            const b1 = (blocks * (sg + 1)) / 8;
            var acc: [R_JOB][T_TILES][32][8]f32 = @splat(@splat(@splat(@splat(0.0))));
            for (b0..b1) |bb| {
                for (0..T_TILES) |ti| {
                    const tile_off = (tgx * T_TILES + ti) * ns + bb * ks;
                    var p0_lanes: [32]u32 = undefined;
                    for (0..32) |ln| p0_lanes[ln] = loadU32At(trellis, tile_off + xe.a9H5Walk(@intCast(ln)).w0 * 4, aligned4);
                    for (0..32) |ln| {
                        const wk = xe.a9H5Walk(@intCast(ln));
                        const st: [8]u16 = if (use_w4) blk: {
                            const peer = (ln + 1 + @as(usize, @intFromBool(wk.bit < 12))) & 31;
                            break :blk shuffleStates8(p0_lanes[ln], p0_lanes[peer], wk.bit, wk.shift, wk.sh30);
                        } else blk: {
                            const p1 = loadU32At(trellis, tile_off + wk.w1 * 4, aligned4);
                            const c0 = (p0_lanes[ln] << @intCast(wk.bit)) | (p1 >> @intCast(wk.shift));
                            const c1 = p1 << @intCast(wk.bit);
                            break :blk .{
                                @truncate(c0 >> 16), @truncate(c0 >> 13), @truncate(c0 >> 11), @truncate(c0 >> 8),
                                @truncate(c0 >> 6),  @truncate(c0 >> 3),  @truncate(c0 >> 1),  @truncate((c0 << 2) | (c1 >> 30)),
                            };
                        };
                        var ws: [8]f32 = undefined;
                        for (0..8) |j| ws[j] = @floatCast(xe.a9H5Mcg(st[j]));
                        const xbase = bb * 16 + 2 * (ln & 3);
                        for (0..R_JOB) |r| {
                            const xs = [4]f32{
                                @floatCast(x_rows[r][xbase]),     @floatCast(x_rows[r][xbase + 1]),
                                @floatCast(x_rows[r][xbase + 8]), @floatCast(x_rows[r][xbase + 9]),
                            };
                            for (0..8) |j| acc[r][ti][ln][j] = @mulAdd(f32, xs[j & 3], ws[j], acc[r][ti][ln][j]);
                        }
                    }
                }
            }
            for (0..R_JOB) |r| for (0..T_TILES) |ti| {
                var s0: [32]f32 = undefined;
                var s1: [32]f32 = undefined;
                for (0..32) |ln| {
                    s0[ln] = (acc[r][ti][ln][0] + acc[r][ti][ln][1]) + (acc[r][ti][ln][2] + acc[r][ti][ln][3]);
                    s1[ln] = (acc[r][ti][ln][4] + acc[r][ti][ln][5]) + (acc[r][ti][ln][6] + acc[r][ti][ln][7]);
                }
                var g: usize = 0;
                while (g < 32) : (g += 4) {
                    const c = g >> 2;
                    red[r][sg][ti * 16 + c] = (s0[g] + s0[g + 1]) + (s0[g + 2] + s0[g + 3]);
                    red[r][sg][ti * 16 + c + 8] = (s1[g] + s1[g + 1]) + (s1[g + 2] + s1[g + 3]);
                }
            };
        }
        for (0..R_JOB) |r| for (0..T_TILES * 16) |c| {
            var s: f32 = 0.0;
            for (0..8) |w| s += red[r][w][c];
            out[r][tgx * T_TILES * 16 + c] = s;
        };
    }
}

test "EXL3 scratch caps Wave 4 Arm B r1..r4 bit-exact parity vs c38fcabd across K-major, N-major, aligned4 and nonfinite" {
    const a = std.testing.allocator;
    const K: usize = 256;
    const N: usize = 64;
    const R: usize = 5;
    const total = (K / 16) * (N / 16) * 80;
    var prng = std.Random.DefaultPrng.init(0xA4B0_7777);
    const rng = prng.random();
    const km = try a.alignedAlloc(u8, .fromByteUnits(2), total);
    defer a.free(km);
    rng.bytes(km);
    const nm_pad = try a.alloc(u8, total + 2);
    defer a.free(nm_pad);
    nm_pad[0] = 0xAA;
    nm_pad[1] = 0x55;
    const nm = nm_pad[2..];
    x3w.transposeTrellisNMajor(nm, km, K / 16, N / 16, 80);
    var x_rows: [R][K]f16 = undefined;
    for (0..R) |r| for (0..K) |k| {
        x_rows[r][k] = switch (r) {
            0 => @as(f16, 0.0),
            1 => if (k == 19) @as(f16, 64.0) else @floatCast((rng.float(f32) - 0.5) * 0.25),
            2 => if ((k & 1) == 0) @as(f16, 2.0) else @as(f16, -2.0),
            3 => if (k == 7) std.math.nan(f16) else if (k == 9) std.math.inf(f16) else @as(f16, 0.5),
            else => @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.5),
        };
    };
    const w_f16 = try a.alloc(f16, K * N);
    defer a.free(w_f16);
    x3.format.unpack(.{ .halves = 5 }, .mcg, std.mem.bytesAsSlice(i16, km), K / 16, N / 16, w_f16);
    var base_r1: [R][N]f32 = undefined;
    var w4_r1_km: [R][N]f32 = undefined;
    var w4_r1_nm: [R][N]f32 = undefined;
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..R) |r| {
        simArmBRows(1, 2, x_rows[r .. r + 1], km, (N / 16) * 80, 80, N, true, false, base_r1[r .. r + 1]);
        simArmBRows(1, 2, x_rows[r .. r + 1], km, (N / 16) * 80, 80, N, true, true, w4_r1_km[r .. r + 1]);
        simArmBRows(1, 2, x_rows[r .. r + 1], nm, 80, (K / 16) * 80, N, false, true, w4_r1_nm[r .. r + 1]);
        for (0..N) |col| {
            if (r == 3) {
                try std.testing.expect(std.math.isNan(base_r1[r][col]) and std.math.isNan(w4_r1_km[r][col]) and std.math.isNan(w4_r1_nm[r][col]));
                continue;
            }
            try std.testing.expectEqual(@as(u32, @bitCast(base_r1[r][col])), @as(u32, @bitCast(w4_r1_km[r][col])));
            try std.testing.expectEqual(@as(u32, @bitCast(base_r1[r][col])), @as(u32, @bitCast(w4_r1_nm[r][col])));
            var fp64: f64 = 0.0;
            for (0..K) |k| fp64 += @as(f64, @floatCast(x_rows[r][k])) * @as(f64, @floatCast(w_f16[k * N + col]));
            if (r == 0) try std.testing.expectEqual(@as(f32, 0.0), w4_r1_nm[r][col]);
            const d = @as(f64, w4_r1_nm[r][col]) - fp64;
            err_sq += d * d;
            ref_sq += fp64 * fp64;
        }
    }
    try std.testing.expect(@sqrt(err_sq / ref_sq) <= 1e-6);
    // Multi-row r2 (T=2), r3 (T=1), and r4 (T=1) kernels must match baseline r1 bit-for-bit on every row.
    const fin_rows = [4][K]f16{ x_rows[0], x_rows[1], x_rows[2], x_rows[4] };
    const fin_want = [4][N]f32{ base_r1[0], base_r1[1], base_r1[2], base_r1[4] };
    var out_r2: [2][N]f32 = undefined;
    var out_r3: [3][N]f32 = undefined;
    var out_r4: [4][N]f32 = undefined;
    simArmBRows(2, 2, fin_rows[0..2], nm, 80, (K / 16) * 80, N, false, true, &out_r2);
    simArmBRows(3, 1, fin_rows[0..3], nm, 80, (K / 16) * 80, N, false, true, &out_r3);
    simArmBRows(4, 1, fin_rows[0..4], nm, 80, (K / 16) * 80, N, false, true, &out_r4);
    for (0..2) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r2[r][c])));
    for (0..3) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r3[r][c])));
    for (0..4) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r4[r][c])));
}

fn simArmAMatmul(
    x_rows: []const [256]f16,
    trellis: []const u8,
    ks: usize,
    ns: usize,
    n: usize,
    is_dn: bool,
    out: [][128]f32,
) void {
    const blocks: usize = 256 / 16;
    const kw: usize = if (is_dn) 2 else 4;
    const tg_cols: usize = if (is_dn) 64 else 32;
    const ntgs = n / tg_cols;
    for (0..ntgs) |tgx| {
        var red: [4][8][32]f32 = @splat(@splat(@splat(0.0)));
        for (0..4) |sg| {
            const n_sg = if (is_dn) (sg >> 1) else 0;
            const k_sg = if (is_dn) (sg & 1) else sg;
            const nb = tgx * tg_cols + n_sg * 32;
            const b0 = (blocks * k_sg) / kw;
            const b1 = (blocks * (k_sg + 1)) / kw;
            for (b0..b1) |bb| {
                for (0..2) |ti| {
                    const tile_off = ((nb >> 4) + ti) * ns + bb * ks;
                    var p0_phys: [32]u32 = undefined;
                    for (0..32) |ln| {
                        const wk = xe.a9H5Walk(xe.a9H5Lane(@intCast(ln)));
                        p0_phys[ln] = loadU32At(trellis, tile_off + wk.w0 * 4, true);
                    }
                    var wmat: [16][16]f16 = undefined;
                    for (0..32) |ln| {
                        const li = xe.a9H5Lane(@intCast(ln));
                        const wk = xe.a9H5Walk(li);
                        const st = shuffleStates8(p0_phys[ln], p0_phys[wk.peer], wk.bit, wk.shift, wk.sh30);
                        const row = li >> 2;
                        const col = (li & 3) << 1;
                        wmat[row][col] = xe.a9H5Mcg(st[0]);
                        wmat[row][col + 1] = xe.a9H5Mcg(st[1]);
                        wmat[row][col + 8] = xe.a9H5Mcg(st[2]);
                        wmat[row][col + 9] = xe.a9H5Mcg(st[3]);
                        wmat[row + 8][col] = xe.a9H5Mcg(st[4]);
                        wmat[row + 8][col + 1] = xe.a9H5Mcg(st[5]);
                        wmat[row + 8][col + 8] = xe.a9H5Mcg(st[6]);
                        wmat[row + 8][col + 9] = xe.a9H5Mcg(st[7]);
                    }
                    for (0..x_rows.len) |r| for (0..16) |nc| {
                        var acc = red[sg][r][ti * 16 + nc];
                        for (0..16) |kr| acc += @as(f32, @floatCast(wmat[nc][kr])) * @as(f32, @floatCast(x_rows[r][bb * 16 + kr]));
                        red[sg][r][ti * 16 + nc] = acc;
                    };
                }
            }
        }
        for (0..x_rows.len) |r| {
            if (is_dn) {
                for (0..2) |nh| for (0..32) |c| {
                    out[r][tgx * 64 + nh * 32 + c] = red[nh * 2][r][c] + red[nh * 2 + 1][r][c];
                };
            } else {
                for (0..32) |c| {
                    out[r][tgx * 32 + c] = (red[0][r][c] + red[1][r][c]) + (red[2][r][c] + red[3][r][c]);
                }
            }
        }
    }
}

test "EXL3 scratch caps Wave 4 Arm A W2 N64xKW2 & W1/W3 N32xKW4: r1 == r2_8 bit-exact, K-major == N-major, FP64 parity" {
    const a = std.testing.allocator;
    const K: usize = 256;
    const N: usize = 128;
    const total = (K / 16) * (N / 16) * 80;
    var prng = std.Random.DefaultPrng.init(0xA945_4444);
    const rng = prng.random();
    const km = try a.alignedAlloc(u8, .fromByteUnits(2), total);
    defer a.free(km);
    rng.bytes(km);
    const nm = try a.alloc(u8, total);
    defer a.free(nm);
    x3w.transposeTrellisNMajor(nm, km, K / 16, N / 16, 80);
    var x_rows: [8][K]f16 = undefined;
    for (0..8) |r| for (0..K) |k| {
        x_rows[r][k] = if (r == 0) @as(f16, 0.0) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.25);
    };
    const w_f16 = try a.alloc(f16, K * N);
    defer a.free(w_f16);
    x3.format.unpack(.{ .halves = 5 }, .mcg, std.mem.bytesAsSlice(i16, km), K / 16, N / 16, w_f16);
    var base_gu: [8][N]f32 = undefined;
    simArmAMatmul(&x_rows, km, (N / 16) * 80, 80, N, false, &base_gu);
    for ([_]bool{ false, true }) |is_dn| {
        // Test 2, 3, 5, 7, and 8-row jobs (single 5-8-hit walk + W2 N64xKW2 reduction stride).
        for ([_]usize{ 2, 3, 5, 7, 8 }) |cnt| {
            var r28_km: [8][N]f32 = undefined;
            var r28_nm: [8][N]f32 = undefined;
            simArmAMatmul(x_rows[0..cnt], km, (N / 16) * 80, 80, N, is_dn, r28_km[0..cnt]);
            simArmAMatmul(x_rows[0..cnt], nm, 80, (K / 16) * 80, N, is_dn, r28_nm[0..cnt]);
            var err_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            var vs_base_sq: f64 = 0.0;
            for (0..cnt) |r| {
                var r1_nm: [1][N]f32 = undefined;
                simArmAMatmul(x_rows[r .. r + 1], nm, 80, (K / 16) * 80, N, is_dn, &r1_nm);
                for (0..N) |col| {
                    try std.testing.expectEqual(@as(u32, @bitCast(r28_km[r][col])), @as(u32, @bitCast(r28_nm[r][col])));
                    try std.testing.expectEqual(@as(u32, @bitCast(r1_nm[0][col])), @as(u32, @bitCast(r28_nm[r][col])));
                    if (!is_dn) try std.testing.expectEqual(@as(u32, @bitCast(base_gu[r][col])), @as(u32, @bitCast(r1_nm[0][col])));
                    var fp64: f64 = 0.0;
                    for (0..K) |k| fp64 += @as(f64, @floatCast(x_rows[r][k])) * @as(f64, @floatCast(w_f16[k * N + col]));
                    if (r == 0) try std.testing.expectEqual(@as(f32, 0.0), r1_nm[0][col]);
                    const d = @as(f64, r1_nm[0][col]) - fp64;
                    const db = @as(f64, r1_nm[0][col]) - @as(f64, base_gu[r][col]);
                    err_sq += d * d;
                    vs_base_sq += db * db;
                    ref_sq += fp64 * fp64;
                }
            }
            try std.testing.expect(@sqrt(err_sq / ref_sq) <= 1e-6);
            try std.testing.expect(@sqrt(vs_base_sq / ref_sq) <= 1e-6);
        }
    }
}

test "EXL3 scratch caps Wave 4 route presort row_order oracle, bad_flag propagation, and 12,800 -> 320 reduction" {
    // Independent insertion-sort reference across topk=1..8, duplicates, invalid picks, and rows=1,2,4,8,9,18.
    var prng = std.Random.DefaultPrng.init(0x5047_2026);
    const rng = prng.random();
    const row_counts = [_]u32{ 1, 2, 4, 8, 9, 18 };
    const topks = [_]u32{ 1, 2, 4, 6, 8 };
    for (topks) |topk| for (row_counts) |rows| {
        if (rows * topk > xe.a9_h5_max_slots) continue;
        var picks: [xe.a9_h5_max_slots]u32 = undefined;
        const slots = rows * topk;
        for (0..slots) |i| {
            picks[i] = if (i % 23 == 22) 384 else @intCast(rng.uintLessThan(u32, 16));
        }
        var plan: xe.A9H5Plan = undefined;
        xe.planA9H5(picks[0..slots], 384, 2304, 5120, &plan);
        xe.planA9H5RowOrders(picks[0..slots], 384, rows, topk, &plan);
        if (plan.ind_dn[0][1] > 0) try std.testing.expectEqual(@as(u32, 5120 / 64), plan.ind_dn[0][0]);
        if (plan.ind_dn[1][1] > 0) try std.testing.expectEqual(@as(u32, 5120 / 64), plan.ind_dn[1][0]);
        if (plan.ind_gu[0][1] > 0) try std.testing.expectEqual(@as(u32, 2304 / 32), plan.ind_gu[0][0]);
        if (plan.ind_gu[1][1] > 0) try std.testing.expectEqual(@as(u32, 2304 / 32), plan.ind_gu[1][0]);
        for (0..rows) |r| {
            const rp = picks[r * topk ..][0..topk];
            var ref_bad = false;
            var ord: [8]u32 = undefined;
            for (0..topk) |i| {
                if (rp[i] >= 384) ref_bad = true;
                ord[i] = @intCast(i);
            }
            if (!ref_bad) {
                for (1..topk) |i| {
                    const cur = ord[i];
                    var j = i;
                    while (j > 0 and rp[ord[j - 1]] > rp[cur]) {
                        ord[j] = ord[j - 1];
                        j -= 1;
                    }
                    ord[j] = cur;
                }
            }
            const got = plan.row_order[r];
            try std.testing.expectEqual(ref_bad, (got & xe.a9_h5_order_bad) != 0);
            if (!ref_bad) {
                for (0..topk) |rk| {
                    const slot = (got >> @intCast(3 * rk)) & 7;
                    try std.testing.expectEqual(ord[rk], slot);
                }
            }
        }
    };
    // Exact duplicate stability and invalid topk guards.
    const dup = [_]u32{ 40, 12, 40, 5, 12, 5 };
    const dup_packed = xe.packA9H5RowOrder(&dup, 384);
    try std.testing.expectEqual(@as(u32, 0), dup_packed & xe.a9_h5_order_bad);
    const want_dup = [_]u32{ 3, 5, 1, 4, 0, 2 };
    for (want_dup, 0..) |w, rk| try std.testing.expectEqual(w, (dup_packed >> @intCast(3 * rk)) & 7);
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{}, 384));
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }, 384));
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{ 1, 384, 2 }, 384));
    // Verify split Arm A source stays wired in kernel_sources with Wave 4 symbols intact.
    for ([_][]const u8{ "tf_a9h5_inv_lane", "tf_a9h5_pack_order", "row_order", "presort_rows", "tf_dsv41_a9_h5_moe_r1", "tf_dsv41_a9_h5_moe_r2_8", "tf_dsv41_a9_h5_combpost" }) |sym|
        try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.experts_exl3, sym) != null);
}

test "EXL3 scratch caps Wave 4 Apple9 h5 MCG default dispatch prefers scalar_h5 with disjoint scratch and no MMA fallback" {
    // Disjointness, 16-byte alignment, and 34.2 MiB budget across rows=1..18 (topk=6), rows=108 (topk=1), and W > 2*H.
    const shapes = [_]struct { rows: u32, h: u32, w: u32, topk: u32 }{
        .{ .rows = 1, .h = 5120, .w = 2304, .topk = 6 },
        .{ .rows = 2, .h = 5120, .w = 2304, .topk = 6 },
        .{ .rows = 4, .h = 5120, .w = 2304, .topk = 6 },
        .{ .rows = 8, .h = 5120, .w = 2304, .topk = 6 },
        .{ .rows = 18, .h = 5120, .w = 2304, .topk = 6 },
        .{ .rows = 108, .h = 128, .w = 128, .topk = 1 },
        .{ .rows = 4, .h = 256, .w = 1024, .topk = 4 },
    };
    for (shapes) |c| {
        const lay = try s_h5.scratchLayout(c.rows, c.h, c.w, c.topk);
        try std.testing.expect(lay.rot_bytes <= lay.gu_sums_off and lay.dn_rot_bytes <= lay.dn_sums_off);
        try std.testing.expect(lay.dn_rot_bytes <= lay.gu_sums_off);
        try std.testing.expect(lay.gu_sums_off + lay.gu_sums_bytes <= lay.rows_plan_off);
        try std.testing.expect(lay.dn_sums_off + lay.dn_sums_bytes <= lay.rows_plan_off);
        try std.testing.expect(lay.rows_plan_off <= lay.a9_plan_off);
        try std.testing.expect(lay.a9_plan_off + @sizeOf(xe.A9H5Plan) <= lay.total);
        try std.testing.expect(lay.gu_sums_off % 16 == 0 and lay.rows_plan_off % 16 == 0 and lay.a9_plan_off % 16 == 0);
        try std.testing.expect(lay.total <= 34_209_792);
        if (c.rows == 1) {
            const a9_lay = try experts_x3.a9H5ScratchLayout(1, c.h, c.w, c.topk);
            try std.testing.expectEqual(a9_lay.total, lay.total);
        }
    }
    try std.testing.expectError(error.BadExpertShape, s_h5.scratchLayout(0, 5120, 2304, 6));
    try std.testing.expectError(error.BadExpertShape, s_h5.scratchLayout(19, 5120, 2304, 6));
    try std.testing.expectError(error.BadExpertShape, s_h5.scratchLayout(1, 5120, 2304, 9));
    // Synthetic table checking default Apple9 h5 MCG gate: active on all valid decode shapes, refuses invalid inputs.
    const fake_buf = mtl.Buffer{ .id = @ptrFromInt(0x1000) };
    const other_buf = mtl.Buffer{ .id = @ptrFromInt(0x2000) };
    const t_ok: experts_x3.Tables = .{
        .gate = .{ .buf = fake_buf, .off = 0 },
        .up = .{ .buf = fake_buf, .off = 384 * @sizeOf(x3.ExpertDescriptor) },
        .down = .{ .buf = fake_buf, .off = 768 * @sizeOf(x3.ExpertDescriptor) },
        .count = 384,
        .no_mul1 = true,
        .h5_mcg = true,
    };
    const lay8 = try s_h5.scratchLayout(8, 5120, 2304, 6);
    for ([_]u32{ 1, 2, 4, 8, 18 }) |r| try std.testing.expect(s_h5.active(true, 0, t_ok, 5120, 2304, 6, r, 34_209_792, false));
    try std.testing.expect(!s_h5.active(false, 0, t_ok, 5120, 2304, 6, 8, 34_209_792, false));
    try std.testing.expect(!s_h5.active(true, 8, t_ok, 5120, 2304, 6, 8, 34_209_792, false));
    try std.testing.expect(!s_h5.active(true, 0, t_ok, 5120, 2304, 6, 8, 34_209_792, true));
    try std.testing.expect(!s_h5.active(true, 0, t_ok, 64, 2304, 6, 8, 34_209_792, false));
    try std.testing.expect(!s_h5.active(true, 0, t_ok, 5120, 64, 6, 8, 34_209_792, false));
    try std.testing.expect(!s_h5.active(true, 0, t_ok, 192, 2304, 6, 8, 34_209_792, false));
    try std.testing.expect(!s_h5.active(true, 0, t_ok, 5120, 2304, 6, 8, lay8.total - 1, false));
    var t_zero = t_ok;
    t_zero.count = 0;
    try std.testing.expect(!s_h5.active(true, 0, t_zero, 5120, 2304, 6, 8, 34_209_792, false));
    var t_mul1 = t_ok;
    t_mul1.h5_mcg = false;
    try std.testing.expect(!s_h5.active(true, 0, t_mul1, 5120, 2304, 6, 8, 34_209_792, false));
    var t_noncontig = t_ok;
    t_noncontig.up.off += 64;
    try std.testing.expect(!s_h5.active(true, 0, t_noncontig, 5120, 2304, 6, 8, 34_209_792, false));
    var t_other_buf = t_ok;
    t_other_buf.up.buf = other_buf;
    try std.testing.expect(!s_h5.active(true, 0, t_other_buf, 5120, 2304, 6, 8, 34_209_792, false));
    // Bound dispatch telemetry logs scalar kernels and startup banner never implies routed h5 MCG MoE MMA.
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_routed_h5mcg32, .dn = .fast_routed_h5mcg32 }, diag.boundScalarH5(1));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_rows, .dn = .fast_moe_rows }, diag.boundScalarH5(2));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_rows, .dn = .fast_moe_rows }, diag.boundScalarH5(8));
    try std.testing.expectEqualStrings("tf_exl3_fast_routed_h5mcg32(direct)", diag.boundScalarH5(1).gu.label());
    try std.testing.expectEqualStrings("tf_exl3_fast_moe_rows_r1..r4(indirect)", diag.boundScalarH5(8).gu.label());
    try std.testing.expect(std.mem.indexOf(u8, x3_lane.apple9_fast_banner, "h5 MCG MoE MMA") == null);
    try std.testing.expect(std.mem.indexOf(u8, x3_lane.apple9_fast_banner, "MoE MMA") == null);
    try std.testing.expect(std.mem.indexOf(u8, x3_lane.apple9_fast_banner, "dense register MMA") != null);
    try std.testing.expect(std.mem.indexOf(u8, x3_lane.apple9_fast_banner, "loaded") != null);
    try std.testing.expect(std.mem.indexOf(u8, x3_lane.apple9_fast_banner, "routed dispatch logged per table") != null);
    // Verify rotate_gu presort_rows=1 covers up to 108 rows in 128 threads and handles truncated slots cleanly.
    var p108: [xe.a9_h5_max_slots]u32 = undefined;
    for (0..108) |i| p108[i] = if (i == 107) 384 else @intCast((i * 37) % 384);
    var plan108: xe.A9H5Plan = undefined;
    xe.planA9H5RowOrders(&p108, 384, 108, 1, &plan108);
    for (0..107) |r| try std.testing.expectEqual(@as(u32, 0), plan108.row_order[r]);
    try std.testing.expectEqual(xe.a9_h5_order_bad, plan108.row_order[107]);
    xe.planA9H5RowOrders(p108[0..5], 384, 1, 6, &plan108);
    try std.testing.expectEqual(xe.a9_h5_order_bad, plan108.row_order[0]);
}
