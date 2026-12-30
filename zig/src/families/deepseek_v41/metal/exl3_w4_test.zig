//! CPU oracles for Apple9 h5 MCG MoE: K-major Arm B-mcg r1..r4, 128T hoisted swiglu, Arm A, presort, and dispatch.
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

test "EXL3 scratch caps Wave 4 Arm A neighbor-shuffle + extract_bits bit-exact across 294,912 states" {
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
        try std.testing.expectEqual(wk.w1, xe.a9H5Walk(xe.a9H5Lane(wk.peer)).w0);
    }
    var prng = std.Random.DefaultPrng.init(0xD541_0004);
    const rng = prng.random();
    var ring: [80]u8 = undefined;
    var checked: usize = 0;
    for (0..640 + 512) |case_i| {
        if (case_i < 640) {
            @memset(&ring, 0);
            const word = case_i >> 5;
            const bit_in_word: u5 = @intCast(31 - (case_i & 31));
            std.mem.writeInt(u32, ring[word * 4 ..][0..4], @as(u32, 1) << bit_in_word, .little);
        } else {
            rng.bytes(&ring);
        }
        var p0_a: [32]u32 = undefined;
        for (0..32) |ln| {
            const wa = xe.a9H5Walk(xe.a9H5Lane(@intCast(ln)));
            p0_a[ln] = std.mem.readInt(u32, ring[wa.w0 * 4 ..][0..4], .little);
        }
        for (0..32) |ln_u| {
            const li = xe.a9H5Lane(@intCast(ln_u));
            const wa = xe.a9H5Walk(li);
            const st_a = shuffleStates8(p0_a[ln_u], p0_a[wa.peer], wa.bit, wa.shift, wa.sh30);
            for (0..8) |j| {
                try std.testing.expectEqual(refRingState(&ring, li, @intCast(j)), st_a[j]);
                checked += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 294_912), checked);
    // Planted negative controls: wrong sh30 shift or missing Arm A inv_lane must diverge.
    var shift_diffs: usize = 0;
    var inv_diffs: usize = 0;
    for (0..32) |ln_u| {
        const li = xe.a9H5Lane(@intCast(ln_u));
        const wa = xe.a9H5Walk(li);
        const p0: u32 = 0x5A5A_A5A5;
        const p1: u32 = 0x96C3_3C69;
        const head: u32 = (p0 << @intCast(wa.bit)) | (p1 >> @intCast(wa.shift));
        if (insertBits(extractBits(p1, wa.sh30, 2), head, 2, 14) != insertBits(extractBits(p1, wa.shift, 2), head, 2, 14))
            shift_diffs += 1;
        const raw_peer: u32 = (li + 1 + @as(u32, @intFromBool(wa.bit < 12))) & 31;
        if (xe.a9H5Walk(xe.a9H5Lane(raw_peer)).w0 != wa.w1) inv_diffs += 1;
    }
    try std.testing.expect(shift_diffs >= 16 and inv_diffs > 0);
}

fn loadU32At(bytes: []const u8, off: usize, aligned4: bool) u32 {
    if (aligned4) return std.mem.readInt(u32, bytes[off..][0..4], .little);
    const lo: u32 = std.mem.readInt(u16, bytes[off..][0..2], .little);
    const hi: u32 = std.mem.readInt(u16, bytes[off + 2 ..][0..2], .little);
    return lo | (hi << 16);
}

fn simArmBKMajorRows(
    comptime R_JOB: usize,
    comptime T_TILES: usize,
    x_rows: []const [256]f16,
    trellis: []const u8,
    ks: usize,
    ns: usize,
    n: usize,
    aligned4: bool,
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
                    for (0..32) |ln| {
                        const wk = xe.a9H5Walk(@intCast(ln));
                        const p0 = loadU32At(trellis, tile_off + wk.w0 * 4, aligned4);
                        const p1 = loadU32At(trellis, tile_off + wk.w1 * 4, aligned4);
                        const c0 = (p0 << @intCast(wk.bit)) | (p1 >> @intCast(wk.shift));
                        const c1 = p1 << @intCast(wk.bit);
                        const st = [8]u16{
                            @truncate(c0 >> 16), @truncate(c0 >> 13), @truncate(c0 >> 11), @truncate(c0 >> 8),
                            @truncate(c0 >> 6),  @truncate(c0 >> 3),  @truncate(c0 >> 1),  @truncate((c0 << 2) | (c1 >> 30)),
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

test "EXL3 scratch caps Wave 4.1 K-major Arm B-mcg r1..r4 bit-exact parity, restored loop, and 128T hoisted swiglu" {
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
    const unal_pad = try a.alloc(u8, total + 2);
    defer a.free(unal_pad);
    @memcpy(unal_pad[2..], km);
    const km_unal = unal_pad[2..];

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
    const ks = (N / 16) * 80;
    const ns: usize = 80;
    var r1_al4: [R][N]f32 = undefined;
    var r1_al2: [R][N]f32 = undefined;
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..R) |r| {
        simArmBKMajorRows(1, 2, x_rows[r .. r + 1], km, ks, ns, N, true, r1_al4[r .. r + 1]);
        simArmBKMajorRows(1, 2, x_rows[r .. r + 1], km_unal, ks, ns, N, false, r1_al2[r .. r + 1]);
        for (0..N) |col| {
            if (r == 3) {
                try std.testing.expect(std.math.isNan(r1_al4[r][col]) and std.math.isNan(r1_al2[r][col]));
                continue;
            }
            try std.testing.expectEqual(@as(u32, @bitCast(r1_al4[r][col])), @as(u32, @bitCast(r1_al2[r][col])));
            var fp64: f64 = 0.0;
            for (0..K) |k| fp64 += @as(f64, @floatCast(x_rows[r][k])) * @as(f64, @floatCast(w_f16[k * N + col]));
            if (r == 0) try std.testing.expectEqual(@as(f32, 0.0), r1_al4[r][col]);
            const d = @as(f64, r1_al4[r][col]) - fp64;
            err_sq += d * d;
            ref_sq += fp64 * fp64;
        }
    }
    try std.testing.expect(@sqrt(err_sq / ref_sq) <= 1e-6);
    // Multi-row r2 (T=2), r3 (T=1), and r4 (T=1) kernels must match r1 bit-for-bit on every row.
    const fin_rows = [4][K]f16{ x_rows[0], x_rows[1], x_rows[2], x_rows[4] };
    const fin_want = [4][N]f32{ r1_al4[0], r1_al4[1], r1_al4[2], r1_al4[4] };
    var out_r2: [2][N]f32 = undefined;
    var out_r3: [3][N]f32 = undefined;
    var out_r4: [4][N]f32 = undefined;
    simArmBKMajorRows(2, 2, fin_rows[0..2], km, ks, ns, N, true, &out_r2);
    simArmBKMajorRows(3, 1, fin_rows[0..3], km, ks, ns, N, true, &out_r3);
    simArmBKMajorRows(4, 1, fin_rows[0..4], km, ks, ns, N, true, &out_r4);
    for (0..2) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r2[r][c])));
    for (0..3) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r3[r][c])));
    for (0..4) |r| for (0..N) |c| try std.testing.expectEqual(@as(u32, @bitCast(fin_want[r][c])), @as(u32, @bitCast(out_r4[r][c])));

    // Verify weights_exl3.matrix keeps default K-major strides (zero load-time N-major transpose).
    const arena_buf: mtl.Buffer = .{ .id = @ptrFromInt(0x1000) };
    const pl: x3w.Placed = .{ .trellis = .{ .off = 0 }, .su = .{ .off = 0 }, .sv = .{ .off = 0 }, .marker = null, .book = .mcg, .k = 5120, .n = 2304, .halves = 5, .signs = false };
    const mat = x3w.matrix(pl, arena_buf);
    try mat.validate();
    try std.testing.expectEqual(@as(usize, (2304 / 16) * 80), try mat.kStride());
    try std.testing.expectEqual(@as(usize, 80), mat.nStride());

    // Verify exl3_fast_moe_rows.metal uses K-major Arm B-mcg loops without neighbor-shuffle helpers.
    const fast_src = sources.core_exl3_fast;
    for ([_][]const u8{ "tf_exl3_fast_rows_loop", "tf_exl3_fast_routed_loop32<5, 1u, true>", "TF_ROWS_BLOCK TF_ROWS_BLOCK TF_ROWS_BLOCK TF_ROWS_BLOCK", "tf_exl3_fast_moe_rows_plan" }) |need|
        try std.testing.expect(std.mem.indexOf(u8, fast_src, need) != null);
    for ([_][]const u8{ "tf_rows_decode8", "tf_rows_walk_h5", "tf_rows_loop_r1", "simd_shuffle(p0, w.peer)" }) |banned|
        try std.testing.expect(std.mem.indexOf(u8, fast_src, banned) == null);

    // Verify tf_dsv41_a9_h5_swiglu_prerotate runs 128T (4 SGs/TG), hoists descriptors once, and reads picks directly.
    try std.testing.expectEqual(xe.SwigluGrid{ .grid_x = 5, .grid_y = 6, .threads = 128 }, xe.swigluPreRotateGrid(2304, 6));
    try std.testing.expectEqual(xe.SwigluGrid{ .grid_x = 5, .grid_y = 48, .threads = 128 }, xe.swigluPreRotateGrid(2304, 48));
    try std.testing.expectEqual(xe.SwigluGrid{ .grid_x = 1, .grid_y = 6, .threads = 128 }, xe.swigluPreRotateGrid(512, 6));
    try std.testing.expectEqual(xe.SwigluGrid{ .grid_x = 2, .grid_y = 6, .threads = 128 }, xe.swigluPreRotateGrid(640, 6));
    try std.testing.expectEqual(xe.SwigluGrid{ .grid_x = 4, .grid_y = 12, .threads = 128 }, xe.swigluPreRotateGrid(2048, 12));
    const a9_src = sources.dsv41.experts_exl3;
    const sw_start = std.mem.indexOf(u8, a9_src, "[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_a9_h5_swiglu_prerotate(") orelse return error.MissingSwigluKernel;
    const sw_end = std.mem.indexOfPos(u8, a9_src, sw_start, "void tf_dsv41_a9_h5_combpost(") orelse return error.MissingCombpostKernel;
    const sw_body = a9_src[sw_start..sw_end];
    for ([_][]const u8{ "const device ushort* g_sv = gd->sv;", "const device ushort* u_sv = ud->sv;", "const device ushort* d_su = dd->su;", "picks[row]", "(tg.x * 4u + sg) * 128u", "g_sv, g_bias, g_signs, g_has_bias, u_sv, u_bias, u_signs, u_has_bias, d_su, d_signs" }) |need|
        try std.testing.expect(std.mem.indexOf(u8, sw_body, need) != null);
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, sw_body, "tptg"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, sw_body, "gateup_routes"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sw_body, "gd->sv;"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sw_body, "ud->sv;"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sw_body, "dd->su;"));
    const had_pos = std.mem.indexOf(u8, sw_body, "tf_a9h5_hadamard(") orelse return error.MissingHadamard;
    for ([_][]const u8{ "gd->", "ud->", "dd->" }) |ptr_deref|
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, sw_body[had_pos..], ptr_deref));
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

test "EXL3 scratch caps Wave 4 Arm A W2 N64xKW2 & W1/W3 N32xKW4 K-major: r1 == r2_8 bit-exact and FP64 parity" {
    const a = std.testing.allocator;
    const K: usize = 256;
    const N: usize = 128;
    const total = (K / 16) * (N / 16) * 80;
    var prng = std.Random.DefaultPrng.init(0xA945_4444);
    const rng = prng.random();
    const km = try a.alignedAlloc(u8, .fromByteUnits(2), total);
    defer a.free(km);
    rng.bytes(km);
    var x_rows: [8][K]f16 = undefined;
    for (0..8) |r| for (0..K) |k| {
        x_rows[r][k] = if (r == 0) @as(f16, 0.0) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.25);
    };
    const w_f16 = try a.alloc(f16, K * N);
    defer a.free(w_f16);
    x3.format.unpack(.{ .halves = 5 }, .mcg, std.mem.bytesAsSlice(i16, km), K / 16, N / 16, w_f16);
    const ks = (N / 16) * 80;
    const ns: usize = 80;
    var base_gu: [8][N]f32 = undefined;
    simArmAMatmul(&x_rows, km, ks, ns, N, false, &base_gu);
    for ([_]bool{ false, true }) |is_dn| {
        for ([_]usize{ 2, 3, 5, 7, 8 }) |cnt| {
            var r28_km: [8][N]f32 = undefined;
            simArmAMatmul(x_rows[0..cnt], km, ks, ns, N, is_dn, r28_km[0..cnt]);
            var err_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            var vs_base_sq: f64 = 0.0;
            for (0..cnt) |r| {
                var r1_km: [1][N]f32 = undefined;
                simArmAMatmul(x_rows[r .. r + 1], km, ks, ns, N, is_dn, &r1_km);
                for (0..N) |col| {
                    try std.testing.expectEqual(@as(u32, @bitCast(r1_km[0][col])), @as(u32, @bitCast(r28_km[r][col])));
                    if (!is_dn) try std.testing.expectEqual(@as(u32, @bitCast(base_gu[r][col])), @as(u32, @bitCast(r1_km[0][col])));
                    var fp64: f64 = 0.0;
                    for (0..K) |k| fp64 += @as(f64, @floatCast(x_rows[r][k])) * @as(f64, @floatCast(w_f16[k * N + col]));
                    if (r == 0) try std.testing.expectEqual(@as(f32, 0.0), r1_km[0][col]);
                    const d = @as(f64, r1_km[0][col]) - fp64;
                    const db = @as(f64, r1_km[0][col]) - @as(f64, base_gu[r][col]);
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

test "EXL3 scratch caps Wave 4 route presort row_order oracle, bad_flag propagation, and combpost wiring" {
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
                for (0..topk) |rk| try std.testing.expectEqual(ord[rk], (got >> @intCast(3 * rk)) & 7);
            }
        }
    };
    const dup = [_]u32{ 40, 12, 40, 5, 12, 5 };
    const dup_packed = xe.packA9H5RowOrder(&dup, 384);
    try std.testing.expectEqual(@as(u32, 0), dup_packed & xe.a9_h5_order_bad);
    const want_dup = [_]u32{ 3, 5, 1, 4, 0, 2 };
    for (want_dup, 0..) |w, rk| try std.testing.expectEqual(w, (dup_packed >> @intCast(3 * rk)) & 7);
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{}, 384));
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }, 384));
    try std.testing.expectEqual(xe.a9_h5_order_bad, xe.packA9H5RowOrder(&.{ 1, 384, 2 }, 384));
    for ([_][]const u8{ "tf_a9h5_inv_lane", "tf_a9h5_pack_order", "row_order", "presort_rows", "tf_dsv41_a9_h5_moe_r1", "tf_dsv41_a9_h5_moe_r2_8", "tf_dsv41_a9_h5_combpost" }) |sym|
        try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.experts_exl3, sym) != null);
}

test "EXL3 scratch caps Wave 4 Apple9 h5 MCG default dispatch prefers scalar_h5 with disjoint scratch and no MMA fallback" {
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
    var p108: [xe.a9_h5_max_slots]u32 = undefined;
    for (0..108) |i| p108[i] = if (i == 107) 384 else @intCast((i * 37) % 384);
    var plan108: xe.A9H5Plan = undefined;
    xe.planA9H5RowOrders(&p108, 384, 108, 1, &plan108);
    for (0..107) |r| try std.testing.expectEqual(@as(u32, 0), plan108.row_order[r]);
    try std.testing.expectEqual(xe.a9_h5_order_bad, plan108.row_order[107]);
    xe.planA9H5RowOrders(p108[0..5], 384, 1, 6, &plan108);
    try std.testing.expectEqual(xe.a9_h5_order_bad, plan108.row_order[0]);
}
