//! Pure-CPU unit tests for DSpine2 union_l32_l36 hash kernel and 2-pass 16-bit BF16 radix top16_select.

const std = @import("std");
const Allocator = std.mem.Allocator;

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const round = u +% (0x7FFF +% ((u >> 16) & 1));
    return @intCast(round >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bf16IsNan(b: u16) bool {
    return (b & 0x7FFF) > 0x7F80;
}

fn bf16Key(bits: u16) u16 {
    const b: u16 = if (bits == 0x8000) 0 else bits;
    return if ((b & 0x8000) != 0) ~b else (b ^ 0x8000);
}

fn simUnionHash(row36: []const i32, row32: []const i32, out: []i32) void {
    const base_k = row36.len;
    const aux_k = row32.len;
    const out_k = out.len;
    const copy_base = @min(base_k, out_k);
    @memcpy(out[0..copy_base], row36[0..copy_base]);
    if (out_k <= base_k) return;

    var htab: [1024]u32 = @splat(0xFFFF_FFFF);
    const check_base = @min(base_k, 512);
    const check_aux = @min(aux_k, 512);
    for (row36[0..check_base]) |v| {
        if (v < 0) continue;
        const uv: u32 = @intCast(v);
        var slot: usize = @intCast((uv *% 2654435761) >> 22);
        var probe: usize = 0;
        while (probe < 1024) : (probe += 1) {
            if (htab[slot] == 0xFFFF_FFFF) {
                htab[slot] = uv;
                break;
            }
            if (htab[slot] == uv) break;
            slot = (slot + 1) & 1023;
        }
    }
    var novel: [512]u8 = @splat(0);
    for (0..check_aux) |i| {
        const c = row32[i];
        var is_nov: u8 = if (c >= 0) 1 else 0;
        if (is_nov != 0) {
            const uc: u32 = @intCast(c);
            var slot: usize = @intCast((uc *% 2654435761) >> 22);
            var probe: usize = 0;
            while (probe < 1024) : (probe += 1) {
                const cur = htab[slot];
                if (cur == uc) {
                    is_nov = 0;
                    break;
                }
                if (cur == 0xFFFF_FFFF) break;
                slot = (slot + 1) & 1023;
            }
        }
        novel[i] = is_nov;
    }
    var pos: usize = base_k;
    for (0..check_aux) |i| {
        if (novel[i] != 0) {
            if (pos < out_k) out[pos] = row32[i];
            pos += 1;
        }
    }
    const written = @min(pos, out_k);
    @memset(out[written..out_k], -1);
}

fn refUnionBrute(row36: []const i32, row32: []const i32, out: []i32) void {
    const base_k = row36.len;
    const out_k = out.len;
    const copy_base = @min(base_k, out_k);
    @memcpy(out[0..copy_base], row36[0..copy_base]);
    if (out_k <= base_k) return;
    const check_base = @min(base_k, 512);
    const check_aux = @min(row32.len, 512);
    var pos: usize = base_k;
    for (0..check_aux) |i| {
        const c = row32[i];
        if (c < 0) continue;
        var found = false;
        for (row36[0..check_base]) |v| {
            if (v == c) {
                found = true;
                break;
            }
        }
        if (!found and pos < out_k) {
            out[pos] = c;
            pos += 1;
        }
    }
    while (pos < out_k) : (pos += 1) out[pos] = -1;
}

test "dspine2: union_l32_l36 hash-table kernel matches brute-force reference on random, collision, duplicate, and boundary cases" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x5EED_D521);
    const rng = prng.random();

    var r36: [512]i32 = undefined;
    var r32: [512]i32 = undefined;
    var got: [768]i32 = undefined;
    var exp: [768]i32 = undefined;

    for (0..16) |_| {
        for (&r36) |*v| v.* = if (rng.int(u8) < 20) -1 else @intCast(rng.intRangeLessThan(u32, 0, 2000));
        for (&r32) |*v| v.* = if (rng.int(u8) < 20) -1 else @intCast(rng.intRangeLessThan(u32, 0, 2000));
        simUnionHash(&r36, &r32, &got);
        refUnionBrute(&r36, &r32, &exp);
        try t.expectEqualSlices(i32, &exp, &got);
    }

    var col_keys: [512]i32 = undefined;
    var found_col: usize = 0;
    var cand: u32 = 0;
    while (found_col < 512) : (cand += 1) {
        if (((cand *% 2654435761) >> 22) == 42) {
            col_keys[found_col] = @intCast(cand);
            found_col += 1;
        }
    }
    @memcpy(&r36, &col_keys);
    for (0..512) |i| r32[i] = if (i % 3 == 0) col_keys[i] else col_keys[i] + 1;
    simUnionHash(&r36, &r32, &got);
    refUnionBrute(&r36, &r32, &exp);
    try t.expectEqualSlices(i32, &exp, &got);

    @memset(&r32, -1);
    simUnionHash(&r36, &r32, &got);
    refUnionBrute(&r36, &r32, &exp);
    try t.expectEqualSlices(i32, &exp, &got);
    for (got[512..]) |v| try t.expectEqual(@as(i32, -1), v);

    var small_got: [256]i32 = undefined;
    var small_exp: [256]i32 = undefined;
    simUnionHash(&r36, &r32, &small_got);
    refUnionBrute(&r36, &r32, &small_exp);
    try t.expectEqualSlices(i32, &small_exp, &small_got);
}

fn simTop16Radix(row: []const u16, top_m_in: usize, beta: f32, out_idx: *[16]u32, out_prob: *[16]f32) void {
    const top_m = @min(top_m_in, 16);
    var hist: [256]u32 = @splat(0);
    var total_valid: u32 = 0;
    for (row) |b| {
        if (!bf16IsNan(b)) {
            total_valid += 1;
            hist[bf16Key(b) >> 8] += 1;
        }
    }
    const want_valid: usize = @min(top_m, total_valid);
    var need: u32 = @intCast(want_valid);
    var hi_thresh: u32 = 0;
    if (need > 0) {
        var b: i32 = 255;
        while (b >= 0) : (b -= 1) {
            const cnt = hist[@intCast(b)];
            if (cnt >= need) {
                hi_thresh = @intCast(b);
                break;
            }
            need -= cnt;
        }
    }
    const rem_hi = need;
    var lo_hist: [256]u32 = @splat(0);
    var g_idxs: [16]u32 = @splat(0xFFFF_FFFF);
    var g_keys: [16]u16 = @splat(0);
    var g_vals: [16]f32 = @splat(-std.math.inf(f32));
    var gt_cnt: usize = 0;

    if (want_valid > 0) {
        for (row) |b| {
            if (bf16IsNan(b)) continue;
            const k = bf16Key(b);
            if ((k >> 8) == hi_thresh) lo_hist[k & 0xFF] += 1;
        }
        var lo_chosen: u32 = 0;
        var need_lo = rem_hi;
        var b: i32 = 255;
        while (b >= 0) : (b -= 1) {
            const cnt = lo_hist[@intCast(b)];
            if (cnt >= need_lo) {
                lo_chosen = @intCast(b);
                break;
            }
            need_lo -= cnt;
        }
        const thresh16: u16 = @intCast((hi_thresh << 8) | lo_chosen);
        const rem_eq: usize = need_lo;
        for (row, 0..) |b16, col| {
            if (bf16IsNan(b16)) continue;
            const k = bf16Key(b16);
            if (k > thresh16) {
                if (gt_cnt < want_valid) {
                    g_idxs[gt_cnt] = @intCast(col);
                    g_keys[gt_cnt] = k;
                    g_vals[gt_cnt] = f32FromBf16(b16);
                }
                gt_cnt += 1;
            }
        }
        var eq_taken: usize = 0;
        for (row, 0..) |b16, col| {
            if (eq_taken >= rem_eq) break;
            if (bf16IsNan(b16)) continue;
            if (bf16Key(b16) == thresh16) {
                if (gt_cnt < want_valid) {
                    g_idxs[gt_cnt] = @intCast(col);
                    g_keys[gt_cnt] = thresh16;
                    g_vals[gt_cnt] = f32FromBf16(b16);
                }
                gt_cnt += 1;
                eq_taken += 1;
            }
        }
        for (1..want_valid) |i| {
            const ki = g_keys[i];
            const ii = g_idxs[i];
            const vi = g_vals[i];
            var j = i;
            while (j > 0 and (ki > g_keys[j - 1] or (ki == g_keys[j - 1] and ii < g_idxs[j - 1]))) : (j -= 1) {
                g_keys[j] = g_keys[j - 1];
                g_idxs[j] = g_idxs[j - 1];
                g_vals[j] = g_vals[j - 1];
            }
            g_keys[j] = ki;
            g_idxs[j] = ii;
            g_vals[j] = vi;
        }
    }
    var max_b: f32 = -std.math.inf(f32);
    for (0..want_valid) |k| max_b = @max(max_b, g_vals[k] * beta);
    var sum_e: f32 = 0.0;
    var ex: [16]f32 = @splat(0.0);
    for (0..want_valid) |k| {
        ex[k] = @exp(g_vals[k] * beta - max_b);
        sum_e += ex[k];
    }
    const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
    for (0..16) |k| {
        if (k < want_valid) {
            out_idx[k] = g_idxs[k];
            out_prob[k] = f32FromBf16(bf16FromF32(ex[k] * inv));
        } else {
            out_idx[k] = 0xFFFF_FFFF;
            out_prob[k] = 0.0;
        }
    }
}

fn refTop16Exact(a: Allocator, row: []const u16, top_m_in: usize, beta: f32, out_idx: *[16]u32, out_prob: *[16]f32) !void {
    const top_m = @min(top_m_in, 16);
    const Pair = struct { v: f32, idx: u32 };
    var list = std.ArrayList(Pair).empty;
    defer list.deinit(a);
    for (row, 0..) |b, col| {
        if (bf16IsNan(b)) continue;
        try list.append(a, .{ .v = f32FromBf16(b), .idx = @intCast(col) });
    }
    std.mem.sort(Pair, list.items, {}, struct {
        fn less(_: void, lhs: Pair, rhs: Pair) bool {
            if (lhs.v != rhs.v) return lhs.v > rhs.v;
            return lhs.idx < rhs.idx;
        }
    }.less);
    const want = @min(top_m, list.items.len);
    var max_b: f32 = -std.math.inf(f32);
    for (0..want) |k| max_b = @max(max_b, list.items[k].v * beta);
    var sum_e: f32 = 0.0;
    var ex: [16]f32 = @splat(0.0);
    for (0..want) |k| {
        ex[k] = @exp(list.items[k].v * beta - max_b);
        sum_e += ex[k];
    }
    const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
    for (0..16) |k| {
        if (k < want) {
            out_idx[k] = list.items[k].idx;
            out_prob[k] = f32FromBf16(bf16FromF32(ex[k] * inv));
        } else {
            out_idx[k] = 0xFFFF_FFFF;
            out_prob[k] = 0.0;
        }
    }
}

test "dspine2: top16_select 2-pass 16-bit BF16 radix matches exact sort on random, ties, -0/+0, NaN, and short rows" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7016_B007);
    const rng = prng.random();
    const beta: f32 = 4.25;

    var got_i: [16]u32 = undefined;
    var got_p: [16]f32 = undefined;
    var exp_i: [16]u32 = undefined;
    var exp_p: [16]f32 = undefined;

    const row = try a.alloc(u16, 8192);
    defer a.free(row);
    for (0..4) |_| {
        for (row) |*b| {
            if (rng.int(u8) == 0) {
                b.* = 0x7FC0;
            } else {
                const f: f32 = (rng.float(f32) - 0.5) * 20.0;
                b.* = bf16FromF32(f);
            }
        }
        simTop16Radix(row, 16, beta, &got_i, &got_p);
        try refTop16Exact(a, row, 16, beta, &exp_i, &exp_p);
        try t.expectEqualSlices(u32, &exp_i, &got_i);
        try t.expectEqualSlices(f32, &exp_p, &got_p);
    }

    @memset(row, bf16FromF32(-5.0));
    row[100] = 0x8000;
    row[50] = 0x0000;
    row[200] = 0x8000;
    row[25] = 0x8000;
    simTop16Radix(row, 16, beta, &got_i, &got_p);
    try refTop16Exact(a, row, 16, beta, &exp_i, &exp_p);
    try t.expectEqualSlices(u32, &exp_i, &got_i);
    try t.expectEqual(@as(u32, 25), got_i[0]);
    try t.expectEqual(@as(u32, 50), got_i[1]);
    try t.expectEqual(@as(u32, 100), got_i[2]);
    try t.expectEqual(@as(u32, 200), got_i[3]);

    var odd = [_]u16{ 0x7FC0, bf16FromF32(1.5), 0x7FFF, bf16FromF32(-2.0), bf16FromF32(3.0), 0xFFFF, bf16FromF32(3.0) };
    simTop16Radix(&odd, 16, beta, &got_i, &got_p);
    try refTop16Exact(a, &odd, 16, beta, &exp_i, &exp_p);
    try t.expectEqualSlices(u32, &exp_i, &got_i);
    try t.expectEqualSlices(f32, &exp_p, &got_p);
    try t.expectEqual(@as(u32, 0xFFFF_FFFF), got_i[4]);
    try t.expectEqual(@as(f32, 0.0), got_p[4]);

    var emb_core: [7 * 4]u16 = undefined;
    for (&emb_core, 0..) |*v, idx| v.* = bf16FromF32(@as(f32, @floatFromInt(idx + 1)) * 0.25);
    for (0..4) |d| {
        var acc: f32 = 0.0;
        for (0..16) |k| {
            if (got_i[k] < odd.len) acc += got_p[k] * f32FromBf16(emb_core[got_i[k] * 4 + d]);
        }
        try t.expect(std.math.isFinite(acc));
    }

    var all_nan = [_]u16{ 0x7FC0, 0x7FFF, 0xFFC0, 0xFFFF };
    simTop16Radix(&all_nan, 16, beta, &got_i, &got_p);
    for (0..16) |k| {
        try t.expectEqual(@as(u32, 0xFFFF_FFFF), got_i[k]);
        try t.expectEqual(@as(f32, 0.0), got_p[k]);
    }
}
