//! Permuted-arrival regression tests for DSpine2 `pass1_topk` deterministic lowest-ID ties and TGSM/device paths.

const std = @import("std");
const Allocator = std.mem.Allocator;

fn f32Key(x: f32) u32 {
    if (std.math.isNan(x)) return 0;
    const raw: u32 = @bitCast(x);
    const b: u32 = if (raw == 0x8000_0000) 0 else raw;
    return if ((b & 0x8000_0000) != 0) ~b else (b ^ 0x8000_0000);
}

const ArrivalOrder = enum { forward, reverse, shuffled };

fn fillThreadOrder(order: *[1024]usize, mode: ArrivalOrder, seed: u64) void {
    for (0..1024) |i| order[i] = i;
    switch (mode) {
        .forward => {},
        .reverse => std.mem.reverse(usize, order),
        .shuffled => {
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().shuffle(usize, order);
        },
    }
}

const TopkResult = struct {
    in_tgsm: bool,
    used_tgsm_out: bool,
    n_cands: usize,
    eq_total: usize,
};

/// Exact thread-scheduled model of `tf_dsv41_dspine2_pass1_topk` (including TGSM shortlist/swap vs device path).
fn simPass1TopkScheduled(
    a: Allocator,
    row: []const f32,
    k_in: usize,
    mode: ArrivalOrder,
    seed: u64,
    legacy_atomic_tie: bool,
    out_ids: []u32,
    out_vals: []f32,
) !TopkResult {
    const V = row.len;
    const K = @min(k_in, V);
    const kCandCap: usize = 2816;
    var t_order: [1024]usize = undefined;
    fillThreadOrder(&t_order, mode, seed);

    var lb: u32 = 0;
    if (K <= 1024 and V >= 2048) {
        var sg_lb: [32]u32 = undefined;
        for (0..32) |sg| {
            var m2_sg: [32]u32 = undefined;
            for (0..32) |lane| {
                const tid = sg * 32 + lane;
                var m1: u32 = 0;
                var m2: u32 = 0;
                if ((V & 3) == 0) {
                    var v4: usize = tid;
                    while (v4 < V >> 2) : (v4 += 1024) {
                        for (0..4) |j| {
                            const k = f32Key(row[(v4 << 2) + j]);
                            if (k > m1) {
                                m2 = m1;
                                m1 = k;
                            } else if (k > m2) {
                                m2 = k;
                            }
                        }
                    }
                } else {
                    var v: usize = tid;
                    while (v < V) : (v += 1024) {
                        const k = f32Key(row[v]);
                        if (k > m1) {
                            m2 = m1;
                            m1 = k;
                        } else if (k > m2) {
                            m2 = k;
                        }
                    }
                }
                m2_sg[lane] = m2;
            }
            std.mem.sort(u32, &m2_sg, {}, std.sort.desc(u32));
            sg_lb[sg] = m2_sg[15];
        }
        lb = sg_lb[0];
        for (sg_lb[1..]) |v| lb = @min(lb, v);
    }

    var hist: [2048]u32 = @splat(0);
    var s_cand_id: [kCandCap]u32 = undefined;
    var s_cand_val: [kCandCap]f32 = undefined;
    var n_cands: usize = 0;
    for (t_order) |tid| {
        if ((V & 3) == 0) {
            var v4 = tid;
            while (v4 < V >> 2) : (v4 += 1024) {
                const base = v4 << 2;
                for (0..4) |j| {
                    const xv = row[base + j];
                    const k = f32Key(xv);
                    if (k >= lb) {
                        hist[k >> 21] += 1;
                        if (n_cands < kCandCap) {
                            s_cand_id[n_cands] = @intCast(base + j);
                            s_cand_val[n_cands] = xv;
                        }
                        n_cands += 1;
                    }
                }
            }
        } else {
            var v = tid;
            while (v < V) : (v += 1024) {
                const xv = row[v];
                const k = f32Key(xv);
                if (k >= lb) {
                    hist[k >> 21] += 1;
                    if (n_cands < kCandCap) {
                        s_cand_id[n_cands] = @intCast(v);
                        s_cand_val[n_cands] = xv;
                    }
                    n_cands += 1;
                }
            }
        }
    }

    var rem_k: u32 = @intCast(K);
    var chosen1: u32 = 0;
    var b: i32 = 2047;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen1 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const p1 = chosen1 << 21;
    const in_tgsm = n_cands <= kCandCap;

    @memset(&hist, 0);
    if (in_tgsm) {
        for (0..n_cands) |i| {
            const k = f32Key(s_cand_val[i]);
            if ((k & 0xFFE0_0000) == p1) hist[(k >> 10) & 0x7FF] += 1;
        }
    } else {
        for (row) |xv| {
            const k = f32Key(xv);
            if ((k & 0xFFE0_0000) == p1) hist[(k >> 10) & 0x7FF] += 1;
        }
    }
    var chosen2: u32 = 0;
    b = 2047;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen2 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const p2 = p1 | (chosen2 << 10);

    @memset(hist[0..1024], 0);
    if (in_tgsm) {
        for (0..n_cands) |i| {
            const k = f32Key(s_cand_val[i]);
            if ((k & 0xFFFF_FC00) == p2) hist[k & 0x3FF] += 1;
        }
    } else {
        for (row) |xv| {
            const k = f32Key(xv);
            if ((k & 0xFFFF_FC00) == p2) hist[k & 0x3FF] += 1;
        }
    }
    var chosen3: u32 = 0;
    b = 1023;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen3 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const thresh = p2 | chosen3;
    const need_eq: usize = rem_k;
    const tgsm_out = K <= 1024;
    var tgsm_ids: [1024]u32 = undefined;
    var tgsm_vals: [1024]f32 = undefined;
    const buf_ids: []u32 = if (tgsm_out) tgsm_ids[0..K] else out_ids[0..K];
    const buf_vals: []f32 = if (tgsm_out) tgsm_vals[0..K] else out_vals[0..K];

    var write_pos: usize = 0;
    var eq_total: usize = 0;
    for (t_order) |tid| {
        if (in_tgsm) {
            var i = tid;
            while (i < n_cands) : (i += 1024) {
                const k = f32Key(s_cand_val[i]);
                if (k > thresh) {
                    if (write_pos < K) {
                        buf_ids[write_pos] = s_cand_id[i];
                        buf_vals[write_pos] = s_cand_val[i];
                    }
                    write_pos += 1;
                } else if (k == thresh) {
                    eq_total += 1;
                }
            }
        } else {
            var v = tid;
            while (v < V) : (v += 1024) {
                if (f32Key(row[v]) > thresh) {
                    if (write_pos < K) {
                        buf_ids[write_pos] = @intCast(v);
                        buf_vals[write_pos] = row[v];
                    }
                    write_pos += 1;
                }
            }
        }
    }
    const n_gt = write_pos;

    if (legacy_atomic_tie) {
        var eq_rem = need_eq;
        if (in_tgsm) {
            var chunk: usize = 0;
            while (chunk < n_cands) : (chunk += 1024) {
                for (t_order) |tid| {
                    const i = chunk + tid;
                    if (i < n_cands and f32Key(s_cand_val[i]) == thresh and eq_rem > 0) {
                        eq_rem -= 1;
                        if (write_pos < K) {
                            buf_ids[write_pos] = s_cand_id[i];
                            buf_vals[write_pos] = s_cand_val[i];
                        }
                        write_pos += 1;
                    }
                }
            }
        } else {
            var chunk: usize = 0;
            while (chunk < V) : (chunk += 1024) {
                for (t_order) |tid| {
                    const v = chunk + tid;
                    if (v < V and f32Key(row[v]) == thresh and eq_rem > 0) {
                        eq_rem -= 1;
                        if (write_pos < K) {
                            buf_ids[write_pos] = @intCast(v);
                            buf_vals[write_pos] = row[v];
                        }
                        write_pos += 1;
                    }
                }
            }
        }
    } else if (in_tgsm and eq_total <= need_eq) {
        for (t_order) |tid| {
            var i = tid;
            while (i < n_cands) : (i += 1024) {
                if (f32Key(s_cand_val[i]) == thresh) {
                    if (write_pos < K) {
                        buf_ids[write_pos] = s_cand_id[i];
                        buf_vals[write_pos] = s_cand_val[i];
                    }
                    write_pos += 1;
                }
            }
        }
    } else {
        var eq_found: usize = 0;
        var base: usize = 0;
        while (base < V and eq_found < need_eq) : (base += 1024) {
            var chunk_cnt: usize = 0;
            for (0..1024) |tid| {
                const v = base + tid;
                if (v < V and f32Key(row[v]) == thresh) {
                    const rank = eq_found + chunk_cnt;
                    if (rank < need_eq and (n_gt + rank) < K) {
                        buf_ids[n_gt + rank] = @intCast(v);
                        buf_vals[n_gt + rank] = row[v];
                    }
                    chunk_cnt += 1;
                }
            }
            eq_found += chunk_cnt;
        }
    }

    var best_pos: usize = 0;
    var best_key: u32 = f32Key(buf_vals[0]);
    for (1..K) |i| {
        const ki = f32Key(buf_vals[i]);
        if (ki > best_key or (ki == best_key and buf_ids[i] < buf_ids[best_pos])) {
            best_pos = i;
            best_key = ki;
        }
    }
    if (best_pos != 0) {
        std.mem.swap(u32, &buf_ids[0], &buf_ids[best_pos]);
        std.mem.swap(f32, &buf_vals[0], &buf_vals[best_pos]);
    }
    if (tgsm_out) {
        @memcpy(out_ids[0..K], buf_ids[0..K]);
        @memcpy(out_vals[0..K], buf_vals[0..K]);
    }
    _ = a;
    return .{ .in_tgsm = in_tgsm, .used_tgsm_out = tgsm_out, .n_cands = n_cands, .eq_total = eq_total };
}

test "dspine2: P2 pass1_topk deterministic lowest-ID ties, 2048 equal maxima, signed zero, 2816/2817, and K>1024 under permuted arrival" {
    const t = std.testing;
    const a = t.allocator;
    const V: usize = 129280;
    const K: usize = 1024;
    const row = try a.alloc(f32, V);
    defer a.free(row);
    const out_ids = try a.alloc(u32, 1025);
    defer a.free(out_ids);
    const out_vals = try a.alloc(f32, 1025);
    defer a.free(out_vals);
    const sorted_got = try a.alloc(u32, 1025);
    defer a.free(sorted_got);

    // 1. QA exact 2048 equal-maxima witness: 4t and 4t+1 (t=0..1023) at max value 10.0, rest -1.0.
    @memset(row, -1.0);
    for (0..1024) |ti| {
        row[4 * ti] = 10.0;
        row[4 * ti + 1] = 10.0;
    }
    // Negative control: legacy atomic arrival race under reverse schedule drops ID 0!
    _ = try simPass1TopkScheduled(a, row, K, .reverse, 0, true, out_ids[0..K], out_vals[0..K]);
    try t.expect(out_ids[0] != 0);

    // Fixed kernel preserves ID 0 at slot 0 and exact lowest 1024 IDs under ALL arrival schedules!
    for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
        const res = try simPass1TopkScheduled(a, row, K, mode, 0xA11_0001 + mi, false, out_ids[0..K], out_vals[0..K]);
        try t.expect(res.in_tgsm);
        try t.expect(res.used_tgsm_out);
        try t.expectEqual(@as(usize, 2048), res.eq_total);
        try t.expectEqual(@as(u32, 0), out_ids[0]);
        try t.expectEqual(@as(f32, 10.0), out_vals[0]);
        @memcpy(sorted_got[0..K], out_ids[0..K]);
        std.mem.sort(u32, sorted_got[0..K], {}, std.sort.asc(u32));
        for (0..512) |ti| {
            try t.expectEqual(@as(u32, @intCast(4 * ti)), sorted_got[2 * ti]);
            try t.expectEqual(@as(u32, @intCast(4 * ti + 1)), sorted_got[2 * ti + 1]);
        }
    }

    // 2. All-equal fallback (in_tgsm == false) preserves ID 0 and IDs 0..1023 under reverse & shuffled arrival.
    @memset(row, 1.25);
    for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
        const res = try simPass1TopkScheduled(a, row, K, mode, 0xB22_0001 + mi, false, out_ids[0..K], out_vals[0..K]);
        try t.expect(!res.in_tgsm);
        try t.expectEqual(@as(u32, 0), out_ids[0]);
        @memcpy(sorted_got[0..K], out_ids[0..K]);
        std.mem.sort(u32, sorted_got[0..K], {}, std.sort.asc(u32));
        for (0..K) |i| try t.expectEqual(@as(u32, @intCast(i)), sorted_got[i]);
    }

    // 3. Signed-zero (-0.0 vs +0.0) ties: row[0] = -0.0 beats +0.0 at higher IDs even on tie overflow!
    @memset(row, -2.0);
    row[0] = -0.0;
    for (1..2048) |i| row[i] = 0.0;
    for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
        _ = try simPass1TopkScheduled(a, row, K, mode, 0xC33_0001 + mi, false, out_ids[0..K], out_vals[0..K]);
        try t.expectEqual(@as(u32, 0), out_ids[0]);
        try t.expectEqual(@as(f32, 0.0), out_vals[0]);
        @memcpy(sorted_got[0..K], out_ids[0..K]);
        std.mem.sort(u32, sorted_got[0..K], {}, std.sort.asc(u32));
        for (0..K) |i| try t.expectEqual(@as(u32, @intCast(i)), sorted_got[i]);
    }

    // 4. Exact 2816 (in_tgsm == true) vs 2817 (in_tgsm == false) candidate boundary under reverse/shuffled arrival.
    for ([_]usize{ 2816, 2817 }) |n_tied| {
        @memset(row, -5.0);
        for (0..1024) |ti| {
            row[4 * ti] = 3.5;
            row[4 * ti + 1] = 3.5;
        }
        for (0..(n_tied - 2048)) |ti| row[4 * ti + 2] = 3.5;
        var exp_ids: [K]u32 = undefined;
        var ei: usize = 0;
        for (row, 0..) |v, id| {
            if (v == 3.5 and ei < K) {
                exp_ids[ei] = @intCast(id);
                ei += 1;
            }
        }
        for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
            const res = try simPass1TopkScheduled(a, row, K, mode, 0xD44_0001 + mi, false, out_ids[0..K], out_vals[0..K]);
            try t.expectEqual(n_tied, res.n_cands);
            try t.expectEqual(n_tied <= 2816, res.in_tgsm);
            try t.expectEqual(@as(u32, 0), out_ids[0]);
            @memcpy(sorted_got[0..K], out_ids[0..K]);
            std.mem.sort(u32, sorted_got[0..K], {}, std.sort.asc(u32));
            try t.expectEqualSlices(u32, &exp_ids, sorted_got[0..K]);
        }
    }

    // 5. K = 1025 > 1024 device-output path + realistic V=129280 random + ties + NaN check every (id, val) pair!
    var prng = std.Random.DefaultPrng.init(0x1024_F00D);
    const rng = prng.random();
    for (row) |*v| v.* = (rng.float(f32) - 0.5) * 40.0;
    row[77777] = 55.5;
    row[12345] = 55.5;
    row[999] = std.math.nan(f32);
    for ([_]usize{ 1024, 1025 }) |k_test| {
        const res = try simPass1TopkScheduled(a, row, k_test, .shuffled, 0xE55_0001, false, out_ids[0..k_test], out_vals[0..k_test]);
        try t.expectEqual(k_test <= 1024, res.used_tgsm_out);
        try t.expectEqual(@as(u32, 12345), out_ids[0]);
        try t.expectEqual(@as(f32, 55.5), out_vals[0]);
        for (0..k_test) |i| try t.expectEqual(row[out_ids[i]], out_vals[i]);
    }

    // 6. All-NaN input with V == K == 1024 deterministically places ID 0 at slot 0 under reverse/shuffled arrival!
    var nan_row: [1024]f32 = @splat(std.math.nan(f32));
    for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
        _ = try simPass1TopkScheduled(a, &nan_row, 1024, mode, 0xF66_0001 + mi, false, out_ids[0..1024], out_vals[0..1024]);
        try t.expectEqual(@as(u32, 0), out_ids[0]);
    }

    // 7. K=1025 device-fence path with unique max scattered to position 33 verifies every (id, val) pair!
    @memset(row, -5.0);
    for (0..1025) |i| row[i] = 10.0 + @as(f32, @floatFromInt(i)) * 0.001;
    row[33] = 999.0;
    for ([_]ArrivalOrder{ .forward, .reverse, .shuffled }, 0..) |mode, mi| {
        const res = try simPass1TopkScheduled(a, row, 1025, mode, 0xF77_0001 + mi, false, out_ids[0..1025], out_vals[0..1025]);
        try t.expect(!res.used_tgsm_out);
        try t.expectEqual(@as(u32, 33), out_ids[0]);
        try t.expectEqual(@as(f32, 999.0), out_vals[0]);
        for (0..1025) |i| try t.expectEqual(row[out_ids[i]], out_vals[i]);
        @memcpy(sorted_got[0..1025], out_ids[0..1025]);
        std.mem.sort(u32, sorted_got[0..1025], {}, std.sort.asc(u32));
        for (0..1025) |i| try t.expectEqual(@as(u32, @intCast(i)), sorted_got[i]);
    }
}
