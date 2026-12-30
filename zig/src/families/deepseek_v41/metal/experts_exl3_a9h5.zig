//! Pure-CPU Apple9 h5 MCG ABI structs, lane bijection, neighbor-shuffle walk, MCG decode, and planner oracles.
const std = @import("std");

/// Maximum routed slots (rows * topk) handled by the Apple9 h5 MCG 2-bucket planner (18 rows at topk=6).
pub const a9_h5_max_slots: u32 = 108;
/// Bit-31 sentinel in `A9H5Plan.row_order[row]` marking an invalid or out-of-range expert pick.
pub const a9_h5_order_bad: u32 = 0x8000_0000;

pub const A9H5PlanArgs = extern struct { slots: u32, experts: u32, gu_n: u32, dn_n: u32, picks: u32 = 6, rows: u32 = 1, pad0: u32 = 0, pad1: u32 = 0 };
pub const A9H5Job = extern struct { expert: u32, count: u32, rows: [8]u32 };
pub const A9H5Plan = extern struct { ind_dn: [2][4]u32, ind_gu: [2][4]u32, jobs: [a9_h5_max_slots]A9H5Job, row_order: [a9_h5_max_slots]u32 };
pub const A9H5Args = extern struct { k: u32, n: u32, slots: u32, experts: u32, direct: u32, is_down: u32 = 0, x_slot_stride: u64, y_slot_stride: u64 };
pub const A9H5RotGuArgs = extern struct { k: u32, slots: u32, topk: u32, experts: u32, direct: u32 = 0, rows: u32 = 0, presort_rows: u32 = 0, pad2: u32 = 0 };
pub const A9H5SwigluArgs = extern struct { k: u32, slots: u32, experts: u32, act_quant: u32 = 1, limit: f32 = 10.0, weighted: u32 = 1, pad0: u32 = 0, pad1: u32 = 0 };
pub const A9H5CombArgs = extern struct { rows: u32, n: u32, picks: u32, experts: u32, shared_stride: u32, y_stride: u32, has_shared: u32 = 1, has_hc: u32 = 0 };

pub const SwigluGrid = struct { grid_x: u32, grid_y: u32, threads: u32 };

/// 4-SG/TG launch geometry for `tf_dsv41_a9_h5_swiglu_prerotate` (512 columns/TG, 128 threads/TG).
pub fn swigluPreRotateGrid(expert_width: u32, slots: u32) SwigluGrid {
    return .{ .grid_x = (expert_width / 128 + 3) / 4, .grid_y = slots, .threads = 128 };
}

comptime {
    std.debug.assert(@sizeOf(A9H5PlanArgs) == 32 and @sizeOf(A9H5Job) == 40 and @sizeOf(A9H5Plan) == 4816);
    std.debug.assert(@sizeOf(A9H5Args) == 40 and @sizeOf(A9H5RotGuArgs) == 32);
    std.debug.assert(@sizeOf(A9H5SwigluArgs) == 32 and @sizeOf(A9H5CombArgs) == 32);
}

/// Exact Apple9 8x8 MMA lane bijection matching `tf_a9h5_lane` in `experts_exl3_a9h5.metal`.
pub fn a9H5Lane(lane: u32) u32 {
    return (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
}

/// Exact inverse of `a9H5Lane` mapping logical index `li` back to physical SIMD lane.
pub fn a9H5InvLane(li: u32) u32 {
    return (li & 17) | ((li & 12) >> 1) | ((li & 2) << 2);
}

pub const A9H5Walk = struct { w0: u32, w1: u32, bit: u32, shift: u32, sh30: u32, peer: u16 };

/// Exact h5 trellis neighbor-shuffle walk matching `tf_a9h5_walk` in `experts_exl3_a9h5.metal`.
pub fn a9H5Walk(li: u32) A9H5Walk {
    var start: u32 = ((((li << 3) + 1) * 5 - 1) >> 1) + 624;
    if (start >= 640) start -= 640;
    const w0 = start >> 5;
    const bit = start & 31;
    const w1 = if (w0 + 1 >= 20) w0 + 1 - 20 else w0 + 1;
    const li_peer = (li + 1 + @as(u32, @intFromBool(bit < 12))) & 31;
    return .{ .w0 = w0, .w1 = w1, .bit = bit, .shift = 32 - bit, .sh30 = 30 - bit, .peer = @intCast(a9H5InvLane(li_peer)) };
}

/// Packs one row's ascending-expert slot order (3 bits/rank) or `a9_h5_order_bad` on invalid/missing picks.
pub fn packA9H5RowOrder(row_picks: []const u32, expert_count: u32) u32 {
    if (row_picks.len == 0 or row_picks.len > 8) return a9_h5_order_bad;
    var packed_order: u32 = 0;
    for (row_picks, 0..) |ei, i| {
        if (ei >= expert_count) return a9_h5_order_bad;
        var rk: u32 = 0;
        for (row_picks, 0..) |ej, j| rk += @intFromBool(ej < ei or (ej == ei and j < i));
        packed_order |= (@as(u32, @intCast(i)) << @intCast(3 * rk));
    }
    return packed_order;
}

/// MCG decode matching `tf_a9h5_mcg_u`: equals `half(float(h0)+float(h1))` for all 65,536 states.
pub fn a9H5Mcg(s: u16) f16 {
    const x: u32 = ((@as(u32, s) *% 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60;
    const h0: f16 = @bitCast(@as(u16, @truncate(x)));
    const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    return h0 + h1;
}

/// Pure-CPU route multiplicity and cap-4 vs cap-8 job accounting for a single routed layer dispatch.
pub const RouteStats = struct {
    valid_slots: u32 = 0,
    invalid_slots: u32 = 0,
    distinct_experts: u32 = 0,
    mult_r1: u32 = 0,
    mult_r2: u32 = 0,
    mult_r3: u32 = 0,
    mult_r4: u32 = 0,
    mult_r5_8: u32 = 0,
    mult_gt8: u32 = 0,
    max_mult: u32 = 0,
    jobs_cap4: u32 = 0,
    jobs_cap8: u32 = 0,
    jobs_saved_cap8: u32 = 0,
};

/// Count distinct experts, pick multiplicities, and `sum(ceil(picks/4))` vs `sum(ceil(picks/8))` job counts.
pub fn analyzeRoutes(picks: []const u32, expert_count: u32) RouteStats {
    var st: RouteStats = .{};
    var seen_ex: [1024]u32 = undefined;
    var seen_cnt: [1024]u32 = undefined;
    var distinct: usize = 0;
    for (picks) |ex| {
        if (ex >= expert_count) {
            st.invalid_slots += 1;
            continue;
        }
        st.valid_slots += 1;
        var found: ?usize = null;
        for (0..distinct) |i| if (seen_ex[i] == ex) {
            found = i;
            break;
        };
        if (found) |idx| {
            seen_cnt[idx] += 1;
        } else if (distinct < seen_ex.len) {
            seen_ex[distinct] = ex;
            seen_cnt[distinct] = 1;
            distinct += 1;
        }
    }
    st.distinct_experts = @intCast(distinct);
    for (seen_cnt[0..distinct]) |cnt| {
        if (cnt > st.max_mult) st.max_mult = cnt;
        switch (cnt) {
            1 => st.mult_r1 += 1,
            2 => st.mult_r2 += 1,
            3 => st.mult_r3 += 1,
            4 => st.mult_r4 += 1,
            5...8 => st.mult_r5_8 += 1,
            else => st.mult_gt8 += 1,
        }
        st.jobs_cap4 += (cnt + 3) / 4;
        st.jobs_cap8 += (cnt + 7) / 8;
    }
    st.jobs_saved_cap8 = st.jobs_cap4 -| st.jobs_cap8;
    return st;
}

/// Pure-CPU twin of `tf_dsv41_a9_h5_moe_plan`: groups up to 8 slots per expert into R=1 (b=0) and R=2..8 (b=1).
pub fn planA9H5(picks: []const u32, expert_count: u32, gu_n: u32, dn_n: u32, out: *A9H5Plan) void {
    const n: usize = @min(picks.len, a9_h5_max_slots);
    var tex: [a9_h5_max_slots]u32 = undefined;
    var tbk: [a9_h5_max_slots]u8 = @splat(0xFF);
    var row_lists: [a9_h5_max_slots][8]u32 = undefined;
    var counts: [a9_h5_max_slots]u32 = @splat(0);
    for (0..n) |tid| tex[tid] = if (picks[tid] < expert_count) picks[tid] else 0xFFFF_FFFF;
    var c0: u32 = 0;
    var c1: u32 = 0;
    for (0..n) |tid| {
        const ex = tex[tid];
        if (ex == 0xFFFF_FFFF) continue;
        var before: u32 = 0;
        var after: u32 = 0;
        var rs: [8]u32 = @splat(@intCast(tid));
        for (0..n) |j| {
            if (tex[j] != ex) continue;
            if (j < tid) before += 1 else if (j > tid) {
                if (after < 7) rs[after + 1] = @intCast(j);
                after += 1;
            }
        }
        if ((before & 7) == 0) {
            const cnt = @min(@as(u32, 8), after + 1);
            counts[tid] = cnt;
            row_lists[tid] = rs;
            tbk[tid] = @intFromBool(cnt > 1);
            if (cnt > 1) c1 += 1 else c0 += 1;
        }
    }
    const l0: u32 = @intFromBool(c0 > 0);
    const l1: u32 = @intFromBool(c1 > 0);
    out.ind_dn[0] = .{ l0 * (dn_n >> 6), c0, l0, 0 };
    out.ind_dn[1] = .{ l1 * (dn_n >> 6), c1, l1, c0 };
    out.ind_gu[0] = .{ l0 * (gu_n >> 5), c0, l0 * 2, 0 };
    out.ind_gu[1] = .{ l1 * (gu_n >> 5), c1, l1 * 2, c0 };
    var next: [2]u32 = .{ 0, c0 };
    for (0..n) |tid| {
        if (tbk[tid] == 0xFF) continue;
        const b = tbk[tid];
        out.jobs[next[b]] = .{ .expert = tex[tid], .count = counts[tid], .rows = row_lists[tid] };
        next[b] += 1;
    }
    @memset(&out.row_order, a9_h5_order_bad);
}

/// Fills `out.row_order[0..rows]` matching `tf_dsv41_a9_h5_moe_plan` / `rotate_gu` direct presort.
pub fn planA9H5RowOrders(picks: []const u32, expert_count: u32, rows: u32, topk: u32, out: *A9H5Plan) void {
    const n: usize = @min(picks.len, a9_h5_max_slots);
    const rmax: usize = @min(rows, a9_h5_max_slots);
    for (0..rmax) |r| {
        const rb = r * topk;
        if (topk == 0 or topk > 8 or rb + topk > n) {
            out.row_order[r] = a9_h5_order_bad;
        } else {
            out.row_order[r] = packA9H5RowOrder(picks[rb..][0..topk], expert_count);
        }
    }
}
