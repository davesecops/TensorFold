//! Wave 4 default Apple9 h5 MCG routed MoE lane: 0-alloca scalar-SSA r1..r4 + neighbor-shuffle + presorted combpost.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const xe = @import("experts_exl3.zig");

pub const Ref = xe.Ref;

pub const Apple9H5Lane = enum(u2) { none = 0, scalar_h5 = 1, a9_h5_mma = 2 };

pub const ScratchLayout = struct {
    rot_bytes: usize,
    dn_rot_bytes: usize,
    gu_sums_off: usize,
    gu_sums_bytes: usize,
    dn_sums_off: usize,
    dn_sums_bytes: usize,
    rows_plan_off: usize,
    a9_plan_off: usize,
    total: usize,
};

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn at(r: Ref, extra: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + extra };
}

fn asRef(r: anytype) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

fn setView(e: mtl.ComputeEncoder, v: x3.View, idx: usize) void {
    e.setBuffer(v.buffer, v.offset, idx);
}

/// Disjoint scratch layout: `[0..rot]`, sums above rot, `TfMoeRowsPlan[2]` (rows >= 2), then `A9H5Plan` (`row_order`).
pub fn scratchLayout(rows: u32, hidden: u32, expert_width: u32, topk: u32) !ScratchLayout {
    const n_slots = @as(usize, rows) * topk;
    if (rows == 0 or topk == 0 or topk > 8 or n_slots > xe.a9_h5_max_slots or n_slots > x3_fast.moe_rows_max_slots)
        return error.BadExpertShape;
    const rot_bytes = align16(2 * n_slots * hidden * 2);
    const dn_rot_bytes = align16(n_slots * expert_width * 2);
    const gu_sums_off = align16(@max(rot_bytes, dn_rot_bytes));
    const gu_sums_bytes = align16(2 * n_slots * expert_width * 4);
    const dn_sums_bytes = align16(n_slots * hidden * 4);
    const rows_plan_off = align16(@max(gu_sums_off + gu_sums_bytes, dn_rot_bytes + dn_sums_bytes));
    const rows_plan_bytes: usize = if (rows >= 2) 2 * x3_fast.moe_rows_plan_bytes else 0;
    const a9_plan_off = align16(rows_plan_off + rows_plan_bytes);
    return .{
        .rot_bytes = rot_bytes,
        .dn_rot_bytes = dn_rot_bytes,
        .gu_sums_off = gu_sums_off,
        .gu_sums_bytes = gu_sums_bytes,
        .dn_sums_off = dn_rot_bytes,
        .dn_sums_bytes = dn_sums_bytes,
        .rows_plan_off = rows_plan_off,
        .a9_plan_off = a9_plan_off,
        .total = align16(a9_plan_off + @sizeOf(xe.A9H5Plan)),
    };
}

/// True when `t` and `(rows, hidden, expert_width, topk, scratch_avail)` qualify for Wave 4 Apple9 scalar h5 MCG.
pub fn eligible(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_avail: usize, prefer_moe128: bool) bool {
    if (!t.h5_mcg or prefer_moe128 or t.count == 0 or !x3_fast.encode.routed32_default) return false;
    if (hidden < 128 or expert_width < 128 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id or t.up.off != t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor)) return false;
    const lay = scratchLayout(rows, hidden, expert_width, topk) catch return false;
    return lay.total <= scratch_avail;
}

/// Default Apple9 h5 MCG dispatch selector: prefers scalar-SSA (`scalar_h5`) over MMA (`a9_h5_mma`).
pub fn selectApple9H5Lane(has_a9_h5_moe: bool, scratch_off: usize, t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_avail: usize, prefer_moe128: bool) Apple9H5Lane {
    if (!has_a9_h5_moe or scratch_off % 16 != 0) return .none;
    if (eligible(t, hidden, expert_width, topk, rows, scratch_avail, prefer_moe128)) return .scalar_h5;
    if (xe.a9H5Eligible(t, hidden, expert_width, topk, rows, scratch_avail, prefer_moe128)) return .a9_h5_mma;
    return .none;
}

pub const Plan = struct {
    scratch: Ref,
    rot_up: Ref,
    rows_plan: Ref,
    a9_plan: Ref,
    gu_sums_gate: Ref,
    gu_sums_up: Ref,
    dn_sums: Ref,
    slots: u32,
    direct: bool,
};

fn fastArgs(k: u32, n: u32, r_cnt: u32, experts: u32) x3_fast.FastArgs {
    return .{
        .k = k,
        .n = n,
        .rows = r_cnt,
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = experts,
        .splits = 1,
        .x_stride = k,
        .y_stride = n,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
}

fn dispatchH5Mcg32(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: Ref, desc: Ref, routes: Ref, sums: Ref, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.routed_h5mcg32);
    bind(e, &.{ rot, desc, routes, sums });
    e.setValue(a, 4);
    e.setBuffer(fp.codebook_table, 0, 5);
    e.dispatchGroups(.{ .width = a.n / 32, .height = a.rows }, .{ .width = 256 });
}

fn dispatchMoeRows(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: Ref, desc: Ref, plan: Ref, sums: Ref, a: x3_fast.FastArgs) void {
    inline for (0..4) |bi| {
        e.setPipeline(fp.moe_rows[bi]);
        bind(e, &.{ rot, desc, plan, sums });
        e.setValue(a, 4);
        if (bi == 0) e.setBuffer(fp.codebook_table, 0, 5);
        e.dispatchIndirect(plan.buf, plan.off + bi * 16, .{ .width = 256 });
    }
}

/// Wave 3 start (closes with one barrier so caller overlaps native shared w2 beside Wave 4 routed GU).
pub fn hybridStart(fp: *const x3_fast.Pipelines, a9: *const xe.A9H5Pipelines, e: mtl.ComputeEncoder, t: xe.Tables, in: anytype, picks: anytype, scratch: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32) !Plan {
    const sc = asRef(scratch);
    if (sc.off % 16 != 0 or !eligible(t, hidden, expert_width, topk, rows, sc.buf.length() -| sc.off, fp.prefer_moe128))
        return error.BadExpertShape;
    const lay = try scratchLayout(rows, hidden, expert_width, topk);
    const n_slots: u32 = rows * topk;
    const direct = rows == 1;
    const rows_plan = at(sc, lay.rows_plan_off);
    const a9_plan = at(sc, lay.a9_plan_off);
    const pk = asRef(picks);
    if (!direct) {
        try x3_fast.encode.encodeRowsPlan(fp, e, view(pk), view(rows_plan), .{
            .slots = n_slots,
            .experts = t.count,
            .gu_n = expert_width,
            .dn_n = hidden,
        });
    }
    e.setPipeline(a9.rotate_gu);
    bind(e, &.{ asRef(in), pk, t.gate, sc });
    e.setValue(xe.A9H5RotGuArgs{
        .k = hidden,
        .slots = n_slots,
        .topk = topk,
        .experts = t.count,
        .direct = 0,
        .rows = rows,
        .presort_rows = 1,
    }, 4);
    e.setBuffer(a9.stats_buf, 0, 5);
    e.setBuffer(a9_plan.buf, a9_plan.off, 6);
    e.dispatchGroups(.{ .width = (hidden / 128 + 3) / 4, .height = n_slots }, .{ .width = 128 });
    e.barrier();
    const gu_gate = at(sc, lay.gu_sums_off);
    return .{
        .scratch = sc,
        .rot_up = at(sc, @as(usize, n_slots) * hidden * 2),
        .rows_plan = rows_plan,
        .a9_plan = a9_plan,
        .gu_sums_gate = gu_gate,
        .gu_sums_up = at(gu_gate, @as(usize, n_slots) * expert_width * 4),
        .dn_sums = at(sc, lay.dn_sums_off),
        .slots = n_slots,
        .direct = direct,
    };
}

/// Waves 4-7: scalar-SSA GU (overlapping caller's shared w2) -> 1-SG SwiGLU -> scalar-SSA Down -> presorted combpost.
pub fn hybridFinish(fp: *const x3_fast.Pipelines, a9: *const xe.A9H5Pipelines, e: mtl.ComputeEncoder, hp: Plan, t: xe.Tables, picks: anytype, wts: anytype, shared_down: anytype, out: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool, hc: ?x3_fast.encode.HcPost) void {
    const pk = asRef(picks);
    const out_r = asRef(out);
    if (hp.direct) {
        const a_gu = fastArgs(hidden, expert_width, hp.slots, t.count);
        dispatchH5Mcg32(fp, e, hp.scratch, t.gate, pk, hp.gu_sums_gate, a_gu);
        dispatchH5Mcg32(fp, e, hp.rot_up, t.up, pk, hp.gu_sums_up, a_gu);
    } else {
        const a_gu = fastArgs(hidden, expert_width, 2 * hp.slots, 2 * t.count);
        dispatchMoeRows(fp, e, hp.scratch, t.gate, at(hp.rows_plan, x3_fast.moe_rows_plan_bytes), hp.gu_sums_gate, a_gu);
    }
    e.barrier();
    e.setPipeline(a9.swiglu_prerotate);
    bind(e, &.{ hp.gu_sums_gate, hp.gu_sums_up, asRef(wts), pk, t.gate, t.down, hp.scratch });
    e.setValue(xe.A9H5SwigluArgs{ .k = expert_width, .slots = hp.slots, .experts = t.count, .act_quant = 1, .limit = limit, .weighted = 1 }, 7);
    e.dispatchGroups(.{ .width = expert_width / 128, .height = hp.slots }, .{ .width = 32 });
    e.barrier();
    const a_dn = fastArgs(expert_width, hidden, hp.slots, t.count);
    if (hp.direct) {
        dispatchH5Mcg32(fp, e, hp.scratch, t.down, pk, hp.dn_sums, a_dn);
    } else {
        dispatchMoeRows(fp, e, hp.scratch, t.down, hp.rows_plan, hp.dn_sums, a_dn);
    }
    e.barrier();
    e.setPipeline(a9.combpost);
    bind(e, &.{ hp.dn_sums, if (has_shared) asRef(shared_down) else out_r, pk, t.down, out_r });
    e.setValue(xe.A9H5CombArgs{ .rows = rows, .n = hidden, .picks = topk, .experts = t.count, .shared_stride = hidden, .y_stride = hidden, .has_shared = @intFromBool(has_shared), .has_hc = @intFromBool(hc != null) }, 5);
    if (hc) |h| {
        setView(e, h.res, 6);
        setView(e, h.post, 7);
        setView(e, h.comb, 8);
        setView(e, h.out, 9);
    } else for (6..10) |i| e.setBuffer(out_r.buf, out_r.off, i);
    e.setBuffer(hp.a9_plan.buf, hp.a9_plan.off, 10);
    e.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
    if (hc == null) e.barrier();
}

/// Complete standalone Wave 4 Apple9 scalar h5 MCG routed MoE pass (FSR Part B and full-EXL3).
pub fn encodeRouted(fp: *const x3_fast.Pipelines, a9: *const xe.A9H5Pipelines, e: mtl.ComputeEncoder, t: xe.Tables, in: anytype, picks: anytype, wts: anytype, shared_down: anytype, out: anytype, scratch: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool, hc: ?x3_fast.encode.HcPost) !void {
    const hp = try hybridStart(fp, a9, e, t, in, picks, scratch, rows, hidden, expert_width, topk);
    hybridFinish(fp, a9, e, hp, t, picks, wts, shared_down, out, rows, hidden, expert_width, topk, limit, has_shared, hc);
}
