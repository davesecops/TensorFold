//! DeepSeek-V4.1 EXL3 shape/scratch sizing and sequential Metal 3.2 fast routed MoE helpers (`exl3_lane.zig` split).
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const xe = @import("experts_exl3.zig");
const glue = @import("glue.zig");

const Ref = glue.Ref;

/// Rows a launch takes on the exact lane: 1-256 rows bit-equal per row (32 and up use tf_exl3_matmul_prefill).
pub const max_rows = 256;
/// The vocab head and exact experts keep their 16-row scratch, which already covers every served call.
pub const head_max_rows = 16;
pub const xe_max_rows = 16;
/// Ungrouped row threshold on the fast EXL3 MoE lane (18 rows = 108 slots at topk=6).
pub const fast_max_rows: u32 = x3_fast.dispatch.ungrouped_fast_max_rows;
/// wo_a's groups an EXL3 pack may hold (the release has 8).
pub const max_groups = 8;

fn view(r: Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn at(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

/// Maximum rows per fast ungrouped MoE chunk given `topk` (keeps main's 224-slot gate/up grouping budget).
pub fn fastMaxRows(topk: u32) u32 {
    const k = @max(topk, 1);
    const by_plan: u32 = @intCast(@min(x3_fast.moe_plan_max_rows, 224) / (2 * k));
    return @min(fast_max_rows, @max(by_plan, 1));
}

/// True when `t` and `(hidden, expert_width, topk, rows)` satisfy the fused fast MoE preconditions.
pub fn canFastExperts(t: xe.Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32) bool {
    if (rows == 0 or topk == 0 or topk > 8 or rows > fastMaxRows(topk)) return false;
    if (t.count == 0 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id) return false;
    const expected_up_off = t.gate.off + @as(usize, t.count) * @sizeOf(x3.ExpertDescriptor);
    if (t.up.off != expected_up_off) return false;
    const slots = @as(usize, rows) * topk;
    const gu_sums_off = x3_fast.sumsOffset(hidden, 2 * slots) catch return false;
    return slots * expert_width * 2 <= gu_sums_off;
}

/// Each linear's K x N of an EXL3 pack: the kernels decode whole 128-value Hadamard blocks on both sides.
pub fn shapes(c: *const Config, out: *[11][2]usize) []const [2]usize {
    const kg = @as(usize, c.heads) / c.o_groups * c.head_dim;
    out[0..10].* = .{
        .{ c.hidden, c.q_lora },                          .{ c.hidden, c.head_dim },
        .{ c.q_lora, @as(usize, c.heads) * c.head_dim },  .{ kg, c.o_lora },
        .{ @as(usize, c.o_groups) * c.o_lora, c.hidden }, .{ c.q_lora, @as(usize, c.index_heads) * c.index_dim },
        .{ c.head_dim, c.index_dim },                     .{ c.hidden, c.expert_width },
        .{ c.expert_width, c.hidden },                    .{ c.hidden, c.vocab },
    };
    if (c.engram_layers.len == 0) return out[0..10];
    out[10] = .{ @as(usize, c.hashCols()) * c.engram_head_dim, (@as(usize, c.hc_mult) + 1) * c.hidden };
    return out[0..11];
}

/// A config whose linears an EXL3 pack cannot hold on this lane is refused before any kernel is built.
pub fn check(c: *const Config) !void {
    if (c.format != .exl3) return;
    if (c.o_groups > max_groups) return error.UnsupportedShape;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else max_rows;
        _ = try x3.scratchBytes(s[0], s[1], cap);
    }
    _ = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
}

/// Scratch of one launch at the widest linear; the vocab head and exact experts stay at 16 rows.
pub fn scratchBytes(c: *const Config) !usize {
    if (c.format != .exl3) return 0;
    return scratchBytesForced(c);
}

/// EXL3 scratch budget independent of `c.format` (used by hybrid release_fp8 + EXL3 routed experts).
pub fn scratchBytesForced(c: *const Config) !usize {
    var most: usize = 0;
    var buf: [11][2]usize = undefined;
    for (shapes(c, &buf), 0..) |s, i| {
        const cap: usize = if (i == 9) head_max_rows else max_rows; // shapes() tenth entry is the vocab head
        most = @max(most, try x3.scratchBytes(s[0], s[1], cap));
    }
    const gu = try x3.gate_up.scratchBytes(c.hidden, c.expert_width, max_rows);
    const call: xe.Call = .{
        .rows = xe_max_rows,
        .k = c.hidden,
        .n = c.expert_width,
        .experts = c.experts,
        .topk = c.topk,
    };
    const fast_slots: usize = @as(usize, fastMaxRows(c.topk)) * c.topk;
    const fast_moe = try x3_fast.moeScratchBytes(c.hidden, c.expert_width, fast_slots);
    return @max(@max(most, gu), @max(xe.scratchBytes(call), fast_moe));
}

/// Rows per launch that fit the scratch: the request, capped at 256 normally and 16 for the wide vocab head.
pub fn chunkRows(k: usize, n: usize, rows: u32, scratch_bytes: usize) !u32 {
    const cap = @min(rows, max_rows);
    const head_cap = @min(rows, head_max_rows);
    if (try x3.scratchBytes(k, n, cap) <= scratch_bytes) return cap;
    if (try x3.scratchBytes(k, n, head_cap) <= scratch_bytes) return head_cap;
    return error.ScratchTooSmall;
}

/// Fast Metal 3.2 routed MoE (chip-aware W=8/moe128) with fused rot_swiglu_prerotate and rot_combine.
pub fn expertsFast(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, in: Ref, t: xe.Tables, picks: Ref, wts: Ref, shared_down: Ref, out: Ref, scratch: Ref, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool) !void {
    return expertsFastPost(fp, e, in, t, picks, wts, shared_down, out, scratch, rows, hidden, expert_width, topk, limit, has_shared, null);
}

/// expertsFast whose combine, given `hc`, also writes the hyper-connection post of its output in the same launch.
pub fn expertsFastPost(
    fp: *const x3_fast.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    t: xe.Tables,
    picks: Ref,
    wts: Ref,
    shared_down: Ref,
    out: Ref,
    scratch: Ref,
    rows: u32,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    limit: f32,
    has_shared: bool,
    hc: ?x3_fast.encode.HcPost,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, expert_width, gu_slots);
    const dn_part = try x3_fast.partialsOffset(expert_width, hidden, slots);
    const tail_off = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids = at(scratch, tail_off);
    const fused_sources = at(scratch, tail_off + routes_bytes);
    // two rows and up of a halves-5 mcg table group by expert; the plans take the bucketed planner's unused bytes
    const grouped = t.h5_mcg and rows >= 2 and slots <= x3_fast.moe_rows_max_slots and !fp.prefer_moe128;
    const dn_plan = at(scratch, tail_off - x3_fast.moe_plan_bytes);
    const gu_plan = at(dn_plan, x3_fast.moe_rows_plan_bytes);
    if (grouped) try x3_fast.encode.encodeRowsPlan(fp, e, view(picks), view(dn_plan), .{
        .slots = @intCast(slots),
        .experts = t.count,
        .gu_n = expert_width,
        .dn_n = hidden,
    });

    x3_fast.encode.encodeGateUpRoutes(fp, e, view(picks), view(fused_ids), view(fused_sources), .{
        .rows = rows,
        .picks = topk,
        .experts = t.count,
    });
    const gate_desc = x3.View{ .buffer = t.gate.buf, .offset = t.gate.off };
    const down_desc = x3.View{ .buffer = t.down.buf, .offset = t.down.off };
    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, t.count) * 2,
        .k = hidden,
        .n = expert_width,
    }, view(in), view(scratch), view(scratch), .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = expert_width,
        .input_ids = view(fused_sources),
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = view(fused_ids), .repeat = 1 },
    }, .{ .no_epilogue = true, .no_mul1 = t.no_mul1, .h5_mcg = t.h5_mcg, .rows_plan = if (grouped) view(gu_plan) else null });

    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate = at(scratch, gu_sums_off);
    const gu_sums_up = at(gu_sums_gate, slots * expert_width * 4);
    x3_fast.encode.encodeRotSwiGLUPreRotate(
        fp,
        e,
        view(gu_sums_gate),
        view(gu_sums_up),
        view(wts),
        view(picks),
        view(fused_ids),
        gate_desc,
        down_desc,
        view(scratch),
        .{
            .rows = @intCast(slots),
            .k = expert_width,
            .weighted = 1,
            .experts = t.count,
            .gateup_experts = t.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 1,
            .limit = limit,
        },
    );

    try x3_fast.encode.encodeIndexed(fp, e, .{
        .descriptors = down_desc,
        .count = t.count,
        .k = expert_width,
        .n = hidden,
    }, view(scratch), view(scratch), view(scratch), .{
        .count = slots,
        .x_stride = expert_width,
        .y_stride = hidden,
        .input_rows = slots,
        .output_rows = slots,
        .routes = .{ .ids = view(picks), .repeat = 1 },
    }, .{ .prerotated = true, .no_epilogue = true, .no_mul1 = t.no_mul1, .h5_mcg = t.h5_mcg, .rows_plan = if (grouped) view(dn_plan) else null });

    const dn_sums_off = try x3_fast.sumsOffset(expert_width, slots);
    x3_fast.encode.encodeRotCombineTail(
        fp,
        e,
        view(at(scratch, dn_sums_off)),
        view(shared_down),
        view(picks),
        down_desc,
        view(out),
        hc,
        .{
            .rows = rows,
            .n = hidden,
            .picks = topk,
            .experts = t.count,
            .shared_stride = hidden,
            .y_stride = hidden,
            .has_shared = @intFromBool(has_shared),
        },
    );
}
