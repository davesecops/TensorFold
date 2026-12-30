//! DeepSeek V4.1 routed experts over EXL3 trellises on Metal: main's EXL3 rotations and Apple9 h5 MCG MMA fast path.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const experts = @import("experts.zig");
pub const ref = @import("experts_exl3_ref.zig");

pub const Ref = experts.Ref;
pub const Route = experts.Route;
pub const Call = experts.Call;

/// main's EXL3 projection source (the rotations, the decoder), then the slots' dots and the gate/up epilogue.
pub const text = sources.core_exl3_projection ++ sources.dsv41.experts_exl3;
/// `text` and the opt-in register-lean slots (TF_DSV41_EXL3_REGLEAN): the same chains with no map table held.
pub const lean_text = text ++ sources.dsv41.experts_exl3_lean;

/// Each matrix's `exl3_projection.ExpertDescriptor` by expert id, one for each of the call's experts.
pub const Tables = struct {
    gate: Ref,
    up: Ref,
    down: Ref,
    count: u32,
    /// Set by the loader when no matrix is mul1; false when unknown.
    no_mul1: bool = false,
    /// Set by the loader when every matrix is halves-5 mcg at full width (reserved 0); false when unknown.
    h5_mcg: bool = false,
    /// Which of the 5 multi-row decode buckets can be non-empty.
    gu_multi_mask: u8 = 0x1F,
    dn_multi_mask: u8 = 0x1F,
    /// Optional load-time digest across all expert descriptors (`0` falls back to live descriptor inspection).
    profile_digest: u64 = 0,
};

const Args = extern struct { k: u32, n: u32, pairs: u32, experts: u32, limit: f32 = 0 };

pub const Pipelines = struct {
    rotate_in: mtl.Pipeline,
    rotate_out: mtl.Pipeline,
    /// The slots' gate and up dots together, and the down's
    up: mtl.Pipeline,
    down: mtl.Pipeline,
    act: mtl.Pipeline,
    lean: bool = false,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, text);
    }

    /// The default slot kernels, or the register-lean ones when `lean` (bit-equal chains, fewer values held).
    pub fn loadWith(device: mtl.Device, o: struct { lean: bool = false }) !Pipelines {
        if (!o.lean) return loadSource(device, text);
        return loadNamed(device, lean_text, .{ "tf_dsv41_x3_up_lean", "tf_dsv41_x3_down_lean" });
    }

    /// The same kernels from other text: the contract's planted controls edit it.
    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        return loadNamed(device, src, .{ "tf_dsv41_x3_up", "tf_dsv41_x3_down" });
    }

    /// The kernels from `src`, the slots' up and down under the `names` given.
    fn loadNamed(device: mtl.Device, src: []const u8, names: [2][]const u8) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const ri = try mtl.Pipeline.init(device, lib, "tf_exl3_rotate_in", false);
        errdefer ri.deinit();
        const ro = try mtl.Pipeline.init(device, lib, "tf_exl3_rotate_out", false);
        errdefer ro.deinit();
        const u = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer u.deinit();
        const d = try mtl.Pipeline.init(device, lib, names[1], false);
        errdefer d.deinit();
        const a = try mtl.Pipeline.init(device, lib, "tf_dsv41_x3_act", false);
        errdefer a.deinit();
        for ([_]mtl.Pipeline{ ri, ro, u, d, a }) |q|
            if (q.simdWidth() != 32 or q.maxThreads() < 32) return error.UnsupportedExl3Simd;
        return .{ .rotate_in = ri, .rotate_out = ro, .up = u, .down = d, .act = a, .lean = std.mem.eql(u8, names[0], "tf_dsv41_x3_up_lean") };
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (.{ "rotate_in", "rotate_out", "up", "down", "act" }) |f| @field(p, f).deinit();
    }
};

/// A table shorter than the call's experts is refused: its pairs would leave rows the combine reads unwritten.
pub fn check(c: Call, t: Tables) !void {
    try experts.check(c);
    if (c.k % 128 != 0 or c.n % 128 != 0 or t.count > c.experts) return error.BadExpertShape;
    if (t.count < c.experts) return error.ShortExpertTable;
}

fn pairs(c: Call) u32 {
    return c.rows * c.topk;
}

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

/// Scratch offsets: rotated rows (fp16 [matrices][pairs][k]), then their fp32 sums ([matrices][pairs][n]).
pub const Layout = struct { rotated: usize = 0, sums: usize, end: usize };

/// The up's scratch (gate and up of every pair, by pair index).
pub fn upLayout(c: Call) Layout {
    const sums = align16(2 * @as(usize, pairs(c)) * c.k * 2);
    return .{ .sums = sums, .end = sums + 2 * @as(usize, pairs(c)) * c.n * 4 };
}

/// The down's scratch (its rotated act and sums, by pair index).
pub fn downLayout(c: Call) Layout {
    const sums = align16(@as(usize, pairs(c)) * c.n * 2);
    return .{ .sums = sums, .end = sums + @as(usize, pairs(c)) * c.k * 4 };
}

pub fn scratchBytes(c: Call) usize {
    return @max(upLayout(c).end, downLayout(c).end);
}

fn at(r: Ref, extra: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + extra };
}

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// main's routed tf_exl3_rotate_in: pair p takes row p / repeat and its expert's scales.
fn rotateIn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, out: Ref, table: Ref, r: Route, k: u32, repeat: u32, c: Call, count: u32) void {
    e.setPipeline(p.rotate_in);
    bind(e, &.{ x, x, out });
    e.setValue(exl3.Args{ .k = k, .n = k, .rows = pairs(c), .halves = 0, .codebook = 0, .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 0, .input_ids = 0, .output_ids = 0, .routed = 0, .expert_id = 0, .repeat = repeat, .indexed = 1, .experts = count, .x_stride = k, .y_stride = 0, .tile_k_stride = 0, .tile_n_stride = 0 }, 3);
    for ([_]Ref{ r.ids, r.ids, table }, 4..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.dispatchGroups(.{ .width = k / 128, .height = pairs(c) }, .{ .width = 32 });
}

fn slots(c: Call) u32 {
    return @min(c.experts, pairs(c));
}

/// Gate and up of every routed pair, the clamped SwiGLU and route weight: act [pair][n] bf16, by pair index.
pub fn up(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, t: Tables, r: Route, act: Ref, scratch: Ref, c: Call, limit: f32) void {
    const l = upLayout(c);
    const half = @as(usize, pairs(c)) * c.k * 2;
    rotateIn(p, e, x, at(scratch, 0), t.gate, r, c.k, c.topk, c, t.count);
    rotateIn(p, e, x, at(scratch, half), t.up, r, c.k, c.topk, c, t.count);
    e.barrier();
    const a: Args = .{ .k = c.k, .n = c.n, .pairs = pairs(c), .experts = t.count, .limit = limit };
    e.setPipeline(p.up);
    bind(e, &.{ scratch, t.gate, t.up, r.slots, r.nslots, r.pairs, at(scratch, l.sums) });
    e.setValue(a, 7);
    e.dispatchGroups(.{ .width = c.n / 32, .height = slots(c) }, .{ .width = 32 });
    e.barrier();
    e.setPipeline(p.act);
    bind(e, &.{ at(scratch, l.sums), t.gate, t.up, r.ids, r.weights, act });
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = c.n / 128, .height = pairs(c) }, .{ .width = 32 });
    e.barrier();
}

/// The down of act [pair][n] into out [pair position][k] bf16: experts.zig's layout, for its combine.
pub fn down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, t: Tables, r: Route, out: Ref, scratch: Ref, c: Call) void {
    const l = downLayout(c);
    rotateIn(p, e, act, scratch, t.down, r, c.n, 1, c, t.count);
    e.barrier();
    e.setPipeline(p.down);
    bind(e, &.{ scratch, t.down, t.down, r.slots, r.nslots, r.pairs, at(scratch, l.sums) });
    e.setValue(Args{ .k = c.n, .n = c.k, .pairs = pairs(c), .experts = t.count }, 7);
    e.dispatchGroups(.{ .width = c.k / 32, .height = slots(c) }, .{ .width = 32 });
    e.barrier();
    e.setPipeline(p.rotate_out);
    bind(e, &.{ at(scratch, l.sums), scratch, scratch, out });
    e.setValue(exl3.Args{ .k = c.n, .n = c.k, .rows = pairs(c), .halves = 0, .codebook = 0, .su_signs = 0, .sv_signs = 0, .has_bias = 0, .output_f32 = 0, .input_ids = 0, .output_ids = 1, .routed = 0, .expert_id = 0, .repeat = 1, .indexed = 1, .experts = t.count, .x_stride = 0, .y_stride = c.k, .tile_k_stride = 0, .tile_n_stride = 0 }, 4);
    for ([_]Ref{ r.where, r.ids, t.down }, 5..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.dispatchGroups(.{ .width = c.k / 128, .height = pairs(c) }, .{ .width = 32 });
    e.barrier();
}

const a9h5 = @import("experts_exl3_a9h5.zig");
pub const a9_h5_max_slots = a9h5.a9_h5_max_slots;
pub const A9H5PlanArgs = a9h5.A9H5PlanArgs;
pub const A9H5Job = a9h5.A9H5Job;
pub const A9H5Plan = a9h5.A9H5Plan;
pub const A9H5Args = a9h5.A9H5Args;
pub const A9H5RotGuArgs = a9h5.A9H5RotGuArgs;
pub const A9H5SwigluArgs = a9h5.A9H5SwigluArgs;
pub const A9H5CombArgs = a9h5.A9H5CombArgs;
pub const SwigluGrid = a9h5.SwigluGrid;
pub const swigluPreRotateGrid = a9h5.swigluPreRotateGrid;
pub const A9H5Walk = a9h5.A9H5Walk;
pub const RouteStats = a9h5.RouteStats;
pub const a9H5Lane = a9h5.a9H5Lane;
pub const a9H5InvLane = a9h5.a9H5InvLane;
pub const a9H5Walk = a9h5.a9H5Walk;
pub const packA9H5RowOrder = a9h5.packA9H5RowOrder;
pub const a9H5Mcg = a9h5.a9H5Mcg;
pub const analyzeRoutes = a9h5.analyzeRoutes;
pub const planA9H5 = a9h5.planA9H5;
pub const planA9H5RowOrders = a9h5.planA9H5RowOrders;

/// Codebook marker classification across routed expert descriptors (`mcg=1` vs `mul1=2` vs `inst3=0`).
pub const CodebookKind = enum(u3) {
    empty = 0,
    inst3 = 1,
    mcg = 2,
    mul1 = 3,
    mixed = 4,
    pub fn label(k: CodebookKind) []const u8 {
        return switch (k) {
            .empty => "empty",
            .inst3 => "inst3(0)",
            .mcg => "mcg(1)",
            .mul1 => "mul1(2)",
            .mixed => "mixed",
        };
    }
};

pub const TableProfile = struct { codebook: CodebookKind = .empty, inst3_count: u32 = 0, mcg_count: u32 = 0, mul1_count: u32 = 0, halves_mask: u16 = 0, h5_mcg: bool = false, no_mul1: bool = false };

/// Inspect gate/up/down descriptors directly so runtime logs expose the real codebook marker (`mcg=1` vs `mul1=2`).
pub fn inspectDescriptors(gate: []const exl3.ExpertDescriptor, up_d: []const exl3.ExpertDescriptor, down_d: []const exl3.ExpertDescriptor) TableProfile {
    var p: TableProfile = .{};
    var all_h5_mcg = true;
    var any = false;
    for ([_][]const exl3.ExpertDescriptor{ gate, up_d, down_d }) |slice| for (slice) |d| {
        any = true;
        if (d.halves < 16) p.halves_mask |= (@as(u16, 1) << @intCast(d.halves));
        if (d.codebook == 0) p.inst3_count += 1 else if (d.codebook == 1) p.mcg_count += 1 else if (d.codebook == 2) p.mul1_count += 1;
        if (d.halves != 5 or d.codebook != 1 or d.reserved != 0) all_h5_mcg = false;
    };
    if (!any) return p;
    p.h5_mcg = all_h5_mcg;
    p.no_mul1 = p.mul1_count == 0;
    const kinds: u32 = @as(u32, @intFromBool(p.inst3_count > 0)) + @as(u32, @intFromBool(p.mcg_count > 0)) + @as(u32, @intFromBool(p.mul1_count > 0));
    p.codebook = if (kinds > 1) .mixed else if (p.mcg_count > 0) .mcg else if (p.mul1_count > 0) .mul1 else if (p.inst3_count > 0) .inst3 else .mixed;
    return p;
}

fn descSlice(r: Ref, count: u32) ?[]const exl3.ExpertDescriptor {
    if (count == 0) return null;
    const bytes = @as(usize, count) * @sizeOf(exl3.ExpertDescriptor);
    const len = r.buf.length();
    if (r.off % @alignOf(exl3.ExpertDescriptor) != 0 or r.off > len or bytes > len - r.off) return null;
    const ptr: [*]const exl3.ExpertDescriptor = @ptrCast(@alignCast(r.buf.contents() + r.off));
    return ptr[0..count];
}

/// Exact non-zero Wyhash digest of a full-table descriptor profile across all gate/up/down experts.
pub fn profileDigest(p: TableProfile) u64 {
    const words = [6]u32{
        @backingInt(p.codebook),
        p.halves_mask,
        @as(u32, @intFromBool(p.h5_mcg)) | (@as(u32, @intFromBool(p.no_mul1)) << 1),
        p.inst3_count,
        p.mcg_count,
        p.mul1_count,
    };
    const h = std.hash.Wyhash.hash(0x9E37_79B9_7F4A_7C15, std.mem.sliceAsBytes(&words));
    return if (h == 0) 1 else h;
}

/// Stable table identity across descriptor buffers, offsets, and expert count.
pub fn tableIdentity(t: Tables) u64 {
    const words = [7]u64{ @intFromPtr(t.gate.buf.id), t.gate.off, @intFromPtr(t.up.buf.id), t.up.off, @intFromPtr(t.down.buf.id), t.down.off, t.count };
    const h = std.hash.Wyhash.hash(0xBF58_476D_1CE4_E5B9, std.mem.sliceAsBytes(&words));
    return if (h == 0) 2 else h;
}

/// O(1) when `profile_digest` was precomputed at load; otherwise inspects descriptors (fallback: table identity).
pub fn tableDigest(t: Tables) u64 {
    if (t.profile_digest != 0) return t.profile_digest;
    const g = descSlice(t.gate, t.count) orelse return tableIdentity(t);
    const u = descSlice(t.up, t.count) orelse return tableIdentity(t);
    const d = descSlice(t.down, t.count) orelse return tableIdentity(t);
    return profileDigest(inspectDescriptors(g, u, d));
}

pub fn inspectTables(t: Tables) TableProfile {
    const g = descSlice(t.gate, t.count) orelse return .{ .h5_mcg = t.h5_mcg, .no_mul1 = t.no_mul1 };
    const u = descSlice(t.up, t.count) orelse return .{ .h5_mcg = t.h5_mcg, .no_mul1 = t.no_mul1 };
    const d = descSlice(t.down, t.count) orelse return .{ .h5_mcg = t.h5_mcg, .no_mul1 = t.no_mul1 };
    return inspectDescriptors(g, u, d);
}

pub const A9H5Scratch = struct { rot_bytes: usize, dn_rot_bytes: usize, gu_sums_off: usize, gu_sums_bytes: usize, dn_sums_off: usize, dn_sums_bytes: usize, plan_off: usize, total: usize };

/// Disjoint scratch layout for Apple9 h5 MCG routed MoE: `[0..rot]`, sums above rot, single `A9H5Plan` above both.
pub fn a9H5ScratchLayout(rows: u32, hidden: u32, expert_width: u32, topk: u32) !A9H5Scratch {
    const n_slots = @as(usize, rows) * topk;
    if (rows == 0 or topk == 0 or topk > 8 or n_slots > a9_h5_max_slots) return error.BadExpertShape;
    const rot_bytes = align16(2 * n_slots * hidden * 2);
    const dn_rot_bytes = align16(n_slots * expert_width * 2);
    const gu_sums_off = align16(@max(rot_bytes, dn_rot_bytes));
    const gu_sums_bytes = align16(2 * n_slots * expert_width * 4);
    const dn_sums_bytes = align16(n_slots * hidden * 4);
    const plan_off = align16(@max(gu_sums_off + gu_sums_bytes, dn_rot_bytes + dn_sums_bytes));
    return .{ .rot_bytes = rot_bytes, .dn_rot_bytes = dn_rot_bytes, .gu_sums_off = gu_sums_off, .gu_sums_bytes = gu_sums_bytes, .dn_sums_off = dn_rot_bytes, .dn_sums_bytes = dn_sums_bytes, .plan_off = plan_off, .total = align16(plan_off + @sizeOf(A9H5Plan)) };
}

/// True when `t` and `(rows, hidden, expert_width, topk, scratch_avail)` qualify for Apple9 h5 MCG fast routed MoE.
pub fn a9H5Eligible(t: Tables, hidden: u32, expert_width: u32, topk: u32, rows: u32, scratch_avail: usize, prefer_moe128: bool) bool {
    if (!t.h5_mcg or prefer_moe128 or t.count == 0) return false;
    if (hidden < 128 or expert_width < 128 or hidden % 128 != 0 or expert_width % 128 != 0) return false;
    if (t.gate.buf.id != t.up.buf.id or t.up.off != t.gate.off + @as(usize, t.count) * @sizeOf(exl3.ExpertDescriptor)) return false;
    const lay = a9H5ScratchLayout(rows, hidden, expert_width, topk) catch return false;
    return lay.total <= scratch_avail;
}

pub const A9H5Pipelines = struct {
    plan: mtl.Pipeline,
    rotate_gu: mtl.Pipeline,
    r1: mtl.Pipeline,
    r2_8: mtl.Pipeline,
    swiglu_prerotate: mtl.Pipeline,
    combpost: mtl.Pipeline,
    stats_buf: mtl.Buffer,

    pub fn load(device: mtl.Device) !A9H5Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: A9H5Pipelines = undefined;
        const Spec = struct { dst: *mtl.Pipeline, name: []const u8, need: usize };
        const specs = [_]Spec{
            .{ .dst = &out.plan, .name = "tf_dsv41_a9_h5_moe_plan", .need = 128 },
            .{ .dst = &out.rotate_gu, .name = "tf_dsv41_a9_h5_rotate_gu", .need = 128 },
            .{ .dst = &out.r1, .name = "tf_dsv41_a9_h5_moe_r1", .need = 128 },
            .{ .dst = &out.r2_8, .name = "tf_dsv41_a9_h5_moe_r2_8", .need = 128 },
            .{ .dst = &out.swiglu_prerotate, .name = "tf_dsv41_a9_h5_swiglu_prerotate", .need = 128 },
            .{ .dst = &out.combpost, .name = "tf_dsv41_a9_h5_combpost", .need = 256 },
        };
        var loaded: usize = 0;
        errdefer for (specs[0..loaded]) |s| s.dst.deinit();
        for (specs) |s| {
            s.dst.* = try mtl.Pipeline.init(device, lib, s.name, false);
            loaded += 1;
            if (s.dst.simdWidth() != 32 or s.dst.maxThreads() < s.need) return error.UnsupportedExl3Simd;
        }
        out.stats_buf = try device.buffer(32, mtl.ResourceOptions.shared);
        @memset(out.stats_buf.contents()[0..32], 0);
        return out;
    }

    pub fn deinit(p: *A9H5Pipelines) void {
        const s: [*]const u32 = @ptrCast(@alignCast(p.stats_buf.contents()));
        if (s[0] > 0 or s[1] > 0) std.log.info(
            "dsv41 metal: a9_h5_moe multiplicity: plan_calls={d} direct_calls={d} picks={d} (direct_picks={d}) distinct={d} cap4_jobs={d} cap8_jobs={d} r2_8_jobs={d}",
            .{ s[0], s[1], s[2], s[7], s[3], s[4], s[5], s[6] },
        );
        p.stats_buf.deinit();
        inline for (.{ "combpost", "swiglu_prerotate", "r2_8", "r1", "rotate_gu", "plan" }) |f| @field(p, f).deinit();
    }
};

pub const HybridA9H5Plan = struct { scratch: Ref, plan_ref: Ref, gu_sums_gate: Ref, gu_sums_up: Ref, dn_sums: Ref, slots: u32, direct: bool };

fn asRef(r: anytype) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn setView(e: mtl.ComputeEncoder, v: exl3.View, idx: usize) void {
    e.setBuffer(v.buffer, v.offset, idx);
}

/// Wave 3 start (no trailing barrier so caller overlaps native shared w2 beside plan + rotate_gu).
pub fn hybridA9H5Start(p: *const A9H5Pipelines, e: mtl.ComputeEncoder, t: Tables, in: anytype, picks: anytype, scratch: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32) !HybridA9H5Plan {
    const sc = asRef(scratch);
    if (sc.off % 16 != 0 or !a9H5Eligible(t, hidden, expert_width, topk, rows, sc.buf.length() -| sc.off, false))
        return error.BadExpertShape;
    const lay = try a9H5ScratchLayout(rows, hidden, expert_width, topk);
    const n_slots: u32 = rows * topk;
    const direct = rows == 1;
    const plan_ref = at(sc, lay.plan_off);
    if (!direct) {
        e.setPipeline(p.plan);
        bind(e, &.{ asRef(picks), plan_ref });
        e.setValue(A9H5PlanArgs{ .slots = n_slots, .experts = t.count, .gu_n = expert_width, .dn_n = hidden, .picks = topk, .rows = rows }, 2);
        e.setBuffer(p.stats_buf, 0, 3);
        e.dispatchGroups(.{ .width = 1 }, .{ .width = 128 });
    }
    e.setPipeline(p.rotate_gu);
    bind(e, &.{ asRef(in), asRef(picks), t.gate, sc });
    e.setValue(A9H5RotGuArgs{ .k = hidden, .slots = n_slots, .topk = topk, .experts = t.count, .direct = @intFromBool(direct) }, 4);
    e.setBuffer(p.stats_buf, 0, 5);
    e.setBuffer(plan_ref.buf, plan_ref.off, 6);
    e.dispatchGroups(.{ .width = (hidden / 128 + 3) / 4, .height = n_slots }, .{ .width = 128 });
    const gu_gate = at(sc, lay.gu_sums_off);
    return .{ .scratch = sc, .plan_ref = plan_ref, .gu_sums_gate = gu_gate, .gu_sums_up = at(gu_gate, @as(usize, n_slots) * expert_width * 4), .dn_sums = at(sc, lay.dn_sums_off), .slots = n_slots, .direct = direct };
}

fn dispatchA9H5Matmul(p: *const A9H5Pipelines, e: mtl.ComputeEncoder, x_ref: Ref, desc: Ref, picks: Ref, plan_ref: Ref, sums: Ref, a: A9H5Args, ind_off: usize, depth: usize) void {
    e.setPipeline(p.r1);
    bind(e, &.{ x_ref, desc, picks, plan_ref, sums });
    e.setValue(a, 5);
    if (a.direct != 0) {
        const col_tile: u32 = if (a.is_down != 0) 64 else 32;
        e.dispatchGroups(.{ .width = a.n / col_tile, .height = a.slots, .depth = depth }, .{ .width = 128 });
        return;
    }
    e.dispatchIndirect(plan_ref.buf, plan_ref.off + ind_off, .{ .width = 128 });
    e.setPipeline(p.r2_8);
    bind(e, &.{ x_ref, desc, plan_ref, sums });
    e.setValue(a, 4);
    e.dispatchIndirect(plan_ref.buf, plan_ref.off + ind_off + 16, .{ .width = 128 });
}

/// Encode 4-SG/TG SwiGLU + act_quant + down prerotate shared by the scalar and MMA Apple9 h5 MCG lanes.
pub fn encodeA9H5SwigluPreRotate(p: *const A9H5Pipelines, e: mtl.ComputeEncoder, gu_sums_gate: Ref, gu_sums_up: Ref, wts: anytype, picks: Ref, t: Tables, rotated: Ref, expert_width: u32, n_slots: u32, limit: f32) void {
    const g = swigluPreRotateGrid(expert_width, n_slots);
    e.setPipeline(p.swiglu_prerotate);
    bind(e, &.{ gu_sums_gate, gu_sums_up, asRef(wts), picks, t.gate, t.down, rotated });
    e.setValue(A9H5SwigluArgs{ .k = expert_width, .slots = n_slots, .experts = t.count, .act_quant = 1, .limit = limit, .weighted = 1 }, 7);
    e.dispatchGroups(.{ .width = g.grid_x, .height = g.grid_y }, .{ .width = g.threads });
}

/// Waves 4-7 after Wave 3 (closes Wave 3 with barrier): gate+up MMA -> SwiGLU+prerotate -> down MMA -> combpost.
pub fn hybridA9H5Finish(p: *const A9H5Pipelines, e: mtl.ComputeEncoder, hp: HybridA9H5Plan, t: Tables, picks: anytype, wts: anytype, shared_down: anytype, out: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool, hc: ?x3_fast.encode.HcPost) void {
    const pk = asRef(picks);
    const out_r = asRef(out);
    e.barrier();
    dispatchA9H5Matmul(p, e, hp.scratch, t.gate, pk, hp.plan_ref, hp.gu_sums_gate, .{ .k = hidden, .n = expert_width, .slots = hp.slots, .experts = t.count, .direct = @intFromBool(hp.direct), .is_down = 0, .x_slot_stride = @as(u64, hp.slots) * hidden, .y_slot_stride = @as(u64, hp.slots) * expert_width }, @offsetOf(A9H5Plan, "ind_gu"), 2);
    e.barrier();
    encodeA9H5SwigluPreRotate(p, e, hp.gu_sums_gate, hp.gu_sums_up, wts, pk, t, hp.scratch, expert_width, hp.slots, limit);
    e.barrier();
    dispatchA9H5Matmul(p, e, hp.scratch, t.down, pk, hp.plan_ref, hp.dn_sums, .{ .k = expert_width, .n = hidden, .slots = hp.slots, .experts = t.count, .direct = @intFromBool(hp.direct), .is_down = 1, .x_slot_stride = 0, .y_slot_stride = 0 }, @offsetOf(A9H5Plan, "ind_dn"), 1);
    e.barrier();
    e.setPipeline(p.combpost);
    bind(e, &.{ hp.dn_sums, if (has_shared) asRef(shared_down) else out_r, pk, t.down, out_r });
    e.setValue(A9H5CombArgs{ .rows = rows, .n = hidden, .picks = topk, .experts = t.count, .shared_stride = hidden, .y_stride = hidden, .has_shared = @intFromBool(has_shared), .has_hc = @intFromBool(hc != null) }, 5);
    if (hc) |h| {
        setView(e, h.res, 6);
        setView(e, h.post, 7);
        setView(e, h.comb, 8);
        setView(e, h.out, 9);
    } else for (6..10) |i| e.setBuffer(out_r.buf, out_r.off, i);
    e.setBuffer(hp.plan_ref.buf, hp.plan_ref.off, 10);
    e.dispatchGroups(.{ .width = hidden / 128, .height = rows }, .{ .width = 256 });
    e.barrier();
}

/// Complete standalone Apple9 h5 MCG routed MoE pass (used by FSR Part B and sequential fast fallback).
pub fn encodeA9H5Routed(p: *const A9H5Pipelines, e: mtl.ComputeEncoder, t: Tables, in: anytype, picks: anytype, wts: anytype, shared_down: anytype, out: anytype, scratch: anytype, rows: u32, hidden: u32, expert_width: u32, topk: u32, limit: f32, has_shared: bool, hc: ?x3_fast.encode.HcPost) !void {
    const hp = try hybridA9H5Start(p, e, t, in, picks, scratch, rows, hidden, expert_width, topk);
    hybridA9H5Finish(p, e, hp, t, picks, wts, shared_down, out, rows, hidden, expert_width, topk, limit, has_shared, hc);
}
