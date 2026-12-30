//! LaneQ Metal 3.2/4.0 routed MoE pipelines, scratch layout, and indirect dispatch encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const weights_lq3 = @import("weights_laneq3.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const mma_bm: u32 = 32;
pub const mma_min_hits: u32 = 8;
/// Exact threadgroup sizes matching `128 / S` in `laneq3p0_routed.metal` (`S={1,2,2,1}` for W13, `S=2` for W2).
pub const w13_threads = [4]u32{ 128, 64, 64, 128 };
pub const w2_threads = [4]u32{ 64, 64, 64, 64 };

/// Matches `Lq3Slot` in `laneq3p0_routed.metal` (80 bytes).
pub const Slot = extern struct {
    expert_idx: u32,
    num_hits: u32,
    out_base: u32,
    pad0: u32 = 0,
    token_ids: [8]u32,
    weights: [8]f32,
};

/// Matches `Lq3MmaTile` in `laneq3p0_routed.metal` (16 bytes).
pub const MmaTile = extern struct {
    expert_idx: u32,
    out_base: u32,
    num_hits: u32,
    pad0: u32 = 0,
};

const DispatchArgs = extern struct {
    N: u32,
    K: u32,
    bucket_idx: u32,
    pad0: u32 = 0,
    clamp_limit: f32,
    apply_act_quant: u32,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const KH128Args = extern struct {
    rows: u32,
    K: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const PlanArgs = extern struct {
    rows: u32,
    topk: u32,
    experts: u32,
    n_w13_blocks: u32,
    n_w2_blocks: u32,
    mma_min_hits: u32,
    mma_bm: u32,
    cap_slots_b0: u32,
    cap_slots_b1: u32,
    cap_slots_b2: u32,
    cap_slots_b3: u32,
    cap_mma_tiles: u32,
};

const MmaArgs = extern struct {
    N: u32,
    K: u32,
    topk: u32,
    pad0: u32 = 0,
    clamp_limit: f32,
    apply_act_quant: u32,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

comptime {
    if (@sizeOf(Slot) != 80) @compileError("Slot must be 80 bytes");
    if (@sizeOf(MmaTile) != 16) @compileError("MmaTile must be 16 bytes");
    if (@sizeOf(DispatchArgs) != 32) @compileError("DispatchArgs must be 32 bytes");
    if (@sizeOf(KH128Args) != 16) @compileError("KH128Args must be 16 bytes");
    if (@sizeOf(PlanArgs) != 48) @compileError("PlanArgs must be 48 bytes");
    if (@sizeOf(MmaArgs) != 32) @compileError("MmaArgs must be 32 bytes");
}

pub const Pipelines = struct {
    k_h128: ?mtl.Pipeline,
    plan: mtl.Pipeline,
    w13: [4]mtl.Pipeline,
    w2: [4]mtl.Pipeline,
    prefill_w13_mma: mtl.Pipeline,
    prefill_w2_mma: mtl.Pipeline,

    pub fn load(device: mtl.Device, format: weights_lq3.Format) !Pipelines {
        return switch (format) {
            .laneq3p0 => loadSource(device, sources.dsv41.laneq3p0_routed, "tf_dsv41_lq3"),
            .laneq2p6 => loadSource(device, sources.dsv41.laneq2p6_routed, "tf_dsv41_lq26"),
        };
    }

    fn loadSource(device: mtl.Device, text: []const u8, comptime prefix: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        p.k_h128 = if (comptime std.mem.eql(u8, prefix, "tf_dsv41_lq3")) try initChecked(device, lib, prefix ++ "_k_h128_bf16", 128) else null;
        errdefer if (p.k_h128) |k| k.deinit();
        p.plan = try initChecked(device, lib, "tf_dsv41_lq3_plan", 1024);
        errdefer p.plan.deinit();
        const w13_names = [4][]const u8{
            prefix ++ "_w13_r1", prefix ++ "_w13_r2", prefix ++ "_w13_r4", prefix ++ "_w13_r8",
        };
        const w2_names = [4][]const u8{
            prefix ++ "_w2_r1", prefix ++ "_w2_r2", prefix ++ "_w2_r4", prefix ++ "_w2_r8",
        };
        var n13: usize = 0;
        errdefer for (p.w13[0..n13]) |x| x.deinit();
        for (w13_names, 0..) |name, i| {
            p.w13[i] = try initChecked(device, lib, name, w13_threads[i]);
            n13 += 1;
        }
        var n2: usize = 0;
        errdefer for (p.w2[0..n2]) |x| x.deinit();
        for (w2_names, 0..) |name, i| {
            p.w2[i] = try initChecked(device, lib, name, w2_threads[i]);
            n2 += 1;
        }
        p.prefill_w13_mma = try initChecked(device, lib, prefix ++ "_prefill_w13_mma", 128);
        errdefer p.prefill_w13_mma.deinit();
        p.prefill_w2_mma = try initChecked(device, lib, prefix ++ "_prefill_w2_mma", 128);
        return p;
    }

    fn initChecked(device: mtl.Device, lib: mtl.Library, name: []const u8, req_threads: u32) !mtl.Pipeline {
        const pipe = try mtl.Pipeline.init(device, lib, name, false);
        errdefer pipe.deinit();
        if (pipe.simdWidth() != 32 or pipe.maxThreads() < req_threads) return error.UnsupportedLaneQSimd;
        return pipe;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.k_h128) |k| k.deinit();
        p.plan.deinit();
        for (p.w13) |x| x.deinit();
        for (p.w2) |x| x.deinit();
        p.prefill_w13_mma.deinit();
        p.prefill_w2_mma.deinit();
    }
};

pub const Caps = struct {
    b0: u32,
    b1: u32,
    b2: u32,
    b3: u32,
    mma: u32,
};

pub fn slotCaps(max_rows: u32, topk: u32, experts: u32) Caps {
    const p = max_rows * topk;
    return .{
        .b0 = @max(@min(p, experts), 1),
        .b1 = @max(@min(p / 2, experts), 1),
        .b2 = @max(@min(p / 3, experts), 1),
        .b3 = @max(p / 5 + experts, 1),
        .mma = @max(p / mma_min_hits + experts, 1),
    };
}

pub const ScratchRefs = struct {
    max_rows: u32 = 0,
    caps: Caps = .{ .b0 = 0, .b1 = 0, .b2 = 0, .b3 = 0, .mma = 0 },
    x_rot: Ref = undefined,
    act_rot: Ref = undefined,
    slots: [4]Ref = undefined,
    mma_tiles: Ref = undefined,
    indirect: Ref = undefined,
    counts: Ref = undefined,
    pairs: Ref = undefined,
};

/// Lays out LaneQ routed scratch buffers (all 256-byte aligned) inside `buf` starting at `off.*`.
pub fn layoutScratch(
    buf: mtl.Buffer,
    off: *usize,
    max_rows: u32,
    topk: u32,
    hidden: u32,
    expert_width: u32,
    experts: u32,
) ScratchRefs {
    const take = struct {
        fn f(b: mtl.Buffer, o: *usize, len: usize) Ref {
            const at = std.mem.alignForward(usize, o.*, 256);
            o.* = at + @max(len, 4);
            return .{ .buf = b, .off = at };
        }
    }.f;
    const r: usize = max_rows;
    const p: usize = r * topk;
    const caps = slotCaps(max_rows, topk, experts);
    return .{
        .max_rows = max_rows,
        .caps = caps,
        .x_rot = take(buf, off, r * hidden * 2),
        .act_rot = take(buf, off, p * expert_width * 2),
        .slots = .{
            take(buf, off, @as(usize, caps.b0) * @sizeOf(Slot)),
            take(buf, off, @as(usize, caps.b1) * @sizeOf(Slot)),
            take(buf, off, @as(usize, caps.b2) * @sizeOf(Slot)),
            take(buf, off, @as(usize, caps.b3) * @sizeOf(Slot)),
        },
        .mma_tiles = take(buf, off, @as(usize, caps.mma) * @sizeOf(MmaTile)),
        .indirect = take(buf, off, 10 * 16),
        .counts = take(buf, off, 5 * 4),
        .pairs = take(buf, off, p * 4),
    };
}

pub fn checkShape(rows: u32, k: u32, n: u32, experts: u32, topk: u32) !void {
    if (rows == 0 or k == 0 or (k & 127) != 0 or n == 0 or (n & 127) != 0) return error.BadLaneQShape;
    if (experts == 0 or experts > 1024 or topk == 0 or topk > 16) return error.BadLaneQShape;
}

/// Token / routed-activation K-only global +/-1 signs + 128-pt FWHT rotation.
pub fn encodeRotate(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x_in: Ref,
    signs: Ref,
    x_rot: Ref,
    rows: u32,
    k: u32,
) void {
    e.setPipeline(p.k_h128.?);
    e.setBuffer(x_in.buf, x_in.off, 0);
    e.setBuffer(signs.buf, signs.off, 1);
    e.setBuffer(x_rot.buf, x_rot.off, 2);
    e.setValue(KH128Args{ .rows = rows, .K = k }, 3);
    const gx = (k + 511) / 512;
    e.dispatchGroups(mtl.Size.of(gx, rows, 1), mtl.Size.of(128, 1, 1));
}

/// Deterministic GPU planner: buckets r1/r2/r4/r8 (slicing >8 hits) + optional MMA prefill tiles.
pub fn encodePlan(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    ids: Ref,
    wts: Ref,
    where: Ref,
    sc: ScratchRefs,
    rows: u32,
    topk: u32,
    experts: u32,
    hidden: u32,
    expert_width: u32,
    use_mma: bool,
) void {
    e.setPipeline(p.plan);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(wts.buf, wts.off, 1);
    e.setBuffer(sc.pairs.buf, sc.pairs.off, 2);
    e.setBuffer(where.buf, where.off, 3);
    for (0..4) |b| e.setBuffer(sc.slots[b].buf, sc.slots[b].off, 4 + b);
    e.setBuffer(sc.mma_tiles.buf, sc.mma_tiles.off, 8);
    e.setBuffer(sc.indirect.buf, sc.indirect.off, 9);
    e.setBuffer(sc.counts.buf, sc.counts.off, 10);
    e.setValue(PlanArgs{
        .rows = rows,
        .topk = topk,
        .experts = experts,
        .n_w13_blocks = expert_width / 32,
        .n_w2_blocks = hidden / 32,
        .mma_min_hits = if (use_mma) mma_min_hits else 0xFFFFFFFF,
        .mma_bm = mma_bm,
        .cap_slots_b0 = sc.caps.b0,
        .cap_slots_b1 = sc.caps.b1,
        .cap_slots_b2 = sc.caps.b2,
        .cap_slots_b3 = sc.caps.b3,
        .cap_mma_tiles = sc.caps.mma,
    }, 11);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// Fused W1+W3 + clamped SwiGLU + block-32 E4M3 act_quant across scalar buckets + optional MMA prefill.
pub fn encodeW13(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    lq: *const weights_lq3.Layer,
    sc: ScratchRefs,
    wts: Ref,
    act: Ref,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    clamp_limit: f32,
    use_mma: bool,
) void {
    e.useResource(sc.indirect.buf, 1);
    for (0..4) |b| {
        e.setPipeline(p.w13[b]);
        e.setBuffer(sc.x_rot.buf, sc.x_rot.off, 0);
        e.setBuffer(lq.table, 0, 1);
        e.setBuffer(sc.slots[b].buf, sc.slots[b].off, 2);
        e.setBuffer(sc.counts.buf, sc.counts.off, 3);
        e.setBuffer(act.buf, act.off, 4);
        e.setValue(DispatchArgs{
            .N = expert_width,
            .K = hidden,
            .bucket_idx = @intCast(b),
            .clamp_limit = clamp_limit,
            .apply_act_quant = 1,
        }, 5);
        e.dispatchIndirect(sc.indirect.buf, sc.indirect.off + b * 16, mtl.Size.of(w13_threads[b], 1, 1));
    }
    if (use_mma) {
        e.setPipeline(p.prefill_w13_mma);
        e.setBuffer(sc.x_rot.buf, sc.x_rot.off, 0);
        e.setBuffer(lq.table, 0, 1);
        e.setBuffer(sc.mma_tiles.buf, sc.mma_tiles.off, 2);
        e.setBuffer(sc.counts.buf, sc.counts.off, 3);
        e.setBuffer(sc.pairs.buf, sc.pairs.off, 4);
        e.setBuffer(wts.buf, wts.off, 5);
        e.setBuffer(act.buf, act.off, 6);
        e.setValue(MmaArgs{
            .N = expert_width,
            .K = hidden,
            .topk = topk,
            .clamp_limit = clamp_limit,
            .apply_act_quant = 1,
        }, 7);
        e.dispatchIndirect(sc.indirect.buf, sc.indirect.off + 8 * 16, mtl.Size.of(128, 1, 1));
    }
}

/// W2 down-projection across scalar buckets + optional MMA prefill into bf16 `eout`.
pub fn encodeW2(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    lq: *const weights_lq3.Layer,
    sc: ScratchRefs,
    eout: Ref,
    hidden: u32,
    expert_width: u32,
    topk: u32,
    use_mma: bool,
) void {
    e.useResource(sc.indirect.buf, 1);
    for (0..4) |b| {
        e.setPipeline(p.w2[b]);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 0);
        e.setBuffer(lq.table, 0, 1);
        e.setBuffer(sc.slots[b].buf, sc.slots[b].off, 2);
        e.setBuffer(sc.counts.buf, sc.counts.off, 3);
        e.setBuffer(eout.buf, eout.off, 4);
        e.setValue(DispatchArgs{
            .N = hidden,
            .K = expert_width,
            .bucket_idx = @intCast(b),
            .clamp_limit = 0.0,
            .apply_act_quant = 0,
        }, 5);
        e.dispatchIndirect(sc.indirect.buf, sc.indirect.off + (4 + b) * 16, mtl.Size.of(w2_threads[b], 1, 1));
    }
    if (use_mma) {
        e.setPipeline(p.prefill_w2_mma);
        e.setBuffer(sc.act_rot.buf, sc.act_rot.off, 0);
        e.setBuffer(lq.table, 0, 1);
        e.setBuffer(sc.mma_tiles.buf, sc.mma_tiles.off, 2);
        e.setBuffer(sc.counts.buf, sc.counts.off, 3);
        e.setBuffer(eout.buf, eout.off, 4);
        e.setValue(MmaArgs{
            .N = hidden,
            .K = expert_width,
            .topk = topk,
            .clamp_limit = 0.0,
            .apply_act_quant = 0,
        }, 5);
        e.dispatchIndirect(sc.indirect.buf, sc.indirect.off + 9 * 16, mtl.Size.of(128, 1, 1));
    }
}
