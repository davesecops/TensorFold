//! DeepSeek-V4.1 hybrid native-FP8 dense + LaneQ routed MoE decode and prefill dispatch.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const weights_lq3 = @import("weights_laneq3.zig");
const lq3 = @import("experts_laneq3.zig");
const pipelines = @import("pipelines.zig");
const cl = @import("calls.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const gf = pipelines.gate_fast;
const ex = pipelines.experts;
const f = pipelines.fused;
const cv = ctx_.cv;

/// Opt-out toggle `TF_DSV41_LANEQ_PREFILL_MMA` (default true; =0 forces exact scalar r{1,2,4,8} slices).
pub fn prefillMmaEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_LANEQ_PREFILL_MMA", true);
}

fn prepareInputs(lp: *const lq3.Pipelines, e: anytype, lq: *const weights_lq3.Layer, scratch: lq3.ScratchRefs, hq2: ctx_.Ref, act: ctx_.Ref, rows: u32, hidden: u32) lq3.ScratchRefs {
    var sc = scratch;
    if (lp.k_h128 != null) {
        lq3.encodeRotate(lp, e, cv(lq3.Ref, hq2), .{ .buf = lq.table, .off = lq.signs_w13_off }, sc.x_rot, rows, hidden);
    } else {
        sc.x_rot = cv(lq3.Ref, hq2);
        sc.act_rot = cv(lq3.Ref, act);
    }
    return sc;
}

/// The planner publishes indirect grids before the concurrent shared down and routed W13 wave.
fn encodeExpertWaves(
    x: anytype,
    e: anytype,
    lp: *const lq3.Pipelines,
    lq: *const weights_lq3.Layer,
    sc: lq3.ScratchRefs,
    picks: ctx_.Ref,
    wts: ctx_.Ref,
    call: ex.Call,
    mma: bool,
    shared: anytype,
) !void {
    const s = x.s;
    const rw = cv(lq3.Ref, wts);
    const act = cv(lq3.Ref, s.act);
    lq3.encodePlan(lp, e, cv(lq3.Ref, picks), rw, cv(lq3.Ref, s.plan[3]), sc, call.rows, call.topk, call.experts, call.k, call.n, mma);
    e.barrier();

    if (shared.enabled) try x.proj(e, shared.input, shared.matrix, shared.output, shared.mode);
    lq3.encodeW13(lp, e, lq, sc, rw, act, call.k, call.n, call.topk, x.c.swiglu_limit, mma);
    e.barrier();

    if (lp.k_h128 != null) {
        lq3.encodeRotate(lp, e, act, .{ .buf = lq.table, .off = lq.signs_w2_off }, sc.act_rot, call.rows * call.topk, call.n);
        e.barrier();
    }
    lq3.encodeW2(lp, e, lq, sc, cv(lq3.Ref, s.eout), call.k, call.n, call.topk, mma);
    e.barrier();
}

/// Hybrid decode MoE (r=1..16): optional token H128 + gate + shared + indirect W13/W2; caller runs moe.joinWith next.
pub fn encodeDecodeRouted(
    x: *const Ctx,
    e: mtl.ComputeEncoder,
    w: *const weights.Layer,
    lq: *const weights_lq3.Layer,
    route_pipe: mtl.Pipeline,
    experts_n: u32,
    topk: u32,
    fin: ?f.Mix,
    shared_up: anytype,
) !ex.Call {
    const lp = if (x.p.laneq3) |*q| q else return error.LaneQPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const H = c.hidden;
    const W = c.expert_width;
    const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = experts_n, .topk = topk };
    try ex.check(call);
    try lq3.checkShape(R, H, W, experts_n, topk);
    if (s.laneq3_buf == null or R > s.laneq3.max_rows) return error.LaneQScratchMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);

    // Wave 1: gate logits + native shared w1/w3 + optional K-H128 on R input tokens (R <= 16).
    const gate_args: gf.Args = .{ .rows = R, .k = H, .n = experts_n, .x_stride = H, .bf16_w = 1 };
    gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
    try shared_up(x, e, w, s.hq2);
    const sc = prepareInputs(lp, e, lq, s.laneq3, s.hq2, s.act, R, H);
    ex.use(e, w.backing());
    e.barrier();

    // Wave 2: hc mixFinish + route + native shared SwiGLU.
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(route_pipe, e, rt, R, topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * W, c.swiglu_limit);
    e.barrier();

    try encodeExpertWaves(x, e, lp, lq, sc, s.picks, s.wts, call, false, .{
        .enabled = true,
        .input = s.sactq,
        .matrix = w.shared[1],
        .output = s.sout,
        .mode = false,
    });
    return call;
}

/// Runs routed LaneQ experts over prompt rows [o, x.b) into `s.yr`, chunked to `s.laneq3.max_rows`.
fn encodePrefillRouted(
    x: anytype,
    e: mtl.ComputeEncoder,
    w: *const weights.Layer,
    lq: *const weights_lq3.Layer,
    o: u32,
    use_mma: bool,
    gpu_shared: bool,
) !void {
    const lp = if (x.p.laneq3) |*q| q else return error.LaneQPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    if (s.laneq3_buf == null or s.laneq3.max_rows == 0) return error.LaneQScratchMissing;
    const step = s.laneq3.max_rows;

    ex.use(e, w.backing());
    var t = o;
    while (t < x.b) : (t += step) {
        const rows = @min(step, x.b - t);
        try lq3.checkShape(rows, H, W, c.experts, K);
        const mma_here = use_mma and rows >= 16;
        const picks_ref = x.at(s.picks, t, 4 * K);
        const wts_ref = x.at(s.wts, t, 4 * K);
        const hq2_ref = x.at(s.hq2, t, 2 * H);
        const yr_ref = x.at(s.yr, t, 4 * H);

        const sc = prepareInputs(lp, e, lq, s.laneq3, hq2_ref, s.act, rows, H);
        const dcall: ex.Call = .{ .rows = rows, .k = H, .n = W, .experts = c.experts, .topk = K };
        // Shared down covers all prompt rows once, alongside the first W13 chunk.
        try encodeExpertWaves(x, e, lp, lq, sc, picks_ref, wts_ref, dcall, mma_here, .{
            .enabled = gpu_shared and t == o,
            .input = x.at(s.sactq, o, 2 * W),
            .matrix = w.shared[1],
            .output = x.at(s.sout, o, 2 * H),
            .mode = x.b - o,
        });
        const route: ex.Route = .{
            .ids = cv(ex.Ref, picks_ref),
            .weights = cv(ex.Ref, wts_ref),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, yr_ref), true, dcall);
        e.barrier();
    }
}

/// Hybrid prefill MoE (`R = 1..8192`): MMA (>=8 hits) + scalar tail (<8 hits), preserving ANE shared-expert overlap!
pub fn encodePrefill(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, lq: *const weights_lq3.Layer, o: u32, fused_norm: bool) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    const hq2 = x.at(s.hq2, o, 2 * H);
    const sout = x.at(s.sout, o, 2 * H);
    const mout = x.at(s.mout, o, 2 * H);
    const yr = x.at(s.yr, o, 4 * H);
    const use_mma = x.p.laneq3_prefill_mma and !x.expert_loop;

    // Wave 1: router gate logits + act_quant(hn2 -> hq2) when not already fused by prefill_fused.
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    if (!fused_norm) try cl.actqRows(x.p, e, hn2, hq2, R, H);
    e.barrier();

    // Dual-ANE shared-expert overlap (TF_DSV41_ANE_SHARED=1, AMX=0%): run shared on ANE beside GPU LaneQ.
    if (R >= 1536) if (x.worker) |worker| if (worker.ane_pool != null) if (x.ch) |ch| if (x.queue) |q| {
        g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
        try ch.handoff(q, worker, .{
            .run_experts = false,
            .striped = false,
            .layer = w.layer,
            .hq2_bf16 = @ptrCast(@alignCast(hq2.buf.contents() + hq2.off)),
            .sout_bf16 = @ptrCast(@alignCast(sout.buf.contents() + sout.off)),
            .R = R,
            .H = H,
            .W = W,
            .topk = K,
            .swiglu_limit = c.swiglu_limit,
        });
        try encodePrefillRouted(x, ch.e, w, lq, o, use_mma, false);
        try ch.resumeAfterHost(q);
        cl.join(x.p, ch.e, yr, sout, mout, R * H);
        ch.e.barrier();
        return;
    };

    // GPU-only path: overlap route with native FP8/BF16-lane shared w1/w3, then routed LaneQ, then join.
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    try x.proj(e, hq2, w.shared[0], x.at(s.sg, o, 2 * W), R);
    try x.proj(e, hq2, w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();

    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    e.barrier();

    try encodePrefillRouted(x, e, w, lq, o, use_mma, true);
    cl.join(x.p, e, yr, sout, mout, R * H);
    e.barrier();
}

test "laneq26 and laneq3 submit shared down beside routed W13 after the plan barrier" {
    const Trace = struct {
        events: [24]u8 = undefined,
        len: usize = 0,
        pub fn setPipeline(self: *@This(), p: mtl.Pipeline) void {
            self.events[self.len] = @intCast(@intFromPtr(p.id));
            self.len += 1;
        }
        pub fn barrier(self: *@This()) void {
            self.setPipeline(.{ .id = @ptrFromInt('|') });
        }
        pub fn setBuffer(_: *@This(), _: mtl.Buffer, _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn useResource(_: *@This(), _: mtl.Buffer, _: u32) void {}
        pub fn dispatchGroups(_: *@This(), _: mtl.Size, _: mtl.Size) void {}
        pub fn dispatchIndirect(_: *@This(), _: mtl.Buffer, _: usize, _: mtl.Size) void {}
    };
    const Ref = ctx_.Ref;
    const Fake = struct {
        s: struct { act: Ref, plan: [4]Ref, eout: Ref },
        c: struct { swiglu_limit: f32 = 10 } = .{},
        fn proj(_: @This(), e: *Trace, _: Ref, _: void, _: Ref, _: bool) !void {
            e.setPipeline(.{ .id = @ptrFromInt('S') });
        }
    };
    const buf = mtl.Buffer{ .id = @ptrFromInt(4096) };
    const r = Ref{ .buf = buf, .off = 24 };
    const x = Fake{ .s = .{ .act = .{ .buf = buf, .off = 48 }, .plan = @splat(r), .eout = r } };
    const lq = weights_lq3.Layer{ .table = buf, .payload = buf, .experts = 4, .hidden = 256, .expert_width = 128, .payload_bytes = 0, .signs_w13_off = 16, .signs_w2_off = 32 };
    var off: usize = 0;
    const scratch = lq3.layoutScratch(buf, &off, 32, 2, 256, 128, 4);
    const call = ex.Call{ .rows = 8, .k = 256, .n = 128, .experts = 4, .topk = 2 };
    for ([_]bool{ false, true }) |rot| {
        const lp = lq3.Pipelines{
            .k_h128 = if (rot) .{ .id = @ptrFromInt('R') } else null,
            .plan = .{ .id = @ptrFromInt('P') },
            .w13 = @splat(.{ .id = @ptrFromInt('A') }),
            .w2 = @splat(.{ .id = @ptrFromInt('B') }),
            .prefill_w13_mma = .{ .id = @ptrFromInt('G') },
            .prefill_w2_mma = .{ .id = @ptrFromInt('D') },
        };
        for ([_]bool{ false, true }) |mma| {
            var trace = Trace{};
            const sc = prepareInputs(&lp, &trace, &lq, scratch, r, x.s.act, call.rows, call.k);
            try std.testing.expectEqual(if (rot) scratch.x_rot.off else r.off, sc.x_rot.off);
            try std.testing.expectEqual(if (rot) scratch.act_rot.off else x.s.act.off, sc.act_rot.off);
            try encodeExpertWaves(x, &trace, &lp, &lq, sc, r, r, call, mma, .{ .enabled = true, .input = r, .matrix = {}, .output = r, .mode = false });
            const expected: []const u8 = if (rot)
                (if (mma) "RP|SAAAAG|R|BBBBD|" else "RP|SAAAA|R|BBBB|")
            else
                (if (mma) "P|SAAAAG|BBBBD|" else "P|SAAAA|BBBB|");
            try std.testing.expectEqualStrings(expected, trace.events[0..trace.len]);
        }
    }
}
