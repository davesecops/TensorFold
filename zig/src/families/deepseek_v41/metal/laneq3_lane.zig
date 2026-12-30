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

/// Hybrid decode MoE (r=1..16): token H128 + gate + shared + indirect W13/W2; caller runs moe.joinWith next.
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
    const signs_w13: lq3.Ref = .{ .buf = lq.table, .off = lq.signs_w13_off };
    const signs_w2: lq3.Ref = .{ .buf = lq.table, .off = lq.signs_w2_off };

    // Wave 1: gate logits + native shared w1/w3 + token-level K-H128 on ONLY R input tokens (R <= 16).
    const gate_args: gf.Args = .{ .rows = R, .k = H, .n = experts_n, .x_stride = H, .bf16_w = 1 };
    gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
    try shared_up(x, e, w, s.hq2);
    var sc = s.laneq3;
    if (lp.k_h128 != null) {
        lq3.encodeRotate(lp, e, cv(lq3.Ref, s.hq2), signs_w13, sc.x_rot, R, H);
    } else {
        sc.x_rot = cv(lq3.Ref, s.hq2);
        sc.act_rot = cv(lq3.Ref, s.act);
    }
    ex.use(e, w.backing());
    e.barrier();

    // Wave 2: hc mixFinish + route + native shared SwiGLU.
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(route_pipe, e, rt, R, topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * W, c.swiglu_limit);
    e.barrier();

    // Wave 3: 1-TG GPU bucket planner (r1/r2/r4/r8, slicing >8 hits) produces the indirect grid.
    lq3.encodePlan(lp, e, cv(lq3.Ref, s.picks), cv(lq3.Ref, s.wts), cv(lq3.Ref, s.plan[3]), sc, R, topk, experts_n, H, W, false);
    e.barrier();

    // Wave 4: shared down reads sactq and writes sout, disjoint from routed W13.
    // Submit both on the concurrent encoder after the planner's indirect-args barrier.
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
    lq3.encodeW13(lp, e, lq, sc, cv(lq3.Ref, s.wts), cv(lq3.Ref, s.act), H, W, topk, c.swiglu_limit, false);
    e.barrier();

    // Wave 5: K-H128 rotation on R * topk active routed activations (s.act -> act_rot).
    if (lp.k_h128 != null) {
        lq3.encodeRotate(lp, e, cv(lq3.Ref, s.act), signs_w2, sc.act_rot, R * topk, W);
        e.barrier();
    }

    // Wave 6: Metal 9 Opt indirect W2 -> s.eout (bf16).
    lq3.encodeW2(lp, e, lq, sc, cv(lq3.Ref, s.eout), H, W, topk, false);
    e.barrier();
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
    const signs_w13: lq3.Ref = .{ .buf = lq.table, .off = lq.signs_w13_off };
    const signs_w2: lq3.Ref = .{ .buf = lq.table, .off = lq.signs_w2_off };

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

        var sc = s.laneq3;
        if (lp.k_h128 != null) {
            lq3.encodeRotate(lp, e, cv(lq3.Ref, hq2_ref), signs_w13, sc.x_rot, rows, H);
        } else {
            sc.x_rot = cv(lq3.Ref, hq2_ref);
            sc.act_rot = cv(lq3.Ref, s.act);
        }
        lq3.encodePlan(lp, e, cv(lq3.Ref, picks_ref), cv(lq3.Ref, wts_ref), cv(lq3.Ref, s.plan[3]), s.laneq3, rows, K, c.experts, H, W, mma_here);
        e.barrier();

        // Shared down covers the full prompt once, alongside the first routed W13 tile wave.
        if (gpu_shared and t == o) try x.proj(e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), x.b - o);
        lq3.encodeW13(lp, e, lq, sc, cv(lq3.Ref, wts_ref), cv(lq3.Ref, s.act), H, W, K, c.swiglu_limit, mma_here);
        e.barrier();

        if (lp.k_h128 != null) {
            lq3.encodeRotate(lp, e, cv(lq3.Ref, s.act), signs_w2, sc.act_rot, rows * K, W);
            e.barrier();
        }

        lq3.encodeW2(lp, e, lq, sc, cv(lq3.Ref, s.eout), H, W, K, mma_here);
        e.barrier();

        const dcall: ex.Call = .{ .rows = rows, .k = H, .n = W, .experts = c.experts, .topk = K };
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
