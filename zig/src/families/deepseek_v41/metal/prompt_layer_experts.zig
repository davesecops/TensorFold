//! Prompt routed-expert dispatch helpers split from `prompt_layer.zig` to keep both files under 600 lines.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const ps = @import("prompt_scratch.zig");

const ex = pipelines.experts;
const xm = pipelines.xmma;
const cv = ctx_.cv;

/// Routed experts of rows [o, b) on Metal 4 NAX grouped TFQ kernels (R > 64) or decode kernels.
pub fn expertsTfq6(x: anytype, e: mtl.ComputeEncoder, o: u32, m: *const @import("weights_tfq6.zig").Layer) !void {
    const tp = if (x.p.tfq6) |*q| q else return error.TfqPipelinesMissing;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const R = x.b - o;
    if (pipelines.tfq6.canUsePrefillNax(m, R, tp)) {
        const call: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodePrefillTiles(tp, e, route, s.xtiles);
        e.barrier();
        if (x.stop == .xe_plan) return error.Stopped;
        pipelines.tfq6.encodePrefillGuNax(tp, e, m, x.at(s.hq2, o, 2 * H), route, s.xtiles, s.act, call, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_up) return error.Stopped;
        pipelines.tfq6.encodePrefillDownNax(tp, e, m, s.xtiles, s.act, s.eout, call, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_down) return error.Stopped;
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, call);
        e.barrier();
        return;
    }
    const step: u32 = 512;
    var t = o;
    while (t < x.b) : (t += step) {
        const call: ex.Call = .{ .rows = @min(step, x.b - t), .k = H, .n = W, .experts = c.experts };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        pipelines.tfq6.encodeRouted(tp, e, m, x.at(s.hq2, t, 2 * H), route, s.tfq6, s.eout, call, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) on the decode row kernels, ps.expert_rows a launch.
pub fn expertsLoop(x: anytype, e: mtl.ComputeEncoder, o: u32, table: ex.Ref, ep: *const ex.Pipelines) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    var t = o;
    while (t < x.b) : (t += ps.expert_rows) {
        const call: ex.Call = .{ .rows = @min(ps.expert_rows, x.b - t), .k = H, .n = W, .experts = c.experts };
        try ex.check(call);
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        ex.up(ep, e, cv(ex.Ref, x.at(s.hn2, t, 2 * H)), table, route, cv(ex.Ref, s.act), call);
        e.barrier();
        ex.down(ep, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
}

/// Routed experts of rows [o, b) in one grouped MXFP4 pass: plan, tiles, act_quant, gate and up, down, combine.
pub fn expertsMma(x: anytype, e: mtl.ComputeEncoder, o: u32, table: ex.Ref, xp: *const xm.Pipelines) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    ex.plan(&x.p.experts, e, route, dcall);
    xm.quant(xp, e, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
    e.barrier();
    xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
    e.barrier();
    if (x.stop == .xe_plan) return error.Stopped;
    xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
    e.barrier();
    if (x.stop == .xe_up) return error.Stopped;
    xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    e.barrier();
    if (x.stop == .xe_down) return error.Stopped;
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
}
