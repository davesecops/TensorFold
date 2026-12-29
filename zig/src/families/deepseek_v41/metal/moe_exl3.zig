//! DeepSeek-V4.1 EXL3 MoE: fast Metal 3.2 indirect MoE + epilogues + gate_fast, or exact TwoSum fallback.
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const moe = @import("moe.zig");

const Ctx = ctx_.Ctx;
const g = pipelines.glue;
const ex = pipelines.experts;
const f = pipelines.fused;
const lane = pipelines.exl3;
const xe = @import("experts_exl3.zig");
const s_h5 = @import("exl3_scalar_h5_lane.zig");
const diag = @import("exl3_routed_diag.zig");
const gf = pipelines.gate_fast;
const cv = ctx_.cv;
const xx = lane.exact_dense;

/// moe.zig's `encodeWith` on the trellises: each expert reads act_quant(x), as the shared FP8 expert does.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, m: *const weights.X3, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);
    // the routed combine writes mout and, in the same launch, glue's hc_post of it into j.out
    const hc: lane.HcPost = .{ .res = xv(j.res), .post = xv(j.post), .comb = xv(j.comb), .out = xv(j.out) };

    if (p.ozakiMoeSmall()) |om_s| {
        const oml = lane.ozaki_moe_lane;
        if (oml.classify(m.experts, c.hidden, c.expert_width, sh.topk)) |kinds| {
            diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundOzakiSmall(R, kinds.gu, kinds.dn), p.apple9_fast, true);
            if (p.exact == null) if (p.ozakiSmall()) |oz_s| if (oml.decodeOverlapLayoutOk(m.m.shared[0], m.m.shared[2], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk)) {
                const sv = try oml.decodeSharedViews(m.m.shared[0], m.m.shared[1], R, c.hidden, c.expert_width, sh.topk, s.x3);
                try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
                ex.use(e, w.backing());
                errdefer oz_s.clearSharedEpochs();
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[0], s.hq2, sv.sg, R, 0, true);
                _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[2], s.hq2, sv.su, R, 1, true);
                e.barrier();
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                try oml.decodeSharedSwiglu(oz_s, e, m.m.shared[0], m.m.shared[2], s.hq2, sv.sg, sv.su, s.sact, s.sactq, R, c.swiglu_limit);
                e.barrier();
                try oml.decodeRestPostKinds(oz_s, om_s, e, m.m.shared[0], m.m.shared[2], m.m.shared[1], m.experts, s.hq2, s.picks, s.wts, s.sact, s.sactq, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc, kinds);
                return;
            };
            try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
            try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
            if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
            g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
            e.barrier();
            try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
            ex.use(e, w.backing());
            try oml.decodeSequentialPost(om_s, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            return;
        }
    }

    if (p.fast) |*fp| {
        if (lane.canFastExperts(m.experts, c.hidden, c.expert_width, sh.topk, R)) {
            const gate_args: gf.Args = .{
                .rows = R,
                .k = c.hidden,
                .n = sh.experts,
                .x_stride = c.hidden,
                .bf16_w = 1,
            };
            const avail = s.x3.buf.length() -| s.x3.off;
            const a9_lane = s_h5.selectApple9H5Lane(p.a9_h5_moe != null, s.x3.off, m.experts, c.hidden, c.expert_width, sh.topk, R, avail, fp.prefer_moe128);
            if (a9_lane == .none and lane.fastDecodeEligible(p, m.m.shared[0], m.m.shared[2], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk)) {
                const oz_gu = p.ozakiSmall() != null and lane.x3_oz.small.eligible(m.m.shared[0], R) and lane.x3_oz.small.eligible(m.m.shared[2], R);
                // Wave 1: layer mixSums (already encoded) + gate + shared w1/w3 rotate (Apple9) or w1 sums.
                const sv = try lane.fastDecodeSharedViews(m.m.shared[0], m.m.shared[1], s.x3, R, c.hidden, c.expert_width, sh.topk);
                const a9_shared = !oz_gu and p.apple9_fast and lane.fastDecodeSharedApple9(p, m.m.shared[0], m.m.shared[2], R);
                gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
                ex.use(e, w.backing());
                if (a9_shared) {
                    try lane.fastDecodeSharedRotate(p, e, m.m.shared[0], m.m.shared[2], s.hq2, sv, R);
                } else {
                    _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[0], s.hq2, sv.sg, R, 0, oz_gu);
                }
                e.barrier();

                // Wave 2: mix finish + route + concurrent shared w1/w3 sums (Apple9) or w3 sums.
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                if (a9_shared) {
                    try lane.fastDecodeSharedSums(p, e, m.m.shared[0], m.m.shared[2], sv, R);
                } else {
                    _ = try lane.fastDecodeSumsStart(p, e, m.m.shared[2], s.hq2, sv.su, R, 1, oz_gu);
                }
                e.barrier();

                if (lane.moeFastDecodeRestPost(p, e, m.m.shared[0], m.m.shared[2], m.m.shared[1], m.experts, s.hq2, s.picks, s.wts, s.sact, s.sactq, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc)) {
                    diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundFastDecode(R, c.hidden, c.expert_width, sh.topk, m.experts.h5_mcg), p.apple9_fast, false);
                } else |err| switch (err) {
                    error.ScratchTooSmall, error.UnsupportedExl3FastDecode => {
                        try lane.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                        try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                        diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundExpertsFast(fp.prefer_moe128, fp.apple9 != null, m.experts.h5_mcg, m.experts.no_mul1, R, c.hidden, c.expert_width, sh.topk, avail), p.apple9_fast, false);
                        try lane.expertsFastPost(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    },
                    else => return err,
                }
            } else {
                gf.encode(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
                try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
                if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
                g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
                e.barrier();
                try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
                ex.use(e, w.backing());
                switch (a9_lane) {
                    .scalar_h5 => {
                        diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundScalarH5(R), p.apple9_fast, false);
                        try s_h5.encodeRouted(fp, &p.a9_h5_moe.?, e, m.experts, s.hq2, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                        return;
                    },
                    .a9_h5_mma => {
                        diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundA9H5(R), p.apple9_fast, false);
                        try xe.encodeA9H5Routed(&p.a9_h5_moe.?, e, m.experts, s.hq2, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                        return;
                    },
                    .none => {},
                }
                diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundExpertsFast(fp.prefer_moe128, fp.apple9 != null, m.experts.h5_mcg, m.experts.no_mul1, R, c.hidden, c.expert_width, sh.topk, avail), p.apple9_fast, false);
                try lane.expertsFastPost(fp, e, s.hq2, m.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
            }
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try xx.gateUp(p, e, m.m.shared[0], m.m.shared[2], s.hq2, s.sact, s.sactq, R, c.swiglu_limit, s.x3);
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    e.barrier();
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    e.barrier();
    diag.logBoundDispatch(@intFromPtr(p), "full", 0, R, m.experts, diag.boundExact(p.experts.lean), p.apple9_fast, false);
    try lane.experts(p, e, s.hq2, m.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
    try x.x3Proj(e, m.m.shared[1], s.sactq, s.sout, false);
    moe.join(x, e, sh, j, call);
}

fn xv(r: ctx_.Ref) @FieldType(lane.HcPost, "res") {
    return .{ .buffer = r.buf, .offset = r.off };
}

/// Hybrid decode MoE: native FP8 shared expert overlapped with EXL3 routed experts (`TF_DSV41_HYBRID_EXL3_DIR`).
pub fn encodeHybrid(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, sh: moe.Shape, j: moe.Join, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);
    const hc: lane.HcPost = .{ .res = xv(j.res), .post = xv(j.post), .comb = xv(j.comb), .out = xv(j.out) };

    // Hoist Arm C (h5/h6 mul1 small-row Ozaki) above p.fast/canFastExperts so TF_EXL3_FAST=0 and r=1..21 work.
    if (p.ozakiMoeSmall()) |om_s| {
        const oml = lane.ozaki_moe_lane;
        if (oml.classify(r.experts, c.hidden, c.expert_width, sh.topk)) |kinds| {
            diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundOzakiSmall(R, kinds.gu, kinds.dn), p.apple9_fast, true);
            const gate_args: gf.Args = .{ .rows = R, .k = c.hidden, .n = sh.experts, .x_stride = c.hidden, .bf16_w = 1 };
            gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
            try moe.sharedUp(x, e, w, s.hq2);
            ex.use(e, w.backing());
            e.barrier();
            if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
            g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
            f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
            e.barrier();
            const avail = s.x3.buf.length() -| s.x3.off;
            if (s.x3.off % 16 == 0 and oml.hybridOverlapEligible(R, c.hidden, c.expert_width, sh.topk, avail)) {
                try oml.decodeHybridStart(om_s, e, s.hq2, r.experts, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk, kinds);
                try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                oml.decodeHybridFinish(om_s, e, r.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc, kinds);
            } else {
                try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                e.barrier();
                try oml.decodeSequentialPost(om_s, e, s.hq2, r.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            }
            return;
        }
    }

    if (p.fast) |*fp| {
        if (lane.canFastExperts(r.experts, c.hidden, c.expert_width, sh.topk, R)) {
            const gate_args: gf.Args = .{
                .rows = R,
                .k = c.hidden,
                .n = sh.experts,
                .x_stride = c.hidden,
                .bf16_w = 1,
            };
            // Wave 1: gate_fast + native FP8 shared w1/w3 + mark EXL3 backing buffers readable.
            gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
            try moe.sharedUp(x, e, w, s.hq2);
            ex.use(e, w.backing());
            e.barrier();

            // Wave 2: hc mix finish + route + native shared SwiGLU.
            if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
            g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
            f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
            e.barrier();

            // Wave 3+: Wave 4 Apple9 scalar h5 MCG (default), Arm A MMA fallback, or Arm B walk.
            const avail = s.x3.buf.length() -| s.x3.off;
            switch (s_h5.selectApple9H5Lane(p.a9_h5_moe != null, s.x3.off, r.experts, c.hidden, c.expert_width, sh.topk, R, avail, fp.prefer_moe128)) {
                .scalar_h5 => {
                    diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundScalarH5(R), p.apple9_fast, false);
                    const hp = try s_h5.hybridStart(fp, &p.a9_h5_moe.?, e, r.experts, s.hq2, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk);
                    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                    s_h5.hybridFinish(fp, &p.a9_h5_moe.?, e, hp, r.experts, s.picks, s.wts, s.sout, s.mout, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    return;
                },
                .a9_h5_mma => {
                    diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundA9H5(R), p.apple9_fast, false);
                    const hp = try xe.hybridA9H5Start(&p.a9_h5_moe.?, e, r.experts, s.hq2, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk);
                    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                    xe.hybridA9H5Finish(&p.a9_h5_moe.?, e, hp, r.experts, s.picks, s.wts, s.sout, s.mout, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    return;
                },
                .none => {},
            }
            const x3_dec = @import("exl3_decode_lane.zig");
            if (try x3_dec.hybridRoutedStart(fp, e, r.experts, s.hq2, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk)) |hp| {
                diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundHybridRouted(hp, c.hidden, c.expert_width, r.experts.h5_mcg), p.apple9_fast, false);
                try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                x3_dec.hybridRoutedFinish(fp, e, hp, r.experts, s.picks, s.wts, s.sout, s.mout, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            } else {
                diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundExpertsFast(fp.prefer_moe128, fp.apple9 != null, r.experts.h5_mcg, r.experts.no_mul1, R, c.hidden, c.expert_width, sh.topk, avail), p.apple9_fast, false);
                try x.proj(e, s.sactq, w.shared[1], s.sout, false);
                e.barrier();
                try lane.expertsFastPost(fp, e, s.hq2, r.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
            }
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try moe.sharedUp(x, e, w, s.hq2);
    e.barrier();
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
    e.barrier();
    diag.logBoundDispatch(@intFromPtr(p), "hybrid", 1, R, r.experts, diag.boundExact(p.experts.lean), p.apple9_fast, false);
    try lane.experts(p, e, s.hq2, r.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
    moe.join(x, e, sh, j, call);
}

/// Hybrid EXL3 FSR decode Part A: gate + route (writes s.picks/s.wts) and native shared expert (writes s.sout).
/// Caller commits and waits after this, reads s.picks, calls fsr.ensureLayer(w.layer, picks), then runs Part B.
pub fn encodeHybridFsrPartA(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, sh: moe.Shape, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);

    if (p.fast != null and lane.canFastExperts(r.experts, c.hidden, c.expert_width, sh.topk, R)) {
        const gate_args: gf.Args = .{
            .rows = R,
            .k = c.hidden,
            .n = sh.experts,
            .x_stride = c.hidden,
            .bf16_w = 1,
        };
        gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
        try moe.sharedUp(x, e, w, s.hq2);
        e.barrier();

        if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
        g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
        f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
        e.barrier();

        try x.proj(e, s.sactq, w.shared[1], s.sout, false);
        return;
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    try moe.sharedUp(x, e, w, s.hq2);
    e.barrier();
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
}

/// INNOV-48/44 Decode Overlap Part A (route-only): computes gate logits + route picks + mixFinish,
/// stopping immediately so GPU can signal MTLSharedEvent and launch `encodeHybridFsrShared` concurrently
/// with CPU `fsr.ensureLayer` (strict 0-ULP identical to `encodeHybridFsrPartA`).
pub fn encodeHybridFsrPartARouteOnly(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, sh: moe.Shape, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const rt = @import("non_bos_guard.zig").decode(x, w);

    if (p.fast != null and lane.canFastExperts(r.experts, c.hidden, c.expert_width, sh.topk, R)) {
        const gate_args: gf.Args = .{
            .rows = R,
            .k = c.hidden,
            .n = sh.experts,
            .x_stride = c.hidden,
            .bf16_w = 1,
        };
        gf.encodeNoBarrier(&x.p.gate_fast, e, cv(gf.Ref, s.hn2), cv(gf.Ref, w.gate_w), cv(gf.Ref, s.logits), gate_args);
        e.barrier();
        if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
        g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
        return;
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    try g.mv(&x.p.glue, e, s.hn2, w.gate_w, s.logits, R, c.hidden, sh.experts, true);
    e.barrier();
    if (fin) |mx| f.mixFinish(&x.p.fused, e, mx, R);
    g.route(sh.route, e, rt, R, sh.topk, c.routed_scale);
}

/// INNOV-48/44 Decode Overlap Shared CB: runs native resident shared expert (w1/w3 -> SwiGLU -> w2 -> s.sout)
/// concurrently on GPU while CPU executes `fsr.ensureLayer` (disjoint from s.picks, r.table, and pool.slabs).
pub fn encodeHybridFsrShared(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    try moe.sharedUp(x, e, w, s.hq2);
    e.barrier();
    f.swiglu(&x.p.fused, e, cv(f.Ref, s.sg), cv(f.Ref, s.su), cv(f.Ref, s.sact), cv(f.Ref, s.sactq), R * c.expert_width, c.swiglu_limit);
    e.barrier();
    try x.proj(e, s.sactq, w.shared[1], s.sout, false);
}

/// Hybrid EXL3 FSR decode Part B (after fsr.ensureLayer patched r.table): EXL3 routed experts + combine + hcpost.
pub fn encodeHybridFsrPartB(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, sh: moe.Shape, j: moe.Join) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const hc: lane.HcPost = .{ .res = xv(j.res), .post = xv(j.post), .comb = xv(j.comb), .out = xv(j.out) };

    if (p.ozakiMoeSmall()) |om_s| {
        const oml = lane.ozaki_moe_lane;
        if (oml.classify(r.experts, c.hidden, c.expert_width, sh.topk)) |kinds| {
            ex.use(e, w.backing());
            diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundOzakiSmall(R, kinds.gu, kinds.dn), p.apple9_fast, true);
            try oml.decodeSequentialPost(om_s, e, s.hq2, r.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            return;
        }
    }

    if (p.fast) |*fp| {
        if (lane.canFastExperts(r.experts, c.hidden, c.expert_width, sh.topk, R)) {
            ex.use(e, w.backing());
            const avail = s.x3.buf.length() -| s.x3.off;
            switch (s_h5.selectApple9H5Lane(p.a9_h5_moe != null, s.x3.off, r.experts, c.hidden, c.expert_width, sh.topk, R, avail, fp.prefer_moe128)) {
                .scalar_h5 => {
                    diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundScalarH5(R), p.apple9_fast, false);
                    try s_h5.encodeRouted(fp, &p.a9_h5_moe.?, e, r.experts, s.hq2, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    return;
                },
                .a9_h5_mma => {
                    diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundA9H5(R), p.apple9_fast, false);
                    try xe.encodeA9H5Routed(&p.a9_h5_moe.?, e, r.experts, s.hq2, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
                    return;
                },
                .none => {},
            }
            const x3_dec = @import("exl3_decode_lane.zig");
            if (try x3_dec.hybridRoutedStart(fp, e, r.experts, s.hq2, s.picks, s.x3, R, c.hidden, c.expert_width, sh.topk)) |hp| {
                diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundHybridRouted(hp, c.hidden, c.expert_width, r.experts.h5_mcg), p.apple9_fast, false);
                x3_dec.hybridRoutedFinish(fp, e, hp, r.experts, s.picks, s.wts, s.sout, s.mout, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, hc);
            } else {
                diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundExpertsFast(fp.prefer_moe128, fp.apple9 != null, r.experts.h5_mcg, r.experts.no_mul1, R, c.hidden, c.expert_width, sh.topk, avail), p.apple9_fast, false);
                try lane.expertsFastPost(fp, e, s.hq2, r.experts, s.picks, s.wts, s.sout, s.mout, s.x3, R, c.hidden, c.expert_width, sh.topk, c.swiglu_limit, true, hc);
            }
            return;
        }
    }

    const call: ex.Call = .{ .rows = R, .k = c.hidden, .n = c.expert_width, .experts = sh.experts, .topk = sh.topk };
    try ex.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, s.picks), .weights = cv(ex.Ref, s.wts), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    ex.use(e, w.backing());
    ex.plan(&x.p.experts, e, route, call);
    e.barrier();
    diag.logBoundDispatch(@intFromPtr(p), "hybrid-fsr", 2, R, r.experts, diag.boundExact(p.experts.lean), p.apple9_fast, false);
    try lane.experts(p, e, s.hq2, r.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
    moe.join(x, e, sh, j, call);
}
