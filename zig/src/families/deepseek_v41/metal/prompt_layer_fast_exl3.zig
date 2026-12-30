//! Overlapped EXL3 & Hybrid-EXL3 prompt fast paths split from `prompt_layer_fast.zig` to keep both files <= 600 lines.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const weights_exl3 = @import("weights_exl3.zig");
const hetero = @import("hetero.zig");
const pchunk = @import("prompt_chunk.zig");
const pipelines = @import("pipelines.zig");
const kv = @import("kv.zig");
const ps = @import("prompt_scratch.zig");
const cl = @import("calls.zig");

const g = pipelines.glue;
const cp = pipelines.compress;
const ex = pipelines.experts;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

/// Overlapped EXL3 Apple9 attention (`w.x3 != null`, `apple9_fast`): batches dense EXL3 projections in `s.x3`.
pub fn attentionFastExl3(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: anytype, indexer_select: anytype, attn_core_out: anytype) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const xp = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    const xm_w = if (w.x3) |*m| m else return error.MissingProjection;
    const l = w.layer;
    const D = c.head_dim;
    const H = c.hidden;
    const k = rows.k;
    const o = rows.o;
    const nk = x.b - k;
    const no = x.b - o;
    const table = x.table(l);
    const pos = x.s.rec.pos;
    const region = &x.slot.regions[l];
    const nw = kv.windowSlots(c);
    const g0 = @max(k -| back, rows.wmin);
    const ratio = c.compressRatio(l);
    const do_comp = ratio > 0 and c.isKvSource(l) and rows.compress;
    const do_ix = no > 0 and ratio > 0 and c.isIndexSource(l);
    const QH = c.heads * D;
    const IX = c.index_heads * c.index_dim;
    const IXD = c.index_dim;
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    const cpos = if (do_comp) x.byRatio(s.rec.cpos, ratio, k) else undefined;
    const dest = if (do_comp) x.byRatio(s.rec.dest, ratio, k) else undefined;

    // Wave 1: actq(hn -> hq), pre-window scatter, comp inputs, ix_wp
    try cl.actqRows(x.p, e, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
    if (k > g0) g.scatter(gp, e, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.a), k - g0, D * 2, 1);
    if (do_ix) try x.mv(e, x.at(s.hn, o, 2 * H), w.ix_wp.?, x.at(s.ixw, o, 2 * c.index_heads), no, H, c.index_heads, false);
    if (do_comp) {
        if (ratio == 1) {
            if (xm_w.m.comp_wkv) |gx| try x.x3Proj(e, gx, x.at(s.hn, k, 2 * H), x.at(s.lat, k, 2 * D), nk, false) else try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.lat, k, 2 * D), nk, H, D, false);
        } else if (xm_w.m.comp_wkv != null and xm_w.m.comp_wgate != null) {
            try pipelines.exl3.projFastWave(xp, e, &.{
                .{ .m = xm_w.m.comp_wkv.?, .in = x.at(s.hn, k, 2 * H), .out = x.at(s.cf, k, 4 * D), .f32_out = true },
                .{ .m = xm_w.m.comp_wgate.?, .in = x.at(s.hn, k, 2 * H), .out = x.at(s.cg, k, 4 * D), .f32_out = true },
            }, nk, s.x3, false);
        } else {
            if (xm_w.m.comp_wkv) |gx| {
                try x.x3Proj(e, gx, x.at(s.hn, k, 2 * H), x.at(s.cf, k, 4 * D), nk, true);
                e.barrier();
            } else try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.cf, k, 4 * D), nk, H, D, true);
            if (xm_w.m.comp_wgate) |gx| try x.x3Proj(e, gx, x.at(s.hn, k, 2 * H), x.at(s.cg, k, 4 * D), nk, true) else try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wgate.?, x.at(s.cg, k, 4 * D), nk, H, D, true);
        }
    }
    e.barrier();

    // Wave 2: wkv + wq_a (batched when nk == no), comp pool2 (ratio>1) or comp_norm (ratio==1)
    if (do_comp) {
        if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        } else {
            cp.pool2(&x.p.compress, e, x.at(s.cf, k, 4 * D), x.at(s.cg, k, 4 * D), whole(region.carry.?), x.rec(pos, k), x.at(s.lat, k, 2 * D), nk, D);
        }
    }
    if (no > 0 and nk == no) {
        try pipelines.exl3.projFastWave(xp, e, &.{
            .{ .m = xm_w.m.wkv, .in = x.at(s.hq, k, 2 * H), .out = x.at(s.kv, k, 2 * D) },
            .{ .m = xm_w.m.wq_a, .in = x.at(s.hq, o, 2 * H), .out = x.at(s.qa, o, 2 * c.q_lora) },
        }, nk, s.x3, false);
    } else {
        try x.x3Proj(e, xm_w.m.wkv, x.at(s.hq, k, 2 * H), x.at(s.kv, k, 2 * D), nk, false);
        if (no > 0) {
            e.barrier();
            try x.x3Proj(e, xm_w.m.wq_a, x.at(s.hq, o, 2 * H), x.at(s.qa, o, 2 * c.q_lora), no, false);
        }
    }
    e.barrier();

    // Wave 3: kv_norm, q_norm, comp_norm (ratio>1) or ix_wk + rope(latr) (ratio==1)
    g.rmsnorm(gp, e, x.at(s.kv, k, 2 * D), w.kv_norm, x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    if (no > 0) try cl.normq(x.p, e, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    if (do_comp) {
        if (ratio == 1) {
            if (xm_w.m.ix_wk) |gx| try x.x3Proj(e, gx, x.at(s.latn, k, 2 * D), x.at(s.ik, k, 2 * IXD), nk, false) else try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        }
    }
    e.barrier();

    // Wave 4: rope(kvr), comp stage, wq_b + ix_wq_b
    try g.rope(gp, e, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D, @intCast(x.tables.positions));
    if (do_comp) {
        if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        } else {
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
            if (xm_w.m.ix_wk) |gx| {
                try x.x3Proj(e, gx, x.at(s.latn, k, 2 * D), x.at(s.ik, k, 2 * IXD), nk, false);
                e.barrier();
            } else try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
        }
    }
    if (no > 0 and do_ix) {
        try pipelines.exl3.projFastWave(xp, e, &.{
            .{ .m = xm_w.m.wq_b, .in = x.at(s.qrq, o, 2 * c.q_lora), .out = x.at(s.q, o, 2 * QH) },
            .{ .m = xm_w.m.ix_wq_b orelse return error.MissingProjection, .in = x.at(s.qrq, o, 2 * c.q_lora), .out = x.at(s.ixq, o, 2 * IX) },
        }, no, s.x3, false);
    } else if (no > 0) {
        try x.x3Proj(e, xm_w.m.wq_b, x.at(s.qrq, o, 2 * c.q_lora), x.at(s.q, o, 2 * QH), no, false);
    }
    e.barrier();

    // Wave 5: actq(lin), rope(qrope), rope(ixqr), comp stage
    try cl.actqRows(x.p, e, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), nk, D);
    if (no > 0) try g.rope(gp, e, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D, @intCast(x.tables.positions));
    if (do_ix) try g.rope(gp, e, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(pos, o), table, no, c.index_heads, IXD, @intCast(x.tables.positions));
    if (do_comp) {
        if (ratio == 1) {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        }
    }
    e.barrier();

    // Wave 6: scatter(window), fp4pack(ixq), comp stage
    const m = @min(nk, nw);
    g.scatter(gp, e, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    if (do_ix) cp.fp4pack(&x.p.compress, e, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), no, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    if (do_comp) {
        if (ratio == 1) {
            const keys = kv.keysRef(region);
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        } else {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    if (do_comp and ratio > 1) {
        const keys = kv.keysRef(region);
        cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        e.barrier();
    }
    if (no == 0) return;
    if (do_ix) try indexer_select(x, e, w, ratio, o);
    try attn_core_out(x, e, w, ratio, o);
}

/// Overlapped hybrid prompt MoE: native FP8/BF16-lane shared expert + EXL3 routed experts (`TF_DSV41_HYBRID_EXL3_DIR`).
pub fn moeFastHybridExl3(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const weights_exl3.Routed, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);

    // Wave 1: gate logits + actq(hn2 -> hq2).
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();

    // Dynamic FSR exact-picks overlap path (INNOV-44 + INNOV-43 ANE):
    if (r.fsr) |pool| {
        if (!pool.isPinned(w.layer) and pool.prefill_overlap and c.experts <= pool.dynSlots()) {
            const ch = x.ch orelse return error.MissingPromptChunk;
            const q = x.queue orelse return error.MissingPromptChunk;
            g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
            ch.close();
            try ch.flush();
            const picks_base: [*]const u32 = @ptrCast(@alignCast(s.picks.buf.contents() + x.at(s.picks, o, 4 * K).off));

            const ane_pool = if (R >= 512) (if (x.worker) |wk| wk.ane_pool else null) else null;
            if (ane_pool) |ap| {
                const hq2_ref = x.at(s.hq2, o, 2 * H);
                const sout_ref = x.at(s.sout, o, 2 * H);
                const hq2_ptr: [*]const u16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off));
                const sout_ptr: [*]u16 = @ptrCast(@alignCast(sout_ref.buf.contents() + sout_ref.off));
                const started = ap.start(w.layer, hq2_ptr, sout_ptr, R);
                if (!started) return error.PromptOffloadFailed;
                const ensure_res = pool.ensureLayer(w.layer, picks_base[0 .. @as(usize, R) * K]);
                const ane_failed = ap.wait();
                try ensure_res;
                if (ane_failed) return error.PromptOffloadFailed;
            } else {
                ch.open(q);
                try x.proj(ch.e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R);
                try x.proj(ch.e, x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R);
                ch.e.barrier();
                cl.swiglu(x.p, ch.e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
                ch.e.barrier();
                try x.proj(ch.e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
                ch.close();
                try pool.ensureLayer(w.layer, picks_base[0 .. @as(usize, R) * K]);
            }
            if (R >= 512) if (x.worker) |worker| if (try runHybridExl3Parallel(x, ch, q, w, r, worker, o, true, false, true)) {
                if (ch.n >= pchunk.Chunk.cap - 1) try ch.flush();
                ch.open(q);
                const mout_ref = x.at(s.mout, o, 2 * H);
                cl.join(x.p, ch.e, x.at(s.yr, o, 4 * H), mout_ref, mout_ref, R * H);
                ch.e.barrier();
                return;
            };
            ch.open(q);
            try moeHybridExl3Wave5(x, ch.e, w, r, o, x.b);
            if (R >= 256) pool.forecastPrefillLayer(w.layer + 1) else pool.forecastNext(w.layer + 1);
            return;
        }
    }

    // INNOV-42: Parallel CPU SME2/AMX + GPU EXL3 routed prefill (and Dual-ANE when available).
    const is_resident_or_pinned = (r.fsr == null) or r.fsr.?.isPinned(w.layer);
    const min_r_res: u32 = if (r.fsr == null) 2048 else 1024;
    if (is_resident_or_pinned and R >= min_r_res) if (x.worker) |worker| if (worker.cpu_pct > 0 and worker.picks_gpu != null) if (x.ch) |ch| if (x.queue) |q| if (x.p.x3) |*xp| if (xp.tensorops_moe != null and pipelines.exl3.canTensorOpsMoE(xp, r.experts, H, W, K, R) and c.experts <= 512) {
        g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
        ch.close();
        try ch.flush();
        const use_ane = (worker.ane_pool != null and R >= 1536);
        const hq2_ref = x.at(s.hq2, o, 2 * H);
        const sout_ref = x.at(s.sout, o, 2 * H);
        const mout_ref = x.at(s.mout, o, 2 * H);
        if (use_ane) {
            const hq2_ptr: [*]const u16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off));
            const sout_ptr: [*]u16 = @ptrCast(@alignCast(sout_ref.buf.contents() + sout_ref.off));
            if (!worker.ane_pool.?.start(w.layer, hq2_ptr, sout_ptr, R)) return error.PromptOffloadFailed;
        }
        const ran_parallel = try runHybridExl3Parallel(x, ch, q, w, r, worker, o, !use_ane, !use_ane, r.fsr != null);
        if (ran_parallel) {
            if (use_ane and worker.ane_pool.?.wait()) return error.PromptOffloadFailed;
            if (ch.n >= pchunk.Chunk.cap - 1) try ch.flush();
            ch.open(q);
            cl.join(x.p, ch.e, x.at(s.yr, o, 4 * H), mout_ref, mout_ref, R * H);
            ch.e.barrier();
            if (use_ane) {
                cl.joinBf16(x.p, ch.e, mout_ref, sout_ref, mout_ref, R * H);
                ch.e.barrier();
            }
            return;
        }
        ch.open(q);
        if (!use_ane) {
            try x.proj(ch.e, hq2_ref, w.shared[0], x.at(s.sg, o, 2 * W), R);
            try x.proj(ch.e, hq2_ref, w.shared[2], x.at(s.su, o, 2 * W), R);
            ch.e.barrier();
            cl.swiglu(x.p, ch.e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
            ch.e.barrier();
            try x.proj(ch.e, x.at(s.sactq, o, 2 * W), w.shared[1], sout_ref, R);
            ch.e.barrier();
        }
        try moeHybridExl3Wave5With(x, ch.e, w, r, o, x.b, !use_ane);
        if (use_ane) {
            ch.close();
            if (worker.ane_pool.?.wait()) return error.PromptOffloadFailed;
            ch.open(q);
            cl.joinBf16(x.p, ch.e, mout_ref, sout_ref, mout_ref, R * H);
            ch.e.barrier();
        }
        return;
    };

    // Resident Hybrid Dual-ANE shared-expert overlap (INNOV-29 + INNOV-60).
    if (r.fsr == null and R >= 1536) if (x.worker) |worker| if (worker.ane_pool != null) if (x.ch) |ch| if (x.queue) |q| if (x.p.x3) |*xp| if (xp.tensorops_moe != null and pipelines.exl3.canTensorOpsMoE(xp, r.experts, H, W, K, R)) {
        g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
        const hq2_ref = x.at(s.hq2, o, 2 * H);
        const sout_ref = x.at(s.sout, o, 2 * H);
        try ch.handoff(q, worker, .{
            .run_experts = false,
            .striped = false,
            .layer = w.layer,
            .hq2_bf16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off)),
            .sout_bf16 = @ptrCast(@alignCast(sout_ref.buf.contents() + sout_ref.off)),
            .R = R,
            .H = H,
            .W = W,
            .topk = K,
            .swiglu_limit = c.swiglu_limit,
        });
        try moeHybridExl3Wave5With(x, ch.e, w, r, o, x.b, false);
        try ch.resumeAfterHost(q);
        const mout_ref = x.at(s.mout, o, 2 * H);
        cl.joinBf16(x.p, ch.e, mout_ref, sout_ref, mout_ref, R * H);
        ch.e.barrier();
        return;
    };

    // Wave 2: route + native BF16/FP8 shared w1 & w3.
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    try x.proj(e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R);
    try x.proj(e, x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();

    // Wave 3: shared SwiGLU + actq.
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    e.barrier();

    // Wave 4: native BF16/FP8 shared w2 -> sout.
    try x.proj(e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
    e.barrier();

    // Wave 5: EXL3 routed experts + fused combine with sout -> mout.
    if (r.fsr) |pool| {
        if (pool.isPinned(w.layer)) {
            try moeHybridExl3Wave5(x, e, w, r, o, x.b);
            return;
        }
        const ch = x.ch orelse return error.MissingPromptChunk;
        const q = x.queue orelse return error.MissingPromptChunk;
        ch.close();
        try ch.flush();
        const picks_base: [*]const u32 = @ptrCast(@alignCast(s.picks.buf.contents() + x.at(s.picks, o, 4 * K).off));
        const slot_cap = pool.dynSlots();
        if (c.experts <= slot_cap) {
            try pool.ensureLayer(w.layer, picks_base[0 .. @as(usize, R) * K]);
            ch.open(q);
            try moeHybridExl3Wave5(x, ch.e, w, r, o, x.b);
            return;
        }
        var seg_o = o;
        while (seg_o < x.b) {
            var seen_seg: [512]bool = @splat(false);
            var uniq: usize = 0;
            var seg_b = seg_o;
            while (seg_b < x.b) {
                const row_off = @as(usize, seg_b - o) * K;
                var added: usize = 0;
                for (picks_base[row_off .. row_off + K]) |eid| {
                    if (eid < seen_seg.len and !seen_seg[eid]) added += 1;
                }
                if (seg_b > seg_o and uniq + added > slot_cap) break;
                for (picks_base[row_off .. row_off + K]) |eid| {
                    if (eid < seen_seg.len and !seen_seg[eid]) {
                        seen_seg[eid] = true;
                        uniq += 1;
                    }
                }
                seg_b += 1;
            }
            const seg_start = @as(usize, seg_o - o) * K;
            const seg_len = @as(usize, seg_b - seg_o) * K;
            try pool.ensureLayer(w.layer, picks_base[seg_start .. seg_start + seg_len]);
            ch.open(q);
            try moeHybridExl3Wave5(x, ch.e, w, r, seg_o, seg_b);
            if (seg_b < x.b) {
                ch.close();
                try ch.flush();
            }
            seg_o = seg_b;
        }
        return;
    }

    try moeHybridExl3Wave5(x, e, w, r, o, x.b);
}

fn moeHybridExl3Wave5(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const weights_exl3.Routed, seg_o: u32, seg_b: u32) !void {
    return moeHybridExl3Wave5With(x, e, w, r, seg_o, seg_b, true);
}

fn moeHybridExl3Wave5With(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const weights_exl3.Routed, seg_o: u32, seg_b: u32, has_shared: bool) !void {
    const c = x.c;
    const s = x.s;
    const R = seg_b - seg_o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;

    ex.use(e, w.backing());
    if (p.tensorops_moe != null) {
        if (R >= 16 and pipelines.exl3.canTensorOpsMoE(p, r.experts, H, W, K, R)) {
            if (try pipelines.exl3.expertsTensorOps(p, e, x.at(s.hq2, seg_o, 2 * H), r.experts, x.at(s.picks, seg_o, 4 * K), x.at(s.wts, seg_o, 4 * K), x.at(s.sout, seg_o, 2 * H), x.at(s.mout, seg_o, 2 * H), s.act, s.eout, s.moe_scratch, R, H, W, K, c.swiglu_limit, has_shared)) {
                e.barrier();
                return;
            }
        }
        pipelines.exl3.noteMoeFallback();
    }
    if (!x.expert_loop) if (p.fast) |*fp| {
        const chunk_cap = pipelines.exl3.fastMaxRows(K);
        if (pipelines.exl3.canFastExperts(r.experts, H, W, K, @min(chunk_cap, R))) {
            var t = seg_o;
            while (t < seg_b) : (t += chunk_cap) {
                const rows = @min(chunk_cap, seg_b - t);
                try pipelines.exl3.expertsFast(fp, e, x.at(s.hq2, t, 2 * H), r.experts, x.at(s.picks, t, 4 * K), x.at(s.wts, t, 4 * K), x.at(s.sout, t, 2 * H), x.at(s.mout, t, 2 * H), s.x3, rows, H, W, K, c.swiglu_limit, has_shared);
                e.barrier();
            }
            return;
        }
    };
    var t = seg_o;
    while (t < seg_b) : (t += pipelines.exl3.xe_max_rows) {
        const call: ex.Call = .{ .rows = @min(pipelines.exl3.xe_max_rows, seg_b - t), .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        e.barrier();
        try pipelines.exl3.experts(p, e, x.at(s.hq2, t, 2 * H), r.experts, route, s.act, s.eout, s.x3, call, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
        e.barrier();
    }
    cl.join(x.p, e, x.at(s.yr, seg_o, 4 * H), x.at(s.sout, seg_o, 2 * H), x.at(s.mout, seg_o, 2 * H), R * H);
    e.barrier();
}

fn gpuToHostPtr(buf: mtl.Buffer, addr: u64) ?[*]const u8 {
    const base = buf.gpuAddress();
    const len: u64 = @intCast(buf.length());
    if (addr < base or addr >= base + len) return null;
    return buf.contents() + @as(usize, @intCast(addr - base));
}

fn resolveHostExl3Tables(r: *const weights_exl3.Routed, E: u32, gate_out: *[512]hetero.HostExl3Mat, up_out: *[512]hetero.HostExl3Mat, down_out: *[512]hetero.HostExl3Mat) bool {
    if (E == 0 or E > 512) return false;
    const count: usize = E;
    if (r.table.length() < 3 * count * @sizeOf(weights_exl3.Descriptor)) return false;
    const all = r.table.slice(weights_exl3.Descriptor, 3 * count);
    const outs = [3]*[512]hetero.HostExl3Mat{ gate_out, up_out, down_out };
    for (0..3) |v| {
        const trellis_buf = if (r.fsr) |pool| pool.slabs[v] else r.arena;
        for (0..count) |i| {
            const d = all[v * count + i];
            const t_ptr = if (d.has_bias == 0 and ((d.tile_k_stride | d.tile_n_stride) & 3) == 0) gpuToHostPtr(trellis_buf, d.trellis) else null;
            const su_raw = gpuToHostPtr(r.arena, d.suh);
            const sv_raw = gpuToHostPtr(r.arena, d.svh);
            const t_ok = if (t_ptr) |tp| (@intFromPtr(tp) & 3) == 0 else false;
            const su_ok = if (su_raw) |sp| (@intFromPtr(sp) & 1) == 0 else false;
            const sv_ok = if (sv_raw) |sp| (@intFromPtr(sp) & 1) == 0 else false;
            outs[v][i] = .{
                .trellis = if (t_ok) t_ptr else null,
                .su = if (su_ok) @ptrCast(@alignCast(su_raw.?)) else null,
                .sv = if (sv_ok) @ptrCast(@alignCast(sv_raw.?)) else null,
                .tile_k_stride = d.tile_k_stride,
                .tile_n_stride = d.tile_n_stride,
                .halves = d.halves,
                .codebook = d.codebook,
                .su_signs = d.suh_signs,
                .sv_signs = d.svh_signs,
            };
        }
    }
    return true;
}

fn runHybridExl3Parallel(x: anytype, ch: *pchunk.Chunk, q: mtl.Queue, w: *const weights.Layer, r: *const weights_exl3.Routed, worker: *hetero.Worker, o: u32, has_shared: bool, run_gpu_shared: bool, forecast_next: bool) !bool {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const E = c.experts;
    if (worker.cpu_pct == 0 or R < 512 or E > 512) return false;
    const picks_gpu_buf = worker.picks_gpu orelse return false;
    const slots_bytes = @as(usize, R) * K * 4;
    if (picks_gpu_buf.length() < slots_bytes) return false;
    const p = if (x.p.x3) |*xp| xp else return false;
    if (p.tensorops_moe == null or !pipelines.exl3.canTensorOpsMoE(p, r.experts, H, W, K, R)) return false;

    var gate_tab: [512]hetero.HostExl3Mat = undefined;
    var up_tab: [512]hetero.HostExl3Mat = undefined;
    var down_tab: [512]hetero.HostExl3Mat = undefined;
    if (!resolveHostExl3Tables(r, E, &gate_tab, &up_tab, &down_tab)) return false;

    const picks_ref = x.at(s.picks, o, 4 * K);
    const wts_ref = x.at(s.wts, o, 4 * K);
    const hq2_ref = x.at(s.hq2, o, 2 * H);
    const yr_ref = x.at(s.yr, o, 4 * H);
    const picks_base: [*]const u32 = @ptrCast(@alignCast(picks_ref.buf.contents() + picks_ref.off));
    const picks_gpu_ptr: [*]u32 = @ptrCast(@alignCast(picks_gpu_buf.contents()));
    var cpu_experts: [512]u32 = undefined;
    const n_cpu = hetero.tf_dsv41_exl3_partition(picks_base, picks_gpu_ptr, &gate_tab, &up_tab, &down_tab, R, K, E, worker.cpu_pct, &cpu_experts);
    if (n_cpu == 0) return false;

    if (ch.n >= pchunk.Chunk.cap - 2) try ch.flush();
    ch.open(q);
    if (run_gpu_shared) {
        try x.proj(ch.e, hq2_ref, w.shared[0], x.at(s.sg, o, 2 * W), R);
        try x.proj(ch.e, hq2_ref, w.shared[2], x.at(s.su, o, 2 * W), R);
        ch.e.barrier();
        cl.swiglu(x.p, ch.e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
        ch.e.barrier();
        try x.proj(ch.e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
        ch.e.barrier();
    }
    ex.use(ch.e, w.backing());
    const picks_gpu_ref: ctx_.Ref = .{ .buf = picks_gpu_buf, .off = 0 };
    const ran = try pipelines.exl3.expertsTensorOps(p, ch.e, hq2_ref, r.experts, picks_gpu_ref, wts_ref, x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), s.act, s.eout, s.moe_scratch, R, H, W, K, c.swiglu_limit, has_shared);
    if (!ran) return error.PromptOffloadFailed;
    ch.e.barrier();
    ch.close();

    if (forecast_next) if (r.fsr) |pool| {
        if (R >= 256) pool.forecastPrefillLayer(w.layer + 1) else pool.forecastNext(w.layer + 1);
    };

    const hq2_ptr: [*]const u16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(wts_ref.buf.contents() + wts_ref.off));
    const yr_ptr: [*]f32 = @ptrCast(@alignCast(yr_ref.buf.contents() + yr_ref.off));
    const rc = hetero.tf_dsv41_sme_exl3_experts(hq2_ptr, picks_base, wts_ptr, &gate_tab, &up_tab, &down_tab, &cpu_experts, n_cpu, yr_ptr, R, H, W, K, E, c.swiglu_limit);
    if (rc != 0) return error.PromptOffloadFailed;
    return true;
}
