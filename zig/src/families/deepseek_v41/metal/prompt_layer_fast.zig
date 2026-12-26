//! Overlapped concurrent-encoder fast paths for FP8 prompt layers (`x.stop == .none` and `w.x3 == null`).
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
const shared = @import("prompt_shared.zig");
const pl = @import("prompt_layer.zig");

const Px = pl.Px;
const Io = pl.Io;
const Rows = pl.Rows;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const cp = pipelines.compress;
const ix = pipelines.index;
const attn = pipelines.attn;
const cand = pipelines.cand;
const mma = pipelines.fp8_mma;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const xnax = pipelines.xnax;
const pf = pipelines.prefill_fused;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

fn hcArgs(x: *const Px) cl.Hc {
    const c = x.c;
    return .{ .dim = c.hc_mult * c.hidden, .iters = c.hc_sinkhorn_iters, .eps = c.eps, .hc_eps = c.hc_eps, .alpha = c.hc_post_alpha };
}

fn encodeHcMix(x: *const Px, e: mtl.ComputeEncoder, x_in: Ref, w: [3]Ref, out: [3]Ref, rows: u32) void {
    cl.hcmix(x.p, e, x_in, w, out, rows, hcArgs(x));
}

fn projDual(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w0: weights.Fp8, out0: Ref, w1: weights.Fp8, out1: Ref, rows: u32) !void {
    // #11577: two `proj`s as before the fused dual NAX tile, whose bits nothing pins
    try x.proj(e, in, w0, out0, rows);
    try x.proj(e, in, w1, out1, rows);
}

/// Fused attention input: hcmix + fused hcpre+rmsnorm+actq (writes both s.hn and s.hq in one pass).
pub fn attnInputFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, from: u32) bool {
    const p = if (x.p.prefill_fused) |*q| q else return false;
    const c = x.c;
    const H = c.hidden;
    const n = x.b - from;
    if (n == 0 or !pf.canNorm(H)) return false;
    const s = x.s;
    const mix = [3]Ref{ x.at(s.mix_a[0], from, 16), x.at(s.mix_a[1], from, 16), x.at(s.mix_a[2], from, 64) };
    encodeHcMix(x, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n);
    pf.prenormActq(p, e, cv(pf.Ref, x.at(io.x, from, 8 * H)), cv(pf.Ref, x.at(io.pre, from, 16)), cv(pf.Ref, w.attn_norm), cv(pf.Ref, x.at(s.hn, from, 2 * H)), cv(pf.Ref, x.at(s.hq, from, 2 * H)), n, H, c.eps);
    e.barrier();
    return true;
}

/// Vectorized uint4 8-wide act_quant when prefill_fused is active and strides are 8-elem aligned, else cl.actq.
pub fn actqFast(x: *const Px, e: mtl.ComputeEncoder, in: Ref, out: Ref, s: cl.Strides) !void {
    if (s.nb == 0 or s.na == 0) return;
    if (x.p.prefill_fused) |*p| if (pf.canActqV8(cv(pf.Ref, in), cv(pf.Ref, out), s)) return pf.actqV8(p, e, cv(pf.Ref, in), cv(pf.Ref, out), s);
    try cl.actq(x.p, e, in, out, s);
}

/// In-place RoPE on last 64 dims when prefill_fused is active, else g.rope(src -> dst).
pub fn ropeDirectFast(x: *const Px, e: mtl.ComputeEncoder, src: Ref, dst: Ref, pos: Ref, table: Ref, rows: u32, heads: u32, head: u32) !void {
    if (x.p.prefill_fused) |*p| if (head >= 64 and head % 2 == 0) return pf.ropeInplace(p, e, cv(pf.Ref, dst), cv(pf.Ref, pos), cv(pf.Ref, table), rows, heads, head, @intCast(x.tables.positions));
    try g.rope(&x.p.glue, e, src, dst, pos, table, rows, heads, head, @intCast(x.tables.positions));
}

pub fn hasFusedNorm(x: *const Px) bool {
    return x.p.prefill_fused != null and pf.canNorm(x.c.hidden);
}

/// Fused ffn_in (hcpost+hcpre+rmsnorm+actq + hcmix) + MoE + vectorized joinpost.
pub fn ffnAndPostFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, o: u32) !void {
    const p = &(x.p.prefill_fused.?);
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const n = x.b - o;
    const mix_f = [3]Ref{ x.at(io.pre_out, o, 16), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64) };
    pf.postPrenormActq(p, e, cv(pf.Ref, x.at(s.aout, o, 2 * H)), cv(pf.Ref, x.at(io.x, o, 8 * H)), cv(pf.Ref, x.at(s.mix_a[1], o, 16)), cv(pf.Ref, x.at(s.mix_a[2], o, 64)), cv(pf.Ref, x.at(s.mix_a[0], o, 16)), cv(pf.Ref, w.ffn_norm), cv(pf.Ref, x.at(s.x1, o, 8 * H)), cv(pf.Ref, x.at(s.hn2, o, 2 * H)), cv(pf.Ref, x.at(s.hq2, o, 2 * H)), n, H, c.eps);
    e.barrier();
    if (x.stop == .none and !x.expert_loop and w.x3 == null and w.x3_routed == null and w.tfq6 == null) {
        try moeAndPostFast(x, e, w, io, mix_f, o);
        return;
    }
    encodeHcMix(x, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix_f, n);
    e.barrier();
    if (x.stop == .ffn_in) return error.Stopped;
    try pl.moeSeq(x, e, w, o);
    const post = if ((x.worker != null or (w.x3_routed != null and w.x3_routed.?.fsr != null)) and x.ch != null) x.ch.?.e else e;
    cl.hcpost(x.p, post, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
    post.barrier();
}

/// Overlapped FP8 attention (`x.stop == .none`, `w.x3 == null`): KV, compressor, Q, and ix_proj.
pub fn attentionFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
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
    const g0 = k -| back;
    const ratio = c.compressRatio(l);
    const do_comp = ratio > 0 and c.isKvSource(l) and rows.compress;
    const do_ix = no > 0 and ratio > 0 and c.isIndexSource(l);
    const QH = c.heads * D;
    const IX = c.index_heads * c.index_dim;
    const IXD = c.index_dim;
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    const cpos = if (do_comp) x.byRatio(s.rec.cpos, ratio, k) else undefined;
    const dest = if (do_comp) x.byRatio(s.rec.dest, ratio, k) else undefined;
    const hq_ready = hasFusedNorm(x);

    // Wave 1: pre-window scatter, comp inputs, ix_wp (+ wkv & wq_a immediately when hq_ready!)
    if (!hq_ready) try cl.actqRows(x.p, e, x.at(s.hn, k, 2 * H), x.at(s.hq, k, 2 * H), nk, H);
    if (k > g0) g.scatter(gp, e, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.a), k - g0, D * 2, 1);
    if (do_comp) {
        if (ratio == 1) {
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.lat, k, 2 * D), nk, H, D, false);
        } else {
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wkv.?, x.at(s.cf, k, 4 * D), nk, H, D, true);
            try x.mv(e, x.at(s.hn, k, 2 * H), w.comp_wgate.?, x.at(s.cg, k, 4 * D), nk, H, D, true);
        }
    }
    if (do_ix) try x.mv(e, x.at(s.hn, o, 2 * H), w.ix_wp.?, x.at(s.ixw, o, 2 * c.index_heads), no, H, c.index_heads, false);
    if (hq_ready) {
        if (k == o and no > 0) {
            try projDual(x, e, x.at(s.hq, o, 2 * H), w.wkv, x.at(s.kv, o, 2 * D), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
        } else {
            try x.proj(e, x.at(s.hq, k, 2 * H), w.wkv, x.at(s.kv, k, 2 * D), nk);
            if (no > 0) try x.proj(e, x.at(s.hq, o, 2 * H), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
        }
    }
    e.barrier();

    if (!hq_ready) {
        // Legacy Wave 2: wkv, wq_a, comp pool2 (ratio>1) or comp_norm (ratio==1)
        try x.proj(e, x.at(s.hq, k, 2 * H), w.wkv, x.at(s.kv, k, 2 * D), nk);
        if (no > 0) try x.proj(e, x.at(s.hq, o, 2 * H), w.wq_a, x.at(s.qa, o, 2 * c.q_lora), no);
        if (do_comp) {
            if (ratio == 1) {
                g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
            } else {
                cp.pool2(&x.p.compress, e, x.at(s.cf, k, 4 * D), x.at(s.cg, k, 4 * D), whole(region.carry.?), x.rec(pos, k), x.at(s.lat, k, 2 * D), nk, D);
            }
        }
        e.barrier();
    }

    // Wave 2 (fused) / Wave 3 (legacy): kv_norm, q_norm, comp stage
    g.rmsnorm(gp, e, x.at(s.kv, k, 2 * D), w.kv_norm, if (hq_ready) x.at(s.kvr, k, 2 * D) else x.at(s.kvn, k, 2 * D), nk, D, c.eps);
    if (no > 0) try cl.normq(x.p, e, x.at(s.qa, o, 2 * c.q_lora), w.q_norm, x.at(s.qr, o, 2 * c.q_lora), x.at(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
            } else {
                cp.pool2(&x.p.compress, e, x.at(s.cf, k, 4 * D), x.at(s.cg, k, 4 * D), whole(region.carry.?), x.rec(pos, k), x.at(s.lat, k, 2 * D), nk, D);
            }
        } else if (ratio == 1) {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
        }
    }
    e.barrier();

    // Wave 3 (fused) / Wave 4 (legacy): rope(kvr), wq_b, ix_wq_b, comp stage
    try ropeDirectFast(x, e, x.at(s.kvn, k, 2 * D), x.at(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D);
    if (do_ix) {
        try projDual(x, e, x.at(s.qrq, o, 2 * c.q_lora), w.wq_b, if (hq_ready) x.at(s.qrope, o, 2 * QH) else x.at(s.q, o, 2 * QH), w.ix_wq_b.?, if (hq_ready) x.at(s.ixqr, o, 2 * IX) else x.at(s.ixq, o, 2 * IX), no);
    } else if (no > 0) {
        try x.proj(e, x.at(s.qrq, o, 2 * c.q_lora), w.wq_b, if (hq_ready) x.at(s.qrope, o, 2 * QH) else x.at(s.q, o, 2 * QH), no);
    }
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
                try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
            } else {
                g.rmsnorm(gp, e, x.at(s.lat, k, 2 * D), w.comp_norm.?, x.at(s.latn, k, 2 * D), nk, D, c.eps);
            }
        } else if (ratio == 1) {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        } else {
            try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
            try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    // Wave 4 (fused) / Wave 5 (legacy): actq(lin), rope(qrope), rope(ixqr), comp stage
    try actqFast(x, e, x.at(s.kvr, k, 2 * D), x.at(lin, k, 2 * D), .{ .k = D, .nb = nk, .sb = D, .tb = D });
    if (no > 0) try ropeDirectFast(x, e, x.at(s.q, o, 2 * QH), x.at(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D);
    if (do_ix) try ropeDirectFast(x, e, x.at(s.ixq, o, 2 * IX), x.at(s.ixqr, o, 2 * IX), x.rec(pos, o), table, no, c.index_heads, IXD);
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
                cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
            } else {
                try x.mv(e, x.at(s.latn, k, 2 * D), w.ix_wk.?, x.at(s.ik, k, 2 * IXD), nk, D, IXD, false);
                try g.rope(gp, e, x.at(s.latn, k, 2 * D), x.at(s.latr, k, 2 * D), cpos, table, nk, 1, D, @intCast(x.tables.positions));
            }
        } else if (ratio == 1) {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        } else {
            g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
            cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
        }
    }
    e.barrier();

    // Wave 5 (fused) / Wave 6 (legacy): scatter(window), fp4pack(ixq), comp stage
    const m = @min(nk, nw);
    g.scatter(gp, e, x.at(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    if (do_ix) cp.fp4pack(&x.p.compress, e, x.at(s.ixqr, o, 2 * IX), x.at(s.ixqc, o, IX / 2), x.at(s.ixqs, o, IX / 32), no, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    if (do_comp) {
        if (hq_ready) {
            if (ratio == 1) {
                try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
            } else {
                g.rmsnorm(gp, e, x.at(s.ik, k, 2 * IXD), w.ix_k_norm.?, x.at(s.ikn, k, 2 * IXD), nk, IXD, c.eps);
                cp.fp4rt(&x.p.compress, e, x.at(s.latr, k, 2 * D), kv.poolRef(region), dest, nk, D);
            }
        } else if (ratio == 1) {
            const keys = kv.keysRef(region);
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        } else {
            try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
        }
    }
    e.barrier();

    if (do_comp) {
        const keys = kv.keysRef(region);
        if (hq_ready) {
            if (ratio > 1) {
                try g.rope(gp, e, x.at(s.ikn, k, 2 * IXD), x.at(s.ikr, k, 2 * IXD), cpos, table, nk, 1, IXD, @intCast(x.tables.positions));
                e.barrier();
            }
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
            e.barrier();
        } else if (ratio > 1) {
            cp.fp4pack(&x.p.compress, e, x.at(s.ikr, k, 2 * IXD), keys, keys, nk, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
            e.barrier();
        }
    }
    if (no == 0) return;
    if (do_ix) try pl.indexerSelect(x, e, w, ratio, o);
    try pl.attnCoreAndOut(x, e, w, ratio, o);
}

fn encodeRoutedAndSh2(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32, R: u32, table: ex.Ref, route: ex.Route, dcall: ex.Call, call: xm.Call) !void {
    const s = x.s;
    const hq2 = x.at(s.hq2, o, 2 * x.c.hidden);
    const sout = x.at(s.sout, o, 2 * x.c.hidden);
    const sh_in = x.at(s.sactq, o, 2 * x.c.expert_width);
    if (R < 256 and x.p.xdec != null and pipelines.xdec.eligible(dcall)) {
        e.barrier();
        pipelines.xdec.encodeUp(&x.p.xdec.?, e, cv(ex.Ref, hq2), table, route, cv(ex.Ref, s.act), dcall, x.c.swiglu_limit);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        pipelines.xdec.encodeDown(&x.p.xdec.?, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), dcall);
    } else if (x.p.xnax != null and xnax.eligible(dcall)) {
        e.barrier();
        xnax.encodeTiles(&x.p.xnax.?, e, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), dcall);
        xnax.encodeGatherX(&x.p.xnax.?, e, cv(xnax.Ref, hq2), route, cv(xnax.Ref, s.eout), dcall);
        e.barrier();
        xnax.encodeUp(&x.p.xnax.?, e, cv(xnax.Ref, s.eout), table, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.act), dcall, x.c.swiglu_limit);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        xnax.encodeDown(&x.p.xnax.?, e, cv(xnax.Ref, s.act), table, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.eout), dcall);
    } else {
        const xp = try x.p.promptRouted(w.fp4_striped);
        xm.quant(xp, e, cv(xm.Ref, x.at(s.hn2, o, 2 * x.c.hidden)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
        e.barrier();
        xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
        e.barrier();
        xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
        try x.proj(e, sh_in, w.shared[1], sout, R);
        e.barrier();
        xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    }
    e.barrier();
}

/// Overlapped FP8 MoE + deferred hcmix + fused vectorized joinpost.
fn moeAndPostFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, mix_f: [3]Ref, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    const hq2 = x.at(s.hq2, o, 2 * H);
    const sout = x.at(s.sout, o, 2 * H);
    encodeHcMix(x, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix_f, R);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    try projDual(x, e, hq2, w.shared[0], x.at(s.sg, o, 2 * W), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    e.barrier();
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
    ex.plan(&x.p.experts, e, route, dcall);
    try encodeRoutedAndSh2(x, e, w, o, R, table, route, dcall, call);
    if (H % 4 == 0 and c.experts % 8 == 0) {
        pf.combineJoinpostV4(&(x.p.prefill_fused.?), e, cv(pf.Ref, s.eout), cv(pf.Ref, s.plan[3]), cv(pf.Ref, x.at(s.picks, o, 4 * K)), cv(pf.Ref, sout), cv(pf.Ref, x.at(s.x1, o, 8 * H)), cv(pf.Ref, x.at(s.mix_f[1], o, 16)), cv(pf.Ref, x.at(s.mix_f[2], o, 64)), cv(pf.Ref, x.at(io.x_out, o, 8 * H)), R, H, K, ex.perGroup(dcall));
    } else {
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
        e.barrier();
        cl.join(x.p, e, x.at(s.yr, o, 4 * H), sout, x.at(s.mout, o, 2 * H), R * H);
        e.barrier();
        cl.hcpost(x.p, e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), R, H);
    }
    e.barrier();
}

/// Overlapped EXL3 Apple9 attention (`x.stop == .none`, `w.x3 != null`, `apple9_fast`):
/// mirrors `attentionFast` waves and batches concurrent dense EXL3 projections inside `s.x3`.
pub fn attentionFastExl3(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows) !void {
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
    if (do_ix) try pl.indexerSelect(x, e, w, ratio, o);
    try pl.attnCoreAndOut(x, e, w, ratio, o);
}

/// Overlapped FP8 MoE (`x.stop == .none`, `!x.expert_loop`, `w.x3 == null`) without prefill_fused.
pub fn moeFast(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();
    g.route(x.p.route, e, @import("non_bos_guard.zig").prompt(x, w, o), R, K, c.routed_scale);
    // Keep the native waves for short tails. AMX owns complete expert slots,
    // so each pair position has one writer. ANE owns sout only when available.
    // ANE/AMX offload: gate at R >= 1536 so 837-row warm/chat turns avoid per-layer CPU<->ANE event sync overhead.
    if (R >= 1536) if (x.worker) |worker| if (x.ch) |ch| if (x.queue) |q| if (w.host_table) |ht| {
        const pct = worker.cpu_pct * @min(R, 4096) / 4096;
        const ane = worker.ane_pool != null;
        if (pct > 0 or ane) {
            const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
            try xm.check(call);
            const xp = try x.p.promptRouted(w.fp4_striped);
            if (pct > 0 and xp.tiles_split == null) return error.MissingPromptSplitter;
            const hq2_ref = x.at(s.hq2, o, 2 * H);
            const sout_ref = x.at(s.sout, o, 2 * H);
            const wts_ref = x.at(s.wts, o, 4 * K);
            const table: ex.Ref = .{ .buf = w.table };
            const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
            const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, wts_ref), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
            e.barrier();
            ex.plan(&x.p.experts, e, route, dcall);
            xm.quant(xp, e, cv(xm.Ref, hn2), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
            e.barrier();
            xm.tilesSplit(xp, e, route, cv(xm.Ref, s.xtiles), pct);
            try ch.handoff(q, worker, .{
                .run_experts = pct > 0,
                .striped = w.fp4_striped,
                .layer = w.layer,
                .hq2_bf16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off)),
                .sout_bf16 = @ptrCast(@alignCast(sout_ref.buf.contents() + sout_ref.off)),
                .wts_f32 = @ptrCast(@alignCast(wts_ref.buf.contents() + wts_ref.off)),
                .slots = @ptrCast(@alignCast(s.plan[0].buf.contents() + s.plan[0].off)),
                .pairs = @ptrCast(@alignCast(s.plan[2].buf.contents() + s.plan[2].off)),
                .table = ht.ptr,
                .tiles0 = @ptrCast(@alignCast(s.xtiles.buf.contents() + s.xtiles.off)),
                .eout_bf16 = @ptrCast(@alignCast(s.eout.buf.contents() + s.eout.off)),
                .R = R,
                .H = H,
                .W = W,
                .topk = K,
                .swiglu_limit = c.swiglu_limit,
            });
            const routed = ch.e;
            ex.use(routed, w.backing());
            xm.up(xp, routed, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
            if (!ane) {
                try x.proj(routed, hq2_ref, w.shared[0], x.at(s.sg, o, 2 * W), R);
                try x.proj(routed, hq2_ref, w.shared[2], x.at(s.su, o, 2 * W), R);
            }
            routed.barrier();
            xm.down(xp, routed, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
            if (!ane) {
                cl.swiglu(x.p, routed, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
                routed.barrier();
                try x.proj(routed, x.at(s.sactq, o, 2 * W), w.shared[1], sout_ref, R);
            }
            try ch.resumeAfterHost(q);
            ex.combine(&x.p.experts, ch.e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
            ch.e.barrier();
            cl.join(x.p, ch.e, x.at(s.yr, o, 4 * H), sout_ref, x.at(s.mout, o, 2 * H), R * H);
            ch.e.barrier();
            return;
        }
    };
    try projDual(x, e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), w.shared[2], x.at(s.su, o, 2 * W), R);
    e.barrier();
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const call: xm.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
    ex.plan(&x.p.experts, e, route, dcall);
    cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
    try encodeRoutedAndSh2(x, e, w, o, R, table, route, dcall, call);
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    e.barrier();
}

/// Staged native MXFP4 Metal 4 NAX routed experts (also used by prompt_time stage cuts).
pub fn expertsXnax(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const np = &(x.p.xnax orelse return error.MissingProjection);
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts, .topk = K };
    try xnax.check(dcall);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    ex.plan(&x.p.experts, e, route, dcall);
    if (!hasFusedNorm(x)) try cl.actqRows(x.p, e, x.at(s.hn2, o, 2 * H), x.at(s.hq2, o, 2 * H), R, H);
    e.barrier();
    if (R < 256 and x.p.xdec != null and pipelines.xdec.eligible(dcall)) {
        const xd = &x.p.xdec.?;
        if (x.stop == .xe_plan) return error.Stopped;
        pipelines.xdec.encodeUp(xd, e, cv(ex.Ref, x.at(s.hq2, o, 2 * H)), table, route, cv(ex.Ref, s.act), dcall, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_up) return error.Stopped;
        pipelines.xdec.encodeDown(xd, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), dcall);
        e.barrier();
    } else {
        xnax.encodeTiles(np, e, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), dcall);
        e.barrier();
        if (x.stop == .xe_plan) return error.Stopped;
        xnax.encodeGatherX(np, e, cv(xnax.Ref, x.at(s.hq2, o, 2 * H)), route, cv(xnax.Ref, s.eout), dcall);
        e.barrier();
        xnax.encodeUp(np, e, cv(xnax.Ref, s.eout), table, route, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.act), dcall, c.swiglu_limit);
        e.barrier();
        if (x.stop == .xe_up) return error.Stopped;
        xnax.encodeDown(np, e, cv(xnax.Ref, s.act), table, cv(xnax.Ref, s.xtiles), cv(xnax.Ref, s.xnax_ind), cv(xnax.Ref, s.eout), dcall);
        e.barrier();
    }
    if (x.stop == .xe_down) return error.Stopped;
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
    e.barrier();
}

/// The kernels a BF16 prompt matvec may run: both give glue.mv's bits, whatever NAX turbo is.
pub const MvKernel = enum { mv_mma, glue };

/// mv_mma tiles at >= 16 rows and K >= 32, else glue.mv; the choice reads the shape alone.
pub fn mvKernel(rows: u32, k: u32) MvKernel {
    return if (rows >= 16 and k >= 32) .mv_mma else .glue;
}

/// BF16 prompt matvec (router gate_w, indexer ix_wp, compressor): exact mv_mma or glue.mv, never NAX.
pub fn mvFast(x: *const Px, e: mtl.ComputeEncoder, in: ctx_.Ref, w: ctx_.Ref, out: ctx_.Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
    if (rows == 0) return;
    return switch (mvKernel(rows, k)) {
        .mv_mma => blk: {
            if (x.p.prompt_fast) |pf_fast| {
                if (pf_fast.fast and k % 8 == 0 and in.off % 16 == 0 and w.off % 16 == 0)
                    break :blk pf_fast.mv(e, in, w, out, rows, k, n, f32_out);
            }
            break :blk pipelines.mv_mma.encode(&x.p.mv_mma, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = w.buf, .off = w.off }, .{ .buf = out.buf, .off = out.off }, .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 });
        },
        .glue => pipelines.glue.mv(&x.p.glue, e, in, w, out, rows, k, n, f32_out),
    };
}

/// Direct-device pre-unpacked BK=128 NAX indexer select (reuses dead s.ixqr & s.ixq scratch).
pub fn indexerSelectDirect(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !bool {
    const c = x.c;
    const s = x.s;
    const total_rows = x.b - o;
    if (!ix.hasDirect(&x.p.index) or total_rows < 16 or x.b / ratio < 16 or c.index_heads != ix.heads or c.index_dim != ix.dim) return false;
    const IX = c.index_heads * c.index_dim;
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    const q_bf = cv(ix.Ref, x.at(s.ixqr, o, 2 * IX));
    const w_t = cv(ix.Ref, x.at(s.ixq, o, 2 * IX));
    ix.encodeUnpackQ(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, o, IX / 2)), cv(ix.Ref, x.at(s.ixqs, o, IX / 32)), cv(ix.Ref, x.at(s.ixw, o, 2 * c.index_heads)), q_bf, w_t, total_rows, c.index_heads, 0x1p-6);
    e.barrier();
    const cap_elems = @as(usize, s.ix_rows) * s.keys;
    var t = o;
    var rows: u32 = s.ix_rows;
    while (t < x.b) : (t += rows) {
        const dyn: usize = if (c.isCandidateSource(w.layer)) s.ix_rows else @max(@as(usize, s.ix_rows), cap_elems / @as(usize, @max(x.b / ratio, 1)));
        rows = @intCast(@min(dyn, @as(usize, x.b - t)));
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            if (rows >= 16 and keys >= 16) {
                try ix.encodeDirect(&x.p.index, e, q_bf, w_t, cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), total_rows, t - o, .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            } else {
                try ix.encode(&x.p.index, e, cv(ix.Ref, x.at(s.ixqc, t, IX / 2)), cv(ix.Ref, x.at(s.ixqs, t, IX / 32)), cv(ix.Ref, x.at(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), .{ .rows = rows, .keys = keys, .start = t + 1, .ratio = ratio, .mask_stride = if (masked) s.blocks else 0 });
            }
            e.barrier();
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e, s.scores, vis, s.bscore, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) g.topk512(x.p.topk512, e, s.scores, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
        e.barrier();
    }
    return true;
}

/// Batched wo_a (single 128x64x64 NAX dispatch over all G groups) or per-group fallback.
pub fn encodeWoA(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, R: u32, G: u32, kg: u32, ol: u32) !void {
    const s = x.s;
    if (w.x3 == null and w.wo_a.n != 0) {
        const xs = std.math.mul(u32, R, kg) catch null;
        const ws = std.math.mul(u32, ol, kg) catch null;
        const ss = std.math.mul(u32, ol / 32, kg / 32) catch null;
        const ys = std.math.mul(u32, R, ol) catch null;
        if (xs != null and ws != null and ss != null and ys != null) {
            if (try mma.encodeBatched(&x.p.mma, e, cv(mma.Ref, s.oq), cv(mma.Ref, w.wo_a.w), cv(mma.Ref, w.wo_a.s), cv(mma.Ref, s.oa), .{ .k = kg, .n = ol, .rows = R, .out = .bf16 }, G, xs.?, ws.?, ss.?, ys.?)) return;
        }
    }
    if (w.x3) |*m| {
        if (x.p.x3) |*xp| if (xp.apple9_fast) {
            var wave: [pipelines.exl3.max_groups]pipelines.exl3.Wave = undefined;
            for (0..G) |gi| wave[gi] = .{
                .m = m.m.wo_a[gi] orelse return error.MissingProjection,
                .in = plus(s.oq, gi * R * kg * 2),
                .out = plus(s.oa, gi * R * ol * 2),
            };
            return pipelines.exl3.projFastWave(xp, e, wave[0..G], R, s.x3, true);
        };
        return shared.outputX3(x, e, m, s.oq, s.oa, G, R, kg, ol);
    }
    for (0..G) |gi| {
        const in = plus(s.oq, gi * R * kg * 2);
        const out = plus(s.oa, gi * R * ol * 2);
        const wg: weights.Fp8 = .{
            .w = plus(w.wo_a.w, gi * ol * kg),
            .s = plus(w.wo_a.s, gi * ol / 32 * (kg / 32)),
            .k = kg,
            .n = ol,
            .f16 = if (w.wo_a.f16) |h| plus(h, gi * ol * kg * 2) else null,
            .f16_inv_scale = w.wo_a.f16_inv_scale,
            .lane = if (w.wo_a.lane) |view| plus(view, gi * ol * kg * 2) else null,
        };
        try x.proj(e, in, wg, out, R);
    }
}

/// Output projection: actq -> wo_a -> actq -> wo_b into s.aout.
pub fn encodeOutput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    try actqFast(x, e, x.at(s.o, o, 2 * c.heads * c.head_dim), s.oq, .{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    try encodeWoA(x, e, w, R, G, kg, ol);
    if (w.x3 == null) e.barrier();
    try actqFast(x, e, s.oa, s.ob, .{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    const aout = x.at(s.aout, o, 2 * c.hidden);
    e.barrier();
    try x.lin(e, s.ob, w, .wo_b, aout, R);
    e.barrier();
}

/// Overlapped hybrid prompt MoE: native FP8/BF16-lane shared expert + EXL3 routed experts (`TF_DSV41_HYBRID_EXL3_DIR`).
pub fn moeFastHybridExl3(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, o: u32) !void {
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
    // Flush right after route so picks & hq2 are ready, then run GPU (or ANE) shared expert concurrently with CPU SSD ensureLayer.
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
                // Commit GPU shared expert (reads only resident w.shared + s.hq2, disjoint from pool.slabs) without waiting!
                ch.open(q);
                try x.proj(ch.e, x.at(s.hq2, o, 2 * H), w.shared[0], x.at(s.sg, o, 2 * W), R);
                try x.proj(ch.e, x.at(s.hq2, o, 2 * H), w.shared[2], x.at(s.su, o, 2 * W), R);
                ch.e.barrier();
                cl.swiglu(x.p, ch.e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
                ch.e.barrier();
                try x.proj(ch.e, x.at(s.sactq, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
                ch.close();
                // Run CPU SSD fetches + descriptor patching in parallel with GPU shared expert execution.
                try pool.ensureLayer(w.layer, picks_base[0 .. @as(usize, R) * K]);
            }
            // FIFO Metal queue orders this CB strictly after the committed shared-expert CB (if GPU path) and after ensureLayer completed.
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

    // INNOV-42: Parallel CPU SME2 (M4 Max 12P) / AMX (M3 Ultra 24P) + GPU EXL3 routed prefill (and Dual-ANE when available)
    // for pinned FSR layers (R >= 1024) and fully resident Hybrid EXL3 layers (R >= 2048 to preserve zero-flush tail pipelining).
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
        // Fallback when partition selects 0 CPU experts (e.g. uniform tiny counts).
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

    // Resident Hybrid Dual-ANE shared-expert overlap (INNOV-29 + INNOV-60):
    // When R >= 1536, tensorops_moe is active, and ANE shared-expert pool is live, hand off shared_experts to ANE
    // in parallel with GPU routed EXL3 experts (leaving short turns R < 1536 and decode completely untouched).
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
        // Run EXL3 routed experts on GPU concurrently with Dual-ANE shared_experts (has_shared = false -> mout)!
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

    // Wave 5: EXL3 routed experts + fused combine with sout -> mout (zero sync for pinned layers; bounded SSD FSR sync for dynamic).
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
        // Tiny-pool fallback (< full layer width): greedily pack row segments whose unique expert union <= slot_cap.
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

/// Wave 5 of hybrid prompt MoE for row slice [seg_o, seg_b): EXL3 routed experts + optional combine with sout -> mout.
fn moeHybridExl3Wave5(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, seg_o: u32, seg_b: u32) !void {
    return moeHybridExl3Wave5With(x, e, w, r, seg_o, seg_b, true);
}

fn moeHybridExl3Wave5With(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, r: *const @import("weights_exl3.zig").Routed, seg_o: u32, seg_b: u32, has_shared: bool) !void {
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
    if (has_shared) {
        cl.join(x.p, e, x.at(s.yr, seg_o, 4 * H), x.at(s.sout, seg_o, 2 * H), x.at(s.mout, seg_o, 2 * H), R * H);
    } else {
        cl.join(x.p, e, x.at(s.yr, seg_o, 4 * H), x.at(s.sout, seg_o, 2 * H), x.at(s.mout, seg_o, 2 * H), R * H);
    }
    e.barrier();
}

fn gpuToHostPtr(buf: mtl.Buffer, addr: u64) ?[*]const u8 {
    const base = buf.gpuAddress();
    const len: u64 = @intCast(buf.length());
    if (addr < base or addr >= base + len) return null;
    return buf.contents() + @as(usize, @intCast(addr - base));
}

fn resolveHostExl3Tables(
    r: *const weights_exl3.Routed,
    E: u32,
    gate_out: *[512]hetero.HostExl3Mat,
    up_out: *[512]hetero.HostExl3Mat,
    down_out: *[512]hetero.HostExl3Mat,
) bool {
    if (E == 0 or E > 512) return false;
    const count: usize = E;
    if (r.table.length() < 3 * count * @sizeOf(weights_exl3.Descriptor)) return false;
    const all = r.table.slice(weights_exl3.Descriptor, 3 * count);
    const outs = [3]*[512]hetero.HostExl3Mat{ gate_out, up_out, down_out };
    for (0..3) |v| {
        const trellis_buf = if (r.fsr) |pool| pool.slabs[v] else r.arena;
        for (0..count) |i| {
            const d = all[v * count + i];
            const t_ptr = if (d.has_bias == 0 and ((d.tile_k_stride | d.tile_n_stride) & 3) == 0)
                gpuToHostPtr(trellis_buf, d.trellis)
            else
                null;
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

/// INNOV-42: Splits routed EXL3 experts between GPU `expertsTensorOps` (with masked `picks_gpu`) and CPU
/// SME2/AMX P-cores (accumulating into `s.yr`). Precondition: `ch` is flushed (`!ch.live`), `s.picks`/`s.wts`/`s.hq2`
/// and expert weights are ready on CPU. On `true`, GPU CB is committed and `s.yr` holds CPU output ready for `cl.join`.
fn runHybridExl3Parallel(
    x: *const Px,
    ch: *pchunk.Chunk,
    q: mtl.Queue,
    w: *const weights.Layer,
    r: *const weights_exl3.Routed,
    worker: *hetero.Worker,
    o: u32,
    has_shared: bool,
    run_gpu_shared: bool,
    forecast_next: bool,
) !bool {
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
    const n_cpu = hetero.tf_dsv41_exl3_partition(
        picks_base,
        picks_gpu_ptr,
        &gate_tab,
        &up_tab,
        &down_tab,
        R,
        K,
        E,
        worker.cpu_pct,
        &cpu_experts,
    );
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
    const ran = try pipelines.exl3.expertsTensorOps(
        p,
        ch.e,
        hq2_ref,
        r.experts,
        picks_gpu_ref,
        wts_ref,
        x.at(s.sout, o, 2 * H),
        x.at(s.mout, o, 2 * H),
        s.act,
        s.eout,
        s.moe_scratch,
        R,
        H,
        W,
        K,
        c.swiglu_limit,
        has_shared,
    );
    if (!ran) return error.PromptOffloadFailed;
    ch.e.barrier();
    ch.close();

    // Overlap next-layer NVMe prefetch with BOTH GPU and CPU SME2 execution (current layer's slots are leased).
    if (forecast_next) if (r.fsr) |pool| {
        if (R >= 256) pool.forecastPrefillLayer(w.layer + 1) else pool.forecastNext(w.layer + 1);
    };

    const hq2_ptr: [*]const u16 = @ptrCast(@alignCast(hq2_ref.buf.contents() + hq2_ref.off));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(wts_ref.buf.contents() + wts_ref.off));
    const yr_ptr: [*]f32 = @ptrCast(@alignCast(yr_ref.buf.contents() + yr_ref.off));
    const rc = hetero.tf_dsv41_sme_exl3_experts(
        hq2_ptr,
        picks_base,
        wts_ptr,
        &gate_tab,
        &up_tab,
        &down_tab,
        &cpu_experts,
        n_cpu,
        yr_ptr,
        R,
        H,
        W,
        K,
        E,
        c.swiglu_limit,
    );
    if (rc != 0) return error.PromptOffloadFailed;
    return true;
}
