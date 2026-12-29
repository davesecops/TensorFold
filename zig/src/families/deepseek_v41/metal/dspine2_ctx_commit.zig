//! Dynamic behind-verify DSpine2-b8 commit encoders (overlapped picks + aux_fusion + parallel Own-SWA commit waves).
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const glue = @import("glue.zig");
const pipelines = @import("pipelines.zig");
const dw = @import("dspine2_weights.zig");
const dp = @import("dspine2_pipelines.zig");
const dctx = @import("dspine2_ctx.zig");

const Config = host.config.Config;
const Ref = glue.Ref;
const Context = dctx.Context;

/// Dynamic commit Phase A: runs `aux_hidden_fusion` concurrently with preceding `picks` and then `early_accept`.
pub fn encodeCommitDynamicPrep(
    cx: *Context,
    e: mtl.ComputeEncoder,
    p: *const pipelines.Pipelines,
    dsp: *const dp.Pipelines,
    w: *const dw.Weights,
    full_embed: Ref,
    slot: u32,
    start: u64,
    taps_ref: Ref,
    l40_ref: Ref,
    tokens_ref: Ref,
    picks_ref: Ref,
    result_ref: Ref,
    anc_pos_ref: Ref,
    anc_ids_ref: Ref,
    pos_rows_ref: Ref,
    attn_ask_ref: Ref,
    pick_ask_ref: Ref,
    raw_embeds_ref: Ref,
    db_prev_h_ref: Ref,
    accept_args: dp.EarlyAcceptArgs,
) !Ref {
    const n = accept_args.n;
    if (n == 0 or n > cx.dc.sliding_window or slot >= cx.slots) return error.BadRows;
    const H: u32 = cx.dc.hidden_size;

    const pos_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (cx.cs.pos.buf.contents() + cx.cs.pos.off)[0 .. @as(usize, n) * 4]));
    for (0..n) |r| pos_slice[r] = @intCast(start + r);

    const fused_src = try cx.encodeAuxFusion(e, p, dsp, w, taps_ref, l40_ref, n);
    if (w.aux_fusion == null) e.barrier();

    const dst_prev: Ref = .{ .buf = cx.anchor_prev_hidden, .off = @as(usize, slot) * H * 2 };
    dp.encodeEarlyAccept(
        dsp,
        e,
        tokens_ref,
        picks_ref,
        full_embed,
        fused_src,
        result_ref,
        anc_pos_ref,
        anc_ids_ref,
        pos_rows_ref,
        attn_ask_ref,
        pick_ask_ref,
        raw_embeds_ref,
        dst_prev,
        db_prev_h_ref,
        accept_args,
    );
    e.barrier();
    return fused_src;
}

/// Dynamic commit Phase B Wave 1 (overlaps with Entry `concat_eh_norm`): `union_l32_l36_dyn` + SWA `in_norm`.
pub fn encodeCommitTailWave1(
    cx: *const Context,
    e: mtl.ComputeEncoder,
    p: *const pipelines.Pipelines,
    dsp: *const dp.Pipelines,
    w: *const dw.Weights,
    slot: u32,
    n: u32,
    fused_src: Ref,
    sel_l32_ref: Ref,
    sel_l36_ref: Ref,
    db_glob_slots_ref: Ref,
    result_ref: Ref,
) void {
    const dst_sp: Ref = .{ .buf = cx.anchor_sparse_slots, .off = @as(usize, slot) * cx.dc.sparse_topk * 4 };
    dp.encodeUnionL32L36Dyn(dsp, e, sel_l36_ref, sel_l32_ref, dst_sp, db_glob_slots_ref, result_ref, .{
        .rows = 1,
        .base_k = pipelines.attn.max_selected,
        .aux_k = if (cx.dc.multi_index == .union_l32_l36) pipelines.attn.max_selected else 0,
        .out_k = cx.dc.sparse_topk,
    });
    if (cx.parallelSwaEnabled()) {
        const H: u32 = cx.dc.hidden_size;
        for (0..cx.dc.num_stages) |st| {
            glue.rmsnorm(&p.glue, e, fused_src, w.swa[st].in_norm, cx.cs.swa_in[st], n, H, cx.dc.rms_norm_eps);
        }
    }
}

/// Dynamic commit Phase B Wave 2 (overlaps with Entry `mtp_eh_proj` + `ctx_down`): parallel SWA `wkv` GEMMs.
pub fn encodeCommitTailWave2(
    cx: *const Context,
    e: mtl.ComputeEncoder,
    p: *const pipelines.Pipelines,
    w: *const dw.Weights,
    n: u32,
) !void {
    if (!cx.parallelSwaEnabled()) return;
    const H: u32 = cx.dc.hidden_size;
    const D: u32 = cx.dc.head_dim;
    for (0..cx.dc.num_stages) |st| {
        try glue.mv(&p.glue, e, cx.cs.swa_in[st], w.swa[st].wkv, cx.cs.swa_k[st], n, H, D, false);
    }
}

/// Dynamic commit Phase B Wave 3 (overlaps with Entry `silu` + `entry_slot0_rms`): parallel `swa_commit_dyn`.
pub fn encodeCommitTailWave3(
    cx: *const Context,
    e: mtl.ComputeEncoder,
    c: *const Config,
    p: *const pipelines.Pipelines,
    dsp: *const dp.Pipelines,
    w: *const dw.Weights,
    tables: *const rope.Tables,
    target_kv: *const kv.Slot,
    slot: u32,
    n: u32,
    fused_src: Ref,
    result_ref: Ref,
) !void {
    if (cx.dc.hybrid_swa == .none) return;
    const H: u32 = cx.dc.hidden_size;
    const D: u32 = cx.dc.head_dim;
    const win_slots = kv.windowSlots(c);
    const cs_ref: Ref = .{ .buf = tables.compressed };
    const mode_u32: u32 = if (cx.dc.hybrid_swa == .residual) 1 else 2;
    if (cx.parallelSwaEnabled()) {
        for (0..cx.dc.num_stages) |st| {
            const sw = w.swa[st];
            const tgt_layer = cx.dc.window_kv_layers.items()[st];
            const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
            dp.encodeSwaCommitDyn(dsp, e, cx.cs.swa_k[st], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, result_ref, .{
                .rows = n,
                .head_dim = D,
                .rope_dim = cx.dc.rope_dim,
                .tgt_win_slots = win_slots,
                .own_window = cx.dc.sliding_window,
                .own_slot_base = slot * cx.dc.sliding_window,
                .mode = mode_u32,
                .positions = @intCast(tables.positions),
                .eps = cx.dc.rms_norm_eps,
            });
        }
    } else {
        for (0..cx.dc.num_stages) |st| {
            const sw = w.swa[st];
            const tgt_layer = cx.dc.window_kv_layers.items()[st];
            const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
            glue.rmsnorm(&p.glue, e, fused_src, sw.in_norm, cx.cs.swa_in[0], n, H, cx.dc.rms_norm_eps);
            e.barrier();
            try glue.mv(&p.glue, e, cx.cs.swa_in[0], sw.wkv, cx.cs.swa_k[0], n, H, D, false);
            e.barrier();
            dp.encodeSwaCommitDyn(dsp, e, cx.cs.swa_k[0], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, result_ref, .{
                .rows = n,
                .head_dim = D,
                .rope_dim = cx.dc.rope_dim,
                .tgt_win_slots = win_slots,
                .own_window = cx.dc.sliding_window,
                .own_slot_base = slot * cx.dc.sliding_window,
                .mode = mode_u32,
                .positions = @intCast(tables.positions),
                .eps = cx.dc.rms_norm_eps,
            });
            e.barrier();
        }
    }
}

/// Dynamic behind-verify commit combining Prep + Tail waves into one call.
pub fn encodeCommitDynamic(
    cx: *Context,
    e: mtl.ComputeEncoder,
    c: *const Config,
    p: *const pipelines.Pipelines,
    dsp: *const dp.Pipelines,
    w: *const dw.Weights,
    tables: *const rope.Tables,
    target_kv: *const kv.Slot,
    full_embed: Ref,
    slot: u32,
    start: u64,
    taps_ref: Ref,
    l40_ref: Ref,
    sel_l32_ref: Ref,
    sel_l36_ref: Ref,
    tokens_ref: Ref,
    picks_ref: Ref,
    result_ref: Ref,
    anc_pos_ref: Ref,
    anc_ids_ref: Ref,
    pos_rows_ref: Ref,
    attn_ask_ref: Ref,
    pick_ask_ref: Ref,
    raw_embeds_ref: Ref,
    db_prev_h_ref: Ref,
    db_glob_slots_ref: Ref,
    accept_args: dp.EarlyAcceptArgs,
) !void {
    const n = accept_args.n;
    const fused_src = try encodeCommitDynamicPrep(
        cx,
        e,
        p,
        dsp,
        w,
        full_embed,
        slot,
        start,
        taps_ref,
        l40_ref,
        tokens_ref,
        picks_ref,
        result_ref,
        anc_pos_ref,
        anc_ids_ref,
        pos_rows_ref,
        attn_ask_ref,
        pick_ask_ref,
        raw_embeds_ref,
        db_prev_h_ref,
        accept_args,
    );
    encodeCommitTailWave1(cx, e, p, dsp, w, slot, n, fused_src, sel_l32_ref, sel_l36_ref, db_glob_slots_ref, result_ref);
    e.barrier();
    if (cx.parallelSwaEnabled()) {
        try encodeCommitTailWave2(cx, e, p, w, n);
        e.barrier();
    }
    try encodeCommitTailWave3(cx, e, c, p, dsp, w, tables, target_kv, slot, n, fused_src, result_ref);
    if (cx.parallelSwaEnabled()) e.barrier();
}
