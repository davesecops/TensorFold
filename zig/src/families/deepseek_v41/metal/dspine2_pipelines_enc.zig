//! Compute encoder dispatch wrappers for DeepSeek-V4.1 DSpine2-b8 Metal pipelines.
const mtl = @import("metal");
const dp = @import("dspine2_pipelines.zig");

const Pipelines = dp.Pipelines;
const Ref = dp.Ref;

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

pub fn encodeUnionL32L36(p: *const Pipelines, e: mtl.ComputeEncoder, l36: Ref, l32: Ref, out: Ref, a: dp.UnionArgs) void {
    e.setPipeline(p.union_l32_l36);
    bind(e, &.{ l36, l32, out });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeUnionL32L36Dyn(p: *const Pipelines, e: mtl.ComputeEncoder, l36: Ref, l32: Ref, out_slot: Ref, out_db: Ref, result: Ref, a: dp.UnionArgs) void {
    e.setPipeline(p.union_l32_l36_dyn);
    bind(e, &.{ l36, l32, out_slot, out_db, result });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSwaCommit(p: *const Pipelines, e: mtl.ComputeEncoder, k_raw: Ref, kv_norm: Ref, swa_gate: Ref, cs: Ref, pos: Ref, tgt_win: Ref, own_ring: Ref, a: dp.SwaCommitArgs) void {
    e.setPipeline(p.swa_commit);
    bind(e, &.{ k_raw, kv_norm, swa_gate, cs, pos, tgt_win, own_ring });
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSwaCommitDyn(p: *const Pipelines, e: mtl.ComputeEncoder, k_raw: Ref, kv_norm: Ref, swa_gate: Ref, cs: Ref, pos: Ref, tgt_win: Ref, own_ring: Ref, result: Ref, a: dp.SwaCommitArgs) void {
    e.setPipeline(p.swa_commit_dyn);
    bind(e, &.{ k_raw, kv_norm, swa_gate, cs, pos, tgt_win, own_ring });
    e.setValue(a, 7);
    e.setBuffer(result.buf, result.off, 8);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEarlyAccept(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    tokens: Ref,
    picks: Ref,
    full_embed: Ref,
    fused_hidden: Ref,
    result: Ref,
    anc_pos: Ref,
    anc_ids: Ref,
    pos_rows: Ref,
    attn_ask: Ref,
    pick_ask: Ref,
    raw_embeds: Ref,
    anchor_prev_h: Ref,
    db_prev_h: Ref,
    a: dp.EarlyAcceptArgs,
) void {
    e.setPipeline(p.early_accept);
    bind(e, &.{ tokens, picks, full_embed, fused_hidden, result, anc_pos, anc_ids, pos_rows, attn_ask, pick_ask, raw_embeds, anchor_prev_h, db_prev_h });
    e.setValue(a, 13);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSharedAttn(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, own_ring: Ref, glob_pool: Ref, glob_slots: Ref, block_kv: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, a: dp.AttnArgs) void {
    e.setPipeline(p.attn_bf16);
    bind(e, &.{ q, own_ring, glob_pool, glob_slots, block_kv, asks_ref, sk, cs, o });
    e.setValue(a, 9);
    e.dispatchGroups(mtl.Size.of(a.heads, a.asks, 1), mtl.Size.of(32 * a.n, 1, 1));
}

pub fn encodeSharedAttnSplitK(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    own_ring: Ref,
    glob_pool: Ref,
    glob_slots: Ref,
    block_kv: Ref,
    asks_ref: Ref,
    parts: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    a: dp.AttnSplitArgs,
) void {
    encodeSharedAttnSplitKWith(p, p.attn_part, e, q, own_ring, glob_pool, glob_slots, block_kv, asks_ref, parts, sk, cs, o, a);
}

pub fn encodeSharedAttnSplitKFp4(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    own_ring: Ref,
    glob_fp4: Ref,
    glob_slots: Ref,
    block_kv: Ref,
    asks_ref: Ref,
    parts: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    a: dp.AttnSplitArgs,
) void {
    encodeSharedAttnSplitKWith(p, p.attn_part_fp4, e, q, own_ring, glob_fp4, glob_slots, block_kv, asks_ref, parts, sk, cs, o, a);
}

fn encodeSharedAttnSplitKWith(
    p: *const Pipelines,
    part_pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    q: Ref,
    own_ring: Ref,
    glob_kv: Ref,
    glob_slots: Ref,
    block_kv: Ref,
    asks_ref: Ref,
    parts: Ref,
    sk: Ref,
    cs: Ref,
    o: Ref,
    a: dp.AttnSplitArgs,
) void {
    e.setPipeline(part_pipe);
    bind(e, &.{ q, own_ring, glob_kv, glob_slots, block_kv, asks_ref, parts });
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.heads, a.splits, a.asks), mtl.Size.of(32 * a.n, 1, 1));
    e.barrier();
    e.setPipeline(p.attn_merge);
    bind(e, &.{ parts, asks_ref, sk, cs, o });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.heads, a.asks, 1), mtl.Size.of(32 * a.n, 1, 1));
}

pub fn encodeAuxConcatNorm(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, l40: Ref, arena: Ref, aux_cat: Ref, l40_n: Ref, a: dp.AuxConcatNormArgs) void {
    e.setPipeline(p.aux_concat_norm);
    bind(e, &.{ taps, l40, arena, aux_cat, l40_n });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.rows, a.num_aux + 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeAuxGateSilu(p: *const Pipelines, e: mtl.ComputeEncoder, a_lat: Ref, g_lat: Ref, g_bias: Ref, out: Ref, a: dp.AuxGateArgs) void {
    e.setPipeline(p.aux_gate_silu);
    bind(e, &.{ a_lat, g_lat, g_bias, out });
    e.setValue(a, 4);
    e.dispatchThreads(mtl.Size.of(a.rank, a.rows, 1), mtl.Size.of(@min(a.rank, 256), 1, 1));
}

pub fn encodeBf16ScaleAdd(p: *const Pipelines, e: mtl.ComputeEncoder, a_in: Ref, b_in: Ref, out: Ref, count: u32, scale: f32) void {
    e.setPipeline(p.bf16_scale_add);
    bind(e, &.{ a_in, b_in, out });
    e.setValue(dp.ScaleAddArgs{ .count = count, .scale = scale }, 3);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeSilu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, out: Ref, count: u32) void {
    e.setPipeline(p.silu);
    bind(e, &.{ x, out });
    e.setValue(dp.ElemArgs{ .count = count }, 2);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeSwiglu(p: *const Pipelines, e: mtl.ComputeEncoder, g: Ref, d: Ref, out: Ref, count: u32) void {
    e.setPipeline(p.swiglu);
    bind(e, &.{ g, d, out });
    e.setValue(dp.ElemArgs{ .count = count }, 3);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeConcatEhNorm(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, prev_h: Ref, enorm: Ref, hnorm: Ref, anc_pos: Ref, out_eh: Ref, a: dp.ConcatNormArgs, block_size: u32) void {
    e.setPipeline(p.concat_eh_norm);
    bind(e, &.{ raw_embeds, prev_h, enorm, hnorm, anc_pos, out_eh });
    e.setValue(a, 6);
    e.setValue(block_size, 7);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntryFuseExpand(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, mtp_proj: Ref, mtp_gate: Ref, slot_embed: Ref, ctx_deltas: Ref, anc_pos: Ref, streams: Ref, pres: Ref, a: dp.EntryArgs) void {
    e.setPipeline(p.entry_fuse_expand);
    bind(e, &.{ raw_embeds, mtp_proj, mtp_gate, slot_embed, ctx_deltas, anc_pos, streams, pres });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntrySlot0Rms(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, mtp_proj: Ref, mtp_gate: Ref, anc_pos: Ref, streams: Ref, pres: Ref, entry_rms: Ref, a: dp.EntryArgs) void {
    e.setPipeline(p.entry_slot0_rms);
    bind(e, &.{ raw_embeds, mtp_proj, mtp_gate, anc_pos, streams, pres, entry_rms });
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntrySlotsExpand(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, slot_embed: Ref, ctx_deltas: Ref, entry_rms: Ref, streams: Ref, a: dp.EntryArgs) void {
    if (a.block_size <= 1) return;
    e.setPipeline(p.entry_slots_expand);
    bind(e, &.{ raw_embeds, slot_embed, ctx_deltas, entry_rms, streams });
    e.setValue(a, 5);
    const gx = ((a.hidden + 3) / 4 + 63) / 64;
    e.dispatchGroups(mtl.Size.of(gx, a.asks * (a.block_size - 1), 1), mtl.Size.of(64, 1, 1));
}

pub fn encodeTop16SoftEmb(p: *const Pipelines, e: mtl.ComputeEncoder, logits_core: Ref, emb_core: Ref, full_embed: Ref, anchor_ids: Ref, e_in: Ref, a: dp.Top16Args) void {
    e.setPipeline(p.top16_soft_emb);
    bind(e, &.{ logits_core, emb_core, full_embed, anchor_ids, e_in });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.asks * a.block_size, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Select(p: *const Pipelines, e: mtl.ComputeEncoder, logits_core: Ref, top_idx: Ref, top_prob: Ref, a: dp.Top16Args) void {
    e.setPipeline(p.top16_select);
    bind(e, &.{ logits_core, top_idx, top_prob });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.asks * (a.block_size - 1), 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Gather(p: *const Pipelines, e: mtl.ComputeEncoder, top_idx: Ref, top_prob: Ref, emb_core: Ref, full_embed: Ref, anchor_ids: Ref, e_in: Ref, a: dp.Top16Args) void {
    e.setPipeline(p.top16_gather);
    bind(e, &.{ top_idx, top_prob, emb_core, full_embed, anchor_ids, e_in });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((a.hidden + 255) / 256, a.asks * a.block_size, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Split(p: *const Pipelines, e: mtl.ComputeEncoder, logits_core: Ref, top_idx: Ref, top_prob: Ref, emb_core: Ref, full_embed: Ref, anchor_ids: Ref, e_in: Ref, a: dp.Top16Args) void {
    encodeTop16Select(p, e, logits_core, top_idx, top_prob, a);
    e.barrier();
    encodeTop16Gather(p, e, top_idx, top_prob, emb_core, full_embed, anchor_ids, e_in, a);
}

pub fn encodeSpineAlibiAttn(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k: Ref, v: Ref, slopes: Ref, rec_bias: Ref, u_prev: Ref, u_next_f32: Ref, u_next_bf16: Ref, a: dp.SpineAttnArgs) void {
    const hd = a.spine_dim / a.num_heads;
    e.setPipeline(p.spine_alibi_attn);
    bind(e, &.{ q, k, v, slopes, rec_bias, u_prev, u_next_f32, u_next_bf16 });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.num_heads, a.asks, 1), mtl.Size.of(hd, 1, 1));
}

pub fn encodeSpineWriteLift(p: *const Pipelines, e: mtl.ComputeEncoder, h_pre: Ref, write_out: Ref, pre_mix: Ref, streams: Ref, a: dp.SpineLiftArgs) void {
    e.setPipeline(p.spine_write_lift);
    bind(e, &.{ h_pre, write_out, pre_mix, streams });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePostPreNorm(p: *const Pipelines, e: mtl.ComputeEncoder, aout: Ref, res: Ref, post: Ref, comb: Ref, pre: Ref, read_norm: Ref, x1_out: Ref, h_pre: Ref, sp_hn: Ref, a: dp.PostPreNormArgs) void {
    e.setPipeline(p.post_pre_norm);
    bind(e, &.{ aout, res, post, comb, pre, read_norm, x1_out, h_pre, sp_hn });
    e.setValue(a, 9);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeHcPreRmsnorm(p: *const Pipelines, e: mtl.ComputeEncoder, streams: Ref, pre: Ref, norm: Ref, hf: Ref, hfn: Ref, a: dp.HcPreNormArgs) void {
    e.setPipeline(p.hcpre_rmsnorm);
    bind(e, &.{ streams, pre, norm, hf, hfn });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePass1Topk(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, out_ids: Ref, out_vals: Ref, a: dp.TopkArgs) void {
    e.setPipeline(p.pass1_topk);
    bind(e, &.{ logits, out_ids, out_vals });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn encodeTailHoistNorm(p: *const Pipelines, e: mtl.ComputeEncoder, h_base: Ref, h_norm: Ref, rms_base: Ref, hn_out: Ref, a: dp.TailRmsArgs) void {
    e.setPipeline(p.tail_hoist_norm);
    bind(e, &.{ h_base, h_norm, rms_base, hn_out });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks * (a.block_size - 1), 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailEmbedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, out_tokens: Ref, full_embed: Ref, emb_norm: Ref, en_out: Ref, a: dp.TailEmbedArgs) void {
    e.setPipeline(p.tail_embed_norm);
    bind(e, &.{ out_tokens, full_embed, emb_norm, en_out });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeQuantRowwiseFp8(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, src: Ref, out_codes: Ref, out_scales: Ref, a: dp.QuantRowArgs) void {
    e.setPipeline(pipe);
    bind(e, &.{ src, out_codes, out_scales });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailSwigluAct(p: *const Pipelines, e: mtl.ComputeEncoder, g_h: Ref, g_e: Ref, u_h: Ref, u_e: Ref, act: Ref, a: dp.TailActArgs) void {
    e.setPipeline(p.tail_swiglu_act);
    bind(e, &.{ g_h, g_e, u_h, u_e, act });
    e.setValue(a, 5);
    e.dispatchThreads(mtl.Size.of(a.inter, a.asks, 1), mtl.Size.of(@min(a.inter, 256), 1, 1));
}

pub fn encodeTailSwigluCached(p: *const Pipelines, e: mtl.ComputeEncoder, out_tokens: Ref, g_h: Ref, u_h: Ref, gu_codes: Ref, gu_scales: Ref, act: Ref, a: dp.TailCachedActArgs) void {
    e.setPipeline(p.tail_swiglu_cached);
    bind(e, &.{ out_tokens, g_h, u_h, gu_codes, gu_scales, act });
    e.setValue(a, 6);
    const gx = (a.inter + 3) / 4;
    e.dispatchThreads(mtl.Size.of(gx, a.asks, 1), mtl.Size.of(@min(gx, 256), 1, 1));
}

pub fn encodeTailRmsAlign(p: *const Pipelines, e: mtl.ComputeEncoder, h_base: Ref, down_out: Ref, rms_base: Ref, h_corr: Ref, a: dp.TailAlignArgs) void {
    e.setPipeline(p.tail_rms_align);
    bind(e, &.{ h_base, down_out, rms_base, h_corr });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailScoreBf16(p: *const Pipelines, e: mtl.ComputeEncoder, h_corr: Ref, lm_head: Ref, cand_ids: Ref, scores: Ref, a: dp.TailScoreArgs) void {
    e.setPipeline(p.tail_score_bf16);
    bind(e, &.{ h_corr, lm_head, cand_ids, scores });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of((a.k_cand + 7) / 8, a.asks, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailScoreFp8(p: *const Pipelines, e: mtl.ComputeEncoder, h_corr: Ref, lm_codes: Ref, lm_scales: Ref, cand_ids: Ref, scores: Ref, a: dp.TailScoreArgs) void {
    e.setPipeline(p.tail_score_fp8);
    bind(e, &.{ h_corr, lm_codes, lm_scales, cand_ids, scores });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of((a.k_cand + 7) / 8, a.asks, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailPick(p: *const Pipelines, e: mtl.ComputeEncoder, scores: Ref, cand_ids: Ref, pick_asks: Ref, out_tokens: Ref, out_conf: Ref, a: dp.TailPickArgs) void {
    e.setPipeline(p.tail_pick);
    bind(e, &.{ scores, cand_ids, pick_asks, out_tokens, out_conf });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}
