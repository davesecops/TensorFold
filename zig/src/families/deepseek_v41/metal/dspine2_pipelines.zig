//! Metal compute pipelines and exact ABI wrappers for DeepSeek-V4.1 DSpine2-b8
//! (`dspine2_attn.metal`, `dspine2_spine.metal`, `dspine2_tail.metal`).

const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const glue = @import("glue.zig");

pub const Ref = glue.Ref;

pub const UnionArgs = extern struct {
    rows: u32,
    base_k: u32,
    aux_k: u32,
    out_k: u32,
};

pub const SwaCommitArgs = extern struct {
    rows: u32,
    head_dim: u32,
    rope_dim: u32,
    tgt_win_slots: u32,
    own_window: u32,
    own_slot_base: u32,
    mode: u32,
    positions: u32,
    eps: f32,
    pad: u32 = 0,
};

pub const AttnArgs = extern struct {
    asks: u32,
    n: u32,
    heads: u32,
    window: u32,
    sparse_topk: u32,
    causal_block: u32,
    scale: f32,
    o_groups: u32,
};

pub const AttnSplitArgs = extern struct {
    asks: u32,
    n: u32,
    heads: u32,
    window: u32,
    sparse_topk: u32,
    causal_block: u32,
    scale: f32,
    o_groups: u32,
    splits: u32,
    pad: u32 = 0,
};

pub const AttnAsk = extern struct {
    own_base: u32,
    win_first_mod: u32,
    win_count: u32,
    start_pos: u32,
    glob_pool_row0: u32,
    glob_count: u32,
    anchor_pos: u32,
    pad: u32 = 0,
};

pub const EarlyAcceptArgs = extern struct {
    start: u64,
    seed: u64,
    win_first: u64,
    win_end: u64,
    n: u32,
    block_size: u32,
    hidden: u32,
    vocab: u32,
    mask_token_id: u32,
    own_base: u32,
    own_window: u32,
    glob_pool_row0: u32,
    sparse_topk: u32,
    temp: f32,
    sampled: u32,
    skew: u32,
};

pub const QuantRowArgs = extern struct {
    rows: u32,
    dim: u32,
    out_stride: u32,
    out_col0: u32,
    scale_stride: u32,
    scale_col0: u32,
};

pub const TailCachedActArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    inter: u32,
    vocab: u32,
    pad: u32 = 0,
};

pub const AuxConcatNormArgs = extern struct {
    rows: u32,
    num_aux: u32,
    hidden: u32,
    eps: f32,
    norm_byte_offs: [9]u64 = @splat(0),
};

pub const AuxGateArgs = extern struct {
    rows: u32,
    rank: u32,
};

pub const ScaleAddArgs = extern struct {
    count: u32,
    scale: f32,
};

pub const ElemArgs = extern struct {
    count: u32,
};

pub const ConcatNormArgs = extern struct {
    rows: u32,
    hidden: u32,
    has_valid_mask: u32,
    eps: f32,
};

pub const EntryArgs = extern struct {
    asks: u32,
    block_size: u32,
    hidden: u32,
    hc_mult: u32,
    has_mtp: u32,
    has_slot_embed: u32,
    has_ctx_init: u32,
    pad: u32 = 0,
};

pub const Top16Args = extern struct {
    asks: u32,
    block_size: u32,
    hidden: u32,
    core_k: u32,
    top_m: u32,
    vocab: u32,
    beta: f32,
    pad: u32 = 0,
};

pub const SpineAttnArgs = extern struct {
    asks: u32,
    block_size: u32,
    spine_dim: u32,
    num_heads: u32,
    hop: u32,
    inv_sqrt_hd: f32,
};

pub const SpineLiftArgs = extern struct {
    rows: u32,
    block_size: u32,
    hidden: u32,
    hc_mult: u32,
    protect_slot0: u32,
    write_scale: f32,
};

pub const PostPreNormArgs = extern struct {
    rows: u32,
    norm_rows: u32,
    hidden: u32,
    eps: f32,
};

pub const HcPreNormArgs = extern struct {
    rows: u32,
    hidden: u32,
    eps: f32,
    pad: u32 = 0,
};

pub const TopkArgs = extern struct {
    rows: u32,
    vocab: u32,
    k_cand: u32,
    pad: u32 = 0,
};

pub const TailRmsArgs = extern struct {
    asks: u32,
    block_size: u32,
    hidden: u32,
    eps: f32,
};

pub const TailEmbedArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    hidden: u32,
    vocab: u32,
    eps: f32,
};

pub const TailActArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    inter: u32,
};

pub const TailAlignArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    hidden: u32,
    tail_scale1: f32,
    pad: u32 = 0,
};

pub const TailScoreArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    k_cand: u32,
    hidden: u32,
    vocab: u32,
};

pub const TailPickAsk = extern struct {
    seed: u64,
    pos0: u64,
    temp: f32,
    sampled: u32,
};

pub const TailPickArgs = extern struct {
    asks: u32,
    block_size: u32,
    step_s: u32,
    k_cand: u32,
    conf_scale_greedy: f32 = 2.0,
    conf_scale_sampled: f32 = 1.0,
};

pub const Pipelines = struct {
    // dspine2_attn.metal
    union_l32_l36: mtl.Pipeline,
    union_l32_l36_dyn: mtl.Pipeline,
    swa_commit: mtl.Pipeline,
    swa_commit_dyn: mtl.Pipeline,
    early_accept: mtl.Pipeline,
    attn_bf16: mtl.Pipeline,
    attn_part: mtl.Pipeline,
    attn_part_fp4: mtl.Pipeline,
    attn_merge: mtl.Pipeline,
    // dspine2_spine.metal
    aux_concat_norm: mtl.Pipeline,
    aux_gate_silu: mtl.Pipeline,
    bf16_scale_add: mtl.Pipeline,
    silu: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    concat_eh_norm: mtl.Pipeline,
    entry_fuse_expand: mtl.Pipeline,
    entry_slot0_rms: mtl.Pipeline,
    entry_slots_expand: mtl.Pipeline,
    top16_soft_emb: mtl.Pipeline,
    top16_select: mtl.Pipeline,
    top16_gather: mtl.Pipeline,
    spine_alibi_attn: mtl.Pipeline,
    spine_write_lift: mtl.Pipeline,
    post_pre_norm: mtl.Pipeline,
    hcpre_rmsnorm: mtl.Pipeline,
    // dspine2_tail.metal
    quant_rowwise_fp8: mtl.Pipeline,
    pass1_topk: mtl.Pipeline,
    tail_hoist_norm: mtl.Pipeline,
    tail_embed_norm: mtl.Pipeline,
    tail_swiglu_act: mtl.Pipeline,
    tail_swiglu_cached: mtl.Pipeline,
    tail_rms_align: mtl.Pipeline,
    tail_score_bf16: mtl.Pipeline,
    tail_score_fp8: mtl.Pipeline,
    tail_pick: mtl.Pipeline,

    pub fn loadQuantRowwise(device: mtl.Device) !mtl.Pipeline {
        const lib_tail = try mtl.Library.fromSource(device, sources.dsv41.keyed ++ sources.dsv41.dspine2_tail, mtl.CompileOptions.mlx());
        defer lib_tail.deinit();
        return mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_quant_rowwise_fp8", false);
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var p: Pipelines = undefined;
        const opts = mtl.CompileOptions.mlx();

        const lib_attn = try mtl.Library.fromSource(device, sources.dsv41.dspine2_attn, opts);
        defer lib_attn.deinit();
        p.union_l32_l36 = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_union_l32_l36", false);
        errdefer p.union_l32_l36.deinit();
        p.union_l32_l36_dyn = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_union_l32_l36_dyn", false);
        errdefer p.union_l32_l36_dyn.deinit();
        p.swa_commit = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_swa_commit", false);
        errdefer p.swa_commit.deinit();
        p.swa_commit_dyn = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_swa_commit_dyn", false);
        errdefer p.swa_commit_dyn.deinit();
        p.early_accept = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_early_accept", false);
        errdefer p.early_accept.deinit();
        p.attn_bf16 = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_attn_bf16", false);
        errdefer p.attn_bf16.deinit();
        p.attn_part = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_attn_part", false);
        errdefer p.attn_part.deinit();
        p.attn_part_fp4 = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_attn_part_fp4", false);
        errdefer p.attn_part_fp4.deinit();
        p.attn_merge = try mtl.Pipeline.init(device, lib_attn, "tf_dsv41_dspine2_attn_merge", false);
        errdefer p.attn_merge.deinit();

        const lib_spine = try mtl.Library.fromSource(device, sources.dsv41.dspine2_spine, opts);
        defer lib_spine.deinit();
        p.aux_concat_norm = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_aux_concat_norm", false);
        errdefer p.aux_concat_norm.deinit();
        p.aux_gate_silu = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_aux_gate_silu", false);
        errdefer p.aux_gate_silu.deinit();
        p.bf16_scale_add = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_bf16_scale_add", false);
        errdefer p.bf16_scale_add.deinit();
        p.silu = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_silu", false);
        errdefer p.silu.deinit();
        p.swiglu = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_swiglu", false);
        errdefer p.swiglu.deinit();
        p.concat_eh_norm = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_concat_eh_norm", false);
        errdefer p.concat_eh_norm.deinit();
        p.entry_fuse_expand = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_entry_fuse_expand", false);
        errdefer p.entry_fuse_expand.deinit();
        p.entry_slot0_rms = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_entry_slot0_rms", false);
        errdefer p.entry_slot0_rms.deinit();
        p.entry_slots_expand = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_entry_slots_expand", false);
        errdefer p.entry_slots_expand.deinit();
        p.top16_soft_emb = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_top16_soft_emb", false);
        errdefer p.top16_soft_emb.deinit();
        p.top16_select = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_top16_select", false);
        errdefer p.top16_select.deinit();
        p.top16_gather = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_top16_gather", false);
        errdefer p.top16_gather.deinit();
        p.spine_alibi_attn = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_spine_alibi_attn", false);
        errdefer p.spine_alibi_attn.deinit();
        p.spine_write_lift = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_spine_write_lift", false);
        errdefer p.spine_write_lift.deinit();
        p.post_pre_norm = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_post_pre_norm", false);
        errdefer p.post_pre_norm.deinit();
        p.hcpre_rmsnorm = try mtl.Pipeline.init(device, lib_spine, "tf_dsv41_dspine2_hcpre_rmsnorm", false);
        errdefer p.hcpre_rmsnorm.deinit();

        const lib_tail = try mtl.Library.fromSource(device, sources.dsv41.keyed ++ sources.dsv41.dspine2_tail, opts);
        defer lib_tail.deinit();
        p.quant_rowwise_fp8 = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_quant_rowwise_fp8", false);
        errdefer p.quant_rowwise_fp8.deinit();
        p.pass1_topk = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_pass1_topk", false);
        errdefer p.pass1_topk.deinit();
        p.tail_hoist_norm = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_hoist_norm", false);
        errdefer p.tail_hoist_norm.deinit();
        p.tail_embed_norm = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_embed_norm", false);
        errdefer p.tail_embed_norm.deinit();
        p.tail_swiglu_act = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_swiglu_act", false);
        errdefer p.tail_swiglu_act.deinit();
        p.tail_swiglu_cached = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_swiglu_cached", false);
        errdefer p.tail_swiglu_cached.deinit();
        p.tail_rms_align = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_rms_align", false);
        errdefer p.tail_rms_align.deinit();
        p.tail_score_bf16 = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_score_bf16", false);
        errdefer p.tail_score_bf16.deinit();
        p.tail_score_fp8 = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_score_fp8", false);
        errdefer p.tail_score_fp8.deinit();
        p.tail_pick = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_pick", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.union_l32_l36.deinit();
        p.union_l32_l36_dyn.deinit();
        p.swa_commit.deinit();
        p.swa_commit_dyn.deinit();
        p.early_accept.deinit();
        p.attn_bf16.deinit();
        p.attn_part.deinit();
        p.attn_part_fp4.deinit();
        p.attn_merge.deinit();
        p.aux_concat_norm.deinit();
        p.aux_gate_silu.deinit();
        p.bf16_scale_add.deinit();
        p.silu.deinit();
        p.swiglu.deinit();
        p.concat_eh_norm.deinit();
        p.entry_fuse_expand.deinit();
        p.entry_slot0_rms.deinit();
        p.entry_slots_expand.deinit();
        p.top16_soft_emb.deinit();
        p.top16_select.deinit();
        p.top16_gather.deinit();
        p.spine_alibi_attn.deinit();
        p.spine_write_lift.deinit();
        p.post_pre_norm.deinit();
        p.hcpre_rmsnorm.deinit();
        p.quant_rowwise_fp8.deinit();
        p.pass1_topk.deinit();
        p.tail_hoist_norm.deinit();
        p.tail_embed_norm.deinit();
        p.tail_swiglu_act.deinit();
        p.tail_swiglu_cached.deinit();
        p.tail_rms_align.deinit();
        p.tail_score_bf16.deinit();
        p.tail_score_fp8.deinit();
        p.tail_pick.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

pub fn encodeUnionL32L36(p: *const Pipelines, e: mtl.ComputeEncoder, l36: Ref, l32: Ref, out: Ref, a: UnionArgs) void {
    e.setPipeline(p.union_l32_l36);
    bind(e, &.{ l36, l32, out });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeUnionL32L36Dyn(p: *const Pipelines, e: mtl.ComputeEncoder, l36: Ref, l32: Ref, out_slot: Ref, out_db: Ref, result: Ref, a: UnionArgs) void {
    e.setPipeline(p.union_l32_l36_dyn);
    bind(e, &.{ l36, l32, out_slot, out_db, result });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSwaCommit(p: *const Pipelines, e: mtl.ComputeEncoder, k_raw: Ref, kv_norm: Ref, swa_gate: Ref, cs: Ref, pos: Ref, tgt_win: Ref, own_ring: Ref, a: SwaCommitArgs) void {
    e.setPipeline(p.swa_commit);
    bind(e, &.{ k_raw, kv_norm, swa_gate, cs, pos, tgt_win, own_ring });
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSwaCommitDyn(p: *const Pipelines, e: mtl.ComputeEncoder, k_raw: Ref, kv_norm: Ref, swa_gate: Ref, cs: Ref, pos: Ref, tgt_win: Ref, own_ring: Ref, result: Ref, a: SwaCommitArgs) void {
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
    a: EarlyAcceptArgs,
) void {
    e.setPipeline(p.early_accept);
    bind(e, &.{ tokens, picks, full_embed, fused_hidden, result, anc_pos, anc_ids, pos_rows, attn_ask, pick_ask, raw_embeds, anchor_prev_h, db_prev_h });
    e.setValue(a, 13);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSharedAttn(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, own_ring: Ref, glob_pool: Ref, glob_slots: Ref, block_kv: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, a: AttnArgs) void {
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
    a: AttnSplitArgs,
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
    a: AttnSplitArgs,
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
    a: AttnSplitArgs,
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

pub fn encodeAuxConcatNorm(p: *const Pipelines, e: mtl.ComputeEncoder, taps: Ref, l40: Ref, arena: Ref, aux_cat: Ref, l40_n: Ref, a: AuxConcatNormArgs) void {
    e.setPipeline(p.aux_concat_norm);
    bind(e, &.{ taps, l40, arena, aux_cat, l40_n });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.rows, a.num_aux + 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeAuxGateSilu(p: *const Pipelines, e: mtl.ComputeEncoder, a_lat: Ref, g_lat: Ref, g_bias: Ref, out: Ref, a: AuxGateArgs) void {
    e.setPipeline(p.aux_gate_silu);
    bind(e, &.{ a_lat, g_lat, g_bias, out });
    e.setValue(a, 4);
    e.dispatchThreads(mtl.Size.of(a.rank, a.rows, 1), mtl.Size.of(@min(a.rank, 256), 1, 1));
}

pub fn encodeBf16ScaleAdd(p: *const Pipelines, e: mtl.ComputeEncoder, a_in: Ref, b_in: Ref, out: Ref, count: u32, scale: f32) void {
    e.setPipeline(p.bf16_scale_add);
    bind(e, &.{ a_in, b_in, out });
    e.setValue(ScaleAddArgs{ .count = count, .scale = scale }, 3);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeSilu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, out: Ref, count: u32) void {
    e.setPipeline(p.silu);
    bind(e, &.{ x, out });
    e.setValue(ElemArgs{ .count = count }, 2);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeSwiglu(p: *const Pipelines, e: mtl.ComputeEncoder, g: Ref, d: Ref, out: Ref, count: u32) void {
    e.setPipeline(p.swiglu);
    bind(e, &.{ g, d, out });
    e.setValue(ElemArgs{ .count = count }, 3);
    e.dispatchThreads(mtl.Size.of(count, 1, 1), mtl.Size.of(@min(count, 256), 1, 1));
}

pub fn encodeConcatEhNorm(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, prev_h: Ref, enorm: Ref, hnorm: Ref, anc_pos: Ref, out_eh: Ref, a: ConcatNormArgs, block_size: u32) void {
    e.setPipeline(p.concat_eh_norm);
    bind(e, &.{ raw_embeds, prev_h, enorm, hnorm, anc_pos, out_eh });
    e.setValue(a, 6);
    e.setValue(block_size, 7);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntryFuseExpand(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, mtp_proj: Ref, mtp_gate: Ref, slot_embed: Ref, ctx_deltas: Ref, anc_pos: Ref, streams: Ref, pres: Ref, a: EntryArgs) void {
    e.setPipeline(p.entry_fuse_expand);
    bind(e, &.{ raw_embeds, mtp_proj, mtp_gate, slot_embed, ctx_deltas, anc_pos, streams, pres });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntrySlot0Rms(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, mtp_proj: Ref, mtp_gate: Ref, anc_pos: Ref, streams: Ref, pres: Ref, entry_rms: Ref, a: EntryArgs) void {
    e.setPipeline(p.entry_slot0_rms);
    bind(e, &.{ raw_embeds, mtp_proj, mtp_gate, anc_pos, streams, pres, entry_rms });
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeEntrySlotsExpand(p: *const Pipelines, e: mtl.ComputeEncoder, raw_embeds: Ref, slot_embed: Ref, ctx_deltas: Ref, entry_rms: Ref, streams: Ref, a: EntryArgs) void {
    if (a.block_size <= 1) return;
    e.setPipeline(p.entry_slots_expand);
    bind(e, &.{ raw_embeds, slot_embed, ctx_deltas, entry_rms, streams });
    e.setValue(a, 5);
    const gx = ((a.hidden + 3) / 4 + 63) / 64;
    e.dispatchGroups(mtl.Size.of(gx, a.asks * (a.block_size - 1), 1), mtl.Size.of(64, 1, 1));
}

pub fn encodeTop16SoftEmb(p: *const Pipelines, e: mtl.ComputeEncoder, logits_core: Ref, emb_core: Ref, full_embed: Ref, anchor_ids: Ref, e_in: Ref, a: Top16Args) void {
    e.setPipeline(p.top16_soft_emb);
    bind(e, &.{ logits_core, emb_core, full_embed, anchor_ids, e_in });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.asks * a.block_size, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Select(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits_core: Ref,
    top_idx: Ref,
    top_prob: Ref,
    a: Top16Args,
) void {
    e.setPipeline(p.top16_select);
    bind(e, &.{ logits_core, top_idx, top_prob });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.asks * (a.block_size - 1), 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Gather(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    top_idx: Ref,
    top_prob: Ref,
    emb_core: Ref,
    full_embed: Ref,
    anchor_ids: Ref,
    e_in: Ref,
    a: Top16Args,
) void {
    e.setPipeline(p.top16_gather);
    bind(e, &.{ top_idx, top_prob, emb_core, full_embed, anchor_ids, e_in });
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((a.hidden + 255) / 256, a.asks * a.block_size, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTop16Split(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    logits_core: Ref,
    top_idx: Ref,
    top_prob: Ref,
    emb_core: Ref,
    full_embed: Ref,
    anchor_ids: Ref,
    e_in: Ref,
    a: Top16Args,
) void {
    encodeTop16Select(p, e, logits_core, top_idx, top_prob, a);
    e.barrier();
    encodeTop16Gather(p, e, top_idx, top_prob, emb_core, full_embed, anchor_ids, e_in, a);
}

pub fn encodeSpineAlibiAttn(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k: Ref, v: Ref, slopes: Ref, rec_bias: Ref, u_prev: Ref, u_next_f32: Ref, u_next_bf16: Ref, a: SpineAttnArgs) void {
    const hd = a.spine_dim / a.num_heads;
    e.setPipeline(p.spine_alibi_attn);
    bind(e, &.{ q, k, v, slopes, rec_bias, u_prev, u_next_f32, u_next_bf16 });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.num_heads, a.asks, 1), mtl.Size.of(hd, 1, 1));
}

pub fn encodeSpineWriteLift(p: *const Pipelines, e: mtl.ComputeEncoder, h_pre: Ref, write_out: Ref, pre_mix: Ref, streams: Ref, a: SpineLiftArgs) void {
    e.setPipeline(p.spine_write_lift);
    bind(e, &.{ h_pre, write_out, pre_mix, streams });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePostPreNorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    aout: Ref,
    res: Ref,
    post: Ref,
    comb: Ref,
    pre: Ref,
    read_norm: Ref,
    x1_out: Ref,
    h_pre: Ref,
    sp_hn: Ref,
    a: PostPreNormArgs,
) void {
    e.setPipeline(p.post_pre_norm);
    bind(e, &.{ aout, res, post, comb, pre, read_norm, x1_out, h_pre, sp_hn });
    e.setValue(a, 9);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeHcPreRmsnorm(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    streams: Ref,
    pre: Ref,
    norm: Ref,
    hf: Ref,
    hfn: Ref,
    a: HcPreNormArgs,
) void {
    e.setPipeline(p.hcpre_rmsnorm);
    bind(e, &.{ streams, pre, norm, hf, hfn });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePass1Topk(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, out_ids: Ref, out_vals: Ref, a: TopkArgs) void {
    e.setPipeline(p.pass1_topk);
    bind(e, &.{ logits, out_ids, out_vals });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn encodeTailHoistNorm(p: *const Pipelines, e: mtl.ComputeEncoder, h_base: Ref, h_norm: Ref, rms_base: Ref, hn_out: Ref, a: TailRmsArgs) void {
    e.setPipeline(p.tail_hoist_norm);
    bind(e, &.{ h_base, h_norm, rms_base, hn_out });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks * (a.block_size - 1), 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailEmbedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, out_tokens: Ref, full_embed: Ref, emb_norm: Ref, en_out: Ref, a: TailEmbedArgs) void {
    e.setPipeline(p.tail_embed_norm);
    bind(e, &.{ out_tokens, full_embed, emb_norm, en_out });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeQuantRowwiseFp8(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, src: Ref, out_codes: Ref, out_scales: Ref, a: QuantRowArgs) void {
    e.setPipeline(pipe);
    bind(e, &.{ src, out_codes, out_scales });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailSwigluAct(p: *const Pipelines, e: mtl.ComputeEncoder, g_h: Ref, g_e: Ref, u_h: Ref, u_e: Ref, act: Ref, a: TailActArgs) void {
    e.setPipeline(p.tail_swiglu_act);
    bind(e, &.{ g_h, g_e, u_h, u_e, act });
    e.setValue(a, 5);
    e.dispatchThreads(mtl.Size.of(a.inter, a.asks, 1), mtl.Size.of(@min(a.inter, 256), 1, 1));
}

pub fn encodeTailSwigluCached(p: *const Pipelines, e: mtl.ComputeEncoder, out_tokens: Ref, g_h: Ref, u_h: Ref, gu_codes: Ref, gu_scales: Ref, act: Ref, a: TailCachedActArgs) void {
    e.setPipeline(p.tail_swiglu_cached);
    bind(e, &.{ out_tokens, g_h, u_h, gu_codes, gu_scales, act });
    e.setValue(a, 6);
    const gx = (a.inter + 3) / 4;
    e.dispatchThreads(mtl.Size.of(gx, a.asks, 1), mtl.Size.of(@min(gx, 256), 1, 1));
}

pub fn encodeTailRmsAlign(p: *const Pipelines, e: mtl.ComputeEncoder, h_base: Ref, down_out: Ref, rms_base: Ref, h_corr: Ref, a: TailAlignArgs) void {
    e.setPipeline(p.tail_rms_align);
    bind(e, &.{ h_base, down_out, rms_base, h_corr });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailScoreBf16(p: *const Pipelines, e: mtl.ComputeEncoder, h_corr: Ref, lm_head: Ref, cand_ids: Ref, scores: Ref, a: TailScoreArgs) void {
    e.setPipeline(p.tail_score_bf16);
    bind(e, &.{ h_corr, lm_head, cand_ids, scores });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of((a.k_cand + 7) / 8, a.asks, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailScoreFp8(p: *const Pipelines, e: mtl.ComputeEncoder, h_corr: Ref, lm_codes: Ref, lm_scales: Ref, cand_ids: Ref, scores: Ref, a: TailScoreArgs) void {
    e.setPipeline(p.tail_score_fp8);
    bind(e, &.{ h_corr, lm_codes, lm_scales, cand_ids, scores });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of((a.k_cand + 7) / 8, a.asks, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeTailPick(p: *const Pipelines, e: mtl.ComputeEncoder, scores: Ref, cand_ids: Ref, pick_asks: Ref, out_tokens: Ref, out_conf: Ref, a: TailPickArgs) void {
    e.setPipeline(p.tail_pick);
    bind(e, &.{ scores, cand_ids, pick_asks, out_tokens, out_conf });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(a.asks, 1, 1), mtl.Size.of(256, 1, 1));
}

test "dspine2 pipelines: Metal struct ABIs match exact sizes and alignments" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(UnionArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(SwaCommitArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(AttnArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(AttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(AttnAsk));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(EarlyAcceptArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(QuantRowArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(TailCachedActArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(EntryArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Top16Args));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(SpineAttnArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(SpineLiftArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(TailPickAsk));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(AuxConcatNormArgs));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(AuxConcatNormArgs));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(AuxConcatNormArgs, "norm_byte_offs"));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(PostPreNormArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(HcPreNormArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(TailPickArgs));
}
