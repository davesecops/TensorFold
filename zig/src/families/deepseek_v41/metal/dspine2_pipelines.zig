//! Metal compute pipelines and exact ABI structs for DeepSeek-V4.1 DSpine2-b8 kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const glue = @import("glue.zig");
const enc = @import("dspine2_pipelines_enc.zig");

pub const Ref = glue.Ref;

const src_attn_mqa = @embedFile("dspine2_attn_mqa.metal");
const src_spine_top16 = @embedFile("dspine2_spine_top16.metal");
const src_spine_lift = @embedFile("dspine2_spine_lift.metal");
const src_tail_step = @embedFile("dspine2_tail_step.metal");

pub const UnionArgs = extern struct { rows: u32, base_k: u32, aux_k: u32, out_k: u32 };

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

pub const QuantRowArgs = extern struct { rows: u32, dim: u32, out_stride: u32, out_col0: u32, scale_stride: u32, scale_col0: u32 };
pub const TailCachedActArgs = extern struct { asks: u32, block_size: u32, step_s: u32, inter: u32, vocab: u32, pad: u32 = 0 };
pub const AuxConcatNormArgs = extern struct { rows: u32, num_aux: u32, hidden: u32, eps: f32, norm_byte_offs: [9]u64 = @splat(0) };
pub const AuxGateArgs = extern struct { rows: u32, rank: u32 };
pub const ScaleAddArgs = extern struct { count: u32, scale: f32 };
pub const ElemArgs = extern struct { count: u32 };
pub const ConcatNormArgs = extern struct { rows: u32, hidden: u32, has_valid_mask: u32, eps: f32 };
pub const EntryArgs = extern struct { asks: u32, block_size: u32, hidden: u32, hc_mult: u32, has_mtp: u32, has_slot_embed: u32, has_ctx_init: u32, pad: u32 = 0 };
pub const Top16Args = extern struct { asks: u32, block_size: u32, hidden: u32, core_k: u32, top_m: u32, vocab: u32, beta: f32, pad: u32 = 0 };
pub const SpineAttnArgs = extern struct { asks: u32, block_size: u32, spine_dim: u32, num_heads: u32, hop: u32, inv_sqrt_hd: f32 };
pub const SpineLiftArgs = extern struct { rows: u32, block_size: u32, hidden: u32, hc_mult: u32, protect_slot0: u32, write_scale: f32 };
pub const PostPreNormArgs = extern struct { rows: u32, norm_rows: u32, hidden: u32, eps: f32 };
pub const HcPreNormArgs = extern struct { rows: u32, hidden: u32, eps: f32, pad: u32 = 0 };
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k_cand: u32, pad: u32 = 0 };
pub const TailRmsArgs = extern struct { asks: u32, block_size: u32, hidden: u32, eps: f32 };
pub const TailEmbedArgs = extern struct { asks: u32, block_size: u32, step_s: u32, hidden: u32, vocab: u32, eps: f32 };
pub const TailActArgs = extern struct { asks: u32, block_size: u32, step_s: u32, inter: u32 };
pub const TailAlignArgs = extern struct { asks: u32, block_size: u32, step_s: u32, hidden: u32, tail_scale1: f32, pad: u32 = 0 };
pub const TailScoreArgs = extern struct { asks: u32, block_size: u32, step_s: u32, k_cand: u32, hidden: u32, vocab: u32 };
pub const TailPickAsk = extern struct { seed: u64, pos0: u64, temp: f32, sampled: u32 };
pub const TailPickArgs = extern struct { asks: u32, block_size: u32, step_s: u32, k_cand: u32, conf_scale_greedy: f32 = 2.0, conf_scale_sampled: f32 = 1.0 };

pub const Pipelines = struct {
    union_l32_l36: mtl.Pipeline,
    union_l32_l36_dyn: mtl.Pipeline,
    swa_commit: mtl.Pipeline,
    swa_commit_dyn: mtl.Pipeline,
    early_accept: mtl.Pipeline,
    attn_bf16: mtl.Pipeline,
    attn_part: mtl.Pipeline,
    attn_part_fp4: mtl.Pipeline,
    attn_merge: mtl.Pipeline,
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
        const lib_tail = try mtl.Library.fromSource(device, sources.dsv41.dspine2_tail, mtl.CompileOptions.mlx());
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

        const lib_mqa = try mtl.Library.fromSource(device, src_attn_mqa, opts);
        defer lib_mqa.deinit();
        p.attn_bf16 = try mtl.Pipeline.init(device, lib_mqa, "tf_dsv41_dspine2_attn_bf16", false);
        errdefer p.attn_bf16.deinit();
        p.attn_part = try mtl.Pipeline.init(device, lib_mqa, "tf_dsv41_dspine2_attn_part", false);
        errdefer p.attn_part.deinit();
        p.attn_part_fp4 = try mtl.Pipeline.init(device, lib_mqa, "tf_dsv41_dspine2_attn_part_fp4", false);
        errdefer p.attn_part_fp4.deinit();
        p.attn_merge = try mtl.Pipeline.init(device, lib_mqa, "tf_dsv41_dspine2_attn_merge", false);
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

        const lib_t16 = try mtl.Library.fromSource(device, src_spine_top16, opts);
        defer lib_t16.deinit();
        p.top16_soft_emb = try mtl.Pipeline.init(device, lib_t16, "tf_dsv41_dspine2_top16_soft_emb", false);
        errdefer p.top16_soft_emb.deinit();
        p.top16_select = try mtl.Pipeline.init(device, lib_t16, "tf_dsv41_dspine2_top16_select", false);
        errdefer p.top16_select.deinit();
        p.top16_gather = try mtl.Pipeline.init(device, lib_t16, "tf_dsv41_dspine2_top16_gather", false);
        errdefer p.top16_gather.deinit();
        p.spine_alibi_attn = try mtl.Pipeline.init(device, lib_t16, "tf_dsv41_dspine2_spine_alibi_attn", false);
        errdefer p.spine_alibi_attn.deinit();

        const lib_lift = try mtl.Library.fromSource(device, src_spine_lift, opts);
        defer lib_lift.deinit();
        p.spine_write_lift = try mtl.Pipeline.init(device, lib_lift, "tf_dsv41_dspine2_spine_write_lift", false);
        errdefer p.spine_write_lift.deinit();
        p.post_pre_norm = try mtl.Pipeline.init(device, lib_lift, "tf_dsv41_dspine2_post_pre_norm", false);
        errdefer p.post_pre_norm.deinit();
        p.hcpre_rmsnorm = try mtl.Pipeline.init(device, lib_lift, "tf_dsv41_dspine2_hcpre_rmsnorm", false);
        errdefer p.hcpre_rmsnorm.deinit();

        const lib_tail = try mtl.Library.fromSource(device, sources.dsv41.dspine2_tail, opts);
        defer lib_tail.deinit();
        p.quant_rowwise_fp8 = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_quant_rowwise_fp8", false);
        errdefer p.quant_rowwise_fp8.deinit();
        p.pass1_topk = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_pass1_topk", false);
        errdefer p.pass1_topk.deinit();
        p.tail_hoist_norm = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_hoist_norm", false);
        errdefer p.tail_hoist_norm.deinit();
        p.tail_embed_norm = try mtl.Pipeline.init(device, lib_tail, "tf_dsv41_dspine2_tail_embed_norm", false);
        errdefer p.tail_embed_norm.deinit();

        const lib_step = try mtl.Library.fromSource(device, sources.dsv41.keyed ++ "\n" ++ src_tail_step, opts);
        defer lib_step.deinit();
        p.tail_swiglu_act = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_swiglu_act", false);
        errdefer p.tail_swiglu_act.deinit();
        p.tail_swiglu_cached = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_swiglu_cached", false);
        errdefer p.tail_swiglu_cached.deinit();
        p.tail_rms_align = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_rms_align", false);
        errdefer p.tail_rms_align.deinit();
        p.tail_score_bf16 = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_score_bf16", false);
        errdefer p.tail_score_bf16.deinit();
        p.tail_score_fp8 = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_score_fp8", false);
        errdefer p.tail_score_fp8.deinit();
        p.tail_pick = try mtl.Pipeline.init(device, lib_step, "tf_dsv41_dspine2_tail_pick", false);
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

pub const encodeUnionL32L36 = enc.encodeUnionL32L36;
pub const encodeUnionL32L36Dyn = enc.encodeUnionL32L36Dyn;
pub const encodeSwaCommit = enc.encodeSwaCommit;
pub const encodeSwaCommitDyn = enc.encodeSwaCommitDyn;
pub const encodeEarlyAccept = enc.encodeEarlyAccept;
pub const encodeSharedAttn = enc.encodeSharedAttn;
pub const encodeSharedAttnSplitK = enc.encodeSharedAttnSplitK;
pub const encodeSharedAttnSplitKFp4 = enc.encodeSharedAttnSplitKFp4;
pub const encodeAuxConcatNorm = enc.encodeAuxConcatNorm;
pub const encodeAuxGateSilu = enc.encodeAuxGateSilu;
pub const encodeBf16ScaleAdd = enc.encodeBf16ScaleAdd;
pub const encodeSilu = enc.encodeSilu;
pub const encodeSwiglu = enc.encodeSwiglu;
pub const encodeConcatEhNorm = enc.encodeConcatEhNorm;
pub const encodeEntryFuseExpand = enc.encodeEntryFuseExpand;
pub const encodeEntrySlot0Rms = enc.encodeEntrySlot0Rms;
pub const encodeEntrySlotsExpand = enc.encodeEntrySlotsExpand;
pub const encodeTop16SoftEmb = enc.encodeTop16SoftEmb;
pub const encodeTop16Select = enc.encodeTop16Select;
pub const encodeTop16Gather = enc.encodeTop16Gather;
pub const encodeTop16Split = enc.encodeTop16Split;
pub const encodeSpineAlibiAttn = enc.encodeSpineAlibiAttn;
pub const encodeSpineWriteLift = enc.encodeSpineWriteLift;
pub const encodePostPreNorm = enc.encodePostPreNorm;
pub const encodeHcPreRmsnorm = enc.encodeHcPreRmsnorm;
pub const encodePass1Topk = enc.encodePass1Topk;
pub const encodeTailHoistNorm = enc.encodeTailHoistNorm;
pub const encodeTailEmbedNorm = enc.encodeTailEmbedNorm;
pub const encodeQuantRowwiseFp8 = enc.encodeQuantRowwiseFp8;
pub const encodeTailSwigluAct = enc.encodeTailSwigluAct;
pub const encodeTailSwigluCached = enc.encodeTailSwigluCached;
pub const encodeTailRmsAlign = enc.encodeTailRmsAlign;
pub const encodeTailScoreBf16 = enc.encodeTailScoreBf16;
pub const encodeTailScoreFp8 = enc.encodeTailScoreFp8;
pub const encodeTailPick = enc.encodeTailPick;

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
