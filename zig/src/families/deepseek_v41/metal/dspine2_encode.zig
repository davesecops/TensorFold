//! Metal compute encoder pipeline and scratch buffer layout for DeepSeek-V4.1 DSpine2-b8.

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const kv = @import("kv.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const layer_attn = @import("attn.zig");
const moe = @import("moe.zig");
const glue = @import("glue.zig");
const cl = @import("calls.zig");
const dp = @import("dspine2_pipelines.zig");
const dctx = @import("dspine2_ctx.zig");

const Config = host.config.Config;
const DSpine2Config = host.dspine2_config.DSpine2Config;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;

/// Scratch buffers for a single-ask (`B = 8` rows) DSpine2 draft pass.
pub const DraftBufs = struct {
    pub const attn_splits: u32 = 8;
    pub const part_stride: usize = 516;

    buf: mtl.Buffer,
    raw_embeds: Ref,
    prev_h: Ref,
    anc_pos: Ref,
    anc_ids: Ref,
    pos_rows: Ref,
    block_kv_dest: Ref,
    block_kv: Ref,
    attn_ask: Ref,
    glob_slots: Ref,
    attn_parts: Ref,
    eh_mtp: Ref,
    mtp_proj: Ref,
    eh_ctx: Ref,
    ctx_lat: Ref,
    ctx_deltas: Ref,
    entry_rms: Ref,
    h_pre: Ref,
    sp_hn: Ref,
    sp_g: Ref,
    sp_d: Ref,
    sp_act: Ref,
    sp_up: Ref,
    sp_hq: Ref,
    sp_logits_core: Ref,
    top16_idx: Ref,
    top16_prob: Ref,
    sp_e_in: Ref,
    sp_en: Ref,
    sp_sn: Ref,
    sp_q: Ref,
    sp_k: Ref,
    sp_v: Ref,
    u_state: [2]Ref,
    u_bf16: Ref,
    sp_write_out: Ref,
    cand_ids: Ref,
    cand_vals: Ref,
    rms_base: Ref,
    tail_hn: Ref,
    tail_gh: Ref,
    tail_uh: Ref,
    tail_en: Ref,
    tail_ge: Ref,
    tail_ue: Ref,
    tail_act: Ref,
    tail_dn: Ref,
    tail_hcorr: Ref,
    tail_scores: Ref,
    pick_ask: Ref,
    out_tokens: Ref,
    out_conf: Ref,

    pub fn init(device: mtl.Device, dc: *const DSpine2Config) !DraftBufs {
        const H: usize = dc.hidden_size;
        const D: usize = dc.head_dim;
        const B: usize = dc.block_size;
        const BM1: usize = B - 1;
        const CR: usize = dc.ctx_slot_rank;
        const TR: usize = dc.qsp_translator_rank;
        const S: usize = dc.qsp_spine_dim;
        const CK: usize = dc.qsp_core_k;
        const K: usize = dc.pass1_topk_cand;
        const I: usize = dc.tail_intermediate_size;

        var off: usize = 0;
        const take = struct {
            fn next(o: *usize, len: usize) usize {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 256);
                return at;
            }
        }.next;

        const raw_embeds_o = take(&off, B * H * 2);
        const prev_h_o = take(&off, H * 2);
        const anc_pos_o = take(&off, 4);
        const anc_ids_o = take(&off, 4);
        const pos_rows_o = take(&off, B * 4);
        const block_kv_dest_o = take(&off, B * 4);
        const block_kv_o = take(&off, B * D * 2);
        const attn_ask_o = take(&off, @sizeOf(dp.AttnAsk));
        const glob_slots_o = take(&off, @as(usize, dc.sparse_topk) * 4);
        const attn_parts_o = take(&off, @as(usize, dc.num_heads) * B * attn_splits * part_stride * 4);

        const eh_mtp_o = take(&off, 2 * H * 2);
        const mtp_proj_o = take(&off, H * 2);
        const eh_ctx_o = take(&off, 2 * H * 2);
        const ctx_lat_o = take(&off, BM1 * CR * 2);
        const ctx_deltas_o = take(&off, BM1 * H * 2);
        const entry_rms_o = take(&off, 2 * 4);

        const h_pre_o = take(&off, B * H * 2);
        const sp_hn_o = take(&off, BM1 * H * 2);
        const sp_g_o = take(&off, BM1 * TR * 2);
        const sp_d_o = take(&off, BM1 * TR * 2);
        const sp_act_o = take(&off, BM1 * TR * 2);
        const sp_up_o = take(&off, BM1 * H * 2);
        const sp_hq_o = take(&off, BM1 * H * 2);
        const sp_logits_o = take(&off, BM1 * CK * 2);
        const top16_idx_o = take(&off, BM1 * 16 * 4);
        const top16_prob_o = take(&off, BM1 * 16 * 4);
        const sp_e_in_o = take(&off, B * H * 2);
        const sp_en_o = take(&off, B * H * 2);
        const sp_sn_o = take(&off, B * H * 2);
        const sp_q_o = take(&off, B * S * 2);
        const sp_k_o = take(&off, B * S * 2);
        const sp_v_o = take(&off, B * S * 2);
        const u0_o = take(&off, B * S * 4);
        const u1_o = take(&off, B * S * 4);
        const u_bf16_o = take(&off, B * S * 2);
        const sp_write_o = take(&off, B * H * 2);

        const cand_ids_o = take(&off, B * K * 4);
        const cand_vals_o = take(&off, B * K * 4);
        const rms_base_o = take(&off, BM1 * 4);
        const tail_hn_o = take(&off, BM1 * H * 2);
        const tail_gh_o = take(&off, BM1 * I * 2);
        const tail_uh_o = take(&off, BM1 * I * 2);
        const tail_en_o = take(&off, H * 2);
        const tail_ge_o = take(&off, I * 2);
        const tail_ue_o = take(&off, I * 2);
        const tail_act_o = take(&off, I * 2);
        const tail_dn_o = take(&off, H * 2);
        const tail_hc_o = take(&off, H * 2);
        const tail_sc_o = take(&off, K * 4);
        const pick_ask_o = take(&off, @sizeOf(dp.TailPickAsk));
        const out_tok_o = take(&off, B * 4);
        const out_conf_o = take(&off, B * 4);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const mk = struct {
            fn r(b: mtl.Buffer, at: usize) Ref {
                return .{ .buf = b, .off = at };
            }
        }.r;
        const bdest: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (buf.contents() + block_kv_dest_o)[0 .. B * 4]));
        for (0..B) |i| bdest[i] = @intCast(i);

        return .{
            .buf = buf,
            .raw_embeds = mk(buf, raw_embeds_o),
            .prev_h = mk(buf, prev_h_o),
            .anc_pos = mk(buf, anc_pos_o),
            .anc_ids = mk(buf, anc_ids_o),
            .pos_rows = mk(buf, pos_rows_o),
            .block_kv_dest = mk(buf, block_kv_dest_o),
            .block_kv = mk(buf, block_kv_o),
            .attn_ask = mk(buf, attn_ask_o),
            .glob_slots = mk(buf, glob_slots_o),
            .attn_parts = mk(buf, attn_parts_o),
            .eh_mtp = mk(buf, eh_mtp_o),
            .mtp_proj = mk(buf, mtp_proj_o),
            .eh_ctx = mk(buf, eh_ctx_o),
            .ctx_lat = mk(buf, ctx_lat_o),
            .ctx_deltas = mk(buf, ctx_deltas_o),
            .entry_rms = mk(buf, entry_rms_o),
            .h_pre = mk(buf, h_pre_o),
            .sp_hn = mk(buf, sp_hn_o),
            .sp_g = mk(buf, sp_g_o),
            .sp_d = mk(buf, sp_d_o),
            .sp_act = mk(buf, sp_act_o),
            .sp_up = mk(buf, sp_up_o),
            .sp_hq = mk(buf, sp_hq_o),
            .sp_logits_core = mk(buf, sp_logits_o),
            .top16_idx = mk(buf, top16_idx_o),
            .top16_prob = mk(buf, top16_prob_o),
            .sp_e_in = mk(buf, sp_e_in_o),
            .sp_en = mk(buf, sp_en_o),
            .sp_sn = mk(buf, sp_sn_o),
            .sp_q = mk(buf, sp_q_o),
            .sp_k = mk(buf, sp_k_o),
            .sp_v = mk(buf, sp_v_o),
            .u_state = .{ mk(buf, u0_o), mk(buf, u1_o) },
            .u_bf16 = mk(buf, u_bf16_o),
            .sp_write_out = mk(buf, sp_write_o),
            .cand_ids = mk(buf, cand_ids_o),
            .cand_vals = mk(buf, cand_vals_o),
            .rms_base = mk(buf, rms_base_o),
            .tail_hn = mk(buf, tail_hn_o),
            .tail_gh = mk(buf, tail_gh_o),
            .tail_uh = mk(buf, tail_uh_o),
            .tail_en = mk(buf, tail_en_o),
            .tail_ge = mk(buf, tail_ge_o),
            .tail_ue = mk(buf, tail_ue_o),
            .tail_act = mk(buf, tail_act_o),
            .tail_dn = mk(buf, tail_dn_o),
            .tail_hcorr = mk(buf, tail_hc_o),
            .tail_scores = mk(buf, tail_sc_o),
            .pick_ask = mk(buf, pick_ask_o),
            .out_tokens = mk(buf, out_tok_o),
            .out_conf = mk(buf, out_conf_o),
        };
    }

    pub fn deinit(db: *DraftBufs) void {
        db.buf.deinit();
    }
};

/// Optional behind-verify commit tail overlapped concurrently with Entry Fusion inside `encodeOneWithTail`.
pub const CommitTail = struct {
    cx: *const dctx.Context,
    c: *const Config,
    target_kv: *const kv.Slot,
    slot: u32,
    n: u32,
    fused_src: Ref,
    sel_l32: Ref,
    sel_l36: Ref,
    result: Ref,
};

pub fn encodeOneWithTail(x: anytype, e: mtl.ComputeEncoder, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer, commit_tail: ?CommitTail) !void {
    const dc = &x.w.dc;
    const B: u32 = dc.block_size;
    const BM1: u32 = B - 1;
    const H: u32 = dc.hidden_size;
    const gp = &x.p.glue;
    const cx: Ctx = .{ .c = &x.w.stage_cfg, .p = x.p, .s = x.s, .slot = &x.noslot, .tables = x.tables, .p0 = 0, .rows = B, .allow_dense_mx = false };
    const sh: moe.Shape = .{ .experts = dc.n_routed_experts, .topk = dc.num_experts_per_tok, .route = x.p.route_dspark.?, .plan = x.p.gate_plan_dspark };
    const entry_args: dp.EntryArgs = .{
        .asks = 1,
        .block_size = B,
        .hidden = H,
        .hc_mult = x.w.stage_cfg.hc_mult,
        .has_mtp = @intFromBool(x.w.entry.has_mtp),
        .has_slot_embed = @intFromBool(x.w.entry.has_slot_embed),
        .has_ctx_init = @intFromBool(x.w.entry.has_ctx_init),
    };

    if (commit_tail) |ct| {
        ct.cx.encodeCommitTailWave1(e, x.p, &x.dsp, x.w, ct.slot, ct.n, ct.fused_src, ct.sel_l32, ct.sel_l36, x.db.glob_slots, ct.result);
    }
    if (x.w.entry.has_mtp) {
        dp.encodeConcatEhNorm(&x.dsp, e, x.db.raw_embeds, x.db.prev_h, x.w.entry.mtp_enorm, x.w.entry.mtp_hnorm, x.db.anc_pos, x.db.eh_mtp, .{ .rows = 1, .hidden = H, .has_valid_mask = 0, .eps = dc.rms_norm_eps }, B);
    }
    if (x.w.entry.has_ctx_init) {
        dp.encodeConcatEhNorm(&x.dsp, e, x.db.raw_embeds, x.db.prev_h, x.w.entry.ctx_enorm, x.w.entry.ctx_hnorm, x.db.anc_pos, x.db.eh_ctx, .{ .rows = 1, .hidden = H, .has_valid_mask = 1, .eps = dc.rms_norm_eps }, B);
    }
    if (commit_tail != null or x.w.entry.has_mtp or x.w.entry.has_ctx_init) e.barrier();

    const tail_par_swa = if (commit_tail) |ct| ct.cx.parallelSwaEnabled() else false;
    if (commit_tail) |ct| {
        if (tail_par_swa) try ct.cx.encodeCommitTailWave2(e, x.p, x.w, ct.n);
    }
    if (x.w.entry.has_mtp) {
        try dctx.linDense(x.p, e, x.db.eh_mtp, x.w.entry.mtp_eh_proj, x.w.entry.mtp_eh_proj_fp8, x.db.mtp_proj, 1, 2 * H, H);
    }
    if (x.w.entry.has_ctx_init) {
        const cr = dc.ctx_slot_rank;
        try dctx.linDense(x.p, e, x.db.eh_ctx, x.w.entry.ctx_down, x.w.entry.ctx_down_fp8, x.db.ctx_lat, 1, 2 * H, BM1 * cr);
    }
    if (tail_par_swa or x.w.entry.has_mtp or x.w.entry.has_ctx_init) e.barrier();

    if (commit_tail) |ct| {
        try ct.cx.encodeCommitTailWave3(e, ct.c, x.p, &x.dsp, x.w, x.tables, ct.target_kv, ct.slot, ct.n, ct.fused_src, ct.result);
    }
    if (x.w.entry.has_ctx_init) {
        dp.encodeSilu(&x.dsp, e, x.db.ctx_lat, x.db.ctx_lat, BM1 * dc.ctx_slot_rank);
    }
    const mtp_gate_ref = if (x.w.entry.has_mtp) x.w.entry.mtp_gate else x.db.raw_embeds;
    const slot_embed_ref = if (x.w.entry.has_slot_embed) x.w.entry.slot_embed else x.db.raw_embeds;
    dp.encodeEntrySlot0Rms(&x.dsp, e, x.db.raw_embeds, x.db.mtp_proj, mtp_gate_ref, x.db.anc_pos, x.b.streams[0], x.b.pres[0], x.db.entry_rms, entry_args);
    e.barrier();

    if (x.w.entry.has_ctx_init) {
        const cr = dc.ctx_slot_rank;
        for (0..BM1) |s| {
            const lat_s: Ref = .{ .buf = x.db.ctx_lat.buf, .off = x.db.ctx_lat.off + s * cr * 2 };
            const dst_s: Ref = .{ .buf = x.db.ctx_deltas.buf, .off = x.db.ctx_deltas.off + s * H * 2 };
            try dctx.linDense(x.p, e, lat_s, x.w.entry.ctx_up[s], x.w.entry.ctx_up_fp8[s], dst_s, 1, cr, H);
        }
        e.barrier();
    }

    if (B > 1) {
        dp.encodeEntrySlotsExpand(&x.dsp, e, x.db.raw_embeds, slot_embed_ref, x.db.ctx_deltas, x.db.entry_rms, x.b.streams[0], entry_args);
        e.barrier();
    }

    for (0..dc.num_stages) |st| {
        const a_idx = st % 2;
        const io: layer.Io = .{
            .x = x.b.streams[a_idx],
            .pre = x.b.pres[a_idx],
            .x_out = x.b.streams[1 - a_idx],
            .pre_out = x.b.pres[1 - a_idx],
        };
        const stage_w = &x.w.stages[st];
        const ma = try layer.mixNorm(&cx, e, io.x, stage_w.hc_attn, x.s.mix_a, io.pre, stage_w.attn_norm, .{ x.s.h, x.s.hn, x.s.hq });
        e.barrier();
        layer.mixFin(&cx, e, ma);
        try encodeStageAttentionWith(x, &cx, e, stage_w, st, glob_pool, glob_fp4);
        e.barrier();

        if (dc.hopForStage(@intCast(st))) |hop| {
            if (x.w.stage_cfg.hc_mult == 4) {
                dp.encodePostPreNorm(&x.dsp, e, x.s.aout, io.x, x.s.mix_a[1], x.s.mix_a[2], x.s.mix_a[0], x.w.bridge.hops[hop].read_norm, x.s.x1, x.db.h_pre, x.db.sp_hn, .{
                    .rows = B,
                    .norm_rows = BM1,
                    .hidden = H,
                    .eps = dc.bridge_rms_norm_eps,
                });
                e.barrier();
                try encodeSpineHopImpl(x, e, hop, true);
            } else {
                cl.hcpost(x.p, e, x.s.aout, io.x, x.s.mix_a[1], x.s.mix_a[2], x.s.x1, B, H);
                e.barrier();
                cl.hcpre(x.p, e, x.s.x1, x.s.mix_a[0], x.db.h_pre, B, H);
                e.barrier();
                try encodeSpineHopImpl(x, e, hop, false);
            }
            const mf = try layer.mixNorm(&cx, e, x.s.x1, stage_w.hc_ffn, .{ io.pre_out, x.s.mix_f[1], x.s.mix_f[2] }, x.s.mix_a[0], stage_w.ffn_norm, .{ x.s.h2, x.s.hn2, x.s.hq2 });
            e.barrier();
            layer.mixFin(&cx, e, mf);
            try moe.encodeWith(&cx, e, stage_w, sh, .{ .res = x.s.x1, .post = x.s.mix_f[1], .comb = x.s.mix_f[2], .out = io.x_out }, null);
            e.barrier();
        } else {
            try layer.ffn(&cx, e, stage_w, io, sh);
        }
    }

    const last = dc.num_stages % 2;
    const active_slots: u32 = @min(B, x.tail_slots);
    if (x.w.stage_cfg.hc_mult == 4) {
        dp.encodeHcPreRmsnorm(&x.dsp, e, x.b.streams[last], x.b.pres[last], x.w.norm, x.b.hf, x.b.hfn, .{
            .rows = B,
            .hidden = H,
            .eps = dc.rms_norm_eps,
        });
        e.barrier();
    } else {
        cl.hcpre(x.p, e, x.b.streams[last], x.b.pres[last], x.b.hf, B, H);
        e.barrier();
        glue.rmsnorm(gp, e, x.b.hf, x.w.norm, x.b.hfn, B, H, dc.rms_norm_eps);
        e.barrier();
    }
    const K = dc.pass1_topk_cand;
    const I = dc.tail_intermediate_size;
    try encodePass1Head(x, &cx, e);
    if (active_slots > 1) {
        dp.encodeTailHoistNorm(&x.dsp, e, x.b.hfn, x.w.bridge.tail_h_norm, x.db.rms_base, x.db.tail_hn, .{ .asks = 1, .block_size = B, .hidden = H, .eps = dc.bridge_rms_norm_eps });
    }
    e.barrier();

    dp.encodePass1Topk(&x.dsp, e, x.b.logits, x.db.cand_ids, x.db.cand_vals, .{ .rows = active_slots, .vocab = dc.vocab_size, .k_cand = K });
    if (active_slots > 1) {
        const hoist_rows = active_slots - 1;
        try dctx.linDense(x.p, e, x.db.tail_hn, x.w.bridge.tail_gate_h, x.w.bridge.tail_gate_h_fp8, x.db.tail_gh, hoist_rows, H, I);
        try dctx.linDense(x.p, e, x.db.tail_hn, x.w.bridge.tail_up_h, x.w.bridge.tail_up_h_fp8, x.db.tail_uh, hoist_rows, H, I);
    }
    e.barrier();

    dp.encodeTailPick(&x.dsp, e, x.db.cand_vals, x.db.cand_ids, x.db.pick_ask, x.db.out_tokens, x.db.out_conf, .{
        .asks = 1,
        .block_size = B,
        .step_s = 0,
        .k_cand = K,
        .conf_scale_greedy = x.conf_scale_greedy,
        .conf_scale_sampled = x.conf_scale_sampled,
    });
    if (active_slots > 1) e.barrier();

    const ts1 = x.w.bridge.controls.tail_scales[1];
    for (1..active_slots) |step_s| {
        const s_u32: u32 = @intCast(step_s);
        if (x.w.tail_gu_e_buf) |gu_b| {
            dp.encodeTailSwigluCached(
                &x.dsp,
                e,
                x.db.out_tokens,
                x.db.tail_gh,
                x.db.tail_uh,
                .{ .buf = gu_b, .off = 0 },
                .{ .buf = gu_b, .off = x.w.tail_gu_e_scales_off },
                x.db.tail_act,
                .{ .asks = 1, .block_size = B, .step_s = s_u32, .inter = I, .vocab = dc.vocab_size },
            );
            e.barrier();
        } else {
            dp.encodeTailEmbedNorm(&x.dsp, e, x.db.out_tokens, x.top.embed, x.w.bridge.tail_embed_norm, x.db.tail_en, .{ .asks = 1, .block_size = B, .step_s = s_u32, .hidden = H, .vocab = dc.vocab_size, .eps = dc.bridge_rms_norm_eps });
            e.barrier();
            try dctx.linDense(x.p, e, x.db.tail_en, x.w.bridge.tail_gate_e, x.w.bridge.tail_gate_e_fp8, x.db.tail_ge, 1, H, I);
            try dctx.linDense(x.p, e, x.db.tail_en, x.w.bridge.tail_up_e, x.w.bridge.tail_up_e_fp8, x.db.tail_ue, 1, H, I);
            e.barrier();
            dp.encodeTailSwigluAct(&x.dsp, e, x.db.tail_gh, x.db.tail_ge, x.db.tail_uh, x.db.tail_ue, x.db.tail_act, .{ .asks = 1, .block_size = B, .step_s = s_u32, .inter = I });
            e.barrier();
        }
        try dctx.linDense(x.p, e, x.db.tail_act, x.w.bridge.tail_down_proj, x.w.bridge.tail_down_proj_fp8, x.db.tail_dn, 1, I, H);
        e.barrier();
        dp.encodeTailRmsAlign(&x.dsp, e, x.b.hfn, x.db.tail_dn, x.db.rms_base, x.db.tail_hcorr, .{ .asks = 1, .block_size = B, .step_s = s_u32, .hidden = H, .tail_scale1 = ts1 });
        e.barrier();
        const sc_args: dp.TailScoreArgs = .{ .asks = 1, .block_size = B, .step_s = s_u32, .k_cand = K, .hidden = H, .vocab = dc.vocab_size };
        if (x.w.rep_lm_fp8_buf) |fp8_b| {
            dp.encodeTailScoreFp8(&x.dsp, e, x.db.tail_hcorr, .{ .buf = fp8_b, .off = 0 }, .{ .buf = fp8_b, .off = x.w.rep_lm_fp8_scales_off }, x.db.cand_ids, x.db.tail_scores, sc_args);
        } else {
            dp.encodeTailScoreBf16(&x.dsp, e, x.db.tail_hcorr, x.top.head, x.db.cand_ids, x.db.tail_scores, sc_args);
        }
        e.barrier();
        dp.encodeTailPick(&x.dsp, e, x.db.tail_scores, x.db.cand_ids, x.db.pick_ask, x.db.out_tokens, x.db.out_conf, .{
            .asks = 1,
            .block_size = B,
            .step_s = s_u32,
            .k_cand = K,
            .conf_scale_greedy = x.conf_scale_greedy,
            .conf_scale_sampled = x.conf_scale_sampled,
        });
        e.barrier();
    }
}

pub fn encodeStageAttentionWith(x: anytype, cx: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, stage_idx: usize, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer) !void {
    const dc = &x.w.dc;
    const s = x.s;
    const gp = &x.p.glue;
    const f = pipelines.fused;
    const cv = ctx_.cv;
    const R = dc.block_size;
    const D = dc.head_dim;
    const rope_table: Ref = .{ .buf = x.tables.compressed };

    try cx.lin(e, s.hq, w, .wq_a, s.qa);
    try cx.lin(e, s.hq, w, .wkv, s.kv);
    e.barrier();
    try cl.normq(x.p, e, s.qa, w.q_norm, s.qr, s.qrq, R, dc.q_lora_rank, dc.rms_norm_eps);
    const k: f.Kv = .{
        .kv = cv(f.Ref, s.kv),
        .w = cv(f.Ref, w.kv_norm),
        .kvn = cv(f.Ref, s.kvn),
        .kvr = cv(f.Ref, s.kvr),
        .kvq = cv(f.Ref, s.kvq),
        .ring = cv(f.Ref, x.db.block_kv),
        .pos = cv(f.Ref, x.db.pos_rows),
        .table = cv(f.Ref, rope_table),
        .dest = cv(f.Ref, x.db.block_kv_dest),
        .reps = 1,
    };
    try cl.key(x.p, e, k, R, D, dc.rms_norm_eps);
    e.barrier();
    try cx.lin(e, s.qrq, w, .wq_b, s.q);
    e.barrier();
    const fuse = x.p.fused.fused_attn;
    const fuse_actq = fuse and dc.o_groups > 0 and dc.num_heads % dc.o_groups == 0;
    if (fuse) {
        try f.ropeTail(&x.p.fused, e, cv(f.Ref, s.q), cv(f.Ref, x.db.pos_rows), cv(f.Ref, rope_table), R, dc.num_heads, D, @intCast(x.tables.positions));
    } else {
        try glue.rope(gp, e, s.q, s.qrope, x.db.pos_rows, rope_table, R, dc.num_heads, D, @intCast(x.tables.positions));
    }
    const q_ref = if (fuse) s.q else s.qrope;
    e.barrier();

    const split_args: dp.AttnSplitArgs = .{
        .asks = 1,
        .n = R,
        .heads = dc.num_heads,
        .window = dc.sliding_window,
        .sparse_topk = dc.sparse_topk,
        .causal_block = @intFromBool(dc.causal_block),
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .o_groups = if (fuse_actq) dc.o_groups else 0,
        .splits = DraftBufs.attn_splits,
    };
    if (glob_fp4) |fp4_b| {
        dp.encodeSharedAttnSplitKFp4(&x.dsp, e, q_ref, .{ .buf = x.cx.own_swa_rings[stage_idx] }, .{ .buf = fp4_b }, x.db.glob_slots, x.db.block_kv, x.db.attn_ask, x.db.attn_parts, w.sink, rope_table, if (fuse_actq) s.oq else s.o, split_args);
    } else {
        dp.encodeSharedAttnSplitK(&x.dsp, e, q_ref, .{ .buf = x.cx.own_swa_rings[stage_idx] }, .{ .buf = glob_pool }, x.db.glob_slots, x.db.block_kv, x.db.attn_ask, x.db.attn_parts, w.sink, rope_table, if (fuse_actq) s.oq else s.o, split_args);
    }
    e.barrier();
    if (fuse_actq) try layer_attn.outputQuantized(cx, e, w) else try layer_attn.output(cx, e, w);
}

pub fn encodeSpineHopImpl(x: anytype, e: mtl.ComputeEncoder, hop: u32, have_sp_hn: bool) !void {
    const dc = &x.w.dc;
    const B = dc.block_size;
    const BM1 = B - 1;
    const H = dc.hidden_size;
    const TR = dc.qsp_translator_rank;
    const S = dc.qsp_spine_dim;
    const CK = dc.qsp_core_k;
    const gp = &x.p.glue;
    const hw = x.w.bridge.hops[hop];
    const ctrls = &x.w.bridge.controls;
    const eps = dc.bridge_rms_norm_eps;

    if (!have_sp_hn) {
        glue.rmsnorm(gp, e, x.db.h_pre, hw.read_norm, x.db.sp_hn, BM1, H, eps);
        e.barrier();
    }
    try dctx.linDense(x.p, e, x.db.sp_hn, hw.read_gate, hw.read_gate_fp8, x.db.sp_g, BM1, H, TR);
    try dctx.linDense(x.p, e, x.db.sp_hn, hw.read_down, hw.read_down_fp8, x.db.sp_d, BM1, H, TR);
    e.barrier();
    dp.encodeSwiglu(&x.dsp, e, x.db.sp_g, x.db.sp_d, x.db.sp_act, BM1 * TR);
    e.barrier();
    try dctx.linDense(x.p, e, x.db.sp_act, hw.read_up, hw.read_up_fp8, x.db.sp_up, BM1, TR, H);
    e.barrier();
    dp.encodeBf16ScaleAdd(&x.dsp, e, x.db.sp_hn, x.db.sp_up, x.db.sp_hq, BM1 * H, ctrls.read_res_scales[hop]);
    e.barrier();

    try dctx.linDense(x.p, e, x.db.sp_hq, x.w.bridge.lm_core, x.w.bridge.lm_core_fp8, x.db.sp_logits_core, BM1, H, CK);
    e.barrier();
    const beta: f32 = 0.5 + 11.5 * (1.0 / (1.0 + @exp(-ctrls.raw_inv_temp[hop])));
    const top16_args: dp.Top16Args = .{
        .asks = 1,
        .block_size = B,
        .hidden = H,
        .core_k = CK,
        .top_m = dc.qsp_top_m,
        .vocab = dc.vocab_size,
        .beta = beta,
    };
    dp.encodeTop16Select(&x.dsp, e, x.db.sp_logits_core, x.db.top16_idx, x.db.top16_prob, top16_args);
    glue.rmsnorm(gp, e, x.db.h_pre, hw.state_norm, x.db.sp_sn, B, H, eps);
    e.barrier();
    dp.encodeTop16Gather(&x.dsp, e, x.db.top16_idx, x.db.top16_prob, x.w.bridge.emb_core, x.top.embed, x.db.anc_ids, x.db.sp_e_in, top16_args);
    try dctx.linDense(x.p, e, x.db.sp_sn, x.w.bridge.spine_pfx_q, x.w.bridge.spine_pfx_q_fp8, x.db.sp_q, B, H, S);
    e.barrier();

    glue.rmsnorm(gp, e, x.db.sp_e_in, hw.emb_norm, x.db.sp_en, B, H, eps);
    e.barrier();
    try dctx.linDense(x.p, e, x.db.sp_en, x.w.bridge.spine_pfx_k, x.w.bridge.spine_pfx_k_fp8, x.db.sp_k, B, H, S);
    try dctx.linDense(x.p, e, x.db.sp_en, x.w.bridge.spine_pfx_v, x.w.bridge.spine_pfx_v_fp8, x.db.sp_v, B, H, S);
    e.barrier();
    const u_prev = x.db.u_state[if (hop > 0) (hop - 1) % 2 else 0];
    const u_next = x.db.u_state[hop % 2];
    const hd = dc.spineHeadDim();
    dp.encodeSpineAlibiAttn(&x.dsp, e, x.db.sp_q, x.db.sp_k, x.db.sp_v, x.w.bridge.alibi_slopes, x.w.bridge.rec_gate_biases, u_prev, u_next, x.db.u_bf16, .{
        .asks = 1,
        .block_size = B,
        .spine_dim = S,
        .num_heads = dc.qsp_spine_heads,
        .hop = hop,
        .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
    });
    e.barrier();

    try dctx.linDense(x.p, e, x.db.u_bf16, hw.write_proj, hw.write_proj_fp8, x.db.sp_write_out, B, S, H);
    e.barrier();
    dp.encodeSpineWriteLift(&x.dsp, e, x.db.h_pre, x.db.sp_write_out, x.s.mix_a[0], x.s.x1, .{
        .rows = B,
        .block_size = B,
        .hidden = H,
        .hc_mult = x.w.stage_cfg.hc_mult,
        .protect_slot0 = @intFromBool(dc.protect_slot0),
        .write_scale = ctrls.write_scales[hop],
    });
    e.barrier();
}

pub fn encodePass1Head(x: anytype, cx: *const Ctx, e: mtl.ComputeEncoder) !void {
    const dc = &x.w.dc;
    const B = dc.block_size;
    const H = dc.hidden_size;
    const V = dc.vocab_size;
    if (x.w.head) |h| {
        if (h.fp8) |fp| return cx.proj(e, x.b.hfn, fp, x.b.logits, true);
        e.setPipeline(h.fp4.?);
        e.setBuffer(x.b.hfn.buf, x.b.hfn.off, 0);
        e.setBuffer(h.buf, 0, 1);
        e.setBuffer(h.buf, h.scale_offset, 2);
        e.setBuffer(x.b.logits.buf, x.b.logits.off, 3);
        e.setValue([4]u32{ H, V, B, 0 }, 4);
        e.dispatchGroups(mtl.Size.of(V / 8, (B + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if (x.top.head_x3) |m| return cx.x3Proj(e, m, x.b.hfn, x.b.logits, true);
    if (x.top.head_lbf11) |hl| if (x.p.lbf11) |*lb| if (B <= 8) {
        lb.encode(e, x.b.hfn.buf, x.b.hfn.off, hl, x.b.logits.buf, x.b.logits.off, B, H, V, 0, 0, 1, true, false);
        return;
    };
    try glue.mv(&x.p.glue, e, x.b.hfn, x.top.head, x.b.logits, B, H, V, true);
}
