//! Ergo-dspark drafter context tap ingest and greedy/sampled proposal passes.
const owner = @import("ergo_dspark.zig");
const std = owner.std;
const mtl = owner.mtl;
const samp_mod = owner.samp_mod;
const Bf16Matrix = owner.Bf16Matrix;
const QkMatrix = owner.QkMatrix;
const QkParams = owner.QkParams;
const DsparkMatrix = owner.DsparkMatrix;
const DsparkRowSumsParams = owner.DsparkRowSumsParams;
const BufferRef = owner.BufferRef;
const DraftProposal = owner.DraftProposal;
const DsparkAttnParams = owner.DsparkAttnParams;
const DsparkBlkQkvParams = owner.DsparkBlkQkvParams;
const DsparkConfParams = owner.DsparkConfParams;
const DsparkCtxKvParams = owner.DsparkCtxKvParams;
const DsparkEmbedParams = owner.DsparkEmbedParams;
const DsparkLinearParams = owner.DsparkLinearParams;
const DsparkMarkovParams = owner.DsparkMarkovParams;
const DsparkPackTapsParams = owner.DsparkPackTapsParams;
const DsparkRmsNormParams = owner.DsparkRmsNormParams;
const DsparkSwigluParams = owner.DsparkSwigluParams;
const ErgoDsparkDrafter = owner.ErgoDsparkDrafter;
const Model = owner.Model;
const SharedTargetRefs = owner.SharedTargetRefs;
const nowMs = owner.nowMs;

pub const Methods = struct {
    pub fn dispatchBf16(self: *const ErgoDsparkDrafter, enc: *mtl.Encoder, x: BufferRef, m: Bf16Matrix, y: BufferRef, rows: u32) void {
        const params = DsparkLinearParams{
            .rows = rows,
            .N = m.n,
            .K = m.k,
            .ldx = m.k,
            .ldo = m.n,
            .add_res = 0,
        };
        if (rows == 1) {
            enc.setPipeline(self.p_bf16_mv1);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (rows <= 12) {
            enc.setPipeline(self.p_bf16_mvm);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (rows <= 32) {
            enc.setPipeline(self.p_bf16_mm32);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = (m.n + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(self.p_bf16_mm64);
            enc.setRef(x, 0);
            enc.setRef(m.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = (rows + 63) / 64, .height = (m.n + 31) / 32, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn dispatchQk4(self: *const ErgoDsparkDrafter, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, y: BufferRef, rows: u32) void {
        if (rows == 0) return;
        std.debug.assert(rows <= ErgoDsparkDrafter.max_ctx_batch);
        const qp = self.qk_pipes.?;
        const sums = self.qk_sums_buf.?.view(0);
        const stride = ErgoDsparkDrafter.max_ctx_batch;

        enc.setPipeline(qp.p_row_sums);
        enc.setRef(x, 0);
        enc.setRef(sums, 1);
        enc.setValue(DsparkRowSumsParams{ .rows = rows, .width = w.k, .sums_stride = stride }, 2);
        enc.dispatchGroups(.{ .width = w.groups(), .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        const total_tiles = w.tiles();
        if (qp.has_tensor_ops) {
            const pso = if (rows <= 16) qp.p_qk_16.? else if (rows <= 32) qp.p_qk_32.? else if (rows <= 48) qp.p_qk_48.? else qp.p_qk_32.?;
            const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{ .M = @intCast(rows), .K = @intCast(w.k), .N = @intCast(w.n), .G = @intCast(w.groups()), .first_row = 0, .sums_stride = @intCast(stride), .tile_first = 0 }, 4);
            enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        var first_row: u32 = 0;
        while (first_row < rows) {
            const step_rows: u32 = @min(rows - first_row, 16);
            enc.setPipeline(if (step_rows <= 8) qp.p_qmm_simd_8 else qp.p_qmm_simd_16);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{ .M = @intCast(step_rows), .K = @intCast(w.k), .N = @intCast(w.n), .G = @intCast(w.groups()), .first_row = @intCast(first_row), .sums_stride = @intCast(stride), .tile_first = 0 }, 4);
            enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            first_row += step_rows;
        }
    }

    pub fn dispatchLinear(self: *const ErgoDsparkDrafter, enc: *mtl.Encoder, x: BufferRef, w: DsparkMatrix, y: BufferRef, rows: u32) void {
        switch (w) {
            .bf16 => |bm| self.dispatchBf16(enc, x, bm, y, rows),
            .qk4 => |qm| self.dispatchQk4(enc, x, qm, y, rows),
        }
    }

    fn encodeCtxChunk(self: *const ErgoDsparkDrafter, enc: *mtl.Encoder, taps_ref: BufferRef, chunk: u32, start_pos: u32) void {
        const cfg = self.cfg;
        self.dispatchLinear(enc, taps_ref, self.fc, self.ctx_proj_buf.view(0), chunk);
        enc.barrier();

        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(self.ctx_proj_buf, 0, 0);
        enc.setBuffer(self.ctx_proj_buf, 0, 1);
        enc.setRef(self.hidden_norm, 2);
        enc.setBuffer(self.ctx_normed_buf, 0, 3);
        enc.setValue(DsparkRmsNormParams{ .rows = chunk, .hidden = cfg.hidden_size, .add_res = 0, .eps = cfg.rms_norm_eps }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        for (0..cfg.num_layers) |li| {
            const l = self.layers[li];
            self.dispatchLinear(enc, self.ctx_normed_buf.view(0), l.kv_proj, self.ctx_kv_buf.view(0), chunk);
            enc.barrier();

            enc.setPipeline(self.p_ctx_kv);
            enc.setBuffer(self.ctx_kv_buf, 0, 0);
            enc.setRef(l.k_norm, 1);
            enc.setBuffer(self.inv_freq_buf, 0, 2);
            enc.setBuffer(l.k_ctx, 0, 3);
            enc.setBuffer(l.v_ctx, 0, 4);
            enc.setValue(DsparkCtxKvParams{
                .rows = chunk,
                .num_kv_heads = cfg.num_kv_heads,
                .head_dim = cfg.head_dim,
                .start_pos = start_pos,
                .ring_size = self.ring_size,
                .eps = cfg.rms_norm_eps,
            }, 5);
            enc.dispatchGroups(.{ .width = cfg.num_kv_heads, .height = chunk, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }

    /// Project pre-packed BF16 taps into the 5-layer draft context KV ring at [start_pos .. start_pos + n_rows).
    pub fn ingestPackedTaps(self: *ErgoDsparkDrafter, taps_bf16: BufferRef, n_rows: u32, start_pos: u32) !void {
        if (n_rows == 0) return;
        const t0 = nowMs();
        const tap_row_bytes: usize = @as(usize, self.cfg.tapWidth()) * 2;

        // Cap batch by ring_size so a single GPU dispatch never aliases two positions onto the same ring slot.
        const batch_cap: u32 = @max(@as(u32, 1), @min(ErgoDsparkDrafter.max_ctx_batch, self.ring_size));
        var offset: u32 = 0;
        while (offset < n_rows) {
            const chunk = @min(n_rows - offset, batch_cap);
            const src_ref = taps_bf16.at(@as(usize, offset) * tap_row_bytes);

            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            encodeCtxChunk(self, &enc, src_ref, chunk, start_pos + offset);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
            offset += chunk;
        }
        self.ctx_len = start_pos + n_rows;
        self.last_ingest_ms = nowMs() - t0;
    }

    /// Gather accepted target tap rows from target.taps_buf on GPU and inject them into the draft KV ring.
    pub fn ingestFromModel(self: *ErgoDsparkDrafter, target: *const Model, row_indices: []const u32, start_pos: u32) !void {
        if (row_indices.len == 0) return;
        for (row_indices) |ri| {
            if (ri >= target.max_rows) return error.InvalidRowIndex;
        }
        const t0 = nowMs();
        const tbuf = target.taps_buf orelse return error.TargetTapsDisabled;
        const cfg = self.cfg;
        const tap_w = cfg.tapWidth();
        const stride_elems: u32 = @intCast(target.taps_layer_stride / 2);

        const batch_cap: usize = @max(@as(usize, 1), @min(@as(usize, ErgoDsparkDrafter.max_ctx_batch), @as(usize, self.ring_size)));
        var offset: usize = 0;
        while (offset < row_indices.len) {
            const chunk: u32 = @intCast(@min(row_indices.len - offset, batch_cap));
            @memcpy(self.row_idx_buf.slice(u32, chunk), row_indices[offset..][0..chunk]);

            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();

            enc.setPipeline(self.p_pack_taps);
            enc.setBuffer(tbuf, 0, 0);
            enc.setBuffer(self.row_idx_buf, 0, 1);
            enc.setBuffer(self.ctx_taps_buf, 0, 2);
            enc.setValue(DsparkPackTapsParams{
                .n_rows = chunk,
                .hidden = cfg.hidden_size,
                .num_taps = @intCast(cfg.num_taps),
                .layer_stride_elems = stride_elems,
            }, 3);
            enc.dispatchGroups(.{ .width = (tap_w + 255) / 256, .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            encodeCtxChunk(self, &enc, self.ctx_taps_buf.view(0), chunk, start_pos + @as(u32, @intCast(offset)));
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
            offset += chunk;
        }
        self.ctx_len = start_pos + @as(u32, @intCast(row_indices.len));
        self.last_ingest_ms = nowMs() - t0;
    }

    pub fn encodeBackboneAndBaseLogits(
        self: *ErgoDsparkDrafter,
        enc: *mtl.Encoder,
        shared: SharedTargetRefs,
        anchor_tok: u32,
        gamma: u32,
        prefix_len: u32,
    ) void {
        const cfg = self.cfg;
        const B = gamma;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

        const blk_toks = self.blk_toks_buf.slice(u32, B);
        blk_toks[0] = anchor_tok;
        for (1..B) |i| blk_toks[i] = cfg.mask_token_id;
        self.markov_toks_buf.slice(u32, 1)[0] = anchor_tok;

        enc.setPipeline(self.p_embed);
        enc.setBuffer(self.blk_toks_buf, 0, 0);
        enc.setRef(shared.embed_codes, 1);
        enc.setBuffer(self.h_buf, 0, 2);
        enc.setValue(DsparkEmbedParams{
            .rows = B,
            .hidden = cfg.hidden_size,
            .embed_dtype = shared.embed_dtype,
        }, 3);
        enc.dispatchGroups(.{ .width = (cfg.hidden_size + 255) / 256, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setBuffer(self.h_buf, 0, 1);
        enc.setRef(self.layers[0].input_norm, 2);
        enc.setBuffer(self.normed_buf, 0, 3);
        enc.setValue(DsparkRmsNormParams{
            .rows = B,
            .hidden = cfg.hidden_size,
            .add_res = 0,
            .eps = cfg.rms_norm_eps,
        }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        for (0..cfg.num_layers) |li| {
            const l = self.layers[li];

            self.dispatchLinear(enc, self.normed_buf.view(0), l.qkv_proj, self.qkv_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_blk_qkv);
            enc.setBuffer(self.qkv_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_blk_buf, 0, 4);
            enc.setBuffer(self.k_blk_buf, 0, 5);
            enc.setBuffer(self.v_blk_buf, 0, 6);
            enc.setValue(DsparkBlkQkvParams{
                .block_size = B,
                .num_heads = cfg.num_heads,
                .num_kv_heads = cfg.num_kv_heads,
                .head_dim = cfg.head_dim,
                .start_pos = prefix_len,
                .eps = cfg.rms_norm_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = cfg.num_heads + cfg.num_kv_heads, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_attn);
            enc.setBuffer(self.q_blk_buf, 0, 0);
            enc.setBuffer(l.k_ctx, 0, 1);
            enc.setBuffer(l.v_ctx, 0, 2);
            enc.setBuffer(self.k_blk_buf, 0, 3);
            enc.setBuffer(self.v_blk_buf, 0, 4);
            enc.setBuffer(self.attn_out_buf, 0, 5);
            enc.setValue(DsparkAttnParams{
                .block_size = B,
                .num_heads = cfg.num_heads,
                .num_kv_heads = cfg.num_kv_heads,
                .prefix_len = prefix_len,
                .ring_size = self.ring_size,
                .sliding_window = cfg.sliding_window,
                .is_causal = if (cfg.is_causal) 1 else 0,
                .scale = scale,
            }, 6);
            enc.dispatchGroups(.{ .width = cfg.num_heads, .height = B, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(enc, self.attn_out_buf.view(0), l.o_proj, self.delta_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_rms_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.h_buf, 0, 1);
            enc.setRef(l.post_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setValue(DsparkRmsNormParams{
                .rows = B,
                .hidden = cfg.hidden_size,
                .add_res = 1,
                .eps = cfg.rms_norm_eps,
            }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(enc, self.normed_buf.view(0), l.gate_up, self.mlp_gu_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_swiglu);
            enc.setBuffer(self.mlp_gu_buf, 0, 0);
            enc.setBuffer(self.mlp_act_buf, 0, 1);
            enc.setValue(DsparkSwigluParams{ .rows = B, .inter = cfg.intermediate_size }, 2);
            enc.dispatchGroups(.{ .width = (cfg.intermediate_size + 255) / 256, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(enc, self.mlp_act_buf.view(0), l.down_proj, self.delta_buf.view(0), B);
            enc.barrier();

            const is_last = (li + 1 == cfg.num_layers);
            enc.setPipeline(self.p_rms_norm);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.h_buf, 0, 1);
            enc.setRef(if (is_last) self.final_norm else self.layers[li + 1].input_norm, 2);
            enc.setBuffer(if (is_last) self.raw_hidden_buf else self.normed_buf, 0, 3);
            enc.setValue(DsparkRmsNormParams{
                .rows = B,
                .hidden = cfg.hidden_size,
                .add_res = 1,
                .eps = cfg.rms_norm_eps,
            }, 4);
            enc.dispatchGroups(.{ .width = 1, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        self.dispatchBf16(enc, self.raw_hidden_buf.view(0), shared.lm_head, self.base_logits_buf.view(0), B);
        enc.barrier();
    }

    pub fn encodeConfidenceHead(self: *const ErgoDsparkDrafter, enc: *mtl.Encoder, gamma: u32) void {
        const pw = self.conf_proj_w orelse return;
        const pb = self.conf_proj_b orelse return;
        enc.setPipeline(self.p_conf);
        enc.setBuffer(self.raw_hidden_buf, 0, 0);
        enc.setRef(self.markov_w1, 1);
        enc.setBuffer(self.markov_toks_buf, 0, 2);
        enc.setRef(pw, 3);
        enc.setRef(pb, 4);
        enc.setBuffer(self.conf_raw_buf, 0, 5);
        enc.setBuffer(self.conf_prob_buf, 0, 6);
        enc.setValue(DsparkConfParams{
            .block_size = gamma,
            .hidden = self.cfg.hidden_size,
            .rank = self.cfg.markov_rank,
            .with_markov = if (self.cfg.confidence_head_with_markov) 1 else 0,
        }, 7);
        enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    /// Propose gamma (<= block_size) greedy draft tokens in a single Metal command buffer.
    pub fn proposeGreedy(
        self: *ErgoDsparkDrafter,
        shared: SharedTargetRefs,
        anchor_tok: u32,
        gamma_req: usize,
        prefix_len: u32,
        compute_conf: bool,
    ) !DraftProposal {
        const t0 = nowMs();
        const cfg = self.cfg;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const gamma: u32 = @intCast(@max(@as(usize, 1), @min(gamma_req, cfg.block_size)));
        const V: u32 = cfg.vocab_size;
        const chunks: u32 = (V + 255) / 256;

        const prev_api = self.ctx.api;
        if (self.ctx.has_metal4 and !self.ctx.force_simd) self.ctx.api = .metal4_device;
        defer self.ctx.api = prev_api;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        self.encodeBackboneAndBaseLogits(&enc, shared, anchor_tok, gamma, prefix_len);

        for (0..gamma) |s| {
            const mp = DsparkMarkovParams{
                .vocab = V,
                .rank = cfg.markov_rank,
                .chunks = chunks,
                .prev_slot = @intCast(s),
                .out_slot = @intCast(s + 1),
                .write_logits = 0,
            };
            const base_off: usize = s * @as(usize, V) * 2;
            enc.setPipeline(self.p_markov_s1);
            enc.setBuffer(self.base_logits_buf, base_off, 0);
            enc.setRef(self.markov_w1, 1);
            enc.setRef(self.markov_w2, 2);
            enc.setBuffer(self.markov_toks_buf, 0, 3);
            enc.setBuffer(self.step_logits_buf, 0, 4);
            enc.setBuffer(self.chunk_val_buf, 0, 5);
            enc.setBuffer(self.chunk_idx_buf, 0, 6);
            enc.setValue(mp, 7);
            enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_markov_s2);
            enc.setBuffer(self.chunk_val_buf, 0, 0);
            enc.setBuffer(self.chunk_idx_buf, 0, 1);
            enc.setBuffer(self.markov_toks_buf, 0, 2);
            enc.setBuffer(self.out_max_buf, 0, 3);
            enc.setValue(mp, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        if (compute_conf and self.conf_proj_w != null) {
            self.encodeConfidenceHead(&enc, gamma);
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        var prop = DraftProposal{ .gamma = gamma, .draft_ms = nowMs() - t0 };
        const toks = self.markov_toks_buf.slice(u32, gamma + 1);
        @memcpy(prop.verify_ids[0 .. gamma + 1], toks);
        if (compute_conf and self.conf_proj_w != null) {
            @memcpy(prop.confidence[0..gamma], self.conf_prob_buf.slice(f32, gamma));
            @memcpy(prop.confidence_raw[0..gamma], self.conf_raw_buf.slice(f32, gamma));
        }
        self.last_draft_ms = prop.draft_ms;
        return prop;
    }

    /// Propose gamma sampled tokens from FP32 draft logits, optionally retaining each step's SparseDist.
    pub fn proposeSampled(
        self: *ErgoDsparkDrafter,
        shared: SharedTargetRefs,
        anchor_tok: u32,
        gamma_req: usize,
        prefix_len: u32,
        sampling: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
        q_dists_out: ?[]samp_mod.SparseDist,
        compute_conf: bool,
    ) !DraftProposal {
        const t0 = nowMs();
        const cfg = self.cfg;
        if (anchor_tok >= cfg.vocab_size) return error.InvalidTokenId;
        const gamma: u32 = @intCast(@max(@as(usize, 1), @min(gamma_req, cfg.block_size)));
        if (q_dists_out) |qd| std.debug.assert(qd.len >= gamma);
        const V: u32 = cfg.vocab_size;
        const chunks: u32 = (V + 255) / 256;

        const prev_api = self.ctx.api;
        if (self.ctx.has_metal4 and !self.ctx.force_simd) self.ctx.api = .metal4_device;
        defer self.ctx.api = prev_api;

        {
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeBackboneAndBaseLogits(&enc, shared, anchor_tok, gamma, prefix_len);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
        }

        var built: usize = 0;
        errdefer if (q_dists_out) |qd| {
            for (0..built) |qi| qd[qi].deinit(self.a);
        };

        const toks_slice = self.markov_toks_buf.slice(u32, gamma + 1);
        const step_logits = self.step_logits_buf.slice(f32, V);

        for (0..gamma) |s| {
            const mp = DsparkMarkovParams{
                .vocab = V,
                .rank = cfg.markov_rank,
                .chunks = chunks,
                .prev_slot = @intCast(s),
                .out_slot = @intCast(s + 1),
                .write_logits = 1,
            };
            const base_off: usize = s * @as(usize, V) * 2;
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();

            enc.setPipeline(self.p_markov_s1);
            enc.setBuffer(self.base_logits_buf, base_off, 0);
            enc.setRef(self.markov_w1, 1);
            enc.setRef(self.markov_w2, 2);
            enc.setBuffer(self.markov_toks_buf, 0, 3);
            enc.setBuffer(self.step_logits_buf, 0, 4);
            enc.setBuffer(self.chunk_val_buf, 0, 5);
            enc.setBuffer(self.chunk_idx_buf, 0, 6);
            enc.setValue(mp, 7);
            enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_markov_s2);
            enc.setBuffer(self.chunk_val_buf, 0, 0);
            enc.setBuffer(self.chunk_idx_buf, 0, 1);
            enc.setBuffer(self.markov_toks_buf, 0, 2);
            enc.setBuffer(self.out_max_buf, 0, 3);
            enc.setValue(mp, 4);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            const greedy_id = toks_slice[s + 1];
            const max_val = self.out_max_buf.slice(f32, 1)[0];
            var dist = try samp_mod.SparseDist.buildF32(self.a, step_logits, greedy_id, max_val, sampling);
            if (q_dists_out) |qd| {
                qd[s] = dist;
                built += 1;
                toks_slice[s + 1] = qd[s].sample(rng);
            } else {
                defer dist.deinit(self.a);
                toks_slice[s + 1] = dist.sample(rng);
            }
        }

        if (compute_conf and self.conf_proj_w != null) {
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeConfidenceHead(&enc, gamma);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
        }

        var prop = DraftProposal{ .gamma = gamma, .draft_ms = nowMs() - t0 };
        @memcpy(prop.verify_ids[0 .. gamma + 1], toks_slice);
        if (compute_conf and self.conf_proj_w != null) {
            @memcpy(prop.confidence[0..gamma], self.conf_prob_buf.slice(f32, gamma));
            @memcpy(prop.confidence_raw[0..gamma], self.conf_raw_buf.slice(f32, gamma));
        }
        self.last_draft_ms = prop.draft_ms;
        return prop;
    }
};
