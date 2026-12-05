//! End-to-end Ergo-dspark speculative verification for exact greedy (T=0) and Leviathan/Chen (T>0) decoding.
const owner = @import("ergo_dspark.zig");
const std = owner.std;
const spec_mod = owner.spec_mod;
const samp_mod = owner.samp_mod;
const ErgoDsparkDrafter = owner.ErgoDsparkDrafter;
const Model = owner.Model;
const SharedTargetRefs = owner.SharedTargetRefs;
const max_block_size = owner.max_block_size;
const nowMs = owner.nowMs;

pub const ErgoDsparkDecoder = struct {
    a: std.mem.Allocator,
    target: *Model,
    drafter: *ErgoDsparkDrafter,
    shared: SharedTargetRefs,
    draft_conf_thresh: f32 = 0.0,
    draft_max_gamma: usize = max_block_size,
    last_prefill_ms: f64 = 0.0,
    last_draft_ms_sum: f64 = 0.0,
    last_verify_ms_sum: f64 = 0.0,
    last_ingest_ms_sum: f64 = 0.0,
    last_committed_gen: usize = 0,
    last_committed_next_tok: ?u32 = null,
    res_scratch: samp_mod.ResidualScratch = .{},

    pub fn init(a: std.mem.Allocator, target: *Model, drafter: *ErgoDsparkDrafter) !ErgoDsparkDecoder {
        try drafter.cfg.validate();
        if (target.c.arch != .ergo) return error.UnsupportedDsparkTargetArch;
        if (target.taps_buf == null) return error.TargetTapsDisabled;
        if (target.c.hidden_size != drafter.cfg.hidden_size) return error.DsparkHiddenSizeMismatch;
        if (target.c.vocab_size != drafter.cfg.vocab_size) return error.DsparkVocabSizeMismatch;
        if (drafter.cfg.num_taps > target.ergo_tap_layers.len) return error.UnsupportedDsparkTapCount;
        if (target.max_rows < drafter.cfg.block_size + 1) return error.TargetMaxRowsTooSmall;
        for (0..drafter.cfg.num_taps) |i| {
            if (drafter.cfg.target_layer_ids[i] >= target.c.num_layers) return error.InvalidDsparkTargetLayerId;
        }
        const shared = try SharedTargetRefs.fromModel(target);
        if (shared.lm_head.n != drafter.cfg.vocab_size or shared.lm_head.k != drafter.cfg.hidden_size) {
            return error.DsparkLmHeadShapeMismatch;
        }
        target.ergo_tap_layers = @splat(std.math.maxInt(usize));
        for (0..drafter.cfg.num_taps) |i| {
            target.ergo_tap_layers[i] = drafter.cfg.target_layer_ids[i];
        }
        return .{
            .a = a,
            .target = target,
            .drafter = drafter,
            .shared = shared,
        };
    }

    pub fn deinit(self: *ErgoDsparkDecoder) void {
        self.res_scratch.deinit(self.a);
    }

    pub fn effectivePrefillChunk(self: *const ErgoDsparkDecoder) u32 {
        return @max(@as(u32, 1), @min(self.target.max_rows, @as(u32, 512)));
    }

    fn buildTargetRowDist(m: *const Model, row: usize, params: samp_mod.SamplingParams) !samp_mod.SparseDist {
        const greedy = m.out_tok_buf.slice(u32, row + 1)[row];
        const max_v = m.out_val_buf.slice(f32, row + 1)[row];
        const all_logits = m.logits_buf.slice(u16, (row + 1) * m.c.vocab_size);
        const row_logits = all_logits[row * m.c.vocab_size ..][0..m.c.vocab_size];
        return samp_mod.SparseDist.build(m.a, row_logits, greedy, max_v, params);
    }

    /// Generate up to max_tokens with exact greedy parity (T=0) or exact Leviathan/Chen sampling (T>0).
    pub fn generate(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        sampling: samp_mod.SamplingParams,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        return self.generateWithStop(prompt, max_tokens, stop_on_eos, sampling, out_ids, out_alloc, on_token, null, cb_ctx);
    }

    pub fn generateWithStop(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        sampling: samp_mod.SamplingParams,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        should_stop: ?*const fn (ctx: ?*anyopaque) bool,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const t = self.target;
        const d = self.drafter;
        t.reset();
        d.reset();

        const is_greedy = (sampling.temperature <= 1e-6);

        const tp0 = nowMs();
        const chunk_cap: usize = @intCast(self.effectivePrefillChunk());
        var chunk_rows: [512]u32 = undefined;
        for (0..chunk_cap) |i| chunk_rows[i] = @intCast(i);

        var offset: usize = 0;
        var anchor: u32 = 0;
        while (offset < prompt.len) {
            const n = @min(prompt.len - offset, chunk_cap);
            const is_last = (offset + n == prompt.len);
            const start_pos = t.pos;
            anchor = try t.forwardCommitChunk(prompt[offset..][0..n], is_last, is_last and !is_greedy);
            try d.ingestFromModel(t, chunk_rows[0..n], start_pos);
            offset += n;
        }
        self.last_prefill_ms = nowMs() - tp0;
        return self.generateFromPrefilled(anchor, prompt.len > 0, max_tokens, stop_on_eos, sampling, out_ids, out_alloc, on_token, should_stop, cb_ctx);
    }

    /// Continue speculative decoding from an already-prefilled or prefix-cache-restored target/drafter state.
    pub fn generateFromPrefilled(
        self: *ErgoDsparkDecoder,
        initial_greedy_anchor: u32,
        has_prompt_logits: bool,
        max_tokens: usize,
        stop_on_eos: bool,
        sampling: samp_mod.SamplingParams,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        should_stop: ?*const fn (ctx: ?*anyopaque) bool,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const t = self.target;
        const d = self.drafter;

        self.last_draft_ms_sum = 0.0;
        self.last_verify_ms_sum = 0.0;
        self.last_ingest_ms_sum = 0.0;
        self.last_committed_gen = 0;
        self.last_committed_next_tok = initial_greedy_anchor;

        var stats = spec_mod.SpecStats{};
        const is_greedy = (sampling.temperature <= 1e-6);
        var rng = samp_mod.Rng.init(sampling.seed);

        var anchor: u32 = initial_greedy_anchor;
        if (!is_greedy and has_prompt_logits) {
            anchor = try t.sampleRow(0, sampling, &rng);
        }
        if (max_tokens == 0) return stats;

        const td0 = nowMs();
        if (stop_on_eos and t.c.isEos(anchor)) return stats;
        if (out_ids) |list| try list.append(out_alloc, anchor);
        if (on_token) |cb| cb(cb_ctx, anchor);
        stats.tokens_generated += 1;
        if (should_stop) |ss| if (ss(cb_ctx)) {
            stats.decode_ms = nowMs() - td0;
            return stats;
        };

        var kept_rows: [max_block_size + 1]u32 = undefined;
        for (0..kept_rows.len) |i| kept_rows[i] = @intCast(i);
        var q_dists: [max_block_size]samp_mod.SparseDist = undefined;

        const cap_gamma: usize = @min(@as(usize, d.cfg.block_size), @max(@as(usize, 1), self.draft_max_gamma));

        while (stats.tokens_generated < max_tokens) {
            const rem_budget = max_tokens - stats.tokens_generated;
            const ctx_room: usize = if (t.pos < t.max_context) @as(usize, t.max_context - t.pos) else 0;
            if (ctx_room == 0) break;

            const gamma = @min(cap_gamma, @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0));
            stats.rounds += 1;

            if (gamma == 0) {
                const prefix_len = t.pos;
                var greedy_after: u32 = 0;
                const next_tok = if (is_greedy) blk: {
                    const gt = try t.step(anchor);
                    greedy_after = gt;
                    break :blk gt;
                } else blk: {
                    greedy_after = try t.stepWithLogits(anchor);
                    break :blk try t.sampleRow(0, sampling, &rng);
                };
                try d.ingestFromModel(t, kept_rows[0..1], prefix_len);
                self.last_ingest_ms_sum += d.last_ingest_ms;
                self.last_committed_gen += 1;
                self.last_committed_next_tok = greedy_after;

                if (stop_on_eos and t.c.isEos(next_tok)) break;
                if (out_ids) |list| try list.append(out_alloc, next_tok);
                if (on_token) |cb| cb(cb_ctx, next_tok);
                stats.tokens_generated += 1;
                if (should_stop) |ss| if (ss(cb_ctx)) break;
                anchor = next_tok;
                continue;
            }

            stats.spec_rounds += 1;
            const prefix_len = t.pos;

            const use_conf = (self.draft_conf_thresh > 0.0) and (d.conf_proj_w != null) and (gamma > 1);
            var built_q: usize = 0;
            defer for (0..built_q) |qi| q_dists[qi].deinit(d.a);

            const prop = if (is_greedy)
                try d.proposeGreedy(self.shared, anchor, gamma, prefix_len, use_conf)
            else blk: {
                const p = try d.proposeSampled(self.shared, anchor, gamma, prefix_len, sampling, &rng, q_dists[0..gamma], use_conf);
                built_q = p.gamma;
                break :blk p;
            };
            self.last_draft_ms_sum += prop.draft_ms;

            // Truncate draft chain before the first low-confidence token; target distribution stays exact.
            var eff_gamma: usize = prop.gamma;
            if (use_conf) {
                for (1..prop.gamma) |ci| {
                    if (prop.confidence[ci] < self.draft_conf_thresh) {
                        eff_gamma = ci;
                        break;
                    }
                }
            }

            const n_rows = 1 + eff_gamma;
            stats.drafts_proposed += eff_gamma;
            const tv0 = nowMs();
            const picks = try t.verifyChain(prop.verify_ids[0..n_rows]);
            self.last_verify_ms_sum += nowMs() - tv0;

            var accepted_drafts: usize = 0;
            var hit_eos = false;
            var next_anchor: u32 = picks[0];

            if (is_greedy) {
                for (0..eff_gamma) |i| {
                    const emitted = picks[i];
                    if (stop_on_eos and t.c.isEos(emitted)) {
                        hit_eos = true;
                        break;
                    }
                    if (out_ids) |list| try list.append(out_alloc, emitted);
                    if (on_token) |cb| cb(cb_ctx, emitted);
                    stats.tokens_generated += 1;
                    if (should_stop) |ss| if (ss(cb_ctx)) {
                        hit_eos = true;
                        break;
                    };
                    if (stats.tokens_generated >= max_tokens) {
                        hit_eos = true;
                        break;
                    }
                    if (emitted == prop.verify_ids[i + 1]) {
                        accepted_drafts += 1;
                        next_anchor = picks[i + 1];
                    } else {
                        next_anchor = emitted;
                        break;
                    }
                }
                if (!hit_eos and accepted_drafts == eff_gamma and stats.tokens_generated < max_tokens) {
                    const bonus = picks[eff_gamma];
                    if (stop_on_eos and t.c.isEos(bonus)) {
                        hit_eos = true;
                    } else {
                        if (out_ids) |list| try list.append(out_alloc, bonus);
                        if (on_token) |cb| cb(cb_ctx, bonus);
                        stats.tokens_generated += 1;
                        if (should_stop) |ss| if (ss(cb_ctx)) {
                            hit_eos = true;
                        };
                        next_anchor = bonus;
                    }
                }
            } else {
                for (0..eff_gamma) |i| {
                    var p_dist = try buildTargetRowDist(t, i, sampling);
                    defer p_dist.deinit(t.a);

                    const cand = prop.verify_ids[i + 1];
                    const px = p_dist.probOf(cand);
                    const qx = q_dists[i].probOf(cand);
                    const accept = (qx > 0.0) and (px >= qx or rng.nextF64() * qx < px);

                    if (accept) {
                        if (stop_on_eos and t.c.isEos(cand)) {
                            hit_eos = true;
                            break;
                        }
                        if (out_ids) |list| try list.append(out_alloc, cand);
                        if (on_token) |cb| cb(cb_ctx, cand);
                        stats.tokens_generated += 1;
                        accepted_drafts += 1;
                        if (should_stop) |ss| if (ss(cb_ctx)) {
                            hit_eos = true;
                            break;
                        };
                        if (stats.tokens_generated >= max_tokens) {
                            hit_eos = true;
                            break;
                        }
                    } else {
                        const corr = try samp_mod.sampleResidualWithScratch(self.a, &self.res_scratch, &p_dist, &q_dists[i], &rng);
                        if (stop_on_eos and t.c.isEos(corr)) {
                            hit_eos = true;
                            break;
                        }
                        if (out_ids) |list| try list.append(out_alloc, corr);
                        if (on_token) |cb| cb(cb_ctx, corr);
                        stats.tokens_generated += 1;
                        next_anchor = corr;
                        if (should_stop) |ss| if (ss(cb_ctx)) {
                            hit_eos = true;
                        };
                        if (stats.tokens_generated >= max_tokens) hit_eos = true;
                        break;
                    }
                }
                if (!hit_eos and accepted_drafts == eff_gamma and stats.tokens_generated < max_tokens) {
                    var bonus_dist = try buildTargetRowDist(t, eff_gamma, sampling);
                    defer bonus_dist.deinit(t.a);
                    const bonus = bonus_dist.sample(&rng);
                    if (stop_on_eos and t.c.isEos(bonus)) {
                        hit_eos = true;
                    } else {
                        if (out_ids) |list| try list.append(out_alloc, bonus);
                        if (on_token) |cb| cb(cb_ctx, bonus);
                        stats.tokens_generated += 1;
                        if (should_stop) |ss| if (ss(cb_ctx)) {
                            hit_eos = true;
                        };
                        next_anchor = bonus;
                    }
                }
            }

            stats.drafts_accepted += accepted_drafts;

            // Keep draft context KV in lockstep with target.pos for multi-turn prefix checkpoints.
            const keep_len = 1 + accepted_drafts;
            try t.commitKeep(kept_rows[0..keep_len]);
            try d.ingestFromModel(t, kept_rows[0..keep_len], prefix_len);
            self.last_ingest_ms_sum += d.last_ingest_ms;
            self.last_committed_gen += keep_len;
            self.last_committed_next_tok = picks[accepted_drafts];

            anchor = next_anchor;
            if (hit_eos) break;
        }

        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};
