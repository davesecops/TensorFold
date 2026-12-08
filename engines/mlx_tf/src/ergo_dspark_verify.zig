//! End-to-end Ergo-dspark speculative verification with exact-sequence parity for T=0 and T>0 decoding.
const owner = @import("ergo_dspark.zig");
const std = owner.std;
const spec_mod = owner.spec_mod;
const samp_mod = owner.samp_mod;
const DraftSampleMode = owner.DraftSampleMode;
const PhaseTimings = owner.PhaseTimings;
const ErgoDsparkDrafter = owner.ErgoDsparkDrafter;
const Model = owner.Model;
const SharedTargetRefs = owner.SharedTargetRefs;
const max_block_size = owner.max_block_size;
const nowMs = owner.nowMs;

pub const VerifyRoundResult = struct {
    emitted: usize = 0,
    accepted_drafts: usize = 0,
    hit_stop: bool = false,
    next_anchor: u32 = 0,
};

pub const ExactSeqMatch = struct {
    exact: bool,
    matched: usize,
};

pub const DsparkCheckStatus = enum {
    pass,
    unexercised,
    diff,

    pub fn label(self: DsparkCheckStatus) []const u8 {
        return switch (self) {
            .pass => "100% BIT-EXACT",
            .unexercised => "UNEXERCISED (0 proposals)",
            .diff => "DIFF",
        };
    }
};

/// Qualify a dspark-check case: mismatches fail, and 0 proposals cannot certify speculative mode parity.
pub fn qualifyDsparkCheck(exact: bool, drafts_proposed: usize) DsparkCheckStatus {
    if (!exact) return .diff;
    if (drafts_proposed == 0) return .unexercised;
    return .pass;
}

/// Compare two token sequences element-by-element and report exact equality plus matched count.
pub fn compareExactSequence(ref: []const u32, got: []const u32) ExactSeqMatch {
    var exact = (ref.len == got.len);
    var matched: usize = 0;
    for (0..@min(ref.len, got.len)) |k| {
        if (ref[k] == got[k]) matched += 1 else exact = false;
    }
    return .{ .exact = exact, .matched = matched };
}

/// Verify a proposed draft chain sequentially with 1:1 target draws, stopping on EOS, stop hook, budget, or mismatch.
pub fn verifyExactChain(draft_tokens: []const u32, rem_budget: usize, hooks: anytype) !VerifyRoundResult {
    var res = VerifyRoundResult{};
    if (rem_budget == 0) {
        res.hit_stop = true;
        return res;
    }
    for (draft_tokens, 0..) |draft_tok, i| {
        const emitted = try hooks.draw(i);
        if (hooks.isEos(emitted)) {
            res.hit_stop = true;
            break;
        }
        const stop_now = try hooks.onEmit(emitted);
        res.emitted += 1;
        const matched = (emitted == draft_tok);
        if (matched) res.accepted_drafts += 1;
        if (stop_now or res.emitted >= rem_budget) {
            res.hit_stop = true;
            break;
        }
        if (!matched) {
            res.next_anchor = emitted;
            break;
        }
    }
    if (!res.hit_stop and res.accepted_drafts == draft_tokens.len and res.emitted < rem_budget) {
        const bonus = try hooks.draw(draft_tokens.len);
        if (hooks.isEos(bonus)) {
            res.hit_stop = true;
        } else {
            const stop_now = try hooks.onEmit(bonus);
            res.emitted += 1;
            if (stop_now) res.hit_stop = true;
            res.next_anchor = bonus;
        }
    }
    return res;
}

pub const ErgoDsparkDecoder = struct {
    a: std.mem.Allocator,
    target: *Model,
    drafter: *ErgoDsparkDrafter,
    shared: SharedTargetRefs,
    draft_conf_thresh: f32 = 0.0,
    draft_max_gamma: usize = max_block_size,
    draft_sample_mode: DraftSampleMode = .argmax,
    last_prefill_ms: f64 = 0.0,
    last_draft_ms_sum: f64 = 0.0,
    last_verify_ms_sum: f64 = 0.0,
    last_ingest_ms_sum: f64 = 0.0,
    last_committed_gen: usize = 0,
    last_committed_next_tok: ?u32 = null,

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

    pub fn deinit(_: *ErgoDsparkDecoder) void {}

    pub fn effectivePrefillChunk(self: *const ErgoDsparkDecoder) u32 {
        return @max(@as(u32, 1), @min(self.target.max_rows, @as(u32, 512)));
    }

    pub fn lastPhaseTimings(self: *const ErgoDsparkDecoder) PhaseTimings {
        return .{
            .draft_ms = self.last_draft_ms_sum,
            .verify_ms = self.last_verify_ms_sum,
            .ingest_ms = self.last_ingest_ms_sum,
        };
    }

    /// Generate up to max_tokens with exact-sequence parity to target-only decoding for T=0 and T>0.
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

        const is_greedy = sampling.isGreedy();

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
        const is_greedy = sampling.isGreedy();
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
            const prop = if (is_greedy or self.draft_sample_mode == .argmax)
                try d.proposeGreedy(self.shared, anchor, gamma, prefix_len, use_conf)
            else blk: {
                // Clone target rng so CRN-coupled drafting never perturbs target's RNG stream.
                var draft_rng = rng;
                break :blk try d.proposeSampled(self.shared, anchor, gamma, prefix_len, sampling, &draft_rng, null, use_conf);
            };
            self.last_draft_ms_sum += prop.draft_ms;

            // Truncate draft chain before the first low-confidence token; target sequence stays exact.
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

            const RoundHooks = struct {
                target: *Model,
                picks: []const u32,
                is_greedy: bool,
                sampling: samp_mod.SamplingParams,
                rng: *samp_mod.Rng,
                stop_on_eos: bool,
                out_ids: ?*std.ArrayList(u32),
                out_alloc: std.mem.Allocator,
                on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
                should_stop: ?*const fn (ctx: ?*anyopaque) bool,
                cb_ctx: ?*anyopaque,

                pub fn draw(h: *@This(), row: usize) !u32 {
                    return if (h.is_greedy) h.picks[row] else h.target.sampleRow(row, h.sampling, h.rng);
                }

                pub fn isEos(h: *@This(), tok: u32) bool {
                    return h.stop_on_eos and h.target.c.isEos(tok);
                }

                pub fn onEmit(h: *@This(), tok: u32) !bool {
                    if (h.out_ids) |list| try list.append(h.out_alloc, tok);
                    if (h.on_token) |cb| cb(h.cb_ctx, tok);
                    return if (h.should_stop) |ss| ss(h.cb_ctx) else false;
                }
            };
            var hooks = RoundHooks{
                .target = t,
                .picks = picks,
                .is_greedy = is_greedy,
                .sampling = sampling,
                .rng = &rng,
                .stop_on_eos = stop_on_eos,
                .out_ids = out_ids,
                .out_alloc = out_alloc,
                .on_token = on_token,
                .should_stop = should_stop,
                .cb_ctx = cb_ctx,
            };
            const vr = try verifyExactChain(prop.verify_ids[1 .. 1 + eff_gamma], rem_budget, &hooks);
            stats.tokens_generated += vr.emitted;
            stats.drafts_accepted += vr.accepted_drafts;

            // Keep draft context KV in lockstep with target.pos for multi-turn prefix checkpoints.
            const keep_len = 1 + vr.accepted_drafts;
            try t.commitKeep(kept_rows[0..keep_len]);
            try d.ingestFromModel(t, kept_rows[0..keep_len], prefix_len);
            self.last_ingest_ms_sum += d.last_ingest_ms;
            self.last_committed_gen += keep_len;
            self.last_committed_next_tok = picks[vr.accepted_drafts];

            anchor = vr.next_anchor;
            if (vr.hit_stop) break;
        }

        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};
