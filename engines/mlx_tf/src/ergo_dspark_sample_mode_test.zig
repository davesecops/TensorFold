//! Tests for selectable argmax/crn exact-sequence T>0 Ergo-dspark speculative decoding.
const std = @import("std");
const dspark = @import("ergo_dspark.zig");
const mtl = @import("metal4.zig");
const verify = @import("ergo_dspark_verify.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");
const synth = @import("ergo_dspark_test_synth.zig");
const tfq5_shared = @import("ergo_tfq5_shared_test.zig");

const Model = model_mod.Model;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

test {
    _ = @import("ergo_dspark_sample_mode_http_test.zig");
    _ = @import("ergo_dspark_sample_qa_test.zig");
}

test "DraftSampleMode parses argmax/crn and DsparkDecodeOpts rejects invalid or missing CLI flags" {
    try std.testing.expectEqual(dspark.DraftSampleMode.argmax, try dspark.parseDraftSampleMode("argmax"));
    try std.testing.expectEqual(dspark.DraftSampleMode.crn, try dspark.parseDraftSampleMode("crn"));
    try std.testing.expectEqualStrings("argmax", dspark.DraftSampleMode.argmax.name());
    try std.testing.expectEqualStrings("crn", dspark.DraftSampleMode.crn.name());

    for ([_][]const u8{ "", "ARGMAX", "CRN", "greedy", "rejection", "argmax ", " crn", "invalid" }) |bad| {
        try std.testing.expectError(error.InvalidDraftSampleMode, dspark.parseDraftSampleMode(bad));
    }

    var opts = dspark.DsparkDecodeOpts{};
    try std.testing.expectEqual(dspark.DraftSampleMode.argmax, opts.sample_mode);

    const argv_ok = [_][]const u8{
        "--unrelated",
        "--draft-sample-mode",
        "crn",
        "--draft-sample-mode=argmax",
        "--draft-conf-thresh",
        "0.35",
        "--draft-max-gamma",
        "4",
    };
    var idx: usize = 0;
    try std.testing.expect(!try opts.consumeArg(&argv_ok, &idx));
    try std.testing.expectEqual(@as(usize, 0), idx);
    idx = 1;
    try std.testing.expect(try opts.consumeArg(&argv_ok, &idx));
    try std.testing.expectEqual(@as(usize, 2), idx);
    try std.testing.expectEqual(dspark.DraftSampleMode.crn, opts.sample_mode);
    idx = 3;
    try std.testing.expect(try opts.consumeArg(&argv_ok, &idx));
    try std.testing.expectEqual(@as(usize, 3), idx);
    try std.testing.expectEqual(dspark.DraftSampleMode.argmax, opts.sample_mode);
    idx = 4;
    try std.testing.expect(try opts.consumeArg(&argv_ok, &idx));
    try std.testing.expectEqual(@as(usize, 5), idx);
    try std.testing.expectApproxEqAbs(@as(f32, 0.35), opts.conf_thresh, 1e-6);
    idx = 6;
    try std.testing.expect(try opts.consumeArg(&argv_ok, &idx));
    try std.testing.expectEqual(@as(usize, 7), idx);
    try std.testing.expectEqual(@as(usize, 4), opts.max_gamma);

    const argv_missing = [_][]const u8{"--draft-sample-mode"};
    idx = 0;
    try std.testing.expectError(error.MissingDraftSampleMode, opts.consumeArg(&argv_missing, &idx));

    const argv_bad_sep = [_][]const u8{ "--draft-sample-mode", "bogus" };
    idx = 0;
    try std.testing.expectError(error.InvalidDraftSampleMode, opts.consumeArg(&argv_bad_sep, &idx));

    const argv_bad_eq = [_][]const u8{"--draft-sample-mode=bogus"};
    idx = 0;
    try std.testing.expectError(error.InvalidDraftSampleMode, opts.consumeArg(&argv_bad_eq, &idx));

    const argv_bad_empty_eq = [_][]const u8{"--draft-sample-mode="};
    idx = 0;
    try std.testing.expectError(error.InvalidDraftSampleMode, opts.consumeArg(&argv_bad_empty_eq, &idx));

    const argv_missing_conf = [_][]const u8{"--draft-conf-thresh"};
    idx = 0;
    try std.testing.expectError(error.InvalidDraftConfThresh, opts.consumeArg(&argv_missing_conf, &idx));

    const argv_missing_gamma = [_][]const u8{"--draft-max-gamma"};
    idx = 0;
    try std.testing.expectError(error.InvalidDraftMaxGamma, opts.consumeArg(&argv_missing_gamma, &idx));

    // Verify `=` forms and non-numeric/out-of-range rejection for conf-thresh and max-gamma.
    const argv_eq_ok = [_][]const u8{ "--draft-conf-thresh=0.45", "--draft-max-gamma=6" };
    idx = 0;
    try std.testing.expect(try opts.consumeArg(&argv_eq_ok, &idx));
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), opts.conf_thresh, 1e-6);
    idx = 1;
    try std.testing.expect(try opts.consumeArg(&argv_eq_ok, &idx));
    try std.testing.expectEqual(@as(usize, 6), opts.max_gamma);

    for ([_][]const u8{ "--draft-conf-thresh=", "--draft-conf-thresh=abc", "--draft-conf-thresh=1.5", "--draft-conf-thresh=nan" }) |bad| {
        const av = [_][]const u8{bad};
        idx = 0;
        try std.testing.expectError(error.InvalidDraftConfThresh, opts.consumeArg(&av, &idx));
    }
    for ([_][]const u8{ "--draft-max-gamma=", "--draft-max-gamma=abc", "--draft-max-gamma=0", "--draft-max-gamma=9" }) |bad| {
        const av = [_][]const u8{bad};
        idx = 0;
        try std.testing.expectError(error.InvalidDraftMaxGamma, opts.consumeArg(&av, &idx));
    }

    // SamplingParams.isGreedy treats non-finite (NaN/Inf) and <=1e-6 consistently across all paths.
    try std.testing.expect((samp_mod.SamplingParams{ .temperature = 0.0 }).isGreedy());
    try std.testing.expect((samp_mod.SamplingParams{ .temperature = 1e-6 }).isGreedy());
    try std.testing.expect((samp_mod.SamplingParams{ .temperature = -1.0 }).isGreedy());
    try std.testing.expect((samp_mod.SamplingParams{ .temperature = std.math.nan(f32) }).isGreedy());
    try std.testing.expect((samp_mod.SamplingParams{ .temperature = std.math.inf(f32) }).isGreedy());
    try std.testing.expect(!(samp_mod.SamplingParams{ .temperature = 0.2 }).isGreedy());

    // verifyExactChain boundaries: rem_budget==0, drafted EOS, bonus EOS, and stop_now mid-chain.
    const MockHooks = struct {
        draws: []const u32,
        eos: u32 = 999,
        stop_tok: u32 = 998,
        draw_calls: usize = 0,
        emitted: [8]u32 = @splat(0),
        emitted_len: usize = 0,
        pub fn draw(h: *@This(), row: usize) !u32 {
            h.draw_calls += 1;
            return h.draws[row];
        }
        pub fn isEos(h: *@This(), tok: u32) bool {
            return tok == h.eos;
        }
        pub fn onEmit(h: *@This(), tok: u32) !bool {
            h.emitted[h.emitted_len] = tok;
            h.emitted_len += 1;
            return tok == h.stop_tok;
        }
    };
    {
        var h0 = MockHooks{ .draws = &.{ 10, 20 } };
        const r0 = try verify.verifyExactChain(&.{10}, 0, &h0);
        try std.testing.expect(r0.hit_stop and r0.emitted == 0 and r0.accepted_drafts == 0 and h0.draw_calls == 0);

        var h_eos_d = MockHooks{ .draws = &.{ 10, 999, 30 } };
        const r_eos_d = try verify.verifyExactChain(&.{ 10, 20 }, 8, &h_eos_d);
        try std.testing.expect(r_eos_d.hit_stop and r_eos_d.emitted == 1 and r_eos_d.accepted_drafts == 1);
        try std.testing.expectEqualSlices(u32, &.{10}, h_eos_d.emitted[0..h_eos_d.emitted_len]);

        var h_eos_b = MockHooks{ .draws = &.{ 10, 20, 999 } };
        const r_eos_b = try verify.verifyExactChain(&.{ 10, 20 }, 8, &h_eos_b);
        try std.testing.expect(r_eos_b.hit_stop and r_eos_b.emitted == 2 and r_eos_b.accepted_drafts == 2);

        var h_stop = MockHooks{ .draws = &.{ 10, 998, 30 } };
        const r_stop = try verify.verifyExactChain(&.{ 10, 998 }, 8, &h_stop);
        try std.testing.expect(r_stop.hit_stop and r_stop.emitted == 2 and r_stop.accepted_drafts == 2);
        try std.testing.expectEqualSlices(u32, &.{ 10, 998 }, h_stop.emitted[0..h_stop.emitted_len]);

        var h_stop_miss = MockHooks{ .draws = &.{ 10, 998, 30 } };
        const r_stop_miss = try verify.verifyExactChain(&.{ 10, 777 }, 8, &h_stop_miss);
        try std.testing.expect(r_stop_miss.hit_stop and r_stop_miss.emitted == 2 and r_stop_miss.accepted_drafts == 1);
        try std.testing.expectEqualSlices(u32, &.{ 10, 998 }, h_stop_miss.emitted[0..h_stop_miss.emitted_len]);
    }

    // compareExactSequence must accept equal slices and reject value or length mismatches.
    const eq = verify.compareExactSequence(&.{ 1, 2, 3 }, &.{ 1, 2, 3 });
    try std.testing.expect(eq.exact and eq.matched == 3);
    const val_diff = verify.compareExactSequence(&.{ 1, 2, 3 }, &.{ 1, 9, 3 });
    try std.testing.expect(!val_diff.exact and val_diff.matched == 2);
    const len_diff = verify.compareExactSequence(&.{ 1, 2, 3 }, &.{ 1, 2 });
    try std.testing.expect(!len_diff.exact and len_diff.matched == 2);
}

test "CRN achieves 100% acceptance vs argmax P(argmax) on matching Q=P with identical token sequence" {
    const a = std.testing.allocator;
    const V: usize = 8;
    const gamma: usize = 8;
    const n_tokens: usize = 256;
    const sp = samp_mod.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0, .seed = 20261206 };

    // Non-degenerate Markov distribution: top token has mass 0.40, remaining 7 tokens share 0.60.
    const base_probs = [V]f64{ 0.40, 0.22, 0.14, 0.09, 0.06, 0.04, 0.03, 0.02 };
    var dists: [V]samp_mod.SparseDist = undefined;
    var built: usize = 0;
    defer for (0..built) |i| dists[i].deinit(a);

    for (0..V) |state| {
        var logits: [V]f32 = undefined;
        var max_v: f32 = -std.math.inf(f32);
        var greedy_id: u32 = 0;
        for (0..V) |k| {
            const tok = (state + k) % V;
            const lv: f32 = @floatCast(@log(base_probs[k]));
            logits[tok] = lv;
            if (lv > max_v) {
                max_v = lv;
                greedy_id = @intCast(tok);
            }
        }
        dists[state] = try samp_mod.SparseDist.buildF32(a, &logits, greedy_id, max_v, sp);
        built += 1;
    }

    // 1. Target-only reference sequence.
    var ref_out: [n_tokens]u32 = undefined;
    {
        var rng = samp_mod.Rng.init(sp.seed);
        var cur: u32 = 0;
        for (0..n_tokens) |step| {
            cur = dists[cur].sample(&rng);
            ref_out[step] = cur;
        }
    }

    const RunStats = struct { proposed: usize, accepted: usize, rounds: usize };
    const runMode = struct {
        fn call(
            mode: dspark.DraftSampleMode,
            draft_gamma: usize,
            target_d: *const [V]samp_mod.SparseDist,
            draft_d: *const [V]samp_mod.SparseDist,
            seed: u64,
            out: []u32,
        ) !RunStats {
            var rng = samp_mod.Rng.init(seed);
            var anchor = target_d[0].sample(&rng);
            out[0] = anchor;
            var written: usize = 1;
            var proposed: usize = 0;
            var accepted: usize = 0;
            var rounds: usize = 0;

            while (written < out.len) {
                const rem = out.len - written;
                const g = @min(draft_gamma, if (rem > 1) rem - 1 else 0);
                rounds += 1;
                if (g == 0) {
                    anchor = target_d[anchor].sample(&rng);
                    out[written] = anchor;
                    written += 1;
                    continue;
                }

                var verify_ids: [gamma + 1]u32 = undefined;
                verify_ids[0] = anchor;
                if (mode == .argmax) {
                    for (0..g) |s| verify_ids[s + 1] = draft_d[verify_ids[s]].cands.items[0].id;
                } else {
                    var draft_rng = rng;
                    for (0..g) |s| verify_ids[s + 1] = draft_d[verify_ids[s]].sample(&draft_rng);
                }

                proposed += g;
                const Hooks = struct {
                    target: *const [V]samp_mod.SparseDist,
                    inputs: []const u32,
                    rng_ptr: *samp_mod.Rng,
                    dst: []u32,
                    pos: *usize,
                    pub fn draw(self: *@This(), row: usize) !u32 {
                        return self.target[self.inputs[row]].sample(self.rng_ptr);
                    }
                    pub fn isEos(_: *@This(), _: u32) bool {
                        return false;
                    }
                    pub fn onEmit(self: *@This(), tok: u32) !bool {
                        self.dst[self.pos.*] = tok;
                        self.pos.* += 1;
                        return false;
                    }
                };
                var hooks = Hooks{
                    .target = target_d,
                    .inputs = verify_ids[0 .. g + 1],
                    .rng_ptr = &rng,
                    .dst = out,
                    .pos = &written,
                };
                const res = try verify.verifyExactChain(verify_ids[1 .. 1 + g], rem, &hooks);
                accepted += res.accepted_drafts;
                anchor = res.next_anchor;
                if (res.hit_stop) break;
            }
            return .{ .proposed = proposed, .accepted = accepted, .rounds = rounds };
        }
    }.call;

    // 2. Q = P at gamma=1: CRN hits 100%, argmax matches P(argmax)=0.40, and both emit ref_out verbatim.
    var argmax_g1: [n_tokens]u32 = undefined;
    var crn_g1: [n_tokens]u32 = undefined;
    const st_argmax_g1 = try runMode(.argmax, 1, &dists, &dists, sp.seed, &argmax_g1);
    const st_crn_g1 = try runMode(.crn, 1, &dists, &dists, sp.seed, &crn_g1);
    try std.testing.expectEqualSlices(u32, &ref_out, &argmax_g1);
    try std.testing.expectEqualSlices(u32, &ref_out, &crn_g1);
    try std.testing.expect(st_crn_g1.proposed > 0);
    try std.testing.expectEqual(st_crn_g1.proposed, st_crn_g1.accepted);
    const rate_g1 = @as(f64, @floatFromInt(st_argmax_g1.accepted)) / @as(f64, @floatFromInt(st_argmax_g1.proposed));
    try std.testing.expect(rate_g1 > 0.30 and rate_g1 < 0.50);

    // 3. Q = P at gamma=8: CRN stays 100% while argmax drops to geometric rate p*(1-p^8)/(8*(1-p)) ~= 0.083.
    var argmax_out: [n_tokens]u32 = undefined;
    var crn_out: [n_tokens]u32 = undefined;
    const st_argmax = try runMode(.argmax, gamma, &dists, &dists, sp.seed, &argmax_out);
    const st_crn = try runMode(.crn, gamma, &dists, &dists, sp.seed, &crn_out);

    try std.testing.expectEqualSlices(u32, &ref_out, &argmax_out);
    try std.testing.expectEqualSlices(u32, &ref_out, &crn_out);
    try std.testing.expect(st_crn.proposed > 0);
    try std.testing.expectEqual(st_crn.proposed, st_crn.accepted);
    try std.testing.expect(st_argmax.proposed > 0);
    try std.testing.expect(st_argmax.accepted < st_argmax.proposed);
    const rate_g8 = @as(f64, @floatFromInt(st_argmax.accepted)) / @as(f64, @floatFromInt(st_argmax.proposed));
    try std.testing.expect(rate_g8 > 0.04 and rate_g8 < 0.16);
    try std.testing.expect(st_crn.rounds < st_argmax.rounds);

    // 4. Mismatched Q != P (rotated drafts): both modes still emit 100% identical token sequence.
    var skewed: [V]samp_mod.SparseDist = undefined;
    for (0..V) |s| skewed[s] = dists[(s + 3) % V];
    var argmax_skew: [n_tokens]u32 = undefined;
    var crn_skew: [n_tokens]u32 = undefined;
    _ = try runMode(.argmax, gamma, &dists, &skewed, sp.seed, &argmax_skew);
    _ = try runMode(.crn, gamma, &dists, &skewed, sp.seed, &crn_skew);
    try std.testing.expectEqualSlices(u32, &ref_out, &argmax_skew);
    try std.testing.expectEqualSlices(u32, &ref_out, &crn_skew);
}

pub fn collectTargetSampled(m: *Model, prompt: []const u32, sp: samp_mod.SamplingParams, out: []u32) !void {
    m.reset();
    var rng = samp_mod.Rng.init(sp.seed);
    const first = try m.prefill(prompt, 64);
    out[0] = if (sp.temperature <= 1e-6) first else try m.sampleRow(0, sp, &rng);
    for (1..out.len) |k| {
        if (sp.temperature <= 1e-6) {
            out[k] = try m.step(out[k - 1]);
        } else {
            _ = try m.stepWithLogits(out[k - 1]);
            out[k] = try m.sampleRow(0, sp, &rng);
        }
    }
}

pub fn runGpu3ArmParity(init_fn: *const fn (usize) mtl.Error!mtl.Context) !void {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContextWith(64, init_fn);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target_bf16");
    try tmp.dir.createDirPath(std.Options.debug_io, "target_tfq5");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const bf16_dir = try std.fs.path.join(a, &.{ base_dir, "target_bf16" });
    defer a.free(bf16_dir);
    const tfq5_dir = try std.fs.path.join(a, &.{ base_dir, "target_tfq5" });
    defer a.free(tfq5_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);

    try synth.writeSyntheticErgoTarget(a, bf16_dir);
    try synth.writeSyntheticErgoTarget(a, tfq5_dir);
    var prng = std.Random.DefaultPrng.init(0x7F05BEEF);
    try synth.writeSyntheticTfq5DenseShard(a, tfq5_dir, &.{
        .{ .name = "layers.0.attention.wqkv", .rows = 1024, .cols = 256, .rate_x2 = 9, .scale = 0.08 },
        .{ .name = "layers.0.attention.wo", .rows = 256, .cols = 512, .rate_x2 = 8, .scale = 0.08 },
        .{ .name = "layers.0.feed_forward.up_proj", .rows = 512, .cols = 256, .rate_x2 = 7, .scale = 0.08 },
        .{ .name = "layers.0.feed_forward.down_proj", .rows = 256, .cols = 512, .rate_x2 = 6, .scale = 0.08 },
    }, &prng);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    var m_ref = try Model.init(a, &ctx, bf16_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = false });
    defer m_ref.deinit();
    var m_spec = try Model.init(a, &ctx, bf16_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = true });
    defer m_spec.deinit();
    var drafter = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer drafter.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_spec, &drafter);
    defer dec.deinit();

    const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17, 19, 31, 64, 128, 3, 8, 15, 22, 33, 44, 55, 66 };

    var ref_greedy: [20]u32 = undefined;
    try collectTargetSampled(&m_ref, &prompt, .{ .temperature = 0.0 }, &ref_greedy);

    const sp_t02 = samp_mod.SamplingParams{ .temperature = 0.2, .top_p = 0.95, .top_k = 0, .min_p = 0.0, .seed = 101 };
    const sp_t08_a = samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .min_p = 0.0, .seed = 42 };
    const sp_t08_b = samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .min_p = 0.0, .seed = 99 };
    const sp_t10 = samp_mod.SamplingParams{ .temperature = 1.0, .top_p = 0.99, .top_k = 0, .min_p = 0.0, .seed = 12345 };

    var ref_t02: [20]u32 = undefined;
    var ref_t08_a: [20]u32 = undefined;
    var ref_t08_b: [20]u32 = undefined;
    var ref_t10: [20]u32 = undefined;
    try collectTargetSampled(&m_ref, &prompt, sp_t02, &ref_t02);
    try collectTargetSampled(&m_ref, &prompt, sp_t08_a, &ref_t08_a);
    try collectTargetSampled(&m_ref, &prompt, sp_t08_b, &ref_t08_b);
    try collectTargetSampled(&m_ref, &prompt, sp_t10, &ref_t10);

    // Negative controls: distinct seeds diverge from each other and from greedy (including T=0.2).
    try std.testing.expect(!std.mem.eql(u32, &ref_t08_a, &ref_t08_b));
    try std.testing.expect(!std.mem.eql(u32, &ref_greedy, &ref_t02));
    try std.testing.expect(!std.mem.eql(u32, &ref_greedy, &ref_t08_a));
    try std.testing.expect(!std.mem.eql(u32, &ref_greedy, &ref_t08_b));
    try std.testing.expect(!std.mem.eql(u32, &ref_greedy, &ref_t10));

    const Cases = [_]struct { sp: samp_mod.SamplingParams, ref: []const u32 }{
        .{ .sp = sp_t02, .ref = &ref_t02 },
        .{ .sp = sp_t08_a, .ref = &ref_t08_a },
        .{ .sp = sp_t08_b, .ref = &ref_t08_b },
        .{ .sp = sp_t10, .ref = &ref_t10 },
    };

    const modes = [_]dspark.DraftSampleMode{ .argmax, .crn };
    var t10_cbs_per_round: [2]f64 = .{ 0.0, 0.0 };
    for (modes, 0..) |mode, mi| {
        const base_opts = dspark.DsparkDecodeOpts{ .sample_mode = mode };
        base_opts.apply(&dec);
        for (Cases, 0..) |cs, ci| {
            var out: std.ArrayList(u32) = .empty;
            defer out.deinit(a);
            const cb_before = ctx.stats.command_buffers;
            const st = try dec.generate(&prompt, cs.ref.len, false, cs.sp, &out, a, null, null);
            const cb_delta = ctx.stats.command_buffers - cb_before;
            try std.testing.expectEqualSlices(u32, cs.ref, out.items);
            try std.testing.expect(st.rounds > 0 and st.spec_rounds > 0 and st.drafts_proposed > 0);
            const phase = dec.lastPhaseTimings();
            try std.testing.expect(phase.draft_ms > 0.0 and phase.verify_ms > 0.0 and phase.ingest_ms > 0.0);
            if (ci == Cases.len - 1) {
                t10_cbs_per_round[mi] = @as(f64, @floatFromInt(cb_delta)) / @as(f64, @floatFromInt(st.spec_rounds));
            }
        }

        // Confidence-head truncation and reduced draft_max_gamma preserve exact parity at T=0.2, 0.8, 1.0.
        const cfg_matrix = [_]dspark.DsparkDecodeOpts{
            .{ .conf_thresh = 0.35, .max_gamma = 8, .sample_mode = mode },
            .{ .conf_thresh = 0.99, .max_gamma = 8, .sample_mode = mode },
            .{ .conf_thresh = 0.0, .max_gamma = 4, .sample_mode = mode },
            .{ .conf_thresh = 0.35, .max_gamma = 4, .sample_mode = mode },
        };
        for (cfg_matrix) |opts| {
            opts.apply(&dec);
            for ([_]struct { sp: samp_mod.SamplingParams, ref: []const u32 }{
                .{ .sp = sp_t02, .ref = &ref_t02 },
                .{ .sp = sp_t08_a, .ref = &ref_t08_a },
                .{ .sp = sp_t10, .ref = &ref_t10 },
            }) |cs| {
                var out: std.ArrayList(u32) = .empty;
                defer out.deinit(a);
                const st = try dec.generate(&prompt, cs.ref.len, false, cs.sp, &out, a, null, null);
                try std.testing.expectEqualSlices(u32, cs.ref, out.items);
                try std.testing.expect(st.spec_rounds > 0 and st.drafts_proposed > 0);
                try std.testing.expect(st.drafts_proposed <= opts.max_gamma * st.spec_rounds);
                if (opts.conf_thresh >= 0.99) {
                    try std.testing.expectEqual(st.spec_rounds, st.drafts_proposed);
                }
            }
        }
    }
    // CRN dispatches 1+gamma proposal command buffers per spec round vs 1 for argmax.
    try std.testing.expect(t10_cbs_per_round[1] > t10_cbs_per_round[0] + 4.0);

    // Verify both argmax and crn maintain 100% sampled parity on TFQ5 target verify chains.
    var m_tfq5 = try Model.init(a, &ctx, tfq5_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer m_tfq5.deinit();
    try std.testing.expect(m_tfq5.w.layers[0].ergo.wqkv == .tfq5);
    var dec_tfq5 = try ErgoDsparkDecoder.init(a, &m_tfq5, &drafter);
    defer dec_tfq5.deinit();

    var ref_tfq5: [16]u32 = undefined;
    try collectTargetSampled(&m_tfq5, prompt[0..8], sp_t08_a, &ref_tfq5);
    for (modes) |mode| {
        dec_tfq5.draft_sample_mode = mode;
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        const st = try dec_tfq5.generate(prompt[0..8], ref_tfq5.len, false, sp_t08_a, &out, a, null, null);
        try std.testing.expectEqualSlices(u32, &ref_tfq5, out.items);
        try std.testing.expect(st.spec_rounds > 0 and st.drafts_proposed > 0);
    }

    // Mid-round EOS stop parity at T=0.8 across target-only, argmax, and crn.
    {
        const orig_eos = m_spec.c.eos_ids[0];
        const orig_cnt = m_spec.c.eos_count;
        defer {
            m_spec.c.eos_ids[0] = orig_eos;
            m_spec.c.eos_count = orig_cnt;
        }
        var eos_tok: u32 = ref_t08_a[1];
        for (ref_t08_a[2..]) |tok| {
            if (tok != ref_t08_a[0]) {
                eos_tok = tok;
                break;
            }
        }
        var want_len: usize = 0;
        while (want_len < ref_t08_a.len and ref_t08_a[want_len] != eos_tok) : (want_len += 1) {}
        try std.testing.expect(want_len >= 1 and want_len < ref_t08_a.len);
        m_spec.c.eos_ids[0] = eos_tok;
        m_spec.c.eos_count = 1;
        dec.draft_conf_thresh = 0.0;
        dec.draft_max_gamma = 8;
        for (modes) |mode| {
            dec.draft_sample_mode = mode;
            var out: std.ArrayList(u32) = .empty;
            defer out.deinit(a);
            _ = try dec.generate(&prompt, ref_t08_a.len, true, sp_t08_a, &out, a, null, null);
            try std.testing.expectEqualSlices(u32, ref_t08_a[0..want_len], out.items);
        }
    }

    // OOM unwind in CRN proposeSampled & out_ids.append leaves zero leaks and clean recovery.
    {
        dec.draft_sample_mode = .crn;
        dec.draft_conf_thresh = 0.0;
        dec.draft_max_gamma = 8;
        const orig_dr_a = drafter.a;
        var fail_dr = std.testing.FailingAllocator.init(a, .{ .fail_index = 2 });
        drafter.a = fail_dr.allocator();
        var oom_out: std.ArrayList(u32) = .empty;
        defer oom_out.deinit(a);
        const dr_err = dec.generate(&prompt, 12, false, sp_t08_a, &oom_out, a, null, null);
        drafter.a = orig_dr_a;
        try std.testing.expectError(error.OutOfMemory, dr_err);

        var fail_out = std.testing.FailingAllocator.init(a, .{ .fail_index = 1, .resize_fail_index = 0 });
        var oom_list: std.ArrayList(u32) = .empty;
        try oom_list.ensureTotalCapacityPrecise(fail_out.allocator(), 1);
        defer oom_list.deinit(fail_out.allocator());
        const out_err = dec.generate(&prompt, 12, false, sp_t08_a, &oom_list, fail_out.allocator(), null, null);
        try std.testing.expectError(error.OutOfMemory, out_err);

        var rec_out: std.ArrayList(u32) = .empty;
        defer rec_out.deinit(a);
        _ = try dec.generate(&prompt, ref_t08_a.len, false, sp_t08_a, &rec_out, a, null, null);
        try std.testing.expectEqualSlices(u32, &ref_t08_a, rec_out.items);
    }

    // End-to-end 3-arm T>0 parity on PR#2 TFQ5 routed MoE + TFQ5 shared experts target.
    {
        try tmp.dir.createDirPath(std.Options.debug_io, "target_moe");
        try tmp.dir.createDirPath(std.Options.debug_io, "draft_moe");
        const moe_dir = try std.fs.path.join(a, &.{ base_dir, "target_moe" });
        defer a.free(moe_dir);
        const moe_draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft_moe" });
        defer a.free(moe_draft_dir);

        try tfq5_shared.writeSyntheticMoeErgo(a, moe_dir, .tfq5_shared);
        try synth.writeSyntheticDsparkDraftCustom(a, moe_draft_dir, 64, 256, "[0, 1]", 2);

        var m_moe = try Model.init(a, &ctx, moe_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
        defer m_moe.deinit();
        try std.testing.expect(m_moe.w.layers[1].ergo.tfq5_moe != null);
        try std.testing.expect(m_moe.w.layers[1].ergo.shared_up == .tfq5);
        try std.testing.expect(m_moe.w.layers[1].ergo.shared_down == .tfq5);

        var dr_moe = try ErgoDsparkDrafter.init(a, &ctx, moe_draft_dir, 128);
        defer dr_moe.deinit();
        var dec_moe = try ErgoDsparkDecoder.init(a, &m_moe, &dr_moe);
        defer dec_moe.deinit();

        const moe_prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17 };
        var ref_moe_a: [16]u32 = undefined;
        var ref_moe_b: [16]u32 = undefined;
        var ref_moe_t1: [16]u32 = undefined;
        try collectTargetSampled(&m_moe, &moe_prompt, sp_t08_a, &ref_moe_a);
        try collectTargetSampled(&m_moe, &moe_prompt, sp_t08_b, &ref_moe_b);
        try collectTargetSampled(&m_moe, &moe_prompt, sp_t10, &ref_moe_t1);
        try std.testing.expect(!std.mem.eql(u32, &ref_moe_a, &ref_moe_b));

        for (modes) |mode| {
            dec_moe.draft_sample_mode = mode;
            for ([_]struct { sp: samp_mod.SamplingParams, ref: []const u32 }{
                .{ .sp = sp_t08_a, .ref = &ref_moe_a },
                .{ .sp = sp_t10, .ref = &ref_moe_t1 },
            }) |cs| {
                var out: std.ArrayList(u32) = .empty;
                defer out.deinit(a);
                const st = try dec_moe.generate(&moe_prompt, cs.ref.len, false, cs.sp, &out, a, null, null);
                try std.testing.expectEqualSlices(u32, cs.ref, out.items);
                try std.testing.expect(st.spec_rounds > 0 and st.drafts_proposed > 0);
            }
        }
    }
}

test "Metal GPU 3-arm parity: target-only, argmax, and crn match across T=0.2/0.8/1.0, conf-head, gamma, and TFQ5" {
    try runGpu3ArmParity(mtl.Context.init);
}
