//! Unit and Metal GPU parity tests for Ergo-dspark speculative decoding using synthetic weights only.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");
const pcache_mod = @import("prefix_cache.zig");
const ergo_mod = @import("ergo.zig");
const dspark = @import("ergo_dspark.zig");
const synth = @import("ergo_dspark_test_synth.zig");

const Model = model_mod.Model;
const DsparkConfig = dspark.DsparkConfig;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

test "sampler exact min_p == 0.0 with top_p == 0.99 matches FP64 softmax and Leviathan/Chen TVD" {
    const a = std.testing.allocator;
    const V = 4096;
    var logits: [V]f32 = undefined;
    logits[0] = 10.0;
    for (1..10) |i| logits[i] = 10.0 - @as(f32, @floatFromInt(i)) * 0.8;
    for (10..V) |i| logits[i] = -2.0;

    var ref_p: [V]f64 = undefined;
    var sum64: f64 = 0.0;
    for (0..V) |i| {
        ref_p[i] = @exp(@as(f64, logits[i] - 10.0));
        sum64 += ref_p[i];
    }
    for (0..V) |i| ref_p[i] /= sum64;

    var top10_mass: f64 = 0.0;
    for (0..10) |i| top10_mass += ref_p[i];
    try std.testing.expect(top10_mass < 0.99);

    var cum64: f64 = 0.0;
    var ref_nuc: usize = 0;
    for (0..V) |i| {
        cum64 += ref_p[i];
        ref_nuc += 1;
        if (cum64 >= 0.99) break;
    }
    try std.testing.expect(ref_nuc > 10);

    var dist = try samp_mod.SparseDist.buildF32(a, &logits, 0, 10.0, .{
        .temperature = 1.0,
        .top_p = 0.99,
        .top_k = 0,
        .min_p = 0.0,
    });
    defer dist.deinit(a);

    try std.testing.expectEqual(ref_nuc, dist.cands.items.len);
    for (0..10) |i| {
        const expected: f64 = ref_p[i] / cum64;
        try std.testing.expectApproxEqAbs(expected, dist.probOf(@intCast(i)), 1e-9);
    }

    const tvd = try samp_mod.verifyRejectionExactness(a);
    try std.testing.expect(tvd < 0.004);
}

test "DsparkConfig parses projector_type, target_layer_ids, causality, and rejects unknown projector" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "good");
    try tmp.dir.createDirPath(std.Options.debug_io, "bad");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const good_dir = try std.fs.path.join(a, &.{ base_dir, "good" });
    defer a.free(good_dir);
    const bad_dir = try std.fs.path.join(a, &.{ base_dir, "bad" });
    defer a.free(bad_dir);

    try synth.writeSyntheticDsparkDraft(a, good_dir, 32768);
    const cfg = try DsparkConfig.load(a, good_dir);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_layers);
    try std.testing.expectEqual(@as(u32, 32768), cfg.sliding_window);
    try std.testing.expectEqual(@as(u32, 8), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 32), cfg.markov_rank);
    try std.testing.expect(cfg.is_causal);
    try std.testing.expectEqual(@as(usize, 5), cfg.num_taps);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 3, 5, 7 }, cfg.target_layer_ids[0..5]);
    try std.testing.expect(DsparkConfig.isDsparkDraftDir(a, good_dir));

    const bad_cfg =
        \\{"architectures":["DSparkDraftModel"],"num_hidden_layers":2,"dflash_config":{"projector_type":"unsupported_proj"}}
    ;
    const bad_path = try std.fs.path.join(a, &.{ bad_dir, "config.json" });
    defer a.free(bad_path);
    {
        const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, bad_path, .{});
        defer f.close(std.Options.debug_io);
        try f.writeStreamingAll(std.Options.debug_io, bad_cfg);
    }
    try std.testing.expectError(error.UnsupportedDsparkProjector, DsparkConfig.load(a, bad_dir));
}

test "Ergo post-FFN taps, verifyChain rollback, non-contiguous ring commitKeep, and Ergo-dspark parity" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(32) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const target_dir = try std.fs.path.join(a, &.{ base_dir, "target" });
    defer a.free(target_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);

    try synth.writeSyntheticErgoTarget(a, target_dir);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    try std.testing.expect(DsparkConfig.isDsparkDraftDir(a, draft_dir));
    try std.testing.expect(!DsparkConfig.isDsparkDraftDir(a, target_dir));

    var m_ref = try Model.init(a, &ctx, target_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = true, .ergo_tap_layers = .{ 0, 1, 3, 5, 7 } });
    defer m_ref.deinit();
    var m_spec = try Model.init(a, &ctx, target_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = true, .ergo_tap_layers = .{ 0, 1, 3, 5, 7 } });
    defer m_spec.deinit();

    // Prompt length 24 exceeds local_attention_window (16), exercising local ring wraparound.
    const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17, 19, 31, 64, 128, 3, 8, 15, 22, 33, 44, 55, 66, 77, 88, 91, 102 };

    // Verify post-FFN tap capture: tap 4 (after layer 7) equals final residual and differs from tap 0.
    const ref_first = try m_ref.prefill(&prompt, 64);
    const tap0_row0 = m_ref.tapRowBf16(0, 0);
    const tap4_row0 = m_ref.tapRowBf16(4, 0);
    const res_last = m_ref.ergo_res_buf.slice(f32, prompt.len * 256);
    var max_tap4_diff: f32 = 0.0;
    for (0..256) |i| {
        const d = @abs(ergo_mod.bf16ToF32(tap4_row0[i]) - ergo_mod.roundBf16(res_last[i]));
        if (d > max_tap4_diff) max_tap4_diff = d;
    }
    try std.testing.expectEqual(@as(f32, 0.0), max_tap4_diff);
    var diff_04: f32 = 0.0;
    for (0..256) |i| diff_04 += @abs(ergo_mod.bf16ToF32(tap0_row0[i]) - ergo_mod.bf16ToF32(tap4_row0[i]));
    try std.testing.expect(diff_04 > 1.0);

    // Collect 24 step-by-step greedy reference tokens and full BF16 logits across ring wraparound.
    const vocab = m_ref.c.vocab_size;
    var ref_gen: [24]u32 = undefined;
    const ref_logits = try a.alloc(u16, (ref_gen.len - 1) * vocab);
    defer a.free(ref_logits);
    ref_gen[0] = ref_first;
    for (1..ref_gen.len) |i| {
        ref_gen[i] = try m_ref.step(ref_gen[i - 1]);
        @memcpy(ref_logits[(i - 1) * vocab ..][0..vocab], m_ref.logits_buf.slice(u16, vocab));
    }

    // Verify verifyChain(9) + partial rollback matches step-by-step reference bit-for-bit on all logits.
    const spec_first = try m_spec.prefill(&prompt, 64);
    try std.testing.expectEqual(ref_first, spec_first);
    const keep_pattern = [_]usize{ 1, 3, 9, 2, 4, 5 };
    var cur_idx: usize = 0;
    for (keep_pattern) |want_keep| {
        if (cur_idx >= ref_gen.len) break;
        const step_keep = @min(want_keep, ref_gen.len - cur_idx);
        var chain: [9]u32 = undefined;
        for (0..9) |r| {
            if (r < step_keep and cur_idx + r < ref_gen.len) {
                chain[r] = ref_gen[cur_idx + r];
            } else {
                chain[r] = @intCast((300 + cur_idx + r * 17) % 500);
            }
        }
        const picks = try m_spec.verifyChain(&chain);
        const all_spec_logits = m_spec.logits_buf.slice(u16, 9 * vocab);
        for (0..step_keep) |r| {
            if (cur_idx + r + 1 < ref_gen.len) {
                try std.testing.expectEqual(ref_gen[cur_idx + r + 1], picks[r]);
                try std.testing.expectEqualSlices(u16, ref_logits[(cur_idx + r) * vocab ..][0..vocab], all_spec_logits[r * vocab ..][0..vocab]);
            }
        }
        var kept: [9]u32 = undefined;
        for (0..step_keep) |r| kept[r] = @intCast(r);
        try m_spec.commitKeep(kept[0..step_keep]);
        cur_idx += step_keep;
    }

    // Verify non-contiguous commitKeep compacts both global KV layers and local ring KV layers.
    {
        m_spec.reset();
        _ = try m_spec.prefill(&prompt, 64);
        const base_pos = m_spec.pos;
        const tree_toks = [_]u32{ 10, 99, 20, 88, 30 };
        _ = try m_spec.verifyChain(&tree_toks);

        const kv_w = m_spec.c.kvProjOut();
        const ring_sz = m_spec.ergo_local_ring_size;
        const g1_ptr: [*]const u16 = @ptrCast(@alignCast(m_spec.k_cache_buf.ptr + m_spec.kv_layer_stride));
        const l5_ptr: [*]const u16 = @ptrCast(@alignCast(m_spec.ergo_local_k_buf.ptr + 5 * m_spec.ergo_local_kv_stride));
        var want_g1: [3][256]u16 = undefined;
        var want_l5: [3][256]u16 = undefined;
        const pick_rows = [_]u32{ 0, 2, 4 };
        for (pick_rows, 0..) |r, idx| {
            const gslot = base_pos + r;
            const lslot = (base_pos + r) % ring_sz;
            @memcpy(want_g1[idx][0..kv_w], g1_ptr[gslot * kv_w ..][0..kv_w]);
            @memcpy(want_l5[idx][0..kv_w], l5_ptr[lslot * kv_w ..][0..kv_w]);
        }

        try m_spec.commitKeep(&pick_rows);
        try std.testing.expectEqual(base_pos + 3, m_spec.pos);
        for (0..3) |idx| {
            const gslot = base_pos + @as(u32, @intCast(idx));
            const lslot = (base_pos + @as(u32, @intCast(idx))) % ring_sz;
            try std.testing.expectEqualSlices(u16, want_g1[idx][0..kv_w], g1_ptr[gslot * kv_w ..][0..kv_w]);
            try std.testing.expectEqualSlices(u16, want_l5[idx][0..kv_w], l5_ptr[lslot * kv_w ..][0..kv_w]);
        }
    }

    // Verify TargetTapsDisabled negative control when target was initialized without capture_taps.
    var drafter = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer drafter.deinit();
    {
        var m_notap = try Model.init(a, &ctx, target_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = false });
        defer m_notap.deinit();
        try std.testing.expectError(error.TargetTapsDisabled, ErgoDsparkDecoder.init(a, &m_notap, &drafter));
    }

    // End-to-end ErgoDsparkDecoder greedy parity, sampled T=1.0, and confidence-head adaptive gamma.
    var dec = try ErgoDsparkDecoder.init(a, &m_spec, &drafter);
    defer dec.deinit();

    var spec_out: std.ArrayList(u32) = .empty;
    defer spec_out.deinit(a);
    const stats = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &spec_out, a, null, null);
    try std.testing.expectEqual(ref_gen.len, spec_out.items.len);
    for (ref_gen, spec_out.items) |want, got| try std.testing.expectEqual(want, got);
    try std.testing.expect(stats.spec_rounds > 0);

    var samp_out: std.ArrayList(u32) = .empty;
    defer samp_out.deinit(a);
    const s_stats = try dec.generate(&prompt, 16, false, .{
        .temperature = 1.0,
        .top_p = 0.99,
        .top_k = 0,
        .min_p = 0.0,
        .seed = 12345,
    }, &samp_out, a, null, null);
    try std.testing.expectEqual(@as(usize, 16), samp_out.items.len);
    try std.testing.expect(s_stats.spec_rounds > 0);
    for (samp_out.items) |tid| try std.testing.expect(tid < 512);

    // Adaptive confidence-head truncation and draft_max_gamma cap maintain exact greedy parity.
    {
        dec.draft_max_gamma = 4;
        dec.draft_conf_thresh = 0.0;
        var g4_out: std.ArrayList(u32) = .empty;
        defer g4_out.deinit(a);
        const g4_st = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &g4_out, a, null, null);
        try std.testing.expectEqual(ref_gen.len, g4_out.items.len);
        for (ref_gen, g4_out.items) |want, got| try std.testing.expectEqual(want, got);
        try std.testing.expect(g4_st.drafts_proposed <= 4 * g4_st.spec_rounds);

        dec.draft_max_gamma = 8;
        dec.draft_conf_thresh = 0.99;
        var c99_out: std.ArrayList(u32) = .empty;
        defer c99_out.deinit(a);
        const c99_st = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &c99_out, a, null, null);
        try std.testing.expectEqual(ref_gen.len, c99_out.items.len);
        for (ref_gen, c99_out.items) |want, got| try std.testing.expectEqual(want, got);
        try std.testing.expectEqual(c99_st.spec_rounds, c99_st.drafts_proposed);

        dec.draft_conf_thresh = 0.35;
        var c35_out: std.ArrayList(u32) = .empty;
        defer c35_out.deinit(a);
        _ = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &c35_out, a, null, null);
        try std.testing.expectEqual(ref_gen.len, c35_out.items.len);
        for (ref_gen, c35_out.items) |want, got| try std.testing.expectEqual(want, got);

        var c35s_out: std.ArrayList(u32) = .empty;
        defer c35s_out.deinit(a);
        const c35s_st = try dec.generate(&prompt, 16, false, .{
            .temperature = 1.0,
            .top_p = 0.99,
            .min_p = 0.0,
            .seed = 4242,
        }, &c35s_out, a, null, null);
        try std.testing.expectEqual(@as(usize, 16), c35s_out.items.len);
        try std.testing.expect(c35s_st.spec_rounds > 0);
        dec.draft_conf_thresh = 0.0;
    }

    // HybridPrefixCache target-only + initWithDraft resume parity across draft ring wraparound.
    {
        var pc_dr = try pcache_mod.HybridPrefixCache.initWithDraft(a, &m_spec, &drafter, 2, 0);
        defer pc_dr.deinit();

        const pr1 = try pc_dr.prefillCached(&prompt, 64, false);
        try std.testing.expectEqual(@as(usize, 0), pr1.cached_tokens);
        try std.testing.expectEqual(@as(u32, 24), m_spec.pos);
        try std.testing.expectEqual(@as(u32, 24), drafter.ctx_len);

        var t1_out: std.ArrayList(u32) = .empty;
        defer t1_out.deinit(a);
        _ = try dec.generateFromPrefilled(pr1.next_tok, true, 48, false, .{ .temperature = 0.0 }, &t1_out, a, null, null, null);
        try std.testing.expectEqual(@as(usize, 48), t1_out.items.len);
        try std.testing.expectEqual(m_spec.pos, drafter.ctx_len);
        try std.testing.expect(m_spec.pos > drafter.ring_size);
        for (ref_gen, t1_out.items[0..ref_gen.len]) |want, got| try std.testing.expectEqual(want, got);
        const t1_comm = @min(dec.last_committed_gen, t1_out.items.len);
        try pc_dr.commitGenerated(t1_out.items[0..t1_comm], dec.last_committed_next_tok);

        const pr_rep = try pc_dr.prefillCached(&prompt, 64, false);
        try std.testing.expectEqual(@as(usize, 24), pr_rep.cached_tokens);
        try std.testing.expectEqual(@as(usize, 0), pr_rep.prefilled_tokens);
        try std.testing.expectEqual(@as(u32, 24), drafter.ctx_len);

        var rep_out: std.ArrayList(u32) = .empty;
        defer rep_out.deinit(a);
        _ = try dec.generateFromPrefilled(pr_rep.next_tok, true, ref_gen.len, false, .{ .temperature = 0.0 }, &rep_out, a, null, null, null);
        try std.testing.expectEqual(ref_gen.len, rep_out.items.len);
        for (ref_gen, rep_out.items) |want, got| try std.testing.expectEqual(want, got);

        var prompt2: [28]u32 = undefined;
        @memcpy(prompt2[0..24], &prompt);
        prompt2[24] = 201;
        prompt2[25] = 202;
        prompt2[26] = 203;
        prompt2[27] = 204;

        m_ref.reset();
        var ref_p2: [20]u32 = undefined;
        ref_p2[0] = try m_ref.prefill(&prompt2, 64);
        for (1..ref_p2.len) |k| ref_p2[k] = try m_ref.step(ref_p2[k - 1]);

        const pr_sib = try pc_dr.prefillCached(&prompt2, 64, false);
        try std.testing.expectEqual(@as(usize, 24), pr_sib.cached_tokens);
        try std.testing.expectEqual(@as(usize, 4), pr_sib.prefilled_tokens);
        try std.testing.expectEqual(m_spec.pos, drafter.ctx_len);

        var sib_out: std.ArrayList(u32) = .empty;
        defer sib_out.deinit(a);
        _ = try dec.generateFromPrefilled(pr_sib.next_tok, true, ref_p2.len, false, .{ .temperature = 0.0 }, &sib_out, a, null, null, null);
        try std.testing.expectEqual(ref_p2.len, sib_out.items.len);
        for (ref_p2, sib_out.items) |want, got| try std.testing.expectEqual(want, got);

        const pr_samp = try pc_dr.prefillCached(&prompt2, 64, true);
        try std.testing.expectEqual(@as(usize, 24), pr_samp.cached_tokens);
        try std.testing.expectEqual(@as(usize, 4), pr_samp.prefilled_tokens);
        var cs_out: std.ArrayList(u32) = .empty;
        defer cs_out.deinit(a);
        _ = try dec.generateFromPrefilled(pr_samp.next_tok, true, 16, false, .{
            .temperature = 1.0,
            .top_p = 0.99,
            .min_p = 0.0,
            .seed = 999,
        }, &cs_out, a, null, null, null);
        try std.testing.expectEqual(@as(usize, 16), cs_out.items.len);
        try std.testing.expectEqual(m_spec.pos, drafter.ctx_len);
    }
}

test "Ergo-dspark ring-wrap write-race safety when ring_size < max_ctx_batch" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(32) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft64");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const target_dir = try std.fs.path.join(a, &.{ base_dir, "target" });
    defer a.free(target_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft64" });
    defer a.free(draft_dir);

    try synth.writeSyntheticErgoTarget(a, target_dir);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    const n_toks: usize = 256;
    var prompt: [n_toks]u32 = undefined;
    for (&prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 42) % 500);

    var m_single = try Model.init(a, &ctx, target_dir, .{ .max_rows = 256, .max_context = 512, .capture_taps = true, .ergo_tap_layers = .{ 0, 1, 3, 5, 7 } });
    defer m_single.deinit();
    var dr_chunked = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 512);
    defer dr_chunked.deinit();
    var dr_single = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 512);
    defer dr_single.deinit();
    try std.testing.expectEqual(@as(u32, 64), dr_single.ring_size);

    // Populate taps_buf with 256 distinct rows, then compare single 256-row ingest vs four 64-row ingests.
    _ = try m_single.forwardCommitChunk(&prompt, true, false);
    var rows_all: [n_toks]u32 = undefined;
    for (0..n_toks) |i| rows_all[i] = @intCast(i);

    for (0..4) |c| {
        const off = c * 64;
        try dr_chunked.ingestFromModel(&m_single, rows_all[off..][0..64], @intCast(off));
    }
    try dr_single.ingestFromModel(&m_single, &rows_all, 0);

    const kv_sz = dr_single.cfg.kvSize();
    const n_elems = @as(usize, dr_single.ring_size) * kv_sz;
    for (0..dr_single.cfg.num_layers) |li| {
        const ka = dr_chunked.layers[li].k_ctx.slice(u16, n_elems);
        const kb = dr_single.layers[li].k_ctx.slice(u16, n_elems);
        const va = dr_chunked.layers[li].v_ctx.slice(u16, n_elems);
        const vb = dr_single.layers[li].v_ctx.slice(u16, n_elems);
        try std.testing.expectEqualSlices(u16, ka, kb);
        try std.testing.expectEqualSlices(u16, va, vb);
    }

    // Also verify ingestPackedTaps across ring wraparound matches 64-row chunked ingest.
    const tap_w: usize = dr_single.cfg.tapWidth();
    const packed_buf = try ctx.allocBuffer(n_toks * tap_w * 2);
    defer ctx.freeBuffer(packed_buf);
    const packed_u16 = packed_buf.slice(u16, n_toks * tap_w);
    for (0..n_toks) |r| {
        for (0..5) |ti| {
            const src = m_single.tapRowBf16(ti, r);
            @memcpy(packed_u16[r * tap_w + ti * 256 ..][0..256], src);
        }
    }
    ctx.commitResidency();

    dr_single.reset();
    try dr_single.ingestPackedTaps(packed_buf.view(0), n_toks, 0);
    for (0..dr_single.cfg.num_layers) |li| {
        const ka = dr_chunked.layers[li].k_ctx.slice(u16, n_elems);
        const kb = dr_single.layers[li].k_ctx.slice(u16, n_elems);
        const va = dr_chunked.layers[li].v_ctx.slice(u16, n_elems);
        const vb = dr_single.layers[li].v_ctx.slice(u16, n_elems);
        try std.testing.expectEqualSlices(u16, ka, kb);
        try std.testing.expectEqualSlices(u16, va, vb);
    }
}

test {
    _ = @import("ergo_dspark_qa_test.zig");
    _ = @import("ergo_dspark_qa_r2_test.zig");
    _ = @import("ergo_dspark_server_test.zig");
    _ = @import("ergo_dspark_receipt_test.zig");
    _ = @import("ergo_dspark_sample_mode_test.zig");
    _ = @import("ergo_dspark_guided_test.zig");
    _ = @import("ergo_dspark_qk4_test.zig");
}
