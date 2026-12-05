//! Unit and Metal GPU parity tests for opt-in 4-bit qk4_g64 Ergo-dspark drafter mode.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const pcache_mod = @import("prefix_cache.zig");
const ergo_mod = @import("ergo.zig");
const dspark = @import("ergo_dspark.zig");
const synth = @import("ergo_dspark_test_synth.zig");

const Model = model_mod.Model;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

fn cosBf16(a: []const u16, b: []const u16) f64 {
    var dot_ab: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |ua, ub| {
        const va: f64 = ergo_mod.bf16ToF32(ua);
        const vb: f64 = ergo_mod.bf16ToF32(ub);
        dot_ab += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot_ab / @sqrt(na * nb);
}

test "parseDraftQuant accepts bf16, qk4, qk4_g64 and rejects invalid values" {
    try std.testing.expectEqual(dspark.DraftQuant.bf16, try dspark.parseDraftQuant("bf16"));
    try std.testing.expectEqual(dspark.DraftQuant.qk4, try dspark.parseDraftQuant("qk4"));
    try std.testing.expectEqual(dspark.DraftQuant.qk4, try dspark.parseDraftQuant("qk4_g64"));
    for ([_][]const u8{ "", "int4", "fp8", "bf16_opt", "QK4" }) |bad| {
        try std.testing.expectError(error.InvalidDraftQuant, dspark.parseDraftQuant(bad));
    }
}

test "Ergo-dspark qk4 mode shrinks weights, matches BF16 logits closely, and stays 100% lossless on target" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return;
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

    var target = try Model.init(a, &ctx, target_dir, .{ .max_context = 128, .capture_taps = true });
    defer target.deinit();

    var dr_bf16 = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
    defer dr_bf16.deinit();
    var dr_qk4 = try ErgoDsparkDrafter.initWithOptions(a, &ctx, draft_dir, 128, .{ .quant = .qk4 });
    defer dr_qk4.deinit();

    // Verify default BF16 keeps qk4 resources null, while qk4 packs all linear weights with major RAM savings.
    try std.testing.expectEqual(dspark.DraftQuant.bf16, dr_bf16.quant);
    try std.testing.expect(dr_bf16.qk_pipes == null);
    try std.testing.expect(dr_bf16.qk_sums_buf == null);
    try std.testing.expect(dr_bf16.fc == .bf16);

    try std.testing.expectEqual(dspark.DraftQuant.qk4, dr_qk4.quant);
    try std.testing.expect(dr_qk4.qk_pipes != null);
    try std.testing.expect(dr_qk4.qk_sums_buf != null);
    try std.testing.expect(dr_qk4.fc == .qk4);
    for (0..dr_qk4.cfg.num_layers) |li| {
        try std.testing.expect(dr_qk4.layers[li].qkv_proj == .qk4);
        try std.testing.expect(dr_qk4.layers[li].kv_proj == .qk4);
        try std.testing.expect(dr_qk4.layers[li].o_proj == .qk4);
        try std.testing.expect(dr_qk4.layers[li].gate_up == .qk4);
        try std.testing.expect(dr_qk4.layers[li].down_proj == .qk4);
    }
    try std.testing.expect(dr_qk4.total_weight_bytes * 2 < dr_bf16.total_weight_bytes);

    // 1. Compare base_logits_buf after multi-row (>16) context ingest so both qmm_simd_8 and qmm_simd_16 run.
    var prompt_24: [24]u32 = undefined;
    for (0..24) |i| prompt_24[i] = @intCast((i * 19 + 5) % 500);
    var row_idx: [24]u32 = undefined;
    for (0..24) |i| row_idx[i] = @intCast(i);

    target.ergo_tap_layers = @splat(std.math.maxInt(usize));
    for (0..dr_bf16.cfg.num_taps) |ti| target.ergo_tap_layers[ti] = dr_bf16.cfg.target_layer_ids[ti];
    target.reset();
    const anchor = try target.forwardCommitChunk(&prompt_24, true, false);
    const shared = try dspark.SharedTargetRefs.fromModel(&target);

    try dr_bf16.ingestFromModel(&target, &row_idx, 0);
    try dr_qk4.ingestFromModel(&target, &row_idx, 0);
    // Single-projection fc and ctx KV ring (rows=24 exercises qmm_simd_16 + multi-chunk first_row) must be >0.995.
    const proj_elems = 24 * @as(usize, dr_bf16.cfg.hidden_size);
    try std.testing.expect(cosBf16(dr_bf16.ctx_proj_buf.slice(u16, proj_elems), dr_qk4.ctx_proj_buf.slice(u16, proj_elems)) > 0.997);
    const kv_elems = 24 * @as(usize, dr_bf16.cfg.kvSize());
    try std.testing.expect(cosBf16(dr_bf16.layers[0].k_ctx.slice(u16, kv_elems), dr_qk4.layers[0].k_ctx.slice(u16, kv_elems)) > 0.995);

    _ = try dr_bf16.proposeGreedy(shared, anchor, 8, 24, true);
    _ = try dr_qk4.proposeGreedy(shared, anchor, 8, 24, true);

    const n_logits = 8 * @as(usize, dr_bf16.cfg.vocab_size);
    const cos = cosBf16(dr_bf16.base_logits_buf.slice(u16, n_logits), dr_qk4.base_logits_buf.slice(u16, n_logits));
    try std.testing.expect(cos > 0.985);

    // 2. Plain greedy reference vs qk4 speculative decode must be 100% bit-exact.
    target.reset();
    var ref_ids: std.ArrayList(u32) = .empty;
    defer ref_ids.deinit(a);
    var tok = try target.prefill(&prompt_24, 64);
    try ref_ids.append(a, tok);
    for (1..16) |_| {
        tok = try target.step(tok);
        try ref_ids.append(a, tok);
    }

    var dec = try ErgoDsparkDecoder.init(a, &target, &dr_qk4);
    defer dec.deinit();
    var qk4_ids: std.ArrayList(u32) = .empty;
    defer qk4_ids.deinit(a);
    const stats = try dec.generate(&prompt_24, 16, false, .{ .temperature = 0.0 }, &qk4_ids, a, null, null);
    try std.testing.expectEqual(@as(usize, 16), stats.tokens_generated);
    try std.testing.expectEqualSlices(u32, ref_ids.items, qk4_ids.items);

    // 3. Sampled T>0 Leviathan/Chen decoding with qk4 drafter completes cleanly with valid vocab IDs.
    var samp_ids: std.ArrayList(u32) = .empty;
    defer samp_ids.deinit(a);
    _ = try dec.generate(&prompt_24, 12, false, .{ .temperature = 1.0, .top_p = 0.99, .min_p = 0.0, .seed = 7 }, &samp_ids, a, null, null);
    try std.testing.expectEqual(@as(usize, 12), samp_ids.items.len);
    for (samp_ids.items) |tid| try std.testing.expect(tid < target.c.vocab_size);

    // 4. Multi-turn HybridPrefixCache checkpoint/restore with qk4 drafter preserves exact greedy continuation.
    var pc = try pcache_mod.HybridPrefixCache.initWithDraft(a, &target, &dr_qk4, 2, 0);
    defer pc.deinit();
    const pr1 = try pc.prefillCached(prompt_24[0..16], 64, false);
    var turn1: std.ArrayList(u32) = .empty;
    defer turn1.deinit(a);
    _ = try dec.generateFromPrefilled(pr1.next_tok, true, 6, false, .{ .temperature = 0.0 }, &turn1, a, null, null, null);
    if (dec.last_committed_gen > 0) try pc.commitGenerated(turn1.items[0..dec.last_committed_gen], dec.last_committed_next_tok);

    const ext_len = 16 + dec.last_committed_gen;
    const ext_prompt = try a.alloc(u32, ext_len);
    defer a.free(ext_prompt);
    @memcpy(ext_prompt[0..16], prompt_24[0..16]);
    @memcpy(ext_prompt[16..], turn1.items[0..dec.last_committed_gen]);

    const pr2 = try pc.prefillCached(ext_prompt, 64, false);
    try std.testing.expectEqual(ext_len, pr2.cached_tokens);
    var cached_out: std.ArrayList(u32) = .empty;
    defer cached_out.deinit(a);
    _ = try dec.generateFromPrefilled(pr2.next_tok, true, 6, false, .{ .temperature = 0.0 }, &cached_out, a, null, null, null);

    var cold_out: std.ArrayList(u32) = .empty;
    defer cold_out.deinit(a);
    _ = try dec.generate(ext_prompt, 6, false, .{ .temperature = 0.0 }, &cold_out, a, null, null);
    try std.testing.expectEqualSlices(u32, cold_out.items, cached_out.items);
}

test "Ergo-dspark qk4 rejects non-64-aligned hidden_size cleanly without leaks" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(32) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "bad_qk4");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const bad_dir = try std.fs.path.join(a, &.{ base_dir, "bad_qk4" });
    defer a.free(bad_dir);

    const bad_cfg =
        \\{"architectures":["DSparkDraftModel"],"hidden_size":96,"intermediate_size":128,
        \\"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,
        \\"vocab_size":256,"markov_rank":16,"block_size":8,"dflash_config":{"target_layer_ids":[0]}}
    ;
    const cfg_path = try std.fs.path.join(a, &.{ bad_dir, "config.json" });
    defer a.free(cfg_path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, cfg_path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, bad_cfg);

    try std.testing.expectError(
        error.UnsupportedDsparkQk4Shape,
        ErgoDsparkDrafter.initWithOptions(a, &ctx, bad_dir, 64, .{ .quant = .qk4 }),
    );
}
