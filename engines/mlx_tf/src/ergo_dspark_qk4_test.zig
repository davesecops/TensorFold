//! Unit and Metal GPU parity tests for opt-in 4-bit qk4_g64 Ergo-dspark drafter mode.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const pcache_mod = @import("prefix_cache.zig");
const ergo_mod = @import("ergo.zig");
const dspark = @import("ergo_dspark.zig");
const qk4_mod = @import("ergo_dspark_qk4.zig");
const st = @import("safetensors.zig");
const main_draft_check = @import("main_draft_check.zig");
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

fn writeDraftConfig(a: std.mem.Allocator, dir_path: []const u8, body: []const u8) !void {
    const cfg_path = try std.fs.path.join(a, &.{ dir_path, "config.json" });
    defer a.free(cfg_path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, cfg_path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, body);
}

test "parseDraftQuant and DsparkDecodeOpts CLI parsing accept bf16/qk4 and reject bad values" {
    try std.testing.expectEqual(dspark.DraftQuant.bf16, try dspark.parseDraftQuant("bf16"));
    try std.testing.expectEqual(dspark.DraftQuant.qk4, try dspark.parseDraftQuant("qk4"));
    try std.testing.expectEqual(dspark.DraftQuant.qk4, try dspark.parseDraftQuant("qk4_g64"));
    for ([_][]const u8{ "", "int4", "fp8", "bf16_opt", "QK4" }) |bad| {
        try std.testing.expectError(error.InvalidDraftQuant, dspark.parseDraftQuant(bad));
    }

    var opts = dspark.DsparkDecodeOpts{};
    try std.testing.expectEqual(@as(?dspark.DraftQuant, null), opts.quant);
    try std.testing.expectEqual(dspark.DraftQuant.bf16, opts.resolvedQuant());

    const args1 = [_][:0]const u8{ "--draft-quant", "qk4" };
    var idx1: usize = 0;
    try std.testing.expectEqual(main_draft_check.CliArgResult.matched, main_draft_check.consumeDsparkCliArg(&opts, &args1, &idx1));
    try std.testing.expectEqual(@as(usize, 1), idx1);
    try std.testing.expectEqual(@as(?dspark.DraftQuant, .qk4), opts.quant);
    try std.testing.expectEqual(dspark.DraftQuant.qk4, opts.resolvedQuant());

    const args2 = [_][:0]const u8{"--draft-quant=bf16"};
    var idx2: usize = 0;
    try std.testing.expectEqual(main_draft_check.CliArgResult.matched, main_draft_check.consumeDsparkCliArg(&opts, &args2, &idx2));
    try std.testing.expectEqual(@as(?dspark.DraftQuant, .bf16), opts.quant);
    try std.testing.expectEqual(dspark.DraftQuant.bf16, opts.resolvedQuant());

    const args3 = [_][:0]const u8{"--draft-quant=qk4_g64"};
    var idx3: usize = 0;
    try std.testing.expectEqual(main_draft_check.CliArgResult.matched, main_draft_check.consumeDsparkCliArg(&opts, &args3, &idx3));
    try std.testing.expectEqual(@as(?dspark.DraftQuant, .qk4), opts.quant);

    const missing = [_][:0]const u8{"--draft-quant"};
    var idx_m: usize = 0;
    try std.testing.expectError(error.MissingDraftQuant, opts.consumeArg(&missing, &idx_m));

    const bad_val = [_][:0]const u8{"--draft-quant=int4"};
    var idx_b: usize = 0;
    try std.testing.expectError(error.InvalidDraftQuant, opts.consumeArg(&bad_val, &idx_b));
}

test "explicit --draft-quant is rejected on non-Ergo-dspark backends while omission stays allowed" {
    const B = main_draft_check.SelectedBackend;
    const non_dspark = [_]B{ .target_only, .dflash, .cross_draft, .vision };

    // Omission is allowed on every backend.
    const omitted = dspark.DsparkDecodeOpts{};
    try main_draft_check.validateDraftQuantForBackend(omitted, .ergo_dspark);
    for (non_dspark) |b| try main_draft_check.validateDraftQuantForBackend(omitted, b);

    // Explicit bf16, qk4, and qk4_g64 (both CLI spellings) are allowed only on Ergo-dspark.
    const arg_cases = [_][]const [:0]const u8{
        &.{ "--draft-quant", "bf16" },
        &.{"--draft-quant=bf16"},
        &.{ "--draft-quant", "qk4" },
        &.{"--draft-quant=qk4"},
        &.{ "--draft-quant", "qk4_g64" },
        &.{"--draft-quant=qk4_g64"},
    };
    for (arg_cases) |argv| {
        var opts = dspark.DsparkDecodeOpts{};
        var idx: usize = 0;
        try std.testing.expect(try opts.consumeArg(argv, &idx));
        try main_draft_check.validateDraftQuantForBackend(opts, .ergo_dspark);
        for (non_dspark) |b| {
            try std.testing.expectError(error.UnsupportedDraftQuantBackend, main_draft_check.validateDraftQuantForBackend(opts, b));
        }
    }

    // Verify backend selection precedence for generate, serve, and bench.
    try std.testing.expectEqual(B.vision, main_draft_check.selectGenerateBackend(true, true, true, true, true));
    try std.testing.expectEqual(B.cross_draft, main_draft_check.selectGenerateBackend(false, true, true, true, true));
    try std.testing.expectEqual(B.ergo_dspark, main_draft_check.selectGenerateBackend(false, false, true, true, false));
    try std.testing.expectEqual(B.dflash, main_draft_check.selectGenerateBackend(false, false, true, false, true));
    try std.testing.expectEqual(B.target_only, main_draft_check.selectGenerateBackend(false, false, true, false, false));
    try std.testing.expectEqual(B.target_only, main_draft_check.selectGenerateBackend(false, false, false, false, true));

    try std.testing.expectEqual(B.ergo_dspark, main_draft_check.selectServeBackend(true, true, true));
    try std.testing.expectEqual(B.dflash, main_draft_check.selectServeBackend(true, true, false));
    try std.testing.expectEqual(B.cross_draft, main_draft_check.selectServeBackend(false, true, false));
    try std.testing.expectEqual(B.target_only, main_draft_check.selectServeBackend(false, false, false));

    try std.testing.expectEqual(B.ergo_dspark, main_draft_check.selectBenchBackend(true, true));
    try std.testing.expectEqual(B.target_only, main_draft_check.selectBenchBackend(true, false));
    try std.testing.expectEqual(B.target_only, main_draft_check.selectBenchBackend(false, false));

    // Verify on-disk backend detection distinguishes Ergo/DSpark from non-DSpark configs.
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "llama");
    try tmp.dir.createDirPath(std.Options.debug_io, "dflash");
    try tmp.dir.createDirPath(std.Options.debug_io, "dspark");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const llama_dir = try std.fs.path.join(a, &.{ base_dir, "llama" });
    defer a.free(llama_dir);
    const dflash_dir = try std.fs.path.join(a, &.{ base_dir, "dflash" });
    defer a.free(dflash_dir);
    const dspark_dir = try std.fs.path.join(a, &.{ base_dir, "dspark" });
    defer a.free(dspark_dir);

    try writeDraftConfig(a, llama_dir, "{\"model_type\":\"llama\",\"hidden_size\":256,\"intermediate_size\":512,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,\"vocab_size\":256}");
    try writeDraftConfig(a, dflash_dir, "{\"architectures\":[\"DFlashDraftModel\"]}");
    try writeDraftConfig(a, dspark_dir, "{\"architectures\":[\"DSparkDraftModel\"]}");

    try std.testing.expect(!try main_draft_check.isErgoDsparkTarget(a, llama_dir, null));
    try std.testing.expect(!try main_draft_check.isErgoDsparkTarget(a, llama_dir, dflash_dir));
    try std.testing.expect(try main_draft_check.isErgoDsparkTarget(a, llama_dir, dspark_dir));
}

test "Ergo-dspark qk4 mode shrinks weights, matches BF16 logits closely, and stays 100% lossless on target" {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContext(64);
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

    // 1b. Exercise rows=40 (p_qk_48) and rows=56 (>48 multi-tile p_qk_32 / multi-chunk SIMD) context ingest parity.
    for ([_]u32{ 40, 56 }) |n_rows| {
        const tap_elems = @as(usize, n_rows) * @as(usize, dr_bf16.cfg.tapWidth());
        const tap_buf = try ctx.allocBuffer((tap_elems * 2 + 255) & ~@as(usize, 255));
        defer ctx.freeBuffer(tap_buf);
        ctx.commitResidency();
        const ts = tap_buf.slice(u16, tap_elems);
        for (ts, 0..) |*v, idx| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 17 + n_rows) % 29)) - 14)) * 0.05;
            v.* = ergo_mod.f32ToBf16(f);
        }
        dr_bf16.reset();
        dr_qk4.reset();
        try dr_bf16.ingestPackedTaps(tap_buf.view(0), n_rows, 0);
        try dr_qk4.ingestPackedTaps(tap_buf.view(0), n_rows, 0);
        const pe = @as(usize, n_rows) * @as(usize, dr_bf16.cfg.hidden_size);
        try std.testing.expect(cosBf16(dr_bf16.ctx_proj_buf.slice(u16, pe), dr_qk4.ctx_proj_buf.slice(u16, pe)) > 0.997);
        const ke = @as(usize, n_rows) * @as(usize, dr_bf16.cfg.kvSize());
        try std.testing.expect(cosBf16(dr_bf16.layers[0].k_ctx.slice(u16, ke), dr_qk4.layers[0].k_ctx.slice(u16, ke)) > 0.995);
    }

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

    // 3. Exact-sequence T>0 sampled decode (argmax and crn) with qk4 drafter matches target-only token-for-token.
    const sp = dspark.samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .seed = 424242 };
    target.reset();
    var ref_samp: std.ArrayList(u32) = .empty;
    defer ref_samp.deinit(a);
    var ref_rng = dspark.samp_mod.Rng.init(sp.seed);
    _ = try target.prefill(&prompt_24, 64);
    var st_tok = try target.sampleRow(0, sp, &ref_rng);
    try ref_samp.append(a, st_tok);
    for (1..12) |_| {
        _ = try target.stepWithLogits(st_tok);
        st_tok = try target.sampleRow(0, sp, &ref_rng);
        try ref_samp.append(a, st_tok);
    }

    for ([_]dspark.DraftSampleMode{ .argmax, .crn }) |mode| {
        dec.draft_sample_mode = mode;
        var samp_ids: std.ArrayList(u32) = .empty;
        defer samp_ids.deinit(a);
        _ = try dec.generate(&prompt_24, 12, false, sp, &samp_ids, a, null, null);
        try std.testing.expectEqualSlices(u32, ref_samp.items, samp_ids.items);
    }

    // Different-seed negative control must diverge from seed 424242.
    var alt_sp = sp;
    alt_sp.seed = 989898;
    dec.draft_sample_mode = .crn;
    var alt_ids: std.ArrayList(u32) = .empty;
    defer alt_ids.deinit(a);
    _ = try dec.generate(&prompt_24, 12, false, alt_sp, &alt_ids, a, null, null);
    try std.testing.expect(!std.mem.eql(u32, ref_samp.items, alt_ids.items));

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

test "Ergo-dspark qk4 rejects non-tile/group-aligned shapes cleanly without leaks" {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContext(32);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);

    const cases = [_]struct { name: []const u8, cfg: []const u8 }{
        .{
            .name = "bad_hidden",
            .cfg =
            \\{"architectures":["DSparkDraftModel"],"hidden_size":96,"intermediate_size":128,
            \\"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,
            \\"vocab_size":256,"markov_rank":16,"block_size":8,"dflash_config":{"target_layer_ids":[0]}}
            ,
        },
        .{
            .name = "bad_inter",
            .cfg =
            \\{"architectures":["DSparkDraftModel"],"hidden_size":128,"intermediate_size":96,
            \\"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,
            \\"vocab_size":256,"markov_rank":16,"block_size":8,"dflash_config":{"target_layer_ids":[0]}}
            ,
        },
    };

    for (cases) |tc| {
        try tmp.dir.createDirPath(std.Options.debug_io, tc.name);
        const dir_path = try std.fs.path.join(a, &.{ base_dir, tc.name });
        defer a.free(dir_path);
        try writeDraftConfig(a, dir_path, tc.cfg);
        try std.testing.expectError(
            error.UnsupportedDsparkQk4Shape,
            ErgoDsparkDrafter.initWithOptions(a, &ctx, dir_path, 64, .{ .quant = .qk4 }),
        );
    }

    // Directly exercise qSize/kvSize divisibility guards in validateQk4Shapes.
    var bad_q = dspark.DsparkConfig{
        .hidden_size = 128,
        .intermediate_size = 128,
        .num_layers = 1,
        .num_heads = 1,
        .num_kv_heads = 1,
        .head_dim = 32,
        .vocab_size = 256,
        .markov_rank = 16,
        .block_size = 8,
        .num_taps = 1,
    };
    try std.testing.expectError(error.UnsupportedDsparkQk4Shape, qk4_mod.validateQk4Shapes(bad_q));
    bad_q.num_heads = 8;
    bad_q.head_dim = 8;
    try std.testing.expectError(error.UnsupportedDsparkQk4Shape, qk4_mod.validateQk4Shapes(bad_q));
}

fn packConvertedHelper(a: std.mem.Allocator, out_buf: mtl.Buffer, parts: []const qk4_mod.TensorPart, total_n: usize, k: usize) !void {
    var off: usize = 0;
    _ = try qk4_mod.packTensorsQk4(a, out_buf, &off, parts, total_n, k);
}

test "packTensorsQk4 converts F16/F32 tensors identically to BF16 and unwinds cleanly on OOM" {
    const a = std.testing.allocator;
    const n_part: usize = 16;
    const total_n: usize = 32;
    const k: usize = 64;
    const elems = n_part * k;

    var bf_a: [elems]u16 = undefined;
    var bf_b: [elems]u16 = undefined;
    var f32_a: [elems]f32 = undefined;
    var f16_b: [elems]u16 = undefined;
    for (0..elems) |i| {
        const va: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.25;
        const vb: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 17)) - 8)) * 0.125;
        f32_a[i] = va;
        const hb: f16 = @floatCast(vb);
        f16_b[i] = @bitCast(hb);
        bf_a[i] = ergo_mod.f32ToBf16(va);
        bf_b[i] = ergo_mod.f32ToBf16(@floatCast(hb));
    }

    const qk_bytes = (dspark.QkMatrix.byteSize(total_n, k) + 255) & ~@as(usize, 255);
    const ref_mem = try a.alignedAlloc(u8, .@"64", qk_bytes);
    defer a.free(ref_mem);
    const conv_mem = try a.alignedAlloc(u8, .@"64", qk_bytes);
    defer a.free(conv_mem);
    @memset(ref_mem, 0);
    @memset(conv_mem, 0);

    const ref_buf = mtl.Buffer{ .id = @ptrFromInt(1), .gpu_addr = 0, .ptr = ref_mem.ptr, .len = qk_bytes };
    const conv_buf = mtl.Buffer{ .id = @ptrFromInt(1), .gpu_addr = 0, .ptr = conv_mem.ptr, .len = qk_bytes };

    const t_bf_a = st.Tensor{ .dtype = .bf16, .shape = .{ n_part, k, 0, 0, 0, 0 }, .rank = 2, .bytes = std.mem.sliceAsBytes(&bf_a) };
    const t_bf_b = st.Tensor{ .dtype = .bf16, .shape = .{ n_part, k, 0, 0, 0, 0 }, .rank = 2, .bytes = std.mem.sliceAsBytes(&bf_b) };
    const t_f32_a = st.Tensor{ .dtype = .f32, .shape = .{ n_part, k, 0, 0, 0, 0 }, .rank = 2, .bytes = std.mem.sliceAsBytes(&f32_a) };
    const t_f16_b = st.Tensor{ .dtype = .f16, .shape = .{ n_part, k, 0, 0, 0, 0 }, .rank = 2, .bytes = std.mem.sliceAsBytes(&f16_b) };

    var off_ref: usize = 0;
    const m_ref = try qk4_mod.packTensorsQk4(a, ref_buf, &off_ref, &.{
        .{ .t = t_bf_a, .n = n_part },
        .{ .t = t_bf_b, .n = n_part },
    }, total_n, k);
    var off_conv: usize = 0;
    const m_conv = try qk4_mod.packTensorsQk4(a, conv_buf, &off_conv, &.{
        .{ .t = t_f32_a, .n = n_part },
        .{ .t = t_f16_b, .n = n_part },
    }, total_n, k);

    try std.testing.expectEqual(m_ref.n, m_conv.n);
    try std.testing.expectEqual(m_ref.k, m_conv.k);
    try std.testing.expectEqual(off_ref, off_conv);
    try std.testing.expectEqualSlices(u8, ref_mem, conv_mem);

    const conv_parts = [_]qk4_mod.TensorPart{
        .{ .t = t_f32_a, .n = n_part },
        .{ .t = t_f16_b, .n = n_part },
    };
    try std.testing.checkAllAllocationFailures(a, packConvertedHelper, .{ conv_buf, &conv_parts, total_n, k });
}
