//! Round-2 QA regression tests: TFQ5 verify parity, residency-set cleanup, unfiltered tail, and SIMD fallback.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");
const ergo_mod = @import("ergo.zig");
const dspark = @import("ergo_dspark.zig");
const pc_mod = @import("prefix_cache.zig");
const synth = @import("ergo_dspark_test_synth.zig");
const test_options = @import("test_options");

const Model = model_mod.Model;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

fn expectVerifyMatchesSerial(a: std.mem.Allocator, m: *Model, chain: []const u32) !void {
    const rows = chain.len;
    const V = m.c.vocab_size;
    const serial_logits = try a.alloc(u16, rows * V);
    defer a.free(serial_logits);
    var serial_picks: [dspark.max_verify_rows]u32 = undefined;

    m.reset();
    for (0..rows) |r| {
        serial_picks[r] = try m.stepWithLogits(chain[r]);
        @memcpy(serial_logits[r * V ..][0..V], m.logits_buf.slice(u16, V));
    }

    m.reset();
    const vpicks = try m.verifyChain(chain);
    const vlogits = m.logits_buf.slice(u16, rows * V);
    try std.testing.expectEqualSlices(u32, serial_picks[0..rows], vpicks);
    try std.testing.expectEqualSlices(u16, serial_logits, vlogits);
}

test "QA R2 P1: TFQ5 internal projections match serial decode bit-for-bit across 24 chains and gamma 1..=8" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target_wqkv");
    try tmp.dir.createDirPath(std.Options.debug_io, "target_all");
    try tmp.dir.createDirPath(std.Options.debug_io, "target_bf16");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const dir_wqkv = try std.fs.path.join(a, &.{ base_dir, "target_wqkv" });
    defer a.free(dir_wqkv);
    const dir_all = try std.fs.path.join(a, &.{ base_dir, "target_all" });
    defer a.free(dir_all);
    const dir_bf16 = try std.fs.path.join(a, &.{ base_dir, "target_bf16" });
    defer a.free(dir_bf16);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);

    try synth.writeSyntheticErgoTarget(a, dir_wqkv);
    try synth.writeSyntheticErgoTarget(a, dir_all);
    try synth.writeSyntheticErgoTarget(a, dir_bf16);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    // 1. Exact reviewer reproducer: layers.0.attention.wqkv (1024 x 256, rate_x2=9, scales=0.08, PRNG 0x7F05BEEF).
    var prng = std.Random.DefaultPrng.init(0x7F05BEEF);
    try synth.writeSyntheticTfq5DenseShard(a, dir_wqkv, &.{
        .{ .name = "layers.0.attention.wqkv", .rows = 1024, .cols = 256, .rate_x2 = 9, .scale = 0.08 },
    }, &prng);

    {
        var m = try Model.init(a, &ctx, dir_wqkv, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
        defer m.deinit();
        try std.testing.expect(m.w.layers[0].ergo.wqkv == .tfq5);

        const rand = prng.random();
        for (0..24) |_| {
            var chain: [9]u32 = undefined;
            for (&chain) |*tok| tok.* = rand.intRangeLessThan(u32, 0, 512);
            try expectVerifyMatchesSerial(a, &m, &chain);
        }

        // Verify every gamma 1..=8 (2..=9 rows) with full-logit and greedy-ID assertions + end-to-end decoder.
        const probe_chain = [_]u32{ 301, 290, 107, 12, 415, 454, 197, 248, 30 };
        for (1..dspark.max_block_size + 1) |gamma| {
            try expectVerifyMatchesSerial(a, &m, probe_chain[0 .. gamma + 1]);
        }

        // Prefill preservation: multi-row prefill continues through the existing TFQ5 path cleanly.
        m.reset();
        const pp_tok = try m.prefill(&probe_chain, 32);
        try std.testing.expect(pp_tok < m.c.vocab_size);
    }

    // 2. All admitted TFQ5 internal projections together (wqkv, wo, dense up_proj, dense down_proj).
    var prng_all = std.Random.DefaultPrng.init(0x7F05BEEF);
    try synth.writeSyntheticTfq5DenseShard(a, dir_all, &.{
        .{ .name = "layers.0.attention.wqkv", .rows = 1024, .cols = 256, .rate_x2 = 9, .scale = 0.08 },
        .{ .name = "layers.0.attention.wo", .rows = 256, .cols = 512, .rate_x2 = 8, .scale = 0.08 },
        .{ .name = "layers.0.feed_forward.up_proj", .rows = 512, .cols = 256, .rate_x2 = 7, .scale = 0.08 },
        .{ .name = "layers.0.feed_forward.down_proj", .rows = 256, .cols = 512, .rate_x2 = 6, .scale = 0.08 },
    }, &prng_all);

    {
        var m_all = try Model.init(a, &ctx, dir_all, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
        defer m_all.deinit();
        try std.testing.expect(m_all.w.layers[0].ergo.wqkv == .tfq5);
        try std.testing.expect(m_all.w.layers[0].ergo.wo == .tfq5);
        try std.testing.expect(m_all.w.layers[0].ergo.dense_up == .tfq5);
        try std.testing.expect(m_all.w.layers[0].ergo.dense_down == .tfq5);

        const chain = [_]u32{ 301, 290, 107, 12, 415, 454, 197, 248, 30 };
        for (1..dspark.max_block_size + 1) |gamma| {
            try expectVerifyMatchesSerial(a, &m_all, chain[0 .. gamma + 1]);
        }

        // End-to-end greedy Ergo-dspark parity over gamma 1..=8 on TFQ5 target.
        var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
        defer dr.deinit();
        const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17 };
        var ref_gen: [12]u32 = undefined;
        m_all.reset();
        ref_gen[0] = try m_all.prefill(&prompt, 32);
        for (1..ref_gen.len) |i| ref_gen[i] = try m_all.step(ref_gen[i - 1]);

        var dec = try ErgoDsparkDecoder.init(a, &m_all, &dr);
        defer dec.deinit();
        for (1..dspark.max_block_size + 1) |g| {
            dec.draft_max_gamma = g;
            var out: std.ArrayList(u32) = .empty;
            defer out.deinit(a);
            _ = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &out, a, null, null);
            try std.testing.expectEqualSlices(u32, &ref_gen, out.items);
        }
    }

    // 3. BF16 target full-logit and greedy-ID parity across gamma 1..=8.
    {
        var m_bf16 = try Model.init(a, &ctx, dir_bf16, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
        defer m_bf16.deinit();
        try std.testing.expect(m_bf16.w.layers[0].ergo.wqkv == .bf16);
        const chain = [_]u32{ 301, 290, 107, 12, 415, 454, 197, 248, 30 };
        for (1..dspark.max_block_size + 1) |gamma| {
            try expectVerifyMatchesSerial(a, &m_bf16, chain[0 .. gamma + 1]);
        }
    }
}

test "QA R2 P2: drafter and prefix-cache teardown, append OOM, and init unwind keep residency count balanced" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(64) catch return;
    defer ctx.deinit();
    if (ctx.residency == null) return;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");
    try tmp.dir.createDirPath(std.Options.debug_io, "target");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);
    const target_dir = try std.fs.path.join(a, &.{ base_dir, "target" });
    defer a.free(target_dir);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);
    try synth.writeSyntheticErgoTarget(a, target_dir);

    ctx.commitResidency();
    const base_res = ctx.residencyAllocationCount();

    // 1. Ordinary drafter init -> deinit returns residency count to pre-init baseline.
    var probe = std.testing.FailingAllocator.init(a, .{});
    {
        var dr = try ErgoDsparkDrafter.init(probe.allocator(), &ctx, draft_dir, 128);
        try std.testing.expect(ctx.residencyAllocationCount() > base_res);
        dr.deinit();
        ctx.commitResidency();
        try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
    }

    // 2. Direct allocBuf append OOM on a live drafter must not leak the Metal residency entry.
    {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        var dummy: ErgoDsparkDrafter = undefined;
        dummy.a = fa.allocator();
        dummy.ctx = &ctx;
        dummy.bufs = .empty;
        try std.testing.expectError(error.OutOfMemory, dummy.allocBuf(4096));
        ctx.commitResidency();
        try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
    }

    // 3. Partial init unwind under FailingAllocator keeps residency count equal to pre-init baseline.
    const total_allocs = probe.alloc_index;
    try std.testing.expect(total_allocs > 4);
    for (total_allocs - 4..total_allocs) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        try std.testing.expectError(error.OutOfMemory, ErgoDsparkDrafter.init(fa.allocator(), &ctx, draft_dir, 128));
        ctx.commitResidency();
        try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
    }

    // 4. HybridPrefixCache (target-only and with attached drafter) returns residency count to baseline on teardown.
    {
        var m = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
        defer m.deinit();
        var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
        defer dr.deinit();
        ctx.commitResidency();
        const pc_base = ctx.residencyAllocationCount();

        {
            var pc = try pc_mod.HybridPrefixCache.init(a, &m, 2, 0);
            try std.testing.expect(ctx.residencyAllocationCount() > pc_base);
            pc.deinit();
            ctx.commitResidency();
            try std.testing.expectEqual(pc_base, ctx.residencyAllocationCount());
        }
        {
            var pc_d = try pc_mod.HybridPrefixCache.initWithDraft(a, &m, &dr, 2, 0);
            try std.testing.expect(ctx.residencyAllocationCount() > pc_base);
            pc_d.deinit();
            ctx.commitResidency();
            try std.testing.expectEqual(pc_base, ctx.residencyAllocationCount());
        }
    }
}

test "QA R2 P3: unfiltered sampling preserves small representable tail on [0, -17]" {
    const a = std.testing.allocator;
    const params = samp_mod.SamplingParams{
        .temperature = 1.0,
        .top_k = 0,
        .top_p = 1.0,
        .min_p = 0.0,
        .seed = 42,
    };
    const exp17 = @exp(@as(f64, -17.0));
    const want_p0 = 1.0 / (1.0 + exp17);
    const want_p1 = exp17 / (1.0 + exp17);

    // 1. SparseDist.buildF32
    {
        const logits = [_]f32{ 0.0, -17.0 };
        var dist = try samp_mod.SparseDist.buildF32(a, &logits, 0, 0.0, params);
        defer dist.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), dist.cands.items.len);
        try std.testing.expectApproxEqAbs(want_p0, dist.probOf(0), 1e-15);
        try std.testing.expectApproxEqAbs(want_p1, dist.probOf(1), 1e-15);
    }

    // 2. SparseDist.build (BF16)
    {
        const logits_bf16 = [_]u16{ ergo_mod.f32ToBf16(0.0), ergo_mod.f32ToBf16(-17.0) };
        var dist = try samp_mod.SparseDist.build(a, &logits_bf16, 0, 0.0, params);
        defer dist.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), dist.cands.items.len);
        try std.testing.expectApproxEqAbs(want_p0, dist.probOf(0), 1e-15);
        try std.testing.expectApproxEqAbs(want_p1, dist.probOf(1), 1e-15);
    }

    // 3. buildDistWithPenalties (active penalty on an unrelated token exercises the penalty codepath directly).
    {
        const logits_bf16 = [_]u16{ ergo_mod.f32ToBf16(0.0), ergo_mod.f32ToBf16(-17.0) };
        var counts = std.AutoHashMap(u32, u32).init(a);
        defer counts.deinit();
        try counts.put(99, 1);
        var pen_params = params;
        pen_params.presence_penalty = 0.01;
        var dist = try samp_mod.buildDistWithPenalties(a, &logits_bf16, 0, 0.0, pen_params, &counts);
        defer dist.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), dist.cands.items.len);
        try std.testing.expectApproxEqAbs(want_p0, dist.probOf(0), 1e-15);
        try std.testing.expectApproxEqAbs(want_p1, dist.probOf(1), 1e-15);
    }
}

test "QA R2 Info: Metal 3.1 SIMD fallback forces serial queue and disables M5 tensor-op pipelines" {
    const a = std.testing.allocator;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();
    ctx.force_simd = true;
    ctx.api = .metal3_serial;

    try std.testing.expect(ctx.force_simd);
    try std.testing.expect(!ctx.isMetal4());
    try std.testing.expectEqual(mtl.BackendApi.metal3_serial, ctx.api);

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

    var target = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer target.deinit();
    try std.testing.expect(!target.p.has_tensor_ops);
    try std.testing.expect(target.p.qk_m5_lib == null);
    try std.testing.expect(!ctx.has_tensor_ops);

    var drafter = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
    defer drafter.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &target, &drafter);
    defer dec.deinit();

    const prompt = [_]u32{ 5, 11, 23, 7 };
    var ref_gen: [8]u32 = undefined;
    target.reset();
    ref_gen[0] = try target.prefill(&prompt, 32);
    for (1..ref_gen.len) |i| ref_gen[i] = try target.step(ref_gen[i - 1]);

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    _ = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &out, a, null, null);
    try std.testing.expectEqualSlices(u32, &ref_gen, out.items);

    // Assert Metal 3 serial command queue ran and Metal 4 command queue stayed unused.
    try std.testing.expect(ctx.last_m3_cb != null);
    try std.testing.expectEqual(@as(u64, 0), ctx.tick);
    try std.testing.expect(ctx.stats.command_buffers > 0);
    if (test_options.force_simd) {
        var tctx = try synth.initTestContext(16);
        defer tctx.deinit();
        try std.testing.expect(tctx.force_simd);
        try std.testing.expect(!tctx.isMetal4());
    }
}
