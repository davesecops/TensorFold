//! Focused QA regression tests for sampler precision/complexity, verify kernel range, admission, and ownership.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");
const ergo_mod = @import("ergo.zig");
const dspark = @import("ergo_dspark.zig");
const dspark_init = @import("ergo_dspark_init.zig");
const synth = @import("ergo_dspark_test_synth.zig");

const Model = model_mod.Model;
const DsparkConfig = dspark.DsparkConfig;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

fn writeFileStr(path: []const u8, data: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, data);
}

fn measureCdfDiscrepancy(dist: *const samp_mod.SparseDist) struct { cum: f64, unreachable_cnt: usize, tv: f64, extra_last: f64 } {
    var total: f64 = 0.0;
    for (dist.cands.items) |c| total += c.prob;
    var acc: f64 = 0.0;
    var unreachable_cnt: usize = 0;
    var tv: f64 = 0.0;
    for (dist.cands.items, 0..) |c, idx| {
        const prev = acc / total;
        acc += c.prob;
        var hi = acc / total;
        if (idx + 1 == dist.cands.items.len and hi < 1.0) hi = 1.0;
        const actual_p = @max(0.0, hi - prev);
        if (actual_p == 0.0) unreachable_cnt += 1;
        tv += @abs(actual_p - c.prob);
    }
    const extra_last = @max(0.0, 1.0 - total);
    return .{ .cum = total, .unreachable_cnt = unreachable_cnt, .tv = 0.5 * tv, .extra_last = extra_last };
}

test "QA F2: full-vocab FP64 CDF consistency on large equal-tail, tail-10, and tiny-nucleus" {
    const a = std.testing.allocator;
    const V: usize = 262_144;
    const logits = try a.alloc(f32, V);
    defer a.free(logits);

    // 1. Large equal-tail (0 vs -14) with top_p=0.99, min_p=0: preserve full support and keep TV < 1e-6.
    logits[0] = 0.0;
    for (1..V) |i| logits[i] = -14.0;
    {
        var dist = try samp_mod.SparseDist.buildF32(a, logits, 0, 0.0, .{
            .temperature = 1.0,
            .top_p = 0.99,
            .top_k = 0,
            .min_p = 0.0,
        });
        defer dist.deinit(a);
        try std.testing.expectEqual(@as(usize, 247_497), dist.cands.items.len);
        const m = measureCdfDiscrepancy(&dist);
        try std.testing.expectEqual(@as(usize, 0), m.unreachable_cnt);
        try std.testing.expect(@abs(m.cum - 1.0) < 1e-9);
        try std.testing.expect(m.tv < 1e-6);

        // Verify finite-RNG nextF64 reaches the very last tail token near the upper edge of [0, 1).
        var rng_hi = samp_mod.Rng{ .state = 0 };
        var tail_hits: usize = 0;
        const last_id = dist.cands.items[dist.cands.items.len - 1].id;
        for (0..2000) |k| {
            rng_hi = samp_mod.Rng.init(1000 + k);
            const id = dist.sample(&rng_hi);
            if (id > 200_000) tail_hits += 1;
        }
        try std.testing.expect(tail_hits > 0);
        try std.testing.expect(dist.probOf(last_id) > 0.0);
    }

    // 2. Large equal-tail (0 vs -10) with top_p=1.0, min_p=0: no excess fallback mass on last token.
    for (1..V) |i| logits[i] = -10.0;
    {
        var dist = try samp_mod.SparseDist.buildF32(a, logits, 0, 0.0, .{
            .temperature = 1.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
        });
        defer dist.deinit(a);
        try std.testing.expectEqual(V, dist.cands.items.len);
        const m = measureCdfDiscrepancy(&dist);
        try std.testing.expectEqual(@as(usize, 0), m.unreachable_cnt);
        try std.testing.expect(m.extra_last < 1e-9);
        try std.testing.expect(m.tv < 1e-6);
    }

    // 3. Tiny-nucleus case (two dominant tokens, tiny top_p).
    logits[0] = 5.0;
    logits[1] = 4.0;
    for (2..V) |i| logits[i] = -20.0;
    {
        var dist = try samp_mod.SparseDist.buildF32(a, logits, 0, 5.0, .{
            .temperature = 1.0,
            .top_p = 0.5,
            .top_k = 0,
            .min_p = 0.0,
        });
        defer dist.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), dist.cands.items.len);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), dist.probOf(0), 1e-12);
    }
}

test "QA F2+F6: linear residual sampling matches exact law for dyadic, near-identical, disjoint, and 262K supports" {
    const a = std.testing.allocator;
    var scratch = samp_mod.ResidualScratch{};
    defer scratch.deinit(a);

    // 1. Dyadic exact parity between indexed ResidualScratch and naive reference across shuffled/overlapping/disjoint.
    {
        var p = samp_mod.SparseDist{};
        defer p.deinit(a);
        var q = samp_mod.SparseDist{};
        defer q.deinit(a);
        const ids_p = [_]u32{ 40, 12, 500, 3, 99, 250, 7, 18, 1024, 65, 2, 11, 13, 17, 19, 23, 29, 31 };
        const ids_q = [_]u32{ 99, 777, 12, 888, 250, 3, 999, 1024, 1, 2, 4, 6, 8, 10, 14, 16, 18, 20 };
        for (ids_p, 0..) |id, i| {
            const w: f64 = if (i < 2) 0.25 else 0.03125;
            try p.cands.append(a, .{ .id = id, .prob = w });
        }
        for (ids_q, 0..) |id, i| {
            const w: f64 = if (i < 2) 0.25 else 0.03125;
            try q.cands.append(a, .{ .id = id, .prob = w });
        }

        // Brute-force reference using identical RNG stream.
        var rng_fast = samp_mod.Rng.init(0xBEEF1234);
        var rng_ref = samp_mod.Rng.init(0xBEEF1234);
        for (0..500) |_| {
            const got = try samp_mod.sampleResidualWithScratch(a, &scratch, &p, &q, &rng_fast);
            var tot: f64 = 0.0;
            for (p.cands.items) |tc| {
                const d = tc.prob - q.probOf(tc.id);
                if (d > 0.0) tot += d;
            }
            const thr = rng_ref.nextF64() * tot;
            var acc: f64 = 0.0;
            var want: u32 = p.cands.items[0].id;
            for (p.cands.items) |tc| {
                const d = tc.prob - q.probOf(tc.id);
                if (d > 0.0) {
                    want = tc.id;
                    acc += d;
                    if (thr < acc) break;
                }
            }
            try std.testing.expectEqual(want, got);
            try std.testing.expectEqual(rng_ref.state, rng_fast.state);
        }
    }

    // 2. Near-identical P and Q (1e-8 diff): residual must not collapse to fallback and must hit positive diffs.
    {
        const N: usize = 64;
        var p = samp_mod.SparseDist{};
        defer p.deinit(a);
        var q = samp_mod.SparseDist{};
        defer q.deinit(a);
        const base: f64 = 1.0 / @as(f64, @floatFromInt(N));
        for (0..N) |i| {
            const delta: f64 = if (i < 4) 1e-8 else if (i < 8) -1e-8 else 0.0;
            try p.cands.append(a, .{ .id = @intCast(i), .prob = base + delta });
            try q.cands.append(a, .{ .id = @intCast(i), .prob = base });
        }
        var rng = samp_mod.Rng.init(777);
        for (0..200) |_| {
            const tok = try samp_mod.sampleResidualWithScratch(a, &scratch, &p, &q, &rng);
            try std.testing.expect(tok < 4);
        }
    }

    // 3. Disjoint P and Q plus zero-residual (P == Q) fallback, verifying scatter-clear leaves no stale entries.
    {
        var p = samp_mod.SparseDist{};
        defer p.deinit(a);
        var q = samp_mod.SparseDist{};
        defer q.deinit(a);
        for (0..32) |i| {
            try p.cands.append(a, .{ .id = @intCast(i), .prob = 1.0 / 32.0 });
            try q.cands.append(a, .{ .id = @intCast(100 + i), .prob = 1.0 / 32.0 });
        }
        var rng = samp_mod.Rng.init(888);
        for (0..64) |_| {
            const tok = try samp_mod.sampleResidualWithScratch(a, &scratch, &p, &q, &rng);
            try std.testing.expect(tok < 32);
        }
        // Identical P == P must fall back cleanly to sampling P.
        for (0..32) |_| {
            const tok = try samp_mod.sampleResidualWithScratch(a, &scratch, &p, &p, &rng);
            try std.testing.expect(tok < 32);
        }
    }

    // 4. Full 262,144-support residual draw must stay linear and clean scratch after returning.
    {
        const V: usize = 262_144;
        var p = samp_mod.SparseDist{};
        defer p.deinit(a);
        var q = samp_mod.SparseDist{};
        defer q.deinit(a);
        try p.cands.ensureTotalCapacity(a, V);
        try q.cands.ensureTotalCapacity(a, V);
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(V));
        for (0..V) |i| {
            const pp = if (i % 2 == 0) inv * 1.5 else inv * 0.5;
            p.cands.appendAssumeCapacity(.{ .id = @intCast(i), .prob = pp });
            q.cands.appendAssumeCapacity(.{ .id = @intCast(i), .prob = inv });
        }
        var rng = samp_mod.Rng.init(999);
        const tok = try samp_mod.sampleResidualWithScratch(a, &scratch, &p, &q, &rng);
        try std.testing.expect((tok % 2) == 0);
        // Confirm scatter-clear restored every slot in scratch to 0.0.
        for (scratch.draft_probs[0..V]) |v| try std.testing.expectEqual(@as(f64, 0.0), v);
    }
}

test "QA F3: bf16_linear_verify_mvm matches bf16_linear_mv1 bit-for-bit for every rows in 2..=9" {
    var ctx = synth.initTestContext(32) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(dspark.shaders.affine_any, .fast);
    defer lib.deinit();
    const p_mv1 = try ctx.makePipeline(lib, "bf16_linear_mv1");
    defer p_mv1.deinit();
    const p_vm = try ctx.makePipeline(lib, "bf16_linear_verify_mvm");
    defer p_vm.deinit();

    const K: u32 = 4096;
    const N: u32 = 128;
    const max_r: u32 = 9;
    const x_buf = try ctx.allocBuffer(@as(usize, max_r) * K * 2);
    defer ctx.freeBuffer(x_buf);
    const w_buf = try ctx.allocBuffer(@as(usize, N) * K * 2);
    defer ctx.freeBuffer(w_buf);
    const y_ref = try ctx.allocBuffer(@as(usize, max_r) * N * 2);
    defer ctx.freeBuffer(y_ref);
    const y_got = try ctx.allocBuffer(@as(usize, max_r) * N * 2);
    defer ctx.freeBuffer(y_got);

    const xs = x_buf.slice(u16, @as(usize, max_r) * K);
    const ws = w_buf.slice(u16, @as(usize, N) * K);
    var rng_s: u64 = 0xCAFEBABE12345678;
    for (xs) |*v| {
        rng_s ^= rng_s >> 12;
        rng_s ^= rng_s << 25;
        rng_s ^= rng_s >> 27;
        const u = rng_s *% 2685821657736338717;
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        v.* = ergo_mod.f32ToBf16(f);
    }
    for (ws) |*v| {
        rng_s ^= rng_s >> 12;
        rng_s ^= rng_s << 25;
        rng_s ^= rng_s >> 27;
        const u = rng_s *% 2685821657736338717;
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        v.* = ergo_mod.f32ToBf16(f);
    }
    // Directed cancellation on row 0, col 0: chained FMA evaluates to 2.0, dot-tree to 0.0/1.0.
    for (0..K) |k| {
        xs[k] = ergo_mod.f32ToBf16(0.0);
        ws[k] = ergo_mod.f32ToBf16(1.0);
    }
    xs[0] = ergo_mod.f32ToBf16(16_777_216.0);
    xs[1] = ergo_mod.f32ToBf16(1.0);
    xs[2] = ergo_mod.f32ToBf16(1.0);
    xs[3] = ergo_mod.f32ToBf16(-16_777_216.0);
    ctx.commitResidency();

    const AffineParams = model_mod.AffineParams;
    {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        for (0..max_r) |r| {
            const p1 = AffineParams{ .rows = 1, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
            enc.setPipeline(p_mv1);
            enc.setBuffer(x_buf, r * K * 2, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(y_ref, r * N * 2, 2);
            enc.setValue(p1, 3);
            enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }

    const ref = y_ref.slice(u16, @as(usize, max_r) * N);
    try std.testing.expectEqual(ergo_mod.f32ToBf16(2.0), ref[0]);

    for (2..max_r + 1) |rows| {
        @memset(y_got.slice(u16, rows * N), 0);
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        const pm = AffineParams{ .rows = @intCast(rows), .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
        enc.setPipeline(p_vm);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_got, 0, 2);
        enc.setValue(pm, 3);
        enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const got = y_got.slice(u16, rows * N);
        try std.testing.expectEqualSlices(u16, ref[0 .. rows * N], got);
    }
}

test "QA F3+F4: centralized config, CLI flag, and checkpoint tensor validation reject every invalid variant" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const cfg_path = try std.fs.path.join(a, &.{ base_dir, "config.json" });
    defer a.free(cfg_path);

    const Case = struct { json: []const u8, err: anyerror };
    const bad_configs = [_]Case{
        .{ .json = "[]", .err = error.InvalidDsparkConfig },
        .{ .json = "{\"num_hidden_layers\":0}", .err = error.UnsupportedDsparkLayers },
        .{ .json = "{\"num_hidden_layers\":17}", .err = error.UnsupportedDsparkLayers },
        .{ .json = "{\"num_hidden_layers\":2,\"block_size\":0}", .err = error.UnsupportedDsparkBlockSize },
        .{ .json = "{\"num_hidden_layers\":2,\"block_size\":9}", .err = error.UnsupportedDsparkBlockSize },
        .{ .json = "{\"num_hidden_layers\":2,\"block_size\":16}", .err = error.UnsupportedDsparkBlockSize },
        .{ .json = "{\"num_hidden_layers\":2,\"head_dim\":64,\"num_attention_heads\":4,\"num_key_value_heads\":2}", .err = error.UnsupportedDsparkHeadDim },
        .{ .json = "{\"num_hidden_layers\":2,\"markov_rank\":0}", .err = error.UnsupportedDsparkMarkovRank },
        .{ .json = "{\"num_hidden_layers\":2,\"markov_rank\":513}", .err = error.UnsupportedDsparkMarkovRank },
        .{ .json = "{\"num_hidden_layers\":2,\"dflash_config\":{\"target_layer_ids\":[]}}", .err = error.UnsupportedDsparkTapCount },
        .{ .json = "{\"num_hidden_layers\":2,\"dflash_config\":{\"target_layer_ids\":[0,1,2,3,4,5]}}", .err = error.UnsupportedDsparkTapCount },
        .{ .json = "{\"num_hidden_layers\":2,\"dflash_config\":{\"target_layer_ids\":[0,3,3,5,7]}}", .err = error.InvalidDsparkTargetLayerOrder },
        .{ .json = "{\"num_hidden_layers\":2,\"dflash_config\":{\"target_layer_ids\":[0,5,3,6,7]}}", .err = error.InvalidDsparkTargetLayerOrder },
        .{ .json = "{\"num_hidden_layers\":2,\"num_attention_heads\":0}", .err = error.InvalidDsparkConfig },
        .{ .json = "{\"num_hidden_layers\":2,\"num_key_value_heads\":0}", .err = error.InvalidDsparkConfig },
        .{ .json = "{\"num_hidden_layers\":2,\"num_attention_heads\":5,\"num_key_value_heads\":2,\"head_dim\":128}", .err = error.UnsupportedDsparkGqa },
        .{ .json = "{\"num_hidden_layers\":2,\"vocab_size\":512,\"mask_token_id\":512}", .err = error.InvalidDsparkVocab },
        .{ .json = "{\"num_hidden_layers\":2,\"hidden_size\":-1}", .err = error.InvalidDsparkConfig },
        .{ .json = "{\"num_hidden_layers\":2,\"rms_norm_eps\":0}", .err = error.InvalidDsparkConfig },
        .{ .json = "{\"num_hidden_layers\":2,\"dflash_config\":{\"projector_type\":42}}", .err = error.UnsupportedDsparkProjector },
    };
    for (bad_configs) |bc| {
        try writeFileStr(cfg_path, bc.json);
        try std.testing.expectError(bc.err, DsparkConfig.load(a, base_dir));
    }

    // CLI helper bounds checks.
    try std.testing.expectEqual(@as(f32, 0.35), try dspark.parseDraftConfThresh("0.35"));
    try std.testing.expectError(error.InvalidDraftConfThresh, dspark.parseDraftConfThresh("-0.1"));
    try std.testing.expectError(error.InvalidDraftConfThresh, dspark.parseDraftConfThresh("1.5"));
    try std.testing.expectError(error.InvalidDraftConfThresh, dspark.parseDraftConfThresh("nan"));
    try std.testing.expectEqual(@as(usize, 8), try dspark.parseDraftMaxGamma("8"));
    try std.testing.expectError(error.InvalidDraftMaxGamma, dspark.parseDraftMaxGamma("0"));
    try std.testing.expectError(error.InvalidDraftMaxGamma, dspark.parseDraftMaxGamma("9"));

    // Checkpoint tensor validation: missing tensor, bad shape, unsupported dtype (must error, never panic).
    try tmp.dir.createDirPath(std.Options.debug_io, "good_ckpt");
    const good_dir = try std.fs.path.join(a, &.{ base_dir, "good_ckpt" });
    defer a.free(good_dir);
    try synth.writeSyntheticDsparkDraft(a, good_dir, 64);
    const good_cfg = try DsparkConfig.load(a, good_dir);

    var ckpt = try dspark.st.Checkpoint.openDir(a, good_dir);
    defer ckpt.close();
    _ = try dspark_init.validateCheckpoint(&ckpt, good_cfg);

    // Mutate fc.weight shape -> must fail with InvalidDsparkTensorShape.
    const fc_ptr = ckpt.tensors.getPtr("fc.weight").?;
    const orig_fc = fc_ptr.*;
    fc_ptr.shape[1] -= 1;
    try std.testing.expectError(error.InvalidDsparkTensorShape, dspark_init.validateCheckpoint(&ckpt, good_cfg));
    fc_ptr.* = orig_fc;

    // Mutate fc.weight byte length -> must fail with InvalidDsparkTensorShape.
    fc_ptr.bytes = orig_fc.bytes[0 .. orig_fc.bytes.len - 2];
    try std.testing.expectError(error.InvalidDsparkTensorShape, dspark_init.validateCheckpoint(&ckpt, good_cfg));
    fc_ptr.* = orig_fc;

    // Mutate hidden_norm.weight dtype to U32 -> must return UnsupportedDsparkWeightDtype (no panic).
    const hn_ptr = ckpt.tensors.getPtr("hidden_norm.weight").?;
    const orig_hn = hn_ptr.*;
    hn_ptr.dtype = .u32;
    try std.testing.expectError(error.UnsupportedDsparkWeightDtype, dspark_init.validateCheckpoint(&ckpt, good_cfg));
    hn_ptr.* = orig_hn;
}

test "QA F4+F3: target compatibility admission and whole-model gamma 1..=8 parity" {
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

    var target = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer target.deinit();
    var drafter = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
    defer drafter.deinit();

    // Target quantized embedding rejection.
    {
        const orig_bits = target.w.embed.bits;
        target.w.embed.bits = 4;
        defer target.w.embed.bits = orig_bits;
        try std.testing.expectError(error.UnsupportedDsparkTargetEmbed, ErgoDsparkDecoder.init(a, &target, &drafter));
    }
    // Target non-Ergo arch rejection.
    {
        const orig_arch = target.c.arch;
        target.c.arch = .qwen2_dense;
        defer target.c.arch = orig_arch;
        try std.testing.expectError(error.UnsupportedDsparkTargetArch, ErgoDsparkDecoder.init(a, &target, &drafter));
    }
    // Hidden size and vocab size mismatch rejection.
    {
        const orig_h = target.c.hidden_size;
        target.c.hidden_size = 512;
        defer target.c.hidden_size = orig_h;
        try std.testing.expectError(error.DsparkHiddenSizeMismatch, ErgoDsparkDecoder.init(a, &target, &drafter));
    }
    {
        const orig_v = target.c.vocab_size;
        target.c.vocab_size = 1024;
        defer target.c.vocab_size = orig_v;
        try std.testing.expectError(error.DsparkVocabSizeMismatch, ErgoDsparkDecoder.init(a, &target, &drafter));
    }
    // Target layer ID out-of-range rejection.
    {
        const orig_id = drafter.cfg.target_layer_ids[4];
        drafter.cfg.target_layer_ids[4] = target.c.num_layers;
        defer drafter.cfg.target_layer_ids[4] = orig_id;
        try std.testing.expectError(error.InvalidDsparkTargetLayerId, ErgoDsparkDecoder.init(a, &target, &drafter));
    }
    // Target max_rows too small for block_size + 1.
    {
        const orig_mr = target.max_rows;
        target.max_rows = 8;
        defer target.max_rows = orig_mr;
        try std.testing.expectError(error.TargetMaxRowsTooSmall, ErgoDsparkDecoder.init(a, &target, &drafter));
    }

    // Whole-model greedy parity across EVERY admitted gamma in 1..=8 (verify rows 2..=9).
    const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17 };
    var ref_gen: [16]u32 = undefined;
    target.reset();
    ref_gen[0] = try target.prefill(&prompt, 32);
    for (1..ref_gen.len) |i| ref_gen[i] = try target.step(ref_gen[i - 1]);

    var dec = try ErgoDsparkDecoder.init(a, &target, &drafter);
    defer dec.deinit();
    for (1..dspark.max_block_size + 1) |g| {
        dec.draft_max_gamma = g;
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(a);
        _ = try dec.generate(&prompt, ref_gen.len, false, .{ .temperature = 0.0 }, &out, a, null, null);
        try std.testing.expectEqualSlices(u32, &ref_gen, out.items);
    }
}

test "QA F5: staged init transfers ownership once with balanced releases under failure injection" {
    const a = std.testing.allocator;

    // 1. Exhaustive pipeline failure injection across all 16 creation points (2 libs + 14 pipelines).
    const MockState = struct {
        created: usize = 0,
        fail_at: usize = 999,
        releases: [32]u32 = @splat(0),
    };
    const MockHandle = struct {
        st: *MockState,
        id: usize,
        pub fn deinit(self: @This()) void {
            self.st.releases[self.id] += 1;
        }
    };
    const MockCtx = struct {
        st: *MockState,
        pub fn compileSource(self: *@This(), _: []const u8, _: mtl.MathPrecision) !MockHandle {
            if (self.st.created == self.st.fail_at) return error.ShaderCompileFailed;
            const id = self.st.created;
            self.st.created += 1;
            return .{ .st = self.st, .id = id };
        }
        pub fn makePipeline(self: *@This(), _: MockHandle, _: []const u8) !MockHandle {
            if (self.st.created == self.st.fail_at) return error.PipelineFailed;
            const id = self.st.created;
            self.st.created += 1;
            return .{ .st = self.st, .id = id };
        }
    };

    const Bundle = dspark_init.PipelineBundle(MockHandle, MockHandle);
    for (0..16) |fail_step| {
        var st = MockState{ .fail_at = fail_step };
        var mctx = MockCtx{ .st = &st };
        try std.testing.expectError(
            if (fail_step < 2) error.ShaderCompileFailed else error.PipelineFailed,
            Bundle.compileWith(&mctx),
        );
        try std.testing.expectEqual(fail_step, st.created);
        for (0..fail_step) |id| try std.testing.expectEqual(@as(u32, 1), st.releases[id]);
        for (fail_step..16) |id| try std.testing.expectEqual(@as(u32, 0), st.releases[id]);
    }

    // Success path transfers all 16 handles with zero premature releases.
    {
        var st = MockState{ .fail_at = 999 };
        var mctx = MockCtx{ .st = &st };
        const b = try Bundle.compileWith(&mctx);
        try std.testing.expectEqual(@as(usize, 16), st.created);
        for (0..16) |id| try std.testing.expectEqual(@as(u32, 0), st.releases[id]);
        b.p_embed.deinit();
        b.p_pack_taps.deinit();
        b.p_rms_norm.deinit();
        b.p_ctx_kv.deinit();
        b.p_blk_qkv.deinit();
        b.p_attn.deinit();
        b.p_swiglu.deinit();
        b.p_markov_s1.deinit();
        b.p_markov_s2.deinit();
        b.p_conf.deinit();
        b.p_bf16_mv1.deinit();
        b.p_bf16_mvm.deinit();
        b.p_bf16_mm32.deinit();
        b.p_bf16_mm64.deinit();
        b.lin_lib.deinit();
        b.lib.deinit();
        for (0..16) |id| try std.testing.expectEqual(@as(u32, 1), st.releases[id]);
    }

    // 2. Real Metal init failure injection with FailingAllocator (exercises allocBuf bufs.append OOM + unwind).
    var ctx = synth.initTestContext(32) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    // Measure total heap allocations needed by ErgoDsparkDrafter.init, then fail on late bufs.append growth.
    var probe = std.testing.FailingAllocator.init(a, .{});
    {
        var ok_dr = try ErgoDsparkDrafter.init(probe.allocator(), &ctx, draft_dir, 128);
        ok_dr.deinit();
    }
    const total_allocs = probe.alloc_index;
    try std.testing.expect(total_allocs > 2);
    // Inject OOM at the final 3 heap allocations (including d.bufs growth inside allocBuf); assert 0 leaks.
    for (total_allocs - 3..total_allocs) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        try std.testing.expectError(error.OutOfMemory, ErgoDsparkDrafter.init(fa.allocator(), &ctx, draft_dir, 128));
    }
}
