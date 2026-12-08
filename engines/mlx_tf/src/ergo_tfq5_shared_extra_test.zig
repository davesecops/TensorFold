//! Preflight adversarial tests: 4-lane bf16_linear_mm FMA/add_res/strided, F16/F32 shared experts, refusal & unwind.
const std = @import("std");
const ergo = @import("ergo.zig");
const model_mod = @import("model.zig");
const shaders = @import("shaders");
const shared_test = @import("ergo_tfq5_shared_test.zig");

const f32ToBf16 = ergo.f32ToBf16;
const bf16ToF32 = ergo.bf16ToF32;

test "bf16_linear_mm matches bf16_linear_mv1 on all 4 tile lanes, add_res=1, odd K/N, and unaligned ldx/ldo" {
    var ctx = try shared_test.testContext(32);
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.affine_any, .fast);
    defer lib.deinit();
    const p_mv1 = try ctx.makePipeline(lib, "bf16_linear_mv1");
    defer p_mv1.deinit();
    const p_mm = try ctx.makePipeline(lib, "bf16_linear_mm");
    defer p_mm.deinit();

    const Case = struct { rows: u32, n: u32, k: u32, ldx: u32, ldo: u32, add_res: u32 };
    const cases = [_]Case{
        .{ .rows = 4, .n = 128, .k = 512, .ldx = 512, .ldo = 128, .add_res = 0 },
        .{ .rows = 4, .n = 128, .k = 512, .ldx = 512, .ldo = 128, .add_res = 1 },
        .{ .rows = 5, .n = 130, .k = 514, .ldx = 514, .ldo = 130, .add_res = 1 },
        .{ .rows = 4, .n = 128, .k = 128, .ldx = 130, .ldo = 134, .add_res = 1 },
    };

    for (cases) |cs| {
        const w_buf = try ctx.allocBuffer(@as(usize, cs.n) * cs.k * 2);
        defer ctx.freeBuffer(w_buf);
        const x_buf = try ctx.allocBuffer(@as(usize, cs.rows) * cs.ldx * 2);
        defer ctx.freeBuffer(x_buf);
        const y_ref = try ctx.allocBuffer(@as(usize, cs.rows) * cs.ldo * 2);
        defer ctx.freeBuffer(y_ref);
        const y_mm = try ctx.allocBuffer(@as(usize, cs.rows) * cs.ldo * 2);
        defer ctx.freeBuffer(y_mm);

        const w = w_buf.slice(u16, @as(usize, cs.n) * cs.k);
        const x = x_buf.slice(u16, @as(usize, cs.rows) * cs.ldx);
        shared_test.fillDetBf16(w, 0xBEEF01 + cs.k, 1.0);
        shared_test.fillDetBf16(x, 0xBEEF02 + cs.rows + cs.ldx, 1.0);

        // Plant genuine FP32 cancellation in ALL 4 row lanes (acc.x..w): chained fma=2.0 vs dot=0.0 (or 1.0 pairwise).
        for (0..cs.k) |k| w[k] = f32ToBf16(1.0);
        for (0..@min(cs.rows, 4)) |r| {
            const xrow = x[r * cs.ldx ..][0..cs.k];
            for (xrow) |*xv| xv.* = f32ToBf16(0.0);
            xrow[0] = f32ToBf16(16_777_216.0);
            xrow[1] = f32ToBf16(1.0);
            xrow[2] = f32ToBf16(1.0);
            xrow[3] = f32ToBf16(-16_777_216.0);
        }

        const out_elems = @as(usize, cs.rows) * cs.ldo;
        shared_test.fillDetBf16(y_ref.slice(u16, out_elems), 0xABCD01, 0.5);
        // Seed sentinel values in strided padding columns (n..ldo) to verify mm never overwrites past N.
        const sentinel: u16 = 0x5A3C;
        for (0..cs.rows) |r| {
            for (cs.n..cs.ldo) |col| y_ref.slice(u16, out_elems)[r * cs.ldo + col] = sentinel;
        }
        @memcpy(y_mm.slice(u16, out_elems), y_ref.slice(u16, out_elems));
        ctx.commitResidency();

        for (0..cs.rows) |r| {
            const mp = model_mod.AffineParams{ .rows = 1, .N = cs.n, .K = cs.k, .ldx = cs.ldx, .ldo = cs.ldo, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = cs.add_res };
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_mv1);
            enc.setBuffer(x_buf, r * @as(usize, cs.ldx) * 2, 0);
            enc.setBuffer(w_buf, 0, 1);
            enc.setBuffer(y_ref, r * @as(usize, cs.ldo) * 2, 2);
            enc.setValue(mp, 3);
            enc.dispatchGroups(.{ .width = (cs.n + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        if (cs.add_res == 0) {
            for (0..4) |r| try std.testing.expectEqual(f32ToBf16(2.0), y_ref.slice(u16, out_elems)[r * cs.ldo]);
        }

        const mp = model_mod.AffineParams{ .rows = cs.rows, .N = cs.n, .K = cs.k, .ldx = cs.ldx, .ldo = cs.ldo, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = cs.add_res };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_mm);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_mm, 0, 2);
        enc.setValue(mp, 3);
        enc.dispatchGroups(.{ .width = (cs.n + 3) / 4, .height = (cs.rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        try std.testing.expectEqualSlices(u16, y_ref.slice(u16, out_elems), y_mm.slice(u16, out_elems));
    }
}

test "Ergo shared-expert loader admits F16 and F32 dtypes matching BF16 reference" {
    const a = std.testing.allocator;
    var ctx = try shared_test.testContext(128);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);

    const names = [_]struct { sub: []const u8, mode: shared_test.SharedMode }{
        .{ .sub = "bf16", .mode = .bf16_dequant },
        .{ .sub = "f16", .mode = .f16_dequant },
        .{ .sub = "f32", .mode = .f32_dequant },
    };
    var dirs: [3][]u8 = undefined;
    for (names, 0..) |nm, i| {
        try tmp.dir.createDirPath(std.Options.debug_io, nm.sub);
        dirs[i] = try std.fs.path.join(a, &.{ base_dir, nm.sub });
        try shared_test.writeSyntheticMoeErgo(a, dirs[i], nm.mode);
    }
    defer for (dirs) |d| a.free(d);

    var m_bf = try model_mod.Model.init(a, &ctx, dirs[0], .{ .max_context = 64 });
    defer m_bf.deinit();
    var m_f16 = try model_mod.Model.init(a, &ctx, dirs[1], .{ .max_context = 64 });
    defer m_f16.deinit();
    var m_f32 = try model_mod.Model.init(a, &ctx, dirs[2], .{ .max_context = 64 });
    defer m_f32.deinit();

    const prompt = [_]u32{ 5, 17, 42, 99, 123 };
    const t_bf = try m_bf.prefill(&prompt, 64);
    const t_f16 = try m_f16.prefill(&prompt, 64);
    const t_f32 = try m_f32.prefill(&prompt, 64);
    try std.testing.expectEqual(t_bf, t_f32);
    try std.testing.expectEqual(t_bf, t_f16);
    const V = m_bf.c.vocab_size;
    // F32 holds BF16 values losslessly, so F32->BF16 transpose is bit-identical to BF16.
    try std.testing.expectEqualSlices(u16, m_bf.logits_buf.slice(u16, V), m_f32.logits_buf.slice(u16, V));
    // F16 rounds BF16 values slightly; cosine similarity against BF16 stays > 0.9999.
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..V) |i| {
        const va: f64 = bf16ToF32(m_bf.logits_buf.slice(u16, V)[i]);
        const vb: f64 = bf16ToF32(m_f16.logits_buf.slice(u16, V)[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    try std.testing.expect(dot / @sqrt(na * nb) > 0.9999);
}

test "Ergo loader refuses malformed tensors and unwinds Metal residency cleanly on error and OOM" {
    const a = std.testing.allocator;
    var ctx = try shared_test.testContext(128);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);

    const Case = struct { name: []const u8, mode: shared_test.SharedMode, expected: anyerror };
    const cases = [_]Case{
        .{ .name = "rank1d", .mode = .bad_rank_1d, .expected = error.InvalidShape },
        .{ .name = "swapped", .mode = .bad_shape_swapped, .expected = error.InvalidShape },
        .{ .name = "trunc", .mode = .bad_truncated, .expected = error.InvalidShape },
        .{ .name = "i32", .mode = .bad_dtype_i32, .expected = error.UnsupportedDType },
        .{ .name = "wqkv", .mode = .bad_wqkv_shape, .expected = error.InvalidShape },
        .{ .name = "gate_shape", .mode = .bad_gate_shape, .expected = error.InvalidShape },
        .{ .name = "gate_i32", .mode = .bad_gate_dtype_i32, .expected = error.UnsupportedDType },
        .{ .name = "tfq5_swapped", .mode = .bad_tfq5_swapped, .expected = error.InvalidShape },
        .{ .name = "padded", .mode = .bad_tfq5_padded, .expected = error.InvalidShape },
        .{ .name = "norm_shape", .mode = .bad_norm_shape, .expected = error.InvalidShape },
    };

    ctx.commitResidency();
    const baseline = ctx.residencyAllocationCount();

    for (cases) |cs| {
        try tmp.dir.createDirPath(std.Options.debug_io, cs.name);
        const d = try std.fs.path.join(a, &.{ base_dir, cs.name });
        defer a.free(d);
        try shared_test.writeSyntheticMoeErgo(a, d, cs.mode);
        try std.testing.expectError(cs.expected, model_mod.Model.init(a, &ctx, d, .{ .max_context = 64 }));
        try std.testing.expectEqual(baseline, ctx.residencyAllocationCount());
    }

    // One-caller-up OOM injection across every allocation in Model.init on a valid TFQ5-shared checkpoint.
    try tmp.dir.createDirPath(std.Options.debug_io, "good_tfq5");
    const good_dir = try std.fs.path.join(a, &.{ base_dir, "good_tfq5" });
    defer a.free(good_dir);
    try shared_test.writeSyntheticMoeErgo(a, good_dir, .tfq5_shared);

    var fail_index: usize = 0;
    var hit_oom: usize = 0;
    var reached_ok = false;
    while (fail_index < 1000) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        if (model_mod.Model.init(fa.allocator(), &ctx, good_dir, .{ .max_context = 64 })) |*m_ok| {
            var m = m_ok.*;
            m.deinit();
            try std.testing.expectEqual(baseline, ctx.residencyAllocationCount());
            reached_ok = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            hit_oom += 1;
            try std.testing.expectEqual(baseline, ctx.residencyAllocationCount());
        }
    }
    try std.testing.expect(hit_oom > 0);
    try std.testing.expect(reached_ok);

    // Clean retry on the same Metal context after repeated error & OOM unwinds.
    var m_retry = try model_mod.Model.init(a, &ctx, good_dir, .{ .max_context = 64 });
    defer {
        m_retry.deinit();
    }
    try std.testing.expect(m_retry.w.layers[1].ergo.shared_up == .tfq5);
    const tok = try m_retry.prefill(&.{ 5, 17, 42 }, 64);
    try std.testing.expect(tok < m_retry.c.vocab_size);
}

test "Ergo shared expert prefill and subsequent decode are bit-exact across chunk sizes" {
    const a = std.testing.allocator;
    var ctx = try shared_test.testContext(128);
    defer ctx.deinit();

    const prompt = [_]u32{ 210, 195, 52, 41, 234, 142, 126, 184 };
    for ([_]shared_test.SharedMode{ .bf16_dequant, .tfq5_shared }) |mode| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(path);
        try shared_test.writeSyntheticMoeErgo(a, path, mode);
        var m = try model_mod.Model.init(a, &ctx, path, .{ .max_context = 64 });
        defer m.deinit();
        try std.testing.expect(m.w.layers[1].ergo.tfq5_moe != null);
        const vocab = m.c.vocab_size;
        const pick = try m.prefill(&prompt, 1);
        const prompt_logits = try a.dupe(u16, m.logits_buf.slice(u16, vocab));
        defer a.free(prompt_logits);
        const next = try m.stepWithLogits(pick);
        const decode_logits = try a.dupe(u16, m.logits_buf.slice(u16, vocab));
        defer a.free(decode_logits);
        for ([_]u32{ 2, 3, 8 }) |chunk| {
            m.reset();
            try std.testing.expectEqual(pick, try m.prefill(&prompt, chunk));
            try std.testing.expectEqualSlices(u16, prompt_logits, m.logits_buf.slice(u16, vocab));
            try std.testing.expectEqual(next, try m.stepWithLogits(pick));
            try std.testing.expectEqualSlices(u16, decode_logits, m.logits_buf.slice(u16, vocab));
        }
    }
}

test "Ergo requires routed experts with BF16 and TFQ5 shared weights and admits a repaired checkpoint" {
    const a = std.testing.allocator;
    const io = std.Options.debug_io;
    var ctx = try shared_test.testContext(128);
    defer ctx.deinit();
    const baseline = ctx.residencyAllocationCount();
    for ([_]shared_test.SharedMode{ .bf16_dequant, .tfq5_shared }) |mode| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(path);
        try shared_test.writeSyntheticMoeErgo(a, path, mode);
        const tfq5 = @import("tfq5.zig");
        const faults = [_][2][]const u8{
            .{ tfq5.tables_filename, "absent.bin" },
            .{ "moe_L01.tffp5", "moe_L02.tffp5" },
        };
        for (faults) |names| {
            try tmp.dir.rename(names[0], tmp.dir, names[1], io);
            try std.testing.expectError(error.MissingErgoRoutedExperts, model_mod.Model.init(a, &ctx, path, .{ .max_context = 64 }));
            try std.testing.expectEqual(baseline, ctx.residencyAllocationCount());
            try tmp.dir.rename(names[1], tmp.dir, names[0], io);
            var m = try model_mod.Model.init(a, &ctx, path, .{ .max_context = 64 });
            defer m.deinit();
            try std.testing.expectEqual(@as(u32, 4), m.w.layers[1].ergo.tfq5_moe.?.num_experts);
            _ = try m.prefill(&.{ 5, 17, 42 }, 2);
        }
        try std.testing.expectEqual(baseline, ctx.residencyAllocationCount());
    }
}

test "TFQ5 lookup preserves padded generic shapes and checks logical Ergo shapes" {
    const a = std.testing.allocator;
    var ctx = try shared_test.testContext(32);
    defer ctx.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(path);
    try shared_test.writeSyntheticMoeErgo(a, path, .bad_tfq5_padded);
    var store = (try @import("tfq5.zig").Store.open(a, &ctx, path)).?;
    defer store.deinit();
    const key = "layers.1.feed_forward.shared_up_proj";
    const padded = store.find(key, 128, 256) orelse return error.MissingPaddedMatrix;
    try std.testing.expectEqual(@as(u32, 127), padded.orig_n);
    try std.testing.expect((try store.findChecked(key, 127, 256)) != null);
    try std.testing.expectError(error.InvalidShape, store.findChecked(key, 128, 256));
    try std.testing.expect(store.find(key, 126, 256) == null);
    try std.testing.expect((try store.findChecked("absent", 128, 256)) == null);
}
