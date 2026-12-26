//! Non-contract h5 TensorOps projection and paired tiny-EXL3 prompt checks.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ff = @import("fixture_fwd.zig");
const testing = std.testing;
const ex = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const fd = @import("exl3_proj").exl3_fast_decode;
const moe = pkg.exl3_lane.x3_to_moe;
const prompt_rows: u32 = 64;
const steps = 4;
const limit: u32 = 1280;
const prompt_opts: pkg.prompt.Opts = .{ .chunk = 64, .head_rows = 128, .taps_rows = 128, .seg_min = 2 };
fn bf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
fn toBf(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
const Projection = struct { max_abs: f64, bound: f64 };
fn projectHalves(device: mtl.Device, queue: mtl.Queue, exact: *const ex.Pipelines, tensor: *const moe.Pipelines, halves: u32, book: ex.format.Codebook, aligned4: bool, bm: u32, rows: u32, experts: u32) !Projection {
    const k = 256;
    const n = 256;
    try testing.expectEqual(bm, moe.chooseTileM(rows, experts));
    const width = ex.format.Width{ .halves = @intCast(halves) };
    const tile_bytes = width.tileWords() * 2;
    const n_stride = tile_bytes + if (aligned4) @as(usize, 0) else 2;
    const k_stride = (n / 16) * n_stride;
    const storage = (k / 16 - 1) * k_stride + (n / 16 - 1) * n_stride + tile_bytes;
    const tb = try device.buffer(storage + 16, mtl.ResourceOptions.shared);
    defer tb.deinit();
    const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
    defer su.deinit();
    const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    defer sv.deinit();
    const xb = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const picks = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer picks.deinit();
    const desc_b = try device.buffer(experts * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer desc_b.deinit();
    const y_ref = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_got = try device.buffer(rows * n * 2, mtl.ResourceOptions.shared);
    defer y_got.deinit();
    const scratch = try device.buffer(try ex.scratchBytes(k, n, rows), mtl.ResourceOptions.shared);
    defer scratch.deinit();
    var prng = std.Random.DefaultPrng.init(0x5000 + halves * 131 + bm + @intFromBool(aligned4) + 2 * @as(u64, @backingInt(book)));
    const rng = prng.random();
    for (tb.slice(u16, (storage + 16) / 2)) |*w| w.* = rng.int(u16);
    for (su.slice(u16, k)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (sv.slice(u16, n)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (xb.slice(u16, rows * k)) |*v| v.* = toBf(rng.float(f32) * 2 - 1);
    for (picks.slice(u32, rows), 0..) |*v, i| v.* = @intCast(i % experts);
    const m = ex.Matrix{
        .trellis = .{ .buffer = tb, .offset = if (aligned4) 0 else 2 },
        .suh = .{ .buffer = su },
        .svh = .{ .buffer = sv },
        .k = k,
        .n = n,
        .width = width,
        .codebook = book,
        .tile_k_stride = k_stride,
        .tile_n_stride = n_stride,
    };
    const ds = desc_b.slice(ex.ExpertDescriptor, experts);
    const one = try ex.descriptor(m);
    for (ds) |*d| d.* = one;
    const xv = ex.View{ .buffer = xb };
    const scratch_v = ex.View{ .buffer = scratch };
    const rr = ex.Rows{ .count = rows, .x_stride = k, .y_stride = n };
    const exact_pass = fixture.Pass.begin(queue);
    ex.useMatrix(exact_pass.e, m);
    try ex.encode(exact, exact_pass.e, m, xv, .{ .buffer = y_ref }, scratch_v, rr);
    try exact_pass.finish();
    const tensor_pass = fixture.Pass.begin(queue);
    for ([_]mtl.Buffer{ tb, su, sv, desc_b }) |b| tensor_pass.e.useResource(b, mtl.ResourceUsage.read);
    moe.encodeProjection(tensor, tensor_pass.e, .{ .buffer = desc_b }, .{ .buffer = picks }, xv, .{ .buffer = y_got }, rows, experts, 1, k, n, k, 0);
    try tensor_pass.finish();
    var max_abs: f64 = 0;
    var max_ref: f64 = 0;
    const got = y_got.slice(u16, rows * n);
    const want = y_ref.slice(u16, rows * n);
    for (got, want) |g, w| {
        const gf = bf16(g);
        const wf = bf16(w);
        try testing.expect(std.math.isFinite(gf) and std.math.isFinite(wf));
        max_abs = @max(max_abs, @abs(gf - wf));
        max_ref = @max(max_ref, @abs(wf));
    }
    const depth = @as(f64, @floatFromInt(k + 32));
    const u = std.math.ldexp(@as(f64, 1.0), -24);
    const gamma = depth * u / (1.0 - depth * u);
    const bound = (gamma + std.math.ldexp(@as(f64, 1.0), -7)) * @max(1.0, max_ref);
    return .{ .max_abs = max_abs, .bound = bound };
}
test "h5 tensorops projection matches exl3_projection for mul1 and mcg, aligned4 and unaligned tiles at BM16 and BM32" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try pkg.boot.openQueue(device, true);
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var tensor = try moe.Pipelines.load(device);
    defer tensor.deinit();
    for ([_]ex.format.Codebook{ .mul1, .mcg }) |book| {
        for ([_]bool{ true, false }) |aligned4| {
            for ([_]u32{ 16, 32 }) |bm| {
                const r = try projectHalves(device, queue, &exact, &tensor, 5, book, aligned4, bm, if (bm == 16) 120 else 512, if (bm == 16) 8 else 4);
                std.debug.print("PASS h5 {s} {s} BM={d}: max_abs {e:.3} higham {e:.3}\n", .{ @tagName(book), if (aligned4) "aligned4" else "unaligned", bm, r.max_abs, r.bound });
                try testing.expect(r.max_abs <= r.bound);
            }
        }
    }
}
const Run = struct {
    slot: pkg.kv.Slot,
    tail: pkg.prompt.Tail,
    p: pkg.prompt.Prompt,
    fn init(f: *ff.Fwd) !Run {
        const c = &f.r.c;
        var slot = try pkg.kv.Slot.init(f.a, f.r.device, c, limit);
        errdefer slot.deinit();
        var tail = try pkg.prompt.Tail.init(f.r.device, c, try pkg.prompt.tailRows(c, prompt_opts));
        errdefer tail.deinit();
        const p = try pkg.prompt.Prompt.init(f.r.device, c, prompt_opts, limit);
        return .{ .slot = slot, .tail = tail, .p = p };
    }
    fn deinit(r: *Run) void {
        r.p.deinit();
        r.tail.deinit();
        r.slot.deinit();
    }
};
fn env(f: *ff.Fwd, p: *const pkg.pipelines.Pipelines) pkg.prompt.Env {
    return .{ .c = &f.r.c, .p = p, .tables = &f.r.tables, .model = f.model(), .lookup = f.lookup(), .queue = f.r.queue };
}
fn decode(f: *ff.Fwd, p: *const pkg.pipelines.Pipelines, slot: *const pkg.kv.Slot, hist: []const u32, pos: u32) ![]const f32 {
    const c = &f.r.c;
    const look = c.engram_max_ngram - 1;
    try pkg.forward.prepare(&f.b, c, hist[pos..][0..1], hist[pos -| look..pos], f.lookup());
    try f.r.s.writeRows(c, pos, 1);
    var cx = f.r.ctx(slot, pos, 1);
    cx.p = p;
    const pass = fixture.Pass.begin(f.r.queue);
    try pkg.forward.encode(&cx, pass.e, f.model(), &f.b);
    try pass.finish();
    return f.b.logitsOf(c, 1);
}
fn argmax(v: []const f32) u32 {
    var best: usize = 0;
    for (v[1..], 1..) |x, i| if (x > v[best]) {
        best = i;
    };
    return @intCast(best);
}
fn finite(v: []const f32) bool {
    for (v) |x| if (!std.math.isFinite(x)) return false;
    return true;
}
fn runCase(f: *ff.Fwd, pipes: *const pkg.pipelines.Pipelines, run: *Run, hist: []u32, logits: []f32, used: []u32) !void {
    try run.p.run(env(f, pipes), &run.slot, &run.tail, hist[0..prompt_rows]);
    const c = &f.r.c;
    const v = c.vocab;
    const last = run.p.logits(c)[(run.p.head - 1) * v ..][0..v];
    try testing.expect(finite(last));
    @memcpy(logits[0..v], last);
    var next = argmax(last);
    for (0..steps) |s| {
        const pos = prompt_rows + @as(u32, @intCast(s));
        used[s] = next;
        hist[pos] = next;
        const got = try decode(f, pipes, &run.slot, hist, pos);
        try testing.expect(finite(got));
        @memcpy(logits[(s + 1) * v ..][0..v], got);
        next = argmax(got);
    }
}
test "paired tiny EXL3 prompts match with TensorOps prefill off and on, with zero MoE fallback" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    c.layers = 1;
    c.compress_ratios = pkg.host.config.Ids.of(&.{1});
    c.kv_sources = pkg.host.config.Ids.of(&.{0});
    c.index_sources = pkg.host.config.Ids.of(&.{0});
    c.candidate_source = 0;
    c.engram_layers = pkg.host.config.Ids.of(&.{});
    c.dspark_targets = pkg.host.config.Ids.of(&.{});
    const f = try ff.Fwd.initWith(a, testing.io, c, limit, 0x51);
    defer f.deinit();
    const device = f.r.device;
    if (!device.tensorUnits()) return error.SkipZigTest;
    const off_x3 = if (f.r.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    try testing.expect(off_x3.tensorops_moe == null);
    var on = try pkg.pipelines.Pipelines.loadWith(a, device, &f.r.c, .{ .prefill_tensorops = .turbo });
    defer on.deinit();
    const on_x3 = if (on.x3) |*q| q else return error.Exl3PipelinesMissing;
    try testing.expect(on_x3.tensorops_moe != null);
    const xw = f.r.layers[0].x3 orelse return error.Exl3LayerMissing;
    const tables = xw.experts;
    const descs: [*]const ex.ExpertDescriptor = @ptrCast(@alignCast(tables.gate.buf.contents() + tables.gate.off));
    const mul1: u32 = @backingInt(ex.format.Codebook.mul1);
    var seen5 = false;
    var seen6 = false;
    for (0..tables.count) |i| {
        const d = descs[i];
        if (d.halves == 5 and d.codebook == mul1) seen5 = true;
        if (d.halves == 6) seen6 = true;
    }
    try testing.expect(seen5 and seen6);
    try testing.expect(pkg.exl3_lane.canTensorOpsMoE(on_x3, tables, c.hidden, c.expert_width, c.topk, 16));
    const hist = try ff.ids(a, &f.r.c, prompt_rows + steps, 0x52);
    defer a.free(hist);
    const v = f.r.c.vocab;
    const off_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(off_logits);
    const on_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(on_logits);
    var off_used: [steps]u32 = undefined;
    var on_used: [steps]u32 = undefined;
    var off_run = try Run.init(f);
    defer off_run.deinit();
    var on_run = try Run.init(f);
    defer on_run.deinit();
    try runCase(f, &f.r.p, &off_run, hist, off_logits, &off_used);
    moe.resetStats();
    try runCase(f, &on, &on_run, hist, on_logits, &on_used);
    const stats = moe.stats();
    try testing.expect(stats.tensorops > 0);
    try testing.expectEqual(@as(u64, 0), stats.fallback);
    try testing.expect(finite(off_logits) and finite(on_logits));
    var max_abs: f64 = 0;
    var sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (off_logits, on_logits) |x, y| {
        const d = x - y;
        max_abs = @max(max_abs, @abs(d));
        sq += d * d;
        ref_sq += y * y;
    }
    const rel_rms = @sqrt(sq / @max(ref_sq, 1e-30));
    try testing.expectEqualSlices(u32, &off_used, &on_used);
    try testing.expect(max_abs <= 1e-5);
    try testing.expect(rel_rms <= 1e-6);
    std.debug.print("PASS paired prompt: h5/h6, {d} tensorops MoE, 0 fallbacks, max_abs {e:.6}, rel_rms {e:.6}\n", .{ stats.tensorops, max_abs, rel_rms });
}

test "Apple9 EXL3 SGMM MoE projection matches exl3_projection for h5/h6/h8 at BM16, BM32m and BM64m" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try pkg.boot.openQueue(device, false);
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var sgmm = try moe.Pipelines.loadSgmm(device);
    defer sgmm.deinit();
    for ([_]u32{ 5, 6, 8 }) |halves| {
        for ([_]ex.format.Codebook{ .mul1, .mcg }) |book| {
            for ([_]bool{ true, false }) |aligned4| {
                for ([_]struct { bm: u32, rows: u32, experts: u32 }{
                    .{ .bm = 16, .rows = 120, .experts = 8 },
                    .{ .bm = 32, .rows = 512, .experts = 4 },
                    .{ .bm = 64, .rows = 12352, .experts = 193 },
                }) |cfg| {
                    if (cfg.bm == 64 and !aligned4) continue;
                    const r = try projectHalves(device, queue, &exact, &sgmm, halves, book, aligned4, cfg.bm, cfg.rows, cfg.experts);
                    std.debug.print("PASS apple9 sgmm h{d} {s} {s} BM={d}: max_abs {e:.3} higham {e:.3}\n", .{ halves, @tagName(book), if (aligned4) "aligned4" else "unaligned", cfg.bm, r.max_abs, r.bound });
                    try testing.expect(r.max_abs <= r.bound);
                }
            }
        }
    }
}

test "Apple9 EXL3 sgmm_prefill dense matches exl3_projection for all fixture widths and codebooks" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try pkg.boot.openQueue(device, false);
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var fp = try x3_fast.Pipelines.loadWith(device, .{ .apple9_fast = true });
    defer fp.deinit();
    const k: u32 = 256;
    const n: u32 = 256;
    const rows: u32 = 64;
    const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
    defer su.deinit();
    const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    defer sv.deinit();
    const xb = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const y_ref = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer y_got.deinit();
    const scratch = try device.buffer(4 * 1024 * 1024, mtl.ResourceOptions.shared);
    defer scratch.deinit();
    var prng = std.Random.DefaultPrng.init(0x9191);
    const rng = prng.random();
    for (su.slice(u16, k)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (sv.slice(u16, n)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (xb.slice(u16, rows * k)) |*v| v.* = toBf(rng.float(f32) * 2 - 1);
    for (pkg.exl3_fixture.widths ++ [_]struct { u16, ex.format.Codebook }{ .{ 6, .mul1 }, .{ 10, .mul1 }, .{ 12, .mul1 } }) |wb| {
        const halves: u32 = wb[0];
        const book = wb[1];
        const width = ex.format.Width{ .halves = @intCast(halves) };
        const tile_bytes = width.tileWords() * 2;
        const k_stride = (n / 16) * tile_bytes;
        const storage = (k / 16) * k_stride;
        const tb = try device.buffer(storage, mtl.ResourceOptions.shared);
        defer tb.deinit();
        for (tb.slice(u16, storage / 2)) |*w| w.* = rng.int(u16);
        const m = ex.Matrix{
            .trellis = .{ .buffer = tb },
            .suh = .{ .buffer = su },
            .svh = .{ .buffer = sv },
            .k = k,
            .n = n,
            .width = width,
            .codebook = book,
            .tile_k_stride = k_stride,
            .tile_n_stride = tile_bytes,
        };
        for ([_]u32{ 1, 2, 4, 5, 6, 8, 9, 16, 32, 64 }) |r| {
            const rr = ex.Rows{ .count = r, .x_stride = k, .y_stride = n, .output = .f32 };
            const p1 = fixture.Pass.begin(queue);
            try ex.encode(&exact, p1.e, m, .{ .buffer = xb }, .{ .buffer = y_ref }, .{ .buffer = scratch }, rr);
            try p1.finish();
            const p2 = fixture.Pass.begin(queue);
            try x3_fast.encode.encodeDense(&fp, p2.e, m, .{ .buffer = xb }, .{ .buffer = y_got }, .{ .buffer = scratch }, rr, .{});
            try p2.finish();
            var max_abs: f64 = 0;
            var max_ref: f64 = 0;
            for (y_got.slice(f32, r * n), y_ref.slice(f32, r * n)) |g, w| {
                max_abs = @max(max_abs, @abs(g - w));
                max_ref = @max(max_ref, @abs(w));
            }
            const rel = max_abs / @max(max_ref, 1e-6);
            std.debug.print("PASS sgmm_dense h{d} {s} r={d}: max_abs {e:.3} rel {e:.3}\n", .{ halves, @tagName(book), r, max_abs, rel });
            try testing.expect(rel <= 1e-5);
        }
    }
}

test "Apple9 EXL3 fast FMA decode matches TwoSum fast decode on r1/r2/r4 and out_r1/r2/r4" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try pkg.boot.openQueue(device, false);
    defer queue.deinit();
    var exact_proj = try ex.Pipelines.load(device);
    defer exact_proj.deinit();
    var ref_fd = try fd.Pipelines.load(device);
    defer ref_fd.deinit();
    var fma_fd = try fd.Pipelines.loadFastFma(device);
    defer fma_fd.deinit();
    const k: u32 = 512;
    const n: u32 = 512;
    const max_r: u32 = 6;
    const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
    defer su.deinit();
    const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
    defer sv.deinit();
    const xb = try device.buffer(max_r * k * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const y_ref = try device.buffer(max_r * n * 4, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_fma = try device.buffer(max_r * n * 4, mtl.ResourceOptions.shared);
    defer y_fma.deinit();
    const scratch = try device.buffer(max_r * n * 4 + 4096, mtl.ResourceOptions.shared);
    defer scratch.deinit();
    var prng = std.Random.DefaultPrng.init(0x7a11);
    const rng = prng.random();
    for (su.slice(u16, k)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (sv.slice(u16, n)) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    for (xb.slice(u16, max_r * k)) |*v| v.* = toBf(rng.float(f32) * 2 - 1);
    for ([_]u32{ 6, 8, 10, 12 }) |halves| {
        const width = ex.format.Width{ .halves = @intCast(halves) };
        const tile_bytes = width.tileWords() * 2;
        const k_stride = (n / 16) * tile_bytes;
        const storage = (k / 16) * k_stride;
        const tb = try device.buffer(storage, mtl.ResourceOptions.shared);
        defer tb.deinit();
        for (tb.slice(u16, storage / 2)) |*w| w.* = rng.int(u16);
        const m = ex.Matrix{
            .trellis = .{ .buffer = tb },
            .suh = .{ .buffer = su },
            .svh = .{ .buffer = sv },
            .k = k,
            .n = n,
            .width = width,
            .codebook = .mul1,
            .tile_k_stride = k_stride,
            .tile_n_stride = tile_bytes,
        };
        for ([_]u32{ 1, 2, 4, 6 }) |rows| {
            for ([_]bool{ false, true }) |fused| {
                const p_ref = fixture.Pass.begin(queue);
                if (fused)
                    try fd.encodeOut(&ref_fd, p_ref.e, m, .{ .buffer = xb }, .{ .buffer = y_ref }, rows, true, true)
                else
                    try fd.encode(&ref_fd, &exact_proj, p_ref.e, m, .{ .buffer = xb }, .{ .buffer = y_ref }, .{ .buffer = scratch }, rows, true);
                try p_ref.finish();
                const p_fma = fixture.Pass.begin(queue);
                if (fused)
                    try fd.encodeOut(&fma_fd, p_fma.e, m, .{ .buffer = xb }, .{ .buffer = y_fma }, rows, true, true)
                else
                    try fd.encode(&fma_fd, &exact_proj, p_fma.e, m, .{ .buffer = xb }, .{ .buffer = y_fma }, .{ .buffer = scratch }, rows, true);
                try p_fma.finish();
                var max_abs: f64 = 0;
                var max_ref: f64 = 0;
                for (y_fma.slice(f32, rows * n), y_ref.slice(f32, rows * n)) |g, w| {
                    try testing.expect(std.math.isFinite(g) and std.math.isFinite(w));
                    max_abs = @max(max_abs, @abs(g - w));
                    max_ref = @max(max_ref, @abs(w));
                }
                const rel = max_abs / @max(max_ref, 1e-6);
                try testing.expect(rel <= 1e-5);
            }
        }
        std.debug.print("PASS apple9 fma_decode h{d}: r1/r2/r4 + out_r1/r2/r4 rel <= 1e-5\n", .{halves});
    }
}

test "paired tiny EXL3 prompt + decode matches with apple9_fast off vs on, zero MoE fallback" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    c.layers = 1;
    c.compress_ratios = pkg.host.config.Ids.of(&.{1});
    c.kv_sources = pkg.host.config.Ids.of(&.{0});
    c.index_sources = pkg.host.config.Ids.of(&.{0});
    c.candidate_source = 0;
    c.engram_layers = pkg.host.config.Ids.of(&.{});
    c.dspark_targets = pkg.host.config.Ids.of(&.{});
    const f = try ff.Fwd.initWith(a, testing.io, c, limit, 0x51);
    defer f.deinit();
    const device = f.r.device;
    if (device.tensorUnits()) return error.SkipZigTest;
    var on = try pkg.pipelines.Pipelines.loadWith(a, device, &f.r.c, .{ .exl3_fast = true, .apple9_fast = true });
    defer on.deinit();
    var sgmm_only = try pkg.pipelines.Pipelines.loadWith(a, device, &f.r.c, .{ .exl3_fast = false, .apple9_fast = true });
    defer sgmm_only.deinit();
    const on_x3 = if (on.x3) |*q| q else return error.Exl3PipelinesMissing;
    try testing.expect(on_x3.apple9_fast);
    try testing.expect(on_x3.tensorops_moe != null);
    const hist = try ff.ids(a, &f.r.c, prompt_rows + steps, 0x52);
    defer a.free(hist);
    const v = f.r.c.vocab;
    const off_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(off_logits);
    const on_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(on_logits);
    const sgmm_logits = try a.alloc(f32, (steps + 1) * v);
    defer a.free(sgmm_logits);
    var off_used: [steps]u32 = undefined;
    var on_used: [steps]u32 = undefined;
    var sgmm_used: [steps]u32 = undefined;
    var off_run = try Run.init(f);
    defer off_run.deinit();
    var on_run = try Run.init(f);
    defer on_run.deinit();
    var sgmm_run = try Run.init(f);
    defer sgmm_run.deinit();
    try runCase(f, &f.r.p, &off_run, hist, off_logits, &off_used);
    try runCase(f, &sgmm_only, &sgmm_run, hist, sgmm_logits, &sgmm_used);
    moe.resetStats();
    try runCase(f, &on, &on_run, hist, on_logits, &on_used);
    const stats = moe.stats();
    try testing.expect(stats.tensorops > 0);
    try testing.expectEqual(@as(u64, 0), stats.fallback);
    try testing.expect(finite(off_logits) and finite(on_logits) and finite(sgmm_logits));
    var sgmm_sq: f64 = 0;
    var sgmm_ref: f64 = 0;
    for (off_logits, sgmm_logits) |x, y| {
        const d = x - y;
        sgmm_sq += d * d;
        sgmm_ref += y * y;
    }
    const sgmm_rel = @sqrt(sgmm_sq / @max(sgmm_ref, 1e-30));
    var max_abs: f64 = 0;
    var sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (off_logits, on_logits) |x, y| {
        const d = x - y;
        max_abs = @max(max_abs, @abs(d));
        sq += d * d;
        ref_sq += y * y;
    }
    const rel_rms = @sqrt(sq / @max(ref_sq, 1e-30));
    std.debug.print("Apple9 paired EXL3 prompt+decode: {d} sgmm MoE, 0 fallbacks, sgmm_rel {e:.6}, full max_abs {e:.6}, rel_rms {e:.6}\n", .{ stats.tensorops, sgmm_rel, max_abs, rel_rms });
    try testing.expectEqualSlices(u32, &off_used, &sgmm_used);
    try testing.expectEqualSlices(u32, &off_used, &on_used);
    try testing.expect(sgmm_rel <= 1e-5);
    try testing.expect(rel_rms <= 1e-2);
    std.debug.print("PASS Apple9 argmax {d}/{d} {any} vs {any}\n", .{ steps, steps, off_used, on_used });
}

test "Apple9 whole projections including head transforms match TwoSum at Flash dimensions" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try pkg.boot.openQueue(device, false);
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var v1 = try fd.Pipelines.loadFastFma(device);
    defer v1.deinit();
    var v2 = try x3_fast.Pipelines.loadWith(device, .{ .apple9_fast = true });
    defer v2.deinit();
    var prng = std.Random.DefaultPrng.init(0xa90e);
    const rng = prng.random();
    const max_rows = 8;
    for ([_][3]usize{ .{ 5120, 2304, 10 }, .{ 1536, 32768, 10 }, .{ 8192, 5120, 10 }, .{ 5120, 129280, 12 } }) |dims| {
        const k, const n, const h = dims;
        const tb = try device.buffer(k * n * h / 16, mtl.ResourceOptions.shared);
        defer tb.deinit();
        const su = try device.buffer(k * 2, mtl.ResourceOptions.shared);
        defer su.deinit();
        const sv = try device.buffer(n * 2, mtl.ResourceOptions.shared);
        defer sv.deinit();
        const xb = try device.buffer(k * max_rows * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const want = try device.buffer(n * max_rows * 4, mtl.ResourceOptions.shared);
        defer want.deinit();
        const got = try device.buffer(n * max_rows * 4, mtl.ResourceOptions.shared);
        defer got.deinit();
        const sc = try device.buffer(try ex.scratchBytes(k, n, max_rows), mtl.ResourceOptions.shared);
        defer sc.deinit();
        rng.bytes(tb.slice(u8, tb.length()));
        for (su.slice(f16, k)) |*v| v.* = @floatCast(rng.float(f32) * 2 - 1);
        for (sv.slice(f16, n)) |*v| v.* = @floatCast(rng.float(f32) * 2 - 1);
        for (xb.slice(u16, k * max_rows)) |*v| v.* = toBf(rng.float(f32) * 2 - 1);
        const m: ex.Matrix = .{
            .k = k,
            .n = n,
            .trellis = .{ .buffer = tb },
            .suh = .{ .buffer = su },
            .svh = .{ .buffer = sv },
            .width = .{ .halves = @intCast(h) },
            .codebook = .mul1,
        };
        const x: ex.View = .{ .buffer = xb };
        const y: ex.View = .{ .buffer = got };
        const scratch: ex.View = .{ .buffer = sc };
        for ([_]u32{ 1, 2, 4, 5, 6, 8 }) |rows| {
            const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32 };
            const ref = fixture.Pass.begin(queue);
            try ex.encode(&exact, ref.e, m, x, .{ .buffer = want }, scratch, r);
            try ref.finish();
            var ms = [2]f64{ 1e9, 1e9 };
            for (0..8) |_| {
                for (0..2) |i| {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = queue.commandBuffer();
                    const e = cb.compute(.concurrent);
                    if (i == 0)
                        try fd.encodeHybrid(&v1, &exact, e, m, x, y, scratch, rows, true, true)
                    else
                        try x3_fast.encode.encodeDense(&v2, e, m, x, y, scratch, r, .{});
                    e.end();
                    cb.commit();
                    cb.wait();
                    try testing.expect(cb.failure() == null);
                    ms[i] = @min(ms[i], cb.gpuSeconds() * 1e3);
                }
            }
            var abs: f32 = 0;
            var mag: f32 = 0;
            for (got.slice(f32, n * rows), want.slice(f32, n * rows)) |g, w| {
                try testing.expect(std.math.isFinite(g) and std.math.isFinite(w));
                abs = @max(abs, @abs(g - w));
                mag = @max(mag, @abs(w));
            }
            try testing.expect(abs / mag <= 1e-4);
            std.debug.print("Apple9 whole {d}x{d} H={d} r={d} v1={d:.4} v2={d:.4} ms maxRelErr={e}\n", .{ k, n, h, rows, ms[0], ms[1], abs / mag });
        }
    }
}
