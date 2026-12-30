//! Separate opt-in device tests. No checkpoint or process-wide environment changes.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const tq = pkg.weights.target_quant;
const expect = std.testing.expect;

fn widen(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn finish(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
}

test "native prompt pipelines load the relaxed projections and both expert layouts" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const fp = pkg.pipelines.fast_prefill;
    const unpack = try fp.unpacker(dev);
    defer unpack.deinit();
    const prompt = try fp.Projections.load(dev, true);
    defer prompt.deinit();
    const xm = pkg.pipelines.xmma;
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |stripe| {
        const text = try xm.source(a, if (stripe) "#define DS_STRIPE4 1\n" else "", &.{}, false);
        defer a.free(text);
        var p = try xm.Pipelines.loadSource(dev, text, false);
        defer p.deinit();
        try p.enablePrompt(a, dev, stripe, true, true);
        try expect(p.tiles_split != null);
    }
}

test "target head 1x128 FP8 and 1x32 MXFP4 basis vectors preserve clear BF16 winners across 1..16 rows" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const n = 256;
    const k = 5120;
    const w = try dev.buffer(n * k * 2, mtl.ResourceOptions.shared);
    defer w.deinit();
    const bf = w.slice(u16, n * k);
    const x = try dev.buffer(16 * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    const y = try dev.buffer(16 * n * 4 + 16, mtl.ResourceOptions.shared);
    defer y.deinit();
    const basis = [_]usize{ 0, 1, 7, 8, 15, 31, 32, 63, 95, 127, 128, 257, 1023, 2530, 5001, 5119 };
    @memset(x.slice(u16, 16 * k), 0);
    for (bf, 0..) |*b, i| {
        const r = i / k;
        const col = i % k;
        const mag = 0.75 + @as(f32, @floatFromInt((r * 13 + col * 7) % 47)) / 64.0;
        const sign: f32 = if ((r ^ col) & 1 == 0) 1 else -1;
        b.* = pkg.weights.bf16Round(sign * mag / @as(f32, @floatFromInt(1 + (r + col / 128) % 2)));
    }
    for (basis, 0..) |col, r| {
        x.slice(u16, 16 * k)[r * k + col] = 0x3f80;
        bf[((r * 47 + 31) % n) * k + col] = pkg.weights.bf16Round(3.75);
    }
    for ([_]tq.named.HeadMode{ .fp8, .mxfp4 }) |mode| {
        const h = try tq.Head.init(std.testing.allocator, dev, .{ .buf = w }, k, n, mode);
        defer h.deinit();
        var max_rel_err: f32 = 0;
        for (1..17) |rows| {
            const out = y.slice(f32, 16 * n + 4);
            @memset(out, -12345);
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            try h.encode(e, .{ .buf = x }, .{ .buf = y }, @intCast(rows));
            try finish(cb, e);
            for (basis[0..rows], 0..) |col, r| {
                var best: usize = 0;
                const got = out[r * n ..][0..n];
                for (got, 0..) |v, j| {
                    const ref = widen(bf[j * k + col]);
                    try expect(std.math.isFinite(v));
                    max_rel_err = @max(max_rel_err, @abs(v - ref) / @abs(ref));
                    if (ref > widen(bf[best * k + col])) best = j;
                }
                try std.testing.expectEqual(best, std.mem.indexOfMax(f32, got));
            }
            for (out[rows * n ..]) |v| try expect(v == -12345);
        }
        std.debug.print("target {t} maxRelErr {d:.6}\n", .{ mode, max_rel_err });
        try expect(max_rel_err <= if (mode == .fp8) @as(f32, 0.063) else 0.34);
    }
}

const mx = pkg.pipelines.dense_mx;

test "dense MXFP4 native and grouped decode match CPU dot products across 1..16 rows" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const pipes = try mx.Pipelines.load(dev);
    defer pipes.deinit();
    // K, total N, number of independent block diagonal inputs.
    for ([_][3]u32{
        .{ 4096, 8192, 1 },  .{ 4096, 8192, 8 },  .{ 8192, 5120, 1 },
        .{ 5120, 2304, 1 },  .{ 5120, 512, 1 },   .{ 5120, 1280, 1 },
        .{ 1536, 32768, 1 }, .{ 1280, 32768, 1 },
    }) |dims| try denseCase(dev, q, pipes, dims[0], dims[1], dims[2]);
}

fn denseCase(dev: mtl.Device, q: mtl.Queue, pipes: mx.Pipelines, k: u32, n: u32, groups: u32) !void {
    const a = std.testing.allocator;
    const codes = try dev.buffer(n * k, mtl.ResourceOptions.shared);
    defer codes.deinit();
    const scales = try dev.buffer(n * k / 1024, mtl.ResourceOptions.shared);
    defer scales.deinit();
    const size = try mx.bytes(k, n);
    const dest = try dev.buffer(size + 256, mtl.ResourceOptions.shared);
    defer dest.deinit();
    const x = try dev.buffer(16 * groups * k * 2 + 16, mtl.ResourceOptions.shared);
    defer x.deinit();
    const y = try dev.buffer(16 * n * 2 + 256, mtl.ResourceOptions.shared);
    defer y.deinit();
    const per = n / groups;
    const wc = codes.contents()[0 .. n * k];
    const ws = scales.contents()[0 .. n * k / 1024];
    var rng = std.Random.DefaultPrng.init(733 + k);
    const random = rng.random();
    // Exactly representable E4M3 -> E2M1. Include both signs and independent
    // exponent changes by output row and by 32-value group. The CPU uses
    // original FP8 bytes, so a bad quantizer or transpose cannot self-confirm.
    const grid = [_]u8{ 0, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c };
    for (ws) |*s| s.* = 125 + (random.int(u8) & 1);
    for (wc, 0..) |*v, i| {
        const b = random.int(u8);
        const mag = grid[b & 7];
        const shift: u8 = @intCast(((i / k + i / 32) % 3) * 8);
        v.* = (b & 128) | (mag -| shift);
    }
    // A padded zero block can carry a placeholder E8M0 code.
    ws[0] = 0;
    for (0..32) |r| @memset(wc[r * k ..][0..32], 0);
    try mx.pack(a, .{ .k = k, .n = n, .w = .{ .buf = codes }, .s = .{ .buf = scales } }, dest.contents()[256..][0..size]);
    const input = try a.alloc(u16, 16 * groups * k);
    defer a.free(input);
    for (input) |*b| b.* = if (random.boolean()) 0x3f80 else 0xbf80;
    const ref = try a.alloc(u16, 16 * n);
    defer a.free(ref);
    // Exact binary fractions keep all intermediate sums representable in FP32.
    for (0..n) |j| {
        var dots: [16]f32 = @splat(0);
        const base = (j / per) * 16 * k;
        for (0..k) |i| {
            const value = tq.named.e4m3_lut[wc[j * k + i]] * tq.named.ue8m0ToF32(ws[(j / 32) * (k / 32) + i / 32]);
            for (&dots, 0..) |*dot, r| dot.* += value * widen(input[base + r * k + i]);
        }
        for (dots, 0..) |dot, r| ref[r * n + j] = pkg.weights.bf16Round(dot);
    }
    for (1..17) |rows| {
        const x_offs: []const usize = if (rows <= 2) &.{ 0, 4 } else &.{0};
        for (x_offs) |x_off| {
            const x_pad = x_off / 2;
            const xb = x.slice(u16, 16 * groups * k + x_pad)[x_pad..];
            for (0..groups) |g| @memcpy(xb[g * rows * k ..][0 .. rows * k], input[g * 16 * k ..][0 .. rows * k]);
            const out = y.slice(u16, 16 * n + 128);
            @memset(out, 0x7fc1);
            const cb = q.commandBuffer();
            const e = cb.compute(.serial);
            try pipes.encode(e, .{ .buf = x, .off = x_off }, .{ .buf = dest, .off = 256 }, .{ .buf = y, .off = 128 }, @intCast(rows), k, per, groups);
            try finish(cb, e);
            for (0..groups) |g| for (0..rows) |r| {
                for (out[64 + (g * rows + r) * per ..][0..per], ref[r * n + g * per ..][0..per]) |got, want| {
                    try expect(widen(got) == widen(want));
                }
            };
            for (out[0..64]) |v| try expect(v == 0x7fc1);
            for (out[64 + rows * n ..]) |v| try expect(v == 0x7fc1);
        }
    }
}
