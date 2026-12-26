//! Real Metal comparisons with the compensated projection. Include both indirect job layouts.
const std = @import("std");
const mtl = @import("metal");
const ex = @import("exl3_projection.zig");
const fast = @import("exl3_fast.zig");
const sup = @import("exl3_fast_test_support.zig");

fn compare(got: mtl.Buffer, want: mtl.Buffer, count: usize) !f32 {
    const v = got.slice(f32, count);
    const w = want.slice(f32, count);
    for (v, w) |x, y| try std.testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
    const err = sup.maxRelErr(v, w);
    try std.testing.expect(err <= 1e-4);
    return err;
}

test "Apple9 routed mul1 singletons and repeated expert jobs match TwoSum" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var p = try fast.Pipelines.loadWith(device, .{ .apple9_fast = true });
    defer p.deinit();
    const k = 5120;
    const n = 256;
    const pattern = [_]u32{ 2, 0, 1, 3, 0, 2, 4, 1, 0, 2, 3, 0, 1, 3, 4, 2, 1, 3, 2, 0, 1 };
    const rows = pattern.len * 7;
    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = pattern[i % pattern.len];
    const x = try sup.makeInput(device, rows, k);
    defer x.deinit();
    const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer routes.deinit();
    @memcpy(routes.slice(u32, rows), &ids);
    const want = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer got.deinit();
    const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const desc = try device.buffer(5 * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer desc.deinit();
    var mats: [5]sup.MatrixFixture = undefined;
    var made: usize = 0;
    defer for (mats[0..made]) |m| m.deinit();
    for ([_]u16{ 5, 6, 8, 6, 5 }, 0..) |h, i| {
        mats[i] = try sup.MatrixFixture.init(device, k, n, h, .mul1, 930 + i * 17, false, i == 2);
        made += 1;
        desc.slice(ex.ExpertDescriptor, 5)[i] = try ex.descriptor(mats[i].matrix);
    }
    const experts: ex.Experts = .{ .descriptors = .{ .buffer = desc }, .count = 5, .k = k, .n = n };
    for ([_]usize{ 5, 9, 21, rows }) |count| {
        const r: ex.Rows = .{ .count = count, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (mats) |mat| ex.useMatrix(e, mat.matrix);
        try ex.encodeIndexed(&exact, e, experts, .{ .buffer = x }, .{ .buffer = want }, .{ .buffer = scratch }, r);
        e.barrier();
        try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = got }, .{ .buffer = scratch }, r, .{ .force_moe128 = false });
        try sup.complete(cb, e);
        const err = try compare(got, want, count * n);
        std.debug.print("Apple9 indexed rows={d} maxRelErr={e}\n", .{ count, err });
    }
}

test "Apple9 full prompt tile and split K rows match TwoSum" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var p = try fast.Pipelines.loadWith(device, .{ .apple9_fast = true });
    defer p.deinit();
    for ([_][4]usize{ .{ 5120, 2304, 10, 6 }, .{ 5120, 4096, 12, 16 }, .{ 256, 16384, 10, 256 } }) |shape| {
        const k, const n, const h, const rows = shape;
        const w = try sup.MatrixFixture.init(device, k, n, @intCast(h), .mul1, 713, false, false);
        defer w.deinit();
        try std.testing.expect(fast.encode.apple9Eligible(&p, w.matrix, rows));
        const x = try sup.makeInput(device, rows, k);
        defer x.deinit();
        const want = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer want.deinit();
        const got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
        defer got.deinit();
        const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
        defer scratch.deinit();
        const r: ex.Rows = .{ .count = rows, .x_stride = k, .y_stride = n, .output = .f32 };
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try ex.encode(&exact, e, w.matrix, .{ .buffer = x }, .{ .buffer = want }, .{ .buffer = scratch }, r);
        e.barrier();
        try fast.encode.encodeDense(&p, e, w.matrix, .{ .buffer = x }, .{ .buffer = got }, .{ .buffer = scratch }, r, .{});
        try sup.complete(cb, e);
        const err = try compare(got, want, rows * n);
        std.debug.print("Apple9 dense k={d} n={d} H={d} rows={d} maxRelErr={e}\n", .{ k, n, h, rows, err });
    }
}

test "Apple9 routed and dense mcg match TwoSum exact reference" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var exact = try ex.Pipelines.load(device);
    defer exact.deinit();
    var p = try fast.Pipelines.loadWith(device, .{ .apple9_fast = true });
    defer p.deinit();
    // 1. Routed mcg singletons + repeated expert jobs (H=6,8 + mixed mul1/mcg experts)
    const k = 5120;
    const n = 256;
    const pattern = [_]u32{ 2, 0, 1, 3, 0, 2, 4, 1, 0, 2, 3, 0, 1, 3, 4, 2, 1, 3, 2, 0, 1 };
    const rows = pattern.len * 7;
    var ids: [rows]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = pattern[i % pattern.len];
    const x = try sup.makeInput(device, rows, k);
    defer x.deinit();
    const routes = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer routes.deinit();
    @memcpy(routes.slice(u32, rows), &ids);
    const want = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer want.deinit();
    const got = try device.buffer(rows * n * 4, mtl.ResourceOptions.shared);
    defer got.deinit();
    const scratch = try device.buffer(try fast.scratchBytes(k, n, rows, 1), mtl.ResourceOptions.shared);
    defer scratch.deinit();
    const desc = try device.buffer(5 * @sizeOf(ex.ExpertDescriptor), mtl.ResourceOptions.shared);
    defer desc.deinit();
    var mats: [5]sup.MatrixFixture = undefined;
    var made: usize = 0;
    defer for (mats[0..made]) |m| m.deinit();
    const books = [_]ex.format.Codebook{ .mcg, .mcg, .mcg, .mul1, .mcg };
    for ([_]u16{ 6, 6, 8, 6, 6 }, 0..) |h, i| {
        mats[i] = try sup.MatrixFixture.init(device, k, n, h, books[i], 1430 + i * 17, false, i == 2);
        made += 1;
        desc.slice(ex.ExpertDescriptor, 5)[i] = try ex.descriptor(mats[i].matrix);
    }
    const experts: ex.Experts = .{ .descriptors = .{ .buffer = desc }, .count = 5, .k = k, .n = n };
    for ([_]bool{ false, true }) |wide| for ([_]usize{ 5, 9, 21, rows }) |count| {
        const r: ex.Rows = .{ .count = count, .x_stride = k, .y_stride = n, .output = .f32, .routes = .{ .ids = .{ .buffer = routes } } };
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (mats) |mat| ex.useMatrix(e, mat.matrix);
        try ex.encodeIndexed(&exact, e, experts, .{ .buffer = x }, .{ .buffer = want }, .{ .buffer = scratch }, r);
        e.barrier();
        try fast.encode.encodeIndexed(&p, e, experts, .{ .buffer = x }, .{ .buffer = got }, .{ .buffer = scratch }, r, .{ .force_moe128 = wide });
        try sup.complete(cb, e);
        const err = try compare(got, want, count * n);
        std.debug.print("Apple9 mcg indexed rows={d} moe128={} maxRelErr={e}\n", .{ count, wide, err });
    };
    // 2. Dense Apple9 mcg (rows 6, 16, 256)
    for ([_][4]usize{ .{ 5120, 2304, 6, 6 }, .{ 5120, 4096, 12, 16 }, .{ 256, 16384, 10, 256 } }) |shape| {
        const dk, const dn, const dh, const drows = shape;
        const w = try sup.MatrixFixture.init(device, dk, dn, @intCast(dh), .mcg, 819, false, false);
        defer w.deinit();
        try std.testing.expect(fast.encode.apple9Eligible(&p, w.matrix, drows));
        const dx = try sup.makeInput(device, drows, dk);
        defer dx.deinit();
        const dwant = try device.buffer(drows * dn * 4, mtl.ResourceOptions.shared);
        defer dwant.deinit();
        const dgot = try device.buffer(drows * dn * 4, mtl.ResourceOptions.shared);
        defer dgot.deinit();
        const dscratch = try device.buffer(try fast.scratchBytes(dk, dn, drows, 1), mtl.ResourceOptions.shared);
        defer dscratch.deinit();
        const r: ex.Rows = .{ .count = drows, .x_stride = dk, .y_stride = dn, .output = .f32 };
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try ex.encode(&exact, e, w.matrix, .{ .buffer = dx }, .{ .buffer = dwant }, .{ .buffer = dscratch }, r);
        e.barrier();
        try fast.encode.encodeDense(&p, e, w.matrix, .{ .buffer = dx }, .{ .buffer = dgot }, .{ .buffer = dscratch }, r, .{});
        try sup.complete(cb, e);
        const err = try compare(dgot, dwant, drows * dn);
        std.debug.print("Apple9 mcg dense k={d} n={d} H={d} rows={d} maxRelErr={e}\n", .{ dk, dn, dh, drows, err });
    }
}
