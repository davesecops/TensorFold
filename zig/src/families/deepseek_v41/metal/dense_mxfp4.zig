//! Per-layer MXFP4 decode views. All original release projections remain valid.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const tq = @import("target_quant.zig");
const named = tq.named;
const shape = @import("fp8_mma_shape.zig");
const Ref = weights.Ref;

pub const Pipelines = struct {
    short_t4: mtl.Pipeline,
    wide_t1: mtl.Pipeline,
    wide_t2: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, @import("kernel_sources").dsv41.dense_mxfp4, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const short_t4 = try mtl.Pipeline.init(device, lib, "tf_dsv41_dense_mx4_4", false);
        errdefer short_t4.deinit();
        const wide_t1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_dense_mx16_1", false);
        errdefer wide_t1.deinit();
        return .{
            .short_t4 = short_t4,
            .wide_t1 = wide_t1,
            .wide_t2 = try mtl.Pipeline.init(device, lib, "tf_dsv41_dense_mx16_2", false),
        };
    }

    pub fn deinit(p: Pipelines) void {
        p.short_t4.deinit();
        p.wide_t1.deinit();
        p.wide_t2.deinit();
    }

    /// For grouped wo_a the scales start after *all* groups' codes.
    pub fn encode(p: Pipelines, e: mtl.ComputeEncoder, x: Ref, view: Ref, y: Ref, rows: u32, k: u32, n: u32, groups: u32) !void {
        if (groups == 0 or groups > 65535 or rows == 0 or rows > 16 or n == 0 or n % 32 != 0 or k == 0 or k % 32 != 0)
            return error.BadDenseMxShape;
        const count = try std.math.mul(u32, try std.math.mul(u32, k, n), groups);
        try shape.span(x.off, x.buf.length(), @as(usize, groups) * rows * k * 2, 4);
        try shape.span(view.off, view.buf.length(), @as(usize, count / 32) * 17, 16);
        try shape.span(y.off, y.buf.length(), @as(usize, groups) * rows * n * 2, 4);
        const total_n = @as(u64, n) * groups;
        const pipe = if (k < 2048) p.short_t4 else if (total_n < 1024) p.wide_t1 else p.wide_t2;
        const tn: u32 = if (k < 2048) 4 else if (total_n < 1024) 1 else 2;
        const threads: u32 = if (k < 2048) 128 else 512;
        e.setPipeline(pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(view.buf, view.off, 1);
        e.setBuffer(view.buf, view.off + count / 2, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue([4]u32{ k, n, rows, 0 }, 4);
        e.dispatchGroups(mtl.Size.of(n / (8 * tn), (rows + 7) / 8, groups), mtl.Size.of(threads, 1, 1));
    }
};

pub fn bytes(k: u32, n: u32) !usize {
    if (n == 0 or n % 32 != 0 or k == 0 or k % 32 != 0) return error.BadDenseMxShape;
    const count = try std.math.mul(u32, n, k);
    return @as(usize, count / 32) * 17;
}

/// Requantize one FP8 block matrix at a time. A temporary row-major QuantPair
/// never outlives its transfer to Metal fragment order.
pub fn pack(a: std.mem.Allocator, w: weights.Fp8, dst: []u8) !void {
    const size = try bytes(w.k, w.n);
    if (dst.len != size) return error.BadDenseMxSize;
    const count = @as(usize, w.k) * w.n;
    try shape.span(w.w.off, w.w.buf.length(), count, 1);
    try shape.span(w.s.off, w.s.buf.length(), count / 1024, 1);
    const codes = w.w.buf.contents()[w.w.off..][0..count];
    const scales = w.s.buf.contents()[w.s.off..][0 .. count / 1024];
    // The named helper maps invalid E4M3 to zero. Reject instead of silently
    // changing invalid tensors. Keep squared errors and log2 in normal range.
    for (scales, 0..) |sc, block| {
        if (sc >= 32 and sc <= 172) continue;
        if (sc == 255) return error.BadDenseMxScale;
        // An all-zero 32x32 block may have a placeholder exponent. The
        // named helper canonicalizes each such row to zero with scale 127.
        const group_cols = w.k / 32;
        const base = (block / group_cols) * 32 * w.k + (block % group_cols) * 32;
        for (0..32) |row| {
            for (codes[base + row * w.k ..][0..32]) |b| if ((b & 127) != 0) return error.BadDenseMxScale;
        }
    }
    for (codes) |b| if ((b & 127) == 127) return error.BadDenseMxCode;
    const pair = try named.quantFp8BlockToMxfp4(a, codes, scales, w.n, w.k);
    defer a.free(pair.w);
    defer a.free(pair.s);
    tq.interleave(pair, dst, w.n, w.k);
}

pub fn build(a: std.mem.Allocator, device: mtl.Device, l: *weights.Layer, mode: named.DenseMode) !void {
    if (mode == .off or l.x3 != null or l.tfq6 != null or l.mx_shadow != null) return;
    // Use the canonical named projection keys. Metal stores wo_a as one
    // concatenated matrix, so every group shares the same eligibility.
    const Entry = struct { key: []const u8, w: ?*weights.Fp8 };
    const entries = [_]Entry{
        .{ .key = "layer.moe.shared.w1", .w = &l.shared[0] },
        .{ .key = "layer.moe.shared.w2", .w = &l.shared[1] },
        .{ .key = "layer.moe.shared.w3", .w = &l.shared[2] },
        .{ .key = "layer.attn.wq_b", .w = &l.wq_b },
        .{ .key = "layer.attn.wo_a.0", .w = &l.wo_a },
        .{ .key = "layer.attn.wo_b", .w = &l.wo_b },
        .{ .key = "layer.attn.wq_a", .w = &l.wq_a },
        .{ .key = "layer.attn.wkv", .w = &l.wkv },
        .{ .key = "layer.attn.ix_wq_b", .w = if (l.ix_wq_b) |*v| v else null },
        .{ .key = "layer.engram.wkv", .w = if (l.engram) |*v| &v.wkv else null },
    };
    var offsets: [entries.len]?usize = @splat(null);
    var total: usize = 0;
    for (entries, 0..) |entry, i| {
        const w = entry.w orelse continue;
        if (!named.shouldDenseMxfp4For(mode, entry.key, w.n, w.k)) continue;
        offsets[i] = total;
        total = try std.math.add(usize, total, try bytes(w.k, w.n));
    }
    if (total == 0) return;
    const buf = try device.buffer(total, mtl.ResourceOptions.shared_untracked);
    errdefer buf.deinit();
    for (offsets, 0..) |off, i| {
        const start = off orelse continue;
        const w = entries[i].w.?;
        try pack(a, w.*, buf.contents()[start..][0..try bytes(w.k, w.n)]);
    }
    l.mx_shadow = buf;
    for (offsets, 0..) |off, i| {
        if (off) |start| entries[i].w.?.mx = .{ .buf = buf, .off = start };
    }
}
