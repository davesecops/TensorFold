//! Per-layer MXFP4 decode views (STRIPE8 coalesced layout, bit-plane E2M1 GEMV/MMA). Release projections stay valid.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const tq = @import("target_quant.zig");
const named = tq.named;
const shape = @import("fp8_mma_shape.zig");
const Ref = weights.Ref;

pub const Kernel = enum(u8) {
    g4_r1,
    g4_r2,
    g4_r3,
    g4_r4,
    g16_c8_r1,
    g16_c8_r2,
    g16_c8_r3,
    g16_c8_r4,
    g16_c16_r1,
    g16_c16_r2,
    g16_c16_r3,
    g16_c16_r4,
    m4_c32_r8,
    m4_c32_r16,
    m16_c8_r8,
    m16_c8_r16,
    m16_c16_r8,
    m16_c16_r16,
    m16_c32_r8,

    pub fn symbol(k: Kernel) [:0]const u8 {
        return switch (k) {
            .g4_r1 => "tf_dsv41_dense_mx_g4_r1",
            .g4_r2 => "tf_dsv41_dense_mx_g4_r2",
            .g4_r3 => "tf_dsv41_dense_mx_g4_r3",
            .g4_r4 => "tf_dsv41_dense_mx_g4_r4",
            .g16_c8_r1 => "tf_dsv41_dense_mx_g16_c8_r1",
            .g16_c8_r2 => "tf_dsv41_dense_mx_g16_c8_r2",
            .g16_c8_r3 => "tf_dsv41_dense_mx_g16_c8_r3",
            .g16_c8_r4 => "tf_dsv41_dense_mx_g16_c8_r4",
            .g16_c16_r1 => "tf_dsv41_dense_mx_g16_c16_r1",
            .g16_c16_r2 => "tf_dsv41_dense_mx_g16_c16_r2",
            .g16_c16_r3 => "tf_dsv41_dense_mx_g16_c16_r3",
            .g16_c16_r4 => "tf_dsv41_dense_mx_g16_c16_r4",
            .m4_c32_r8 => "tf_dsv41_dense_mx_m4_c32_r8",
            .m4_c32_r16 => "tf_dsv41_dense_mx_m4_c32_r16",
            .m16_c8_r8 => "tf_dsv41_dense_mx_m16_c8_r8",
            .m16_c8_r16 => "tf_dsv41_dense_mx_m16_c8_r16",
            .m16_c16_r8 => "tf_dsv41_dense_mx_m16_c16_r8",
            .m16_c16_r16 => "tf_dsv41_dense_mx_m16_c16_r16",
            .m16_c32_r8 => "tf_dsv41_dense_mx_m16_c32_r8",
        };
    }
};

const kernel_count = @typeInfo(Kernel).@"enum".field_names.len;

pub const Dispatch = struct {
    kernel: Kernel,
    kc: u32,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    threads: u32,
};

/// Select exact base logical KC (4 if K < 2048 else 16) and regime kernel (GEMV for 1..4 16B-aligned X, MMA otherwise).
pub fn planDispatch(rows: u32, k: u32, n: u32, groups: u32, x_align16: bool) !Dispatch {
    if (groups == 0 or groups > 65535 or rows == 0 or rows > 16 or n == 0 or n % 32 != 0 or k == 0 or k % 32 != 0)
        return error.BadDenseMxShape;
    _ = try std.math.mul(u32, try std.math.mul(u32, k, n), groups);
    const total_n = @as(u64, n) * groups;
    const kc: u32 = if (k < 2048) 4 else 16;
    if (rows <= 4 and x_align16) {
        if (kc == 4) {
            const kern: Kernel = switch (rows) {
                1 => .g4_r1,
                2 => .g4_r2,
                3 => .g4_r3,
                else => .g4_r4,
            };
            return .{ .kernel = kern, .kc = kc, .grid_x = n / 32, .grid_y = 1, .grid_z = groups, .threads = 64 };
        }
        if (total_n <= 1536) {
            const kern: Kernel = switch (rows) {
                1 => .g16_c8_r1,
                2 => .g16_c8_r2,
                3 => .g16_c8_r3,
                else => .g16_c8_r4,
            };
            return .{ .kernel = kern, .kc = kc, .grid_x = n / 8, .grid_y = 1, .grid_z = groups, .threads = 128 };
        }
        const kern: Kernel = switch (rows) {
            1 => .g16_c16_r1,
            2 => .g16_c16_r2,
            3 => .g16_c16_r3,
            else => .g16_c16_r4,
        };
        return .{ .kernel = kern, .kc = kc, .grid_x = n / 16, .grid_y = 1, .grid_z = groups, .threads = 128 };
    }
    const wide_r = rows > 8;
    if (kc == 4) {
        return .{ .kernel = if (wide_r) .m4_c32_r16 else .m4_c32_r8, .kc = kc, .grid_x = n / 32, .grid_y = 1, .grid_z = groups, .threads = 128 };
    }
    if (total_n <= 1536) {
        return .{ .kernel = if (wide_r) .m16_c8_r16 else .m16_c8_r8, .kc = kc, .grid_x = n / 8, .grid_y = 1, .grid_z = groups, .threads = 512 };
    }
    if (total_n <= 6144 or wide_r) {
        return .{ .kernel = if (wide_r) .m16_c16_r16 else .m16_c16_r8, .kc = kc, .grid_x = n / 16, .grid_y = 1, .grid_z = groups, .threads = 512 };
    }
    return .{ .kernel = .m16_c32_r8, .kc = kc, .grid_x = n / 32, .grid_y = 1, .grid_z = groups, .threads = 256 };
}

pub fn PipelinesOf(comptime M: type) type {
    const BufRef = if (M == mtl) Ref else struct { buf: M.Buffer, off: usize = 0 };
    return struct {
        pipes: [kernel_count]M.Pipeline,

        pub fn load(device: M.Device) !@This() {
            return loadSource(device, @import("kernel_sources").dsv41.dense_mxfp4);
        }

        pub fn loadSource(device: M.Device, source: []const u8) !@This() {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var pipes: [kernel_count]M.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (pipes[0..made]) |pipe| pipe.deinit();
            inline for (std.enums.values(Kernel), 0..) |k, i| {
                pipes[i] = try M.Pipeline.init(device, lib, k.symbol(), false);
                made += 1;
            }
            return .{ .pipes = pipes };
        }

        pub fn deinit(p: @This()) void {
            for (p.pipes) |pipe| pipe.deinit();
        }

        /// For grouped wo_a the scales start after *all* groups' codes.
        pub fn encode(p: @This(), e: M.ComputeEncoder, x: BufRef, view: BufRef, y: BufRef, rows: u32, k: u32, n: u32, groups: u32) !void {
            const plan = try planDispatch(rows, k, n, groups, (x.off % 16) == 0);
            const count = try std.math.mul(u32, try std.math.mul(u32, k, n), groups);
            try shape.span(x.off, x.buf.length(), @as(usize, groups) * rows * k * 2, 4);
            try shape.span(view.off, view.buf.length(), @as(usize, count / 32) * 17, 16);
            try shape.span(y.off, y.buf.length(), @as(usize, groups) * rows * n * 2, 4);
            e.setPipeline(p.pipes[@backingInt(plan.kernel)]);
            e.setBuffer(x.buf, x.off, 0);
            e.setBuffer(view.buf, view.off, 1);
            e.setBuffer(view.buf, view.off + count / 2, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue([4]u32{ k, n, rows, 0 }, 4);
            e.dispatchGroups(M.Size.of(plan.grid_x, plan.grid_y, plan.grid_z), M.Size.of(plan.threads, 1, 1));
        }
    };
}

pub const Pipelines = PipelinesOf(mtl);

pub fn bytes(k: u32, n: u32) !usize {
    if (n == 0 or n % 32 != 0 or k == 0 or k % 32 != 0) return error.BadDenseMxShape;
    const count = try std.math.mul(u32, n, k);
    return @as(usize, count / 32) * 17;
}

/// Transpose row-major 1x32 MXFP4 pairs into STRIPE8 blocks: [N/8, G, 8] uint4 codes then [N/8, G, 8] E8M0 scales.
pub fn packStripe8(pair: named.QuantPair, dst: []u8, n: usize, k: usize) void {
    std.debug.assert(n > 0 and n % 8 == 0 and k > 0 and k % 32 == 0);
    std.debug.assert(pair.w.len == n * k / 2 and pair.s.len == n * k / 32 and dst.len >= pair.w.len + pair.s.len);
    const Job = struct {
        pair: named.QuantPair,
        dst: []u8,
        groups: usize,

        fn run(j: @This(), start: usize, end: usize) void {
            const w_len = j.pair.w.len;
            for (start..end) |tile| {
                const col0 = tile * 8;
                for (0..j.groups) |g| {
                    const blk = (tile * j.groups + g) * 8;
                    for (0..8) |sub| {
                        const src_blk = (col0 + sub) * j.groups + g;
                        @memcpy(j.dst[(blk + sub) * 16 ..][0..16], j.pair.w[src_blk * 16 ..][0..16]);
                        j.dst[w_len + blk + sub] = j.pair.s[src_blk];
                    }
                }
            }
        }
    };
    const tiles = n / 8;
    const job: Job = .{ .pair = pair, .dst = dst, .groups = k / 32 };
    const workers = @min(tiles, 16);
    var threads: [16]?std.Thread = @splat(null);
    for (1..workers) |i| threads[i] = std.Thread.spawn(.{}, Job.run, .{ job, tiles * i / workers, tiles * (i + 1) / workers }) catch null;
    job.run(0, tiles / workers);
    for (1..workers) |i| if (threads[i]) |t| t.join() else job.run(tiles * i / workers, tiles * (i + 1) / workers);
}

/// Validate and requantize raw FP8 block slices into STRIPE8 MXFP4 decode storage.
pub fn packRaw(a: std.mem.Allocator, codes: []const u8, scales: []const u8, k: u32, n: u32, dst: []u8) !void {
    const size = try bytes(k, n);
    if (dst.len != size) return error.BadDenseMxSize;
    const count = @as(usize, k) * n;
    if (codes.len != count or scales.len != count / 1024) return error.BadDenseMxSize;
    // Reject invalid E4M3 NaN codes and out-of-range scales on non-zero 32x32 blocks.
    for (scales, 0..) |sc, block| {
        if (sc >= 32 and sc <= 172) continue;
        if (sc == 255) return error.BadDenseMxScale;
        const group_cols = k / 32;
        const base = (block / group_cols) * 32 * k + (block % group_cols) * 32;
        for (0..32) |row| {
            for (codes[base + row * k ..][0..32]) |b| if ((b & 127) != 0) return error.BadDenseMxScale;
        }
    }
    for (codes) |b| if ((b & 127) == 127) return error.BadDenseMxCode;
    const pair = try named.quantFp8BlockToMxfp4(a, codes, scales, n, k);
    defer a.free(pair.w);
    defer a.free(pair.s);
    packStripe8(pair, dst, n, k);
}

/// Requantize one FP8 block matrix at a time into STRIPE8 decode storage.
pub fn pack(a: std.mem.Allocator, w: weights.Fp8, dst: []u8) !void {
    const size = try bytes(w.k, w.n);
    if (dst.len != size) return error.BadDenseMxSize;
    const count = @as(usize, w.k) * w.n;
    try shape.span(w.w.off, w.w.buf.length(), count, 1);
    try shape.span(w.s.off, w.s.buf.length(), count / 1024, 1);
    const codes = w.w.buf.contents()[w.w.off..][0..count];
    const scales = w.s.buf.contents()[w.s.off..][0 .. count / 1024];
    try packRaw(a, codes, scales, w.k, w.n, dst);
}

pub fn build(a: std.mem.Allocator, device: mtl.Device, l: *weights.Layer, mode: named.DenseMode) !void {
    if (mode == .off or l.x3 != null or l.tfq6 != null or l.mx_shadow != null) return;
    // Metal stores wo_a as one concatenated matrix, so every group shares the same eligibility.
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
