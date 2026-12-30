//! LQ26 v2 pack and routed matmul contract. No Metal device is created.
const std = @import("std");
const t = std.testing;
const Config = @import("dsv41").config.Config;
const pack = @import("weights_laneq3.zig");
const Header = pack.PackHeader;

const config = Config{ .hidden = 256, .expert_width = 128, .layers = 1, .experts = 1 };
const slab_count = 32;
const matrix = 336 * slab_count;
const tail = 16384 + 3 * matrix;
const len = tail + 4 * (17 + 17 + 33 + 2);

fn fixture() [len]u8 {
    var bytes: [len]u8 = @splat(0);
    var h = std.mem.zeroes(Header);
    h.magic = "LQ26".*;
    h.version = 2;
    h.experts = 1;
    h.hidden = 256;
    h.expert_width = 128;
    h.w13_packed_off = 16384;
    h.w13_packed_size = 2 * matrix;
    h.w13_scales_off = 16384 + 2 * matrix;
    h.w2_packed_off = h.w13_scales_off;
    h.w2_packed_size = matrix;
    h.w2_scales_off = tail;
    h.w2_scales_size = len - tail;
    h.total_file_bytes = len;
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&h));
    // Last W2 strip, two different K positions, +1 and -1.
    std.mem.writeInt(u32, bytes[len - 12 ..][0..4], 2, .little);
    std.mem.writeInt(u32, bytes[len - 8 ..][0..4], 0x3c00e000, .little);
    std.mem.writeInt(u32, bytes[len - 4 ..][0..4], 0xbc00e07f, .little);
    return bytes;
}

test "laneq26 reads canonical v2 layer with variable-length residuals" {
    const bytes = fixture();
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    const lay = try pack.validateHeader(&h, bytes.len, 0, &config);
    try t.expectEqual(matrix, lay.w13_mat_bytes);
}

fn readFixture(a: std.mem.Allocator, path: [:0]const u8) !void {
    var loaded = try pack.readValidatedCpu(a, t.io, path, 0, &config);
    defer loaded.deinit(a);
    var out: [1]pack.ExpertDesc = undefined;
    const check = @import("weights_laneq26.zig").validateTables;
    try check(&loaded.hdr, loaded.lay, loaded.payload, 4096, &out);
    try t.expectEqual(4096 + matrix, out[0].w3.q_lo);
    try t.expectEqual(4096 + 2 * matrix + 256 * slab_count, out[0].w2.q_hi_sgn);
    try t.expectEqual(4096 + 320 * slab_count, out[0].w1.row_scale);
    try t.expectEqual(4096 + 3 * matrix + 34 * 4, out[0].w2.pad0);
    try t.expectError(error.InvalidLaneQSectionSize, check(&loaded.hdr, loaded.lay, loaded.payload, std.math.maxInt(u64), &out));
}

test "laneq26 F_NOCACHE reader unwinds every allocation, rejects invalid corrections and mixed directories" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var path_buf: [1024]u8 = undefined;
    const path = try pack.Format.laneq2p6.path(&path_buf, dir, 0);
    const good = fixture();
    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(t.io, .{ .sub_path = path, .data = &good });
    try t.expectEqual(pack.Format.laneq2p6, (try pack.inspectDir(t.io, dir, &config, 0)).format);
    try t.checkAllAllocationFailures(t.allocator, readFixture, .{path});
    const bad = [_]struct { offset: usize, value: u32, err: anyerror }{
        .{ .offset = 24, .value = 1, .err = error.InvalidLaneQMode },
        .{ .offset = 32, .value = 16640, .err = error.InvalidLaneQAlignment },
        .{ .offset = 92, .value = 0xffffffff, .err = error.InvalidLaneQSectionSize },
        .{ .offset = 1088, .value = 1, .err = error.InvalidLaneQHeader },
        .{ .offset = tail, .value = 1, .err = error.InvalidLaneQResidual },
        .{ .offset = tail + 4, .value = 1, .err = error.InvalidLaneQResidual },
        .{ .offset = len - 12, .value = 3, .err = error.InvalidLaneQResidual },
        .{ .offset = len - 12, .value = 1, .err = error.InvalidLaneQResidual },
        .{ .offset = len - 4, .value = 0x7c00e07f, .err = error.InvalidLaneQResidual },
        .{ .offset = len - 4, .value = 0x3c00e080, .err = error.InvalidLaneQResidual },
        .{ .offset = len - 4, .value = 0xbc00e000, .err = error.InvalidLaneQResidual },
    };
    for (bad) |case| {
        var bytes = good;
        std.mem.writeInt(u32, bytes[case.offset..][0..4], case.value, .little);
        try cwd.writeFile(t.io, .{ .sub_path = path, .data = &bytes });
        try t.expectError(case.err, readFixture(t.allocator, path));
    }
    try cwd.writeFile(t.io, .{ .sub_path = path, .data = &good });
    try readFixture(t.allocator, path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_00.lq3", .data = &good });
    try t.expectError(error.MixedLaneQFormats, pack.validateDir(t.io, dir, &config, 0));
}
