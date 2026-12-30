//! DeepSeek V4.1 dual-layout dense MXFP4 decode: STRIPE8 GEMV (64-128 thr) and interleaved MMA (128-512 thr).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g4_r1", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g4_r2", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g16_c8_r1", .threads = 128, .tg_memory = 128, .reserved = 128 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g16_c8_r2", .threads = 128, .tg_memory = 256, .reserved = 128 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g16_c16_r1", .threads = 128, .tg_memory = 256, .reserved = 128 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx_g16_c16_r2", .threads = 128, .tg_memory = 512, .reserved = 128 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx4_4", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx16_1", .threads = 512, .tg_memory = 4096, .reserved = 512 },
    .{ .name = "dsv41 dense mx tf_dsv41_dense_mx16_2", .threads = 512, .tg_memory = 8192, .reserved = 512 },
};

test "the DeepSeek V4.1 dense MXFP4 launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
