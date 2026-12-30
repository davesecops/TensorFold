//! DeepSeek V4.1 LaneQ routed MoE launches (Metal 3.2 & 4.0): K-H128, planner, r{1,2,4,8} decode, MMA prefill.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_k_h128_bf16", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_plan", .threads = 1024, .tg_memory = 13056, .reserved = 1024 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w13_r1", .threads = 128, .tg_memory = 144, .reserved = 128 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w13_r2", .threads = 64, .tg_memory = 144, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w13_r4", .threads = 64, .tg_memory = 160, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w13_r8", .threads = 128, .tg_memory = 256, .reserved = 128 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w2_r1", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w2_r2", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w2_r4", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_w2_r8", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_prefill_w13_mma", .threads = 128, .tg_memory = 17536, .reserved = 128 },
    .{ .name = "dsv41 laneq3 tf_dsv41_lq3_prefill_w2_mma", .threads = 128, .tg_memory = 17536, .reserved = 128 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w13_r1", .threads = 128, .tg_memory = 16, .reserved = 128 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w13_r2", .threads = 64, .tg_memory = 144, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w13_r4", .threads = 64, .tg_memory = 160, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w13_r8", .threads = 128, .tg_memory = 256, .reserved = 128 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w2_r1", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w2_r2", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w2_r4", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_w2_r8", .threads = 64, .tg_memory = 128, .reserved = 64 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_prefill_w13_mma", .threads = 128, .tg_memory = 17536, .reserved = 128 },
    .{ .name = "dsv41 laneq26 tf_dsv41_lq26_prefill_w2_mma", .threads = 128, .tg_memory = 17536, .reserved = 128 },
};

test "the DeepSeek V4.1 LaneQ routed MoE launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
