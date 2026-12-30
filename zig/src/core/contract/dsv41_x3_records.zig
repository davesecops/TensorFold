//! DeepSeek V4.1's EXL3 routed experts: base TwoSum (32 thr) and Apple9 h5 MCG fast MMA (128-256 thr).
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "dsv41 x3 up tf_dsv41_x3_up", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 x3 down tf_dsv41_x3_down", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 x3 act tf_dsv41_x3_act", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_moe_plan", .threads = 128, .tg_memory = 640, .reserved = 128 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_rotate_gu", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_moe_r1", .threads = 128, .tg_memory = 512, .reserved = 128 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_moe_r2_8", .threads = 128, .tg_memory = 4096, .reserved = 128 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_swiglu_prerotate", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 x3 a9h5 tf_dsv41_a9_h5_combpost", .threads = 256, .tg_memory = 4096, .reserved = 256 },
};

test "the DeepSeek V4.1 EXL3 expert launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
