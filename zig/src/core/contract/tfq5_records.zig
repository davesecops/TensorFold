//! Metal launch limits for mlx_tf TFQ5 kernels (`tfq5_gemm_bf16`, `tfq5_moe_down_rmsnorm_sum_bf16`).
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");

pub const records = [_]limits.MetalLaunch{
    .{ .name = "metal mlx_tf tfq5 tfq5_gemm_bf16", .threads = 256, .tg_memory = 20480, .m1 = 384, .m2 = 384 },
    .{ .name = "metal mlx_tf tfq5 tfq5_moe_down_rmsnorm_sum_bf16", .threads = 256, .tg_memory = 784, .m1 = 448, .m2 = 448 },
};

test "mlx_tf TFQ5 Metal launches are in the live and offline collector and fit every family" {
    for (records) |record| {
        var found: usize = 0;
        for (registry.all_metal) |active| if (std.mem.eql(u8, active.name, record.name)) {
            try std.testing.expectEqualDeep(record, active);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &.{record}, true));
        try std.testing.expect(record.m1 > 0 and record.m2 > 0);
    }
}
