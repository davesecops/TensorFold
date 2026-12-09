//! Ergo-dspark drafter, bf16_linear_{mm,verify_mvm}, and Ergo ring-compaction Metal launches with M1/M2 offline limits.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");

pub const records = [_]limits.MetalLaunch{
    .{ .name = "metal ergo dspark verify bf16_linear_verify_mvm", .threads = 128, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark verify bf16_linear_mm", .threads = 128, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark ring ergo_kv_compact_gather_ring", .threads = 64, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark ring ergo_kv_compact_scatter_ring", .threads = 64, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark norm ergo_embed_norm_f32_bf16", .threads = 256, .tg_memory = 32, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark norm ergo_residual_norm_f32_bf16", .threads = 256, .tg_memory = 32, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_embed_cast_bf16", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_pack_taps_bf16", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_rms_norm_bf16", .threads = 256, .tg_memory = 32, .m1 = 832, .m2 = 832 },
    .{ .name = "metal ergo dspark core dspark_swiglu_split_bf16", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_ctx_kv_norm_rope_store", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_blk_qk_norm_rope", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_block_flash_attn", .threads = 128, .tg_memory = 2080, .m1 = 928, .m2 = 928 },
    .{ .name = "metal ergo dspark core dspark_markov_step_s1", .threads = 128, .tg_memory = 2080, .m1 = 928, .m2 = 928 },
    .{ .name = "metal ergo dspark core dspark_markov_step_s2", .threads = 256, .tg_memory = 64, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark core dspark_confidence_head", .threads = 256, .tg_memory = 32, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark linear dspark_bf16_mv1", .threads = 128, .tg_memory = 0, .m1 = 768, .m2 = 768 },
    .{ .name = "metal ergo dspark linear dspark_bf16_mvm", .threads = 128, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "metal ergo dspark linear dspark_bf16_mm32_bf16", .threads = 128, .tg_memory = 5120, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark linear dspark_bf16_mm64_bf16", .threads = 128, .tg_memory = 7680, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ergo dspark linear dspark_row_sums_bf16", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
};

test "Ergo-dspark Metal launches are in the live and offline collector and fit every family" {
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
