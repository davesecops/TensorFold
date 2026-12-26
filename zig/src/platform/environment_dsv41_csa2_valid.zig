pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_DSV41_FAST_MMA", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_FAST_MMA", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_FP16_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_FP16_PREFILL", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CPU_AMX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CPU_AMX", .raw = "14", .n = 14 },
            .{ .name = "TF_DSV41_CPU_AMX", .raw = "40", .n = 40 },
            .{ .name = "TF_DSV41_ANE_SHARED", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_ANE_SHARED", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_BF16_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_BF16_PREFILL", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_FP4_PREFILL", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_FP4_PREFILL", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_IX_F16", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_IX_F16", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_FUSED_ATTN", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_FUSED_ATTN", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_DSPARK_HEAD_FP4", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_DSPARK_HEAD_FP4", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_FP8_DECODE", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_FP8_DECODE", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_SGMM", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_CSA2_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_IX_NAX", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_NAX_TURBO", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_NAX_TURBO", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_LBF11", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_LBF11", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_HYBRID_EXL3_DIR", .raw = "/tmp/exl3", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_SSD_GIB", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_SSD_GIB", .raw = "80", .n = 80 },
            .{ .name = "TF_DSV41_EXL3_PIN_LAYERS", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_PIN_LAYERS", .raw = "12", .n = 12 },
            .{ .name = "TF_DSV41_EXL3_HEAT", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_HEAT", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_EXL3_IO_THREADS", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_IO_THREADS", .raw = "8", .n = 8 },
            .{ .name = "TF_DSV41_EXL3_PREFILL_OVERLAP", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_PREFILL_OVERLAP", .raw = "1", .n = 1 },
            .{ .name = "TF_DSV41_EXL3_FORECAST", .raw = "0", .n = 0 },
            .{ .name = "TF_DSV41_EXL3_FORECAST", .raw = "1", .n = 1 },
        } ++ @import("environment_dsv41_valid.zig").cases(Case);
    };
}
