//! Host tests for Apple9 h5 mul1 small-row Ozaki toggle, 24-cell load matrix, ALU & int64/fixup exact oracles.
const std = @import("std");
const lane = @import("exl3_lane.zig");
const xe = @import("experts_exl3.zig");
const oz_lane = @import("exl3_ozaki_lane.zig");
const oz_moe_lane = lane.ozaki_moe_lane;
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz_ms = @import("exl3_proj").exl3_ozaki_moe.small;

test "EXL3 scratch caps Apple9 h5 mul1 small-row Ozaki toggle, layout, and 3-way bake-off dispatch" {
    // Env toggle resolution + registered strict parser (unset, blank, 0, 1, and named refusal on malformed text).
    const env = @import("sys").environment;
    comptime env.registered("TF_EXL3_OZAKI_MOE_SMALL");
    try std.testing.expectEqual(@as(?bool, null), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", null, null));
    try std.testing.expectEqual(@as(?bool, null), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "", null));
    try std.testing.expectEqual(@as(?bool, false), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "0", null));
    try std.testing.expectEqual(@as(?bool, true), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "1", null));
    try std.testing.expectError(error.InvalidEnvironment, env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "2", null));
    _ = try oz_lane.readMoeSmallOverride();
    try std.testing.expect(!oz_lane.resolveMoeSmallEnabled(false, null));
    try std.testing.expect(oz_lane.resolveMoeSmallEnabled(true, null));
    try std.testing.expect(!oz_lane.resolveMoeSmallEnabled(true, false));
    try std.testing.expect(oz_lane.resolveMoeSmallEnabled(false, true));
    try std.testing.expectEqual(@as(usize, 10320), x3_oz_ms.plan_bytes);

    // Exhaustive 24-cell chip/mode load matrix (Apple9 vs Apple10+, TensorOps off/on, TF_EXL3_OZAKI_MOE_SMALL).
    for ([_]bool{ false, true }) |tu| {
        for ([_]bool{ false, true }) |en| {
            for ([_]bool{ false, true }) |to_off| {
                for ([_]?bool{ null, false, true }) |ov| {
                    const lp = oz_lane.planLoad(tu, en, to_off, ov);
                    if (!tu) {
                        try std.testing.expect(!lp.load_crt and !lp.load_b2_moe);
                        const want = ov orelse en;
                        try std.testing.expectEqual(want, lp.load_moe_small);
                        try std.testing.expectEqual(want, lp.expose_moe_small);
                    } else if (en and to_off) {
                        try std.testing.expect(lp.load_crt and lp.load_b2_moe and !lp.load_moe_small);
                        try std.testing.expectEqual(ov orelse true, lp.expose_moe_small);
                    } else {
                        try std.testing.expect(!lp.load_crt and !lp.load_b2_moe);
                        try std.testing.expectEqual(ov == true, lp.load_moe_small);
                        try std.testing.expectEqual(ov == true, lp.expose_moe_small);
                    }
                }
            }
        }
    }
    // Atomic stats counters on exl3_ozaki_moe.
    const st0 = lane.x3_oz_moe.stats();
    lane.x3_oz_moe.noteSmallHit();
    lane.x3_oz_moe.noteFallback();
    const st1 = lane.x3_oz_moe.stats();
    try std.testing.expectEqual(st0.small_hits + 1, st1.small_hits);
    try std.testing.expectEqual(st0.fallbacks + 1, st1.fallbacks);

    // Hybrid overlap scratch fit for r=1,2,4,8,9,18,21 inside DSV4.1's 34.2 MB x3 scratch; r=22 exceeds 128 slots.
    const cap_bytes: usize = 34_209_792;
    for ([_]u32{ 1, 2, 4, 8, 9, 18, 21 }) |r| {
        const lay = x3_oz_ms.scratchLayout(r, 5120, 2304, 6);
        try std.testing.expect(lay.gu_slot_off < lay.gu_ex_off and lay.gu_ex_off < lay.gu_sums_off);
        try std.testing.expect(lay.gu_sums_off < lay.dn_slot_off and lay.dn_slot_off < lay.dn_sums_off);
        try std.testing.expect(lay.dn_sums_off < lay.gu_plan_off and lay.gu_plan_off + x3_oz_ms.plan_bytes <= lay.dn_plan_off);
        try std.testing.expect(lay.dn_plan_off + x3_oz_ms.plan_bytes <= lay.total);
        try std.testing.expect(oz_moe_lane.hybridOverlapEligible(r, 5120, 2304, 6, cap_bytes));
    }
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(22, 5120, 2304, 6, cap_bytes));
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(0, 5120, 2304, 6, cap_bytes));
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(8, 5120, 2304, 6, 1024));

    // 3-way M3 Ultra bake-off dispatch matrix: Arm A (h5 MCG) vs Arm B (h5 mul1 walk) vs Arm C (h5 mul1 Ozaki).
    try std.testing.expectEqual(xe.RoutedKernelChoice.a9_h5_mcg_mma, xe.chooseRoutedKernel(.{
        .has_a9_h5 = true,
        .has_ozaki_small = true,
        .has_fast = true,
        .h5_mcg = true,
        .ozaki_mul1 = false,
        .prefer_moe128 = false,
        .rows = 8,
        .topk = 6,
    }));
    try std.testing.expectEqual(xe.RoutedKernelChoice.fast_moe_multi, xe.chooseRoutedKernel(.{
        .has_a9_h5 = true,
        .has_ozaki_small = false,
        .has_fast = true,
        .h5_mcg = false,
        .ozaki_mul1 = true,
        .prefer_moe128 = false,
        .rows = 8,
        .topk = 6,
    }));
    try std.testing.expectEqual(xe.RoutedKernelChoice.ozaki_moe_small, xe.chooseRoutedKernel(.{
        .has_a9_h5 = true,
        .has_ozaki_small = true,
        .has_fast = true,
        .h5_mcg = false,
        .ozaki_mul1 = true,
        .prefer_moe128 = false,
        .rows = 8,
        .topk = 6,
    }));
}

test "EXL3 scratch caps h5 mul1 small-row Ozaki 65536-state ALU and int64/fixup exact oracle" {
    // 65,536-state exact parity: tf_ozaki_wint_alu == mul1_w_int[mul1Sum(st)] == int(float(mul1WeightF16) * 2^17).
    var w_int: [1024]i32 = undefined;
    x3.format.buildMul1WeightInt(&w_int);
    for (0..65536) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const sum = x3.format.mul1Sum(st);
        const wf16 = x3.format.mul1WeightF16(sum);
        const alu_w = x3_oz_ms.mul1WeightIntAlu(st);
        try std.testing.expectEqual(w_int[sum], alu_w);
        try std.testing.expectEqual(alu_w, @as(i32, @intFromFloat(@as(f32, @floatCast(wf16)) * 131072.0)));
    }
    // Negative control: mutating the mul1 multiplier diverges from the exact table.
    var neg_diffs: usize = 0;
    for (0..256) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const bad_x: u32 = @as(u32, st) *% 0x83DCD12E;
        const bs = (bad_x & 0x00FF00FF) + ((bad_x >> 8) & 0x00FF00FF);
        const bad_sum: u16 = @truncate((bs *% 0x00010001) >> 16);
        if (w_int[bad_sum] != x3_oz_ms.mul1WeightIntAlu(st)) neg_diffs += 1;
    }
    try std.testing.expect(neg_diffs > 200);

    // End-to-end exact int64 dot + lossy-coordinate fixup trigger across R=1..9 on h5 mul1 trellises.
    const K: usize = 256;
    const N: usize = 32;
    const R: usize = 9;
    var prng = std.Random.DefaultPrng.init(0x02A1_5511);
    const rng = prng.random();
    var trellis: [(K / 16) * (N / 16) * 40]u16 = undefined;
    for (&trellis) |*w| w.* = rng.int(u16);
    var x_rot: [R][K]f16 = undefined;
    for (0..R) |r| for (0..K) |k| {
        x_rot[r][k] = switch (r) {
            0 => @as(f16, 0.0),
            6 => if (k == 0) @as(f16, 32768.0) else if (k == 1) @as(f16, 0.00048828125) else @as(f16, 0.0),
            7 => if (k == 0) @as(f16, 65504.0) else if (k == 1) @as(f16, 0.000091552734375) else @as(f16, 0.0),
            8 => if (k == 3) std.math.nan(f16) else @as(f16, 0.5),
            else => @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.5),
        };
    };

    // Unpack exact h5 mul1 weights via independent core unpacker AND real mul1WeightIntAlu.
    var wq: [K * N]f16 = undefined;
    x3.format.unpack(.{ .halves = 5 }, .mul1, @ptrCast(&trellis), K / 16, N / 16, &wq);
    var pl_oz: [256]x3.format.Placement = undefined;
    x3.format.tilePlacement(&pl_oz);
    var w_alu: [K * N]i32 = undefined;
    for (0..(K / 16)) |tk| for (0..(N / 16)) |tn| {
        var states: [256]u32 = undefined;
        const tile: []const i16 = @as([*]const i16, @ptrCast(&trellis))[(tk * (N / 16) + tn) * 40 ..][0..40];
        x3.format.tileStates(.{ .halves = 5 }, tile, &states);
        for (0..256) |p| w_alu[(tk * 16 + pl_oz[p].row) * N + tn * 16 + pl_oz[p].col] = x3_oz_ms.mul1WeightIntAlu(@intCast(states[p]));
    };

    var fixup_count: u32 = 0;
    var ex_arr: [R]i32 = @splat(0x7fffffff);
    var xq_all: [R][K]i32 = @splat(@splat(0));
    for (0..R) |r| {
        var amax: f32 = 0.0;
        var nonfinite = false;
        for (0..K) |k| {
            const v: f32 = @floatCast(x_rot[r][k]);
            if (!std.math.isFinite(v)) nonfinite = true else amax = @max(amax, @abs(v));
        }
        var lossy = nonfinite;
        var exr: i32 = 0;
        if (!nonfinite) {
            if (amax > 0.0) {
                const bits: u32 = @bitCast(amax);
                exr = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127 + @as(i32, @intFromBool((bits & 0x7FFFFF) != 0));
            }
            const sv: f32 = std.math.ldexp(@as(f32, 1.0), 30 - exr);
            for (0..K) |k| {
                const sc = @as(f32, @floatCast(x_rot[r][k])) * sv;
                if (@trunc(sc) != sc) {
                    lossy = true;
                    break;
                }
                xq_all[r][k] = @intFromFloat(@round(sc));
            }
        }
        if (r == 7 or r == 8) {
            try std.testing.expect(lossy); // dynamic-range and NaN rows must route to inline exact fixup
            fixup_count += 1;
            continue;
        }
        try std.testing.expect(!lossy);
        ex_arr[r] = exr;
    }
    // Verify multi32 (R=4) and multi16x2 (R=8 with mixed valid + kTfOzMsNoEx fixup slot 7) bit-exact vs FP64.
    for ([_]usize{ 4, 8 }) |job_r| {
        var valid_mask: u32 = 0;
        for (0..job_r) |r| if (ex_arr[r] != 0x7fffffff) {
            valid_mask |= (@as(u32, 1) << @intCast(r));
        };
        try std.testing.expect(valid_mask != 0);
        for (0..job_r) |r| {
            if (ex_arr[r] == 0x7fffffff) continue; // fixup slot skipped by multi loop, handled inline
            for (0..N) |col| {
                var acc_i64: i64 = 0;
                var ref_f64: f64 = 0.0;
                for (0..K) |k| {
                    acc_i64 += @as(i64, xq_all[r][k]) * @as(i64, w_alu[k * N + col]);
                    ref_f64 += @as(f64, @floatCast(x_rot[r][k])) * @as(f64, @floatCast(wq[k * N + col]));
                }
                const got_f32: f32 = std.math.ldexp(@as(f32, @floatFromInt(acc_i64)), ex_arr[r] - 47);
                const ref_f32: f32 = @floatCast(ref_f64);
                try std.testing.expectEqual(@as(u32, @bitCast(ref_f32)), @as(u32, @bitCast(got_f32)));
            }
        }
    }
    try std.testing.expectEqual(@as(u32, 2), fixup_count);
}
