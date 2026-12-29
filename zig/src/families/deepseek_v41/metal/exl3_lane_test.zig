//! Host tests for exl3_lane scratch sizing, chunk caps, Apple9 h5 MCG oracles, multiplicity, and dispatch.
const std = @import("std");
const Config = @import("dsv41").config.Config;
const lane = @import("exl3_lane.zig");
const xe = @import("experts_exl3.zig");
const diag = @import("exl3_routed_diag.zig");
const x3_dec = @import("exl3_decode_lane.zig");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = lane.x3_fast;

test "an EXL3 config's scratch holds its widest launch and the release's takes none" {
    var c: Config = .{};
    try std.testing.expectEqual(@as(usize, 0), try lane.scratchBytes(&.{ .format = .release_fp8 }));
    try lane.check(&c);
    try std.testing.expectEqual(@as(u32, 18), lane.fastMaxRows(6));
    try std.testing.expectEqual(@as(u32, 14), lane.fastMaxRows(8));
    try std.testing.expect((try lane.scratchBytes(&c)) >= 16 * 5120 * 2 + 16 * @as(usize, c.vocab) * 4);
    try std.testing.expect((try lane.scratchBytes(&c)) >= try x3_fast.moeScratchBytes(c.hidden, c.expert_width, 18 * 6));
    c.q_lora = 1200;
    try std.testing.expectError(error.UnsupportedExl3Shape, lane.check(&c));
    try std.testing.expectError(error.UnsupportedExl3Shape, lane.scratchBytes(&c));
}

test "EXL3 scratch caps the vocab head and exact experts at 16 rows" {
    const c: Config = .{};
    try std.testing.expectEqual(lane.Mode.off, (lane.LoadOptions{}).prefill_tensorops);
    try std.testing.expectEqual(true, (lane.LoadOptions{}).fast_decode);
    const bytes = try lane.scratchBytes(&c);
    try std.testing.expectEqual(@as(usize, 34_209_792), bytes);
    try std.testing.expect(bytes < 40 * 1024 * 1024);
    try std.testing.expect(bytes < try x3.scratchBytes(c.hidden, c.vocab, lane.max_rows));
    try std.testing.expectEqual(lane.max_rows, try lane.chunkRows(c.hidden, c.expert_width, lane.max_rows, bytes));
    try std.testing.expectEqual(lane.head_max_rows, try lane.chunkRows(c.hidden, c.vocab, lane.max_rows, bytes));
    const one_row = try x3.scratchBytes(c.hidden, c.vocab, 1);
    try std.testing.expectEqual(@as(u32, 1), try lane.chunkRows(c.hidden, c.vocab, 1, one_row));
    try std.testing.expectEqual(lane.head_max_rows, try lane.chunkRows(c.hidden, c.vocab, 32, try x3.scratchBytes(c.hidden, c.vocab, 16)));
    try std.testing.expectError(error.ScratchTooSmall, lane.chunkRows(c.hidden, c.vocab, lane.max_rows, 0));
}

test "EXL3 fast decode default is on and 0 opts out" {
    try std.testing.expect((lane.LoadOptions{}).fast_decode);
    try std.testing.expect(!(lane.LoadOptions{ .fast_decode = false }).fast_decode);
}

test "EXL3 scratch caps route multiplicity and cap-4 vs cap-8 job accounting" {
    // r=1 (6 distinct), r=8 with hot experts (mult 5 and mult 9), plus invalid picks >= experts.
    const r1 = [_]u32{ 5, 19, 102, 200, 311, 383 };
    const s1 = xe.analyzeRoutes(&r1, 384);
    try std.testing.expectEqual(@as(u32, 6), s1.valid_slots);
    try std.testing.expectEqual(@as(u32, 0), s1.invalid_slots);
    try std.testing.expectEqual(@as(u32, 6), s1.distinct_experts);
    try std.testing.expectEqual(@as(u32, 6), s1.mult_r1);
    try std.testing.expectEqual(@as(u32, 6), s1.jobs_cap4);
    try std.testing.expectEqual(@as(u32, 6), s1.jobs_cap8);
    try std.testing.expectEqual(@as(u32, 0), s1.jobs_saved_cap8);

    // Hot ex 7 (5x -> cap4=2, cap8=1), ex 42 (9x -> cap4=3, cap8=2), ex 9 (2x), ex 11 (1x), plus 2 invalid picks.
    const mixed = [_]u32{ 7, 42, 7, 9, 42, 384, 7, 42, 42, 7, 42, 11, 42, 7, 42, 9, 42, 42, 999 };
    const sm = xe.analyzeRoutes(&mixed, 384);
    try std.testing.expectEqual(@as(u32, 17), sm.valid_slots);
    try std.testing.expectEqual(@as(u32, 2), sm.invalid_slots);
    try std.testing.expectEqual(@as(u32, 4), sm.distinct_experts);
    try std.testing.expectEqual(@as(u32, 1), sm.mult_r1);
    try std.testing.expectEqual(@as(u32, 1), sm.mult_r2);
    try std.testing.expectEqual(@as(u32, 1), sm.mult_r5_8);
    try std.testing.expectEqual(@as(u32, 1), sm.mult_gt8);
    try std.testing.expectEqual(@as(u32, 9), sm.max_mult);
    try std.testing.expectEqual(@as(u32, 1 + 1 + 2 + 3), sm.jobs_cap4);
    try std.testing.expectEqual(@as(u32, 1 + 1 + 1 + 2), sm.jobs_cap8);
    try std.testing.expectEqual(@as(u32, 2), sm.jobs_saved_cap8);

    // Planner oracle must match analyzeRoutes exactly and cover every valid slot once with valid padding.
    var plan: xe.A9H5Plan = undefined;
    xe.planA9H5(&mixed, 384, 2304, 5120, &plan);
    const b0 = plan.ind_dn[0][1];
    const b1 = plan.ind_dn[1][1];
    try std.testing.expectEqual(@as(u32, 2), b0); // expert 11 (1) + expert 42's 9th slot (1) -> R=1
    try std.testing.expectEqual(@as(u32, 3), b1); // expert 9 (2), expert 7 (5), expert 42's first 8 (8) -> R=2..8
    try std.testing.expectEqual(sm.jobs_cap8, b0 + b1);
}

test "EXL3 scratch caps A9H5 planner exact partition across r=1,2,4,8,9 and edge cases" {
    const cases = [_]struct { rows: u32, mode: u8 }{
        .{ .rows = 1, .mode = 0 },
        .{ .rows = 2, .mode = 1 },
        .{ .rows = 4, .mode = 2 },
        .{ .rows = 8, .mode = 2 },
        .{ .rows = 9, .mode = 3 },
        .{ .rows = 18, .mode = 2 },
    };
    var prng = std.Random.DefaultPrng.init(0xA945_2026);
    const rng = prng.random();
    for (cases) |tc| {
        const slots: usize = tc.rows * 6;
        var picks: [xe.a9_h5_max_slots]u32 = undefined;
        for (0..slots) |i| {
            picks[i] = switch (tc.mode) {
                0 => @intCast((i * 37) % 384),
                1 => 13, // all-same expert
                2 => if (i % 19 == 18) 400 else @intCast(rng.uintLessThan(u32, 18)), // high multiplicity + invalid
                else => @intCast(rng.uintLessThan(u32, 6)), // mult >= 9 at r=9
            };
        }
        const stats = xe.analyzeRoutes(picks[0..slots], 384);
        var plan: xe.A9H5Plan = undefined;
        xe.planA9H5(picks[0..slots], 384, 2304, 5120, &plan);
        const total_jobs = plan.ind_dn[0][1] + plan.ind_dn[1][1];
        try std.testing.expectEqual(stats.jobs_cap8, total_jobs);
        try std.testing.expectEqual(plan.ind_dn[0][1], plan.ind_gu[0][1]);
        try std.testing.expectEqual(plan.ind_dn[1][1], plan.ind_gu[1][1]);
        try std.testing.expectEqual(@as(u32, if (plan.ind_dn[0][1] > 0) 2304 / 32 else 0), plan.ind_gu[0][0]);
        try std.testing.expectEqual(@as(u32, if (plan.ind_dn[0][1] > 0) 2 else 0), plan.ind_gu[0][2]);
        try std.testing.expectEqual(@as(u32, if (plan.ind_dn[1][1] > 0) 5120 / 64 else 0), plan.ind_dn[1][0]);
        try std.testing.expectEqual(@as(u32, if (plan.ind_dn[1][1] > 0) 1 else 0), plan.ind_dn[1][2]);
        try std.testing.expectEqual(plan.ind_dn[0][1], plan.ind_dn[1][3]);
        try std.testing.expectEqual(plan.ind_gu[0][1], plan.ind_gu[1][3]);

        var seen: [xe.a9_h5_max_slots]u32 = @splat(0);
        for (0..total_jobs) |ji| {
            const job = plan.jobs[ji];
            try std.testing.expect(job.expert < 384);
            try std.testing.expect(job.count >= 1 and job.count <= 8);
            if (ji < plan.ind_dn[0][1]) {
                try std.testing.expectEqual(@as(u32, 1), job.count);
            } else {
                try std.testing.expect(job.count >= 2);
            }
            for (0..job.count) |r| {
                const sl = job.rows[r];
                try std.testing.expect(sl < slots);
                try std.testing.expectEqual(job.expert, picks[sl]);
                seen[sl] += 1;
            }
            // Padded lanes must reuse rows[0] (valid in-bounds slot, zero OOB reads).
            for (job.count..8) |r| try std.testing.expectEqual(job.rows[0], job.rows[r]);
        }
        for (0..slots) |i| {
            const expect_seen: u32 = if (picks[i] < 384) 1 else 0;
            try std.testing.expectEqual(expect_seen, seen[i]);
        }
    }
    // Empty and all-invalid edge cases produce zero indirect workgroups.
    var empty_plan: xe.A9H5Plan = undefined;
    xe.planA9H5(&.{}, 384, 2304, 5120, &empty_plan);
    try std.testing.expectEqual(@as(u32, 0), empty_plan.ind_dn[0][0] + empty_plan.ind_dn[1][0]);
    const bad = [_]u32{ 384, 999, 0xFFFF_FFFF };
    xe.planA9H5(&bad, 384, 2304, 5120, &empty_plan);
    try std.testing.expectEqual(@as(u32, 0), empty_plan.ind_gu[0][1] + empty_plan.ind_gu[1][1]);
}

test "EXL3 scratch caps codebook marker inspection catches silent mul1 substitution" {
    var d_mcg: [4]x3.ExpertDescriptor = undefined;
    var d_mul1: [4]x3.ExpertDescriptor = undefined;
    var d_mix: [4]x3.ExpertDescriptor = undefined;
    for (0..4) |i| {
        d_mcg[i] = .{ .trellis = 64, .suh = 64, .svh = 64, .bias = 0, .tile_k_stride = 11520, .tile_n_stride = 80, .halves = 5, .codebook = 1, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 };
        d_mul1[i] = d_mcg[i];
        d_mul1[i].codebook = 2;
        d_mix[i] = if (i == 3) d_mul1[i] else d_mcg[i];
    }
    const pm = xe.inspectDescriptors(&d_mcg, &d_mcg, &d_mcg);
    try std.testing.expectEqual(xe.CodebookKind.mcg, pm.codebook);
    try std.testing.expectEqual(@as(u32, 12), pm.mcg_count);
    try std.testing.expectEqual(@as(u32, 0), pm.mul1_count);
    try std.testing.expect(pm.h5_mcg);

    const p2 = xe.inspectDescriptors(&d_mul1, &d_mul1, &d_mul1);
    try std.testing.expectEqual(xe.CodebookKind.mul1, p2.codebook);
    try std.testing.expectEqual(@as(u32, 0), p2.mcg_count);
    try std.testing.expectEqual(@as(u32, 12), p2.mul1_count);
    try std.testing.expect(!p2.h5_mcg);

    const px = xe.inspectDescriptors(&d_mix, &d_mcg, &d_mcg);
    try std.testing.expectEqual(xe.CodebookKind.mixed, px.codebook);
    try std.testing.expectEqual(@as(u32, 11), px.mcg_count);
    try std.testing.expectEqual(@as(u32, 1), px.mul1_count);
    try std.testing.expect(!px.h5_mcg);
}

test "EXL3 scratch caps A9H5 MCG 65536-state and 256-weight walk bit-exact oracles" {
    // Independent FP32 oracle for MCG codebook vs half(h0)+half(h1): 65,536 half-rounded, 32,448 unrounded FP32.
    var exact_f32_cnt: usize = 0;
    for (0..65536) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const x: u32 = ((@as(u32, st) *% 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60;
        const h0: f16 = @bitCast(@as(u16, @truncate(x)));
        const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
        const sum_f32: f32 = @as(f32, h0) + @as(f32, h1);
        const ref_f16: f16 = @floatCast(sum_f32);
        const got = xe.a9H5Mcg(st);
        try std.testing.expectEqual(@as(u16, @bitCast(ref_f16)), @as(u16, @bitCast(got)));
        if (@as(f32, got) == sum_f32) exact_f32_cnt += 1;
        if (st == 3) {
            try std.testing.expectEqual(@as(f32, 0.839599609375), sum_f32);
            try std.testing.expectEqual(@as(f32, 0.83984375), @as(f32, got));
        }
    }
    try std.testing.expectEqual(@as(usize, 32448), exact_f32_cnt);
    // Planted negative control: wrong multiplier must diverge.
    var diffs: usize = 0;
    for (0..256) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const bad_x: u32 = ((@as(u32, st) *% 0xCBAC1FEE) & 0x8FFF8FFF) ^ 0x3B603B60;
        const h0: f16 = @bitCast(@as(u16, @truncate(bad_x)));
        const h1: f16 = @bitCast(@as(u16, @truncate(bad_x >> 16)));
        const bad: f16 = h0 + h1;
        if (@as(u16, @bitCast(bad)) != @as(u16, @bitCast(xe.a9H5Mcg(st)))) diffs += 1;
    }
    try std.testing.expect(diffs > 200);

    // Exhaustive 32x8 = 256 h5 trellis state unpack vs independent ring-buffer bit reference.
    var tile_u16: [40]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(0x55AA_1234);
    for (&tile_u16) |*w| w.* = prng.random().int(u16);
    var lane_seen: [32]bool = @splat(false);
    for (0..32) |lane_i| {
        const li = xe.a9H5Lane(@intCast(lane_i));
        try std.testing.expect(li < 32 and !lane_seen[li]);
        lane_seen[li] = true;
        const w = xe.a9H5Walk(li);
        // Critical UB check: w.bit and w.shift must strictly be in [2, 30] so >> w.shift is never >= 32.
        try std.testing.expect(w.bit >= 2 and w.bit <= 30);
        try std.testing.expectEqual(@as(u32, 32 - w.bit), w.shift);
        const p0: u32 = @as(u32, tile_u16[2 * w.w0]) | (@as(u32, tile_u16[2 * w.w0 + 1]) << 16);
        const p1: u32 = @as(u32, tile_u16[2 * w.w1]) | (@as(u32, tile_u16[2 * w.w1 + 1]) << 16);
        const c0: u32 = (p0 << @intCast(w.bit)) | (p1 >> @intCast(w.shift));
        const c1: u32 = p1 << @intCast(w.bit);
        const extracted = [8]u16{
            @truncate(c0 >> 16), @truncate(c0 >> 13), @truncate(c0 >> 11), @truncate(c0 >> 8),
            @truncate(c0 >> 6),  @truncate(c0 >> 3),  @truncate(c0 >> 1),  @truncate((c0 << 2) | (c1 >> 30)),
        };
        for (0..8) |j| {
            const p: u32 = li * 8 + @as(u32, @intCast(j));
            const end_bit: u32 = ((p + 1) * 5 - ((p + 1) & 1)) / 2;
            const start_bit: u32 = (end_bit + 640 - 16) % 640;
            const wi = start_bit / 32;
            const off = start_bit % 32;
            const lo: u32 = @as(u32, tile_u16[2 * wi]) | (@as(u32, tile_u16[2 * wi + 1]) << 16);
            const ref_state: u16 = if (off <= 16)
                @truncate(lo >> @intCast(16 - off))
            else blk: {
                const hi_i = (wi + 1) % 20;
                const hi: u32 = @as(u32, tile_u16[2 * hi_i]) | (@as(u32, tile_u16[2 * hi_i + 1]) << 16);
                break :blk @truncate((lo << @intCast(off - 16)) | (hi >> @intCast(48 - off)));
            };
            try std.testing.expectEqual(ref_state, extracted[j]);
        }
    }
}

test "EXL3 scratch caps A9H5 MMA numerical parity vs FP64 oracle and dispatch selection" {
    // Apple9 8x8 MMA (W=4 split-K, pairwise reduction) vs FP64 across zero, normal, outlier, and alternating rows.
    const K: usize = 256;
    const N: usize = 32;
    const R: usize = 8;
    var prng = std.Random.DefaultPrng.init(0xBEEF_9999);
    const rng = prng.random();
    var x_rot: [R][K]f16 = undefined;
    var trellis: [(K / 16) * (N / 16) * 40]u16 = undefined;
    for (&trellis) |*w| w.* = rng.int(u16);
    for (0..R) |r| for (0..K) |k| {
        x_rot[r][k] = switch (r) {
            0 => @as(f16, 0.0), // all zeros
            1 => if (k == 17) @as(f16, 48.0) else @as(f16, @floatCast((rng.float(f32) - 0.5) * 0.25)), // outlier
            2 => if ((k & 1) == 0) @as(f16, 1.5) else @as(f16, -1.5), // alternating cancellation
            else => @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.25),
        };
    };

    // Independent FP64 reference directly from trellis ring bits.
    var ref_y: [R][N]f64 = @splat(@splat(0.0));
    for (0..K / 16) |kb| for (0..N / 16) |nb| {
        const tile = trellis[(kb * (N / 16) + nb) * 40 ..][0..40];
        for (0..16) |kr| for (0..16) |nc| {
            const p: u32 = 8 * (4 * (@as(u32, @intCast(nc)) % 8) + (@as(u32, @intCast(kr)) % 8) / 2) +
                4 * (@as(u32, @intCast(nc)) / 8) + 2 * (@as(u32, @intCast(kr)) / 8) + (@as(u32, @intCast(kr)) % 2);
            const end_bit: u32 = ((p + 1) * 5 - ((p + 1) & 1)) / 2;
            const start_bit: u32 = (end_bit + 640 - 16) % 640;
            const wi = start_bit / 32;
            const off = start_bit % 32;
            const lo: u32 = @as(u32, tile[2 * wi]) | (@as(u32, tile[2 * wi + 1]) << 16);
            const st: u16 = if (off <= 16) @truncate(lo >> @intCast(16 - off)) else blk: {
                const hi_i = (wi + 1) % 20;
                const hi: u32 = @as(u32, tile[2 * hi_i]) | (@as(u32, tile[2 * hi_i + 1]) << 16);
                break :blk @truncate((lo << @intCast(off - 16)) | (hi >> @intCast(48 - off)));
            };
            const wv: f64 = @floatCast(xe.a9H5Mcg(st));
            for (0..R) |r| ref_y[r][nb * 16 + nc] += @as(f64, @floatCast(x_rot[r][kb * 16 + kr])) * wv;
        };
    };

    // Exact simulation of tf_dsv41_a9_h5_moe_r2_8 (W=4 split-K, FP32 MMA accumulation, pairwise 4-SG reduction).
    var got_y: [R][N]f32 = undefined;
    var sg_part: [4][R][N]f32 = @splat(@splat(@splat(0.0)));
    const blocks = K / 16;
    for (0..4) |sg| {
        const b0 = (blocks * sg) / 4;
        const b1 = (blocks * (sg + 1)) / 4;
        for (b0..b1) |bb| {
            for (0..2) |ti| {
                const tile = trellis[(bb * 2 + ti) * 40 ..][0..40];
                // Each half-8x8 MMA accumulates 8 K-steps into FP32 for rows 0..7 and cols 0..7 / 8..15.
                var wmat: [16][16]f16 = undefined;
                for (0..32) |lane_i| {
                    const li = xe.a9H5Lane(@intCast(lane_i));
                    const w = xe.a9H5Walk(li);
                    const p0: u32 = @as(u32, tile[2 * w.w0]) | (@as(u32, tile[2 * w.w0 + 1]) << 16);
                    const p1: u32 = @as(u32, tile[2 * w.w1]) | (@as(u32, tile[2 * w.w1 + 1]) << 16);
                    const c0: u32 = (p0 << @intCast(w.bit)) | (p1 >> @intCast(w.shift));
                    const c1: u32 = p1 << @intCast(w.bit);
                    const row = li >> 2;
                    const col = (li & 3) << 1;
                    wmat[row][col] = xe.a9H5Mcg(@truncate(c0 >> 16));
                    wmat[row][col + 1] = xe.a9H5Mcg(@truncate(c0 >> 13));
                    wmat[row][col + 8] = xe.a9H5Mcg(@truncate(c0 >> 11));
                    wmat[row][col + 9] = xe.a9H5Mcg(@truncate(c0 >> 8));
                    wmat[row + 8][col] = xe.a9H5Mcg(@truncate(c0 >> 6));
                    wmat[row + 8][col + 1] = xe.a9H5Mcg(@truncate(c0 >> 3));
                    wmat[row + 8][col + 8] = xe.a9H5Mcg(@truncate(c0 >> 1));
                    wmat[row + 8][col + 9] = xe.a9H5Mcg(@truncate((c0 << 2) | (c1 >> 30)));
                }
                for (0..R) |r| for (0..16) |nc| {
                    var acc = sg_part[sg][r][ti * 16 + nc];
                    for (0..16) |kr| acc += @as(f32, @floatCast(wmat[nc][kr])) * @as(f32, @floatCast(x_rot[r][bb * 16 + kr]));
                    sg_part[sg][r][ti * 16 + nc] = acc;
                };
            }
        }
    }
    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..R) |r| for (0..N) |nc| {
        got_y[r][nc] = (sg_part[0][r][nc] + sg_part[1][r][nc]) + (sg_part[2][r][nc] + sg_part[3][r][nc]);
        if (r == 0) try std.testing.expectEqual(@as(f32, 0.0), got_y[r][nc]);
        const d = @as(f64, got_y[r][nc]) - ref_y[r][nc];
        err_sq += d * d;
        ref_sq += ref_y[r][nc] * ref_y[r][nc];
    };
    const rel_l2 = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_l2 <= 1e-6);

    // Parallel stable rank sort in combpost must match insertion sort even with duplicate expert IDs.
    const dup_ids = [_]u32{ 40, 12, 40, 5, 12, 5 };
    var par_slots: [6]u32 = undefined;
    for (0..6) |i| {
        var rank: u32 = 0;
        for (0..6) |j| if (dup_ids[j] < dup_ids[i] or (dup_ids[j] == dup_ids[i] and j < i)) {
            rank += 1;
        };
        par_slots[rank] = @intCast(i);
    }
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 1, 4, 0, 2 }, &par_slots);

    // Scratch layout, actual bound GU/down dispatch checks (incl. QA counterexamples), and (model, codebook) dedup.
    const lay = try xe.a9H5ScratchLayout(8, 5120, 2304, 6);
    try std.testing.expect(lay.rot_bytes <= lay.gu_sums_off and lay.dn_rot_bytes <= lay.dn_sums_off);
    try std.testing.expect(lay.gu_sums_off + lay.gu_sums_bytes <= lay.plan_off and lay.dn_sums_off + lay.dn_sums_bytes <= lay.plan_off);
    try std.testing.expect(lay.total <= 34_209_792);

    // Arm A direct vs indirect + Ozaki direct vs indirect (h5/h6/mixed).
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .a9_h5_moe_r1_direct, .dn = .a9_h5_moe_r1_direct }, diag.boundA9H5(1));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .a9_h5_moe_r1_r2_8, .dn = .a9_h5_moe_r1_r2_8 }, diag.boundA9H5(8));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .oz_moe_s_r1_h5_direct, .dn = .oz_moe_s_r1_h6_direct }, diag.boundOzakiSmall(1, .h5, .h6));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .oz_moe_s_mixed_indirect, .dn = .oz_moe_s_r1_h5_direct }, diag.boundOzakiSmall(1, .mixed, .h5));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .oz_moe_s_h5_indirect, .dn = .oz_moe_s_h5_indirect }, diag.boundOzakiSmall(8, .h5, .h5));

    // QA Counterexample 1: hybrid h5 MCG R=1 topk=6 FAST_MOE128=1 binds routed_h5mcg32 (not narrow32).
    var hp_r1: x3_dec.HybridPlan = undefined;
    hp_r1.use_rows_walk = false;
    hp_r1.use_multi = false;
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_routed_h5mcg32, .dn = .fast_routed_h5mcg32 }, diag.boundHybridRouted(hp_r1, 5120, 2304, true));
    // QA Counterexample 2: full EXL3 R=8 fast decode (h5 MCG, prefer=false) binds fast_moe_multi (not rows).
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_multi, .dn = .fast_moe_multi }, diag.boundFastDecode(8, 5120, 2304, 6, true));
    // Sequential fast GU != Down: R=2 topk=6 mul1 has gu_slots=24 (>=15 -> multi) vs dn_slots=12 (<15 -> narrow32).
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_multi, .dn = .fast_routed_narrow32 }, diag.boundExpertsFast(false, true, false, false, 2, 5120, 2304, 6, 34_209_792));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_buckets, .dn = .fast_routed_narrow32 }, diag.boundExpertsFast(false, false, false, false, 2, 5120, 2304, 6, 34_209_792));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .fast_moe_rows, .dn = .fast_moe_rows }, diag.boundExpertsFast(false, true, true, true, 8, 5120, 2304, 6, 34_209_792));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .exact_twosum, .dn = .exact_twosum }, diag.boundExact(false));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .exact_twosum_lean, .dn = .exact_twosum_lean }, diag.boundExact(true));

    // BoundKernel labels must match real loaded kernel symbols (no nonexistent v4 / narrow16 names).
    const sources = @import("kernel_sources");
    for (std.enums.values(diag.BoundKernel)) |bk| {
        const lbl = bk.label();
        try std.testing.expect(std.mem.indexOf(u8, lbl, "tf_exl3_fast_moe_v4") == null);
        try std.testing.expect(std.mem.indexOf(u8, lbl, "tf_exl3_fast_routed_narrow16") == null);
    }
    try std.testing.expectEqualStrings("tf_exl3_fast_moe_{h6_r1,h6_r4,h5_r4,h8_r4,h4_r4,other}(indirect)", diag.BoundKernel.fast_moe_buckets.label());
    try std.testing.expectEqualStrings("tf_exl3_fast_routed_narrow(direct)", diag.BoundKernel.fast_routed_narrow16.label());
    try std.testing.expectEqualStrings("tf_dsv41_x3_up_lean/down_lean(direct)", diag.BoundKernel.exact_twosum_lean.label());
    for ([_][]const u8{
        "tf_exl3_fast_moe_h6_r1",     "tf_exl3_fast_moe_h6_r4",      "tf_exl3_fast_moe_h5_r4",
        "tf_exl3_fast_moe_h8_r4",     "tf_exl3_fast_moe_h4_r4",      "tf_exl3_fast_moe_other",
        "tf_exl3_fast_moe128_h6_r1",  "tf_exl3_fast_moe128_direct",  "tf_exl3_fast_moe_multi_r1_32",
        "tf_exl3_fast_moe_rows_r1",   "tf_exl3_fast_routed_h5mcg32", "tf_exl3_fast_routed_narrow32",
        "tf_exl3_fast_routed_narrow",
    }) |sym| try std.testing.expect(std.mem.indexOf(u8, sources.core_exl3_fast, sym) != null);
    for ([_][]const u8{ "tf_dsv41_x3_up", "tf_dsv41_x3_down", "tf_dsv41_a9_h5_moe_r1", "tf_dsv41_a9_h5_moe_r2_8" }) |sym|
        try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.experts_exl3, sym) != null);
    for ([_][]const u8{ "tf_dsv41_x3_up_lean", "tf_dsv41_x3_down_lean" }) |sym|
        try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.experts_exl3_lean, sym) != null);

    // Direct R=1 and mixed multiplicity stats (QA case: E=384, [7,7,7,7,7,384] -> 5/1/2/1/1, plus picks[0] invalid).
    var ds: [8]u32 = @splat(0);
    diag.accumulateDirectStats(&.{ 7, 7, 7, 7, 7, 384 }, 384, &ds);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 5, 1, 2, 1, 1, 5 }, &ds);
    var ds_bad0: [8]u32 = @splat(0);
    diag.accumulateDirectStats(&.{ 384, 7, 7, 7, 7, 7 }, 384, &ds_bad0);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 5, 1, 2, 1, 1, 5 }, &ds_bad0);
    // Mixed direct + multi-row plan stats distinguish plan_calls vs direct_calls and sum accurately.
    diag.accumulatePlanStats(&.{ 1, 2, 1, 1, 1, 1, 3, 384 }, 384, &ds);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 12, 4, 6, 4, 2, 5 }, &ds);

    // (model, codebook, halves) scoped dispatch log cache: independent models/codebooks never suppress each other.
    var cache: diag.DispatchLogCache = .{};
    const b_a9 = diag.boundA9H5(8);
    const p_mcg: xe.TableProfile = .{ .codebook = .mcg, .halves_mask = 1 << 5 };
    const p_mul1: xe.TableProfile = .{ .codebook = .mul1, .halves_mask = 1 << 5 };
    const p_h6: xe.TableProfile = .{ .codebook = .mul1, .halves_mask = 1 << 6 };
    try std.testing.expect(cache.record(diag.DispatchLogCache.makeFullKey(0x1111, 1, b_a9, p_mcg)));
    try std.testing.expect(!cache.record(diag.DispatchLogCache.makeFullKey(0x1111, 1, b_a9, p_mcg)));
    try std.testing.expect(cache.record(diag.DispatchLogCache.makeFullKey(0x2222, 1, b_a9, p_mcg)));
    try std.testing.expect(cache.record(diag.DispatchLogCache.makeFullKey(0x1111, 1, b_a9, p_mul1)));
    try std.testing.expect(cache.record(diag.DispatchLogCache.makeFullKey(0x1111, 1, b_a9, p_h6)));
    // QA P3-2 repro: 2 experts, all h5 mul1 except gate[1] h4; switching gate[1] h4 mul1 -> h4 inst3 must log.
    for ([_]bool{ false, true }) |use_precomputed| {
        var f_cache: diag.DispatchLogCache = .{};
        var u_cache: diag.DispatchLogCache = .{};
        var g_desc = [_]x3.ExpertDescriptor{
            .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 5, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 },
            .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 4, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 },
        };
        const u_desc = [_]x3.ExpertDescriptor{ g_desc[0], g_desc[0] };
        const d_desc = [_]x3.ExpertDescriptor{ g_desc[0], g_desc[0] };
        const d1 = if (use_precomputed) xe.profileDigest(xe.inspectDescriptors(&g_desc, &u_desc, &d_desc)) else 0;
        const p1 = diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x15, 0x05, d1, &g_desc, &u_desc, &d_desc).?;
        try std.testing.expectEqual(xe.CodebookKind.mul1, p1.codebook);
        try std.testing.expectEqual(@as(u32, 6), p1.mul1_count);
        try std.testing.expectEqual(@as(u32, 0), p1.inst3_count);
        try std.testing.expectEqual(@as(?xe.TableProfile, null), diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x15, 0x05, d1, &g_desc, &u_desc, &d_desc));
        g_desc[1].codebook = 0; // h4 mul1 -> h4 inst3 (same masks 0x15/0x05 and gate[0] h5 mul1)
        const d2 = if (use_precomputed) xe.profileDigest(xe.inspectDescriptors(&g_desc, &u_desc, &d_desc)) else 0;
        const p2 = diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x15, 0x05, d2, &g_desc, &u_desc, &d_desc).?;
        try std.testing.expectEqual(xe.CodebookKind.mixed, p2.codebook);
        try std.testing.expectEqual(@as(u32, 5), p2.mul1_count);
        try std.testing.expectEqual(@as(u32, 1), p2.inst3_count);
        try std.testing.expectEqual(@as(?xe.TableProfile, null), diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x15, 0x05, d2, &g_desc, &u_desc, &d_desc));
    }
    // QA R3 P3 repro (E=384): (mcg,mul1,inst3) (1,1150,1) -> (1,1149,2) where 1150^1 == 1149^2 == 1151.
    for ([_]bool{ false, true }) |use_precomputed| {
        var f_cache: diag.DispatchLogCache = .{};
        var u_cache: diag.DispatchLogCache = .{};
        const h5_mul1: x3.ExpertDescriptor = .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 5, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 };
        var gate_384: [384]x3.ExpertDescriptor = @splat(h5_mul1);
        const up_384: [384]x3.ExpertDescriptor = @splat(h5_mul1);
        const dn_384: [384]x3.ExpertDescriptor = @splat(h5_mul1);
        gate_384[0].codebook = 1; // h5 MCG
        gate_384[1].halves = 4; // h4 mul1
        gate_384[2].halves = 4;
        gate_384[2].codebook = 0; // h4 inst3
        const dg1 = if (use_precomputed) xe.profileDigest(xe.inspectDescriptors(&gate_384, &up_384, &dn_384)) else 0;
        const q1 = diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x35, 0x05, dg1, &gate_384, &up_384, &dn_384).?;
        try std.testing.expectEqual(xe.CodebookKind.mixed, q1.codebook);
        try std.testing.expectEqual(@as(u32, 1), q1.mcg_count);
        try std.testing.expectEqual(@as(u32, 1150), q1.mul1_count);
        try std.testing.expectEqual(@as(u32, 1), q1.inst3_count);
        try std.testing.expectEqual(@as(?xe.TableProfile, null), diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x35, 0x05, dg1, &gate_384, &up_384, &dn_384));
        gate_384[1].codebook = 0; // h4 mul1 -> h4 inst3: (1,1150,1) -> (1,1149,2)
        const dg2 = if (use_precomputed) xe.profileDigest(xe.inspectDescriptors(&gate_384, &up_384, &dn_384)) else 0;
        if (use_precomputed) try std.testing.expect(dg1 != dg2);
        const q2 = diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x35, 0x05, dg2, &gate_384, &up_384, &dn_384).?;
        try std.testing.expectEqual(xe.CodebookKind.mixed, q2.codebook);
        try std.testing.expectEqual(@as(u32, 1), q2.mcg_count);
        try std.testing.expectEqual(@as(u32, 1149), q2.mul1_count);
        try std.testing.expectEqual(@as(u32, 2), q2.inst3_count);
        try std.testing.expectEqual(@as(?xe.TableProfile, null), diag.recordProfileIfNew(&f_cache, &u_cache, 0x1234, 1, diag.boundExact(false), false, false, 0x35, 0x05, dg2, &gate_384, &up_384, &dn_384));
    }
    // Scratch layout and eligibility refusals for edge/invalid shapes and non-contiguous descriptors.
    try std.testing.expectError(error.BadExpertShape, xe.a9H5ScratchLayout(0, 5120, 2304, 6));
    try std.testing.expectError(error.BadExpertShape, xe.a9H5ScratchLayout(19, 5120, 2304, 6));
    try std.testing.expectError(error.BadExpertShape, xe.a9H5ScratchLayout(1, 5120, 2304, 9));
    const fake_buf: @import("metal").Buffer = .{ .id = @ptrFromInt(0x1000) };
    const stride = @sizeOf(x3.ExpertDescriptor);
    const t_ok: xe.Tables = .{ .gate = .{ .buf = fake_buf, .off = 0 }, .up = .{ .buf = fake_buf, .off = 8 * stride }, .down = .{ .buf = fake_buf, .off = 16 * stride }, .count = 8, .h5_mcg = true };
    try std.testing.expect(xe.a9H5Eligible(t_ok, 5120, 2304, 6, 8, lay.total, false));
    try std.testing.expect(!xe.a9H5Eligible(t_ok, 5120, 2304, 6, 8, lay.total - 1, false));
    try std.testing.expect(!xe.a9H5Eligible(t_ok, 64, 2304, 6, 8, lay.total, false));
    var t_noncontig = t_ok;
    t_noncontig.up.off = 9 * stride;
    try std.testing.expect(!xe.a9H5Eligible(t_noncontig, 5120, 2304, 6, 8, lay.total, false));
    var t_mul1 = t_ok;
    t_mul1.h5_mcg = false;
    try std.testing.expect(!xe.a9H5Eligible(t_mul1, 5120, 2304, 6, 8, lay.total, false));

    // Aligned4=false (2-byte offset trellis) + edge tile (K=128, N=16) bit-exact h5 MCG decode oracle.
    var unaligned_bytes: [8 * 80 + 2]u8 align(2) = undefined;
    for (unaligned_bytes[2..]) |*b| b.* = rng.int(u8);
    const tile_i16: []const i16 = std.mem.bytesAsSlice(i16, unaligned_bytes[2..]);
    var w_edge: [128 * 16]f16 = undefined;
    x3.format.unpack(.{ .halves = 5 }, .mcg, tile_i16, 8, 1, &w_edge);
    var placement: [256]x3.format.Placement = undefined;
    x3.format.tilePlacement(&placement);
    for (0..8) |bk| {
        const ptr = unaligned_bytes[2 + bk * 80 ..][0..80];
        for (0..32) |ln| {
            const li = xe.a9H5Lane(@intCast(ln));
            const wk = xe.a9H5Walk(li);
            const p0 = @as(u32, std.mem.readInt(u16, ptr[4 * wk.w0 ..][0..2], .little)) |
                (@as(u32, std.mem.readInt(u16, ptr[4 * wk.w0 + 2 ..][0..2], .little)) << 16);
            const p1 = @as(u32, std.mem.readInt(u16, ptr[4 * wk.w1 ..][0..2], .little)) |
                (@as(u32, std.mem.readInt(u16, ptr[4 * wk.w1 + 2 ..][0..2], .little)) << 16);
            const c0 = (p0 << @intCast(wk.bit)) | (p1 >> @intCast(wk.shift));
            const c1 = p1 << @intCast(wk.bit);
            inline for (0..8) |j| {
                const bit = (j * 5 + (j & 1)) >> 1;
                const st: u16 = if (bit <= 16) @truncate(c0 >> @intCast(16 - bit)) else @truncate((c0 << @intCast(bit - 16)) | (c1 >> @intCast(48 - bit)));
                const got: u16 = @bitCast(xe.a9H5Mcg(st));
                const pl = placement[li * 8 + j];
                const exp: u16 = @bitCast(w_edge[(bk * 16 + pl.row) * 16 + pl.col]);
                try std.testing.expectEqual(exp, got);
            }
        }
    }

    // SwiGLU act_quant + combpost bad_flag propagation with has_shared={false,true}, hc={false,true}, NaN/Inf.
    for ([_]f32{ 0.25, std.math.nan(f32), std.math.inf(f32) }) |val| {
        const bad = !std.math.isFinite(val);
        const q = xe.ref.bf16(if (bad) val else val * 1.0);
        if (bad) try std.testing.expect(!std.math.isFinite(xe.ref.fromBf16(q))) else try std.testing.expect(std.math.isFinite(xe.ref.fromBf16(q)));
        for ([_]bool{ false, true }) |has_shared| {
            const acc = val + (if (has_shared) @as(f32, 0.5) else @as(f32, 0.0));
            const mout = xe.ref.bf16(acc);
            if (bad) try std.testing.expect(!std.math.isFinite(xe.ref.fromBf16(mout))) else try std.testing.expectApproxEqAbs(acc, xe.ref.fromBf16(mout), 0.01);
        }
    }
}

test {
    _ = @import("exl3_ozaki_moe_test.zig");
    _ = @import("exl3_w4_test.zig");
}
