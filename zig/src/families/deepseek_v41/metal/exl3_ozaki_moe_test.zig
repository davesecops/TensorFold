//! Host tests for Apple9 h5 mul1 Ozaki toggle, load matrix, pre-store fixup payload, sentinel guard, and isolation.
const std = @import("std");
const sources = @import("kernel_sources");
const lane = @import("exl3_lane.zig");
const diag = @import("exl3_routed_diag.zig");
const oz_lane = @import("exl3_ozaki_lane.zig");
const oz_moe_lane = lane.ozaki_moe_lane;
const serve = @import("serve.zig");
const pipelines = @import("pipelines.zig");
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz_ms = @import("exl3_proj").exl3_ozaki_moe.small;

const no_ex: i32 = 0x7fffffff;

/// Pure-CPU twin of the pre-store-vote `rot_enc`/`swiglu_enc` payload writer: never writes `int`s on lossy/NaN slots.
fn encodeSlotPreVote(comptime K: usize, x_rot: *const [K]f16, slot_bytes: *align(4) [K * 4]u8) i32 {
    var amax: f32 = 0.0;
    var nf = false;
    for (0..K) |k| {
        const v: f32 = @floatCast(x_rot[k]);
        if (!std.math.isFinite(v)) nf = true else amax = @max(amax, @abs(v));
    }
    if (nf) {
        const dst_h: []f16 = std.mem.bytesAsSlice(f16, slot_bytes[0 .. K * 2]);
        @memcpy(dst_h, x_rot);
        return no_ex;
    }
    var exr: i32 = 0;
    if (amax > 0.0) {
        const bits: u32 = @bitCast(amax);
        exr = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127 + @as(i32, @intFromBool((bits & 0x7FFFFF) != 0));
    }
    const sv: f32 = std.math.ldexp(@as(f32, 1.0), 30 - exr);
    var lossy = false;
    for (0..K) |k| {
        const sc = @as(f32, @floatCast(x_rot[k])) * sv;
        if (@trunc(sc) != sc) {
            lossy = true;
            break;
        }
    }
    if (lossy) {
        const dst_h: []f16 = std.mem.bytesAsSlice(f16, slot_bytes[0 .. K * 2]);
        @memcpy(dst_h, x_rot);
        return no_ex;
    }
    const dst_i: []i32 = std.mem.bytesAsSlice(i32, slot_bytes[0 .. K * 4]);
    for (0..K) |k| dst_i[k] = @intFromFloat(@round(@as(f32, @floatCast(x_rot[k])) * sv));
    return exr;
}

/// 128-point FWHT * (1/sqrt(128)) matching `tf_ozaki_hadamard` + `kTfOzMsRotate` on unit-scale inputs.
fn hadamard128Half(src: *const [128]f32, dst: *[128]f16) void {
    var v = src.*;
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * step) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (0..128) |i| dst[i] = @floatCast(v[i] * @as(f32, 0.08838834764831845));
}

test "EXL3 scratch caps Apple9 h5 mul1 small-row Ozaki toggle, scope, isolation, and sm_hlut needles" {
    // Registered strict parser + explicit override semantics + documented decode/layer/kernel row limits.
    const env = @import("sys").environment;
    comptime env.registered("TF_EXL3_OZAKI_MOE_SMALL");
    try std.testing.expectEqual(@as(?bool, null), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", null, null));
    try std.testing.expectEqual(@as(?bool, null), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "", null));
    try std.testing.expectEqual(@as(?bool, false), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "0", null));
    try std.testing.expectEqual(@as(?bool, true), try env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "1", null));
    try std.testing.expectError(error.InvalidEnvironment, env.value(?bool, "TF_EXL3_OZAKI_MOE_SMALL", "2", null));
    _ = try oz_lane.readMoeSmallOverride();
    try std.testing.expectEqual(@as(usize, 10320), x3_oz_ms.plan_bytes);
    try std.testing.expectEqual(@as(u32, 128), x3_oz_ms.max_slots_per_batch);
    try std.testing.expectEqual(@as(u32, 8), serve.exl3_forward_rows);
    try std.testing.expectEqual(@as(u32, 16), pipelines.max_rows);

    // Exhaustive 24-cell chip/mode load matrix (Apple9 decode-only vs Apple10+ B2 prefill retention).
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

    // Two-owner per-instance CounterSlot isolation (owner A increments never leak into owner B).
    var owner_a: x3_oz_ms.CounterSlot = .{};
    var owner_b: x3_oz_ms.CounterSlot = .{};
    owner_a.noteSmallHit();
    owner_a.noteSmallHit();
    owner_a.noteSmallHit();
    owner_a.fixups = 2;
    try std.testing.expectEqual(@as(u64, 3), owner_a.readSmallHits());
    try std.testing.expectEqual(@as(u32, 2), owner_a.readFixups());
    try std.testing.expectEqual(@as(u64, 0), owner_b.readSmallHits());
    try std.testing.expectEqual(@as(u32, 0), owner_b.readFixups());

    // Process-wide atomic stats remain independent of per-instance CounterSlot.
    const st0 = lane.x3_oz_moe.stats();
    lane.x3_oz_moe.noteSmallHit();
    lane.x3_oz_moe.noteFallback();
    const st1 = lane.x3_oz_moe.stats();
    try std.testing.expectEqual(st0.small_hits + 1, st1.small_hits);
    try std.testing.expectEqual(st0.fallbacks + 1, st1.fallbacks);

    // Hybrid overlap scratch capacity (kernel holds R=1..21 at topk=6 <= 128 slots; R=22 refused).
    const cap_bytes: usize = 34_209_792;
    for ([_]u32{ 1, 2, 4, 8, 9, 18, 21 }) |r| {
        const lay = x3_oz_ms.scratchLayout(r, 5120, 2304, 6);
        try std.testing.expect(lay.gu_slot_off < lay.gu_ex_off and lay.gu_ex_off < lay.gu_sums_off);
        try std.testing.expect(lay.dn_sums_off < lay.gu_plan_off and lay.dn_plan_off + x3_oz_ms.plan_bytes <= lay.total);
        try std.testing.expect(oz_moe_lane.hybridOverlapEligible(r, 5120, 2304, 6, cap_bytes));
    }
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(22, 5120, 2304, 6, cap_bytes));
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(0, 5120, 2304, 6, cap_bytes));
    try std.testing.expect(!oz_moe_lane.hybridOverlapEligible(8, 5120, 2304, 6, 1024));

    // Contract .sm_hlut needles: mutate BOTH multi32 (R=2..4) and multi16x2 (R=5..8), leaving r1 untouched.
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.ozaki_moe_small, "s[r] += long(xa.x) * long2(aw01);"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.ozaki_moe_small, "acc[r] += long(xa.x) * long2(w01);"));
    // Bound dispatch for Arm C direct (r=1) vs indirect (r=8).
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .oz_moe_s_r1_h5_direct, .dn = .oz_moe_s_r1_h5_direct }, diag.boundOzakiSmall(1, .h5, .h5));
    try std.testing.expectEqual(diag.BoundDispatch{ .gu = .oz_moe_s_h5_indirect, .dn = .oz_moe_s_h5_indirect }, diag.boundOzakiSmall(8, .h5, .h5));
}

test "EXL3 scratch caps h5 mul1 Ozaki ALU, pre-store fixup payload, and sentinel guard across R=1,4,5,8" {
    // 65,536-state exact parity: mul1WeightIntAlu == mul1_w_int[mul1Sum(st)] == int(float(mul1WeightF16)*2^17).
    var w_int: [1024]i32 = undefined;
    x3.format.buildMul1WeightInt(&w_int);
    for (0..65536) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const sum = x3.format.mul1Sum(st);
        const alu_w = x3_oz_ms.mul1WeightIntAlu(st);
        try std.testing.expectEqual(w_int[sum], alu_w);
        try std.testing.expectEqual(alu_w, @as(i32, @intFromFloat(@as(f32, @floatCast(x3.format.mul1WeightF16(sum))) * 131072.0)));
    }
    var neg_diffs: usize = 0;
    for (0..256) |st_usize| {
        const st: u16 = @intCast(st_usize);
        const bad_x: u32 = @as(u32, st) *% 0x83DCD12E;
        const bs = (bad_x & 0x00FF00FF) + ((bad_x >> 8) & 0x00FF00FF);
        if (w_int[@as(u16, @truncate((bs *% 0x00010001) >> 16))] != x3_oz_ms.mul1WeightIntAlu(st)) neg_diffs += 1;
    }
    try std.testing.expect(neg_diffs > 200);

    // QA exact trigger: unit scales/128, x[0]=2^-11, x[2]=32768, x[3]=-32768, x[4]=-2^-11 -> exr=13, 11.3125 lossy.
    var qa_raw: [128]f32 = @splat(0.0);
    qa_raw[0] = 0.00048828125;
    qa_raw[2] = 32768.0;
    qa_raw[3] = -32768.0;
    qa_raw[4] = -0.00048828125;
    var qa_rot: [128]f16 = undefined;
    hadamard128Half(&qa_raw, &qa_rot);
    var qa_amax: f32 = 0.0;
    for (qa_rot) |hv| qa_amax = @max(qa_amax, @abs(@as(f32, @floatCast(hv))));
    const qa_bits: u32 = @bitCast(qa_amax);
    const qa_exr: i32 = @as(i32, @intCast((qa_bits >> 23) & 0xFF)) - 127 + @as(i32, @intFromBool((qa_bits & 0x7FFFFF) != 0));
    try std.testing.expectEqual(@as(i32, 13), qa_exr);
    const qa_sv: f32 = std.math.ldexp(@as(f32, 1.0), 30 - qa_exr);
    var saw_11_3125 = false;
    for (qa_rot) |hv| if (@abs(@as(f32, @floatCast(hv)) * qa_sv) == 11.3125) {
        saw_11_3125 = true;
    };
    try std.testing.expect(saw_11_3125);

    // Verify GU (K=256) and Down (K=128) payloads, zero sentinel overreads, and exact output across R=1,4,5,8.
    inline for (.{ 256, 128 }) |K| {
        const N: usize = 32;
        var prng = std.Random.DefaultPrng.init(0x02A1_5511 ^ K);
        const rng = prng.random();
        var trellis: [(K / 16) * (N / 16) * 40]u16 = undefined;
        for (&trellis) |*w| w.* = rng.int(u16);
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

        // Test mixed (valid + QA lossy + NaN) AND all-sentinel jobs for R = 1, 4 (multi32), 5 & 8 (multi16x2).
        for ([_]bool{ false, true }) |all_sentinel| {
            for ([_]usize{ 1, 4, 5, 8 }) |job_r| {
                var x_rot: [8][K]f16 = @splat(@splat(@as(f16, 0.0)));
                var slot_buf: [8][K * 4]u8 align(8) = @splat(@splat(0xAA));
                var ex_arr: [8]i32 = @splat(no_ex);
                for (0..job_r) |r| {
                    const is_qa_lossy = all_sentinel or (r == 1) or (job_r == 1 and all_sentinel);
                    const is_nan = (!all_sentinel and job_r >= 4 and r == job_r - 1);
                    if (is_nan) {
                        for (0..K) |k| x_rot[r][k] = if (k == 3) std.math.nan(f16) else @as(f16, 0.5);
                    } else if (is_qa_lossy) {
                        for (0..128) |k| x_rot[r][k] = qa_rot[k];
                    } else {
                        for (0..K) |k| x_rot[r][k] = if (r == 0) @as(f16, 0.0) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.5);
                    }
                    ex_arr[r] = encodeSlotPreVote(K, &x_rot[r], &slot_buf[r]);
                    if (is_qa_lossy or is_nan) {
                        try std.testing.expectEqual(no_ex, ex_arr[r]);
                        // Pre-store vote invariant: upper half [K*2..K*4) stays untouched poison (no prior int stores).
                        for (slot_buf[r][K * 2 .. K * 4]) |b| try std.testing.expectEqual(@as(u8, 0xAA), b);
                    } else {
                        try std.testing.expect(ex_arr[r] != no_ex);
                    }
                }
                var valid_mask: u32 = 0;
                for (0..job_r) |r| if (ex_arr[r] != no_ex) {
                    valid_mask |= (@as(u32, 1) << @intCast(r));
                };
                if (all_sentinel) try std.testing.expectEqual(@as(u32, 0), valid_mask);

                // Multi/R1 pass with uniform valid_mask guard: sentinel slots MUST incur 0 int loads.
                var sentinel_int_reads: usize = 0;
                var sums: [8][N]f32 = @splat(@splat(0.0));
                if (valid_mask != 0) {
                    for (0..job_r) |r| {
                        if ((valid_mask & (@as(u32, 1) << @intCast(r))) == 0) continue;
                        if (ex_arr[r] == no_ex) sentinel_int_reads += 1;
                        const xq: []const i32 = std.mem.bytesAsSlice(i32, slot_buf[r][0 .. K * 4]);
                        for (0..N) |col| {
                            var acc_i64: i64 = 0;
                            for (0..K) |k| acc_i64 += @as(i64, xq[k]) * @as(i64, w_alu[k * N + col]);
                            sums[r][col] = std.math.ldexp(@as(f32, @floatFromInt(acc_i64)), ex_arr[r] - 47);
                        }
                    }
                }
                try std.testing.expectEqual(@as(usize, 0), sentinel_int_reads);

                // Inline exact int96 (finite) / ascending-k FP32 (nonfinite) fixup reads ONLY half [0..K*2).
                for (0..job_r) |r| {
                    if (ex_arr[r] == no_ex) {
                        const xh: []const f16 = std.mem.bytesAsSlice(f16, slot_buf[r][0 .. K * 2]);
                        var slot_bad = false;
                        for (xh) |hv| if (!std.math.isFinite(@as(f32, @floatCast(hv)))) {
                            slot_bad = true;
                        };
                        for (0..N) |col| {
                            var ref_f64: f64 = 0.0;
                            for (0..K) |k| ref_f64 += @as(f64, @floatCast(xh[k])) * @as(f64, @floatCast(wq[k * N + col]));
                            if (!slot_bad) {
                                var acc_i128: i128 = 0;
                                for (0..K) |k| {
                                    const xq_i: i128 = @intFromFloat(std.math.ldexp(@as(f64, @floatCast(xh[k])), 24));
                                    acc_i128 += xq_i * @as(i128, w_alu[k * N + col]);
                                }
                                sums[r][col] = std.math.ldexp(@as(f32, @floatFromInt(acc_i128)), -41);
                            } else {
                                var acc_f32: f32 = 0.0;
                                for (0..K) |k| acc_f32 = @mulAdd(f32, @floatCast(xh[k]), @floatCast(wq[k * N + col]), acc_f32);
                                sums[r][col] = acc_f32;
                            }
                            const ref_f32: f32 = @floatCast(ref_f64);
                            if (std.math.isNan(ref_f32)) try std.testing.expect(std.math.isNan(sums[r][col])) else try std.testing.expectEqual(@as(u32, @bitCast(ref_f32)), @as(u32, @bitCast(sums[r][col])));
                        }
                    } else {
                        for (0..N) |col| {
                            var ref_f64: f64 = 0.0;
                            for (0..K) |k| ref_f64 += @as(f64, @floatCast(x_rot[r][k])) * @as(f64, @floatCast(wq[k * N + col]));
                            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(ref_f64)))), @as(u32, @bitCast(sums[r][col])));
                        }
                    }
                }
            }
        }
    }
}
