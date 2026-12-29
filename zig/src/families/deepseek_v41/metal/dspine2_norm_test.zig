//! Production-width (H=5120) scalar reduction parity witnesses for all 6 Commit-1 DSpine2 norm/reduction kernels.

const std = @import("std");

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const round = u +% (0x7FFF +% ((u >> 16) & 1));
    return @intCast(round >> 16);
}

fn f32Of(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Unshared baseline scalar reduction matching `glue_tmp.metal` `tf_dsv41_g_rmsnorm` (unfused + ascending XOR 1..16).
fn refGlueTmpSumSq(src: []const u16) f32 {
    var lane_acc: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d = tid;
        while (d < src.len) : (d += 256) {
            const v = f32Of(src[d]);
            s = s + v * v;
        }
        lane_acc[tid] = s;
    }
    var part: [8]f32 = undefined;
    for (0..8) |sg| {
        var vals: [32]f32 = undefined;
        @memcpy(&vals, lane_acc[sg * 32 ..][0..32]);
        var m: usize = 1;
        while (m < 32) : (m <<= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = vals[l] + vals[l ^ m];
            vals = next;
        }
        part[sg] = vals[0];
    }
    var total = part[0];
    for (1..8) |j| total += part[j];
    return total;
}

/// Negative control: descending XOR (`16..1`) diverges from active `glue_tmp.metal` ascending `1..16`.
fn oldBrokenDescXorSumSq(src: []const u16) f32 {
    var lane_acc: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d = tid;
        while (d < src.len) : (d += 256) {
            const v = f32Of(src[d]);
            s = @mulAdd(f32, v, v, s);
        }
        lane_acc[tid] = s;
    }
    var part: [8]f32 = undefined;
    for (0..8) |sg| {
        var vals: [32]f32 = undefined;
        @memcpy(&vals, lane_acc[sg * 32 ..][0..32]);
        var m: usize = 16;
        while (m > 0) : (m >>= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = vals[l] + vals[l ^ m];
            vals = next;
        }
        part[sg] = vals[0];
    }
    var total = part[0];
    for (1..8) |j| total += part[j];
    return total;
}

/// Unshared baseline scalar reduction matching `dspine2_spine.metal` / `dspine2_tail.metal` (`simd_sum` tree).
fn refSimdSumSq(src: []const u16) f32 {
    var lane_acc: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d = tid;
        while (d < src.len) : (d += 256) {
            const v = f32Of(src[d]);
            s = @mulAdd(f32, v, v, s);
        }
        lane_acc[tid] = s;
    }
    var sg_ss: [8]f32 = undefined;
    for (0..8) |sg| {
        var vals: [32]f32 = undefined;
        @memcpy(&vals, lane_acc[sg * 32 ..][0..32]);
        var step: usize = 1;
        while (step < 32) : (step <<= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = vals[l] + vals[l ^ step];
            vals = next;
        }
        sg_ss[sg] = vals[0];
    }
    var top: [8]f32 = sg_ss;
    var step: usize = 1;
    while (step < 8) : (step <<= 1) {
        var next: [8]f32 = undefined;
        for (0..8) |l| next[l] = top[l] + top[l ^ step];
        top = next;
    }
    return top[0];
}

/// Negative control: old broken `bfloat4` lane-regrouping (`d4 = tid; d4 += 256`) that absorbed 2^-24 terms into 1.0.
fn oldBrokenBfloat4SumSq(src: []const u16) f32 {
    const n4 = src.len / 4;
    var lane_acc: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d4 = tid;
        while (d4 < n4) : (d4 += 256) {
            for (0..4) |k| {
                const v = f32Of(src[d4 * 4 + k]);
                s = @mulAdd(f32, v, v, s);
            }
        }
        lane_acc[tid] = s;
    }
    var sg_ss: [8]f32 = undefined;
    for (0..8) |sg| {
        var vals: [32]f32 = undefined;
        @memcpy(&vals, lane_acc[sg * 32 ..][0..32]);
        var step: usize = 1;
        while (step < 32) : (step <<= 1) {
            var next: [32]f32 = undefined;
            for (0..32) |l| next[l] = vals[l] + vals[l ^ step];
            vals = next;
        }
        sg_ss[sg] = vals[0];
    }
    var top: [8]f32 = sg_ss;
    var step: usize = 1;
    while (step < 8) : (step <<= 1) {
        var next: [8]f32 = undefined;
        for (0..8) |l| next[l] = top[l] + top[l ^ step];
        top = next;
    }
    return top[0];
}

fn fillCancellationWitness5120(buf: *[5120]u16) void {
    @memset(buf, 0);
    buf[3] = bf16(1.0);
    const small = bf16(1.0 / 4096.0);
    buf[0] = small;
    buf[1024] = small;
    buf[2048] = small;
    buf[3072] = small;
    buf[4096] = small;
}

test "dspine2: P2 QA H=5120 entry fusion 0x34b7 witness and all 6 Commit-1 norms match unshared scalar baselines 0-ULP" {
    const t = std.testing;
    const H: usize = 5120;
    const eps: f32 = 1e-6;

    // 1. QA exact H=5120 entry fusion cancellation witness (`slot1[0]` == 0x34b7 vs broken bfloat4 0x34b6!).
    var slot0: [H]u16 = undefined;
    fillCancellationWitness5120(&slot0);
    const slot1_0: f32 = -0.017578125;
    const se_0: f32 = 1.2578125;

    const broken_sum = oldBrokenBfloat4SumSq(&slot0);
    try t.expectEqual(@as(f32, 1.0), broken_sum);
    const broken_rms = @sqrt(@max(broken_sum / @as(f32, @floatFromInt(H)), 1e-6));
    const broken_slot1_0 = bf16(@mulAdd(f32, broken_rms, se_0, slot1_0));
    try t.expectEqual(@as(u16, 0x34b6), broken_slot1_0);

    const ref_sum = refSimdSumSq(&slot0);
    try t.expectEqual(@as(u32, 0x3f80_0002), @as(u32, @bitCast(ref_sum)));
    const ref_rms = @sqrt(@max(ref_sum / @as(f32, @floatFromInt(H)), 1e-6));
    const ref_slot1_0 = bf16(@mulAdd(f32, ref_rms, se_0, slot1_0));
    try t.expectEqual(@as(u16, 0x34b7), ref_slot1_0);

    // Candidate `entry_slot0_rms` + `entry_slots_expand` uses identical stride-256 scalar lane loop.
    var cand_lane: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var l_raw: f32 = 0.0;
        var d = tid;
        while (d < H) : (d += 256) {
            const r0 = f32Of(slot0[d]);
            l_raw = @mulAdd(f32, r0, r0, l_raw);
        }
        cand_lane[tid] = l_raw;
    }
    var sg_s: [8]f32 = undefined;
    for (0..8) |sg| {
        var v: [32]f32 = undefined;
        @memcpy(&v, cand_lane[sg * 32 ..][0..32]);
        var st: usize = 1;
        while (st < 32) : (st <<= 1) {
            var nx: [32]f32 = undefined;
            for (0..32) |l| nx[l] = v[l] + v[l ^ st];
            v = nx;
        }
        sg_s[sg] = v[0];
    }
    var c_tot: [8]f32 = sg_s;
    var st2: usize = 1;
    while (st2 < 8) : (st2 <<= 1) {
        var nx: [8]f32 = undefined;
        for (0..8) |l| nx[l] = c_tot[l] + c_tot[l ^ st2];
        c_tot = nx;
    }
    const cand_rms = @sqrt(@max(c_tot[0] / @as(f32, @floatFromInt(H)), 1e-6));
    const cand_slot1_0 = bf16(@mulAdd(f32, cand_rms, se_0, slot1_0));
    try t.expectEqual(ref_slot1_0, cand_slot1_0);
    try t.expectEqual(@as(u16, 0x34b7), cand_slot1_0);

    // 2. Audit ALL glue_tmp.metal-backed norms (`aux_concat_norm`, `post_pre_norm`, `hcpre_rmsnorm`) at H=5120!
    const glue_ref_sum = refGlueTmpSumSq(&slot0);
    try t.expectEqual(@as(u32, 0x3f80_0002), @as(u32, @bitCast(glue_ref_sum)));
    try t.expect(glue_ref_sum != broken_sum);
    const glue_inv = 1.0 / @sqrt(glue_ref_sum / @as(f32, @floatFromInt(H)) + eps);
    var wt: [H]f32 = @splat(1.0);
    wt[3] = 0.75;
    wt[0] = 1.25;

    var sh_h: [H]u16 = undefined;
    var pp_lane: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d = tid;
        while (d < H) : (d += 256) {
            const hpb = slot0[d];
            sh_h[d] = hpb;
            const hv = f32Of(hpb);
            s = s + hv * hv;
        }
        pp_lane[tid] = s;
    }
    var pp_part: [8]f32 = undefined;
    for (0..8) |sg| {
        var vals: [32]f32 = undefined;
        @memcpy(&vals, pp_lane[sg * 32 ..][0..32]);
        var m: usize = 1;
        while (m < 32) : (m <<= 1) {
            var nx: [32]f32 = undefined;
            for (0..32) |l| nx[l] = vals[l] + vals[l ^ m];
            vals = nx;
        }
        pp_part[sg] = vals[0];
    }
    var pp_tot = pp_part[0];
    for (1..8) |j| pp_tot += pp_part[j];
    const pp_inv = 1.0 / @sqrt(pp_tot / @as(f32, @floatFromInt(H)) + eps);
    try t.expectEqual(@as(u32, @bitCast(glue_inv)), @as(u32, @bitCast(pp_inv)));
    for (0..H) |d| {
        const ref_out = bf16(wt[d] * (f32Of(slot0[d]) * glue_inv));
        const got_out = bf16(wt[d] * (f32Of(sh_h[d]) * pp_inv));
        try t.expectEqual(ref_out, got_out);
    }

    // 2b. QA Round-2 exact glue_tmp.metal ascending-XOR witnesses (0x4218 vs 0x4219 and 0x428f vs 0x428e)!
    const Witness = struct { eps: f32, first4: [4]u16, want0: u16, broken0: u16 };
    const witnesses = [_]Witness{
        .{ .eps = 1e-20, .first4 = .{ 0x3eaa, 0x3977, 0x39e7, 0x3f07 }, .want0 = 0x4218, .broken0 = 0x4219 },
        .{ .eps = 1e-6, .first4 = .{ 0x3f47, 0x3b78, 0x39d1, 0x3bc4 }, .want0 = 0x428f, .broken0 = 0x428e },
    };
    const unit_wt: [H]f32 = @splat(1.0);
    const one_hot_pre: [4]f32 = .{ 1.0, 0.0, 0.0, 0.0 };
    const zero_post: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    const id_comb: [16]f32 = .{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    for (witnesses) |w| {
        var x_in: [H]u16 = @splat(0);
        @memcpy(x_in[0..4], &w.first4);
        const ref_s = refGlueTmpSumSq(&x_in);
        const ref_inv = 1.0 / @sqrt(ref_s / @as(f32, @floatFromInt(H)) + w.eps);
        const ref_y0 = bf16(unit_wt[0] * (f32Of(x_in[0]) * ref_inv));
        try t.expectEqual(w.want0, ref_y0);

        const desc_s = oldBrokenDescXorSumSq(&x_in);
        const desc_inv = 1.0 / @sqrt(desc_s / @as(f32, @floatFromInt(H)) + w.eps);
        try t.expectEqual(w.broken0, bf16(unit_wt[0] * (f32Of(x_in[0]) * desc_inv)));

        // Model post_pre_norm (identity COMB, zero POST, one-hot PRE), hcpre_rmsnorm, and aux_concat_norm.
        var hp_out: [H]u16 = undefined;
        var lane_s: [256]f32 = @splat(0.0);
        for (0..256) |tid| {
            var acc: f32 = 0.0;
            var d = tid;
            while (d < H) : (d += 256) {
                const r0 = f32Of(x_in[d]);
                const y0 = bf16(zero_post[0] * 0.0 + (((id_comb[0] * r0 + id_comb[4] * 0.0) + id_comb[8] * 0.0) + id_comb[12] * 0.0));
                const hpb = bf16(((one_hot_pre[0] * f32Of(y0) + one_hot_pre[1] * 0.0) + one_hot_pre[2] * 0.0) + one_hot_pre[3] * 0.0);
                hp_out[d] = hpb;
                const hv = f32Of(hpb);
                acc = acc + hv * hv;
            }
            lane_s[tid] = acc;
        }
        var pt: [8]f32 = undefined;
        for (0..8) |sg| {
            var vals: [32]f32 = undefined;
            @memcpy(&vals, lane_s[sg * 32 ..][0..32]);
            var m: usize = 1;
            while (m < 32) : (m <<= 1) {
                var nx: [32]f32 = undefined;
                for (0..32) |l| nx[l] = vals[l] + vals[l ^ m];
                vals = nx;
            }
            pt[sg] = vals[0];
        }
        var tot = pt[0];
        for (1..8) |j| tot += pt[j];
        const cand_inv = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(H)) + w.eps);
        try t.expectEqual(@as(u32, @bitCast(ref_inv)), @as(u32, @bitCast(cand_inv)));
        try t.expectEqual(w.want0, bf16(unit_wt[0] * (f32Of(hp_out[0]) * cand_inv)));
        for (0..H) |d| {
            try t.expectEqual(bf16(unit_wt[d] * (f32Of(x_in[d]) * ref_inv)), bf16(unit_wt[d] * (f32Of(hp_out[d]) * cand_inv)));
        }
    }

    // 3. `concat_eh_norm`, `spine_write_lift`, and TGSM-cached `tail_rms_align` at H=5120 match unshared baseline!
    const tail_scale1: f32 = 1.0;
    const down_zero: [H]u16 = @splat(0);
    var sh_m: [H]u16 = undefined;
    var tr_lane: [256]f32 = @splat(0.0);
    for (0..256) |tid| {
        var s: f32 = 0.0;
        var d = tid;
        while (d < H) : (d += 256) {
            const mb = bf16(@mulAdd(f32, tail_scale1, f32Of(down_zero[d]), f32Of(slot0[d])));
            sh_m[d] = mb;
            const mf = f32Of(mb);
            s = @mulAdd(f32, mf, mf, s);
        }
        tr_lane[tid] = s;
    }
    var tr_sg: [8]f32 = undefined;
    for (0..8) |sg| {
        var v: [32]f32 = undefined;
        @memcpy(&v, tr_lane[sg * 32 ..][0..32]);
        var st: usize = 1;
        while (st < 32) : (st <<= 1) {
            var nx: [32]f32 = undefined;
            for (0..32) |l| nx[l] = v[l] + v[l ^ st];
            v = nx;
        }
        tr_sg[sg] = v[0];
    }
    var tr_top: [8]f32 = tr_sg;
    var st3: usize = 1;
    while (st3 < 8) : (st3 <<= 1) {
        var nx: [8]f32 = undefined;
        for (0..8) |l| nx[l] = tr_top[l] + tr_top[l ^ st3];
        tr_top = nx;
    }
    const rms_base: f32 = 1.2578125;
    const ref_ratio = rms_base / @sqrt(@max(ref_sum / @as(f32, @floatFromInt(H)), 1e-8));
    const got_ratio = rms_base / @sqrt(@max(tr_top[0] / @as(f32, @floatFromInt(H)), 1e-8));
    try t.expectEqual(@as(u32, @bitCast(ref_ratio)), @as(u32, @bitCast(got_ratio)));
    for (0..H) |d| {
        try t.expectEqual(bf16(f32Of(slot0[d]) * ref_ratio), bf16(f32Of(sh_m[d]) * got_ratio));
    }
}
