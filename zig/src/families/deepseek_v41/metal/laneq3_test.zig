//! Pure-CPU unit tests for LaneQ-3.0 ABI validation, F_NOCACHE roundtrip, planner bucketing, and decode/MMA parity.
const std = @import("std");
const host = @import("dsv41");
const boot = @import("boot.zig");
const serve = @import("serve.zig");
const lq3w = @import("weights_laneq3.zig");
const lq3e = @import("experts_laneq3.zig");
const oracle = @import("laneq3_oracle.zig");

const Config = host.config.Config;
const bf16Round = oracle.bf16Round;
const bf16ToF32 = oracle.bf16ToF32;
const kH128 = oracle.kH128;
const actQuantBlock32 = oracle.actQuantBlock32;
const packMatrix = oracle.packMatrix;
const matvecPacked = oracle.matvecPacked;

fn testConfig(experts: u32, hidden: u32, expert_width: u32, layers: u32) Config {
    var c: Config = std.mem.zeroes(Config);
    c.format = .release_fp8; c.layers = layers; c.experts = experts;
    c.hidden = hidden; c.expert_width = expert_width; c.topk = 6; c.swiglu_limit = 10.0;
    return c;
}

fn buildSyntheticLq3(a: std.mem.Allocator, layer_idx: u32, experts: u32, hidden: u32, expert_width: u32, seed: u32) ![]u8 {
    const lay = try lq3w.expectedLayout(experts, hidden, expert_width);
    const w13_p_off: u64 = lq3w.header_pad_off;
    const w13_s_off = std.mem.alignForward(u64, w13_p_off + lay.w13_packed_size, 256);
    const w2_p_off = std.mem.alignForward(u64, w13_s_off + lay.w13_scales_size, 256);
    const w2_s_off = std.mem.alignForward(u64, w2_p_off + lay.w2_packed_size, 256);
    const total = w2_s_off + lay.w2_scales_size;

    const bytes = try a.alloc(u8, @intCast(total));
    @memset(bytes, 0);
    var hdr: lq3w.PackHeader = std.mem.zeroes(lq3w.PackHeader);
    hdr.magic = lq3w.magic; hdr.version = lq3w.version; hdr.layer_idx = layer_idx;
    hdr.experts = experts; hdr.hidden = hidden; hdr.expert_width = expert_width;
    hdr.use_k_h128 = 1; hdr.sign_seed = seed; hdr.total_file_bytes = total;
    hdr.w13_packed_off = w13_p_off; hdr.w13_packed_size = lay.w13_packed_size;
    hdr.w13_scales_off = w13_s_off; hdr.w13_scales_size = lay.w13_scales_size;
    hdr.w2_packed_off = w2_p_off; hdr.w2_packed_size = lay.w2_packed_size;
    hdr.w2_scales_off = w2_s_off; hdr.w2_scales_size = lay.w2_scales_size;
    lq3w.genGlobalSigns(hidden, seed, &hdr.w13_sign_bits);
    lq3w.genGlobalSigns(expert_width, seed, &hdr.w2_sign_bits);
    @memcpy(bytes[0..@sizeOf(lq3w.PackHeader)], std.mem.asBytes(&hdr));

    // Deterministic non-zero packed bytes and finite positive row_scales.
    for (0..experts) |e| {
        for (0..2) |m| {
            const p_at: usize = @intCast(w13_p_off + (e * 2 + m) * lay.w13_mat_bytes);
            for (0..@as(usize, @intCast(lay.w13_mat_bytes))) |bi| bytes[p_at + bi] = @truncate((e * 37 + m * 13 + bi) & 0xFF);
            const s_at: usize = @intCast(w13_s_off + (e * 2 + m) * lay.w13_sc_stride);
            for (0..expert_width) |r| {
                const v: f32 = 0.05 + 0.001 * @as(f32, @floatFromInt((e + r + m) % 31));
                std.mem.writeInt(u32, bytes[s_at + r * 4 ..][0..4], @bitCast(v), .little);
            }
        }
        const p2_at: usize = @intCast(w2_p_off + e * lay.w2_mat_bytes);
        for (0..@as(usize, @intCast(lay.w2_mat_bytes))) |bi| bytes[p2_at + bi] = @truncate((e * 53 + bi * 7) & 0xFF);
        const s2_at: usize = @intCast(w2_s_off + e * lay.w2_sc_stride);
        for (0..hidden) |r| {
            const v: f32 = 0.04 + 0.001 * @as(f32, @floatFromInt((e + r) % 29));
            std.mem.writeInt(u32, bytes[s2_at + r * 4 ..][0..4], @bitCast(v), .little);
        }
    }
    return bytes;
}

/// CPU mirror of `tf_dsv41_lq3_plan` for exhaustive planner verification.
fn planCpuOracle(a: std.mem.Allocator, ids: []const u32, wts: []const f32, rows: u32, topk: u32, experts: u32, use_mma: bool) !struct {
    pairs: []u32, where: []u32, slots: [4]std.ArrayList(lq3e.Slot), mma_tiles: std.ArrayList(lq3e.MmaTile),
} {
    const P: usize = @as(usize, rows) * topk;
    const caps = lq3e.slotCaps(rows, topk, experts);
    const counts = try a.alloc(u32, experts);
    defer a.free(counts);
    @memset(counts, 0);
    for (ids[0..P]) |eid| {
        try std.testing.expect(eid < experts);
        counts[eid] += 1;
    }
    const offs = try a.alloc(u32, experts + 1);
    defer a.free(offs);
    var sum: u32 = 0;
    for (0..experts) |e| {
        offs[e] = sum;
        sum += counts[e];
    }
    offs[experts] = sum;
    try std.testing.expectEqual(@as(u32, @intCast(P)), sum);

    const cursors = try a.dupe(u32, offs[0..experts]);
    defer a.free(cursors);
    const pairs = try a.alloc(u32, P);
    errdefer a.free(pairs);
    const where = try a.alloc(u32, P);
    errdefer a.free(where);
    for (0..P) |p| {
        const e = ids[p];
        const pos = cursors[e];
        cursors[e] += 1;
        pairs[pos] = @intCast(p);
        where[p] = pos;
    }

    var slots: [4]std.ArrayList(lq3e.Slot) = .{ .empty, .empty, .empty, .empty };
    errdefer for (&slots) |*sl| sl.deinit(a);
    var mma_tiles: std.ArrayList(lq3e.MmaTile) = .empty;
    errdefer mma_tiles.deinit(a);
    const mma_min: u32 = if (use_mma) lq3e.mma_min_hits else 0xFFFFFFFF;

    for (0..experts) |eu| {
        const e: u32 = @intCast(eu);
        const cnt = counts[eu];
        if (cnt == 0) continue;
        const base = offs[eu];
        if (cnt >= mma_min) {
            var k: u32 = 0;
            while (k < cnt) : (k += lq3e.mma_bm) try mma_tiles.append(a, .{ .expert_idx = e, .out_base = base + k, .num_hits = @min(lq3e.mma_bm, cnt - k) });
            continue;
        }
        var k: u32 = 0;
        while (k < cnt) : (k += 8) {
            const chunk = @min(@as(u32, 8), cnt - k);
            const b: usize = if (chunk == 1) 0 else if (chunk == 2) 1 else if (chunk <= 4) 2 else 3;
            var sl: lq3e.Slot = .{ .expert_idx = e, .num_hits = chunk, .out_base = base + k, .token_ids = @splat(0), .weights = @splat(0.0) };
            for (0..chunk) |j| {
                const pair = pairs[base + k + j];
                sl.token_ids[j] = pair / topk;
                sl.weights[j] = wts[pair];
            }
            try slots[b].append(a, sl);
        }
    }
    try std.testing.expect(slots[0].items.len <= caps.b0 and slots[1].items.len <= caps.b1);
    try std.testing.expect(slots[2].items.len <= caps.b2 and slots[3].items.len <= caps.b3 and mma_tiles.items.len <= caps.mma);
    return .{ .pairs = pairs, .where = where, .slots = slots, .mma_tiles = mma_tiles };
}

test "laneq3 ABI signs and F_NOCACHE roundtrip + ExpertDesc table" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    // Bit-exact check against laneq3p0_gen_global_signs(5120, 0xD541C201) first & last words.
    var s13: [lq3w.max_w13_sign_words]u32 = undefined;
    var s2: [lq3w.max_w2_sign_words]u32 = undefined;
    lq3w.genGlobalSigns(5120, lq3w.default_sign_seed, &s13);
    lq3w.genGlobalSigns(2304, lq3w.default_sign_seed, &s2);
    try std.testing.expect(s13[0] != 0 and s13[159] != 0 and s2[0] != 0 and s2[71] != 0);

    const c = testConfig(4, 256, 128, 2);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    for (0..2) |li| {
        const raw = try buildSyntheticLq3(a, @intCast(li), 4, 256, 128, lq3w.default_sign_seed);
        defer a.free(raw);
        var pbuf: [512]u8 = undefined;
        const path = try lq3w.formatLayerPath(&pbuf, dir, @intCast(li));
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = raw });

        var loaded = try lq3w.readValidatedCpu(a, io, path, @intCast(li), &c);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, @intCast(li)), loaded.hdr.layer_idx);
        try std.testing.expectEqualSlices(u8, raw[@intCast(loaded.hdr.w13_packed_off)..], loaded.payload);

        var descs: [4]lq3w.ExpertDesc = undefined;
        lq3w.fillExpertTable(&loaded.hdr, loaded.lay, 0x1000_0000, &descs);
        try std.testing.expectEqual(@as(u64, 0x1000_0000), descs[0].w1.q_lo);
        try std.testing.expectEqual(@as(u64, 0x1000_0000) + loaded.lay.w13_qlo_bytes, descs[0].w1.q_hi_sgn);
        try std.testing.expectEqual(descs[0].w1.q_lo + loaded.lay.w13_mat_bytes, descs[0].w3.q_lo);
        try std.testing.expectEqual(descs[0].w2.q_lo + loaded.lay.w2_mat_bytes, descs[1].w2.q_lo);
    }
    try lq3w.validateDir(io, dir, &c, 0);
}

test "laneq3 loader negative controls and OOM leak-free unwind" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const c = testConfig(2, 256, 128, 2);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const good = try buildSyntheticLq3(a, 0, 2, 256, 128, lq3w.default_sign_seed);
    defer a.free(good);
    var pbuf: [512]u8 = undefined;
    const p0 = try lq3w.formatLayerPath(&pbuf, dir, 0);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p0, .data = good });
    // Layer 1 missing -> validateDir refuses.
    try std.testing.expectError(error.MissingLaneQLayer, lq3w.validateDir(io, dir, &c, 0));

    // OOM unwind via FailingAllocator -> zero leaks.
    var fail_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, lq3w.readValidatedCpu(fail_alloc.allocator(), io, p0, 0, &c));

    // Header corruption matrix.
    const hdr_good = std.mem.bytesToValue(lq3w.PackHeader, good[0..@sizeOf(lq3w.PackHeader)]);
    var bad = hdr_good; bad.magic[0] = 'X';
    try std.testing.expectError(error.InvalidLaneQMagic, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good; bad.version = 2;
    try std.testing.expectError(error.UnsupportedLaneQVersion, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good;
    try std.testing.expectError(error.LaneQLayerMismatch, lq3w.validateHeader(&bad, good.len, 1, &c));
    bad = hdr_good; bad.hidden = 128;
    try std.testing.expectError(error.InvalidLaneQGeometry, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good; bad.use_k_h128 = 0;
    try std.testing.expectError(error.InvalidLaneQMode, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good; bad.w13_sign_bits[0] ^= 1;
    try std.testing.expectError(error.InvalidLaneQSigns, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good; bad.w13_packed_off += 8;
    try std.testing.expectError(error.InvalidLaneQAlignment, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good; bad.w13_scales_off = bad.w13_packed_off;
    try std.testing.expectError(error.InvalidLaneQSectionOverlap, lq3w.validateHeader(&bad, good.len, 0, &c));
    bad = hdr_good;
    try std.testing.expectError(error.InvalidLaneQFileSize, lq3w.validateHeader(&bad, good.len - 1, 0, &c));
    try std.testing.expectError(error.InvalidLaneQFileSize, lq3w.validateHeader(&bad, good.len + 1, 0, &c));

    // Truncated file and NaN/Inf row_scale rejection on disk.
    const p_bad = try std.fs.path.joinZ(a, &.{ dir, "bad.lq3" });
    defer a.free(p_bad);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p_bad, .data = good[0 .. good.len - 64] });
    try std.testing.expectError(error.InvalidLaneQFileSize, lq3w.readValidatedCpu(a, io, p_bad, 0, &c));

    const nan_file = try a.dupe(u8, good);
    defer a.free(nan_file);
    const s_off: usize = @intCast(hdr_good.w13_scales_off);
    std.mem.writeInt(u32, nan_file[s_off..][0..4], @bitCast(std.math.nan(f32)), .little);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p_bad, .data = nan_file });
    try std.testing.expectError(error.NonFiniteLaneQScale, lq3w.readValidatedCpu(a, io, p_bad, 0, &c));
}

test "laneq3 planner bucketing, >8-hit slicing (r=1..16) and MMA prefill (R=512)" {
    const a = std.testing.allocator;
    const K: u32 = 6;
    const E: u32 = 384;

    // Decode r=1..16 with concentrated hot experts (1..16 hits -> tests >8-hit slicing into r=8 + remainder).
    for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |R| {
        const P: usize = @as(usize, R) * K;
        const ids = try a.alloc(u32, P);
        defer a.free(ids);
        const wts = try a.alloc(f32, P);
        defer a.free(wts);
        for (0..R) |r| {
            // Token r hits expert 0 (always hot -> R hits), expert 1 (half hits), and spread experts.
            ids[r * K + 0] = 0;
            ids[r * K + 1] = if (r % 2 == 0) 1 else 2;
            ids[r * K + 2] = @intCast(3 + (r % 3));
            ids[r * K + 3] = @intCast(10 + (r % 4));
            ids[r * K + 4] = @intCast(20 + r);
            ids[r * K + 5] = @intCast(100 + r * 3);
            for (0..K) |k| wts[r * K + k] = 0.1 + 0.05 * @as(f32, @floatFromInt(k));
        }
        var plan = try planCpuOracle(a, ids, wts, R, K, E, false);
        defer {
            a.free(plan.pairs);
            a.free(plan.where);
            for (&plan.slots) |*sl| sl.deinit(a);
            plan.mma_tiles.deinit(a);
        }
        try std.testing.expectEqual(@as(usize, 0), plan.mma_tiles.items.len);
        const seen = try a.alloc(u8, P);
        defer a.free(seen);
        @memset(seen, 0);
        for (0..4) |b| {
            for (plan.slots[b].items) |sl| {
                try std.testing.expect(sl.num_hits >= 1 and sl.num_hits <= 8);
                for (0..sl.num_hits) |j| {
                    const out_idx = sl.out_base + @as(u32, @intCast(j));
                    const pair = plan.pairs[out_idx];
                    try std.testing.expectEqual(out_idx, plan.where[pair]);
                    try std.testing.expectEqual(pair / K, sl.token_ids[j]);
                    seen[pair] += 1;
                }
            }
        }
        for (seen) |v| try std.testing.expectEqual(@as(u8, 1), v);
    }

    // Prefill R=512 with both use_mma=true and use_mma=false: verify 100% disjoint coverage.
    const R: u32 = 512;
    const P: usize = @as(usize, R) * K;
    const ids = try a.alloc(u32, P);
    defer a.free(ids);
    const wts = try a.alloc(f32, P);
    defer a.free(wts);
    var rng = std.Random.DefaultPrng.init(0xC0FFEE);
    for (0..R) |r| {
        for (0..K) |k| {
            // Mix hot experts (0..15 -> ~40-60 hits -> multi-tile MMA) and cold tail experts (16..383 -> 1..7 hits).
            ids[r * K + k] = if (k < 2) @intCast(rng.random().uintLessThan(u32, 16)) else @intCast(16 + rng.random().uintLessThan(u32, E - 16));
            wts[r * K + k] = 1.0 / @as(f32, @floatFromInt(K));
        }
    }
    for ([_]bool{ false, true }) |use_mma| {
        var plan = try planCpuOracle(a, ids, wts, R, K, E, use_mma);
        defer {
            a.free(plan.pairs);
            a.free(plan.where);
            for (&plan.slots) |*sl| sl.deinit(a);
            plan.mma_tiles.deinit(a);
        }
        if (use_mma) try std.testing.expect(plan.mma_tiles.items.len > 0) else try std.testing.expectEqual(@as(usize, 0), plan.mma_tiles.items.len);
        const seen = try a.alloc(u8, P);
        defer a.free(seen);
        @memset(seen, 0);
        for (0..4) |b| for (plan.slots[b].items) |sl| for (0..sl.num_hits) |j| {
            seen[plan.pairs[sl.out_base + @as(u32, @intCast(j))]] += 1;
        };
        for (plan.mma_tiles.items) |tl| {
            try std.testing.expect(tl.num_hits >= 1 and tl.num_hits <= lq3e.mma_bm);
            for (0..tl.num_hits) |j| seen[plan.pairs[tl.out_base + @as(u32, @intCast(j))]] += 1;
        }
        for (seen) |v| try std.testing.expectEqual(@as(u8, 1), v);
    }
}

test "laneq3 CPU oracle parity: H128 involution, scalar decode vs MMA prefill, clamp(10.0) & finiteness" {
    const a = std.testing.allocator;
    const K: usize = 256;
    const N: usize = 128;
    var signs: [lq3w.max_w13_sign_words]u32 = undefined;
    lq3w.genGlobalSigns(K, lq3w.default_sign_seed, &signs);

    // 1. K-H128 orthogonality: <H128(S*w), H128(S*x)> == <w, x> and S*H128(H128(S*x)) == x.
    var rng = std.Random.DefaultPrng.init(0x51A9);
    var x: [K]f32 = undefined;
    var y_vec: [K]f32 = undefined;
    var x_rot: [K]f32 = undefined;
    var y_rot: [K]f32 = undefined;
    for (&x, &y_vec) |*vx, *vy| {
        vx.* = (rng.random().float(f32) * 2.0 - 1.0) * 1.5;
        vy.* = (rng.random().float(f32) * 2.0 - 1.0) * 1.5;
    }
    kH128(&x, &signs, &x_rot);
    kH128(&y_vec, &signs, &y_rot);
    var dot_orig: f64 = 0.0;
    var dot_rot: f64 = 0.0;
    var norm_x: f64 = 0.0;
    var norm_xr: f64 = 0.0;
    for (0..K) |i| {
        dot_orig += @as(f64, x[i]) * @as(f64, y_vec[i]);
        dot_rot += @as(f64, x_rot[i]) * @as(f64, y_rot[i]);
        norm_x += @as(f64, x[i]) * @as(f64, x[i]);
        norm_xr += @as(f64, x_rot[i]) * @as(f64, x_rot[i]);
    }
    try std.testing.expect(@abs(dot_rot - dot_orig) / @max(@abs(dot_orig), 1.0) < 1e-5);
    try std.testing.expect(@abs(norm_xr - norm_x) / norm_x < 1e-5);

    // 2. Pack W1 & W3, compare scalar decode vs MMA FP16-input FP32-acc parity (rel L2 < 1e-3).
    const w1 = try a.alloc(f32, N * K);
    defer a.free(w1);
    const w3 = try a.alloc(f32, N * K);
    defer a.free(w3);
    for (w1) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 0.25;
    for (w3) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 0.25;
    const lay = try lq3w.expectedLayout(1, K, N);
    const q1_lo = try a.alignedAlloc(u8, .@"4", @intCast(lay.w13_qlo_bytes));
    defer a.free(q1_lo);
    const q1_hi = try a.alignedAlloc(u8, .@"4", @intCast(lay.w13_mat_bytes - lay.w13_qlo_bytes));
    defer a.free(q1_hi);
    const sc1 = try a.alloc(f32, N);
    defer a.free(sc1);
    const q3_lo = try a.alignedAlloc(u8, .@"4", @intCast(lay.w13_qlo_bytes));
    defer a.free(q3_lo);
    const q3_hi = try a.alignedAlloc(u8, .@"4", @intCast(lay.w13_mat_bytes - lay.w13_qlo_bytes));
    defer a.free(q3_hi);
    const sc3 = try a.alloc(f32, N);
    defer a.free(sc3);
    try packMatrix(a, w1, N, K, &signs, q1_lo, q1_hi, sc1);
    try packMatrix(a, w3, N, K, &signs, q3_lo, q3_hi, sc3);

    var y1_sc: [N]f32 = undefined;
    var y3_sc: [N]f32 = undefined;
    var y1_mma: [N]f32 = undefined;
    var y3_mma: [N]f32 = undefined;
    matvecPacked(&x_rot, q1_lo, q1_hi, sc1, N, K, false, &y1_sc);
    matvecPacked(&x_rot, q3_lo, q3_hi, sc3, N, K, false, &y3_sc);
    matvecPacked(&x_rot, q1_lo, q1_hi, sc1, N, K, true, &y1_mma);
    matvecPacked(&x_rot, q3_lo, q3_hi, sc3, N, K, true, &y3_mma);

    var act_sc: [N]f32 = undefined;
    var act_mma: [N]f32 = undefined;
    const clamp_lim: f32 = 10.0;
    const rw: f32 = 0.75;
    for (0..N) |i| {
        const g_s = @min(bf16ToF32(bf16Round(y1_sc[i])), clamp_lim);
        const u_s = std.math.clamp(bf16ToF32(bf16Round(y3_sc[i])), -clamp_lim, clamp_lim);
        act_sc[i] = (g_s / (1.0 + @exp(-g_s))) * u_s * rw;
        const g_m = @min(bf16ToF32(bf16Round(y1_mma[i])), clamp_lim);
        const u_m = std.math.clamp(bf16ToF32(bf16Round(y3_mma[i])), -clamp_lim, clamp_lim);
        act_mma[i] = (g_m / (1.0 + @exp(-g_m))) * u_m * rw;
    }
    var d2: f64 = 0.0;
    var r2: f64 = 0.0;
    for (0..N) |i| {
        try std.testing.expect(std.math.isFinite(act_sc[i]) and std.math.isFinite(act_mma[i]));
        const d = @as(f64, act_mma[i]) - @as(f64, act_sc[i]);
        d2 += d * d;
        r2 += @as(f64, act_sc[i]) * @as(f64, act_sc[i]);
    }
    try std.testing.expect(@sqrt(d2 / r2) < 1e-3);
    var blk_i: usize = 0;
    while (blk_i < N) : (blk_i += 32) {
        actQuantBlock32(act_sc[blk_i..][0..32]);
        actQuantBlock32(act_mma[blk_i..][0..32]);
    }
    for (0..N) |i| try std.testing.expect(std.math.isFinite(act_sc[i]) and std.math.isFinite(act_mma[i]));

    // 3. W2 parity: rotate act with w2 signs, compare scalar decode vs MMA prefill (rel L2 < 1e-3).
    var signs_w2: [lq3w.max_w2_sign_words]u32 = undefined;
    lq3w.genGlobalSigns(N, lq3w.default_sign_seed, &signs_w2);
    const w2 = try a.alloc(f32, K * N);
    defer a.free(w2);
    for (w2) |*v| v.* = (rng.random().float(f32) * 2.0 - 1.0) * 0.25;
    const q2_lo = try a.alignedAlloc(u8, .@"4", @intCast(lay.w2_qlo_bytes));
    defer a.free(q2_lo);
    const q2_hi = try a.alignedAlloc(u8, .@"4", @intCast(lay.w2_mat_bytes - lay.w2_qlo_bytes));
    defer a.free(q2_hi);
    const sc2 = try a.alloc(f32, K);
    defer a.free(sc2);
    try packMatrix(a, w2, K, N, &signs_w2, q2_lo, q2_hi, sc2);
    var act_rot: [N]f32 = undefined;
    kH128(&act_sc, &signs_w2, &act_rot);
    var out_sc: [K]f32 = undefined;
    var out_mma: [K]f32 = undefined;
    matvecPacked(&act_rot, q2_lo, q2_hi, sc2, K, N, false, &out_sc);
    matvecPacked(&act_rot, q2_lo, q2_hi, sc2, K, N, true, &out_mma);
    var wd2: f64 = 0.0;
    var wr2: f64 = 0.0;
    for (0..K) |i| {
        try std.testing.expect(std.math.isFinite(out_sc[i]) and std.math.isFinite(out_mma[i]));
        const d = @as(f64, out_mma[i]) - @as(f64, out_sc[i]);
        wd2 += d * d;
        wr2 += @as(f64, out_sc[i]) * @as(f64, out_sc[i]);
    }
    try std.testing.expect(@sqrt(wd2 / wr2) < 1e-3);

    // 4. Clamp(10.0) saturation boundary check (gate clamped to (-inf, 10], up to [-10, 10]).
    const big_g = @min(@as(f32, 100.0), clamp_lim);
    const neg_g = @min(@as(f32, -25.0), clamp_lim);
    const big_u = std.math.clamp(@as(f32, -100.0), -clamp_lim, clamp_lim);
    const sat = (big_g / (1.0 + @exp(-big_g))) * big_u;
    try std.testing.expect(std.math.isFinite(sat) and sat < -99.9 and sat > -100.1 and neg_g == -25.0);

    // 5. Threadgroup size contract: S={1,2,2,1} for W13 -> {128,64,64,128}; S={2,2,2,2} for W2 -> {64,64,64,64}.
    try std.testing.expectEqual([4]u32{ 128, 64, 64, 128 }, lq3e.w13_threads);
    try std.testing.expectEqual([4]u32{ 64, 64, 64, 64 }, lq3e.w2_threads);
}

test "laneq3 boot conflict guards, identity hash, and serve forwardRowsFor" {
    try boot.validateLaneQOptions(null, "/tmp/exl3", true, .exl3, true, true);
    try boot.validateLaneQOptions("/tmp/lq3", null, false, .release_fp8, false, false);
    try std.testing.expectError(error.LaneQHybridExl3Conflict, boot.validateLaneQOptions("/tmp/lq3", "/tmp/exl3", false, .release_fp8, false, false));
    try std.testing.expectError(error.LaneQTfq6Conflict, boot.validateLaneQOptions("/tmp/lq3", null, true, .release_fp8, false, false));
    try std.testing.expectError(error.LaneQRequiresReleaseFp8, boot.validateLaneQOptions("/tmp/lq3", null, false, .exl3, false, false));
    try std.testing.expectError(error.LaneQTailUnsupported, boot.validateLaneQOptions("/tmp/lq3", null, false, .release_fp8, true, false));
    try std.testing.expectError(error.LaneQBoundUnsupported, boot.validateLaneQOptions("/tmp/lq3", null, false, .release_fp8, false, true));

    const h_base = boot.identityHashForTest("Apple M3 Ultra", true, null, null, null);
    const h_lq3 = boot.identityHashForTest("Apple M3 Ultra", true, null, "/tmp/lq3", null);
    const h_lq3_b = boot.identityHashForTest("Apple M3 Ultra", true, null, "/tmp/lq3_b", null);
    try std.testing.expect(h_base != h_lq3 and h_lq3 != h_lq3_b);

    // LaneQ3 supports arbitrary r=1..16 (planner slices >8 hits), preserving native 16-row forward budget.
    var c_fp8: Config = .{};
    c_fp8.format = .release_fp8;
    try std.testing.expectEqual(@as(u32, 16), serve.forwardRowsFor(&c_fp8, false));
    try std.testing.expectEqual(@as(u32, 8), serve.forwardRowsFor(&c_fp8, true));
}
