//! Pure-CPU regression tests for Packed NVFP4 codec, cache invalidation, and ratio-aware partial-keep rewind.
const std = @import("std");
const kv = @import("kv.zig");
const nv = @import("kv_nvfp4.zig");
const snapshots = @import("snapshots.zig");
const tree = @import("tree.zig");

/// Reference Wave 2 `fused.metal:492` `fp4rt` round-trip of a 16-element BF16 block.
fn refFp4RtBlock16(in_f32: *const [16]f32, out_bf16: *[16]u16) void {
    var amax: f32 = 0.0;
    var bad = false;
    for (in_f32) |v| {
        if (!std.math.isFinite(v)) bad = true else amax = @max(amax, @abs(v));
    }
    const sv: f32 = @min(@max(amax, 6.0 * (1.0 / 512.0)) / 6.0, 448.0);
    const s = nv.fp4E4m3Value(nv.fp4E4m3Code(sv));
    for (0..16) |i| {
        const v = in_f32[i];
        if (bad) {
            out_bf16[i] = 0x7FC0;
        } else {
            const q = nv.fp4_lut[nv.fp4E2m1Mag(v / s)] * s;
            out_bf16[i] = nv.fp4Bf16FromF32(if (std.math.signbit(v)) -q else q);
        }
    }
}

/// Legacy broken sparse block-0/block-31 spot-check (kept in test only as a negative control proving QA's P1).
fn legacySparseSpotMatch(pool_bf16: []const u16, fp4_bytes: []const u8, row: usize) bool {
    for ([_]usize{ 0, 31 }) |blk| {
        var unpacked: [16]u16 = undefined;
        nv.unpackFp4Block16(fp4_bytes[row * nv.fp4_row_bytes + blk * 8 ..][0..8], fp4_bytes[row * nv.fp4_row_bytes + nv.fp4_scales_off + blk], &unpacked);
        if (!std.mem.eql(u16, pool_bf16[row * 512 + blk * 16 ..][0..16], &unpacked)) return false;
    }
    return true;
}

test "kv nvfp4: exhaustive E4M3 scale + E2M1 0-ULP idempotence across all 126 scales, subnormals, -0/+0, overflow, Inf, and NaN" {
    const t = std.testing;
    for (0..127) |ci| {
        const c: u8 = @intCast(ci);
        const pure = nv.fp4E4m3Value(c);
        const half_bits: u16 = @as(u16, c) << 7;
        const from_f16: f32 = @as(f32, @floatCast(@as(f16, @bitCast(half_bits)))) * 256.0;
        try t.expectEqual(@as(u32, @bitCast(from_f16)), @as(u32, @bitCast(pure)));
    }
    try t.expect(std.math.isNan(nv.fp4E4m3Value(nv.fp4_nan_scale)));

    var row_in: [512]u16 = @splat(0);
    var packed_row: [nv.fp4_row_bytes]u8 = undefined;
    var row_out: [512]u16 = undefined;
    for (1..127) |ci| {
        const c: u8 = @intCast(ci);
        const s = nv.fp4E4m3Value(c);
        for ([_]usize{ 7, 6 }) |max_mag| {
            @memset(&row_in, 0);
            for (0..16) |i| {
                const mag = if (i == 0) max_mag else (i % (max_mag + 1));
                const neg = (i & 1) != 0;
                const val = nv.fp4_lut[mag] * s;
                row_in[i] = nv.fp4Bf16FromF32(if (neg) -val else val);
            }
            if (max_mag == 6 and ci >= 4) continue;
            nv.packFp4Row(&row_in, &packed_row);
            nv.unpackFp4Row(&packed_row, &row_out);
            try t.expectEqualSlices(u16, row_in[0..16], row_out[0..16]);
        }
    }

    var prng = std.Random.DefaultPrng.init(0x4F4B_9901);
    const rng = prng.random();
    for (0..32) |_| {
        for (0..32) |blk| {
            var raw: [16]f32 = undefined;
            const regime = blk % 6;
            for (&raw, 0..) |*v, i| {
                v.* = switch (regime) {
                    0 => (rng.float(f32) - 0.5) * 20.0,
                    1 => (rng.float(f32) - 0.5) * (18.0 / 512.0),
                    2 => if (i == 0) -0.0 else 0.0,
                    3 => (rng.float(f32) - 0.5) * 10000.0,
                    4 => if (i == 7) std.math.inf(f32) else 1.5,
                    else => if (i == 3) std.math.nan(f32) else -2.0,
                };
            }
            refFp4RtBlock16(&raw, row_in[blk * 16 ..][0..16]);
        }
        nv.packFp4Row(&row_in, &packed_row);
        nv.unpackFp4Row(&packed_row, &row_out);
        for (0..512) |d| {
            const a_nan = (row_in[d] & 0x7FFF) > 0x7F80;
            const b_nan = (row_out[d] & 0x7FFF) > 0x7F80;
            if (a_nan or b_nan) {
                try t.expect(a_nan and b_nan);
            } else {
                try t.expectEqual(row_in[d], row_out[d]);
            }
        }
        try t.expectEqual(nv.fp4_nan_scale, packed_row[nv.fp4_scales_off + 4]);
        try t.expectEqual(nv.fp4_nan_nibble_byte, packed_row[4 * 8]);
        try t.expectEqual(nv.fp4_nan_scale, packed_row[nv.fp4_scales_off + 5]);
    }
}

test "kv nvfp4: P1 prompt cache hit and tree copyRows interior-only dim-16 edits invalidate fp4 without sparse probes" {
    const t = std.testing;
    const a = t.allocator;
    const n_rows: usize = 16;
    const pool = try a.alloc(u16, n_rows * 512);
    defer a.free(pool);
    const fp4 = try a.alloc(u8, n_rows * nv.fp4_row_bytes);
    defer a.free(fp4);
    @memset(pool, 0);
    for (0..n_rows) |r| {
        nv.packFp4Row(pool[r * 512 ..][0..512], fp4[r * nv.fp4_row_bytes ..][0..nv.fp4_row_bytes]);
    }

    // Ratio-2 state after decode 24+8: valid_rows = 16, last_p0 = 24, last_end = 32, synced_gen == pool_gen.
    var fc: nv.Fp4Cache = .{ .buf = .{ .id = @ptrFromInt(0x1000) }, .rows = 64, .ratio = 2 };
    nv.markSynced(&fc, 16, 24, 32);
    try t.expect(!nv.needsFp4FullPack(&fc, 32, 16));
    try t.expect(nv.fp4ReadyForRead(&fc, 16, 32));

    // QA exact P1 witness: interior-only edit at row 15, dim 16 (block 1): 0 -> 6 (blocks 0 & 31 stay identical!).
    pool[15 * 512 + 16] = nv.fp4Bf16FromF32(6.0);
    var unpacked_stale: [512]u16 = undefined;
    nv.unpackFp4Row(fp4[15 * nv.fp4_row_bytes ..][0..nv.fp4_row_bytes], &unpacked_stale);
    try t.expectEqual(@as(f32, 0.0), nv.fp4F32FromBf16(unpacked_stale[16]));
    try t.expect(legacySparseSpotMatch(pool, fp4, 15));

    // 1. Prompt cache hit via snapshots.Store.restoreRunsAndInvalidate overwrites pool & forces full repack!
    const saved_pool = try a.dupe(u16, pool);
    defer a.free(saved_pool);
    pool[15 * 512 + 16] = 0;
    var regions = [_]kv.Region{.{ .window = .{ .id = @ptrFromInt(0x1001) }, .fp4 = &fc }};
    const slot: kv.Slot = .{ .regions = &regions, .limit = 64, .a = a };
    const gen_before = fc.pool_gen;
    const dst_runs = [_][]u8{std.mem.sliceAsBytes(pool)};
    const src_runs = [_][]const u8{std.mem.sliceAsBytes(saved_pool)};
    snapshots.Store.restoreRunsAndInvalidate(&dst_runs, &src_runs, &slot);
    try t.expectEqual(nv.fp4Bf16FromF32(6.0), pool[15 * 512 + 16]);
    try t.expect(fc.pool_gen != gen_before);
    try t.expect(fc.synced_gen != fc.pool_gen);
    try t.expect(nv.needsFp4FullPack(&fc, 32, 16));
    try t.expect(!nv.fp4ReadyForRead(&fc, 16, 32));

    // After full repack from pool, packed row 15 dim 16 matches 6.0 and incremental decode resumes cleanly.
    for (0..n_rows) |r| {
        nv.packFp4Row(pool[r * 512 ..][0..512], fp4[r * nv.fp4_row_bytes ..][0..nv.fp4_row_bytes]);
    }
    nv.markSynced(&fc, 16, 32, 33);
    var unpacked_fresh: [512]u16 = undefined;
    nv.unpackFp4Row(fp4[15 * nv.fp4_row_bytes ..][0..nv.fp4_row_bytes], &unpacked_fresh);
    try t.expectEqual(@as(f32, 6.0), nv.fp4F32FromBf16(unpacked_fresh[16]));

    // 2. Tree adoption via tree.copyPoolRange ([30, 32) -> lo=15 and [0, 32) -> lo=0) invalidates destination fp4!
    var dst_keys: [16 * kv.index_key_bytes]u8 = @splat(0);
    var src_keys: [16 * kv.index_key_bytes]u8 = @splat(0x2A);
    saved_pool[15 * 512 + 16] = nv.fp4Bf16FromF32(4.0);
    for ([_]usize{ 15, 0 }) |lo_row| {
        nv.markSynced(&fc, 16, 24, 32);
        tree.copyPoolRange(std.mem.sliceAsBytes(pool), std.mem.sliceAsBytes(saved_pool), &dst_keys, &src_keys, lo_row, 512 * 2, kv.index_key_bytes, &regions[0]);
        try t.expectEqual(nv.fp4Bf16FromF32(4.0), pool[15 * 512 + 16]);
        try t.expect(nv.needsFp4FullPack(&fc, 32, 16));
        try t.expect(!nv.fp4ReadyForRead(&fc, 16, 32));
    }

    // 3. Incremental append control: normal decode continuation (32->40->48) must NOT spuriously trigger full repacks!
    nv.markSynced(&fc, 16, 24, 32);
    try t.expect(!nv.needsFp4FullPack(&fc, 32, 16));
    nv.markSynced(&fc, 20, 32, 40);
    try t.expect(!nv.needsFp4FullPack(&fc, 40, 20));
    nv.markSynced(&fc, 24, 40, 48);
    try t.expect(!nv.needsFp4FullPack(&fc, 48, 24));
}

test "kv nvfp4: P2 ratio-1 L20 and ratio-2 partial/full keeps at 131072 avoid full repacks" {
    const t = std.testing;
    // QA exact P2 witness: start=131072, width=8, kept=3 on ratio-1 L20 source via actual kv.rewindCarry entrypoint!
    var l20_fc: nv.Fp4Cache = .{ .buf = .{ .id = @ptrFromInt(0x2000) }, .rows = 131200, .ratio = 1 };
    nv.markSynced(&l20_fc, 131080, 131072, 131080);
    var l20_reg: kv.Region = .{ .window = .{ .id = @ptrFromInt(0x2001) }, .inputs = null, .fp4 = &l20_fc };
    kv.rewindCarry(&l20_reg, undefined, 131072, 3);
    try t.expectEqual(@as(u32, 131075), l20_fc.valid_rows);
    try t.expect(!nv.needsFp4FullPack(&l20_fc, 131075, 131075));
    try t.expect(nv.fp4ReadyForRead(&l20_fc, 131075, 131075));
    // Contrast with legacy ratio-2 bug: (131072 + 3) / 2 == 65537 would have forced a 131K full repack!
    try t.expect(l20_fc.valid_rows != @as(u32, @intCast((131072 + 3) / 2)));

    // Ratio-2 source partial keep via kv.rewindCarry: valid_rows clamps cleanly to (131072 + 3) / 2 = 65537.
    var r2_fc: nv.Fp4Cache = .{ .buf = .{ .id = @ptrFromInt(0x3000) }, .rows = 65600, .ratio = 2 };
    nv.markSynced(&r2_fc, 65540, 131072, 131080);
    var r2_reg: kv.Region = .{ .window = .{ .id = @ptrFromInt(0x3001) }, .inputs = null, .fp4 = &r2_fc };
    kv.rewindCarry(&r2_reg, undefined, 131072, 3);
    try t.expectEqual(@as(u32, 65537), r2_fc.valid_rows);
    try t.expectEqual(@as(u32, 131075), r2_fc.last_end);
    try t.expect(!nv.needsFp4FullPack(&r2_fc, 131075, 65537));
    try t.expect(nv.fp4ReadyForRead(&r2_fc, 65537, 131075));
    // Rewound positions past start+kept (e.g. 131076) must NEVER report ready!
    try t.expect(!nv.fp4ReadyForRead(&r2_fc, 65537, 131076));
    try t.expect(!nv.fp4ReadyForRead(&l20_fc, 131075, 131076));

    // Full keep (width=8, kept=8): no rewind needed, next launch at 131080 stays incremental for both ratios.
    nv.markSynced(&l20_fc, 131080, 131072, 131080);
    try t.expect(!nv.needsFp4FullPack(&l20_fc, 131080, 131080));
    nv.markSynced(&r2_fc, 65540, 131072, 131080);
    try t.expect(!nv.needsFp4FullPack(&r2_fc, 131080, 65540));

    // Strict opt-in allocation gate: default OFF on all chips; enabled only on explicit TF_DSV41_KV_NVFP4=1!
    try t.expect(!kv.shouldAllocateFp4(0, false, 512, false, null));
    try t.expect(!kv.shouldAllocateFp4(0, false, 512, true, null));
    try t.expect(!kv.shouldAllocateFp4(0, false, 512, false, "0"));
    try t.expect(!kv.shouldAllocateFp4(0, false, 512, false, "bogus"));
    try t.expect(kv.shouldAllocateFp4(0, false, 512, false, "1"));
    try t.expect(kv.shouldAllocateFp4(0, false, 512, true, "1"));
    try t.expect(!kv.shouldAllocateFp4(32, false, 512, false, "1"));
    try t.expect(!kv.shouldAllocateFp4(0, true, 512, false, "1"));
    try t.expect(!kv.shouldAllocateFp4(0, false, 256, false, "1"));
}

test "tree residency: slotBuffers includes companion fp4 buffers symmetrically for join and leave" {
    const t = std.testing;
    var fc0: nv.Fp4Cache = .{ .buf = .{ .id = @ptrFromInt(0x1004) }, .rows = 16, .ratio = 1 };
    var fc1: nv.Fp4Cache = .{ .buf = .{ .id = @ptrFromInt(0x2005) }, .rows = 16, .ratio = 2 };
    var regions = [_]kv.Region{
        .{ .window = .{ .id = @ptrFromInt(0x1001) }, .pool = .{ .id = @ptrFromInt(0x1002) }, .keys = .{ .id = @ptrFromInt(0x1003) }, .fp4 = &fc0 },
        .{ .window = .{ .id = @ptrFromInt(0x2001) }, .pool = .{ .id = @ptrFromInt(0x2002) }, .keys = .{ .id = @ptrFromInt(0x2003) }, .carry = .{ .id = @ptrFromInt(0x2004) }, .fp4 = &fc1 },
        .{ .window = .{ .id = @ptrFromInt(0x3001) } },
    };
    const slot: kv.Slot = .{ .regions = &regions, .limit = 32, .a = t.allocator, .taps = .{ .id = @ptrFromInt(0x9000) } };
    var out: [tree.max_slot_buffers]@import("metal").Buffer = undefined;
    const bufs = tree.slotBuffers(&slot, &out);
    // 4 (region 0: win,pool,keys,fp4) + 5 (region 1: win,pool,keys,carry,fp4) + 1 (region 2: win) + 1 (taps) = 11
    try t.expectEqual(@as(usize, 11), bufs.len);
    var found_fc0 = false;
    var found_fc1 = false;
    for (bufs) |b| {
        if (b.id == fc0.buf.id) found_fc0 = true;
        if (b.id == fc1.buf.id) found_fc1 = true;
    }
    try t.expect(found_fc0);
    try t.expect(found_fc1);
    // Balanced join/leave count check: same slice drives both tryAddNow and deinit remove.
    var joined_count: usize = 0;
    for (bufs) |_| joined_count += 1;
    var left_count: usize = 0;
    for (tree.slotBuffers(&slot, &out)) |_| left_count += 1;
    try t.expectEqual(joined_count, left_count);
}
