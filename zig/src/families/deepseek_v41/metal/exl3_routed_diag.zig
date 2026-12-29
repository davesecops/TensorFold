//! Actual bound routed-MoE kernel resolution, (model, codebook)-scoped dispatch logging, and multiplicity helpers.
const std = @import("std");
const xe = @import("experts_exl3.zig");
const x3 = @import("exl3_proj").exl3_projection;
const x3_fast = @import("exl3_proj").exl3_fast;
const x3_oz_ms = @import("exl3_proj").exl3_ozaki_moe.small;
const x3_dec = @import("exl3_decode_lane.zig");

pub const BoundKernel = enum(u5) {
    a9_h5_moe_r1_direct = 0,
    a9_h5_moe_r1_r2_8 = 1,
    oz_moe_s_r1_h5_direct = 2,
    oz_moe_s_r1_h6_direct = 3,
    oz_moe_s_h5_indirect = 4,
    oz_moe_s_h6_indirect = 5,
    oz_moe_s_mixed_indirect = 6,
    fast_moe_rows = 7,
    fast_moe_multi = 8,
    fast_moe_buckets = 9,
    fast_moe128_buckets = 10,
    fast_moe128_direct = 11,
    fast_routed_h5mcg32 = 12,
    fast_routed_narrow32 = 13,
    fast_routed_narrow16 = 14,
    exact_twosum = 15,
    exact_twosum_lean = 16,

    pub fn label(k: BoundKernel) []const u8 {
        return switch (k) {
            .a9_h5_moe_r1_direct => "tf_dsv41_a9_h5_moe_r1(direct)",
            .a9_h5_moe_r1_r2_8 => "tf_dsv41_a9_h5_moe_r1/r2_8(indirect)",
            .oz_moe_s_r1_h5_direct => "tf_oz_moe_s_r1_h5(direct)",
            .oz_moe_s_r1_h6_direct => "tf_oz_moe_s_r1_h6(direct)",
            .oz_moe_s_h5_indirect => "tf_oz_moe_s_r1_h5+multi_h5(indirect)",
            .oz_moe_s_h6_indirect => "tf_oz_moe_s_r1_h6+multi_h6(indirect)",
            .oz_moe_s_mixed_indirect => "tf_oz_moe_s_r1+multi_h5+h6(indirect)",
            .fast_moe_rows => "tf_exl3_fast_moe_rows_r1..r4(indirect)",
            .fast_moe_multi => "tf_exl3_fast_moe_multi_{r1_32,h6_r4,h5_r4,h8_r4,other}(indirect)",
            .fast_moe_buckets => "tf_exl3_fast_moe_{h6_r1,h6_r4,h5_r4,h8_r4,h4_r4,other}(indirect)",
            .fast_moe128_buckets => "tf_exl3_fast_moe128_{h6_r1,h6_r4,h5_r4,h8_r4,h4_r4,other}(indirect)",
            .fast_moe128_direct => "tf_exl3_fast_moe128_direct(direct)",
            .fast_routed_h5mcg32 => "tf_exl3_fast_routed_h5mcg32(direct)",
            .fast_routed_narrow32 => "tf_exl3_fast_routed_narrow32(direct)",
            .fast_routed_narrow16 => "tf_exl3_fast_routed_narrow(direct)",
            .exact_twosum => "tf_dsv41_x3_up/down(direct)",
            .exact_twosum_lean => "tf_dsv41_x3_up_lean/down_lean(direct)",
        };
    }
};

pub const BoundDispatch = struct { gu: BoundKernel, dn: BoundKernel };

pub fn boundExact(lean: bool) BoundDispatch {
    const k: BoundKernel = if (lean) .exact_twosum_lean else .exact_twosum;
    return .{ .gu = k, .dn = k };
}

pub fn boundA9H5(rows: u32) BoundDispatch {
    const k: BoundKernel = if (rows == 1) .a9_h5_moe_r1_direct else .a9_h5_moe_r1_r2_8;
    return .{ .gu = k, .dn = k };
}

/// Exact GU/down kernel pair bound by Wave 4's default Apple9 scalar h5 MCG lane.
pub fn boundScalarH5(rows: u32) BoundDispatch {
    const k: BoundKernel = if (rows == 1) .fast_routed_h5mcg32 else .fast_moe_rows;
    return .{ .gu = k, .dn = k };
}

fn ozakiKernel(rows: u32, wk: x3_oz_ms.WidthKind) BoundKernel {
    const direct = rows == 1 and wk != .mixed;
    return switch (wk) {
        .h5 => if (direct) .oz_moe_s_r1_h5_direct else .oz_moe_s_h5_indirect,
        .h6 => if (direct) .oz_moe_s_r1_h6_direct else .oz_moe_s_h6_indirect,
        .mixed, .unsupported => .oz_moe_s_mixed_indirect,
    };
}

pub fn boundOzakiSmall(rows: u32, gu_wk: x3_oz_ms.WidthKind, dn_wk: x3_oz_ms.WidthKind) BoundDispatch {
    return .{ .gu = ozakiKernel(rows, gu_wk), .dn = ozakiKernel(rows, dn_wk) };
}

pub fn routedPassKernel(n: u32, h5_mcg: bool) BoundKernel {
    const wide = x3_fast.encode.routed32_default and n % 32 == 0;
    return if (wide) (if (h5_mcg) .fast_routed_h5mcg32 else .fast_routed_narrow32) else .fast_routed_narrow16;
}

/// Exact GU/down kernel pair bound by `exl3_decode_lane.moeFastDecodeRestPost` (lines 561, 656, 672).
pub fn boundFastDecode(rows: u32, hidden: u32, expert_width: u32, topk: u32, h5_mcg: bool) BoundDispatch {
    const slots = @as(usize, rows) * topk;
    const gu_slots = 2 * slots;
    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128;
    if (use_multi) return .{ .gu = .fast_moe_multi, .dn = .fast_moe_multi };
    return .{ .gu = routedPassKernel(expert_width, h5_mcg), .dn = routedPassKernel(hidden, h5_mcg) };
}

/// Exact GU/down kernel pair bound by `exl3_decode_lane.hybridRoutedFinish` from the live `HybridPlan`.
pub fn boundHybridRouted(hp: x3_dec.HybridPlan, hidden: u32, expert_width: u32, h5_mcg: bool) BoundDispatch {
    if (hp.use_rows_walk) return .{ .gu = .fast_moe_rows, .dn = .fast_moe_rows };
    if (hp.use_multi) return .{ .gu = .fast_moe_multi, .dn = .fast_moe_multi };
    return .{ .gu = routedPassKernel(expert_width, h5_mcg), .dn = routedPassKernel(hidden, h5_mcg) };
}

fn encodeIndexedKernel(prefer_moe128: bool, has_apple9: bool, h5_mcg: bool, no_mul1: bool, grouped_rows: bool, k: u32, n: u32, pass_rows: usize, scratch_avail: usize) BoundKernel {
    const part = x3_fast.partialsOffset(k, n, pass_rows) catch std.math.maxInt(usize);
    const can_plan = pass_rows <= x3_fast.moe_plan_max_rows and (pass_rows >= 15 and !no_mul1) and
        part <= scratch_avail and scratch_avail - part >= x3_fast.moe_plan_bytes;
    if (prefer_moe128 and can_plan) return .fast_moe128_buckets;
    if (!prefer_moe128 and can_plan) return if (has_apple9 and pass_rows <= 128) .fast_moe_multi else .fast_moe_buckets;
    if (prefer_moe128) return .fast_moe128_direct;
    if (grouped_rows and n % 32 == 0) return .fast_moe_rows;
    return routedPassKernel(n, h5_mcg);
}

/// Exact GU/down kernel pair bound by `exl3_lane.expertsFastPost` + `exl3_fast_encode.encodeIndexed`.
pub fn boundExpertsFast(prefer_moe128: bool, has_apple9: bool, h5_mcg: bool, no_mul1: bool, rows: u32, hidden: u32, expert_width: u32, topk: u32, scratch_avail: usize) BoundDispatch {
    const slots = @as(usize, rows) * topk;
    const gu_slots = 2 * slots;
    const grouped = h5_mcg and rows >= 2 and slots <= x3_fast.moe_rows_max_slots and !prefer_moe128;
    return .{
        .gu = encodeIndexedKernel(prefer_moe128, has_apple9, h5_mcg, no_mul1, grouped, hidden, expert_width, gu_slots, scratch_avail),
        .dn = encodeIndexedKernel(prefer_moe128, has_apple9, h5_mcg, no_mul1, grouped, expert_width, hidden, slots, scratch_avail),
    };
}

/// Lock-free (model, table-profile, path, gu, dn) deduplication cache (64 distinct keys, 0 steady-state scans).
pub const DispatchLogCache = struct {
    keys: [64]std.atomic.Value(u64) = @splat(.init(0)),

    pub fn makeFastKey(model_id: u64, path_id: u2, bound: BoundDispatch, h5_mcg: bool, no_mul1: bool, gu_mask: u8, dn_mask: u8, table_digest: u64) u64 {
        var h: u64 = model_id *% 0x9E37_79B9_7F4A_7C15;
        const meta: u64 = (@as(u64, path_id) << 30) | (@as(u64, @backingInt(bound.gu)) << 25) |
            (@as(u64, @backingInt(bound.dn)) << 20) | (@as(u64, @intFromBool(h5_mcg)) << 19) |
            (@as(u64, @intFromBool(no_mul1)) << 18) | (@as(u64, gu_mask) << 8) | dn_mask;
        h ^= meta *% 0xBF58_476D_1CE4_E5B9;
        h ^= table_digest *% 0x94D0_49BB_1331_11EB;
        h ^= h >> 30;
        h *%= 0xBF58_476D_1CE4_E5B9;
        h ^= h >> 31;
        return if (h == 0) 1 else h;
    }

    pub fn makeFullKey(model_id: u64, path_id: u2, bound: BoundDispatch, prof: xe.TableProfile) u64 {
        var h: u64 = model_id *% 0x517C_C1B7_2722_0A95;
        const meta: u64 = (@as(u64, path_id) << 30) | (@as(u64, @backingInt(bound.gu)) << 25) |
            (@as(u64, @backingInt(bound.dn)) << 20);
        h ^= meta *% 0x94D0_49BB_1331_11EB;
        h ^= xe.profileDigest(prof) *% 0xBF58_476D_1CE4_E5B9;
        h ^= h >> 27;
        return if (h == 0) 2 else h;
    }

    /// Returns true on first insertion of `key`; false if already recorded (lock-free CAS linear probe).
    pub fn record(c: *DispatchLogCache, key: u64) bool {
        const start: usize = @intCast(key & 63);
        for (0..64) |step| {
            const idx = (start + step) & 63;
            const cur = c.keys[idx].load(.monotonic);
            if (cur == key) return false;
            if (cur == 0) {
                if (c.keys[idx].cmpxchgStrong(0, key, .monotonic, .monotonic)) |prev| {
                    if (prev == key) return false;
                } else return true;
            }
        }
        return false;
    }
};

var fast_log_cache: DispatchLogCache = .{};
var full_log_cache: DispatchLogCache = .{};

/// Two-stage fast+full gate over descriptor slices (exact CPU twin of `logBoundDispatch` for host tests).
pub fn recordProfileIfNew(
    fast_cache: *DispatchLogCache,
    full_cache: *DispatchLogCache,
    model_id: u64,
    path_id: u2,
    bound: BoundDispatch,
    h5_mcg: bool,
    no_mul1: bool,
    gu_mask: u8,
    dn_mask: u8,
    precomputed_digest: u64,
    gate: []const x3.ExpertDescriptor,
    up_d: []const x3.ExpertDescriptor,
    down_d: []const x3.ExpertDescriptor,
) ?xe.TableProfile {
    const td = if (precomputed_digest != 0) precomputed_digest else xe.profileDigest(xe.inspectDescriptors(gate, up_d, down_d));
    const fkey = DispatchLogCache.makeFastKey(model_id, path_id, bound, h5_mcg, no_mul1, gu_mask, dn_mask, td);
    if (!fast_cache.record(fkey)) return null;
    const prof = xe.inspectDescriptors(gate, up_d, down_d);
    const full_key = DispatchLogCache.makeFullKey(model_id, path_id, bound, prof);
    if (!full_cache.record(full_key)) return null;
    return prof;
}

/// Log actual bound GU/down kernels and codebook marker once per `(model, table-profile, path, gu, dn)`.
pub fn logBoundDispatch(model_id: u64, path_tag: []const u8, path_id: u2, rows: u32, t: xe.Tables, bound: BoundDispatch, apple9_fast: bool, ozaki_small: bool) void {
    const fkey = DispatchLogCache.makeFastKey(model_id, path_id, bound, t.h5_mcg, t.no_mul1, t.gu_multi_mask, t.dn_multi_mask, xe.tableDigest(t));
    if (!fast_log_cache.record(fkey)) return;
    const prof = xe.inspectTables(t);
    const full_key = DispatchLogCache.makeFullKey(model_id, path_id, bound, prof);
    if (!full_log_cache.record(full_key)) return;
    std.log.info(
        "dsv41 metal: routed EXL3 [{s}] model=0x{x} rows={d} codebook={s} (mcg={d} mul1={d} inst3={d} hmask=0x{x}) gu={s} dn={s} apple9_fast={} ozaki_small={}",
        .{ path_tag, model_id & 0xFFFF, rows, prof.codebook.label(), prof.mcg_count, prof.mul1_count, prof.inst3_count, prof.halves_mask, bound.gu.label(), bound.dn.label(), apple9_fast, ozaki_small },
    );
}

/// Pure-CPU twin of `tf_dsv41_a9_h5_rotate_gu` direct R=1 multiplicity stats writer (`stats[0..8]`).
pub fn accumulateDirectStats(picks: []const u32, expert_count: u32, stats: *[8]u32) void {
    const n: usize = @min(picks.len, 8);
    var vp: u32 = 0;
    var dist: u32 = 0;
    var c4: u32 = 0;
    var c8: u32 = 0;
    var r28: u32 = 0;
    for (0..n) |i| {
        const ei = picks[i];
        if (ei >= expert_count) continue;
        vp += 1;
        var bef: u32 = 0;
        var aft: u32 = 0;
        for (0..n) |j| if (picks[j] == ei) {
            if (j < i) bef += 1 else if (j > i) aft += 1;
        };
        if (bef == 0) dist += 1;
        if ((bef & 3) == 0) c4 += 1;
        if ((bef & 7) == 0) {
            c8 += 1;
            if (aft >= 1) r28 += 1;
        }
    }
    stats[1] += 1;
    stats[2] += vp;
    stats[3] += dist;
    stats[4] += c4;
    stats[5] += c8;
    stats[6] += r28;
    stats[7] += vp;
}

/// Pure-CPU twin of `tf_dsv41_a9_h5_moe_plan` multi-row multiplicity stats writer (`stats[0..8]`).
pub fn accumulatePlanStats(picks: []const u32, expert_count: u32, stats: *[8]u32) void {
    const n: usize = @min(picks.len, xe.a9_h5_max_slots);
    var vp: u32 = 0;
    var dist: u32 = 0;
    var c4: u32 = 0;
    var c0: u32 = 0;
    var c1: u32 = 0;
    for (0..n) |i| {
        const ei = picks[i];
        if (ei >= expert_count) continue;
        vp += 1;
        var bef: u32 = 0;
        var aft: u32 = 0;
        for (0..n) |j| if (picks[j] == ei) {
            if (j < i) bef += 1 else if (j > i) aft += 1;
        };
        if (bef == 0) dist += 1;
        if ((bef & 3) == 0) c4 += 1;
        if ((bef & 7) == 0) {
            if (@min(@as(u32, 8), aft + 1) > 1) c1 += 1 else c0 += 1;
        }
    }
    stats[0] += 1;
    stats[2] += vp;
    stats[3] += dist;
    stats[4] += c4;
    stats[5] += c0 + c1;
    stats[6] += c1;
}
