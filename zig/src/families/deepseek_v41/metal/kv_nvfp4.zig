//! Pure-CPU Packed NVFP4 (288 B/row) reference codec and deterministic Fp4Cache sync state machine.
const std = @import("std");
const mtl = @import("metal");

/// Packed NVFP4 compressed latent row layout: 256 B E2M1 nibbles + 32 B E4M3 scales (32-byte aligned).
pub const fp4_row_bytes: usize = 288;
pub const fp4_scales_off: usize = 256;
pub const fp4_nan_scale: u8 = 0x7F;
pub const fp4_nan_nibble_byte: u8 = 0x11;

/// Companion packed NVFP4 shadow cache for a KV source region's compressed pool (indirected on `Region`).
pub const Fp4Cache = struct {
    buf: mtl.Buffer,
    rows: u32,
    ratio: u32 = 2,
    valid_rows: u32 = 0,
    last_p0: u32 = 0,
    last_end: u32 = 0,
    pool_gen: u64 = 1,
    synced_gen: u64 = 0,
};

/// Mark an NVFP4 shadow cache stale after any out-of-band BF16 pool mutation (snapshot restore, copyRows, clear).
pub fn markInvalid(fc: *Fp4Cache) void {
    fc.pool_gen +%= 1;
    if (fc.pool_gen == 0) fc.pool_gen = 1;
    fc.valid_rows = 0;
    fc.last_p0 = 0;
    fc.last_end = 0;
}

/// Mark an NVFP4 shadow cache synchronized through `[0..post_rows)` for decode span `[p0 .. end)`.
pub fn markSynced(fc: *Fp4Cache, post_rows: u32, p0: u32, end: u32) void {
    fc.valid_rows = @min(post_rows, fc.rows);
    fc.last_p0 = p0;
    fc.last_end = end;
    fc.synced_gen = fc.pool_gen;
}

/// Clamp `valid_rows` and `last_end` after a partial keep (`kept` rows kept from `start`) using the layer's true ratio.
pub fn rewindCache(fc: *Fp4Cache, start: u64, kept: u32) void {
    const ratio: u64 = @max(fc.ratio, 1);
    const keep_end_u64: u64 = start + kept;
    const keep_end: u32 = @intCast(@min(keep_end_u64, std.math.maxInt(u32)));
    const kept_rows: u32 = @intCast(@min(keep_end_u64 / ratio, fc.rows));
    fc.valid_rows = @min(fc.valid_rows, kept_rows);
    fc.last_end = @min(fc.last_end, keep_end);
    if (fc.last_p0 > keep_end) fc.last_p0 = keep_end;
}

/// True when `[0..pre_rows)` must be repacked from `region.pool` before packing this launch's newly published rows.
pub fn needsFp4FullPack(fc: *const Fp4Cache, p0: u32, pre_rows: u32) bool {
    if (pre_rows == 0) return false;
    if (fc.synced_gen != fc.pool_gen) return true;
    if (fc.valid_rows < pre_rows) return true;
    if (fc.last_end == 0) return true;
    if (p0 < fc.last_p0 + 1 or p0 > fc.last_end) return true;
    return false;
}

/// True when a consumer (target non-source layer or DSpine2 L20 reader) can directly read `[0..need_rows)` from `fp4`.
pub fn fp4ReadyForRead(fc: *const Fp4Cache, need_rows: u32, min_end: u64) bool {
    return need_rows > 0 and fc.synced_gen == fc.pool_gen and fc.valid_rows >= need_rows and fc.last_end >= min_end;
}

pub const fp4_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub fn fp4Bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const round = u +% (0x7FFF +% ((u >> 16) & 1));
    return @intCast(round >> 16);
}

pub fn fp4F32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Exact E4M3 magnitude encoder (0-ULP match to `fused.metal` `tf_f_e4m3`).
pub fn fp4E4m3Code(a: f32) u8 {
    if (a < 0.015625) {
        const scaled = a * 512.0;
        const fl = @floor(scaled);
        const diff = scaled - fl;
        var q: u32 = @intFromFloat(fl);
        if (diff > 0.5 or (diff == 0.5 and (q & 1) != 0)) q += 1;
        return @intCast(@min(q, 8));
    }
    var b: u32 = @bitCast(a);
    b +%= 0x7_FFFF +% ((b >> 20) & 1);
    const code = (((b >> 23) - 120) << 3) | ((b >> 20) & 7);
    return @intCast(@min(code, 126));
}

/// Pure-FP32 IEEE E4M3 magnitude decode (0-ULP match to `tf_nvfp4_e4m3_scale`, `0x7F` -> NaN).
pub fn fp4E4m3Value(code: u8) f32 {
    const u: u32 = code & 0x7F;
    if (u == fp4_nan_scale) return std.math.nan(f32);
    const e: u32 = (u >> 3) & 15;
    const m: u32 = u & 7;
    if (e == 0) return @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
    return @bitCast(((e + 120) << 23) | (m << 20));
}

/// Ties-to-even E2M1 magnitude code (0..7), exact match to `fused.metal` `tf_f_e2m1`.
pub fn fp4E2m1Mag(q: f32) u4 {
    const m = @min(@abs(q), 6.0);
    if (m <= 0.25) return 0;
    if (m < 0.75) return 1;
    if (m <= 1.25) return 2;
    if (m < 1.75) return 3;
    if (m <= 2.5) return 4;
    if (m < 3.5) return 5;
    if (m <= 5.0) return 6;
    return 7;
}

/// Pack 512 BF16 values into 288 B NVFP4 (0-ULP idempotent for all `fp4rt` outputs, subnormals and NaN/Inf blocks).
pub fn packFp4Row(src_bf16: *const [512]u16, dst_fp4: *[fp4_row_bytes]u8) void {
    for (0..32) |blk| {
        const base = blk * 16;
        var amax: f32 = 0.0;
        var bad = false;
        for (0..16) |i| {
            const v = fp4F32FromBf16(src_bf16[base + i]);
            if (!std.math.isFinite(v)) {
                bad = true;
            } else {
                amax = @max(amax, @abs(v));
            }
        }
        if (bad) {
            @memset(dst_fp4[blk * 8 ..][0..8], fp4_nan_nibble_byte);
            dst_fp4[fp4_scales_off + blk] = fp4_nan_scale;
            continue;
        }
        const min_amax: f32 = 6.0 * (1.0 / 512.0);
        const sv: f32 = @min(@max(amax, min_amax) / 6.0, 448.0);
        var sc_code: u8 = fp4E4m3Code(sv);
        var s: f32 = fp4E4m3Value(sc_code);
        if (amax <= 12.0 * (1.0 / 512.0) and amax > 0.0) {
            var mismatch = false;
            for (0..16) |i| {
                const xb = src_bf16[base + i];
                const v = fp4F32FromBf16(xb);
                const cm = fp4E2m1Mag(v / s);
                const qv = fp4_lut[cm] * s;
                const rb = fp4Bf16FromF32(if (std.math.signbit(v)) -qv else qv);
                if (rb != xb) {
                    mismatch = true;
                    break;
                }
            }
            if (mismatch) {
                const alt = fp4E4m3Code(amax * 0.25);
                if (alt >= 1 and alt < fp4_nan_scale) {
                    sc_code = alt;
                    s = fp4E4m3Value(sc_code);
                }
            }
        }
        for (0..8) |pair| {
            const v0 = fp4F32FromBf16(src_bf16[base + pair * 2]);
            const v1 = fp4F32FromBf16(src_bf16[base + pair * 2 + 1]);
            const c0: u8 = @as(u8, fp4E2m1Mag(v0 / s)) | (if (std.math.signbit(v0)) @as(u8, 8) else 0);
            const c1: u8 = @as(u8, fp4E2m1Mag(v1 / s)) | (if (std.math.signbit(v1)) @as(u8, 8) else 0);
            dst_fp4[blk * 8 + pair] = c0 | (c1 << 4);
        }
        dst_fp4[fp4_scales_off + blk] = sc_code;
    }
}

pub fn unpackFp4Block16(nibbles: *const [8]u8, scale_byte: u8, dst_bf16: *[16]u16) void {
    const sc = fp4E4m3Value(scale_byte);
    for (0..8) |pair| {
        const b = nibbles[pair];
        dst_bf16[pair * 2] = fp4Bf16FromF32(fp4_lut[b & 0xF] * sc);
        dst_bf16[pair * 2 + 1] = fp4Bf16FromF32(fp4_lut[b >> 4] * sc);
    }
}

pub fn unpackFp4Row(src_fp4: *const [fp4_row_bytes]u8, dst_bf16: *[512]u16) void {
    for (0..32) |blk| {
        unpackFp4Block16(src_fp4[blk * 8 ..][0..8], src_fp4[fp4_scales_off + blk], dst_bf16[blk * 16 ..][0..16]);
    }
}
