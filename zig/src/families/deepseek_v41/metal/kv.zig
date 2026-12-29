//! A slot's per-layer state on Metal: the window ring, and at KV sources the compressed pool, index keys and carry.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const pipelines = @import("pipelines.zig");

/// Window slots a layer keeps: the attention window plus one launch's rows, so no row's keys are overwritten early.
pub fn windowSlots(c: *const Config) u32 {
    return c.window + pipelines.max_rows;
}

/// Bytes of one index key: 64 bytes of E2M1 codes, then four E8M0 scales.
pub const index_key_bytes = 68;

/// Bytes of one packed NVFP4 compressed latent row (512 dims): 256 B E2M1 nibbles + 32 B E4M3 scales (32-byte aligned,
/// 0-ULP bit-exact to `fused.metal` `fp4rt`).
pub const fp4_row_bytes: usize = 288;
pub const fp4_scales_off: usize = 256;
pub const fp4_nan_scale: u8 = 0x7F;
pub const fp4_nan_nibble_byte: u8 = 0x11;

/// Whether a KV source region allocates a companion 288 B/row NVFP4 shadow cache.
/// Disabled on shared-pool slots, non-512 head_dim, 3-node disaggregated tails (`first_layer > 0`, which receive
/// CUDA raw-BF16-RoPE caches rather than `fp4rt` rows), and whenever NVFP4 decode is off (`TF_DSV41_KV_NVFP4=0` or Apple10).
pub fn shouldAllocateFp4(first_layer: u32, is_shared: bool, head_dim: u32, tensor_units: bool, raw_env: ?[]const u8) bool {
    return first_layer == 0 and !is_shared and head_dim == 512 and pipelines.attn.nvfp4Enabled(tensor_units, raw_env);
}

/// Companion packed NVFP4 shadow cache for a KV source region's compressed pool.
/// Pointer-indirected on `Region` so `attn.zig` can maintain sync state through `*const kv.Slot`.
pub const Fp4Cache = struct {
    buf: mtl.Buffer,
    rows: u32,
    valid_rows: u32 = 0,
    last_p0: u32 = 0,
    last_end: u32 = 0,
};

/// One layer's regions. The window is mirrored (slot s and s + slots hold one key) so any 128 positions are one run.
pub const Region = struct {
    window: mtl.Buffer,
    /// compressed latents [positions / ratio][head_dim] bf16, at KV sources only, from byte `pool_off`
    pool: ?mtl.Buffer = null,
    /// packed NVFP4 compressed latents [positions / ratio][288 B], at owned head_dim=512 KV sources only
    fp4: ?*Fp4Cache = null,
    /// index keys [positions / ratio][68], at KV sources only, from byte `keys_off`
    keys: ?mtl.Buffer = null,
    /// where this slot's rows start in `pool` and `keys` (nonzero only in a shared pool's run)
    pool_off: usize = 0,
    keys_off: usize = 0,
    /// false: `pool` and `keys` are the shared pool's buffers, released by their owner
    owned: bool = true,
    /// the ratio-2 compressor's carry: kv [2][head_dim] then score [2][head_dim], fp32
    carry: ?mtl.Buffer = null,
    /// the ratio-2 compressor's inputs of the last launch: kv [rows][head_dim] then score [rows][head_dim], fp32
    inputs: ?mtl.Buffer = null,
};

const Ref = pipelines.glue.Ref;

/// The slot's compressed latents as a kernel binds them: row 0 at its first row.
pub fn poolRef(r: *const Region) Ref {
    return .{ .buf = r.pool.?, .off = r.pool_off };
}

/// The slot's index keys as a kernel binds them: row 0 at its first row.
pub fn keysRef(r: *const Region) Ref {
    return .{ .buf = r.keys.?, .off = r.keys_off };
}

/// The slot's first `n` bytes of compressed latents on the host.
pub fn poolBytes(r: *const Region, n: usize) []u8 {
    return r.pool.?.contents()[r.pool_off..][0..n];
}

/// The slot's first `n` bytes of index keys on the host.
pub fn keysBytes(r: *const Region, n: usize) []u8 {
    return r.keys.?.contents()[r.keys_off..][0..n];
}

/// The compressed rows a KV source holds for `limit` positions.
pub fn poolRows(c: *const Config, layer: u32, limit: u32) u32 {
    return limit / c.compressRatio(layer) + 1;
}

/// Bytes of a slot's DSpark taps: [max_rows][targets][hidden] bf16, the launch's rows (the drafter's main_hidden).
pub fn tapBytes(c: *const Config) usize {
    return @as(usize, pipelines.max_rows) * c.dspark_targets.len * c.hidden * 2;
}

/// A shared pool's buffers by layer (null at layers that are not KV sources).
pub const Shared = struct { pools: []const ?mtl.Buffer, keys: []const ?mtl.Buffer };

pub const Slot = struct {
    regions: []Region,
    limit: u32,
    a: std.mem.Allocator,
    /// the last launch's DSpark taps (null without targets): row r, target t at (r * targets + t) * hidden
    taps: ?mtl.Buffer = null,
    /// non-owning DSpine2 target capture buffers (owned by target_slot.Slot.dspine2_cap; null when DSpine2 is off)
    dspine2_l40: ?mtl.Buffer = null,
    dspine2_sel_l32: ?mtl.Buffer = null,
    dspine2_sel_l36: ?mtl.Buffer = null,

    /// Every backbone layer's regions for positions [0, limit) and the taps, zeroed; the carry's scores start at -inf.
    pub fn init(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32) !Slot {
        return make(a, device, c, limit, null, 0);
    }

    /// As `init`, but only allocates window rings for `first_layer..` and KV pool/keys for sources referenced by them.
    pub fn initTail(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32, first_layer: u32) !Slot {
        return make(a, device, c, limit, null, first_layer);
    }

    /// As `init`, but each KV source's latents and keys are the shared pool's buffers; no positions until `bind`.
    pub fn initShared(a: std.mem.Allocator, device: mtl.Device, c: *const Config, shared: Shared) !Slot {
        return make(a, device, c, 0, shared, 0);
    }

    fn tailUsesSource(c: *const Config, first_layer: u32, layer: u32) bool {
        if (first_layer == 0) return true;
        for (first_layer..c.layers) |l| if (c.kvSource(@intCast(l)) == layer) return true;
        return false;
    }

    fn make(a: std.mem.Allocator, device: mtl.Device, c: *const Config, limit: u32, shared: ?Shared, first_layer: u32) !Slot {
        const regions = try a.alloc(Region, c.layers);
        errdefer a.free(regions);
        var made: usize = 0;
        errdefer for (regions[0..made]) |*r| free(a, r);
        const opts = mtl.ResourceOptions.shared;
        for (regions, 0..) |*r, l| {
            const layer: u32 = @intCast(l);
            const wbytes = if (layer >= first_layer) 2 * @as(usize, windowSlots(c)) * c.head_dim * 2 else 256;
            r.* = .{ .window = try device.buffer(wbytes, opts), .owned = shared == null };
            made = l + 1;
            @memset(r.window.contents()[0..wbytes], 0);
            if (!c.isKvSource(layer) or !tailUsesSource(c, first_layer, layer)) continue;
            if (shared) |sh| {
                r.pool = sh.pools[l] orelse return error.NoPoolBuffer;
                r.keys = sh.keys[l] orelse return error.NoPoolBuffer;
            } else {
                const rows = poolRows(c, layer, limit);
                r.pool = try device.buffer(@as(usize, rows) * c.head_dim * 2, opts);
                @memset(r.pool.?.contents()[0 .. @as(usize, rows) * c.head_dim * 2], 0);
                const raw_nvfp4 = @import("sys").environment.Process.get(.{}, "TF_DSV41_KV_NVFP4");
                if (shouldAllocateFp4(first_layer, false, c.head_dim, device.tensorUnits(), raw_nvfp4)) {
                    const fp4_buf = try device.buffer(@as(usize, rows) * fp4_row_bytes, opts);
                    errdefer fp4_buf.deinit();
                    @memset(fp4_buf.contents()[0 .. @as(usize, rows) * fp4_row_bytes], 0);
                    const fc = try a.create(Fp4Cache);
                    fc.* = .{ .buf = fp4_buf, .rows = rows };
                    r.fp4 = fc;
                }
                r.keys = try device.buffer(@as(usize, rows) * index_key_bytes, opts);
                @memset(r.keys.?.contents()[0 .. @as(usize, rows) * index_key_bytes], 0);
            }
            if (c.compressRatio(layer) > 1) {
                r.carry = try device.buffer(4 * @as(usize, c.head_dim) * 4, opts);
                resetCarry(r, c);
                r.inputs = try device.buffer(inputBytes(c), opts);
                @memset(r.inputs.?.contents()[0..inputBytes(c)], 0);
            }
        }
        var taps: ?mtl.Buffer = null;
        if (tapBytes(c) > 0) {
            taps = try device.buffer(tapBytes(c), opts);
            @memset(taps.?.contents()[0..tapBytes(c)], 0);
        }
        return .{ .regions = regions, .limit = limit, .a = a, .taps = taps };
    }

    /// The slot's rows become `rows` x the run's first block at each KV source; it holds `limit` positions.
    pub fn bind(s: *Slot, c: *const Config, first: u64, limit: u32) void {
        for (s.regions, 0..) |*r, l| if (r.pool != null and !r.owned) {
            const row0: usize = @intCast(first / c.compressRatio(@intCast(l)));
            r.pool_off = row0 * c.head_dim * 2;
            r.keys_off = row0 * index_key_bytes;
        };
        s.limit = limit;
    }

    fn free(a: std.mem.Allocator, r: *Region) void {
        if (r.inputs) |b| b.deinit();
        r.window.deinit();
        if (r.owned) if (r.pool) |b| b.deinit();
        if (r.fp4) |fc| {
            fc.buf.deinit();
            a.destroy(fc);
        }
        if (r.owned) if (r.keys) |b| b.deinit();
        if (r.carry) |b| b.deinit();
    }

    pub fn deinit(s: *Slot) void {
        for (s.regions) |*r| free(s.a, r);
        s.a.free(s.regions);
        if (s.taps) |t| t.deinit();
    }

    /// The region a layer's compressed attention reads: its KV source's.
    pub fn source(s: *const Slot, c: *const Config, layer: u32) ?*const Region {
        const src = c.kvSource(layer) orelse return null;
        return &s.regions[src];
    }

    /// Every region of `from` copied over this slot's, in a blit on `cb` (test resets; slots that own their buffers).
    pub fn copyFrom(s: *const Slot, cb: mtl.CommandBuffer, from: *const Slot) void {
        const b = cb.blit();
        for (s.regions, from.regions) |to, fr| {
            std.debug.assert(to.owned and fr.owned);
            b.copy(fr.window, 0, to.window, 0, to.window.length());
            inline for (.{ "pool", "keys", "carry" }) |f| {
                if (@field(to, f)) |t| b.copy(@field(fr, f).?, 0, t, 0, t.length());
            }
            if (to.fp4) |tf| {
                if (fr.fp4) |ff| {
                    b.copy(ff.buf, 0, tf.buf, 0, tf.buf.length());
                    tf.valid_rows = ff.valid_rows;
                    tf.last_p0 = ff.last_p0;
                    tf.last_end = ff.last_end;
                } else {
                    tf.valid_rows = 0;
                    tf.last_p0 = 0;
                    tf.last_end = 0;
                }
            }
        }
        if (s.taps) |t| b.copy(from.taps.?, 0, t, 0, t.length());
        b.end();
    }
};

/// Bytes of a ratio-2 region's compressor inputs: kv then score rows of one launch, fp32.
pub fn inputBytes(c: *const Config) usize {
    return 2 * @as(usize, pipelines.max_rows) * c.head_dim * 4;
}

/// Invalidate a region's NVFP4 shadow cache so the next decode repacks from `region.pool`.
pub fn invalidateFp4(r: *const Region) void {
    const fc = r.fp4 orelse return;
    fc.valid_rows = 0;
    fc.last_p0 = 0;
    fc.last_end = 0;
}

/// A carry as a new slot's: kv 0, scores -inf (and invalidates any companion NVFP4 cache on slot clear).
pub fn resetCarry(r: *const Region, c: *const Config) void {
    invalidateFp4(r);
    const v = (r.carry orelse return).slice(f32, 4 * c.head_dim);
    @memset(v[0 .. 2 * c.head_dim], 0);
    @memset(v[2 * c.head_dim ..], -std.math.inf(f32));
}

/// After keeping `kept` rows of a launch from `start`: the carry holds the last kept even row, as if none followed.
pub fn rewindCarry(r: *const Region, c: *const Config, start: u64, kept: u32) void {
    if (r.fp4) |fc| {
        const kept_rows: u32 = @intCast(@min((start + kept) / 2, fc.rows));
        fc.valid_rows = @min(fc.valid_rows, kept_rows);
    }
    const inputs = r.inputs orelse return;
    if (kept == 0 or (start + kept) % 2 == 0) return; // an even next row overwrites both slots before pooling
    const D: usize = c.head_dim;
    const v = r.carry.?.slice(f32, 4 * D);
    const in = inputs.slice(f32, 2 * pipelines.max_rows * D);
    @memcpy(v[0..D], in[(kept - 1) * D ..][0..D]);
    @memcpy(v[2 * D ..][0..D], in[(pipelines.max_rows + kept - 1) * D ..][0..D]);
}

/// The two window slots of position `pos`.
pub fn windowRows(c: *const Config, pos: u32) [2]u32 {
    const n = windowSlots(c);
    return .{ pos % n, pos % n + n };
}

// --- Pure-CPU Packed NVFP4 (288 B/row) Reference Codec & Cache Sync Verification ---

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

/// Exact CPU mirror of `tf_nvfp4_pack_row_impl`: packs 512 BF16 values into 288 B NVFP4 (0-ULP idempotent
/// for all `fp4rt` outputs, including E4M3 subnormal scales `c in {1,2,3}` and `0x7F` NaN/Inf blocks).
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

fn fp4BlockMatches(pool_bf16: []const u16, fp4_bytes: []const u8, row: usize, blk: usize) bool {
    const p_off = row * 512 + blk * 16;
    const f_off = row * fp4_row_bytes;
    if (p_off + 16 > pool_bf16.len or f_off + fp4_row_bytes > fp4_bytes.len) return false;
    var unpacked: [16]u16 = undefined;
    unpackFp4Block16(fp4_bytes[f_off + blk * 8 ..][0..8], fp4_bytes[f_off + fp4_scales_off + blk], &unpacked);
    for (0..16) |i| {
        const a = pool_bf16[p_off + i];
        const b = unpacked[i];
        const a_nan = (a & 0x7FFF) > 0x7F80;
        const b_nan = (b & 0x7FFF) > 0x7F80;
        if (a_nan or b_nan) {
            if (!a_nan or !b_nan) return false;
        } else if (a != b) {
            return false;
        }
    }
    return true;
}

/// Returns true iff block 0 (dims 0..15) and block 31 (RoPE tail dims 496..511) of packed `row` match `pool_bf16`.
pub fn fp4Block0Matches(pool_bf16: []const u16, fp4_bytes: []const u8, row: usize) bool {
    return fp4BlockMatches(pool_bf16, fp4_bytes, row, 0) and fp4BlockMatches(pool_bf16, fp4_bytes, row, 31);
}

/// CPU spot check over historical quartiles (0, 1/4, 1/2, 3/4) AND every row of the recent 8-row verify/tree window,
/// verifying both block 0 and block 31 (RoPE tail) against `region.pool`.
pub fn fp4SpotCheck(pool_bf16: []const u16, fp4_bytes: []const u8, pre_rows: u32) bool {
    if (pre_rows == 0) return true;
    const n: usize = pre_rows;
    const tail_start: usize = n - @min(n, 8);
    // Check historical quartile rows
    const probes = [_]usize{ 0, n / 4, n / 2, (3 * n) / 4 };
    for (probes) |r| {
        if (r < tail_start and !fp4Block0Matches(pool_bf16, fp4_bytes, r)) return false;
    }
    // Check every row in the recent 8-row window (catches tree-branch adoption & prefix-shared snapshot restores)
    for (tail_start..n) |r| {
        if (!fp4Block0Matches(pool_bf16, fp4_bytes, r)) return false;
    }
    return true;
}

/// Pure-CPU cache sync decision: true when `[0..pre_rows)` must be re-packed from `region.pool` before
/// incremental row packing (first decode after prefill, snapshot restore/clear, slot reuse, or spot mismatch).
pub fn needsFp4FullPack(valid_rows: u32, last_p0: u32, last_end: u32, p0: u32, pre_rows: u32, spot_match: bool) bool {
    if (pre_rows == 0) return false;
    if (valid_rows < pre_rows) return true;
    if (last_end == 0) return true;
    if (p0 < last_p0 + 1 or p0 > last_end) return true;
    return !spot_match;
}

/// Reference Wave 2 `fused.metal:492` `fp4rt` round-trip of a 16-element BF16 block.
fn refFp4RtBlock16(in_f32: *const [16]f32, out_bf16: *[16]u16) void {
    var amax: f32 = 0.0;
    var bad = false;
    for (in_f32) |v| {
        if (!std.math.isFinite(v)) bad = true else amax = @max(amax, @abs(v));
    }
    const sv: f32 = @min(@max(amax, 6.0 * (1.0 / 512.0)) / 6.0, 448.0);
    const s = fp4E4m3Value(fp4E4m3Code(sv));
    for (0..16) |i| {
        const v = in_f32[i];
        if (bad) {
            out_bf16[i] = 0x7FC0;
        } else {
            const q = fp4_lut[fp4E2m1Mag(v / s)] * s;
            out_bf16[i] = fp4Bf16FromF32(if (std.math.signbit(v)) -q else q);
        }
    }
}

test "kv nvfp4: exhaustive E4M3 scale + E2M1 0-ULP idempotence across all 126 scales, subnormals, -0/+0, overflow, Inf, and NaN" {
    const t = std.testing;
    // 1. Exhaustive verification of EVERY E4M3 code 0..126 vs half((c << 7)) * 256.0
    for (0..127) |ci| {
        const c: u8 = @intCast(ci);
        const pure = fp4E4m3Value(c);
        const half_bits: u16 = @as(u16, c) << 7;
        const from_f16: f32 = @as(f32, @floatCast(@as(f16, @bitCast(half_bits)))) * 256.0;
        try t.expectEqual(@as(u32, @bitCast(from_f16)), @as(u32, @bitCast(pure)));
    }
    try t.expect(std.math.isNan(fp4E4m3Value(fp4_nan_scale)));

    // 2. Exhaustive 0-ULP idempotence for EVERY scale code c in 1..126 (including subnormal c=1,2,3 where q_max=4*s!)
    var row_in: [512]u16 = @splat(0);
    var packed_row: [fp4_row_bytes]u8 = undefined;
    var row_out: [512]u16 = undefined;
    for (1..127) |ci| {
        const c: u8 = @intCast(ci);
        const s = fp4E4m3Value(c);
        // Test BOTH full-range blocks (max = 6*s) AND subnormal-ceiling blocks (max = 4*s)!
        for ([_]usize{ 7, 6 }) |max_mag| {
            @memset(&row_in, 0);
            for (0..16) |i| {
                const mag = if (i == 0) max_mag else (i % (max_mag + 1));
                const neg = (i & 1) != 0;
                const val = fp4_lut[mag] * s;
                row_in[i] = fp4Bf16FromF32(if (neg) -val else val);
            }
            // Only subnormal c in {1,2,3} can be produced with q_max = 4*s by fp4rt; verify exact idempotence for
            // every valid fp4rt output!
            if (max_mag == 6 and ci >= 4) continue;
            packFp4Row(&row_in, &packed_row);
            unpackFp4Row(&packed_row, &row_out);
            try t.expectEqualSlices(u16, row_in[0..16], row_out[0..16]);
        }
    }

    // 3. Random 1,000-block fuzz through exact Wave 2 `fp4rt` -> `packFp4Row` -> `unpackFp4Row` (0-ULP!)
    var prng = std.Random.DefaultPrng.init(0x4F4B_9901);
    const rng = prng.random();
    for (0..32) |_| {
        for (0..32) |blk| {
            var raw: [16]f32 = undefined;
            const regime = blk % 6;
            for (&raw, 0..) |*v, i| {
                v.* = switch (regime) {
                    0 => (rng.float(f32) - 0.5) * 20.0,
                    1 => (rng.float(f32) - 0.5) * (18.0 / 512.0), // subnormal c in {1,2,3} boundary!
                    2 => if (i == 0) -0.0 else 0.0, // mixed signed zeros
                    3 => (rng.float(f32) - 0.5) * 10000.0, // > 2688 overflow clamp
                    4 => if (i == 7) std.math.inf(f32) else 1.5, // +Inf poisons whole block -> NaN
                    else => if (i == 3) std.math.nan(f32) else -2.0, // NaN poisons whole block -> NaN
                };
            }
            refFp4RtBlock16(&raw, row_in[blk * 16 ..][0..16]);
        }
        packFp4Row(&row_in, &packed_row);
        unpackFp4Row(&packed_row, &row_out);
        for (0..512) |d| {
            const a_nan = (row_in[d] & 0x7FFF) > 0x7F80;
            const b_nan = (row_out[d] & 0x7FFF) > 0x7F80;
            if (a_nan or b_nan) {
                try t.expect(a_nan and b_nan);
            } else {
                try t.expectEqual(row_in[d], row_out[d]);
            }
        }
        // Verify Inf/NaN blocks stored exact 0x7F scale & 0x11 nibbles
        try t.expectEqual(fp4_nan_scale, packed_row[fp4_scales_off + 4]);
        try t.expectEqual(fp4_nan_nibble_byte, packed_row[4 * 8]);
        try t.expectEqual(fp4_nan_scale, packed_row[fp4_scales_off + 5]);
    }
}

test "kv nvfp4: Fp4Cache sync state machine catches prefill, rewind, snapshot restore, clear, and stale cache" {
    const t = std.testing;
    // Empty pre_rows -> no full pack needed
    try t.expect(!needsFp4FullPack(0, 0, 0, 0, 0, true));
    // First decode after prefill (valid_rows=0, pre_rows=512) -> full pack required
    try t.expect(needsFp4FullPack(0, 0, 0, 1024, 512, true));
    // Normal monotonic decode continuation (last_p0=1024, last_end=1032, next p0=1032, pre_rows=516, valid_rows=516) -> incremental!
    try t.expect(!needsFp4FullPack(516, 1024, 1032, 1032, 516, true));
    // Partial-accept rewind inside last verify window (last_p0=1024, last_end=1032, next p0=1027, pre_rows=513 <= 516) -> incremental!
    try t.expect(!needsFp4FullPack(516, 1024, 1032, 1027, 513, true));
    // Rewind BEFORE last_p0 + 1 (e.g., new prompt or snapshot restore to earlier pos) -> full pack!
    try t.expect(needsFp4FullPack(516, 1024, 1032, 1024, 512, true));
    try t.expect(needsFp4FullPack(516, 1024, 1032, 500, 250, true));
    // Jump PAST last_end (e.g., prefill extended slot behind our back) -> full pack!
    try t.expect(needsFp4FullPack(600, 1024, 1032, 1040, 520, true));
    // Snapshot restore or clear at IDENTICAL p0 caught by spot_match == false -> full pack!
    try t.expect(needsFp4FullPack(516, 1024, 1032, 1032, 516, false));

    // Allocation gate: disabled for 3-node tail (first_layer > 0), shared pool, non-512 dim, Apple10 default, or env=0
    try t.expect(shouldAllocateFp4(0, false, 512, false, null));
    try t.expect(!shouldAllocateFp4(32, false, 512, false, null)); // 3-node CUDA tail must NOT allocate fp4!
    try t.expect(!shouldAllocateFp4(0, true, 512, false, null)); // shared pool
    try t.expect(!shouldAllocateFp4(0, false, 256, false, null)); // non-512 head_dim
    try t.expect(!shouldAllocateFp4(0, false, 512, true, null)); // Apple10 default off
    try t.expect(!shouldAllocateFp4(0, false, 512, false, "0")); // explicit disable
    try t.expect(shouldAllocateFp4(0, false, 512, true, "1")); // explicit force on Apple10

    // Negative controls on fp4SpotCheck: mutating block 0 OR block 31 (RoPE tail) of any recent row MUST fail!
    var pool: [12 * 512]u16 = @splat(0);
    var fp4: [12 * fp4_row_bytes]u8 = @splat(0);
    for (0..12) |r| {
        var raw: [16]f32 = undefined;
        for (&raw, 0..) |*v, i| v.* = @as(f32, @floatFromInt(r + 1)) * 0.5 + @as(f32, @floatFromInt(i)) * 0.25;
        refFp4RtBlock16(&raw, pool[r * 512 ..][0..16]);
        refFp4RtBlock16(&raw, pool[r * 512 + 31 * 16 ..][0..16]);
        packFp4Row(pool[r * 512 ..][0..512], fp4[r * fp4_row_bytes ..][0..fp4_row_bytes]);
    }
    try t.expect(fp4SpotCheck(&pool, &fp4, 12));
    // Mutate block 0 of row 6 (inside recent 8-row window 4..11) -> caught!
    const saved_b0 = pool[6 * 512];
    pool[6 * 512] = fp4Bf16FromF32(99.0);
    try t.expect(!fp4SpotCheck(&pool, &fp4, 12));
    pool[6 * 512] = saved_b0;
    try t.expect(fp4SpotCheck(&pool, &fp4, 12));
    // Mutate block 31 (RoPE tail) of row 9 -> caught!
    pool[9 * 512 + 31 * 16 + 7] = fp4Bf16FromF32(-77.0);
    try t.expect(!fp4SpotCheck(&pool, &fp4, 12));
}
