//! Bit-exact CPU reference for DeepSeek-V4.1 DSpine2-b8 (`Tencent/DSpine` parity oracle).
//! Implements every mathematical submodule of `DeepseekV4DSpine2DraftModel` and
//! `DeepseekV4DSpine2BridgeModule` in pure Zig on CPU for zero-GPU numerical verification:
//!   - IEEE-754 BF16 rounding, FP32 RMSNorm, block-32 E4M3/UE8M0 cache quantization, complex RoPE
//!   - `MultiLayerHiddenFusionInference` (`[L21, L37, L38, L39] -> L40`, rank=1024 gated)
//!   - `project_hybrid_swa_stage` (Own-SWA-128 residual + compressed YaRN RoPE)
//!   - `MTPFusionSlot0` + `SlotEmbedOnly` (`fused_rms`) + `ContextAwareSlotInit` (`raw_rms`) + 4-stream expand
//!   - `union_l32_l36` order-preserving 768-slot deduplicated sparse index union
//!   - `attend_shared_kv_online` (`[Win_128 | Global_768 | Causal_Block_8 | Sink_1]` + inverse RoPE)
//!   - `lift_delta_to_streams` (4-stream `mHC` exact collapse-preserving lift)
//!   - `forward_hop_reference` (2-hop Pre-MoE Token Spine: SwiGLU translator, Core-8192 Top-16 sharp softmax,
//!     8-head causal ALiBi cross-attn, hop-1 `rec_gate_biases` recurrence, `protect_slot0` RMS writeback)
//!   - `forward_tail_parallel_reference` & `walk_tail_reference` (hoisted 7-step Single-Vocab `E` SwiGLU Tail
//!     with `tail_protect_slot0`, `tail_scales[1]`, and exact FP32 RMS re-alignment)

const std = @import("std");
const Allocator = std.mem.Allocator;
const dcfg = @import("dspine2_config.zig");
const engram_rows = @import("engram_rows.zig");

pub const bf16 = u16;

pub inline fn bf16ToF32(b: bf16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(v: f32) bf16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

pub inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

/// Exact `_fp32_rms_norm(x, weight, eps)`: FP32 variance, rsqrt, multiply by weight, round to BF16.
pub fn rmsNormRow(x: []const bf16, w: []const bf16, eps: f32, out: []bf16) void {
    std.debug.assert(x.len == w.len and x.len == out.len and x.len > 0);
    var ss: f32 = 0.0;
    for (x) |b| {
        const v = bf16ToF32(b);
        ss += v * v;
    }
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |xb, wb, *ob| {
        ob.* = f32ToBf16(bf16ToF32(wb) * (bf16ToF32(xb) * inv));
    }
}

/// Same as `rmsNormRow` with FP32 norm weights (as stored on Metal device).
pub fn rmsNormRowF32W(x: []const bf16, w: []const f32, eps: f32, out: []bf16) void {
    std.debug.assert(x.len == w.len and x.len == out.len and x.len > 0);
    var ss: f32 = 0.0;
    for (x) |b| {
        const v = bf16ToF32(b);
        ss += v * v;
    }
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |xb, wf, *ob| {
        ob.* = f32ToBf16(wf * (bf16ToF32(xb) * inv));
    }
}

/// Exact E4M3FN quantization (no infinity, saturating at 448, round-to-nearest-even).
pub fn e4m3Encode(v: f32) u8 {
    const bits: u32 = @bitCast(v);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const a = bits & 0x7FFFFFFF;
    if (a >= 0x43E00000) return sign | 0x7E;
    if (a < 0x3C800000) {
        const x = @as(f32, @bitCast(a)) * 512.0;
        const f = @floor(x);
        const d = x - f;
        const q: u8 = @intFromFloat(f);
        return sign | (q + @intFromBool(d > 0.5 or (d == 0.5 and (q & 1) == 1)));
    }
    const r = (a + 0x7FFFF + ((a >> 20) & 1)) >> 20;
    const code = ((r >> 3) - 120) << 3 | (r & 7);
    return sign | @as(u8, @intCast(@min(code, 0x7E)));
}

/// Bit-exact `quantize_cache_fp8(values, block_size=32)` matching `runtime.py:72-86`.
pub fn quantizeCacheFp8Row(values: []const bf16, out: []bf16, block_size: usize) void {
    std.debug.assert(values.len == out.len and block_size > 0);
    var off: usize = 0;
    while (off < values.len) : (off += block_size) {
        const end = @min(off + block_size, values.len);
        var amax: f32 = 0.0;
        for (values[off..end]) |b| amax = @max(amax, @abs(bf16ToF32(b)));
        const val = @max(amax, 1e-4) * (1.0 / 448.0);
        const bits: u32 = @bitCast(val);
        const exp_bits = (bits >> 23) & 0xFF;
        const inc: u32 = @intFromBool((bits & 0x7FFFFF) != 0);
        const scale: f32 = @bitCast((exp_bits + inc) << 23);
        const inv_scale = 1.0 / scale;
        for (values[off..end], out[off..end]) |xb, *ob| {
            const clamped = std.math.clamp(bf16ToF32(xb) * inv_scale, -448.0, 448.0);
            const q = engram_rows.e4m3(e4m3Encode(clamped));
            ob.* = f32ToBf16(q * scale);
        }
    }
}

/// Complex RoPE on trailing `rope_dim` channels (`freqs_row`: `[rope_dim/2]` cos then `[rope_dim/2]` sin).
pub fn applyRopeTailInplace(vec: []bf16, freqs_row: []const f32, rope_dim: usize, inverse: bool) void {
    const half = rope_dim / 2;
    std.debug.assert(vec.len >= rope_dim and freqs_row.len >= rope_dim);
    const tail = vec[vec.len - rope_dim ..];
    for (0..half) |i| {
        const re = bf16ToF32(tail[2 * i]);
        const im = bf16ToF32(tail[2 * i + 1]);
        const c = freqs_row[i];
        const s = if (inverse) -freqs_row[half + i] else freqs_row[half + i];
        tail[2 * i] = f32ToBf16(re * c - im * s);
        tail[2 * i + 1] = f32ToBf16(re * s + im * c);
    }
}

/// Dense BF16 linear `y = x @ W^T` (`x [K]`, `w [N, K]`, optional `bias [N]`, output FP32 `[N]`).
pub fn linearF32(x: []const bf16, w: []const bf16, bias: ?[]const bf16, out: []f32, k: usize, n: usize) void {
    std.debug.assert(x.len == k and w.len == n * k and out.len == n);
    for (0..n) |r| {
        const row = w[r * k ..][0..k];
        var acc: f32 = if (bias) |b| bf16ToF32(b[r]) else 0.0;
        for (0..k) |j| acc += bf16ToF32(x[j]) * bf16ToF32(row[j]);
        out[r] = acc;
    }
}

/// Dense BF16 linear rounded to BF16 (`y = bf16(x @ W^T)`).
pub fn linearBf16(x: []const bf16, w: []const bf16, bias: ?[]const bf16, out: []bf16, k: usize, n: usize) void {
    std.debug.assert(x.len == k and w.len == n * k and out.len == n);
    for (0..n) |r| {
        const row = w[r * k ..][0..k];
        var acc: f32 = if (bias) |b| bf16ToF32(b[r]) else 0.0;
        for (0..k) |j| acc += bf16ToF32(x[j]) * bf16ToF32(row[j]);
        out[r] = f32ToBf16(acc);
    }
}

/// Exact `MultiLayerHiddenFusionInference.forward(h_l40, aux_hidden)` (`runtime.py:328-342`).
/// `aux_hidden`: `[num_aux][H]` BF16, `h_l40`: `[H]` BF16 -> `out`: `[H]` BF16.
pub const AuxFusionWeights = struct {
    hidden: usize,
    num_aux: usize,
    rank: usize,
    eps: f32,
    l40_norm: []const bf16, // [H]
    aux_norms: []const []const bf16, // [num_aux][H]
    down: []const bf16, // [rank, num_aux * H]
    gate_w: []const bf16, // [rank, H]
    gate_b: []const bf16, // [rank]
    up: []const bf16, // [H, rank]
};

pub fn auxHiddenFusionRow(a: Allocator, w: AuxFusionWeights, h_l40: []const bf16, aux_hidden: []const bf16, out: []bf16) !void {
    const H = w.hidden;
    const R = w.rank;
    std.debug.assert(h_l40.len == H and aux_hidden.len == w.num_aux * H and out.len == H);
    const aux_cat = try a.alloc(bf16, w.num_aux * H);
    defer a.free(aux_cat);
    for (0..w.num_aux) |i| {
        rmsNormRow(aux_hidden[i * H ..][0..H], w.aux_norms[i], w.eps, aux_cat[i * H ..][0..H]);
    }
    const l40_n = try a.alloc(bf16, H);
    defer a.free(l40_n);
    rmsNormRow(h_l40, w.l40_norm, w.eps, l40_n);

    const a_lat = try a.alloc(f32, R);
    defer a.free(a_lat);
    const g_lat = try a.alloc(f32, R);
    defer a.free(g_lat);
    linearF32(aux_cat, w.down, null, a_lat, w.num_aux * H, R);
    linearF32(l40_n, w.gate_w, w.gate_b, g_lat, H, R);

    const prod = try a.alloc(bf16, R);
    defer a.free(prod);
    for (0..R) |i| prod[i] = f32ToBf16(silu(a_lat[i]) * sigmoid(g_lat[i]));

    const delta = try a.alloc(f32, H);
    defer a.free(delta);
    linearF32(prod, w.up, null, delta, R, H);
    for (0..H) |i| out[i] = f32ToBf16(bf16ToF32(h_l40[i]) + delta[i]);
}

/// Exact `project_hybrid_swa_stage` (`runtime.py:97-120`) + optional residual addition with target SWA KV.
pub const HybridSwaWeights = struct {
    hidden: usize,
    head_dim: usize,
    rope_dim: usize,
    eps: f32,
    mode: dcfg.HybridSwa,
    swa_in_norm: []const bf16, // [H]
    swa_wkv: []const bf16, // [D, H]
    swa_kv_norm: []const bf16, // [D]
    swa_gate: ?[]const bf16, // [D] (required when mode == .residual)
};

pub fn projectHybridSwaRow(
    a: Allocator,
    w: HybridSwaWeights,
    fused_hidden: []const bf16,
    freqs_row: []const f32,
    target_swa_kv: ?[]const bf16,
    out: []bf16,
) !void {
    const H = w.hidden;
    const D = w.head_dim;
    std.debug.assert(fused_hidden.len == H and out.len == D);
    const x_n = try a.alloc(bf16, H);
    defer a.free(x_n);
    rmsNormRow(fused_hidden, w.swa_in_norm, w.eps, x_n);

    const k_raw = try a.alloc(bf16, D);
    defer a.free(k_raw);
    linearBf16(x_n, w.swa_wkv, null, k_raw, H, D);
    rmsNormRow(k_raw, w.swa_kv_norm, w.eps, out);

    if (w.mode == .residual) {
        const gate = w.swa_gate orelse return error.MissingSwaGate;
        for (out, gate) |*o, g| o.* = f32ToBf16(bf16ToF32(o.*) * bf16ToF32(g));
    }
    applyRopeTailInplace(out, freqs_row, w.rope_dim, false);
    if (w.mode == .replace) {
        const tmp = try a.dupe(bf16, out);
        defer a.free(tmp);
        quantizeCacheFp8Row(tmp, out, 32);
    } else if (w.mode == .residual) {
        if (target_swa_kv) |tgt| {
            std.debug.assert(tgt.len == D);
            for (out, tgt) |*o, t| o.* = f32ToBf16(bf16ToF32(t) + bf16ToF32(o.*));
        }
    }
}

/// Exact Slot-0 `MTPFusionSlot0` + `SlotEmbedOnlyInference` (`fused_rms`) +
/// `ContextAwareSlotInitInference` (`raw_rms`) + 4-stream `mHC` repeat.
pub const EntryFusionWeights = struct {
    hidden: usize,
    block_size: usize,
    ctx_rank: usize,
    eps: f32,
    hc_mult: usize,
    // mtp.0.mtp_fusion.*
    mtp_enorm: []const bf16, // [H]
    mtp_hnorm: []const bf16, // [H]
    mtp_eh_proj: []const bf16, // [H, 2*H]
    mtp_gate: []const bf16, // [H]
    // mtp.0.slot_conv.slot_embed: [H, B-1]
    slot_embed: []const bf16,
    // mtp.0.ctx_slot_init.*
    ctx_enorm: []const bf16, // [H]
    ctx_hnorm: []const bf16, // [H]
    ctx_down: []const bf16, // [(B-1)*rank, 2*H]
    ctx_up: []const []const bf16, // [B-1][H, rank]
};

fn rowRmsClamp(x: []const bf16, floor: f32) f32 {
    var ss: f32 = 0.0;
    for (x) |b| {
        const v = bf16ToF32(b);
        ss += v * v;
    }
    return @sqrt(@max(ss / @as(f32, @floatFromInt(x.len)), floor));
}

/// `block_embeds`: `[B][H]` BF16 (`block_embeds[0] = E[x_a]`, `block_embeds[1..B] = E[mask]`).
/// `anchor_prev_hidden`: `[H]` BF16. `valid_prev`: `anchor_pos > 0`.
/// Outputs `out_streams`: `[B][hc_mult][H]` BF16 and `out_pres`: `[B][hc_mult]` F32 (`[1, 0, 0, 0]`).
pub fn entryFusionAndExpand(
    a: Allocator,
    w: EntryFusionWeights,
    block_embeds: []const bf16,
    anchor_prev_hidden: []const bf16,
    valid_prev: bool,
    out_streams: []bf16,
    out_pres: []f32,
) !void {
    const H = w.hidden;
    const B = w.block_size;
    const R = w.ctx_rank;
    std.debug.assert(block_embeds.len == B * H and anchor_prev_hidden.len == H);
    std.debug.assert(out_streams.len == B * w.hc_mult * H and out_pres.len == B * w.hc_mult);

    const raw_slot0 = block_embeds[0..H];
    const raw_rms = rowRmsClamp(raw_slot0, 1e-6);

    // 1. MTPFusionSlot0
    const eh_mtp = try a.alloc(bf16, 2 * H);
    defer a.free(eh_mtp);
    rmsNormRow(raw_slot0, w.mtp_enorm, w.eps, eh_mtp[0..H]);
    rmsNormRow(anchor_prev_hidden, w.mtp_hnorm, w.eps, eh_mtp[H .. 2 * H]);

    const slot0_fused = try a.alloc(bf16, H);
    defer a.free(slot0_fused);
    const mtp_proj = try a.alloc(bf16, H);
    defer a.free(mtp_proj);
    linearBf16(eh_mtp, w.mtp_eh_proj, null, mtp_proj, 2 * H, H);
    for (0..H) |i| {
        const delta = if (valid_prev) bf16ToF32(mtp_proj[i]) * bf16ToF32(w.mtp_gate[i]) else 0.0;
        slot0_fused[i] = f32ToBf16(bf16ToF32(raw_slot0[i]) + bf16ToF32(f32ToBf16(delta)));
    }
    const fused_rms = rowRmsClamp(slot0_fused, 1e-6);

    // 2. ContextAwareSlotInit down + up
    const eh_ctx = try a.alloc(bf16, 2 * H);
    defer a.free(eh_ctx);
    rmsNormRow(raw_slot0, w.ctx_enorm, w.eps, eh_ctx[0..H]);
    if (valid_prev) {
        rmsNormRow(anchor_prev_hidden, w.ctx_hnorm, w.eps, eh_ctx[H .. 2 * H]);
    } else {
        @memset(eh_ctx[H .. 2 * H], 0);
    }
    const lat_bf16 = try a.alloc(bf16, (B - 1) * R);
    defer a.free(lat_bf16);
    linearBf16(eh_ctx, w.ctx_down, null, lat_bf16, 2 * H, (B - 1) * R);
    for (lat_bf16) |*o| o.* = f32ToBf16(silu(bf16ToF32(o.*)));

    // Write slot 0 across all hc_mult streams
    for (0..w.hc_mult) |m| {
        @memcpy(out_streams[m * H ..][0..H], slot0_fused);
        out_pres[m] = if (m == 0) 1.0 else 0.0;
    }

    // Write slots 1..B-1: block_embed[j] -> + fused_rms * slot_embed[:, j-1] (bf16) -> + raw_rms * ctx_up[j-1] (bf16)
    const up_delta = try a.alloc(f32, H);
    defer a.free(up_delta);
    const slot_row = try a.alloc(bf16, H);
    defer a.free(slot_row);
    for (1..B) |j| {
        const s_idx = j - 1;
        linearF32(lat_bf16[s_idx * R ..][0..R], w.ctx_up[s_idx], null, up_delta, R, H);
        const base_in = block_embeds[j * H ..][0..H];
        for (0..H) |i| {
            // Exact sequential reference: SlotEmbedOnly first (rounded to bf16), then ContextAwareSlotInit
            const se = bf16ToF32(w.slot_embed[i * (B - 1) + s_idx]);
            const after_se = f32ToBf16(bf16ToF32(base_in[i]) + fused_rms * se);
            slot_row[i] = f32ToBf16(bf16ToF32(after_se) + raw_rms * up_delta[i]);
        }
        for (0..w.hc_mult) |m| {
            @memcpy(out_streams[(j * w.hc_mult + m) * H ..][0..H], slot_row);
            out_pres[j * w.hc_mult + m] = if (m == 0) 1.0 else 0.0;
        }
    }
}

/// Order-preserving `union_l32_l36`: take all `l36` slots (`<= target_k`), then append first novel
/// (`>= 0` and not present in `l36`) slots from `l32`, padding remainder with `-1`.
/// Mirrors `union_l32_l36_indices_gpu` in `runtime.py:854-885`.
pub fn unionL32L36(l36: []const i32, l32: []const i32, out: []i32) void {
    const out_k = out.len;
    if (out_k <= l36.len) {
        @memcpy(out, l36[0..out_k]);
        return;
    }
    @memcpy(out[0..l36.len], l36);
    var pos = l36.len;
    for (l32) |cand| {
        if (pos >= out_k) break;
        if (cand < 0) continue;
        var dup = false;
        for (l36) |x| {
            if (x == cand) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            out[pos] = cand;
            pos += 1;
        }
    }
    while (pos < out_k) : (pos += 1) out[pos] = -1;
}

/// Exact `attend_shared_kv_online` (`runtime.py:1032-1081`) for one request (`bs = 1`):
/// `query`: `[B][heads][D]` BF16, `win_kv`: `[W][D]` BF16, `win_vis`: `[W]` bool,
/// `glob_kv`: `[G][D]` BF16, `glob_vis`: `[G]` bool, `draft_kv`: `[B][D]` BF16, `sinks`: `[heads]` F32.
/// Returns `out`: `[B][heads][D]` BF16 (caller applies inverse compressed YaRN RoPE if desired).
pub fn attendSharedKvOnline(
    a: Allocator,
    query: []const bf16,
    win_kv: []const bf16,
    win_vis: []const bool,
    glob_kv: []const bf16,
    glob_vis: []const bool,
    draft_kv: []const bf16,
    sinks: []const f32,
    block_size: usize,
    heads: usize,
    head_dim: usize,
    causal_block: bool,
    out: []bf16,
) !void {
    const W = win_vis.len;
    const G = glob_vis.len;
    const B = block_size;
    const D = head_dim;
    const total_keys = W + G + B;
    std.debug.assert(query.len == B * heads * D and out.len == B * heads * D);
    std.debug.assert(win_kv.len == W * D and glob_kv.len == G * D and draft_kv.len == B * D and sinks.len == heads);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const logits = try a.alloc(f32, total_keys + 1);
    defer a.free(logits);
    const acc = try a.alloc(f32, D);
    defer a.free(acc);

    for (0..B) |q_slot| {
        for (0..heads) |h| {
            const q_vec = query[(q_slot * heads + h) * D ..][0..D];
            var max_s: f32 = sinks[h];

            // Window keys
            for (0..W) |wi| {
                if (!win_vis[wi]) {
                    logits[wi] = -std.math.inf(f32);
                } else {
                    const kv = win_kv[wi * D ..][0..D];
                    var dot: f32 = 0.0;
                    for (0..D) |d| dot += bf16ToF32(q_vec[d]) * bf16ToF32(kv[d]);
                    const sc = dot * scale;
                    logits[wi] = sc;
                    if (sc > max_s) max_s = sc;
                }
            }
            // Global keys
            for (0..G) |gi| {
                if (!glob_vis[gi]) {
                    logits[W + gi] = -std.math.inf(f32);
                } else {
                    const kv = glob_kv[gi * D ..][0..D];
                    var dot: f32 = 0.0;
                    for (0..D) |d| dot += bf16ToF32(q_vec[d]) * bf16ToF32(kv[d]);
                    const sc = dot * scale;
                    logits[W + gi] = sc;
                    if (sc > max_s) max_s = sc;
                }
            }
            // Block keys (causal if causal_block)
            for (0..B) |bi| {
                if (causal_block and bi > q_slot) {
                    logits[W + G + bi] = -std.math.inf(f32);
                } else {
                    const kv = draft_kv[bi * D ..][0..D];
                    var dot: f32 = 0.0;
                    for (0..D) |d| dot += bf16ToF32(q_vec[d]) * bf16ToF32(kv[d]);
                    const sc = dot * scale;
                    logits[W + G + bi] = sc;
                    if (sc > max_s) max_s = sc;
                }
            }
            logits[total_keys] = sinks[h];

            // Softmax
            var sum_exp: f32 = 0.0;
            for (logits) |*sc| {
                if (sc.* == -std.math.inf(f32)) {
                    sc.* = 0.0;
                } else {
                    const e = @exp(sc.* - max_s);
                    sc.* = e;
                    sum_exp += e;
                }
            }
            const inv_den = 1.0 / sum_exp;
            @memset(acc, 0.0);
            for (0..W) |wi| {
                if (!win_vis[wi]) continue;
                const p = bf16ToF32(f32ToBf16(logits[wi] * inv_den));
                const kv = win_kv[wi * D ..][0..D];
                for (0..D) |d| acc[d] += p * bf16ToF32(kv[d]);
            }
            for (0..G) |gi| {
                if (!glob_vis[gi]) continue;
                const p = bf16ToF32(f32ToBf16(logits[W + gi] * inv_den));
                const kv = glob_kv[gi * D ..][0..D];
                for (0..D) |d| acc[d] += p * bf16ToF32(kv[d]);
            }
            for (0..B) |bi| {
                if (causal_block and bi > q_slot) continue;
                const p = bf16ToF32(f32ToBf16(logits[W + G + bi] * inv_den));
                const kv = draft_kv[bi * D ..][0..D];
                for (0..D) |d| acc[d] += p * bf16ToF32(kv[d]);
            }
            const dst = out[(q_slot * heads + h) * D ..][0..D];
            for (0..D) |d| dst[d] = f32ToBf16(acc[d]);
        }
    }
}

/// Exact `lift_delta_to_streams` (`runtime.py:345-353`):
/// `streams`: `[rows][hc_mult][H]` BF16, `pre_mix`: `[rows][hc_mult]` F32, `delta`: `[rows][H]` F32.
pub fn liftDeltaToStreams(
    streams: []const bf16,
    pre_mix: []const f32,
    delta: []const f32,
    rows: usize,
    hc_mult: usize,
    hidden: usize,
    out_streams: []bf16,
) void {
    std.debug.assert(streams.len == rows * hc_mult * hidden and out_streams.len == streams.len);
    std.debug.assert(pre_mix.len == rows * hc_mult and delta.len == rows * hidden);
    for (0..rows) |r| {
        var denom: f32 = 0.0;
        for (0..hc_mult) |m| denom += pre_mix[r * hc_mult + m];
        denom = @max(denom, 1e-6);
        const inv = 1.0 / denom;
        for (0..hc_mult) |m| {
            const src = streams[(r * hc_mult + m) * hidden ..][0..hidden];
            const dst = out_streams[(r * hc_mult + m) * hidden ..][0..hidden];
            const dr = delta[r * hidden ..][0..hidden];
            for (0..hidden) |d| dst[d] = f32ToBf16(bf16ToF32(src[d]) + dr[d] * inv);
        }
    }
}

/// Weights for `DeepseekV4DSpine2BridgeModule` (both 2-hop Spine and 1-hop SwiGLU Tail).
pub const BridgeWeights = struct {
    hidden: usize,
    vocab: usize,
    block_size: usize,
    num_hops: usize,
    core_k: usize,
    top_m: usize,
    translator_rank: usize,
    spine_dim: usize,
    spine_heads: usize,
    tail_inter: usize,
    protect_slot0: bool,
    tail_protect_slot0: bool,
    eps: f32,
    core_ids: []const i64, // [core_k]
    // FP32 collapsed controls
    read_res_scales: []const f32, // [num_hops]
    raw_inv_temp: []const f32, // [num_hops]
    write_scales: []const f32, // [num_hops]
    rec_gate_biases: []const f32, // [spine_dim]
    tail_scales: []const f32, // [3]
    // Per-hop spine weights (len = num_hops)
    read_norms: []const []const bf16, // [hop][H]
    read_gate: []const []const bf16, // [hop][rank, H]
    read_down: []const []const bf16, // [hop][rank, H]
    read_up: []const []const bf16, // [hop][H, rank]
    emb_norms: []const []const bf16, // [hop][H]
    state_norms: []const []const bf16, // [hop][H]
    write_projs: []const []const bf16, // [hop][H, spine_dim]
    // Shared spine prefix attention projections
    spine_pfx_q: []const bf16, // [spine_dim, H]
    spine_pfx_k: []const bf16, // [spine_dim, H]
    spine_pfx_v: []const bf16, // [spine_dim, H]
    // Tail corrector
    tail_h_norm: []const bf16, // [H]
    tail_embed_norm: []const bf16, // [H]
    tail_gate_proj: []const bf16, // [tail_inter, 2*H]
    tail_up_proj: []const bf16, // [tail_inter, 2*H]
    tail_down_proj: []const bf16, // [H, tail_inter]
};

const ValIdx = struct { val: f32, idx: usize };

fn topkDesc(a: Allocator, scores: []const f32, k: usize, out_vals: []f32, out_idx: []usize) !void {
    const tmp = try a.alloc(ValIdx, scores.len);
    defer a.free(tmp);
    for (scores, 0..) |v, i| tmp[i] = .{ .val = v, .idx = i };
    std.sort.pdq(ValIdx, tmp, {}, struct {
        fn lt(_: void, lhs: ValIdx, rhs: ValIdx) bool {
            if (lhs.val != rhs.val) return lhs.val > rhs.val;
            return lhs.idx < rhs.idx;
        }
    }.lt);
    for (0..k) |i| {
        out_vals[i] = tmp[i].val;
        out_idx[i] = tmp[i].idx;
    }
}

/// Bit-exact `DeepseekV4DSpine2BridgeModule.forward_hop_reference` (`runtime.py:604-714`) for one request (`bs = 1`).
/// `h_pre`: `[B][H]` BF16, `u_prev`: optional `[B][spine_dim]` F32 (required when `hop >= 1`).
/// Writes `h_post`: `[B][H]` BF16 and `u_next`: `[B][spine_dim]` F32.
pub fn bridgeForwardHop(
    a: Allocator,
    w: BridgeWeights,
    h_pre: []const bf16,
    anchor_token_id: u32,
    hop: usize,
    full_embed: []const bf16,
    full_lm_head: []const bf16,
    u_prev: ?[]const f32,
    h_post: []bf16,
    u_next: []f32,
) !void {
    const B = w.block_size;
    const H = w.hidden;
    const R = w.translator_rank;
    const S = w.spine_dim;
    const NH = w.spine_heads;
    const HD = S / NH;
    const K = w.core_k;
    const top_m = @min(w.top_m, K);
    std.debug.assert(h_pre.len == B * H and h_post.len == B * H and u_next.len == B * S);

    // Build emb_core and lm_core [K][H]
    const emb_core = try a.alloc(bf16, K * H);
    defer a.free(emb_core);
    const lm_core = try a.alloc(bf16, K * H);
    defer a.free(lm_core);
    for (0..K) |ci| {
        const tid: usize = @intCast(std.math.clamp(w.core_ids[ci], 0, @as(i64, @intCast(w.vocab - 1))));
        @memcpy(emb_core[ci * H ..][0..H], full_embed[tid * H ..][0..H]);
        @memcpy(lm_core[ci * H ..][0..H], full_lm_head[tid * H ..][0..H]);
    }

    // 1. Sender slots 0..B-2: translator + Core-8192 GEMV + Top-16 sharp softmax soft-token expectation
    const e_in = try a.alloc(bf16, B * H);
    defer a.free(e_in);
    const safe_anc: usize = @min(@as(usize, anchor_token_id), w.vocab - 1);
    @memcpy(e_in[0..H], full_embed[safe_anc * H ..][0..H]);

    const hn_s = try a.alloc(bf16, H);
    defer a.free(hn_s);
    const g_vec = try a.alloc(f32, R);
    defer a.free(g_vec);
    const d_vec = try a.alloc(f32, R);
    defer a.free(d_vec);
    const act = try a.alloc(bf16, R);
    defer a.free(act);
    const up_out = try a.alloc(bf16, H);
    defer a.free(up_out);
    const h_q = try a.alloc(bf16, H);
    defer a.free(h_q);
    const logits_core = try a.alloc(f32, K);
    defer a.free(logits_core);
    const top_vals = try a.alloc(f32, top_m);
    defer a.free(top_vals);
    const top_idx = try a.alloc(usize, top_m);
    defer a.free(top_idx);
    const p_top = try a.alloc(bf16, top_m);
    defer a.free(p_top);

    const res_scale = w.read_res_scales[hop];
    const beta: f32 = 0.5 + 11.5 * sigmoid(w.raw_inv_temp[hop]);

    for (0..B - 1) |s| {
        rmsNormRow(h_pre[s * H ..][0..H], w.read_norms[hop], w.eps, hn_s);
        linearF32(hn_s, w.read_gate[hop], null, g_vec, H, R);
        linearF32(hn_s, w.read_down[hop], null, d_vec, H, R);
        for (0..R) |i| act[i] = f32ToBf16(silu(g_vec[i]) * d_vec[i]);
        linearBf16(act, w.read_up[hop], null, up_out, R, H);
        for (0..H) |i| h_q[i] = f32ToBf16(bf16ToF32(hn_s[i]) + res_scale * bf16ToF32(up_out[i]));

        // Core-8192 shortlist projection (BF16 linear rounded before topk like F.linear)
        linearF32(h_q, lm_core, null, logits_core, H, K);
        for (logits_core) |*lv| lv.* = bf16ToF32(f32ToBf16(lv.*));
        try topkDesc(a, logits_core, top_m, top_vals, top_idx);

        var max_v: f32 = -std.math.inf(f32);
        for (top_vals) |v| max_v = @max(max_v, v * beta);
        var sum_e: f32 = 0.0;
        for (top_vals) |*v| {
            const e = @exp(v.* * beta - max_v);
            v.* = e;
            sum_e += e;
        }
        const inv_sum = 1.0 / sum_e;
        for (top_vals, p_top) |v, *pb| pb.* = f32ToBf16(v * inv_sum);

        const dst_e = e_in[(s + 1) * H ..][0..H];
        for (0..H) |d| {
            var acc: f32 = 0.0;
            for (0..top_m) |m| acc += bf16ToF32(p_top[m]) * bf16ToF32(emb_core[top_idx[m] * H + d]);
            dst_e[d] = f32ToBf16(acc);
        }
    }

    // 2. Norm embeddings & states, project Q/K/V [B][S]
    const en = try a.alloc(bf16, B * H);
    defer a.free(en);
    const sn = try a.alloc(bf16, B * H);
    defer a.free(sn);
    const q_mat = try a.alloc(f32, B * S);
    defer a.free(q_mat);
    const k_mat = try a.alloc(f32, B * S);
    defer a.free(k_mat);
    const v_mat = try a.alloc(f32, B * S);
    defer a.free(v_mat);
    const tmp_s = try a.alloc(bf16, S);
    defer a.free(tmp_s);
    for (0..B) |s| {
        rmsNormRow(e_in[s * H ..][0..H], w.emb_norms[hop], w.eps, en[s * H ..][0..H]);
        rmsNormRow(h_pre[s * H ..][0..H], w.state_norms[hop], w.eps, sn[s * H ..][0..H]);
        linearBf16(sn[s * H ..][0..H], w.spine_pfx_q, null, tmp_s, H, S);
        for (0..S) |i| q_mat[s * S + i] = bf16ToF32(tmp_s[i]);
        linearBf16(en[s * H ..][0..H], w.spine_pfx_k, null, tmp_s, H, S);
        for (0..S) |i| k_mat[s * S + i] = bf16ToF32(tmp_s[i]);
        linearBf16(en[s * H ..][0..H], w.spine_pfx_v, null, tmp_s, H, S);
        for (0..S) |i| v_mat[s * S + i] = bf16ToF32(tmp_s[i]);
    }

    // 3. 8-head causal ALiBi prefix attention + gated recurrence
    const slopes = try a.alloc(f32, NH);
    defer a.free(slopes);
    dcfg.buildAlibiSlopes(@intCast(NH), slopes);
    const inv_sqrt_hd: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    const scores = try a.alloc(f32, B);
    defer a.free(scores);

    for (0..B) |qi| {
        for (0..NH) |hh| {
            var max_sc: f32 = -std.math.inf(f32);
            for (0..qi + 1) |ki| {
                var dot: f32 = 0.0;
                for (0..HD) |d| dot += q_mat[qi * S + hh * HD + d] * k_mat[ki * S + hh * HD + d];
                const dist: f32 = @floatFromInt(qi - ki);
                const sc = dot * inv_sqrt_hd - slopes[hh] * dist;
                scores[ki] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            var sum_e: f32 = 0.0;
            for (0..qi + 1) |ki| {
                const e = @exp(scores[ki] - max_sc);
                scores[ki] = e;
                sum_e += e;
            }
            const inv_e = 1.0 / sum_e;
            for (0..HD) |d| {
                var msg: f32 = 0.0;
                for (0..qi + 1) |ki| msg += (scores[ki] * inv_e) * v_mat[ki * S + hh * HD + d];
                const col = hh * HD + d;
                if (hop >= 1) {
                    const up = u_prev orelse return error.MissingSpinePrevState;
                    u_next[qi * S + col] = sigmoid(w.rec_gate_biases[col]) * up[qi * S + col] + msg;
                } else {
                    u_next[qi * S + col] = msg;
                }
            }
        }
    }

    // 4. RMS-scaled writeback (protect_slot0 = true leaves slot 0 bit-identical!)
    const start_slot: usize = if (w.protect_slot0) 1 else 0;
    if (w.protect_slot0) @memcpy(h_post[0..H], h_pre[0..H]);
    const w_scale = w.write_scales[hop];
    const u_bf16 = try a.alloc(bf16, S);
    defer a.free(u_bf16);
    const w_out = try a.alloc(f32, H);
    defer a.free(w_out);
    for (start_slot..B) |s| {
        const src = h_pre[s * H ..][0..H];
        const dst = h_post[s * H ..][0..H];
        const rms_h = rowRmsClamp(src, 1e-6);
        for (0..S) |i| u_bf16[i] = f32ToBf16(u_next[s * S + i]);
        linearF32(u_bf16, w.write_projs[hop], null, w_out, S, H);
        for (0..H) |i| {
            const delta_bf16 = f32ToBf16(rms_h * w_scale * bf16ToF32(f32ToBf16(w_out[i])));
            dst[i] = f32ToBf16(bf16ToF32(src[i]) + bf16ToF32(delta_bf16));
        }
    }
}

/// Bit-exact `DeepseekV4DSpine2BridgeModule.forward_tail_parallel_reference` (`runtime.py:745-781`).
/// `h_base`: `[B][H]` BF16, `prev_token_ids`: `[B - 1]` u32 -> `h_corr`: `[B][H]` BF16.
pub fn bridgeForwardTailParallel(
    a: Allocator,
    w: BridgeWeights,
    h_base: []const bf16,
    prev_token_ids: []const u32,
    full_embed: []const bf16,
    h_corr: []bf16,
) !void {
    const B = w.block_size;
    const H = w.hidden;
    const I = w.tail_inter;
    std.debug.assert(h_base.len == B * H and h_corr.len == B * H and prev_token_ids.len == B - 1);

    @memcpy(h_corr[0..H], h_base[0..H]);
    const he = try a.alloc(bf16, 2 * H);
    defer a.free(he);
    const g_vec = try a.alloc(f32, I);
    defer a.free(g_vec);
    const u_vec = try a.alloc(f32, I);
    defer a.free(u_vec);
    const act = try a.alloc(bf16, I);
    defer a.free(act);
    const down_out = try a.alloc(f32, H);
    defer a.free(down_out);
    const m_row = try a.alloc(bf16, H);
    defer a.free(m_row);
    const ts1 = w.tail_scales[1];

    for (1..B) |j| {
        const hb = h_base[j * H ..][0..H];
        const rms_base = rowRmsClamp(hb, 1e-8);
        rmsNormRow(hb, w.tail_h_norm, w.eps, he[0..H]);
        const tid: usize = @min(@as(usize, prev_token_ids[j - 1]), w.vocab - 1);
        rmsNormRow(full_embed[tid * H ..][0..H], w.tail_embed_norm, w.eps, he[H .. 2 * H]);

        linearF32(he, w.tail_gate_proj, null, g_vec, 2 * H, I);
        linearF32(he, w.tail_up_proj, null, u_vec, 2 * H, I);
        for (0..I) |i| act[i] = f32ToBf16(silu(bf16ToF32(f32ToBf16(g_vec[i]))) * bf16ToF32(f32ToBf16(u_vec[i])));
        linearF32(act, w.tail_down_proj, null, down_out, I, H);

        for (0..H) |i| m_row[i] = f32ToBf16(bf16ToF32(hb[i]) + ts1 * bf16ToF32(f32ToBf16(down_out[i])));
        const rms_corr = rowRmsClamp(m_row, 1e-8);
        const ratio = rms_base / rms_corr;
        const dst = h_corr[j * H ..][0..H];
        for (0..H) |i| dst[i] = f32ToBf16(bf16ToF32(m_row[i]) * ratio);
    }
}

/// Bit-exact `DeepseekV4DSpine2BridgeModule.walk_tail_reference` (`runtime.py:783-851`).
/// Hoists `h_base[1..B]` projections once, walks `j = 1..B-1` autoregressively over `k_cand` candidates.
/// Writes `out_tokens [B]` u32 and `out_scores [B][k_cand]` F32.
pub fn bridgeWalkTail(
    a: Allocator,
    w: BridgeWeights,
    h_base: []const bf16,
    p1_cands: []const u32, // [(B-1) * k_cand]
    s0_cands: []const u32, // [k_cand]
    s0_vals: []const f32, // [k_cand]
    k_cand: usize,
    full_embed: []const bf16,
    full_lm_head: []const bf16,
    out_tokens: []u32,
    out_scores: []f32,
) !void {
    const B = w.block_size;
    const H = w.hidden;
    const I = w.tail_inter;
    std.debug.assert(h_base.len == B * H and out_tokens.len == B and out_scores.len == B * k_cand);
    std.debug.assert(p1_cands.len == (B - 1) * k_cand and s0_cands.len == k_cand and s0_vals.len == k_cand);

    // Slot 0: direct Pass-1 selection (tail_protect_slot0 = True)
    @memcpy(out_scores[0..k_cand], s0_vals);
    var y_prev: u32 = s0_cands[0];
    out_tokens[0] = y_prev;

    // Hoist h_base[1..B] projections across all B-1 slots once
    const rms_base = try a.alloc(f32, B - 1);
    defer a.free(rms_base);
    const g_h_all = try a.alloc(bf16, (B - 1) * I);
    defer a.free(g_h_all);
    const u_h_all = try a.alloc(bf16, (B - 1) * I);
    defer a.free(u_h_all);
    const hn = try a.alloc(bf16, H);
    defer a.free(hn);

    for (1..B) |j| {
        const hb = h_base[j * H ..][0..H];
        rms_base[j - 1] = rowRmsClamp(hb, 1e-8);
        rmsNormRow(hb, w.tail_h_norm, w.eps, hn);
        for (0..I) |row| {
            const wg_h = w.tail_gate_proj[row * (2 * H) ..][0..H];
            const wu_h = w.tail_up_proj[row * (2 * H) ..][0..H];
            var ag: f32 = 0.0;
            var au: f32 = 0.0;
            for (0..H) |d| {
                const hv = bf16ToF32(hn[d]);
                ag += hv * bf16ToF32(wg_h[d]);
                au += hv * bf16ToF32(wu_h[d]);
            }
            g_h_all[(j - 1) * I + row] = f32ToBf16(ag);
            u_h_all[(j - 1) * I + row] = f32ToBf16(au);
        }
    }

    const en = try a.alloc(bf16, H);
    defer a.free(en);
    const act = try a.alloc(bf16, I);
    defer a.free(act);
    const down_out = try a.alloc(f32, H);
    defer a.free(down_out);
    const m_row = try a.alloc(bf16, H);
    defer a.free(m_row);
    const h_corr = try a.alloc(bf16, H);
    defer a.free(h_corr);
    const ts1 = w.tail_scales[1];

    for (1..B) |j| {
        const tid: usize = @min(@as(usize, y_prev), w.vocab - 1);
        rmsNormRow(full_embed[tid * H ..][0..H], w.tail_embed_norm, w.eps, en);
        for (0..I) |row| {
            const wg_e = w.tail_gate_proj[row * (2 * H) + H ..][0..H];
            const wu_e = w.tail_up_proj[row * (2 * H) + H ..][0..H];
            var ag: f32 = 0.0;
            var au: f32 = 0.0;
            for (0..H) |d| {
                const ev = bf16ToF32(en[d]);
                ag += ev * bf16ToF32(wg_e[d]);
                au += ev * bf16ToF32(wu_e[d]);
            }
            const g = bf16ToF32(f32ToBf16(bf16ToF32(g_h_all[(j - 1) * I + row]) + bf16ToF32(f32ToBf16(ag))));
            const u = bf16ToF32(f32ToBf16(bf16ToF32(u_h_all[(j - 1) * I + row]) + bf16ToF32(f32ToBf16(au))));
            act[row] = f32ToBf16(silu(g) * u);
        }
        linearF32(act, w.tail_down_proj, null, down_out, I, H);
        const hb = h_base[j * H ..][0..H];
        for (0..H) |d| m_row[d] = f32ToBf16(bf16ToF32(hb[d]) + ts1 * bf16ToF32(f32ToBf16(down_out[d])));
        const rms_corr = rowRmsClamp(m_row, 1e-8);
        const ratio = rms_base[j - 1] / rms_corr;
        for (0..H) |d| h_corr[d] = f32ToBf16(bf16ToF32(m_row[d]) * ratio);

        const cand_j = p1_cands[(j - 1) * k_cand ..][0..k_cand];
        const scores_j = out_scores[j * k_cand ..][0..k_cand];
        var best_idx: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (0..k_cand) |ci| {
            const cid: usize = @min(@as(usize, cand_j[ci]), w.vocab - 1);
            const wrow = full_lm_head[cid * H ..][0..H];
            var dot: f32 = 0.0;
            for (0..H) |d| dot += bf16ToF32(wrow[d]) * bf16ToF32(h_corr[d]);
            scores_j[ci] = dot;
            if (dot > best_val) {
                best_val = dot;
                best_idx = ci;
            }
        }
        y_prev = cand_j[best_idx];
        out_tokens[j] = y_prev;
    }
}

// --- CPU-only unit tests (mirrors Tencent/DSpine tests/test_deepseek_v4_dspine2.py) ---

const testing = std.testing;

fn fillRandBf16(rng: std.Random, slice: []bf16, scale: f32) void {
    for (slice) |*x| x.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

test "dspine2 ref: block-32 FP8 cache quant cosine > 0.998 and union_l32_l36 order-preserving dedup" {
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var x: [512]bf16 = undefined;
    var q: [512]bf16 = undefined;
    fillRandBf16(rng, &x, 0.25);
    quantizeCacheFp8Row(&x, &q, 32);
    var dot: f64 = 0;
    var nx: f64 = 0;
    var nq: f64 = 0;
    for (x, q) |a, b| {
        const fa: f64 = bf16ToF32(a);
        const fb: f64 = bf16ToF32(b);
        dot += fa * fb;
        nx += fa * fa;
        nq += fb * fb;
    }
    const cos = dot / (@sqrt(nx) * @sqrt(nq));
    try testing.expect(cos > 0.998);

    // union_l32_l36: keeps L36 order, appends first novel >= 0 from L32, pads -1
    const l36 = [_]i32{ 10, 20, -1, 30 };
    const l32 = [_]i32{ 20, -1, 40, 10, 50, 60 };
    var out6: [6]i32 = undefined;
    unionL32L36(&l36, &l32, &out6);
    try testing.expectEqualSlices(i32, &.{ 10, 20, -1, 30, 40, 50 }, &out6);

    var out8: [8]i32 = undefined;
    unionL32L36(&l36, &l32, &out8);
    try testing.expectEqualSlices(i32, &.{ 10, 20, -1, 30, 40, 50, 60, -1 }, &out8);
}

test "dspine2 ref: aux hidden fusion, hybrid SWA residual, entry fusion, shared-KV attn, and mHC lift" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const rng = prng.random();

    // 1. AuxHiddenFusion
    const H: usize = 64;
    const R: usize = 16;
    const l40_norm = try a.alloc(bf16, H);
    defer a.free(l40_norm);
    @memset(l40_norm, f32ToBf16(1.0));
    var aux_norms_arr: [4][]bf16 = undefined;
    for (0..4) |i| {
        aux_norms_arr[i] = try a.alloc(bf16, H);
        @memset(aux_norms_arr[i], f32ToBf16(1.0));
    }
    defer for (aux_norms_arr) |p| a.free(p);
    const aux_norms_const = [_][]const bf16{ aux_norms_arr[0], aux_norms_arr[1], aux_norms_arr[2], aux_norms_arr[3] };
    const down = try a.alloc(bf16, R * 4 * H);
    defer a.free(down);
    const gate_w = try a.alloc(bf16, R * H);
    defer a.free(gate_w);
    const gate_b = try a.alloc(bf16, R);
    defer a.free(gate_b);
    const up = try a.alloc(bf16, H * R);
    defer a.free(up);
    fillRandBf16(rng, down, 0.05);
    fillRandBf16(rng, gate_w, 0.05);
    fillRandBf16(rng, gate_b, 0.1);
    fillRandBf16(rng, up, 0.05);

    const h_l40 = try a.alloc(bf16, H);
    defer a.free(h_l40);
    const aux_in = try a.alloc(bf16, 4 * H);
    defer a.free(aux_in);
    const fused = try a.alloc(bf16, H);
    defer a.free(fused);
    fillRandBf16(rng, h_l40, 0.5);
    fillRandBf16(rng, aux_in, 0.5);

    try auxHiddenFusionRow(a, .{
        .hidden = H,
        .num_aux = 4,
        .rank = R,
        .eps = 1e-20,
        .l40_norm = l40_norm,
        .aux_norms = &aux_norms_const,
        .down = down,
        .gate_w = gate_w,
        .gate_b = gate_b,
        .up = up,
    }, h_l40, aux_in, fused);
    // Residual fusion must differ from h_l40 when weights are non-zero and stay finite
    var diff_count: usize = 0;
    for (h_l40, fused) |x, y| {
        try testing.expect(std.math.isFinite(bf16ToF32(y)));
        if (x != y) diff_count += 1;
    }
    try testing.expect(diff_count > 0);

    // 2. Hybrid Own-SWA residual zero-gate identity: when swa_gate == 0, output == target_swa_kv!
    const D: usize = 32;
    const swa_wkv = try a.alloc(bf16, D * H);
    defer a.free(swa_wkv);
    fillRandBf16(rng, swa_wkv, 0.1);
    const swa_kv_norm = try a.alloc(bf16, D);
    defer a.free(swa_kv_norm);
    @memset(swa_kv_norm, f32ToBf16(1.0));
    const swa_gate_zero = try a.alloc(bf16, D);
    defer a.free(swa_gate_zero);
    @memset(swa_gate_zero, 0);
    const tgt_kv = try a.alloc(bf16, D);
    defer a.free(tgt_kv);
    fillRandBf16(rng, tgt_kv, 0.4);
    var freqs: [16]f32 = undefined;
    for (0..8) |i| {
        freqs[i] = @cos(@as(f32, @floatFromInt(i)) * 0.1);
        freqs[8 + i] = @sin(@as(f32, @floatFromInt(i)) * 0.1);
    }
    const swa_out = try a.alloc(bf16, D);
    defer a.free(swa_out);
    try projectHybridSwaRow(a, .{
        .hidden = H,
        .head_dim = D,
        .rope_dim = 16,
        .eps = 1e-20,
        .mode = .residual,
        .swa_in_norm = l40_norm,
        .swa_wkv = swa_wkv,
        .swa_kv_norm = swa_kv_norm,
        .swa_gate = swa_gate_zero,
    }, fused, &freqs, tgt_kv, swa_out);
    try testing.expectEqualSlices(bf16, tgt_kv, swa_out);

    // 3. Shared-KV online MQA causal invariance: perturbing future block slot does not change earlier slot!
    const B: usize = 8;
    const heads: usize = 4;
    const W: usize = 6;
    const G: usize = 5;
    const q = try a.alloc(bf16, B * heads * D);
    defer a.free(q);
    const win_kv = try a.alloc(bf16, W * D);
    defer a.free(win_kv);
    const glob_kv = try a.alloc(bf16, G * D);
    defer a.free(glob_kv);
    const draft_kv = try a.alloc(bf16, B * D);
    defer a.free(draft_kv);
    fillRandBf16(rng, q, 0.3);
    fillRandBf16(rng, win_kv, 0.3);
    fillRandBf16(rng, glob_kv, 0.3);
    fillRandBf16(rng, draft_kv, 0.3);
    const win_vis = [_]bool{ true, true, false, true, true, true };
    const glob_vis = [_]bool{ true, false, true, true, false };
    const sinks = [_]f32{ 0.1, -0.2, 0.3, 0.0 };
    const o1 = try a.alloc(bf16, B * heads * D);
    defer a.free(o1);
    const o2 = try a.alloc(bf16, B * heads * D);
    defer a.free(o2);
    try attendSharedKvOnline(a, q, win_kv, &win_vis, glob_kv, &glob_vis, draft_kv, &sinks, B, heads, D, true, o1);
    // Perturb draft_kv slot 5..7 -> slots 0..4 must remain bit-identical!
    for (5 * D .. B * D) |i| draft_kv[i] = f32ToBf16(bf16ToF32(draft_kv[i]) + 5.0);
    try attendSharedKvOnline(a, q, win_kv, &win_vis, glob_kv, &glob_vis, draft_kv, &sinks, B, heads, D, true, o2);
    try testing.expectEqualSlices(bf16, o1[0 .. 5 * heads * D], o2[0 .. 5 * heads * D]);

    // 4. 4-stream mHC lift exact collapse identity
    const rows: usize = 8;
    const streams = try a.alloc(bf16, rows * 4 * H);
    defer a.free(streams);
    const lifted = try a.alloc(bf16, rows * 4 * H);
    defer a.free(lifted);
    const pre_mix = try a.alloc(f32, rows * 4);
    defer a.free(pre_mix);
    const delta = try a.alloc(f32, rows * H);
    defer a.free(delta);
    fillRandBf16(rng, streams, 0.3);
    for (0..rows) |r| {
        var s_sum: f32 = 0;
        for (0..4) |m| {
            const v = rng.float(f32) + 0.1;
            pre_mix[r * 4 + m] = v;
            s_sum += v;
        }
        for (0..4) |m| pre_mix[r * 4 + m] /= s_sum;
    }
    for (delta) |*d| d.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    liftDeltaToStreams(streams, pre_mix, delta, rows, 4, H, lifted);
    for (0..rows) |r| {
        for (0..H) |d| {
            var before: f32 = 0;
            var after: f32 = 0;
            for (0..4) |m| {
                before += pre_mix[r * 4 + m] * bf16ToF32(streams[(r * 4 + m) * H + d]);
                after += pre_mix[r * 4 + m] * bf16ToF32(lifted[(r * 4 + m) * H + d]);
            }
            try testing.expectApproxEqAbs(before + delta[r * H + d], after, 2e-2);
        }
    }
}

test "dspine2 ref: 2-hop Pre-MoE Spine causality/slot0-protection and Tail walk == teacher-forced parity" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    const B: usize = 8;
    const H: usize = 64;
    const V: usize = 128;
    const K: usize = 32;
    const R: usize = 16;
    const S: usize = 32;
    const NH: usize = 8;
    const I: usize = 64;

    var core_ids: [K]i64 = undefined;
    for (0..K) |i| core_ids[i] = @intCast(i * 3);

    const read_res = [_]f32{ 0.25, 0.30 };
    const raw_inv_temp = [_]f32{ -1.897, -1.2 };
    const write_scales = [_]f32{ 0.15, 0.12 };
    var rec_bias: [S]f32 = undefined;
    for (&rec_bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.05 - 0.5;
    const tail_scales = [_]f32{ 0.1, 0.2, 0.1 };

    var rn: [2][]bf16 = undefined;
    var rg: [2][]bf16 = undefined;
    var rd: [2][]bf16 = undefined;
    var ru: [2][]bf16 = undefined;
    var en: [2][]bf16 = undefined;
    var sn: [2][]bf16 = undefined;
    var wp: [2][]bf16 = undefined;
    for (0..2) |h| {
        rn[h] = try a.alloc(bf16, H);
        @memset(rn[h], f32ToBf16(1.0));
        en[h] = try a.alloc(bf16, H);
        @memset(en[h], f32ToBf16(1.0));
        sn[h] = try a.alloc(bf16, H);
        @memset(sn[h], f32ToBf16(1.0));
        rg[h] = try a.alloc(bf16, R * H);
        fillRandBf16(rng, rg[h], 0.08);
        rd[h] = try a.alloc(bf16, R * H);
        fillRandBf16(rng, rd[h], 0.08);
        ru[h] = try a.alloc(bf16, H * R);
        fillRandBf16(rng, ru[h], 0.08);
        wp[h] = try a.alloc(bf16, H * S);
        fillRandBf16(rng, wp[h], 0.08);
    }
    defer for (0..2) |h| {
        a.free(rn[h]);
        a.free(rg[h]);
        a.free(rd[h]);
        a.free(ru[h]);
        a.free(en[h]);
        a.free(sn[h]);
        a.free(wp[h]);
    };

    const pq = try a.alloc(bf16, S * H);
    defer a.free(pq);
    const pk = try a.alloc(bf16, S * H);
    defer a.free(pk);
    const pv = try a.alloc(bf16, S * H);
    defer a.free(pv);
    fillRandBf16(rng, pq, 0.08);
    fillRandBf16(rng, pk, 0.08);
    fillRandBf16(rng, pv, 0.08);

    const thn = try a.alloc(bf16, H);
    defer a.free(thn);
    @memset(thn, f32ToBf16(1.0));
    const ten = try a.alloc(bf16, H);
    defer a.free(ten);
    @memset(ten, f32ToBf16(1.0));
    const tgp = try a.alloc(bf16, I * 2 * H);
    defer a.free(tgp);
    const tup = try a.alloc(bf16, I * 2 * H);
    defer a.free(tup);
    const tdp = try a.alloc(bf16, H * I);
    defer a.free(tdp);
    fillRandBf16(rng, tgp, 0.08);
    fillRandBf16(rng, tup, 0.08);
    fillRandBf16(rng, tdp, 0.08);

    const rn_c = [_][]const bf16{ rn[0], rn[1] };
    const rg_c = [_][]const bf16{ rg[0], rg[1] };
    const rd_c = [_][]const bf16{ rd[0], rd[1] };
    const ru_c = [_][]const bf16{ ru[0], ru[1] };
    const en_c = [_][]const bf16{ en[0], en[1] };
    const sn_c = [_][]const bf16{ sn[0], sn[1] };
    const wp_c = [_][]const bf16{ wp[0], wp[1] };

    const bw: BridgeWeights = .{
        .hidden = H,
        .vocab = V,
        .block_size = B,
        .num_hops = 2,
        .core_k = K,
        .top_m = 16,
        .translator_rank = R,
        .spine_dim = S,
        .spine_heads = NH,
        .tail_inter = I,
        .protect_slot0 = true,
        .tail_protect_slot0 = true,
        .eps = 1e-6,
        .core_ids = &core_ids,
        .read_res_scales = &read_res,
        .raw_inv_temp = &raw_inv_temp,
        .write_scales = &write_scales,
        .rec_gate_biases = &rec_bias,
        .tail_scales = &tail_scales,
        .read_norms = &rn_c,
        .read_gate = &rg_c,
        .read_down = &rd_c,
        .read_up = &ru_c,
        .emb_norms = &en_c,
        .state_norms = &sn_c,
        .write_projs = &wp_c,
        .spine_pfx_q = pq,
        .spine_pfx_k = pk,
        .spine_pfx_v = pv,
        .tail_h_norm = thn,
        .tail_embed_norm = ten,
        .tail_gate_proj = tgp,
        .tail_up_proj = tup,
        .tail_down_proj = tdp,
    };

    const full_embed = try a.alloc(bf16, V * H);
    defer a.free(full_embed);
    const full_lm = try a.alloc(bf16, V * H);
    defer a.free(full_lm);
    fillRandBf16(rng, full_embed, 0.05);
    fillRandBf16(rng, full_lm, 0.05);

    const h_pre = try a.alloc(bf16, B * H);
    defer a.free(h_pre);
    fillRandBf16(rng, h_pre, 0.4);

    // 1. Hop 0 & Hop 1: Slot 0 protected + strict causal prefix invariance!
    const h_post0 = try a.alloc(bf16, B * H);
    defer a.free(h_post0);
    const u_hop0 = try a.alloc(f32, B * S);
    defer a.free(u_hop0);
    try bridgeForwardHop(a, bw, h_pre, 19, 0, full_embed, full_lm, null, h_post0, u_hop0);
    try testing.expectEqualSlices(bf16, h_pre[0..H], h_post0[0..H]);
    try testing.expect(!std.mem.eql(bf16, h_pre[H..], h_post0[H..]));

    const h_pert = try a.dupe(bf16, h_pre);
    defer a.free(h_pert);
    for (4 * H .. B * H) |i| h_pert[i] = f32ToBf16(bf16ToF32(h_pert[i]) + 2.5);
    const h_post0_p = try a.alloc(bf16, B * H);
    defer a.free(h_post0_p);
    const u_hop0_p = try a.alloc(f32, B * S);
    defer a.free(u_hop0_p);
    try bridgeForwardHop(a, bw, h_pert, 19, 0, full_embed, full_lm, null, h_post0_p, u_hop0_p);
    // Slots 0..3 depend only on sender slots 0..2 (< 4) -> bit-identical!
    try testing.expectEqualSlices(bf16, h_post0[0 .. 4 * H], h_post0_p[0 .. 4 * H]);
    for (0 .. 4 * S) |i| try testing.expectApproxEqAbs(u_hop0[i], u_hop0_p[i], 1e-6);

    const h_post1 = try a.alloc(bf16, B * H);
    defer a.free(h_post1);
    const u_hop1 = try a.alloc(f32, B * S);
    defer a.free(u_hop1);
    try bridgeForwardHop(a, bw, h_post0, 19, 1, full_embed, full_lm, u_hop0, h_post1, u_hop1);
    try testing.expectEqualSlices(bf16, h_post0[0..H], h_post1[0..H]);

    // 2. Tail walk == parallel teacher-forced exact parity!
    const k_cand: usize = 32;
    const s0_cands = try a.alloc(u32, k_cand);
    defer a.free(s0_cands);
    const s0_vals = try a.alloc(f32, k_cand);
    defer a.free(s0_vals);
    const p1_cands = try a.alloc(u32, (B - 1) * k_cand);
    defer a.free(p1_cands);
    const row_logits = try a.alloc(f32, V);
    defer a.free(row_logits);
    const tk_vals = try a.alloc(f32, k_cand);
    defer a.free(tk_vals);
    const tk_idx = try a.alloc(usize, k_cand);
    defer a.free(tk_idx);
    for (0..B) |s| {
        linearF32(h_post1[s * H ..][0..H], full_lm, null, row_logits, H, V);
        try topkDesc(a, row_logits, k_cand, tk_vals, tk_idx);
        if (s == 0) {
            for (0..k_cand) |ci| {
                s0_cands[ci] = @intCast(tk_idx[ci]);
                s0_vals[ci] = bf16ToF32(f32ToBf16(tk_vals[ci]));
            }
        } else {
            for (0..k_cand) |ci| p1_cands[(s - 1) * k_cand + ci] = @intCast(tk_idx[ci]);
        }
    }

    var walk_toks: [B]u32 = undefined;
    const walk_scores = try a.alloc(f32, B * k_cand);
    defer a.free(walk_scores);
    try bridgeWalkTail(a, bw, h_post1, p1_cands, s0_cands, s0_vals, k_cand, full_embed, full_lm, &walk_toks, walk_scores);
    try testing.expectEqual(s0_cands[0], walk_toks[0]);

    const h_corr_par = try a.alloc(bf16, B * H);
    defer a.free(h_corr_par);
    try bridgeForwardTailParallel(a, bw, h_post1, walk_toks[0 .. B - 1], full_embed, h_corr_par);
    try testing.expectEqualSlices(bf16, h_post1[0..H], h_corr_par[0..H]);

    for (1..B) |j| {
        var best_ci: usize = 0;
        var best_sc: f32 = -std.math.inf(f32);
        for (0..k_cand) |ci| {
            const cid = p1_cands[(j - 1) * k_cand + ci];
            var dot: f32 = 0.0;
            for (0..H) |d| dot += bf16ToF32(full_lm[cid * H + d]) * bf16ToF32(h_corr_par[j * H + d]);
            try testing.expectApproxEqAbs(dot, walk_scores[j * k_cand + ci], 1e-3);
            if (dot > best_sc) {
                best_sc = dot;
                best_ci = ci;
            }
        }
        try testing.expectEqual(p1_cands[(j - 1) * k_cand + best_ci], walk_toks[j]);
    }
}

test "dspine2 ref: cross-language 0-ULP bit parity against independent Python Tencent/DSpine oracle" {
    const a = testing.allocator;
    const Lcg = struct {
        s: u64,
        fn next(self: *@This()) u64 {
            self.s = self.s *% 6364136223846793005 +% 1442695040888963407;
            return self.s;
        }
        fn f32Signed(self: *@This(), scale: f32) f32 {
            const u: f32 = @as(f32, @floatFromInt((self.next() >> 40) & 0xFFFFFF)) / @as(f32, @floatFromInt(@as(u32, 1) << 24));
            return (2.0 * u - 1.0) * scale;
        }
        fn bf16Vec(self: *@This(), alloc: Allocator, n: usize, scale: f32) ![]bf16 {
            const out = try alloc.alloc(bf16, n);
            for (out) |*v| v.* = f32ToBf16(self.f32Signed(scale));
            return out;
        }
        fn bf16Centered(self: *@This(), alloc: Allocator, n: usize, base: f32, scale: f32) ![]bf16 {
            const out = try alloc.alloc(bf16, n);
            for (out) |*v| v.* = f32ToBf16(base + self.f32Signed(scale));
            return out;
        }
        fn f32Vec(self: *@This(), alloc: Allocator, n: usize, base: f32, scale: f32) ![]f32 {
            const out = try alloc.alloc(f32, n);
            for (out) |*v| v.* = base + self.f32Signed(scale);
            return out;
        }
    };

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    var rng: Lcg = .{ .s = 0xD5912E8B };

    // 1. AuxHiddenFusion (H=16, NA=4, R=8, eps=1e-20)
    const H: usize = 16;
    const NA: usize = 4;
    const R: usize = 8;
    const l40 = try rng.bf16Vec(ar, H, 0.5);
    const aux_flat = try ar.alloc(bf16, NA * H);
    for (0..NA) |i| @memcpy(aux_flat[i * H ..][0..H], try rng.bf16Vec(ar, H, 0.5));
    const l40_norm = try rng.bf16Centered(ar, H, 1.0, 0.1);
    var aux_norm_ptrs: [NA][]const bf16 = undefined;
    for (0..NA) |i| aux_norm_ptrs[i] = try rng.bf16Centered(ar, H, 1.0, 0.1);
    const af_w: AuxFusionWeights = .{
        .hidden = H,
        .num_aux = NA,
        .rank = R,
        .eps = 1e-20,
        .l40_norm = l40_norm,
        .aux_norms = &aux_norm_ptrs,
        .down = try rng.bf16Vec(ar, R * NA * H, 0.2),
        .gate_w = try rng.bf16Vec(ar, R * H, 0.2),
        .gate_b = try rng.bf16Centered(ar, R, -1.5, 0.2),
        .up = try rng.bf16Vec(ar, H * R, 0.2),
    };
    const aux_fused = try ar.alloc(bf16, H);
    try auxHiddenFusionRow(ar, af_w, l40, aux_flat, aux_fused);
    const exp_aux = [H]bf16{ 0x3e78, 0xbea8, 0xbee2, 0xbd7b, 0x3d9e, 0x3d77, 0xbe1f, 0xbe89, 0x3e90, 0xbefd, 0xbef1, 0xbee1, 0x3e7b, 0xbedf, 0x3e2c, 0xbe26 };
    try testing.expectEqualSlices(bf16, &exp_aux, aux_fused);

    // 2. EntryFusionAndExpand (B=4, H=16, CR=6, M=4, valid_prev=true)
    const B: usize = 4;
    const CR: usize = 6;
    const raw_embeds = try ar.alloc(bf16, B * H);
    for (0..B) |s| @memcpy(raw_embeds[s * H ..][0..H], try rng.bf16Vec(ar, H, 0.5));
    const prev_h = try rng.bf16Vec(ar, H, 0.5);
    const mtp_enorm = try rng.bf16Centered(ar, H, 1.0, 0.1);
    const mtp_hnorm = try rng.bf16Centered(ar, H, 1.0, 0.1);
    const mtp_eh = try rng.bf16Vec(ar, H * 2 * H, 0.15);
    const mtp_gate = try rng.bf16Centered(ar, H, 0.2, 0.1);
    const slot_embed = try rng.bf16Vec(ar, H * (B - 1), 0.1);
    const ctx_enorm = try rng.bf16Centered(ar, H, 1.0, 0.1);
    const ctx_hnorm = try rng.bf16Centered(ar, H, 1.0, 0.1);
    const ctx_down = try rng.bf16Vec(ar, (B - 1) * CR * 2 * H, 0.15);
    var ctx_up: [B - 1][]const bf16 = undefined;
    for (0..B - 1) |s| ctx_up[s] = try rng.bf16Vec(ar, H * CR, 0.15);

    const ef_w: EntryFusionWeights = .{
        .hidden = H,
        .block_size = B,
        .ctx_rank = CR,
        .eps = 1e-20,
        .hc_mult = 4,
        .mtp_enorm = mtp_enorm,
        .mtp_hnorm = mtp_hnorm,
        .mtp_eh_proj = mtp_eh,
        .mtp_gate = mtp_gate,
        .slot_embed = slot_embed,
        .ctx_enorm = ctx_enorm,
        .ctx_hnorm = ctx_hnorm,
        .ctx_down = ctx_down,
        .ctx_up = &ctx_up,
    };
    const streams = try ar.alloc(bf16, B * 4 * H);
    const pres = try ar.alloc(f32, B * 4);
    try entryFusionAndExpand(ar, ef_w, raw_embeds, prev_h, true, streams, pres);
    const exp_e0 = [H]bf16{ 0x3f01, 0x3eb7, 0xbb10, 0xbc58, 0x3ebb, 0x3e42, 0x3e5e, 0xbd66, 0x3cd8, 0xbde8, 0xbe87, 0x3eba, 0xbf24, 0xbe13, 0x3ebc, 0x3ea9 };
    const exp_e3 = [H]bf16{ 0xbeb5, 0xbe94, 0x3c37, 0xbe26, 0x3e7a, 0x3eb2, 0x3e5a, 0xbe5d, 0xbc55, 0xbd85, 0xbef3, 0xbedb, 0x3e8b, 0x3e0b, 0xbd8a, 0x3eaa };
    try testing.expectEqualSlices(bf16, &exp_e0, streams[0..H]);
    try testing.expectEqualSlices(bf16, &exp_e3, streams[3 * 4 * H ..][0..H]);

    // 3. Pre-MoE 2-Hop Spine + Hoisted Tail Walk
    const S: usize = 16;
    const NH: usize = 4;
    const TR: usize = 8;
    const CK: usize = 12;
    const V: usize = 24;
    const I: usize = 20;
    const TOP_M: usize = 4;
    var core_ids: [CK]i64 = undefined;
    for (0..CK) |i| core_ids[i] = @intCast(i * 2);
    const full_embed = try ar.alloc(bf16, V * H);
    for (0..V) |v| @memcpy(full_embed[v * H ..][0..H], try rng.bf16Vec(ar, H, 0.3));
    const full_lm = try ar.alloc(bf16, V * H);
    for (0..V) |v| @memcpy(full_lm[v * H ..][0..H], try rng.bf16Vec(ar, H, 0.3));
    var rn: [2][]const bf16 = undefined;
    var rg: [2][]const bf16 = undefined;
    var rd: [2][]const bf16 = undefined;
    var ru: [2][]const bf16 = undefined;
    var en: [2][]const bf16 = undefined;
    var sn: [2][]const bf16 = undefined;
    var wp: [2][]const bf16 = undefined;
    for (0..2) |hi| {
        rn[hi] = try rng.bf16Centered(ar, H, 1.0, 0.05);
        rg[hi] = try rng.bf16Vec(ar, TR * H, 0.2);
        rd[hi] = try rng.bf16Vec(ar, TR * H, 0.2);
        ru[hi] = try rng.bf16Vec(ar, H * TR, 0.2);
        en[hi] = try rng.bf16Centered(ar, H, 1.0, 0.05);
        sn[hi] = try rng.bf16Centered(ar, H, 1.0, 0.05);
        wp[hi] = try rng.bf16Vec(ar, H * S, 0.2);
    }
    const pfx_q = try rng.bf16Vec(ar, S * H, 0.2);
    const pfx_k = try rng.bf16Vec(ar, S * H, 0.2);
    const pfx_v = try rng.bf16Vec(ar, S * H, 0.2);
    const rec_bias = try rng.f32Vec(ar, S, -1.2, 0.2);
    const tail_hn = try rng.bf16Centered(ar, H, 1.0, 0.05);
    const tail_en = try rng.bf16Centered(ar, H, 1.0, 0.05);
    const tail_gh = try rng.bf16Vec(ar, I * H, 0.2);
    const tail_ge = try rng.bf16Vec(ar, I * H, 0.2);
    const tail_uh = try rng.bf16Vec(ar, I * H, 0.2);
    const tail_ue = try rng.bf16Vec(ar, I * H, 0.2);
    const tail_dn = try rng.bf16Vec(ar, H * I, 0.2);
    const tail_gate_full = try ar.alloc(bf16, I * 2 * H);
    const tail_up_full = try ar.alloc(bf16, I * 2 * H);
    for (0..I) |row| {
        @memcpy(tail_gate_full[row * 2 * H ..][0..H], tail_gh[row * H ..][0..H]);
        @memcpy(tail_gate_full[row * 2 * H + H ..][0..H], tail_ge[row * H ..][0..H]);
        @memcpy(tail_up_full[row * 2 * H ..][0..H], tail_uh[row * H ..][0..H]);
        @memcpy(tail_up_full[row * 2 * H + H ..][0..H], tail_ue[row * H ..][0..H]);
    }
    const bw: BridgeWeights = .{
        .hidden = H,
        .vocab = V,
        .block_size = B,
        .num_hops = 2,
        .core_k = CK,
        .top_m = TOP_M,
        .translator_rank = TR,
        .spine_dim = S,
        .spine_heads = NH,
        .tail_inter = I,
        .protect_slot0 = true,
        .tail_protect_slot0 = true,
        .eps = 1e-6,
        .core_ids = &core_ids,
        .read_res_scales = &.{ 0.25, 0.30 },
        .raw_inv_temp = &.{ -1.5, -0.8 },
        .write_scales = &.{ 0.15, 0.18 },
        .rec_gate_biases = rec_bias,
        .tail_scales = &.{ 0.10, 0.22, 0.10 },
        .read_norms = &rn,
        .read_gate = &rg,
        .read_down = &rd,
        .read_up = &ru,
        .emb_norms = &en,
        .state_norms = &sn,
        .write_projs = &wp,
        .spine_pfx_q = pfx_q,
        .spine_pfx_k = pfx_k,
        .spine_pfx_v = pfx_v,
        .tail_h_norm = tail_hn,
        .tail_embed_norm = tail_en,
        .tail_gate_proj = tail_gate_full,
        .tail_up_proj = tail_up_full,
        .tail_down_proj = tail_dn,
    };
    const h_pre = try ar.alloc(bf16, B * H);
    for (0..B) |s| @memcpy(h_pre[s * H ..][0..H], try rng.bf16Vec(ar, H, 0.4));

    const h_post0 = try ar.alloc(bf16, B * H);
    const u_hop0 = try ar.alloc(f32, B * S);
    try bridgeForwardHop(ar, bw, h_pre, 7, 0, full_embed, full_lm, null, h_post0, u_hop0);
    const exp_p0_s3 = [H]bf16{ 0x3eaf, 0xbeab, 0x3ebf, 0x3e96, 0xbeaf, 0xbe76, 0xbe9d, 0xbe7d, 0x3e82, 0x3cec, 0x3e97, 0xbe5c, 0x3c45, 0x3ecc, 0xbe9c, 0xbdd1 };
    try testing.expectEqualSlices(bf16, &exp_p0_s3, h_post0[3 * H ..][0..H]);

    const h_post1 = try ar.alloc(bf16, B * H);
    const u_hop1 = try ar.alloc(f32, B * S);
    try bridgeForwardHop(ar, bw, h_post0, 7, 1, full_embed, full_lm, u_hop0, h_post1, u_hop1);
    const exp_p1_s3 = [H]bf16{ 0x3eb1, 0xbeac, 0x3ec4, 0x3e9f, 0xbeb4, 0xbe83, 0xbea2, 0xbe89, 0x3e86, 0x3d0a, 0x3e93, 0xbe3f, 0x3c68, 0x3ecb, 0xbe9e, 0xbdfc };
    try testing.expectEqualSlices(bf16, &exp_p1_s3, h_post1[3 * H ..][0..H]);

    // 4. Pass-1 Top-8 + 3-step Hoisted Tail Walk
    const k_cand: usize = 8;
    const s0_cands = try ar.alloc(u32, k_cand);
    const s0_vals = try ar.alloc(f32, k_cand);
    const p1_cands = try ar.alloc(u32, (B - 1) * k_cand);
    const row_logits = try ar.alloc(f32, V);
    const tk_vals = try ar.alloc(f32, k_cand);
    const tk_idx = try ar.alloc(usize, k_cand);
    for (0..B) |s| {
        linearF32(h_post1[s * H ..][0..H], full_lm, null, row_logits, H, V);
        try topkDesc(ar, row_logits, k_cand, tk_vals, tk_idx);
        if (s == 0) {
            for (0..k_cand) |ci| {
                s0_cands[ci] = @intCast(tk_idx[ci]);
                s0_vals[ci] = bf16ToF32(f32ToBf16(tk_vals[ci]));
            }
        } else {
            for (0..k_cand) |ci| p1_cands[(s - 1) * k_cand + ci] = @intCast(tk_idx[ci]);
        }
    }
    var walk_toks: [B]u32 = undefined;
    const walk_scores = try ar.alloc(f32, B * k_cand);
    try bridgeWalkTail(ar, bw, h_post1, p1_cands, s0_cands, s0_vals, k_cand, full_embed, full_lm, &walk_toks, walk_scores);
    try testing.expectEqualSlices(u32, &.{ 18, 19, 4, 13 }, &walk_toks);
    const exp_top = [B]f32{ 0.324219, 0.314624, 0.276285, 0.482672 };
    for (0..B) |s| {
        var best_s: f32 = -std.math.inf(f32);
        for (0..k_cand) |ci| best_s = @max(best_s, walk_scores[s * k_cand + ci]);
        try testing.expectApproxEqAbs(exp_top[s], best_s, 1e-5);
    }
}
