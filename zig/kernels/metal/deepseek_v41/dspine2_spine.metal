// DeepSeek-V4.1 DSpine2-b8 Aux-Hidden Fusion and Slot-0/Ctx Entry Fusion + 4-Stream Expand kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_sp_silu(float x) { return x / (1.0f + precise::exp(-x)); }
inline float tf_sp_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

struct TfDs2AuxConcatNormArgs {
  uint rows;
  uint num_aux;
  uint hidden;
  float eps;
  ulong norm_byte_offs[9];
};

// Batched RMSNorm for AuxHiddenFusion matching glue.metal tf_dsv41_rms lane order and XOR butterfly 0-ULP.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_aux_concat_norm(
    const device bfloat* TAPS [[buffer(0)]],
    const device bfloat* L40 [[buffer(1)]],
    const device uchar* ARENA [[buffer(2)]],
    device bfloat* AUX_CAT [[buffer(3)]],
    device bfloat* L40_N [[buffer(4)]],
    constant TfDs2AuxConcatNormArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint k = tg.y;
  if (r >= a.rows || k > a.num_aux) return;
  const uint H = a.hidden;
  const bool is_l40 = (k == a.num_aux);
  const device bfloat* src = is_l40 ? (L40 + ulong(r) * H) : (TAPS + ulong(r * a.num_aux + k) * H);
  device bfloat* dst = is_l40 ? (L40_N + ulong(r) * H) : (AUX_CAT + ulong(r * a.num_aux + k) * H);
  const device float* wt = reinterpret_cast<const device float*>(ARENA + a.norm_byte_offs[k]);

  threadgroup float part[8];
  float s = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(src[d]);
    s = fma(v, v, s);
  }
  for (uint m = 16u; m > 0u; m >>= 1u) s += simd_shuffle_xor(s, ushort(m));
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = part[0];
  for (uint j = 1u; j < 8u; ++j) total += part[j];
  const float inv = precise::rsqrt(precise::divide(total, float(H)) + a.eps);
  for (uint d = tid; d < H; d += 256u) {
    dst[d] = bfloat(wt[d] * (float(src[d]) * inv));
  }
}

struct TfDs2AuxGateArgs {
  uint rows;
  uint rank;
};

// prod = bf16(silu(a_lat) * sigmoid(g_lat + g_bias))
kernel void tf_dsv41_dspine2_aux_gate_silu(
    const device bfloat* A_LAT [[buffer(0)]],
    const device bfloat* G_LAT [[buffer(1)]],
    const device float* G_BIAS [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    constant TfDs2AuxGateArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.rank || gid.y >= a.rows) return;
  const ulong idx = ulong(gid.y) * a.rank + gid.x;
  const float av = float(A_LAT[idx]);
  const float gv = float(G_LAT[idx]) + G_BIAS[gid.x];
  OUT[idx] = bfloat(tf_sp_silu(av) * tf_sp_sigmoid(gv));
}

struct TfDs2ScaleAddArgs {
  uint count;
  float scale;
};

// out[i] = bf16(float(a[i]) + scale * float(b[i]))
kernel void tf_dsv41_dspine2_bf16_scale_add(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant TfDs2ScaleAddArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(fma(a.scale, float(B[gid]), float(A[gid])));
}

struct TfDs2ElemArgs {
  uint count;
};

// out[i] = bf16(silu(float(x[i])))
kernel void tf_dsv41_dspine2_silu(
    const device bfloat* X [[buffer(0)]],
    device bfloat* OUT [[buffer(1)]],
    constant TfDs2ElemArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(tf_sp_silu(float(X[gid])));
}

// out[i] = bf16(silu(float(g[i])) * float(d[i]))
kernel void tf_dsv41_dspine2_swiglu(
    const device bfloat* G [[buffer(0)]],
    const device bfloat* D [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant TfDs2ElemArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(tf_sp_silu(float(G[gid])) * float(D[gid]));
}

struct TfDs2ConcatNormArgs {
  uint rows;
  uint hidden;
  uint has_valid_mask;
  float eps;
};

// Build [enorm(E[x_a]); valid * hnorm(h_prev)] [rows, 2*H] bf16 with exact baseline scalar lane reduction.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_concat_eh_norm(
    const device bfloat* RAW_EMBEDS [[buffer(0)]],
    const device bfloat* PREV_H [[buffer(1)]],
    const device float* ENORM [[buffer(2)]],
    const device float* HNORM [[buffer(3)]],
    const device uint* ANC_POS [[buffer(4)]],
    device bfloat* OUT_EH [[buffer(5)]],
    constant TfDs2ConcatNormArgs& a [[buffer(6)]],
    constant uint& block_size [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint H = a.hidden;
  const device bfloat* e_row = RAW_EMBEDS + ulong(tg * block_size) * H;
  const device bfloat* h_row = PREV_H + ulong(tg) * H;
  device bfloat* dst = OUT_EH + ulong(tg) * (2u * H);

  threadgroup float ss_e[8];
  threadgroup float ss_h[8];
  float le = 0.0f, lh = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float ev = float(e_row[d]);
    const float hv = float(h_row[d]);
    le = fma(ev, ev, le);
    lh = fma(hv, hv, lh);
  }
  le = simd_sum(le);
  lh = simd_sum(lh);
  if (lane == 0u) {
    ss_e[sg] = le;
    ss_h[sg] = lh;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float te = (tid < 8u) ? ss_e[tid] : 0.0f;
  float th = (tid < 8u) ? ss_h[tid] : 0.0f;
  te = simd_sum(te);
  th = simd_sum(th);
  threadgroup float inv_sh[2];
  if (tid == 0u) {
    inv_sh[0] = rsqrt(te / float(H) + a.eps);
    inv_sh[1] = rsqrt(th / float(H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_e = inv_sh[0];
  const float inv_h = inv_sh[1];
  const bool valid = (a.has_valid_mask == 0u) || (ANC_POS[tg] > 0u);

  for (uint d = tid; d < H; d += 256u) {
    dst[d] = bfloat(ENORM[d] * (float(e_row[d]) * inv_e));
    dst[H + d] = valid ? bfloat(HNORM[d] * (float(h_row[d]) * inv_h)) : bfloat(0.0f);
  }
}

struct TfDs2EntryArgs {
  uint asks;
  uint block_size;
  uint hidden;
  uint hc_mult;
  uint has_mtp;
  uint has_slot_embed;
  uint has_ctx_init;
  uint pad;
};

// Slot-0 MTP fusion + SlotEmbedOnly (fused_rms) + ContextAwareSlotInit (raw_rms) + 4-stream mHC expansion.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_entry_fuse_expand(
    const device bfloat* RAW_EMBEDS [[buffer(0)]],
    const device bfloat* MTP_PROJ [[buffer(1)]],
    const device float* MTP_GATE [[buffer(2)]],
    const device bfloat* SLOT_EMBED [[buffer(3)]],
    const device bfloat* CTX_DELTAS [[buffer(4)]],
    const device uint* ANC_POS [[buffer(5)]],
    device bfloat* STREAMS [[buffer(6)]],
    device float* PRES [[buffer(7)]],
    constant TfDs2EntryArgs& a [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint H = a.hidden;
  const uint B = a.block_size;
  const uint M = a.hc_mult;
  const bool valid = ANC_POS[tg] > 0u;
  const device bfloat* raw0 = RAW_EMBEDS + ulong(tg * B) * H;
  const device bfloat* mp = MTP_PROJ + ulong(tg) * H;

  threadgroup float ss_raw[8];
  threadgroup float ss_fused[8];
  float l_raw = 0.0f, l_fused = 0.0f;

  for (uint d = tid; d < H; d += 256u) {
    const float r0 = float(raw0[d]);
    l_raw = fma(r0, r0, l_raw);
    float f0 = r0;
    if (a.has_mtp != 0u && valid) {
      const float delta = float(bfloat(float(mp[d]) * MTP_GATE[d]));
      f0 = float(bfloat(r0 + delta));
    }
    l_fused = fma(f0, f0, l_fused);
    const bfloat f0_b = bfloat(f0);
    for (uint m = 0; m < M; ++m) {
      STREAMS[(ulong(tg * B) * M + m) * H + d] = f0_b;
    }
  }
  l_raw = simd_sum(l_raw);
  l_fused = simd_sum(l_fused);
  if (lane == 0u) {
    ss_raw[sg] = l_raw;
    ss_fused[sg] = l_fused;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tr = (tid < 8u) ? ss_raw[tid] : 0.0f;
  float tf = (tid < 8u) ? ss_fused[tid] : 0.0f;
  tr = simd_sum(tr);
  tf = simd_sum(tf);
  threadgroup float rms_sh[2];
  if (tid == 0u) {
    rms_sh[0] = sqrt(max(tr / float(H), 1e-6f));
    rms_sh[1] = sqrt(max(tf / float(H), 1e-6f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float raw_rms = rms_sh[0];
  const float fused_rms = rms_sh[1];

  for (uint s = 1u; s < B; ++s) {
    const device bfloat* base_in = RAW_EMBEDS + ulong(tg * B + s) * H;
    const device bfloat* cd = CTX_DELTAS + ulong(tg * (B - 1u) + (s - 1u)) * H;
    for (uint d = tid; d < H; d += 256u) {
      float v = float(base_in[d]);
      if (a.has_slot_embed != 0u) {
        const float se = float(SLOT_EMBED[ulong(d) * (B - 1u) + (s - 1u)]);
        v = float(bfloat(fma(fused_rms, se, v)));
      }
      if (a.has_ctx_init != 0u) {
        v = float(bfloat(fma(raw_rms, float(cd[d]), v)));
      }
      const bfloat vb = bfloat(v);
      for (uint m = 0; m < M; ++m) {
        STREAMS[(ulong(tg * B + s) * M + m) * H + d] = vb;
      }
    }
  }

  if (tid < B * M) {
    const uint s = tid / M;
    const uint m = tid % M;
    PRES[(tg * B + s) * M + m] = (m == 0u) ? 1.0f : 0.0f;
  }
}

// Stage A of 2-stage entry fusion: exact scalar lane reduction matching entry_fuse_expand 0-ULP.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_entry_slot0_rms(
    const device bfloat* RAW_EMBEDS [[buffer(0)]],
    const device bfloat* MTP_PROJ [[buffer(1)]],
    const device float* MTP_GATE [[buffer(2)]],
    const device uint* ANC_POS [[buffer(3)]],
    device bfloat* STREAMS [[buffer(4)]],
    device float* PRES [[buffer(5)]],
    device float* ENTRY_RMS [[buffer(6)]],
    constant TfDs2EntryArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint H = a.hidden;
  const uint B = a.block_size;
  const uint M = a.hc_mult;
  const bool valid = ANC_POS[tg] > 0u;
  const device bfloat* raw0 = RAW_EMBEDS + ulong(tg * B) * H;
  const device bfloat* mp = MTP_PROJ + ulong(tg) * H;
  device bfloat* s0_base = STREAMS + ulong(tg * B) * M * H;

  threadgroup float ss_raw[8];
  threadgroup float ss_fused[8];
  float l_raw = 0.0f, l_fused = 0.0f;

  for (uint d = tid; d < H; d += 256u) {
    const float r0 = float(raw0[d]);
    l_raw = fma(r0, r0, l_raw);
    float f0 = r0;
    if (a.has_mtp != 0u && valid) {
      const float delta = float(bfloat(float(mp[d]) * MTP_GATE[d]));
      f0 = float(bfloat(r0 + delta));
    }
    l_fused = fma(f0, f0, l_fused);
    const bfloat fb = bfloat(f0);
    for (uint m = 0u; m < M; ++m) s0_base[ulong(m) * H + d] = fb;
  }
  l_raw = simd_sum(l_raw);
  l_fused = simd_sum(l_fused);
  if (lane == 0u) {
    ss_raw[sg] = l_raw;
    ss_fused[sg] = l_fused;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tr = (tid < 8u) ? ss_raw[tid] : 0.0f;
  float tf = (tid < 8u) ? ss_fused[tid] : 0.0f;
  tr = simd_sum(tr);
  tf = simd_sum(tf);
  if (tid == 0u) {
    ENTRY_RMS[ulong(tg) * 2u] = sqrt(max(tr / float(H), 1e-6f));
    ENTRY_RMS[ulong(tg) * 2u + 1u] = sqrt(max(tf / float(H), 1e-6f));
  }
  if (tid < B * M) {
    const uint s = tid / M;
    const uint m = tid % M;
    PRES[(tg * B + s) * M + m] = (m == 0u) ? 1.0f : 0.0f;
  }
}

// Stage B of 2-stage entry fusion: elementwise 140-TG slots 1..B-1 expansion (0-ULP identical to entry_fuse_expand).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_dspine2_entry_slots_expand(
    const device bfloat* RAW_EMBEDS [[buffer(0)]],
    const device bfloat* SLOT_EMBED [[buffer(1)]],
    const device bfloat* CTX_DELTAS [[buffer(2)]],
    const device float* ENTRY_RMS [[buffer(3)]],
    device bfloat* STREAMS [[buffer(4)]],
    constant TfDs2EntryArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint B = a.block_size;
  const uint bm1 = B - 1u;
  const uint j = tg.y / bm1;
  const uint sm1 = tg.y % bm1;
  const uint s = sm1 + 1u;
  if (j >= a.asks) return;
  const uint H = a.hidden;
  const uint M = a.hc_mult;
  const float raw_rms = ENTRY_RMS[ulong(j) * 2u];
  const float fused_rms = ENTRY_RMS[ulong(j) * 2u + 1u];
  const device bfloat* base_in = RAW_EMBEDS + ulong(j * B + s) * H;
  const device bfloat* cd = CTX_DELTAS + ulong(j * bm1 + sm1) * H;
  device bfloat* dst_base = STREAMS + ulong(j * B + s) * M * H;

  const uint d0 = (tg.x * 64u + tid) * 4u;
  if (d0 >= H) return;
  if ((H & 3u) == 0u && d0 + 3u < H) {
    float4 v = float4(*reinterpret_cast<const device bfloat4*>(base_in + d0));
    if (a.has_slot_embed != 0u) {
      const float4 se = float4(
          float(SLOT_EMBED[ulong(d0) * bm1 + sm1]),
          float(SLOT_EMBED[ulong(d0 + 1u) * bm1 + sm1]),
          float(SLOT_EMBED[ulong(d0 + 2u) * bm1 + sm1]),
          float(SLOT_EMBED[ulong(d0 + 3u) * bm1 + sm1]));
      v = float4(bfloat4(fma(float4(fused_rms), se, v)));
    }
    if (a.has_ctx_init != 0u) {
      const float4 cv = float4(*reinterpret_cast<const device bfloat4*>(cd + d0));
      v = float4(bfloat4(fma(float4(raw_rms), cv, v)));
    }
    const bfloat4 vb = bfloat4(v);
    const uint H4 = H >> 2u;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst_base);
    for (uint m = 0u; m < M; ++m) dst4[ulong(m) * H4 + (d0 >> 2u)] = vb;
  } else {
    for (uint k = 0u; k < 4u && (d0 + k) < H; ++k) {
      const uint d = d0 + k;
      float v = float(base_in[d]);
      if (a.has_slot_embed != 0u) {
        const float se = float(SLOT_EMBED[ulong(d) * bm1 + sm1]);
        v = float(bfloat(fma(fused_rms, se, v)));
      }
      if (a.has_ctx_init != 0u) {
        v = float(bfloat(fma(raw_rms, float(cd[d]), v)));
      }
      const bfloat vb = bfloat(v);
      for (uint m = 0u; m < M; ++m) dst_base[ulong(m) * H + d] = vb;
    }
  }
}
