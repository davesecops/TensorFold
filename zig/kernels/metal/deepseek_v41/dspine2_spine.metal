// DeepSeek-V4.1 DSpine2-b8 Aux-Hidden Fusion, Slot-0/Ctx Entry Fusion + 4-Stream Expand,
// and Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine + mHC Lift kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_sp_silu(float x) { return x / (1.0f + precise::exp(-x)); }
inline float tf_sp_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
__attribute__((always_inline)) inline float4 tf_sp_load_f4(const device float* p) {
  if ((reinterpret_cast<ulong>(p) & 15ul) == 0ul) return *reinterpret_cast<const device float4*>(p);
  return float4(p[0], p[1], p[2], p[3]);
}

struct TfDs2AuxConcatNormArgs {
  uint rows;
  uint num_aux;
  uint hidden;
  float eps;
  ulong norm_byte_offs[9]; // [0..num_aux-1]: aux_norms, [num_aux]: l40_norm (offsets into ARENA)
};

// Batched RMSNorm for AuxHiddenFusion: replaces (num_aux * rows + 1) serial g_rmsnorm dispatches with 1 dispatch.
// Grid = (rows, num_aux + 1, 1), TG = (256, 1, 1).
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

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(src);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const float4 v = float4(src4[d4]);
      l_ss = fma(v.x, v.x, l_ss);
      l_ss = fma(v.y, v.y, l_ss);
      l_ss = fma(v.z, v.z, l_ss);
      l_ss = fma(v.w, v.w, l_ss);
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const float v = float(src[d]);
      l_ss = fma(v, v, l_ss);
    }
  }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float inv_sh[1];
  if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_sh[0];

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(src);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      dst4[d4] = bfloat4(tf_sp_load_f4(wt + (d4 << 2u)) * (float4(src4[d4]) * inv));
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      dst[d] = bfloat(wt[d] * (float(src[d]) * inv));
    }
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

// Build [enorm(E[x_a]); valid * hnorm(h_prev)] [rows, 2*H] bf16 for mtp_fusion or ctx_slot_init.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_concat_eh_norm(
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [rows * B, H]
    const device bfloat* PREV_H [[buffer(1)]],     // [rows, H]
    const device float* ENORM [[buffer(2)]],       // [H]
    const device float* HNORM [[buffer(3)]],       // [H]
    const device uint* ANC_POS [[buffer(4)]],      // [rows]
    device bfloat* OUT_EH [[buffer(5)]],           // [rows, 2*H]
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
  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* e4 = reinterpret_cast<const device bfloat4*>(e_row);
    const device bfloat4* h4 = reinterpret_cast<const device bfloat4*>(h_row);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const float4 ev = float4(e4[d4]);
      const float4 hv = float4(h4[d4]);
      le = fma(ev.x, ev.x, fma(ev.y, ev.y, fma(ev.z, ev.z, fma(ev.w, ev.w, le))));
      lh = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, lh))));
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const float ev = float(e_row[d]);
      const float hv = float(h_row[d]);
      le = fma(ev, ev, le);
      lh = fma(hv, hv, lh);
    }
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

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* e4 = reinterpret_cast<const device bfloat4*>(e_row);
    const device bfloat4* h4 = reinterpret_cast<const device bfloat4*>(h_row);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const uint d = d4 << 2u;
      dst4[d4] = bfloat4(tf_sp_load_f4(ENORM + d) * (float4(e4[d4]) * inv_e));
      dst4[H4 + d4] = valid ? bfloat4(tf_sp_load_f4(HNORM + d) * (float4(h4[d4]) * inv_h)) : z4;
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      dst[d] = bfloat(ENORM[d] * (float(e_row[d]) * inv_e));
      dst[H + d] = valid ? bfloat(HNORM[d] * (float(h_row[d]) * inv_h)) : bfloat(0.0f);
    }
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
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [asks * B, H]
    const device bfloat* MTP_PROJ [[buffer(1)]],   // [asks, H]
    const device float* MTP_GATE [[buffer(2)]],    // [H]
    const device bfloat* SLOT_EMBED [[buffer(3)]], // [H, B - 1]
    const device bfloat* CTX_DELTAS [[buffer(4)]], // [asks, B - 1, H]
    const device uint* ANC_POS [[buffer(5)]],      // [asks]
    device bfloat* STREAMS [[buffer(6)]],          // [asks * B, 4, H]
    device float* PRES [[buffer(7)]],              // [asks * B, 4]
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

  // Step 1: compute slot0_fused, accumulate raw_rms and fused_rms, write slot 0 across M streams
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

  // Step 2: write slots 1..B-1 with fused_rms * slot_embed + raw_rms * ctx_deltas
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

  // Step 3: initialize one-hot pre_mix [1, 0, 0, 0] for all B slots
  if (tid < B * M) {
    const uint s = tid / M;
    const uint m = tid % M;
    PRES[(tg * B + s) * M + m] = (m == 0u) ? 1.0f : 0.0f;
  }
}

// Fast 2-stage parallel entry fusion + 4-stream expansion (140 TGs across all 80 M3 Ultra cores):
// Stage A (`entry_slot0_rms`): 1 TG/ask computes slot-0 MTP fusion, raw_rms, fused_rms, and PRES.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_entry_slot0_rms(
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [asks * B, H]
    const device bfloat* MTP_PROJ [[buffer(1)]],   // [asks, H]
    const device float* MTP_GATE [[buffer(2)]],    // [H]
    const device uint* ANC_POS [[buffer(3)]],      // [asks]
    device bfloat* STREAMS [[buffer(4)]],          // [asks * B, 4, H]
    device float* PRES [[buffer(5)]],              // [asks * B, 4]
    device float* ENTRY_RMS [[buffer(6)]],         // [asks, 2]: {raw_rms, fused_rms}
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

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* r4 = reinterpret_cast<const device bfloat4*>(raw0);
    const device bfloat4* mp4 = reinterpret_cast<const device bfloat4*>(mp);
    device bfloat4* st4 = reinterpret_cast<device bfloat4*>(s0_base);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const float4 rv = float4(r4[d4]);
      l_raw = fma(rv.x, rv.x, fma(rv.y, rv.y, fma(rv.z, rv.z, fma(rv.w, rv.w, l_raw))));
      float4 fv = rv;
      if (a.has_mtp != 0u && valid) {
        const float4 delta = float4(bfloat4(float4(mp4[d4]) * tf_sp_load_f4(MTP_GATE + (d4 << 2u))));
        fv = float4(bfloat4(rv + delta));
      }
      l_fused = fma(fv.x, fv.x, fma(fv.y, fv.y, fma(fv.z, fv.z, fma(fv.w, fv.w, l_fused))));
      const bfloat4 fb = bfloat4(fv);
      for (uint m = 0u; m < M; ++m) st4[ulong(m) * H4 + d4] = fb;
    }
  } else {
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

// Stage B (`entry_slots_expand`): Grid = ((H/4 + 63)/64, asks * (B - 1), 1), TG = (64, 1, 1) -> 140 TGs!
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_dspine2_entry_slots_expand(
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [asks * B, H]
    const device bfloat* SLOT_EMBED [[buffer(1)]], // [H, B - 1]
    const device bfloat* CTX_DELTAS [[buffer(2)]], // [asks, B - 1, H]
    const device float* ENTRY_RMS [[buffer(3)]],   // [asks, 2]
    device bfloat* STREAMS [[buffer(4)]],          // [asks * B, 4, H]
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

struct TfDs2Top16Args {
  uint asks;
  uint block_size; // B (8)
  uint hidden;     // H (5120)
  uint core_k;     // 8192
  uint top_m;      // 16
  uint vocab;      // 129280
  float beta;      // 0.5 + 11.5 * sigmoid(raw_inv_temp[hop])
  uint pad;
};

// Exact Top-16 over Core-8192 logits + sharp softmax soft-token expectation from emb_core + slot 0 E[x_a].
// Dispatched with grid.x = asks * block_size: slot 0 copies E[anchor], slots 1..B-1 run Top-16 soft-emb.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_soft_emb(
    const device bfloat* LOGITS_CORE [[buffer(0)]], // [asks * (B - 1), core_k]
    const device bfloat* EMB_CORE [[buffer(1)]],    // [core_k, H]
    const device bfloat* FULL_EMBED [[buffer(2)]],  // [vocab, H]
    const device uint* ANCHOR_IDS [[buffer(3)]],    // [asks]
    device bfloat* E_IN [[buffer(4)]],              // [asks * B, H]
    constant TfDs2Top16Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint B = a.block_size;
  const uint H = a.hidden;
  const uint j = tg / B;
  const uint s = tg % B;
  if (j >= a.asks) return;
  device bfloat* dst = E_IN + ulong(tg) * H;

  // Slot 0: exact frozen anchor embedding E[x_a]
  if (s == 0u) {
    const uint aid = min(ANCHOR_IDS[j], a.vocab - 1u);
    const device bfloat* src = FULL_EMBED + ulong(aid) * H;
    for (uint d = tid; d < H; d += 256u) dst[d] = src[d];
    return;
  }

  // Slots 1..B-1: sender index is (s - 1)
  const uint snd_row = j * (B - 1u) + (s - 1u);
  const device bfloat* row = LOGITS_CORE + ulong(snd_row) * a.core_k;
  const uint top_m = min(a.top_m, 16u);

  // Per-thread local top-16 insertion (each thread scans core_k / 256 = 32 entries)
  float lval[16];
  uint lidx[16];
  for (uint m = 0; m < 16u; ++m) {
    lval[m] = -INFINITY;
    lidx[m] = 0xFFFFFFFFu;
  }
  for (uint col = tid; col < a.core_k; col += 256u) {
    const float v = float(row[col]);
    if (v > lval[top_m - 1u] || (v == lval[top_m - 1u] && col < lidx[top_m - 1u])) {
      uint pos = top_m - 1u;
      while (pos > 0u && (v > lval[pos - 1u] || (v == lval[pos - 1u] && col < lidx[pos - 1u]))) {
        lval[pos] = lval[pos - 1u];
        lidx[pos] = lidx[pos - 1u];
        pos -= 1u;
      }
      lval[pos] = v;
      lidx[pos] = col;
    }
  }

  // Store best candidate per thread iteratively across top_m rounds (16 rounds x 256-thread max reduction!)
  // Guaranteed 100% exact global Top-16 with deterministic lowest-index tie-breaking in ~2 us!
  threadgroup float red_v[256];
  threadgroup uint red_i[256];
  threadgroup float g_vals[16];
  threadgroup uint g_idxs[16];
  uint cursor = 0u;

  for (uint k = 0; k < top_m; ++k) {
    red_v[tid] = (cursor < top_m) ? lval[cursor] : -INFINITY;
    red_i[tid] = (cursor < top_m) ? lidx[cursor] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
      if (tid < stride) {
        const float rv = red_v[tid + stride];
        const uint ri = red_i[tid + stride];
        const float lv = red_v[tid];
        const uint li = red_i[tid];
        if (rv > lv || (rv == lv && ri < li)) {
          red_v[tid] = rv;
          red_i[tid] = ri;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint win_idx = red_i[0];
    if (tid == 0u) {
      g_vals[k] = red_v[0];
      g_idxs[k] = win_idx;
    }
    if (cursor < top_m && lidx[cursor] == win_idx) cursor += 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Sharp softmax over Top-16 -> BF16 probabilities (matching runtime.py:630)
  threadgroup float p_top[16];
  if (tid == 0u) {
    float max_b = -INFINITY;
    for (uint k = 0; k < top_m; ++k) max_b = max(max_b, g_vals[k] * a.beta);
    float sum_e = 0.0f;
    for (uint k = 0; k < top_m; ++k) {
      const float e = precise::exp(g_vals[k] * a.beta - max_b);
      p_top[k] = e;
      sum_e += e;
    }
    const float inv = 1.0f / sum_e;
    for (uint k = 0; k < top_m; ++k) {
      p_top[k] = float(bfloat(p_top[k] * inv));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Weighted gather from EMB_CORE -> E_IN
  for (uint d = tid; d < H; d += 256u) {
    float acc = 0.0f;
    for (uint k = 0; k < top_m; ++k) {
      acc = fma(p_top[k], float(EMB_CORE[ulong(g_idxs[k]) * H + d]), acc);
    }
    dst[d] = bfloat(acc);
  }
}

inline bool tf_sp_bf16_isnan(ushort bits) { return (bits & 0x7FFFu) > 0x7F80u; }

// Canonical order-preserving BF16 -> uint16 sortable key (-0.0 canonicalized to +0.0 so -0.0 == +0.0 ties by col).
inline ushort tf_sp_bf16_key(ushort bits) {
  const ushort b = (bits == 0x8000u) ? ushort(0u) : bits;
  return ((b & 0x8000u) != 0u) ? ushort(~b) : ushort(b ^ 0x8000u);
}

// Two-pass 16-bit BF16 radix Top-16 + sharp softmax over Core-8192:
// exact lowest-column tie-breaking, -0.0 == +0.0 canonicalization, NaN exclusion, zero stack allocas.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_select(
    const device bfloat* LOGITS_CORE [[buffer(0)]], // [asks * (B - 1), core_k]
    device uint* OUT_IDX [[buffer(1)]],             // [asks * (B - 1), 16]
    device float* OUT_PROB [[buffer(2)]],           // [asks * (B - 1), 16]
    constant TfDs2Top16Args& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_snd = a.asks * (a.block_size - 1u);
  const uint top_m = min(a.top_m, 16u);
  if (tg >= total_snd || top_m == 0u) return;
  const device ushort* row = reinterpret_cast<const device ushort*>(LOGITS_CORE + ulong(tg) * a.core_k);
  const uint K = a.core_k;

  threadgroup atomic_uint hist[256];
  threadgroup uint sg_cnt[8];
  threadgroup uint g_idxs[16];
  threadgroup float g_vals[16];
  threadgroup ushort g_keys[16];
  threadgroup float ex_sh[16];
  threadgroup atomic_uint gt_cnt;
  threadgroup uint sh_meta[5]; // [0]: total_valid, [1]: hi_thresh, [2]: rem_hi, [3]: thresh16, [4]: rem_eq

  // Pass 1: 8-bit top-byte histogram of non-NaN sortable BF16 keys
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint l_valid = 0u;
  if ((K & 3u) == 0u) {
    const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
    const uint K4 = K >> 2u;
    for (uint c4 = tid; c4 < K4; c4 += 256u) {
      const ushort4 v = row4[c4];
      if (!tf_sp_bf16_isnan(v.x)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.x) >> 8u], 1u, memory_order_relaxed);
      }
      if (!tf_sp_bf16_isnan(v.y)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.y) >> 8u], 1u, memory_order_relaxed);
      }
      if (!tf_sp_bf16_isnan(v.z)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.z) >> 8u], 1u, memory_order_relaxed);
      }
      if (!tf_sp_bf16_isnan(v.w)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.w) >> 8u], 1u, memory_order_relaxed);
      }
    }
  } else {
    for (uint col = tid; col < K; col += 256u) {
      const ushort b = row[col];
      if (!tf_sp_bf16_isnan(b)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(b) >> 8u], 1u, memory_order_relaxed);
      }
    }
  }
  l_valid = simd_sum(l_valid);
  if (lane == 0u) sg_cnt[sg] = l_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint tot = 0u;
    for (uint s = 0u; s < 8u; ++s) tot += sg_cnt[s];
    sh_meta[0] = tot;
    uint need = min(top_m, tot);
    uint chosen = 0u;
    if (need > 0u) {
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (cnt >= need) {
          chosen = uint(b);
          break;
        }
        need -= cnt;
      }
    }
    sh_meta[1] = chosen;
    sh_meta[2] = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_valid = sh_meta[0];
  const uint want_valid = min(top_m, total_valid);
  const uint hi_thresh = sh_meta[1];

  if (want_valid > 0u) {
    // Pass 2: 8-bit low-byte histogram among entries matching hi_thresh
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 3u) == 0u) {
      const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
      const uint K4 = K >> 2u;
      for (uint c4 = tid; c4 < K4; c4 += 256u) {
        const ushort4 v = row4[c4];
        if (!tf_sp_bf16_isnan(v.x)) {
          const ushort k = tf_sp_bf16_key(v.x);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
        if (!tf_sp_bf16_isnan(v.y)) {
          const ushort k = tf_sp_bf16_key(v.y);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
        if (!tf_sp_bf16_isnan(v.z)) {
          const ushort k = tf_sp_bf16_key(v.z);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
        if (!tf_sp_bf16_isnan(v.w)) {
          const ushort k = tf_sp_bf16_key(v.w);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
      }
    } else {
      for (uint col = tid; col < K; col += 256u) {
        const ushort b = row[col];
        if (!tf_sp_bf16_isnan(b)) {
          const ushort k = tf_sp_bf16_key(b);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint need = sh_meta[2];
      uint chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (cnt >= need) {
          chosen = uint(b);
          break;
        }
        need -= cnt;
      }
      sh_meta[3] = (hi_thresh << 8u) | chosen;
      sh_meta[4] = need;
      atomic_store_explicit(&gt_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort thresh16 = ushort(sh_meta[3]);
    const uint rem_eq = sh_meta[4];

    // Pass 3a: collect all entries strictly > thresh16 (guaranteed < want_valid <= 16)
    if ((K & 3u) == 0u) {
      const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
      const uint K4 = K >> 2u;
      for (uint c4 = tid; c4 < K4; c4 += 256u) {
        const ushort4 v = row4[c4];
        const uint base = c4 << 2u;
        if (!tf_sp_bf16_isnan(v.x)) {
          const ushort k = tf_sp_bf16_key(v.x);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) {
              g_idxs[p] = base;
              g_keys[p] = k;
              g_vals[p] = float(as_type<bfloat>(v.x));
            }
          }
        }
        if (!tf_sp_bf16_isnan(v.y)) {
          const ushort k = tf_sp_bf16_key(v.y);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) {
              g_idxs[p] = base + 1u;
              g_keys[p] = k;
              g_vals[p] = float(as_type<bfloat>(v.y));
            }
          }
        }
        if (!tf_sp_bf16_isnan(v.z)) {
          const ushort k = tf_sp_bf16_key(v.z);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) {
              g_idxs[p] = base + 2u;
              g_keys[p] = k;
              g_vals[p] = float(as_type<bfloat>(v.z));
            }
          }
        }
        if (!tf_sp_bf16_isnan(v.w)) {
          const ushort k = tf_sp_bf16_key(v.w);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) {
              g_idxs[p] = base + 3u;
              g_keys[p] = k;
              g_vals[p] = float(as_type<bfloat>(v.w));
            }
          }
        }
      }
    } else {
      for (uint col = tid; col < K; col += 256u) {
        const ushort b = row[col];
        if (!tf_sp_bf16_isnan(b)) {
          const ushort k = tf_sp_bf16_key(b);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) {
              g_idxs[p] = col;
              g_keys[p] = k;
              g_vals[p] = float(as_type<bfloat>(b));
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3b: collect exact `rem_eq` lowest-column entries == thresh16 (deterministic lowest-index tie-breaking)
    const uint n_gt = atomic_load_explicit(&gt_cnt, memory_order_relaxed);
    uint eq_found = 0u;
    for (uint base = 0u; base < K && eq_found < rem_eq; base += 256u) {
      const uint col = base + tid;
      uint is_eq = 0u;
      ushort b = 0u;
      if (col < K) {
        b = row[col];
        if (!tf_sp_bf16_isnan(b) && tf_sp_bf16_key(b) == thresh16) is_eq = 1u;
      }
      const uint in_sg = simd_prefix_exclusive_sum(is_eq);
      const uint sg_tot = simd_sum(is_eq);
      if (lane == 0u) sg_cnt[sg] = sg_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint sg_off = 0u;
      for (uint s = 0u; s < sg; ++s) sg_off += sg_cnt[s];
      uint chunk_tot = 0u;
      for (uint s = 0u; s < 8u; ++s) chunk_tot += sg_cnt[s];
      if (is_eq != 0u) {
        const uint rank = eq_found + sg_off + in_sg;
        if (rank < rem_eq && (n_gt + rank) < want_valid) {
          g_idxs[n_gt + rank] = col;
          g_keys[n_gt + rank] = thresh16;
          g_vals[n_gt + rank] = float(as_type<bfloat>(b));
        }
      }
      eq_found += chunk_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Sort the <= 16 entries in threadgroup memory (descending key, ascending col) and compute sharp softmax.
  if (tid == 0u) {
    for (uint k = want_valid; k < top_m; ++k) {
      g_idxs[k] = 0xFFFFFFFFu;
      g_keys[k] = 0u;
      g_vals[k] = -INFINITY;
    }
    for (uint i = 1u; i < want_valid; ++i) {
      const ushort kv = g_keys[i];
      const uint iv = g_idxs[i];
      const float vv = g_vals[i];
      uint pos = i;
      while (pos > 0u && (kv > g_keys[pos - 1u] || (kv == g_keys[pos - 1u] && iv < g_idxs[pos - 1u]))) {
        g_keys[pos] = g_keys[pos - 1u];
        g_idxs[pos] = g_idxs[pos - 1u];
        g_vals[pos] = g_vals[pos - 1u];
        pos -= 1u;
      }
      g_keys[pos] = kv;
      g_idxs[pos] = iv;
      g_vals[pos] = vv;
    }
    device uint* oi = OUT_IDX + ulong(tg) * 16u;
    device float* op = OUT_PROB + ulong(tg) * 16u;
    if (want_valid == 0u) {
      for (uint k = 0u; k < top_m; ++k) {
        oi[k] = 0xFFFFFFFFu;
        op[k] = 0.0f;
      }
    } else {
      float max_b = -INFINITY;
      for (uint k = 0u; k < want_valid; ++k) max_b = max(max_b, g_vals[k] * a.beta);
      float sum_e = 0.0f;
      for (uint k = 0u; k < want_valid; ++k) {
        ex_sh[k] = precise::exp(g_vals[k] * a.beta - max_b);
        sum_e += ex_sh[k];
      }
      const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
      for (uint k = 0u; k < top_m; ++k) {
        oi[k] = g_idxs[k];
        op[k] = (k < want_valid) ? float(bfloat(ex_sh[k] * inv)) : 0.0f;
      }
    }
  }
}

// Grid = ((H + 255) / 256, asks * B), TG = (256, 1, 1) -> 160 TGs across all M3 Ultra GPU cores!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_gather(
    const device uint* TOP_IDX [[buffer(0)]],       // [asks * (B - 1), 16]
    const device float* TOP_PROB [[buffer(1)]],     // [asks * (B - 1), 16]
    const device bfloat* EMB_CORE [[buffer(2)]],    // [core_k, H]
    const device bfloat* FULL_EMBED [[buffer(3)]],  // [vocab, H]
    const device uint* ANCHOR_IDS [[buffer(4)]],    // [asks]
    device bfloat* E_IN [[buffer(5)]],              // [asks * B, H]
    constant TfDs2Top16Args& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint row = tg.y;
  const uint B = a.block_size;
  const uint H = a.hidden;
  const uint j = row / B;
  const uint s = row % B;
  if (j >= a.asks) return;
  if (s == 0u) {
    if (d < H) {
      const uint aid = min(ANCHOR_IDS[j], a.vocab - 1u);
      E_IN[ulong(row) * H + d] = FULL_EMBED[ulong(aid) * H + d];
    }
    return;
  }
  const uint snd_row = j * (B - 1u) + (s - 1u);
  const uint top_m = min(a.top_m, 16u);
  threadgroup uint s_idx[16];
  threadgroup float s_prob[16];
  if (tid < top_m) {
    s_idx[tid] = TOP_IDX[ulong(snd_row) * 16u + tid];
    s_prob[tid] = TOP_PROB[ulong(snd_row) * 16u + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d >= H) return;
  float acc = 0.0f;
  for (uint k = 0; k < top_m; ++k) {
    if (s_idx[k] < a.core_k) {
      acc = fma(s_prob[k], float(EMB_CORE[ulong(s_idx[k]) * H + d]), acc);
    }
  }
  E_IN[ulong(row) * H + d] = bfloat(acc);
}

struct TfDs2SpineAttnArgs {
  uint asks;
  uint block_size; // B (8)
  uint spine_dim;  // 512
  uint num_heads;  // 8
  uint hop;        // 0 or 1
  float inv_sqrt_hd;
};

// 8-head causal ALiBi prefix attention over B slots + hop-1 gated recurrence (sigmoid(rec_gate_biases) * u_prev + msg).
// Dispatched with grid = (num_heads, asks), TG = (head_dim, 1, 1) (64 threads -> 2 simdgroups, SIMD-reduced).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dspine2_spine_alibi_attn(
    const device bfloat* Q [[buffer(0)]],       // [asks * B, S]
    const device bfloat* K [[buffer(1)]],       // [asks * B, S]
    const device bfloat* V [[buffer(2)]],       // [asks * B, S]
    const device float* SLOPES [[buffer(3)]],   // [num_heads]
    const device float* REC_BIAS [[buffer(4)]], // [S]
    const device float* U_PREV [[buffer(5)]],   // [asks * B, S] (read when hop >= 1)
    device float* U_NEXT_F32 [[buffer(6)]],     // [asks * B, S]
    device bfloat* U_NEXT_BF16 [[buffer(7)]],   // [asks * B, S]
    constant TfDs2SpineAttnArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint hh = tg.x;
  const uint j = tg.y;
  const uint HD = a.spine_dim / a.num_heads;
  if (hh >= a.num_heads || j >= a.asks || tid >= HD) return;

  const uint B = a.block_size;
  const uint S = a.spine_dim;
  const uint col = hh * HD + tid;
  const float slope = SLOPES[hh];
  const uint nsg = (HD + 31u) >> 5u;

  // Load Q, K and V for all B slots for this head's dim `tid` into registers (B <= 16)
  float q_reg[16], k_reg[16], v_reg[16];
  for (uint s = 0; s < B; ++s) {
    const ulong off = ulong(j * B + s) * S + col;
    q_reg[s] = float(Q[off]);
    k_reg[s] = float(K[off]);
    v_reg[s] = float(V[off]);
  }

  threadgroup float sg_red[4];
  const float rg = (a.hop >= 1u) ? tf_sp_sigmoid(REC_BIAS[col]) : 0.0f;

  for (uint qi = 0; qi < B; ++qi) {
    float sc[16];
    float max_sc = -INFINITY;
    for (uint ki = 0; ki <= qi; ++ki) {
      float dot = simd_sum(q_reg[qi] * k_reg[ki]);
      if (nsg > 1u) {
        if (lane == 0u) sg_red[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dot = 0.0f;
        for (uint u = 0u; u < nsg; ++u) dot += sg_red[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const float val = dot * a.inv_sqrt_hd - slope * float(qi - ki);
      sc[ki] = val;
      max_sc = max(max_sc, val);
    }
    float sum_e = 0.0f;
    for (uint ki = 0; ki <= qi; ++ki) {
      sc[ki] = precise::exp(sc[ki] - max_sc);
      sum_e += sc[ki];
    }
    const float inv_e = 1.0f / sum_e;
    float msg = 0.0f;
    for (uint ki = 0; ki <= qi; ++ki) {
      msg = fma(sc[ki] * inv_e, v_reg[ki], msg);
    }
    const ulong out_off = ulong(j * B + qi) * S + col;
    const float u_val = (a.hop >= 1u) ? fma(rg, U_PREV[out_off], msg) : msg;
    U_NEXT_F32[out_off] = u_val;
    U_NEXT_BF16[out_off] = bfloat(u_val);
  }
}

struct TfDs2SpineLiftArgs {
  uint rows;
  uint block_size;
  uint hidden;
  uint hc_mult;
  uint protect_slot0;
  float write_scale;
};

// RMS-scaled Spine residual writeback lifted into 4-stream mHC:
// delta = bf16(rms_h * write_scale * write_out), streams[r, m, d] += delta / max(sum(pre_mix[r]), 1e-6).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_spine_write_lift(
    const device bfloat* H_PRE [[buffer(0)]],     // [rows, H]
    const device bfloat* WRITE_OUT [[buffer(1)]], // [rows, H]
    const device float* PRE_MIX [[buffer(2)]],    // [rows, hc_mult]
    device bfloat* STREAMS [[buffer(3)]],         // [rows, hc_mult, H] (updated in place)
    constant TfDs2SpineLiftArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  if (a.protect_slot0 != 0u && (tg % a.block_size) == 0u) return;

  const uint H = a.hidden;
  const uint M = a.hc_mult;
  const device bfloat* hp = H_PRE + ulong(tg) * H;
  const device bfloat* wo = WRITE_OUT + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* hp4 = reinterpret_cast<const device bfloat4*>(hp);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const float4 v = float4(hp4[d4]);
      l_ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, l_ss))));
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const float v = float(hp[d]);
      l_ss = fma(v, v, l_ss);
    }
  }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float sh[2];
  if (tid == 0u) {
    sh[0] = sqrt(max(t_ss / float(H), 1e-6f));
    float psum = 0.0f;
    for (uint m = 0; m < M; ++m) psum += PRE_MIX[tg * M + m];
    sh[1] = 1.0f / max(psum, 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rms_h = sh[0];
  const float inv_denom = sh[1];

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* wo4 = reinterpret_cast<const device bfloat4*>(wo);
    device bfloat4* st4 = reinterpret_cast<device bfloat4*>(STREAMS + ulong(tg) * M * H);
    const float sc = rms_h * a.write_scale;
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const float4 delta_bf16 = float4(bfloat4(sc * float4(wo4[d4])));
      const float4 lift = delta_bf16 * inv_denom;
      for (uint m = 0u; m < M; ++m) {
        const ulong idx4 = ulong(m) * H4 + d4;
        st4[idx4] = bfloat4(float4(st4[idx4]) + lift);
      }
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const float delta_bf16 = float(bfloat(rms_h * a.write_scale * float(wo[d])));
      const float lift = delta_bf16 * inv_denom;
      for (uint m = 0; m < M; ++m) {
        const ulong idx = (ulong(tg) * M + m) * H + d;
        STREAMS[idx] = bfloat(float(STREAMS[idx]) + lift);
      }
    }
  }
}

struct TfDs2PostPreNormArgs {
  uint rows;
  uint norm_rows; // B - 1 for Spine hop (or B for full norm)
  uint hidden;
  float eps;
};

// Fused Post-Attention hc_post + hc_pre + read_norm (0-ULP match to hc.metal O4/O5 + rmsnorm):
// eliminates 2 barriers + 2 dispatches per Spine hop and caches h_pre in registers for norm!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_post_pre_norm(
    const device bfloat* AOUT [[buffer(0)]],      // [rows, H]
    const device bfloat* RES [[buffer(1)]],       // [rows, 4, H]
    const device float* POST [[buffer(2)]],       // [rows, 4]
    const device float* COMB [[buffer(3)]],       // [rows, 16]
    const device float* PRE [[buffer(4)]],        // [rows, 4]
    const device float* READ_NORM [[buffer(5)]],  // [H]
    device bfloat* X1_OUT [[buffer(6)]],          // [rows, 4, H]
    device bfloat* H_PRE [[buffer(7)]],           // [rows, H]
    device bfloat* SP_HN [[buffer(8)]],           // [norm_rows, H]
    constant TfDs2PostPreNormArgs& a [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint H = a.hidden;
  const device float* p = POST + tg * 4u;
  const device float* c = COMB + tg * 16u;
  const device float* pr = PRE + tg * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  const float w0 = pr[0], w1 = pr[1], w2 = pr[2], w3 = pr[3];
  const float c00 = c[0], c01 = c[1], c02 = c[2], c03 = c[3];
  const float c10 = c[4], c11 = c[5], c12 = c[6], c13 = c[7];
  const float c20 = c[8], c21 = c[9], c22 = c[10], c23 = c[11];
  const float c30 = c[12], c31 = c[13], c32 = c[14], c33 = c[15];

  const device bfloat* a_row = AOUT + ulong(tg) * H;
  const device bfloat* r_row = RES + ulong(tg) * 4u * H;
  device bfloat* x1_row = X1_OUT + ulong(tg) * 4u * H;
  device bfloat* hp_row = H_PRE + ulong(tg) * H;
  const bool do_norm = (tg < a.norm_rows);

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(a_row);
    const device bfloat4* r4 = reinterpret_cast<const device bfloat4*>(r_row);
    device bfloat4* x14 = reinterpret_cast<device bfloat4*>(x1_row);
    device bfloat4* hp4 = reinterpret_cast<device bfloat4*>(hp_row);
    bfloat4 loc0, loc1, loc2, loc3, loc4;
    const bool reg_ok = (H4 <= 5u * 256u);
    uint iter = 0u;
    for (uint d4 = tid; d4 < H4; d4 += 256u, ++iter) {
      const float4 bv = float4(a4[d4]);
      const float4 r0 = float4(r4[d4]);
      const float4 r1 = float4(r4[H4 + d4]);
      const float4 r2 = float4(r4[2u * H4 + d4]);
      const float4 r3 = float4(r4[3u * H4 + d4]);
      // Exact hc.metal O5 order: comb[0][k]*r0 + comb[1][k]*r1 + comb[2][k]*r2 + comb[3][k]*r3, then + post[k]*b
      const bfloat4 y0 = bfloat4(p0 * bv + (((c00 * r0 + c10 * r1) + c20 * r2) + c30 * r3));
      const bfloat4 y1 = bfloat4(p1 * bv + (((c01 * r0 + c11 * r1) + c21 * r2) + c31 * r3));
      const bfloat4 y2 = bfloat4(p2 * bv + (((c02 * r0 + c12 * r1) + c22 * r2) + c32 * r3));
      const bfloat4 y3 = bfloat4(p3 * bv + (((c03 * r0 + c13 * r1) + c23 * r2) + c33 * r3));
      x14[d4] = y0;
      x14[H4 + d4] = y1;
      x14[2u * H4 + d4] = y2;
      x14[3u * H4 + d4] = y3;
      // Exact hc.metal O4 order: ((w0*y0 + w1*y1) + w2*y2) + w3*y3
      const float4 hpf = ((w0 * float4(y0) + w1 * float4(y1)) + w2 * float4(y2)) + w3 * float4(y3);
      const bfloat4 hpb = bfloat4(hpf);
      hp4[d4] = hpb;
      if (do_norm) {
        const float4 hv = float4(hpb);
        l_ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, l_ss))));
        if (reg_ok) {
          if (iter == 0u) loc0 = hpb;
          else if (iter == 1u) loc1 = hpb;
          else if (iter == 2u) loc2 = hpb;
          else if (iter == 3u) loc3 = hpb;
          else loc4 = hpb;
        }
      }
    }
    if (!do_norm) return;
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float inv_sh[1];
    if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_sh[0];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(SP_HN + ulong(tg) * H);
    if (reg_ok) {
      uint it = 0u;
      for (uint d4 = tid; d4 < H4; d4 += 256u, ++it) {
        const bfloat4 hpb = (it == 0u) ? loc0 : (it == 1u ? loc1 : (it == 2u ? loc2 : (it == 3u ? loc3 : loc4)));
        out4[d4] = bfloat4(tf_sp_load_f4(READ_NORM + (d4 << 2u)) * (float4(hpb) * inv));
      }
    } else {
      for (uint d4 = tid; d4 < H4; d4 += 256u) {
        out4[d4] = bfloat4(tf_sp_load_f4(READ_NORM + (d4 << 2u)) * (float4(hp4[d4]) * inv));
      }
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const float bv = float(a_row[d]);
      const float r0 = float(r_row[d]), r1 = float(r_row[H + d]), r2 = float(r_row[2u * H + d]), r3 = float(r_row[3u * H + d]);
      const bfloat y0 = bfloat(p0 * bv + (((c00 * r0 + c10 * r1) + c20 * r2) + c30 * r3));
      const bfloat y1 = bfloat(p1 * bv + (((c01 * r0 + c11 * r1) + c21 * r2) + c31 * r3));
      const bfloat y2 = bfloat(p2 * bv + (((c02 * r0 + c12 * r1) + c22 * r2) + c32 * r3));
      const bfloat y3 = bfloat(p3 * bv + (((c03 * r0 + c13 * r1) + c23 * r2) + c33 * r3));
      x1_row[d] = y0;
      x1_row[H + d] = y1;
      x1_row[2u * H + d] = y2;
      x1_row[3u * H + d] = y3;
      const bfloat hpb = bfloat(((w0 * float(y0) + w1 * float(y1)) + w2 * float(y2)) + w3 * float(y3));
      hp_row[d] = hpb;
      if (do_norm) {
        const float hv = float(hpb);
        l_ss = fma(hv, hv, l_ss);
      }
    }
    if (!do_norm) return;
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float inv_sh[1];
    if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_sh[0];
    device bfloat* out = SP_HN + ulong(tg) * H;
    for (uint d = tid; d < H; d += 256u) {
      out[d] = bfloat(READ_NORM[d] * (float(hp_row[d]) * inv));
    }
  }
}

struct TfDs2HcPreNormArgs {
  uint rows;
  uint hidden;
  float eps;
  uint pad;
};

// Fused Stage-2 Exit hc_pre + RMSNorm (eliminates 1 barrier + hf device re-read!).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_hcpre_rmsnorm(
    const device bfloat* STREAMS [[buffer(0)]], // [rows, 4, H]
    const device float* PRE [[buffer(1)]],      // [rows, 4]
    const device float* NORM [[buffer(2)]],     // [H]
    device bfloat* HF [[buffer(3)]],            // [rows, H]
    device bfloat* HFN [[buffer(4)]],           // [rows, H]
    constant TfDs2HcPreNormArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint H = a.hidden;
  const device float* pr = PRE + tg * 4u;
  const float w0 = pr[0], w1 = pr[1], w2 = pr[2], w3 = pr[3];
  const device bfloat* x_row = STREAMS + ulong(tg) * 4u * H;
  device bfloat* hf_row = HF + ulong(tg) * H;
  device bfloat* hfn_row = HFN + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;

  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x_row);
    device bfloat4* hf4 = reinterpret_cast<device bfloat4*>(hf_row);
    device bfloat4* hfn4 = reinterpret_cast<device bfloat4*>(hfn_row);
    bfloat4 loc0, loc1, loc2, loc3, loc4;
    const bool reg_ok = (H4 <= 5u * 256u);
    uint iter = 0u;
    for (uint d4 = tid; d4 < H4; d4 += 256u, ++iter) {
      const float4 hpf = ((w0 * float4(x4[d4]) + w1 * float4(x4[H4 + d4])) + w2 * float4(x4[2u * H4 + d4])) +
                         w3 * float4(x4[3u * H4 + d4]);
      const bfloat4 hpb = bfloat4(hpf);
      hf4[d4] = hpb;
      const float4 hv = float4(hpb);
      l_ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, l_ss))));
      if (reg_ok) {
        if (iter == 0u) loc0 = hpb;
        else if (iter == 1u) loc1 = hpb;
        else if (iter == 2u) loc2 = hpb;
        else if (iter == 3u) loc3 = hpb;
        else loc4 = hpb;
      }
    }
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float inv_sh[1];
    if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_sh[0];
    if (reg_ok) {
      uint it = 0u;
      for (uint d4 = tid; d4 < H4; d4 += 256u, ++it) {
        const bfloat4 hpb = (it == 0u) ? loc0 : (it == 1u ? loc1 : (it == 2u ? loc2 : (it == 3u ? loc3 : loc4)));
        hfn4[d4] = bfloat4(tf_sp_load_f4(NORM + (d4 << 2u)) * (float4(hpb) * inv));
      }
    } else {
      for (uint d4 = tid; d4 < H4; d4 += 256u) {
        hfn4[d4] = bfloat4(tf_sp_load_f4(NORM + (d4 << 2u)) * (float4(hf4[d4]) * inv));
      }
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const bfloat hpb = bfloat(((w0 * float(x_row[d]) + w1 * float(x_row[H + d])) + w2 * float(x_row[2u * H + d])) +
                                w3 * float(x_row[3u * H + d]));
      hf_row[d] = hpb;
      const float hv = float(hpb);
      l_ss = fma(hv, hv, l_ss);
    }
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float inv_sh[1];
    if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_sh[0];
    for (uint d = tid; d < H; d += 256u) {
      hfn_row[d] = bfloat(NORM[d] * (float(hf_row[d]) * inv));
    }
  }
}
