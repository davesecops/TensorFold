// Standalone EXL3 2.5 bpw MCG silicon baseline kernels:
// Full mathematically equivalent 2-sided H128 pipeline (per-expert suh/H128 input rotation,
// N-strip-major K64-interleaved MCG matmul, inverse H128/svh + SwiGLU + w2.suh/H128 epilogue).
#include "laneq_metal_common.h"

constant float kInvSqrt128 = 0.08838834764831845f;

LQ_ALWAYS_INLINE inline half lq_exl3_mcg(uint state) {
  const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16u))));
}

// Per-slot input rotation: for each active hit in slot tg.y, compute H128(X[tok] * mat.suh) -> half (Apple9 precision).
// Grid: tg.x = (K + 511) / 512 (4 SGs x 128), tg.y = slot_idx, tg.z = hit_idx (0..7).
[[kernel, max_total_threads_per_threadgroup(128)]] void baseline_exl3_rotate_in_w13(
    const device bfloat* X [[buffer(0)]],
    const device BaselineExl3Expert* experts [[buffer(1)]],
    const device LaneQSlot* slots [[buffer(2)]],
    device half* x1_rot [[buffer(3)]],
    device half* x3_rot [[buffer(4)]],
    constant LaneQDispatchArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= a.num_slots) return;
  const device LaneQSlot& sl = slots[tg.y];
  if (tg.z >= sl.num_hits) return;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (base >= a.K) return;

  const device BaselineExl3Expert& ex = experts[sl.expert_idx];
  const ulong x_off = ulong(sl.token_ids[tg.z]) * ulong(a.K) + base;
  const ulong o_off = ulong(sl.out_base + tg.z) * ulong(a.K) + base;

  float v1[4], v3[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    const float xv = float(X[x_off + idx]);
    v1[j] = xv * float(as_type<half>(ex.w1.suh[base + idx]));
    v3[j] = xv * float(as_type<half>(ex.w3.suh[base + idx]));
  }
  lq_fwht128_simd(v1, lane);
  lq_fwht128_simd(v3, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    x1_rot[o_off + idx] = half(v1[j] * kInvSqrt128);
    x3_rot[o_off + idx] = half(v3[j] * kInvSqrt128);
  }
}

// Per-slot fused W1+W3 inverse H128 + svh -> SwiGLU + block-32 E4M3 act_quant -> W2 suh + H128 -> half act_rot.
[[kernel, max_total_threads_per_threadgroup(128)]] void baseline_exl3_rotate_out_swiglu(
    const device float* w1_sums [[buffer(0)]],
    const device float* w3_sums [[buffer(1)]],
    const device BaselineExl3Expert* experts [[buffer(2)]],
    const device LaneQSlot* slots [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    device float* raw_gate_out [[buffer(5)]],
    constant LaneQDispatchArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= a.num_slots) return;
  const device LaneQSlot& sl = slots[tg.y];
  if (tg.z >= sl.num_hits) return;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (base >= a.N) return;

  const device BaselineExl3Expert& ex = experts[sl.expert_idx];
  const ulong off = ulong(sl.out_base + tg.z) * ulong(a.N) + base;
  float v1[4], v3[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    v1[j] = w1_sums[off + idx];
    v3[j] = w3_sums[off + idx];
  }
  lq_fwht128_simd(v1, lane);
  lq_fwht128_simd(v3, lane);

  if (!a.apply_swiglu) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = lane + 32u * j;
      raw_gate_out[off + idx] = (v1[j] * kInvSqrt128) * float(as_type<half>(ex.w1.svh[base + idx]));
    }
    return;
  }

  const float rw = sl.weights[tg.z];
  float vw2[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    const float g = (v1[j] * kInvSqrt128) * float(as_type<half>(ex.w1.svh[base + idx]));
    const float u = (v3[j] * kInvSqrt128) * float(as_type<half>(ex.w3.svh[base + idx]));
    float av = float(lq_swiglu_bf16(g, u, rw, a.clamp_limit));
    if (a.apply_act_quant != 0u) {
      const float amax = simd_max(isfinite(av) ? fabs(av) : 0.0f);
      const float bad  = simd_max(isfinite(av) ? 0.0f : 1.0f);
      av = float(lq_e4m3_quant_bf16(av, amax, bad));
    }
    vw2[j] = av * float(as_type<half>(ex.w2.suh[base + idx]));
  }
  lq_fwht128_simd(vw2, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    act_rot[off + idx] = half(vw2[j] * kInvSqrt128);
  }
}

// Per-slot W2 inverse H128 + svh -> y_out.
[[kernel, max_total_threads_per_threadgroup(128)]] void baseline_exl3_rotate_out_w2(
    const device float* w2_sums [[buffer(0)]],
    const device BaselineExl3Expert* experts [[buffer(1)]],
    const device LaneQSlot* slots [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant LaneQDispatchArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= a.num_slots) return;
  const device LaneQSlot& sl = slots[tg.y];
  if (tg.z >= sl.num_hits) return;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (base >= a.N) return;

  const device BaselineExl3Expert& ex = experts[sl.expert_idx];
  const ulong off = ulong(sl.out_base + tg.z) * ulong(a.N) + base;
  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) v[j] = w2_sums[off + lane + 32u * j];
  lq_fwht128_simd(v, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    y_out[off + idx] = (v[j] * kInvSqrt128) * float(as_type<half>(ex.w2.svh[base + idx]));
  }
}

template <uint R>
LQ_ALWAYS_INLINE inline void lq_exl3_gemv_impl(
    const device half* X_rot,
    const device BaselineExl3Expert* experts,
    const device LaneQSlot* slots,
    device float* y_out,
    constant LaneQDispatchArgs& a,
    uint proj_id,
    uint2 tg, uint sg, uint lane) {
  if (tg.y >= a.num_slots) return;
  const uint n16 = tg.x * 4u + sg;
  if (n16 * 16u >= a.N) return;

  const LaneQSlot sl = slots[tg.y];
  const uint nhits = min(sl.num_hits, R);
  if (nhits == 0u) return;

  const BaselineExl3Matrix mat = (proj_id == 0u) ? experts[sl.expert_idx].w1
                               : (proj_id == 1u) ? experts[sl.expert_idx].w3
                                                 : experts[sl.expert_idx].w2;

  const uint p = (20u * lane + 626u) % 640u;
  const uint u0 = p >> 5u;
  const uint u1 = (u0 + 1u == 20u) ? 0u : (u0 + 1u);
  const uint off = p & 31u;
  const uint sh32 = 32u - off;
  const uint sh30 = 30u - off;

  const uint n_k64 = a.K >> 6u;
  const device uint4* unit = mat.trellis_k64 + ulong(n16) * ulong(n_k64) * 20ul;

  const uint row_lo = 2u * (lane & 3u);
  const uint col_lo = lane >> 2u;

  // All rotated inputs (x1_rot, x3_rot, act_rot) are slot-ordered at sl.out_base + hit.
  const uint b0 = sl.out_base;
  const uint t0 = b0 + 0u;
  const uint t1 = (nhits > 1u) ? (b0 + 1u) : t0;
  const uint t2 = (nhits > 2u) ? (b0 + 2u) : t0;
  const uint t3 = (nhits > 3u) ? (b0 + 3u) : t0;
  const uint t4 = (nhits > 4u) ? (b0 + 4u) : t0;
  const uint t5 = (nhits > 5u) ? (b0 + 5u) : t0;
  const uint t6 = (nhits > 6u) ? (b0 + 6u) : t0;
  const uint t7 = (nhits > 7u) ? (b0 + 7u) : t0;

  LqAcc8F lo_acc = lq_acc8f_zero();
  LqAcc8F hi_acc = lq_acc8f_zero();

  for (uint kb = 0u; kb < n_k64; ++kb) {
    const uint4 a4 = unit[u0];
    const uint4 b4 = unit[u1];
    unit += 20u;
    const uint k_base = kb << 6u;

    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 4u; ++c) {
      const uint aw = a4[c];
      const uint bw = b4[c];
      const uint head = (off == 0u) ? aw : ((aw << off) | (bw >> sh32));
      const uint tail = (off <= 30u) ? ((head << 2u) | (bw >> sh30)) : (bw << (off - 30u));

      const float w0 = float(lq_exl3_mcg((head >> 16u) & 0xFFFFu));
      const float w1 = float(lq_exl3_mcg((head >> 13u) & 0xFFFFu));
      const float w2 = float(lq_exl3_mcg((head >> 11u) & 0xFFFFu));
      const float w3 = float(lq_exl3_mcg((head >>  8u) & 0xFFFFu));
      const float w4 = float(lq_exl3_mcg((head >>  6u) & 0xFFFFu));
      const float w5 = float(lq_exl3_mcg((head >>  3u) & 0xFFFFu));
      const float w6 = float(lq_exl3_mcg((head >>  1u) & 0xFFFFu));
      const float w7 = float(lq_exl3_mcg(tail & 0xFFFFu));

      const uint k0 = k_base + c * 16u + row_lo;
      const uint k8 = k0 + 8u;

      #define EXL3_FMA_ROW(TOK, LA, HA)                                              \
        do {                                                                         \
          const device half* xr = X_rot + ulong(TOK) * ulong(a.K);                   \
          const float x0 = float(xr[k0 + 0u]);                                       \
          const float x1 = float(xr[k0 + 1u]);                                       \
          const float x2 = float(xr[k8 + 0u]);                                       \
          const float x3 = float(xr[k8 + 1u]);                                       \
          LA = fma(w0, x0, LA); LA = fma(w1, x1, LA);                                \
          LA = fma(w2, x2, LA); LA = fma(w3, x3, LA);                                \
          HA = fma(w4, x0, HA); HA = fma(w5, x1, HA);                                \
          HA = fma(w6, x2, HA); HA = fma(w7, x3, HA);                                \
        } while (0)

      EXL3_FMA_ROW(t0, lo_acc.r0, hi_acc.r0);
      if (R >= 4u) {
        EXL3_FMA_ROW(t1, lo_acc.r1, hi_acc.r1);
        EXL3_FMA_ROW(t2, lo_acc.r2, hi_acc.r2);
        EXL3_FMA_ROW(t3, lo_acc.r3, hi_acc.r3);
      }
      if (R >= 8u) {
        EXL3_FMA_ROW(t4, lo_acc.r4, hi_acc.r4);
        EXL3_FMA_ROW(t5, lo_acc.r5, hi_acc.r5);
        EXL3_FMA_ROW(t6, lo_acc.r6, hi_acc.r6);
        EXL3_FMA_ROW(t7, lo_acc.r7, hi_acc.r7);
      }
      #undef EXL3_FMA_ROW
    }
  }

  lo_acc.r0 = lq_quad_reduce(lo_acc.r0); hi_acc.r0 = lq_quad_reduce(hi_acc.r0);
  if (R >= 4u) {
    lo_acc.r1 = lq_quad_reduce(lo_acc.r1); hi_acc.r1 = lq_quad_reduce(hi_acc.r1);
    lo_acc.r2 = lq_quad_reduce(lo_acc.r2); hi_acc.r2 = lq_quad_reduce(hi_acc.r2);
    lo_acc.r3 = lq_quad_reduce(lo_acc.r3); hi_acc.r3 = lq_quad_reduce(hi_acc.r3);
  }
  if (R >= 8u) {
    lo_acc.r4 = lq_quad_reduce(lo_acc.r4); hi_acc.r4 = lq_quad_reduce(hi_acc.r4);
    lo_acc.r5 = lq_quad_reduce(lo_acc.r5); hi_acc.r5 = lq_quad_reduce(hi_acc.r5);
    lo_acc.r6 = lq_quad_reduce(lo_acc.r6); hi_acc.r6 = lq_quad_reduce(hi_acc.r6);
    lo_acc.r7 = lq_quad_reduce(lo_acc.r7); hi_acc.r7 = lq_quad_reduce(hi_acc.r7);
  }
  if ((lane & 3u) != 0u) return;

  const ulong out_stride = ulong(a.N);
  const ulong out_b0 = ulong(sl.out_base);
  const uint c0 = n16 * 16u + col_lo;
  const uint c8 = c0 + 8u;
  if (c0 < a.N) y_out[(out_b0 + 0ul) * out_stride + c0] = lo_acc.r0;
  if (c8 < a.N) y_out[(out_b0 + 0ul) * out_stride + c8] = hi_acc.r0;
  if (R >= 4u) {
    if (nhits > 1u) { if (c0 < a.N) y_out[(out_b0 + 1ul) * out_stride + c0] = lo_acc.r1; if (c8 < a.N) y_out[(out_b0 + 1ul) * out_stride + c8] = hi_acc.r1; }
    if (nhits > 2u) { if (c0 < a.N) y_out[(out_b0 + 2ul) * out_stride + c0] = lo_acc.r2; if (c8 < a.N) y_out[(out_b0 + 2ul) * out_stride + c8] = hi_acc.r2; }
    if (nhits > 3u) { if (c0 < a.N) y_out[(out_b0 + 3ul) * out_stride + c0] = lo_acc.r3; if (c8 < a.N) y_out[(out_b0 + 3ul) * out_stride + c8] = hi_acc.r3; }
  }
  if (R >= 8u) {
    if (nhits > 4u) { if (c0 < a.N) y_out[(out_b0 + 4ul) * out_stride + c0] = lo_acc.r4; if (c8 < a.N) y_out[(out_b0 + 4ul) * out_stride + c8] = hi_acc.r4; }
    if (nhits > 5u) { if (c0 < a.N) y_out[(out_b0 + 5ul) * out_stride + c0] = lo_acc.r5; if (c8 < a.N) y_out[(out_b0 + 5ul) * out_stride + c8] = hi_acc.r5; }
    if (nhits > 6u) { if (c0 < a.N) y_out[(out_b0 + 6ul) * out_stride + c0] = lo_acc.r6; if (c8 < a.N) y_out[(out_b0 + 6ul) * out_stride + c8] = hi_acc.r6; }
    if (nhits > 7u) { if (c0 < a.N) y_out[(out_b0 + 7ul) * out_stride + c0] = lo_acc.r7; if (c8 < a.N) y_out[(out_b0 + 7ul) * out_stride + c8] = hi_acc.r7; }
  }
}

#define LQ_DEFINE_EXL3(NAME, PROJ, ROWS)                                                     \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                              \
      const device half* X_rot [[buffer(0)]],                                                \
      const device BaselineExl3Expert* experts [[buffer(1)]],                                \
      const device LaneQSlot* slots [[buffer(2)]],                                           \
      device float* y_out [[buffer(3)]],                                                     \
      constant LaneQDispatchArgs& a [[buffer(4)]],                                           \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    lq_exl3_gemv_impl<ROWS>(X_rot, experts, slots, y_out, a, PROJ, tg, sg, lane);            \
  }

LQ_DEFINE_EXL3(baseline_exl3_w1_r1, 0u, 1u)
LQ_DEFINE_EXL3(baseline_exl3_w1_r4, 0u, 4u)
LQ_DEFINE_EXL3(baseline_exl3_w1_r8, 0u, 8u)
LQ_DEFINE_EXL3(baseline_exl3_w3_r1, 1u, 1u)
LQ_DEFINE_EXL3(baseline_exl3_w3_r4, 1u, 4u)
LQ_DEFINE_EXL3(baseline_exl3_w3_r8, 1u, 8u)
LQ_DEFINE_EXL3(baseline_exl3_w2_r1, 2u, 1u)
LQ_DEFINE_EXL3(baseline_exl3_w2_r4, 2u, 4u)
LQ_DEFINE_EXL3(baseline_exl3_w2_r8, 2u, 8u)
