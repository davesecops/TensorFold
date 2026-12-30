// Standalone Native MXFP4 (4.25 bpw) silicon baseline kernels (W1+W3 shared X + W2, r=1/4/8).
#include "laneq_metal_common.h"

constant float kE2M1F32[16] = {
   0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

LQ_ALWAYS_INLINE inline float lq_ue8m0(uchar b) {
  const float norm = as_type<float>(uint(b) << 23u);
  const float v0 = select(norm, as_type<float>(0x00400000u), b == 0u);
  return select(v0, float(NAN), b == 255u);
}

LQ_ALWAYS_INLINE inline float2 lq_mxfp4_word_fma(uint wword, uint4 xq, float2 acc) {
  const float w0 = kE2M1F32[(wword >>  0u) & 15u];
  const float w1 = kE2M1F32[(wword >>  4u) & 15u];
  const float w2 = kE2M1F32[(wword >>  8u) & 15u];
  const float w3 = kE2M1F32[(wword >> 12u) & 15u];
  const float w4 = kE2M1F32[(wword >> 16u) & 15u];
  const float w5 = kE2M1F32[(wword >> 20u) & 15u];
  const float w6 = kE2M1F32[(wword >> 24u) & 15u];
  const float w7 = kE2M1F32[(wword >> 28u) & 15u];
  acc = fma(float2(w0, w1), float2(as_type<bfloat2>(xq.x)), acc);
  acc = fma(float2(w2, w3), float2(as_type<bfloat2>(xq.y)), acc);
  acc = fma(float2(w4, w5), float2(as_type<bfloat2>(xq.z)), acc);
  acc = fma(float2(w6, w7), float2(as_type<bfloat2>(xq.w)), acc);
  return acc;
}

template <uint R>
LQ_ALWAYS_INLINE inline void lq_mxfp4_w13_impl(
    const device bfloat* X,
    const device BaselineMxfp4Expert* experts,
    const device LaneQSlot* slots,
    device bfloat* act_out,
    device float* raw_gate_out,
    constant LaneQDispatchArgs& a,
    threadgroup float (&tg_amax)[32],
    threadgroup float (&tg_bad)[32],
    uint2 tg, uint sg, uint lane) {
  if (tg.y >= a.num_slots || tg.x * 32u >= a.N) return;
  const LaneQSlot sl = slots[tg.y];
  const uint nhits = min(sl.num_hits, R);
  if (nhits == 0u) return;

  const uint n8 = tg.x * 4u + sg;
  const uint row_abs = n8 * 8u + (lane >> 2u);
  const uint g32 = lane & 3u;
  const bool sg_active = (n8 * 8u < a.N);

  LqAcc8F s1 = lq_acc8f_zero();
  LqAcc8F s3 = lq_acc8f_zero();

  if (sg_active) {
    const uint safe_row = min(row_abs, a.N - 1u);
    const BaselineMxfp4Matrix m1 = experts[sl.expert_idx].w1;
    const BaselineMxfp4Matrix m3 = experts[sl.expert_idx].w3;
    const uint n_k128 = a.K >> 7u;
    const uint groups_k = a.K >> 5u;

    const device uint4* pw1 = reinterpret_cast<const device uint4*>(m1.weight + ulong(safe_row) * ulong(a.K >> 1u)) + g32;
    const device uchar* ps1 = m1.scale + ulong(safe_row) * ulong(groups_k) + g32;
    const device uint4* pw3 = reinterpret_cast<const device uint4*>(m3.weight + ulong(safe_row) * ulong(a.K >> 1u)) + g32;
    const device uchar* ps3 = m3.scale + ulong(safe_row) * ulong(groups_k) + g32;

    const uint t0 = sl.token_ids[0];
    const uint t1 = (nhits > 1u) ? sl.token_ids[1] : t0;
    const uint t2 = (nhits > 2u) ? sl.token_ids[2] : t0;
    const uint t3 = (nhits > 3u) ? sl.token_ids[3] : t0;
    const uint t4 = (nhits > 4u) ? sl.token_ids[4] : t0;
    const uint t5 = (nhits > 5u) ? sl.token_ids[5] : t0;
    const uint t6 = (nhits > 6u) ? sl.token_ids[6] : t0;
    const uint t7 = (nhits > 7u) ? sl.token_ids[7] : t0;

    const ulong k_stride_u4 = ulong(a.K >> 3u);
    const device uint4* x_base = reinterpret_cast<const device uint4*>(X) + ulong(g32) * 4ul;
    const device uint4* xp0 = x_base + ulong(t0) * k_stride_u4;
    const device uint4* xp1 = x_base + ulong(t1) * k_stride_u4;
    const device uint4* xp2 = x_base + ulong(t2) * k_stride_u4;
    const device uint4* xp3 = x_base + ulong(t3) * k_stride_u4;
    const device uint4* xp4 = x_base + ulong(t4) * k_stride_u4;
    const device uint4* xp5 = x_base + ulong(t5) * k_stride_u4;
    const device uint4* xp6 = x_base + ulong(t6) * k_stride_u4;
    const device uint4* xp7 = x_base + ulong(t7) * k_stride_u4;

    for (uint g = 0u; g < n_k128; ++g) {
      const uint4 q1 = *pw1; const float sc1 = lq_ue8m0(*ps1);
      const uint4 q3 = *pw3; const float sc3 = lq_ue8m0(*ps3);
      pw1 += 4u; ps1 += 4u; pw3 += 4u; ps3 += 4u;

      LqAcc8F2 b1 = lq_acc8f2_zero();
      LqAcc8F2 b3 = lq_acc8f2_zero();
      #pragma clang loop unroll(full)
      for (uint s = 0u; s < 4u; ++s) {
        const uint w1s = q1[s];
        const uint w3s = q3[s];
        { const uint4 xq = xp0[s]; b1.r0 = lq_mxfp4_word_fma(w1s, xq, b1.r0); b3.r0 = lq_mxfp4_word_fma(w3s, xq, b3.r0); }
        if (R >= 4u) {
          { const uint4 xq = xp1[s]; b1.r1 = lq_mxfp4_word_fma(w1s, xq, b1.r1); b3.r1 = lq_mxfp4_word_fma(w3s, xq, b3.r1); }
          { const uint4 xq = xp2[s]; b1.r2 = lq_mxfp4_word_fma(w1s, xq, b1.r2); b3.r2 = lq_mxfp4_word_fma(w3s, xq, b3.r2); }
          { const uint4 xq = xp3[s]; b1.r3 = lq_mxfp4_word_fma(w1s, xq, b1.r3); b3.r3 = lq_mxfp4_word_fma(w3s, xq, b3.r3); }
        }
        if (R >= 8u) {
          { const uint4 xq = xp4[s]; b1.r4 = lq_mxfp4_word_fma(w1s, xq, b1.r4); b3.r4 = lq_mxfp4_word_fma(w3s, xq, b3.r4); }
          { const uint4 xq = xp5[s]; b1.r5 = lq_mxfp4_word_fma(w1s, xq, b1.r5); b3.r5 = lq_mxfp4_word_fma(w3s, xq, b3.r5); }
          { const uint4 xq = xp6[s]; b1.r6 = lq_mxfp4_word_fma(w1s, xq, b1.r6); b3.r6 = lq_mxfp4_word_fma(w3s, xq, b3.r6); }
          { const uint4 xq = xp7[s]; b1.r7 = lq_mxfp4_word_fma(w1s, xq, b1.r7); b3.r7 = lq_mxfp4_word_fma(w3s, xq, b3.r7); }
        }
      }
      s1.r0 = fma(b1.r0.x + b1.r0.y, sc1, s1.r0); s3.r0 = fma(b3.r0.x + b3.r0.y, sc3, s3.r0);
      if (R >= 4u) {
        s1.r1 = fma(b1.r1.x + b1.r1.y, sc1, s1.r1); s3.r1 = fma(b3.r1.x + b3.r1.y, sc3, s3.r1);
        s1.r2 = fma(b1.r2.x + b1.r2.y, sc1, s1.r2); s3.r2 = fma(b3.r2.x + b3.r2.y, sc3, s3.r2);
        s1.r3 = fma(b1.r3.x + b1.r3.y, sc1, s1.r3); s3.r3 = fma(b3.r3.x + b3.r3.y, sc3, s3.r3);
      }
      if (R >= 8u) {
        s1.r4 = fma(b1.r4.x + b1.r4.y, sc1, s1.r4); s3.r4 = fma(b3.r4.x + b3.r4.y, sc3, s3.r4);
        s1.r5 = fma(b1.r5.x + b1.r5.y, sc1, s1.r5); s3.r5 = fma(b3.r5.x + b3.r5.y, sc3, s3.r5);
        s1.r6 = fma(b1.r6.x + b1.r6.y, sc1, s1.r6); s3.r6 = fma(b3.r6.x + b3.r6.y, sc3, s3.r6);
        s1.r7 = fma(b1.r7.x + b1.r7.y, sc1, s1.r7); s3.r7 = fma(b3.r7.x + b3.r7.y, sc3, s3.r7);
      }
      xp0 += 16u;
      if (R >= 4u) { xp1 += 16u; xp2 += 16u; xp3 += 16u; }
      if (R >= 8u) { xp4 += 16u; xp5 += 16u; xp6 += 16u; xp7 += 16u; }
    }

    s1.r0 = lq_quad_reduce(s1.r0); s3.r0 = lq_quad_reduce(s3.r0);
    if (R >= 4u) {
      s1.r1 = lq_quad_reduce(s1.r1); s3.r1 = lq_quad_reduce(s3.r1);
      s1.r2 = lq_quad_reduce(s1.r2); s3.r2 = lq_quad_reduce(s3.r2);
      s1.r3 = lq_quad_reduce(s1.r3); s3.r3 = lq_quad_reduce(s3.r3);
    }
    if (R >= 8u) {
      s1.r4 = lq_quad_reduce(s1.r4); s3.r4 = lq_quad_reduce(s3.r4);
      s1.r5 = lq_quad_reduce(s1.r5); s3.r5 = lq_quad_reduce(s3.r5);
      s1.r6 = lq_quad_reduce(s1.r6); s3.r6 = lq_quad_reduce(s3.r6);
      s1.r7 = lq_quad_reduce(s1.r7); s3.r7 = lq_quad_reduce(s3.r7);
    }
  }

  lq_w13_store_epilogue<R>(
      s1, s3, sl, nhits, (g32 == 0u && row_abs < a.N), row_abs, sg, lane, a,
      tg_amax, tg_bad, act_out, raw_gate_out);
}

template <uint R>
LQ_ALWAYS_INLINE inline void lq_mxfp4_w2_impl(
    const device bfloat* act_in,
    const device BaselineMxfp4Expert* experts,
    const device LaneQSlot* slots,
    device float* y_out,
    constant LaneQDispatchArgs& a,
    uint2 tg, uint sg, uint lane) {
  if (tg.y >= a.num_slots) return;
  const uint n8 = tg.x * 4u + sg;
  if (n8 * 8u >= a.N) return;
  const uint row_abs = n8 * 8u + (lane >> 2u);
  const uint safe_row = min(row_abs, a.N - 1u);

  const LaneQSlot sl = slots[tg.y];
  const uint nhits = min(sl.num_hits, R);
  if (nhits == 0u) return;

  const BaselineMxfp4Matrix m2 = experts[sl.expert_idx].w2;
  const uint g32 = lane & 3u;
  const uint n_k128 = a.K >> 7u;
  const uint groups_k = a.K >> 5u;

  const device uint4* pw = reinterpret_cast<const device uint4*>(m2.weight + ulong(safe_row) * ulong(a.K >> 1u)) + g32;
  const device uchar* ps = m2.scale + ulong(safe_row) * ulong(groups_k) + g32;

  const uint b0 = sl.out_base;
  const uint t0 = b0 + 0u;
  const uint t1 = (nhits > 1u) ? (b0 + 1u) : t0;
  const uint t2 = (nhits > 2u) ? (b0 + 2u) : t0;
  const uint t3 = (nhits > 3u) ? (b0 + 3u) : t0;
  const uint t4 = (nhits > 4u) ? (b0 + 4u) : t0;
  const uint t5 = (nhits > 5u) ? (b0 + 5u) : t0;
  const uint t6 = (nhits > 6u) ? (b0 + 6u) : t0;
  const uint t7 = (nhits > 7u) ? (b0 + 7u) : t0;

  const ulong k_stride_u4 = ulong(a.K >> 3u);
  const device uint4* x_base = reinterpret_cast<const device uint4*>(act_in) + ulong(g32) * 4ul;
  const device uint4* xp0 = x_base + ulong(t0) * k_stride_u4;
  const device uint4* xp1 = x_base + ulong(t1) * k_stride_u4;
  const device uint4* xp2 = x_base + ulong(t2) * k_stride_u4;
  const device uint4* xp3 = x_base + ulong(t3) * k_stride_u4;
  const device uint4* xp4 = x_base + ulong(t4) * k_stride_u4;
  const device uint4* xp5 = x_base + ulong(t5) * k_stride_u4;
  const device uint4* xp6 = x_base + ulong(t6) * k_stride_u4;
  const device uint4* xp7 = x_base + ulong(t7) * k_stride_u4;

  LqAcc8F sum = lq_acc8f_zero();

  for (uint g = 0u; g < n_k128; ++g) {
    const uint4 q = *pw; const float sc = lq_ue8m0(*ps);
    pw += 4u; ps += 4u;
    LqAcc8F2 blk = lq_acc8f2_zero();
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
      const uint ws = q[s];
      blk.r0 = lq_mxfp4_word_fma(ws, xp0[s], blk.r0);
      if (R >= 4u) {
        blk.r1 = lq_mxfp4_word_fma(ws, xp1[s], blk.r1);
        blk.r2 = lq_mxfp4_word_fma(ws, xp2[s], blk.r2);
        blk.r3 = lq_mxfp4_word_fma(ws, xp3[s], blk.r3);
      }
      if (R >= 8u) {
        blk.r4 = lq_mxfp4_word_fma(ws, xp4[s], blk.r4);
        blk.r5 = lq_mxfp4_word_fma(ws, xp5[s], blk.r5);
        blk.r6 = lq_mxfp4_word_fma(ws, xp6[s], blk.r6);
        blk.r7 = lq_mxfp4_word_fma(ws, xp7[s], blk.r7);
      }
    }
    sum.r0 = fma(blk.r0.x + blk.r0.y, sc, sum.r0);
    if (R >= 4u) {
      sum.r1 = fma(blk.r1.x + blk.r1.y, sc, sum.r1);
      sum.r2 = fma(blk.r2.x + blk.r2.y, sc, sum.r2);
      sum.r3 = fma(blk.r3.x + blk.r3.y, sc, sum.r3);
    }
    if (R >= 8u) {
      sum.r4 = fma(blk.r4.x + blk.r4.y, sc, sum.r4);
      sum.r5 = fma(blk.r5.x + blk.r5.y, sc, sum.r5);
      sum.r6 = fma(blk.r6.x + blk.r6.y, sc, sum.r6);
      sum.r7 = fma(blk.r7.x + blk.r7.y, sc, sum.r7);
    }
    xp0 += 16u;
    if (R >= 4u) { xp1 += 16u; xp2 += 16u; xp3 += 16u; }
    if (R >= 8u) { xp4 += 16u; xp5 += 16u; xp6 += 16u; xp7 += 16u; }
  }

  sum.r0 = lq_quad_reduce(sum.r0);
  if (R >= 4u) {
    sum.r1 = lq_quad_reduce(sum.r1); sum.r2 = lq_quad_reduce(sum.r2); sum.r3 = lq_quad_reduce(sum.r3);
  }
  if (R >= 8u) {
    sum.r4 = lq_quad_reduce(sum.r4); sum.r5 = lq_quad_reduce(sum.r5);
    sum.r6 = lq_quad_reduce(sum.r6); sum.r7 = lq_quad_reduce(sum.r7);
  }
  if (g32 != 0u || row_abs >= a.N) return;

  const ulong out_stride = ulong(a.N);
  y_out[ulong(t0) * out_stride + row_abs] = sum.r0;
  if (R >= 4u) {
    if (nhits > 1u) y_out[ulong(t1) * out_stride + row_abs] = sum.r1;
    if (nhits > 2u) y_out[ulong(t2) * out_stride + row_abs] = sum.r2;
    if (nhits > 3u) y_out[ulong(t3) * out_stride + row_abs] = sum.r3;
  }
  if (R >= 8u) {
    if (nhits > 4u) y_out[ulong(t4) * out_stride + row_abs] = sum.r4;
    if (nhits > 5u) y_out[ulong(t5) * out_stride + row_abs] = sum.r5;
    if (nhits > 6u) y_out[ulong(t6) * out_stride + row_abs] = sum.r6;
    if (nhits > 7u) y_out[ulong(t7) * out_stride + row_abs] = sum.r7;
  }
}

#define LQ_DEFINE_MX_W13(NAME, ROWS)                                                         \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                              \
      const device bfloat* X [[buffer(0)]],                                                  \
      const device BaselineMxfp4Expert* experts [[buffer(1)]],                               \
      const device LaneQSlot* slots [[buffer(2)]],                                           \
      device bfloat* act_out [[buffer(3)]],                                                  \
      device float* raw_gate_out [[buffer(4)]],                                              \
      constant LaneQDispatchArgs& a [[buffer(5)]],                                           \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float tg_amax[32];                                                           \
    threadgroup float tg_bad[32];                                                            \
    lq_mxfp4_w13_impl<ROWS>(X, experts, slots, act_out, raw_gate_out, a, tg_amax, tg_bad, tg, sg, lane); \
  }

#define LQ_DEFINE_MX_W2(NAME, ROWS)                                                          \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                              \
      const device bfloat* act_in [[buffer(0)]],                                             \
      const device BaselineMxfp4Expert* experts [[buffer(1)]],                               \
      const device LaneQSlot* slots [[buffer(2)]],                                           \
      device float* y_out [[buffer(3)]],                                                     \
      constant LaneQDispatchArgs& a [[buffer(4)]],                                           \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    lq_mxfp4_w2_impl<ROWS>(act_in, experts, slots, y_out, a, tg, sg, lane);                  \
  }

LQ_DEFINE_MX_W13(baseline_mxfp4_w13_r1, 1u)
LQ_DEFINE_MX_W13(baseline_mxfp4_w13_r4, 4u)
LQ_DEFINE_MX_W13(baseline_mxfp4_w13_r8, 8u)
LQ_DEFINE_MX_W2(baseline_mxfp4_w2_r1, 1u)
LQ_DEFINE_MX_W2(baseline_mxfp4_w2_r4, 4u)
LQ_DEFINE_MX_W2(baseline_mxfp4_w2_r8, 8u)
