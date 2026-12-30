// Shared Metal 3.2 / 4.0 helpers for ADR-0004 LaneQ Zero-IMUL32 Register Pair-LUT Kernels.
// All reference types are address-space qualified (MSL 3.2 compliant).
// Compiled strictly with -fmetal-math-mode=safe -O3 -Wall -Wextra -Werror.
#ifndef LANEQ_METAL_COMMON_H
#define LANEQ_METAL_COMMON_H

#include "../laneq_abi.h"

#define LQ_ALWAYS_INLINE __attribute__((always_inline))

// Compile-time constant 5-bit extraction from 80-bit lane payload (w0, w1, z).
// Emits 1 shift+mask for 14 positions and 2 constant funnels (offsets 30 and 60).
template <uint J>
LQ_ALWAYS_INLINE inline uint lq_get5(uint w0, uint w1, uint z) {
  constexpr uint bit = J * 5u;
  if (bit < 28u) {
    return (w0 >> (bit & 31u)) & 31u;
  } else if (bit < 32u) {
    return ((w0 >> (bit & 31u)) | (w1 << ((32u - bit) & 31u))) & 31u;
  } else if (bit < 60u) {
    return (w1 >> ((bit - 32u) & 31u)) & 31u;
  } else if (bit < 64u) {
    return ((w1 >> ((bit - 32u) & 31u)) | (z << ((64u - bit) & 31u))) & 31u;
  } else {
    return (z >> ((bit - 64u) & 31u)) & 31u;
  }
}

LQ_ALWAYS_INLINE inline float lq_clip(float x, float lo, float hi) {
  return x != x ? x : clamp(x, lo, hi);
}

LQ_ALWAYS_INLINE inline bfloat lq_swiglu_bf16(float gate_f32, float up_f32, float route_w, float clamp_limit) {
  float g = float(bfloat(gate_f32));
  float u = float(bfloat(up_f32));
  if (clamp_limit > 0.0f && isfinite(clamp_limit)) {
    g = lq_clip(g, -INFINITY, clamp_limit);
    u = lq_clip(u, -clamp_limit, clamp_limit);
  }
  const float silu = g / (1.0f + precise::exp(-g));
  return bfloat(silu * u * route_w);
}

// Exact TensorFold DeepSeek-V4.1 block-32 E4M3 act_quant (matches experts_exl3.metal:97-115).
LQ_ALWAYS_INLINE inline int lq_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

LQ_ALWAYS_INLINE inline float lq_e4m3_pow2(int e) {
  return as_type<float>(uint(e + 127) << 23u);
}

LQ_ALWAYS_INLINE inline uint lq_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

LQ_ALWAYS_INLINE inline float lq_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

LQ_ALWAYS_INLINE inline bfloat lq_e4m3_quant_bf16(float v, float amax, float bad) {
  const int e = lq_e4m3_exp(amax);
  const float q = lq_e4m3_val(lq_e4m3_code(min(fabs(v) * lq_e4m3_pow2(-e), 448.0f), signbit(v))) * lq_e4m3_pow2(e);
  return bfloat(bad != 0.0f ? NAN : q);
}

// 4-lane quad butterfly reduction matching CPU oracle: (lane0 + lane1) + (lane2 + lane3).
LQ_ALWAYS_INLINE inline float lq_quad_reduce(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  return v;
}

// Unpack 1x uint4 (dev128 = 8 bfloat values) into 4 float2 pairs and FMA against 4 half2 weights.
LQ_ALWAYS_INLINE inline float2 lq_fma4_bf16(
    uint4 xq, half2 w0, half2 w1, half2 w2, half2 w3, float2 acc) {
  acc = fma(float2(w0), float2(as_type<bfloat2>(xq.x)), acc);
  acc = fma(float2(w1), float2(as_type<bfloat2>(xq.y)), acc);
  acc = fma(float2(w2), float2(as_type<bfloat2>(xq.z)), acc);
  acc = fma(float2(w3), float2(as_type<bfloat2>(xq.w)), acc);
  return acc;
}

// 128-point normalized FWHT inside one 32-lane SIMD group (exact match to CPU oracle).
LQ_ALWAYS_INLINE inline void lq_fwht128_simd(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d <<= 1) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Scalar SSA accumulator bundles for up to 8 rows (ZERO stack allocas!).
struct LqAcc8F {
  float r0, r1, r2, r3, r4, r5, r6, r7;
};

struct LqAcc8F2 {
  float2 r0, r1, r2, r3, r4, r5, r6, r7;
};

LQ_ALWAYS_INLINE inline LqAcc8F lq_acc8f_zero() {
  LqAcc8F a;
  a.r0 = 0.0f; a.r1 = 0.0f; a.r2 = 0.0f; a.r3 = 0.0f;
  a.r4 = 0.0f; a.r5 = 0.0f; a.r6 = 0.0f; a.r7 = 0.0f;
  return a;
}

LQ_ALWAYS_INLINE inline LqAcc8F2 lq_acc8f2_zero() {
  LqAcc8F2 a;
  a.r0 = float2(0.0f); a.r1 = float2(0.0f); a.r2 = float2(0.0f); a.r3 = float2(0.0f);
  a.r4 = float2(0.0f); a.r5 = float2(0.0f); a.r6 = float2(0.0f); a.r7 = float2(0.0f);
  return a;
}

// Straight-line W1+W3 epilogue with optional TensorFold block-32 E4M3 act_quant.
// Uses ONE TG barrier total strictly outside all loops (0 TGSM in K-loop, 0 allocas).
template <uint R>
LQ_ALWAYS_INLINE inline void lq_w13_store_epilogue(
    LqAcc8F s1, LqAcc8F s3, LaneQSlot sl, uint nhits, bool valid_lane, uint row_abs,
    uint sg, uint lane, constant LaneQDispatchArgs& a,
    threadgroup float (&tg_amax)[32], threadgroup float (&tg_bad)[32],
    device bfloat* act_out, device float* raw_gate_out) {
  const ulong out_stride = ulong(a.N);
  const ulong b0 = ulong(sl.out_base);
  if (!a.apply_swiglu) {
    if (!valid_lane) return;
    raw_gate_out[(b0 + 0ul) * out_stride + row_abs] = s1.r0;
    if (R >= 4u) {
      if (nhits > 1u) raw_gate_out[(b0 + 1ul) * out_stride + row_abs] = s1.r1;
      if (nhits > 2u) raw_gate_out[(b0 + 2ul) * out_stride + row_abs] = s1.r2;
      if (nhits > 3u) raw_gate_out[(b0 + 3ul) * out_stride + row_abs] = s1.r3;
    }
    if (R >= 8u) {
      if (nhits > 4u) raw_gate_out[(b0 + 4ul) * out_stride + row_abs] = s1.r4;
      if (nhits > 5u) raw_gate_out[(b0 + 5ul) * out_stride + row_abs] = s1.r5;
      if (nhits > 6u) raw_gate_out[(b0 + 6ul) * out_stride + row_abs] = s1.r6;
      if (nhits > 7u) raw_gate_out[(b0 + 7ul) * out_stride + row_abs] = s1.r7;
    }
    return;
  }

  LqAcc8F v = lq_acc8f_zero();
  if (valid_lane) {
    v.r0 = float(lq_swiglu_bf16(s1.r0, s3.r0, sl.weights[0], a.clamp_limit));
    if (R >= 4u) {
      if (nhits > 1u) v.r1 = float(lq_swiglu_bf16(s1.r1, s3.r1, sl.weights[1], a.clamp_limit));
      if (nhits > 2u) v.r2 = float(lq_swiglu_bf16(s1.r2, s3.r2, sl.weights[2], a.clamp_limit));
      if (nhits > 3u) v.r3 = float(lq_swiglu_bf16(s1.r3, s3.r3, sl.weights[3], a.clamp_limit));
    }
    if (R >= 8u) {
      if (nhits > 4u) v.r4 = float(lq_swiglu_bf16(s1.r4, s3.r4, sl.weights[4], a.clamp_limit));
      if (nhits > 5u) v.r5 = float(lq_swiglu_bf16(s1.r5, s3.r5, sl.weights[5], a.clamp_limit));
      if (nhits > 6u) v.r6 = float(lq_swiglu_bf16(s1.r6, s3.r6, sl.weights[6], a.clamp_limit));
      if (nhits > 7u) v.r7 = float(lq_swiglu_bf16(s1.r7, s3.r7, sl.weights[7], a.clamp_limit));
    }
  }

  if (!a.apply_act_quant) {
    if (!valid_lane) return;
    act_out[(b0 + 0ul) * out_stride + row_abs] = bfloat(v.r0);
    if (R >= 4u) {
      if (nhits > 1u) act_out[(b0 + 1ul) * out_stride + row_abs] = bfloat(v.r1);
      if (nhits > 2u) act_out[(b0 + 2ul) * out_stride + row_abs] = bfloat(v.r2);
      if (nhits > 3u) act_out[(b0 + 3ul) * out_stride + row_abs] = bfloat(v.r3);
    }
    if (R >= 8u) {
      if (nhits > 4u) act_out[(b0 + 4ul) * out_stride + row_abs] = bfloat(v.r4);
      if (nhits > 5u) act_out[(b0 + 5ul) * out_stride + row_abs] = bfloat(v.r5);
      if (nhits > 6u) act_out[(b0 + 6ul) * out_stride + row_abs] = bfloat(v.r6);
      if (nhits > 7u) act_out[(b0 + 7ul) * out_stride + row_abs] = bfloat(v.r7);
    }
    return;
  }

  #define LQ_SG_REDUCE(H, VR)                                                      \
    do {                                                                           \
      const float _a = (valid_lane && isfinite(VR)) ? fabs(VR) : 0.0f;             \
      const float _b = (valid_lane && !isfinite(VR)) ? 1.0f : 0.0f;                \
      const float _sa = simd_max(_a);                                              \
      const float _sb = simd_max(_b);                                              \
      if (lane == 0u) { tg_amax[(H) * 4u + sg] = _sa; tg_bad[(H) * 4u + sg] = _sb; } \
    } while (0)

  LQ_SG_REDUCE(0u, v.r0);
  if (R >= 4u) {
    if (nhits > 1u) LQ_SG_REDUCE(1u, v.r1);
    if (nhits > 2u) LQ_SG_REDUCE(2u, v.r2);
    if (nhits > 3u) LQ_SG_REDUCE(3u, v.r3);
  }
  if (R >= 8u) {
    if (nhits > 4u) LQ_SG_REDUCE(4u, v.r4);
    if (nhits > 5u) LQ_SG_REDUCE(5u, v.r5);
    if (nhits > 6u) LQ_SG_REDUCE(6u, v.r6);
    if (nhits > 7u) LQ_SG_REDUCE(7u, v.r7);
  }
  #undef LQ_SG_REDUCE

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!valid_lane) return;

  #define LQ_AQ_STORE(H, VR)                                                                           \
    do {                                                                                               \
      const uint _p = (H) * 4u;                                                                        \
      const float _am = max(max(tg_amax[_p], tg_amax[_p + 1u]), max(tg_amax[_p + 2u], tg_amax[_p + 3u])); \
      const float _bd = max(max(tg_bad[_p],  tg_bad[_p + 1u]),  max(tg_bad[_p + 2u],  tg_bad[_p + 3u]));  \
      act_out[(b0 + ulong(H)) * out_stride + row_abs] = lq_e4m3_quant_bf16(VR, _am, _bd);              \
    } while (0)

  LQ_AQ_STORE(0u, v.r0);
  if (R >= 4u) {
    if (nhits > 1u) LQ_AQ_STORE(1u, v.r1);
    if (nhits > 2u) LQ_AQ_STORE(2u, v.r2);
    if (nhits > 3u) LQ_AQ_STORE(3u, v.r3);
  }
  if (R >= 8u) {
    if (nhits > 4u) LQ_AQ_STORE(4u, v.r4);
    if (nhits > 5u) LQ_AQ_STORE(5u, v.r5);
    if (nhits > 6u) LQ_AQ_STORE(6u, v.r6);
    if (nhits > 7u) LQ_AQ_STORE(7u, v.r7);
  }
  #undef LQ_AQ_STORE
}

#endif // LANEQ_METAL_COMMON_H
