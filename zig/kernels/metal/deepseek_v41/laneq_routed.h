// Common LaneQ ABI, quantization and Apple9 dot product helpers.
#define TF_LANEQ_TYPES 1
#ifndef TF_LQ26
#define TF_LQ26 0
#endif
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define LQ3_INLINE __attribute__((always_inline))
#define LQ3_UNROLL _Pragma("clang loop unroll(full)")

#if TF_LQ26
constant constexpr uint lq3_book[32] =
  {
    0xbd8c42eeu, 0x4224b0b4u, 0xc2fa371bu, 0x37c440b9u,
    0xabefc620u, 0x345bbd12u, 0xc665c27eu, 0x42b8c627u,
    0x4666c081u, 0x3bde43e0u, 0x44003f7du, 0xc2e2bdb5u,
    0xc6664281u, 0xc293433cu, 0x382c3746u, 0xc09d466au,
    0x3fbbbf83u, 0xbcfd3e64u, 0x37a9c2eeu, 0x4294c293u,
    0xc1e1c66au, 0x3d09c81du, 0xbde8bde9u, 0xc3304058u,
    0xbe6d337bu, 0x4096400au, 0x3bc14673u, 0xbdebc2eeu,
    0x46703d83u, 0xc2eec2efu, 0xc65f993eu, 0x440044c7u
  };

constant constexpr float lq26_coeff[16] =
  {
     1.0f / 128.0f,  0.5f / 128.0f,  0.25f / 128.0f, 0.125f / 128.0f,
     2.0f / 128.0f,  4.0f / 128.0f,  8.0f  / 128.0f, 16.0f  / 128.0f,
    32.0f / 128.0f, -1.0f / 128.0f, -0.5f  / 128.0f, -2.0f  / 128.0f,
    -4.0f / 128.0f, -8.0f / 128.0f, -16.0f / 128.0f, -32.0f / 128.0f
  };

struct Lq3Matrix {
  const device uint2* q_lo;
  const device ushort* tails;
  const device uchar* tags;
  const device uint* offsets;
};
LQ3_INLINE inline float lq26_scale(Lq3Matrix mat, ulong i) {
  return lq26_coeff[(uint(mat.tags[i >> 1]) >> ((uint(i) & 1u) << 2)) & 15u];
}
LQ3_INLINE inline float lq26_correct(Lq3Matrix mat, uint n, uint rows, const device bfloat* x, float sum) {
  const uint strip = n >> 3;
  const device uint* entries = mat.offsets + (rows >> 3) + 1;
  const uint end = mat.offsets[strip + 1];
  for (uint i = mat.offsets[strip]; i < end; ++i) {
    const uint word = entries[i];
    if (((word >> 13) & 7u) == (n & 7u))
      sum = fma(float(as_type<half>(ushort(word >> 16))), float(x[word & 8191u]), sum);
  }
  return sum;
}
#else
constant constexpr uint lq3_book[32] = {
  0x32c52d17u, 0xaf153689u, 0xb81f32a8u, 0x35a33804u, 0x3a1a3220u, 0xb8593981u, 0xadee3affu, 0xbb913558u,
  0x35cb3bc9u, 0x3a6739e9u, 0x3cd237d0u, 0xb7e63cf7u, 0x3d5d2628u, 0xbc063b67u, 0x2d483dabu, 0x39f83d47u,
  0xbdbd3838u, 0x3d693c32u, 0xbc2c3e41u, 0x3f513864u, 0xb5853f83u, 0xbfd53235u, 0x37a13faeu, 0xbea73c4du,
  0x3d153ed0u, 0x40503da4u, 0xbbec40dcu, 0xc10b3aadu, 0x2d4c4150u, 0xbfa33f66u, 0x4157363du, 0x3d124104u
};

struct Lq3Matrix {
  const device uint2* q_lo;
  const device uint* q_hi_sgn;
  const device float* row_scale;
  ulong pad0;
};
#endif
struct Lq3Expert { Lq3Matrix w1; Lq3Matrix w3; Lq3Matrix w2; };
struct Lq3Slot { uint expert_idx, num_hits, out_base, pad0; uint token_ids[8]; float weights[8]; };
struct Lq3MmaTile { uint expert_idx, out_base, num_hits, pad0; };
struct Lq3DispatchArgs { uint N, K, bucket_idx, pad0; float clamp_limit; uint apply_act_quant, pad1, pad2; };
struct Lq3KH128Args { uint rows, K, pad0, pad1; };
struct Lq3PlanArgs {
  uint rows, topk, experts, n_w13_blocks, n_w2_blocks, mma_min_hits, mma_bm;
  uint cap_slots_b0, cap_slots_b1, cap_slots_b2, cap_slots_b3, cap_mma_tiles;
};
struct Lq3MmaArgs { uint N, K, topk, pad0; float clamp_limit; uint apply_act_quant, pad1, pad2; };

static_assert(sizeof(Lq3Matrix) == 32u && sizeof(Lq3Expert) == 96u, "Lq3Expert ABI mismatch");
static_assert(sizeof(Lq3Slot) == 80u && sizeof(Lq3MmaTile) == 16u, "Lq3Slot/Tile ABI mismatch");
static_assert(sizeof(Lq3DispatchArgs) == 32u && sizeof(Lq3KH128Args) == 16u, "Lq3Args ABI mismatch");
static_assert(sizeof(Lq3PlanArgs) == 48u && sizeof(Lq3MmaArgs) == 32u, "Lq3Plan/MmaArgs ABI mismatch");

template <uint J>
LQ3_INLINE inline uint lq3_get5(uint w0, uint w1, uint z) {
  constexpr uint bit = J * 5u;
  if (bit < 28u) return (w0 >> (bit & 31u)) & 31u;
  if (bit < 32u) return ((w0 >> (bit & 31u)) | (w1 << ((32u - bit) & 31u))) & 31u;
  if (bit < 60u) return (w1 >> ((bit - 32u) & 31u)) & 31u;
  if (bit < 64u) return ((w1 >> ((bit - 32u) & 31u)) | (z << ((64u - bit) & 31u))) & 31u;
  return (z >> ((bit - 64u) & 31u)) & 31u;
}

template <uint J, typename Book>
LQ3_INLINE inline half2 lq3_pair(Book book, uint2 lo, uint hi) {
  const uint id = lq3_get5<J>(lo.x, lo.y, hi);
  const uint sign = !TF_LQ26 && (hi & (1u << (16u + J))) ? 0x80008000u : 0u;
  return as_type<half2>(book[id] ^ sign);
}

LQ3_INLINE inline float lq3_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

LQ3_INLINE inline bfloat lq3_swiglu_bf16(float gate_f32, float up_f32, float route_w, float clamp_limit) {
  float g = float(bfloat(gate_f32));
  float u = float(bfloat(up_f32));
  if (clamp_limit > 0.0f && isfinite(clamp_limit)) {
    g = lq3_clip(g, -INFINITY, clamp_limit);
    u = lq3_clip(u, -clamp_limit, clamp_limit);
  }
  return bfloat((g / (1.0f + precise::exp(-g))) * u * route_w);
}

LQ3_INLINE inline int lq3_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

LQ3_INLINE inline float lq3_e4m3_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

LQ3_INLINE inline uint lq3_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

LQ3_INLINE inline float lq3_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

LQ3_INLINE inline bfloat lq3_e4m3_quant_bf16(float v, float amax, float bad) {
  const int e = lq3_e4m3_exp(amax);
  const float q = lq3_e4m3_val(lq3_e4m3_code(min(fabs(v) * lq3_e4m3_pow2(-e), 448.0f), signbit(v))) * lq3_e4m3_pow2(e);
  return bfloat(bad != 0.0f ? NAN : q);
}

LQ3_INLINE inline float lq3_quad_reduce(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  return v;
}

LQ3_INLINE inline float2 lq3_fma4_bf16(uint4 xq, half2 w0, half2 w1, half2 w2, half2 w3, float2 acc) {
  acc = fma(float2(w0), float2(as_type<bfloat2>(xq.x)), acc);
  acc = fma(float2(w1), float2(as_type<bfloat2>(xq.y)), acc);
  acc = fma(float2(w2), float2(as_type<bfloat2>(xq.z)), acc);
  acc = fma(float2(w3), float2(as_type<bfloat2>(xq.w)), acc);
  return acc;
}
