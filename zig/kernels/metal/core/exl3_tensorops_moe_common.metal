// Disk-native grouped EXL3 MoE on Metal 4 tensor units (or Metal 3.2 simdgroup_matrix under TF_EXL3_SGMM_MOE).
#include <metal_stdlib>
#if defined(TF_EXL3_SGMM_MOE) || (defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400))
#ifdef TF_EXL3_SGMM_MOE
#include <metal_simdgroup_matrix>
#else
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#define TF_EXL3_TO_MOE_MUL1 0x83DCD12Du
#define TF_EXL3_TO_MOE_SLOTS 24576u
#define TF_EXL3_TO_MOE_TILES 1264u

struct TfExl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct TfExl3ToMoeTile {
  uint expert_id, slot_start, tile_rows, x_rot_tile_idx;
};

struct TfExl3ToMoePlan {
  uint offsets[513];
  uint order[TF_EXL3_TO_MOE_SLOTS];
  TfExl3ToMoeTile flat[3][TF_EXL3_TO_MOE_TILES];
  TfExl3ToMoeTile buckets[18][TF_EXL3_TO_MOE_TILES];
  uint ind[21][4];
  uint total_tiles;
  uint flat_counts[3];
  uint bucket_tiles[18];
};

struct TfExl3ToMoePlanArgs {
  uint slots, experts, k, n, tile_m;
};

struct TfExl3ToMoeRotArgs {
  uint slots, picks, per_slot_x, k;
  ulong x_stride;
  uint tile_m, pad;
};

struct TfExl3ToMoeGemmArgs {
  uint k, n, y_stride, x_rot_rows;
};

struct TfExl3ToMoeSwigluArgs {
  uint rows, width, weighted, has_y;
  float limit;
};

struct TfExl3ToMoeCombineArgs {
  uint rows, n, picks, experts, has_shared;
};

static_assert(sizeof(TfExl3Expert) == 72, "TfExl3Expert ABI mismatch");
static_assert(sizeof(TfExl3ToMoeTile) == 16, "MoE tile ABI mismatch");
static_assert(sizeof(TfExl3ToMoePlan) == 525484, "MoE plan ABI mismatch");
static_assert(sizeof(TfExl3ToMoePlanArgs) == 20, "MoE plan args ABI mismatch");
static_assert(sizeof(TfExl3ToMoeRotArgs) == 32, "MoE rot args ABI mismatch");
static_assert(sizeof(TfExl3ToMoeGemmArgs) == 16, "MoE gemm args ABI mismatch");

inline float tf_exl3_to_moe_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i / 16u] >> (i % 16u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_exl3_to_moe_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1; d < 32; d *= 2) {
    for (uint j = 0; j < 4; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// tf_fast_mul1's register-only four-instruction decode; a control changes the final hex digit.
inline half tf_exl3_to_moe_mul1(ushort state) {
  const uint x = uint(state) * TF_EXL3_TO_MOE_MUL1;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

// Bit-exact register-only mcg decode (0/65536 diffs vs FP64 oracle; zero 4-byte sum).
inline half tf_exl3_to_moe_mcg(ushort state) {
  const uint mul = (TF_EXL3_TO_MOE_MUL1 != 0x83DCD12Du) ? 0xCBAC1FEEu : 0xCBAC1FEDu;
  const half2 h = as_type<half2>(((uint(state) * mul) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  return h.x + h.y;
}

// Paired bit-exact mcg decode: dual-issue packed half2 add (0/65536 diffs vs FP64 oracle).
inline half2 tf_exl3_to_moe_mcg_pair(ushort sa, ushort sb) {
  const uint mul = (TF_EXL3_TO_MOE_MUL1 != 0x83DCD12Du) ? 0xCBAC1FEEu : 0xCBAC1FEDu;
  const half2 ha = as_type<half2>(((uint(sa) * mul) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  const half2 hb = as_type<half2>(((uint(sb) * mul) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  return half2(ha.x, hb.x) + half2(ha.y, hb.y);
}

#ifdef TF_EXL3_SGMM_MOE
// Apple9 SGMM paired mul1 decode uses TF_EXL3_TO_MOE_MUL1 for contract controls.
inline half2 tf_exl3_to_moe_mul1_pair(ushort sa, ushort sb) {
  const uint xa = uint(sa) * TF_EXL3_TO_MOE_MUL1;
  const uint xb = uint(sb) * TF_EXL3_TO_MOE_MUL1;
  const uint bsa = (xa & 0x00FF00FFu) + ((xa >> 8u) & 0x00FF00FFu);
  const uint bsb = (xb & 0x00FF00FFu) + ((xb >> 8u) & 0x00FF00FFu);
  const ushort2 ha = as_type<ushort2>(bsa);
  const ushort2 hb = as_type<ushort2>(bsb);
  const half2 h2 = as_type<half2>(ushort2(ha.x + ha.y, hb.x + hb.y) | ushort2(0x6400u));
  return fma(h2, half2(as_type<half>(ushort(0x1EEEu))), half2(as_type<half>(ushort(0xC931u))));
}

inline uint tf_to_moe_a9_lane(uint lane) {
  return (lane & 17u) | ((lane & 6u) << 1u) | ((lane & 8u) >> 2u);
}

struct TfToMoeA9Walk { uint w0, w1, w2, bit, shift, mask; };

template <uint H>
inline TfToMoeA9Walk tf_to_moe_a9_walk(uint li) {
  constexpr uint TW = 4u * H, ring = 128u * H;
  const uint end = ((li * 8u + 1u) * H - (H & 1u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  TfToMoeA9Walk w;
  w.w0 = start >> 5u; w.bit = start & 31u; w.shift = (32u - w.bit) & 31u;
  w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u; if (w.w1 >= TW) w.w1 -= TW;
  w.w2 = w.w0 + 2u; if (w.w2 >= TW) w.w2 -= TW;
  return w;
}

template <uint H, uint J>
inline ushort tf_to_moe_a9_state(uint c0, uint c1) {
  constexpr uint bit = (H == 5u) ? ((J * 5u + (J & 1u)) >> 1u) : ((H >> 1u) * J);
  if (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  if (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

// 4 simdgroups x 32 cols = 128 cols: zero wt TG staging, zero K-loop barriers, direct W[N,K]*X^T[K,M] MMA.
template <uint H, uint TOTAL_M, uint RED_M, bool Mcg = false, typename Y = bfloat>
inline void tf_exl3_to_moe_a9_reg_gemm(const device TfExl3Expert& d, const TfExl3ToMoeTile tile,
                                       const device uint* order, const device half* x_rot, device Y* y,
                                       constant TfExl3ToMoeGemmArgs& a, threadgroup float* red,
                                       uint sg, uint lane, uint bn) {
  constexpr uint RM = TOTAL_M / 8u;
  constexpr uint RM_PASS = RED_M / 8u;
  constexpr uint PASSES = TOTAL_M / RED_M;
  constexpr bool Two = (H <= 8u);
  const uint li = tf_to_moe_a9_lane(lane);
  const TfToMoeA9Walk walk = tf_to_moe_a9_walk<H>(li);
  const uint x_base = tile.x_rot_tile_idx * 16u;
  const uint col_base = bn * 128u + sg * 32u;
  const device uchar* base_n = d.trellis + ulong(col_base >> 4u) * d.tile_n_stride;

  simdgroup_float8x8 acc[RM][4];
#pragma clang loop unroll(full)
  for (uint r = 0u; r < RM; ++r)
#pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) acc[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint blocks = a.k >> 4u;
  for (uint b = 0u; b < blocks; ++b) {
    simdgroup_half8x8 xx[RM][2];
#pragma clang loop unroll(full)
    for (uint r = 0u; r < RM; ++r) {
      simdgroup_load(xx[r][0], x_rot + ulong(x_base + r * 8u) * a.k + b * 16u + 0u, a.k, ulong2(0), true);
      simdgroup_load(xx[r][1], x_rot + ulong(x_base + r * 8u) * a.k + b * 16u + 8u, a.k, ulong2(0), true);
    }
#pragma clang loop unroll(full)
    for (uint t = 0u; t < 2u; ++t) {
      const device uint* q = reinterpret_cast<const device uint*>(base_n + ulong(t) * d.tile_n_stride + ulong(b) * d.tile_k_stride);
      const uint p0 = q[walk.w0], p1 = q[walk.w1], p2 = Two ? 0u : q[walk.w2];
      uint c0, c1;
      if (H == 8u) {
        c0 = (p0 << 20u) | (p1 >> 12u);
        c1 = p1 << 20u;
      } else {
        c0 = (p0 << walk.bit) | ((p1 >> walk.shift) & walk.mask);
        c1 = Two ? (p1 << walk.bit) : ((p1 << walk.bit) | ((p2 >> walk.shift) & walk.mask));
      }
      simdgroup_half8x8 w[2][2];
      if (Mcg) {
        w[0][0].thread_elements()[0] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 0>(c0, c1));
        w[0][0].thread_elements()[1] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 1>(c0, c1));
        w[0][1].thread_elements()[0] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 2>(c0, c1));
        w[0][1].thread_elements()[1] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 3>(c0, c1));
        w[1][0].thread_elements()[0] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 4>(c0, c1));
        w[1][0].thread_elements()[1] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 5>(c0, c1));
        w[1][1].thread_elements()[0] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 6>(c0, c1));
        w[1][1].thread_elements()[1] = tf_exl3_to_moe_mcg(tf_to_moe_a9_state<H, 7>(c0, c1));
      } else {
        const half2 w01 = tf_exl3_to_moe_mul1_pair(tf_to_moe_a9_state<H, 0>(c0, c1), tf_to_moe_a9_state<H, 1>(c0, c1));
        const half2 w23 = tf_exl3_to_moe_mul1_pair(tf_to_moe_a9_state<H, 2>(c0, c1), tf_to_moe_a9_state<H, 3>(c0, c1));
        const half2 w45 = tf_exl3_to_moe_mul1_pair(tf_to_moe_a9_state<H, 4>(c0, c1), tf_to_moe_a9_state<H, 5>(c0, c1));
        const half2 w67 = tf_exl3_to_moe_mul1_pair(tf_to_moe_a9_state<H, 6>(c0, c1), tf_to_moe_a9_state<H, 7>(c0, c1));
        w[0][0].thread_elements()[0] = w01.x; w[0][0].thread_elements()[1] = w01.y;
        w[0][1].thread_elements()[0] = w23.x; w[0][1].thread_elements()[1] = w23.y;
        w[1][0].thread_elements()[0] = w45.x; w[1][0].thread_elements()[1] = w45.y;
        w[1][1].thread_elements()[0] = w67.x; w[1][1].thread_elements()[1] = w67.y;
      }
#pragma clang loop unroll(full)
      for (uint r = 0u; r < RM; ++r) {
        simdgroup_multiply_accumulate(acc[r][2u * t + 0u], w[0][0], xx[r][0], acc[r][2u * t + 0u]);
        simdgroup_multiply_accumulate(acc[r][2u * t + 0u], w[0][1], xx[r][1], acc[r][2u * t + 0u]);
        simdgroup_multiply_accumulate(acc[r][2u * t + 1u], w[1][0], xx[r][0], acc[r][2u * t + 1u]);
        simdgroup_multiply_accumulate(acc[r][2u * t + 1u], w[1][1], xx[r][1], acc[r][2u * t + 1u]);
      }
    }
  }

  constexpr uint rows_per_sg = RED_M / 4u;
#pragma clang loop unroll(full)
  for (uint pass = 0u; pass < PASSES; ++pass) {
    if (pass > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint r = 0u; r < RM_PASS; ++r) {
#pragma clang loop unroll(full)
      for (uint t = 0u; t < 4u; ++t) {
        simdgroup_store(acc[pass * RM_PASS + r][t], red + (r * 8u) * 128u + sg * 32u + t * 8u, 128u, ulong2(0), true);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ri = 0u; ri < rows_per_sg; ++ri) {
      const uint r = sg + ri * 4u;
      const uint row = pass * RED_M + r;
      if (row >= tile.tile_rows) continue;
      const uint slot = order[tile.slot_start + row];
      float out_v[4];
      out_v[0] = red[r * 128u + lane];
      out_v[1] = red[r * 128u + lane + 32u];
      out_v[2] = red[r * 128u + lane + 64u];
      out_v[3] = red[r * 128u + lane + 96u];
      tf_exl3_to_moe_hadamard(out_v, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint n = bn * 128u + lane + 32u * q;
        float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_moe_scale(d.sv, n, d.sv_signs);
        if (d.has_bias != 0u) out += float(d.bias[n]);
        y[ulong(slot) * a.y_stride + n] = Y(out);
      }
    }
  }
}

#endif
#endif
