// Each quad owns one output channel per strip. Preserve the RC's two FP32
// accumulators, K32 scale boundaries, quad reduction order and sparse tail.
#pragma once
#include "laneq_metal_common.h"

#define LQ_UNROLL _Pragma("clang loop unroll(full)")

template <uint J, bool Anti, typename Book>
LQ_ALWAYS_INLINE inline half2 lq_pair(Book book, uint2 lo, uint hi) {
  const uint id = lq_get5<J>(lo.x, lo.y, hi);
  const uint sign = Anti && (hi & (1u << (16u + J))) ? 0x80008000u : 0u;
  return as_type<half2>(book[id] ^ sign);
}

template <uint J, bool Twice, bool Anti, uint M, uint R, typename Book>
LQ_ALWAYS_INLINE inline void lq_dot_chunk(
    Book book, thread const uint2 (&lo)[M], thread const uint (&hi)[M],
    const device uint4* const thread (&x)[R], thread float2 (&acc)[M][R]) {
  static_assert(J + (Twice ? 8 : 4) <= 16, "fragment must fit the packed lane");
  // Keep even unused template instantiations in range for Metal 3.2.
  constexpr uint next = Twice ? J + 4 : 0;
  half2 weights[M][8];
  LQ_UNROLL
  for (uint m = 0; m < M; ++m) {
    weights[m][0] = lq_pair<J + 0, Anti>(book, lo[m], hi[m]);
    weights[m][1] = lq_pair<J + 1, Anti>(book, lo[m], hi[m]);
    weights[m][2] = lq_pair<J + 2, Anti>(book, lo[m], hi[m]);
    weights[m][3] = lq_pair<J + 3, Anti>(book, lo[m], hi[m]);
    if (Twice) {
      weights[m][4] = lq_pair<next + 0, Anti>(book, lo[m], hi[m]);
      weights[m][5] = lq_pair<next + 1, Anti>(book, lo[m], hi[m]);
      weights[m][6] = lq_pair<next + 2, Anti>(book, lo[m], hi[m]);
      weights[m][7] = lq_pair<next + 3, Anti>(book, lo[m], hi[m]);
    }
  }
  LQ_UNROLL
  for (uint r = 0; r < R; ++r) {
    const uint4 q = x[r][J / 4];
    const uint4 q2 = Twice ? x[r][J / 4 + 1] : uint4(0);
    LQ_UNROLL
    for (uint m = 0; m < M; ++m) {
      acc[m][r] = lq_fma4_bf16(q, weights[m][0], weights[m][1], weights[m][2], weights[m][3], acc[m][r]);
      if (Twice)
        acc[m][r] = lq_fma4_bf16(q2, weights[m][4], weights[m][5], weights[m][6], weights[m][7], acc[m][r]);
    }
  }
}

// One 32-channel activation block per threadgroup. A nonfinite in any
// strip propagates through the max as +inf, then poisons the entire block.
template <uint R, uint S, uint M>
LQ_ALWAYS_INLINE inline void lq_store(
    thread float (&sum)[M][R], const device LaneQSlot& sl, uint hits, uint row, uint sg, uint lane,
    constant LaneQDispatchArgs& a, threadgroup float* peaks, device bfloat* act, device float* raw) {
  constexpr uint groups = 4 / S;
  const bool writer = (lane & 3u) == 0u;
  float v[S][R] = {};
  LQ_UNROLL
  for (uint r = 0; r < R; ++r) {
    float peak = 0.0f;
    LQ_UNROLL
    for (uint s = 0; s < S; ++s) {
      const uint n = row + s * 8;
      if (writer && n < a.N && r < hits) {
        if (!a.apply_swiglu) {
          raw[ulong(sl.out_base + r) * a.N + n] = sum[s][r];
        } else {
          const float z = float(lq_swiglu_bf16(sum[s][r], sum[S + s][r], sl.weights[r], a.clamp_limit));
          v[s][r] = z;
          peak = max(peak, isfinite(z) ? fabs(z) : INFINITY);
        }
      }
    }
    const float p = simd_max(peak);
    if (lane == 0) peaks[r * groups + sg] = p;
  }
  if (!a.apply_swiglu) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!writer) return;
  LQ_UNROLL
  for (uint r = 0; r < R; ++r) {
    if (r >= hits) continue;
    float peak = 0.0f;
    LQ_UNROLL
    for (uint i = 0; i < groups; ++i) peak = max(peak, peaks[r * groups + i]);
    LQ_UNROLL
    for (uint s = 0; s < S; ++s) {
      const uint n = row + s * 8;
      if (n < a.N) {
        const float z = v[s][r];
        act[ulong(sl.out_base + r) * a.N + n] =
            a.apply_act_quant ? lq_e4m3_quant_bf16(z, isfinite(peak) ? peak : 0.0f, float(!isfinite(peak))) : bfloat(z);
      }
    }
  }
}

template <uint R, uint S, bool Fused, bool Anti, typename Expert, typename Book>
LQ_ALWAYS_INLINE inline void lq_project(
    const device bfloat* X, const device Expert* experts, const device LaneQSlot* slots,
    device bfloat* act, device float* out, constant LaneQDispatchArgs& a,
    Book book, threadgroup float* peaks, uint2 tg, uint sg, uint lane) {
  static_assert(S == 1 || S == 2, "expected one or two strips");
  static_assert(R == 1 || R == 2 || R == 4 || R == 8, "invalid row tier");
  constexpr uint M = Fused ? 2 * S : S;
  const uint base = tg.x * 4 + sg * S;
  const uint row = base * 8 + (lane >> 2);
  if (tg.y >= a.num_slots || tg.x * 32 >= a.N) return;
  const device LaneQSlot& sl = slots[tg.y];
  const uint hits = min(sl.num_hits, R);
  if (!hits) return;
  const device Expert& ex = experts[sl.expert_idx];
  const uint blocks = a.K >> 7;
  const device uint4* x[R];
  uint token[R];
  LQ_UNROLL
  for (uint r = 0; r < R; ++r) {
    const uint h = r < hits ? r : 0u;
    token[r] = Fused ? sl.token_ids[h] : sl.out_base + h;
    x[r] = reinterpret_cast<const device uint4*>(X) + ulong(token[r]) * (a.K >> 3) + (lane & 3) * 4;
  }
  float sum[M][R] = {};
  float2 acc[M][R] = {};
  ulong offset[M];
  LQ_UNROLL
  for (uint m = 0; m < M; ++m) {
    // W1 and W3 have identical strip indices and different planes.
    const uint n8 = base + m % S;
    offset[m] = ulong(n8 * 8 < a.N ? n8 : 0u) * blocks * 32 + lane;
  }
  for (uint g = 0; g < blocks; ++g) {
    uint2 lo[M];
    uint hi[M];
    float scale[M];
    LQ_UNROLL
    for (uint m = 0; m < M; ++m) {
      const auto mat = Fused ? (m < S ? ex.w1 : ex.w3) : ex.w2;
      const ulong i = offset[m] + ulong(g) * 32;
#if LQ_ANTI
      lo[m] = mat.q_lo[i];
      hi[m] = mat.q_hi_sgn[i];
#else
      lo[m] = mat.qw[i];
      hi[m] = mat.tails[i];
      const uint tag = uint(mat.tags[i >> 1]) >> ((lane & 1u) << 2);
      scale[m] = lq_coeff[tag & 15u];
      LQ_UNROLL
      for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
#endif
    }
    // At four and eight rows, consume two X vectors per decoded fragment.
    constexpr bool twice = R >= 4;
    lq_dot_chunk<0, twice, Anti, M, R>(book, lo, hi, x, acc);
    if (!twice) lq_dot_chunk<4, false, Anti, M, R>(book, lo, hi, x, acc);
    lq_dot_chunk<8, twice, Anti, M, R>(book, lo, hi, x, acc);
    if (!twice) lq_dot_chunk<12, false, Anti, M, R>(book, lo, hi, x, acc);
    if (!Anti) {
      LQ_UNROLL
      for (uint m = 0; m < M; ++m) {
        LQ_UNROLL
        for (uint r = 0; r < R; ++r)
          sum[m][r] = fma(acc[m][r].x + acc[m][r].y, scale[m], sum[m][r]);
      }
    }
    LQ_UNROLL
    for (uint r = 0; r < R; ++r) x[r] += 16;
  }

  LQ_UNROLL
  for (uint m = 0; m < M; ++m) {
    const auto mat = Fused ? (m < S ? ex.w1 : ex.w3) : ex.w2;
    const uint n = row + (m % S) * 8;

    LQ_UNROLL
    for (uint r = 0; r < R; ++r) {
#if LQ_ANTI
      sum[m][r] = lq_quad_reduce(acc[m][r].x + acc[m][r].y) * (n < a.N ? mat.row_scale[n] : 0.0f);
#else
      sum[m][r] = lq_quad_reduce(sum[m][r]);
#endif
    }
    if ((lane & 3u) == 0u && n < a.N) {
#if !LQ_ANTI
      const uint n8 = n >> 3;
      const uint end = mat.res_offsets[n8 + 1];
      for (uint j = mat.res_offsets[n8]; j < end; ++j) {
        const uint ent = mat.res_entries[j];
        if (((ent >> 13) & 7u) != (n & 7u)) continue;
        const float v = float(as_type<half>(ushort(ent >> 16)));
        LQ_UNROLL
        for (uint r = 0; r < R; ++r)
          sum[m][r] = fma(v, float(X[ulong(token[r]) * a.K + (ent & 8191u)]), sum[m][r]);
      }
#endif
      if (!Fused) {
        LQ_UNROLL
        for (uint r = 0; r < R; ++r)
          if (r < hits) out[ulong(sl.out_base + r) * a.N + n] = sum[m][r];
      }
    }
  }
  if (Fused) lq_store<R, S, M>(sum, sl, hits, row, sg, lane, a, peaks, act, out);
}

// A single 4-byte entry per bank. Only equal indices share a bank.
#define LQ_TG \
  threadgroup uint table[32]; \
  if (sg == 0u) table[lane] = lq_book[lane]; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  const threadgroup uint* lut = table;
#define LQ_CONST const constant uint* lut = lq_book;

#define LQ_W13(NAME, R, S, LOOKUP) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
      const device bfloat* X [[buffer(0)]], const device LqExpert* experts [[buffer(1)]], \
      const device LaneQSlot* slots [[buffer(2)]], device bfloat* act [[buffer(3)]], \
      device float* raw [[buffer(4)]], constant LaneQDispatchArgs& a [[buffer(5)]], \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    LOOKUP \
    threadgroup float peaks[R * 4 / S]; \
    lq_project<R, S, true, LQ_ANTI>(X, experts, slots, act, raw, a, lut, peaks, tg, sg, lane); \
  }

#define LQ_W2(NAME, R, S, LOOKUP) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
      const device bfloat* X [[buffer(0)]], const device LqExpert* experts [[buffer(1)]], \
      const device LaneQSlot* slots [[buffer(2)]], device float* out [[buffer(3)]], \
      constant LaneQDispatchArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    LOOKUP \
    lq_project<R, S, false, LQ_ANTI>(X, experts, slots, nullptr, out, a, lut, nullptr, tg, sg, lane); \
  }
