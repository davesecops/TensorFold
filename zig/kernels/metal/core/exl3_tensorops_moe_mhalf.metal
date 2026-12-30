// m_half routed EXL3 MoE: two K-tiles unpacked per barrier and shared across the two row groups.
#include <metal_stdlib>
#if defined(TF_EXL3_SGMM_MOE) || (defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400))
#ifdef TF_EXL3_SGMM_MOE
#include <metal_simdgroup_matrix>
#else
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#ifdef TF_EXL3_SGMM_MOE
template <int BM, uint MGROUPS>
__attribute__((always_inline)) inline void tf_exl3_to_moe_epilogue_groups_sgmm(thread simdgroup_float8x8 (&acc_sg)[uint(BM) / 8u][8],
                                                threadgroup float* red, const device TfExl3Expert& d,
                                                device bfloat* y, uint y_stride, uint n_base,
                                                const TfExl3ToMoeTile tile, const device uint* order,
                                                uint m_group, uint n_half, uint sg, uint lane) {
  constexpr uint RM = uint(BM) / 8u;
  constexpr uint half_elems = uint(BM) * 64u;
  constexpr uint rows_per_sg = uint(BM) / 4u;
  for (uint mg = 0u; mg < MGROUPS; ++mg) {
    if (m_group == mg) {
#pragma clang loop unroll(full)
      for (uint rm = 0u; rm < RM; ++rm)
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 8u; ++c)
          simdgroup_store(acc_sg[rm][c], red + n_half * half_elems + (rm * 8u) * 64u + c * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ri = 0u; ri < rows_per_sg; ++ri) {
      const uint r = sg + ri * 4u;
      const uint row = mg * uint(BM) + r;
      if (row >= tile.tile_rows) continue;
      const uint slot = order[tile.slot_start + row];
      float out_v[4];
      out_v[0] = red[r * 64u + lane];
      out_v[1] = red[r * 64u + lane + 32u];
      out_v[2] = red[half_elems + r * 64u + lane];
      out_v[3] = red[half_elems + r * 64u + lane + 32u];
      tf_exl3_to_moe_hadamard(out_v, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint n = n_base + lane + 32u * q;
        float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_moe_scale(d.sv, n, d.sv_signs);
        if (d.has_bias != 0u) out += float(d.bias[n]);
        y[ulong(slot) * y_stride + n] = bfloat(out);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#else
// Each row group stages its n_half pair, then all four simdgroups write the 128-column rows.
template <int BM, uint MGROUPS, typename CoopTensor>
inline void tf_exl3_to_moe_epilogue_groups(thread CoopTensor& cT, threadgroup float* red, const device TfExl3Expert& d,
                                           device bfloat* y, uint y_stride, uint n_base,
                                           const TfExl3ToMoeTile tile, const device uint* order,
                                           uint m_group, uint n_half, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  constexpr uint half_elems = uint(BM) * 64u;
  constexpr uint rows_per_sg = uint(BM) / 4u;
  for (uint mg = 0u; mg < MGROUPS; ++mg) {
    if (m_group == mg) {
      tensor<threadgroup float, extents<int32_t, 64, BM>, tensor_inline> tOut(
          (threadgroup float*)(red + n_half * half_elems), extents<int32_t, 64, BM>());
      cT.store(tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ri = 0u; ri < rows_per_sg; ++ri) {
      const uint r = sg + ri * 4u;
      const uint row = mg * uint(BM) + r;
      if (row >= tile.tile_rows) continue;
      const uint slot = order[tile.slot_start + row];
      float out_v[4];
      out_v[0] = red[r * 64u + lane];
      out_v[1] = red[r * 64u + lane + 32u];
      out_v[2] = red[half_elems + r * 64u + lane];
      out_v[3] = red[half_elems + r * 64u + lane + 32u];
      tf_exl3_to_moe_hadamard(out_v, lane);
      for (uint q = 0u; q < 4u; ++q) {
        const uint n = n_base + lane + 32u * q;
        float out = (out_v[q] * 0.08838834764831845f) * tf_exl3_to_moe_scale(d.sv, n, d.sv_signs);
        if (d.has_bias != 0u) out += float(d.bias[n]);
        y[ulong(slot) * y_stride + n] = bfloat(out);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// TwoSum helpers for the routed m_half path: fresh zeroed tileC per op.run, then Knuth TwoSum into high/low.
template <int N, typename CT>
inline void tf_exl3_to_moe_zero_twosum(thread CT& cT) {
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < ushort(N); ++e) cT[e] = 0.0f;
}

template <int N, typename CT>
inline void tf_exl3_to_moe_fold_twosum(thread float (&high)[N], thread float (&low)[N], thread CT& cT) {
#pragma clang loop unroll(full)
  for (ushort e = 0u; e < ushort(N); ++e) {
    const float v = cT[e], next = high[e] + v, borrowed = next - high[e];
    low[e] += (high[e] - (next - borrowed)) + (v - borrowed);
    high[e] = next;
  }
}
#endif

// Two row groups a 128-column block: each m_half unpacks one K-tile per barrier, both row groups use both.
template <uint H, int BM, bool TwoSum>
inline void tf_exl3_to_moe_mhalf_impl(const device TfExl3Expert* descriptors, const device TfExl3ToMoeTile* tiles,
                                      const device uint* order, device half* x_rot, device bfloat* y,
                                      constant TfExl3ToMoeGemmArgs& a, threadgroup half* wt,
                                      threadgroup float* red, uint sg, uint lane, uint2 tg) {
  const TfExl3ToMoeTile tile = tiles[tg.y];
  const device TfExl3Expert& d = descriptors[tile.expert_id];
  const uint bn = tg.x, n_half = sg >> 1, m_half = sg & 1u;
  const uint x_base = tile.x_rot_tile_idx * 16u;
  const uint m0 = x_base + m_half * uint(BM);
  threadgroup half* wt_sg = wt + n_half * 2048u + m_half * 1024u;
  threadgroup half* r0 = wt_sg + ((lane >> 3) * 16u + (lane & 7u)) * 16u;
  threadgroup half* r8 = r0 + 128u;
  const uint tile_n = bn * 8u + n_half * 4u + (lane >> 3);
  const uint aligned4 = ((ulong(d.trellis) | d.tile_k_stride | d.tile_n_stride) & 3ul) == 0ul ? 1u : 0u;
  const bool fast = aligned4 != 0u && (d.codebook == 2u || d.codebook == 1u);
  const bool is_mcg = d.codebook == 1u;
#ifdef TF_EXL3_SGMM_MOE
  (void)TwoSum;
  // BM64 keeps its ascending K chain and transposes through the same 32-row scratch twice. BM16 is split-K.
  if (H == 5u && BM == 32 && fast && is_mcg) {
    tf_exl3_to_moe_a9_reg_gemm<5u, 64u, 32u, true>(d, tile, order, x_rot, y, a, red, sg, lane, bn);
    return;
  }
  if (BM == 16 && fast) {
    if (is_mcg) tf_exl3_to_moe_a9_reg_gemm<H, 2u * uint(BM), uint(BM), true>(d, tile, order, x_rot, y, a, red, sg, lane, bn);
    else tf_exl3_to_moe_a9_reg_gemm<H, 2u * uint(BM), uint(BM), false>(d, tile, order, x_rot, y, a, red, sg, lane, bn);
    return;
  }
  constexpr uint RM = uint(BM) / 8u;
  simdgroup_float8x8 acc_sg[RM][8];
#pragma clang loop unroll(full)
  for (uint rm = 0u; rm < RM; ++rm)
#pragma clang loop unroll(full)
    for (uint c = 0u; c < 8u; ++c) acc_sg[rm][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup half* wt_b0 = wt + n_half * 2048u;
  threadgroup half* wt_b1 = wt_b0 + 1024u;
  for (uint ks = 0u; ks < a.k / 32u; ++ks) {
    const uint k_tile = ks * 2u + m_half;
    const device uchar* tb = d.trellis + ulong(k_tile) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride;
    if (fast && is_mcg) tf_exl3_to_moe_unpack<H, true, true>(tb, lane, aligned4, d.codebook, r0, r8);
    else if (fast) tf_exl3_to_moe_unpack<H, true, false>(tb, lane, aligned4, d.codebook, r0, r8);
    else tf_exl3_to_moe_unpack<H, false>(tb, lane, aligned4, d.codebook, r0, r8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
      simdgroup_half8x8 ma[RM];
#pragma clang loop unroll(full)
      for (uint rm = 0u; rm < RM; ++rm)
        simdgroup_load(ma[rm], x_rot + ulong(m0 + rm * 8u) * a.k + ks * 32u + k8, a.k);
#pragma clang loop unroll(full)
      for (uint c = 0u; c < 8u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, wt_b0 + c * 128u + k8, 16u, ulong2(0), true);
#pragma clang loop unroll(full)
        for (uint rm = 0u; rm < RM; ++rm)
          simdgroup_multiply_accumulate(acc_sg[rm][c], ma[rm], mb, acc_sg[rm][c]);
      }
    }
#pragma clang loop unroll(full)
    for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
      simdgroup_half8x8 ma[RM];
#pragma clang loop unroll(full)
      for (uint rm = 0u; rm < RM; ++rm)
        simdgroup_load(ma[rm], x_rot + ulong(m0 + rm * 8u) * a.k + ks * 32u + 16u + k8, a.k);
#pragma clang loop unroll(full)
      for (uint c = 0u; c < 8u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, wt_b1 + c * 128u + k8, 16u, ulong2(0), true);
#pragma clang loop unroll(full)
        for (uint rm = 0u; rm < RM; ++rm)
          simdgroup_multiply_accumulate(acc_sg[rm][c], ma[rm], mb, acc_sg[rm][c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tf_exl3_to_moe_epilogue_groups_sgmm<BM, 2u>(acc_sg, red, d, y, a.y_stride, bn * 128u, tile, order, m_half, n_half, sg, lane);
#else
  using namespace mpp::tensor_ops;
  constexpr int N = 2 * BM;
  constexpr auto desc = matmul2d_descriptor(BM, 64, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(x_rot, dextents<int32_t, 2>(int(a.k), int(a.x_rot_rows)));
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB0(
      (threadgroup half*)(wt + n_half * 2048u), extents<int32_t, 16, 64>());
  tensor<threadgroup half, extents<int32_t, 16, 64>, tensor_inline> tB1(
      (threadgroup half*)(wt + n_half * 2048u + 1024u), extents<int32_t, 16, 64>());
  auto sA0 = tA.slice<16, BM>(0, int(m0));
  auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
  if constexpr (TwoSum) {
    float high[N], low[N];
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < ushort(N); ++e) { high[e] = 0.0f; low[e] = 0.0f; }
    for (uint ks = 0u; ks < a.k / 32u; ++ks) {
      const uint k_tile = ks * 2u + m_half;
      const device uchar* tb = d.trellis + ulong(k_tile) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride;
      if (fast && is_mcg) tf_exl3_to_moe_unpack<H, true, true>(tb, lane, aligned4, d.codebook, r0, r8);
      else if (fast) tf_exl3_to_moe_unpack<H, true, false>(tb, lane, aligned4, d.codebook, r0, r8);
      else tf_exl3_to_moe_unpack<H, false>(tb, lane, aligned4, d.codebook, r0, r8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA0k = TfExl3ToMoeSlice<BM>::run(tA, int(ks * 32u), int(m0));
      auto sA1k = TfExl3ToMoeSlice<BM>::run(tA, int(ks * 32u + 16u), int(m0));
      tf_exl3_to_moe_zero_twosum<N>(cT);
      op.run(sA0k, tB0, cT);
      tf_exl3_to_moe_fold_twosum<N>(high, low, cT);
      tf_exl3_to_moe_zero_twosum<N>(cT);
      op.run(sA1k, tB1, cT);
      tf_exl3_to_moe_fold_twosum<N>(high, low, cT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (ushort e = 0u; e < ushort(N); ++e) cT[e] = high[e] + low[e];
  } else {
    for (ushort e = 0; e < 2u * uint(BM); ++e) cT[e] = 0.0f;
    for (uint ks = 0u; ks < a.k / 32u; ++ks) {
      const uint k_tile = ks * 2u + m_half;
      const device uchar* tb = d.trellis + ulong(k_tile) * d.tile_k_stride + ulong(tile_n) * d.tile_n_stride;
      if (fast && is_mcg) tf_exl3_to_moe_unpack<H, true, true>(tb, lane, aligned4, d.codebook, r0, r8);
      else if (fast) tf_exl3_to_moe_unpack<H, true, false>(tb, lane, aligned4, d.codebook, r0, r8);
      else tf_exl3_to_moe_unpack<H, false>(tb, lane, aligned4, d.codebook, r0, r8);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA0k = TfExl3ToMoeSlice<BM>::run(tA, int(ks * 32u), int(m0));
      auto sA1k = TfExl3ToMoeSlice<BM>::run(tA, int(ks * 32u + 16u), int(m0));
      op.run(sA0k, tB0, cT);
      op.run(sA1k, tB1, cT);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  tf_exl3_to_moe_epilogue_groups<BM, 2u>(cT, red, d, y, a.y_stride, bn * 128u, tile, order, m_half, n_half, sg, lane);
#endif
}

#define TF_EXL3_TO_MOE_MHALF(NAME, H, BM, TwoSum)                                                                   \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                     \
      const device TfExl3Expert* descriptors [[buffer(0)]], const device TfExl3ToMoeTile* tiles [[buffer(1)]],     \
      const device uint* order [[buffer(2)]], device half* x_rot [[buffer(3)]], device bfloat* y [[buffer(4)]],    \
      constant TfExl3ToMoeGemmArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]],                   \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                         \
    threadgroup TfExl3ToMoeSmem<BM> smem;                                                                          \
    tf_exl3_to_moe_mhalf_impl<H, BM, TwoSum>(descriptors, tiles, order, x_rot, y, a, smem.wt, smem.red, sg, lane, tg); \
  }

TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h4_bm32m, 4u, 16, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h4_bm64m, 4u, 32, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h5_bm32m, 5u, 16, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h5_bm64m, 5u, 32, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h6_bm32m, 6u, 16, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h6_bm64m, 6u, 32, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h8_bm32m, 8u, 16, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h8_bm64m, 8u, 32, false)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h4_bm32t, 4u, 16, true)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h5_bm32t, 5u, 16, true)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h6_bm32t, 6u, 16, true)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h8_bm32t, 8u, 16, true)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h10_bm32t, 10u, 16, true)
TF_EXL3_TO_MOE_MHALF(tf_exl3_to_moe_h12_bm32t, 12u, 16, true)

#undef TF_EXL3_TO_MOE_MHALF
#endif

// The 16-row tiles with the output kept in fp32, for a caller that sums its experts before rounding.
#define TF_EXL3_TO_MOE_GEMM_F32(NAME, H)                                                                           \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                    \
      const device TfExl3Expert* descriptors [[buffer(0)]], const device TfExl3ToMoeTile* tiles [[buffer(1)]],     \
      const device uint* order [[buffer(2)]], device half* x_rot [[buffer(3)]], device float* y [[buffer(4)]],     \
      constant TfExl3ToMoeGemmArgs& a [[buffer(5)]], uint sg [[simdgroup_index_in_threadgroup]],                   \
      uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {                        \
    threadgroup TfExl3ToMoeSmem<16> smem;                                                                          \
    tf_exl3_to_moe_gemm_impl<H, 16>(descriptors, tiles, order, x_rot, y, a, smem.wt, smem.red, sg, lane, tg);      \
  }

TF_EXL3_TO_MOE_GEMM_F32(tf_exl3_to_moe_h6_bm16_f32, 6u)
TF_EXL3_TO_MOE_GEMM_F32(tf_exl3_to_moe_h8_bm16_f32, 8u)

#undef TF_EXL3_TO_MOE_GEMM_F32
