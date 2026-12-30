// Apple9 LaneQ-3.0 projection specializations.
#include "laneq_metal_common.h"

using LqExpert = LaneQ3p0Expert;
#define LQ_ANTI 1
constant constexpr uint lq_book[32] = LANEQ3P0_LUT32_INIT;
#include "laneq_apple9.h"

// Token-level K-only global-shared +/-1 signs + 128-pt FWHT pre-pass.
// For W1+W3 r=8 verify, runs on ONLY 8 tokens (81.9 KB/layer) instead of 96 routed rows!
[[kernel, max_total_threads_per_threadgroup(128)]] void laneq3p0_k_h128_bf16(
    const device bfloat* x_in [[buffer(0)]],
    const device uint* sign_bits [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]],
    constant LaneQKH128Args& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.K) return;

  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    const float s = ((sign_bits[k >> 5u] >> (k & 31u)) & 1u) ? -1.0f : 1.0f;
    v[j] = float(x_in[ulong(row) * ulong(a.K) + k]) * s;
  }
  lq_fwht128_simd(v, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    x_rot[ulong(row) * ulong(a.K) + k] = bfloat(v[j] * 0.08838834764831845f);
  }
}

LQ_W13(laneq3p0_w13_r1, 1, 1, LQ_TG)
LQ_W13(laneq3p0_w13_r2, 2, 2, LQ_TG)
LQ_W13(laneq3p0_w13_r4, 4, 2, LQ_TG)
LQ_W13(laneq3p0_w13_r8, 8, 1, LQ_TG)
LQ_W2(laneq3p0_w2_r1, 1, 2, LQ_TG)
LQ_W2(laneq3p0_w2_r2, 2, 2, LQ_CONST)
LQ_W2(laneq3p0_w2_r4, 4, 2, LQ_TG)
LQ_W2(laneq3p0_w2_r8, 8, 2, LQ_TG)
