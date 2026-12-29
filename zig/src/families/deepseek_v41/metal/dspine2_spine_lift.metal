// DeepSeek-V4.1 DSpine2-b8 mHC Spine Write Lift, Fused Post-Pre-Norm, and Stage-2 Exit HcPre-RMSNorm kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

struct TfDs2SpineLiftArgs {
  uint rows;
  uint block_size;
  uint hidden;
  uint hc_mult;
  uint protect_slot0;
  float write_scale;
};

// RMS-scaled Spine residual writeback lifted into 4-stream mHC with exact baseline scalar lane reduction.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_spine_write_lift(
    const device bfloat* H_PRE [[buffer(0)]],
    const device bfloat* WRITE_OUT [[buffer(1)]],
    const device float* PRE_MIX [[buffer(2)]],
    device bfloat* STREAMS [[buffer(3)]],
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
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(hp[d]);
    l_ss = fma(v, v, l_ss);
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

  for (uint d = tid; d < H; d += 256u) {
    const float delta_bf16 = float(bfloat(rms_h * a.write_scale * float(wo[d])));
    const float lift = delta_bf16 * inv_denom;
    for (uint m = 0; m < M; ++m) {
      const ulong idx = (ulong(tg) * M + m) * H + d;
      STREAMS[idx] = bfloat(float(STREAMS[idx]) + lift);
    }
  }
}

struct TfDs2PostPreNormArgs {
  uint rows;
  uint norm_rows;
  uint hidden;
  float eps;
};

// Fused Post-Attention hc_post + hc_pre + read_norm matching hc.metal O4/O5 + glue.metal tf_dsv41_rms 0-ULP.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_post_pre_norm(
    const device bfloat* AOUT [[buffer(0)]],
    const device bfloat* RES [[buffer(1)]],
    const device float* POST [[buffer(2)]],
    const device float* COMB [[buffer(3)]],
    const device float* PRE [[buffer(4)]],
    const device float* READ_NORM [[buffer(5)]],
    device bfloat* X1_OUT [[buffer(6)]],
    device bfloat* H_PRE [[buffer(7)]],
    device bfloat* SP_HN [[buffer(8)]],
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
  const bool use_sh = (H <= 5120u);

  threadgroup bfloat sh_h[5120];
  threadgroup float part[8];
  float s = 0.0f;

  for (uint d = tid; d < H; d += 256u) {
    const float bv = float(a_row[d]);
    const float r0 = float(r_row[d]);
    const float r1 = float(r_row[H + d]);
    const float r2 = float(r_row[2u * H + d]);
    const float r3 = float(r_row[3u * H + d]);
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
      if (use_sh) sh_h[d] = hpb;
      const float hv = float(hpb);
      s = fma(hv, hv, s);
    }
  }
  if (!do_norm) return;

  for (uint m = 16u; m > 0u; m >>= 1u) s += simd_shuffle_xor(s, ushort(m));
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = part[0];
  for (uint j = 1u; j < 8u; ++j) total += part[j];
  const float inv = precise::rsqrt(precise::divide(total, float(H)) + a.eps);
  device bfloat* out = SP_HN + ulong(tg) * H;
  for (uint d = tid; d < H; d += 256u) {
    const float hv = use_sh ? float(sh_h[d]) : float(hp_row[d]);
    out[d] = bfloat(READ_NORM[d] * (hv * inv));
  }
}

struct TfDs2HcPreNormArgs {
  uint rows;
  uint hidden;
  float eps;
  uint pad;
};

// Fused Stage-2 Exit hc_pre + RMSNorm matching hc.metal O4 + glue.metal tf_dsv41_rms 0-ULP (zero allocas).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_hcpre_rmsnorm(
    const device bfloat* STREAMS [[buffer(0)]],
    const device float* PRE [[buffer(1)]],
    const device float* NORM [[buffer(2)]],
    device bfloat* HF [[buffer(3)]],
    device bfloat* HFN [[buffer(4)]],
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
  const bool use_sh = (H <= 5120u);

  threadgroup bfloat sh_h[5120];
  threadgroup float part[8];
  float s = 0.0f;

  for (uint d = tid; d < H; d += 256u) {
    const bfloat hpb = bfloat(((w0 * float(x_row[d]) + w1 * float(x_row[H + d])) + w2 * float(x_row[2u * H + d])) +
                              w3 * float(x_row[3u * H + d]));
    hf_row[d] = hpb;
    if (use_sh) sh_h[d] = hpb;
    const float hv = float(hpb);
    s = fma(hv, hv, s);
  }
  for (uint m = 16u; m > 0u; m >>= 1u) s += simd_shuffle_xor(s, ushort(m));
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = part[0];
  for (uint j = 1u; j < 8u; ++j) total += part[j];
  const float inv = precise::rsqrt(precise::divide(total, float(H)) + a.eps);
  for (uint d = tid; d < H; d += 256u) {
    const float hv = use_sh ? float(sh_h[d]) : float(hf_row[d]);
    hfn_row[d] = bfloat(NORM[d] * (hv * inv));
  }
}
