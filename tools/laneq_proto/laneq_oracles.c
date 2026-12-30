// Bit-exact Metal-order CPU execution oracles for LaneQ-2.6 (2.626 bpw),
// LaneQ-3.0 (3.000 bpw), and EXL3 2.5 bpw MCG (Apple9 half rotations),
// including K-only global-shared +/-1 H128 and fused W1+W3 SwiGLU + block-32 E4M3 act_quant.
#include "laneq_codec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline void fwht128_f32_inplace(float v[128]) {
  for (uint32_t len = 1u; len < 128u; len <<= 1) {
    for (uint32_t i = 0; i < 128u; i += (len << 1)) {
      for (uint32_t j = 0; j < len; ++j) {
        float a = v[i + j], c = v[i + j + len];
        v[i + j] = a + c;
        v[i + j + len] = a - c;
      }
    }
  }
}

int laneq2p6_gemm_bf16_oracle(
    const LaneQ2p6Packed* w, const uint16_t* x_bf16, uint32_t B, float* y_f32) {
  if (!w || !x_bf16 || !y_f32 || !w->qw || !w->tails || !w->tags || !w->res_offsets) return -1;
  if (w->num_res > 0u && !w->res_entries) return -1;
  uint32_t tab[32];
  float coeff[16];
  laneq2p6_get_table_u32(tab);
  laneq2p6_get_coeff_f32(coeff);
  float c0[32], c1[32];
  for (int i = 0; i < 32; ++i) {
    c0[i] = laneq_fp16_to_f32((uint16_t)(tab[i] & 0xFFFFu));
    c1[i] = laneq_fp16_to_f32((uint16_t)(tab[i] >> 16));
  }

  uint32_t n_n8 = w->N / 8u;
  uint32_t n_k128 = w->K / 128u;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* xb = x_bf16 + (size_t)b * w->K;
    float* yb = y_f32 + (size_t)b * w->N;
    for (uint32_t n8 = 0; n8 < n_n8; ++n8) {
      float sum[8][4];
      memset(sum, 0, sizeof(sum));
      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        uint32_t slab = n8 * n_k128 + k128;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          uint32_t rn = lane >> 2;
          uint32_t g32 = lane & 3u;
          uint32_t w0 = w->qw[(size_t)slab * 64u + 2u * lane];
          uint32_t w1 = w->qw[(size_t)slab * 64u + 2u * lane + 1u];
          uint32_t z = w->tails[(size_t)slab * 32u + lane];
          uint8_t tb = w->tags[(size_t)slab * 16u + (lane >> 1)];
          uint32_t m = (lane & 1u) ? (tb >> 4) : (tb & 0xFu);
          float sc = coeff[m];
          const uint16_t* xg = xb + k128 * 128u + g32 * 32u;
          float bx = 0.0f, by = 0.0f;
          for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t idx = laneq_get5_u32(w0, w1, z, j);
            bx = fmaf(c0[idx], laneq_bf16_to_f32(xg[2u * j]), bx);
            by = fmaf(c1[idx], laneq_bf16_to_f32(xg[2u * j + 1u]), by);
          }
          sum[rn][g32] = fmaf(bx + by, sc, sum[rn][g32]);
        }
      }
      float row_out[8];
      for (uint32_t rn = 0; rn < 8u; ++rn) {
        row_out[rn] = (sum[rn][0] + sum[rn][1]) + (sum[rn][2] + sum[rn][3]);
      }
      uint32_t rb = w->res_offsets[n8], re = w->res_offsets[n8 + 1u];
      for (uint32_t i = rb; i < re; ++i) {
        uint32_t ent = w->res_entries[i];
        uint32_t k = ent & 0x1FFFu;
        uint32_t rn = (ent >> 13) & 7u;
        float rv = laneq_fp16_to_f32((uint16_t)(ent >> 16));
        row_out[rn] = fmaf(rv, laneq_bf16_to_f32(xb[k]), row_out[rn]);
      }
      for (uint32_t rn = 0; rn < 8u; ++rn) yb[n8 * 8u + rn] = row_out[rn];
    }
  }
  return 0;
}

int laneq2p6_w13_swiglu_oracle(
    const LaneQ2p6Packed* w1, const LaneQ2p6Packed* w3,
    const uint16_t* x_bf16, const float* route_w, uint32_t B,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16) {
  if (!w1 || !w3 || !x_bf16 || !route_w || !act_bf16) return -1;
  if (w1->N != w3->N || w1->K != w3->K) return -2;
  size_t total = (size_t)B * w1->N;
  float* g_buf = (float*)malloc(total * sizeof(float));
  float* u_buf = (float*)malloc(total * sizeof(float));
  if (!g_buf || !u_buf) { free(g_buf); free(u_buf); return -3; }
  int rc1 = laneq2p6_gemm_bf16_oracle(w1, x_bf16, B, g_buf);
  int rc3 = laneq2p6_gemm_bf16_oracle(w3, x_bf16, B, u_buf);
  if (rc1 == 0 && rc3 == 0) {
    laneq_apply_swiglu_bf16(g_buf, u_buf, route_w, B, w1->N, clamp_limit, apply_act_quant, act_bf16);
  }
  free(g_buf);
  free(u_buf);
  return (rc1 != 0) ? rc1 : rc3;
}

int laneq3p0_rotate_x_bf16_oracle(
    const uint16_t* x_bf16, const uint32_t* sign_bits, uint32_t B, uint32_t K, uint16_t* x_rot_bf16) {
  if (!x_bf16 || !sign_bits || !x_rot_bf16 || K == 0u || (K & 127u) != 0u) return -1;
  const float inv = 0.08838834764831845f;
  uint32_t n_blk = K / 128u;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* src = x_bf16 + (size_t)b * K;
    uint16_t* dst = x_rot_bf16 + (size_t)b * K;
    for (uint32_t blk = 0; blk < n_blk; ++blk) {
      uint32_t base = blk * 128u;
      float v[128];
      for (uint32_t i = 0; i < 128u; ++i) {
        uint32_t k = base + i;
        float s = ((sign_bits[k >> 5] >> (k & 31u)) & 1u) ? -1.0f : 1.0f;
        v[i] = laneq_bf16_to_f32(src[k]) * s;
      }
      fwht128_f32_inplace(v);
      for (uint32_t i = 0; i < 128u; ++i) {
        dst[base + i] = laneq_f32_to_bf16(v[i] * inv);
      }
    }
  }
  return 0;
}

int laneq3p0_gemm_bf16_oracle(
    const LaneQ3p0Packed* w, const uint16_t* x_bf16, uint32_t B, float* y_f32) {
  if (!w || !x_bf16 || !y_f32 || !w->q_lo || !w->q_hi_sgn || !w->row_scale) return -1;
  uint32_t tab[32];
  laneq3p0_get_table_u32(tab);
  float c0[32], c1[32];
  for (int i = 0; i < 32; ++i) {
    c0[i] = laneq_fp16_to_f32((uint16_t)(tab[i] & 0xFFFFu));
    c1[i] = laneq_fp16_to_f32((uint16_t)(tab[i] >> 16));
  }

  uint32_t n_n8 = w->N / 8u;
  uint32_t n_k128 = w->K / 128u;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* xb = x_bf16 + (size_t)b * w->K;
    float* yb = y_f32 + (size_t)b * w->N;
    for (uint32_t n8 = 0; n8 < n_n8; ++n8) {
      float acc_x[8][4], acc_y[8][4];
      memset(acc_x, 0, sizeof(acc_x));
      memset(acc_y, 0, sizeof(acc_y));
      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        uint32_t slab = n8 * n_k128 + k128;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          uint32_t rn = lane >> 2;
          uint32_t g32 = lane & 3u;
          uint32_t w0 = w->q_lo[(size_t)slab * 64u + 2u * lane];
          uint32_t w1 = w->q_lo[(size_t)slab * 64u + 2u * lane + 1u];
          uint32_t qhs = w->q_hi_sgn[(size_t)slab * 32u + lane];
          uint32_t z = qhs & 0xFFFFu;
          const uint16_t* xg = xb + k128 * 128u + g32 * 32u;
          float ax = acc_x[rn][g32], ay = acc_y[rn][g32];
          for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t idx = laneq_get5_u32(w0, w1, z, j);
            float sgn = ((qhs >> (16u + j)) & 1u) ? -1.0f : 1.0f;
            ax = fmaf(c0[idx] * sgn, laneq_bf16_to_f32(xg[2u * j]), ax);
            ay = fmaf(c1[idx] * sgn, laneq_bf16_to_f32(xg[2u * j + 1u]), ay);
          }
          acc_x[rn][g32] = ax;
          acc_y[rn][g32] = ay;
        }
      }
      for (uint32_t rn = 0; rn < 8u; ++rn) {
        float s0 = acc_x[rn][0] + acc_y[rn][0];
        float s1 = acc_x[rn][1] + acc_y[rn][1];
        float s2 = acc_x[rn][2] + acc_y[rn][2];
        float s3 = acc_x[rn][3] + acc_y[rn][3];
        float total = (s0 + s1) + (s2 + s3);
        uint32_t r = n8 * 8u + rn;
        yb[r] = total * w->row_scale[r];
      }
    }
  }
  return 0;
}

int laneq3p0_w13_swiglu_oracle(
    const LaneQ3p0Packed* w1, const LaneQ3p0Packed* w3,
    const uint16_t* x_bf16, const float* route_w, uint32_t B,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16) {
  if (!w1 || !w3 || !x_bf16 || !route_w || !act_bf16) return -1;
  if (w1->N != w3->N || w1->K != w3->K) return -2;
  size_t total = (size_t)B * w1->N;
  float* g_buf = (float*)malloc(total * sizeof(float));
  float* u_buf = (float*)malloc(total * sizeof(float));
  if (!g_buf || !u_buf) { free(g_buf); free(u_buf); return -3; }
  int rc1 = laneq3p0_gemm_bf16_oracle(w1, x_bf16, B, g_buf);
  int rc3 = laneq3p0_gemm_bf16_oracle(w3, x_bf16, B, u_buf);
  if (rc1 == 0 && rc3 == 0) {
    laneq_apply_swiglu_bf16(g_buf, u_buf, route_w, B, w1->N, clamp_limit, apply_act_quant, act_bf16);
  }
  free(g_buf);
  free(u_buf);
  return (rc1 != 0) ? rc1 : rc3;
}

static inline float exl3_mcg_f32(uint32_t state) {
  uint32_t x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  float lo = laneq_fp16_to_f32((uint16_t)(x & 0xFFFFu));
  float hi = laneq_fp16_to_f32((uint16_t)(x >> 16));
  return laneq_fp16_to_f32(laneq_f32_to_fp16(lo + hi));
}

int laneq_exl3_rotate_in_f16_oracle(
    const uint16_t* x_bf16, const uint16_t* suh, uint32_t B, uint32_t K, uint16_t* x_rot_f16) {
  if (!x_bf16 || !suh || !x_rot_f16 || K == 0u || (K & 127u) != 0u) return -1;
  const float inv = 0.08838834764831845f;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* xb = x_bf16 + (size_t)b * K;
    uint16_t* ob = x_rot_f16 + (size_t)b * K;
    for (uint32_t blk = 0; blk < K / 128u; ++blk) {
      float v[128];
      for (uint32_t i = 0; i < 128u; ++i) {
        v[i] = laneq_bf16_to_f32(xb[blk * 128u + i]) * laneq_fp16_to_f32(suh[blk * 128u + i]);
      }
      fwht128_f32_inplace(v);
      for (uint32_t i = 0; i < 128u; ++i) ob[blk * 128u + i] = laneq_f32_to_fp16(v[i] * inv);
    }
  }
  return 0;
}

int laneq_exl3_k64_raw_gemm_f16_oracle(
    const uint32_t* trellis_k64, uint32_t N, uint32_t K,
    const uint16_t* x_rot_f16, uint32_t B, float* sums_f32) {
  if (!trellis_k64 || !x_rot_f16 || !sums_f32 || N == 0u || K == 0u || (N & 15u) != 0u || (K & 63u) != 0u) {
    return -1;
  }
  uint32_t n_k64 = K / 64u, n_n16 = N / 16u;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* xr = x_rot_f16 + (size_t)b * K;
    float* sums = sums_f32 + (size_t)b * N;
    for (uint32_t n16 = 0; n16 < n_n16; ++n16) {
      float lo_a[8][4], hi_a[8][4];
      memset(lo_a, 0, sizeof(lo_a));
      memset(hi_a, 0, sizeof(hi_a));
      for (uint32_t kb = 0; kb < n_k64; ++kb) {
        const uint32_t* unit = trellis_k64 + ((size_t)n16 * n_k64 + kb) * 80u;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
          uint32_t p = (20u * lane + 626u) % 640u;
          uint32_t u0 = p >> 5u, u1 = (u0 + 1u == 20u) ? 0u : (u0 + 1u);
          uint32_t off = p & 31u, sh32 = 32u - off, sh30 = 30u - off;
          uint32_t row_lo = 2u * (lane & 3u), col_lo = lane >> 2u, g = lane & 3u;
          float la = lo_a[col_lo][g], ha = hi_a[col_lo][g];
          for (uint32_t c = 0; c < 4u; ++c) {
            uint32_t aw = unit[u0 * 4u + c], bw = unit[u1 * 4u + c];
            uint32_t head = (off == 0u) ? aw : ((aw << off) | (bw >> sh32));
            uint32_t tail = (off <= 30u) ? ((head << 2u) | (bw >> sh30)) : (bw << (off - 30u));
            uint32_t k0 = kb * 64u + c * 16u + row_lo, k8 = k0 + 8u;
            float x0 = laneq_fp16_to_f32(xr[k0]),      x1 = laneq_fp16_to_f32(xr[k0 + 1u]);
            float x2 = laneq_fp16_to_f32(xr[k8]),      x3 = laneq_fp16_to_f32(xr[k8 + 1u]);
            la = fmaf(exl3_mcg_f32((head >> 16u) & 0xFFFFu), x0, la);
            la = fmaf(exl3_mcg_f32((head >> 13u) & 0xFFFFu), x1, la);
            la = fmaf(exl3_mcg_f32((head >> 11u) & 0xFFFFu), x2, la);
            la = fmaf(exl3_mcg_f32((head >>  8u) & 0xFFFFu), x3, la);
            ha = fmaf(exl3_mcg_f32((head >>  6u) & 0xFFFFu), x0, ha);
            ha = fmaf(exl3_mcg_f32((head >>  3u) & 0xFFFFu), x1, ha);
            ha = fmaf(exl3_mcg_f32((head >>  1u) & 0xFFFFu), x2, ha);
            ha = fmaf(exl3_mcg_f32(tail & 0xFFFFu), x3, ha);
          }
          lo_a[col_lo][g] = la;
          hi_a[col_lo][g] = ha;
        }
      }
      for (uint32_t col = 0; col < 8u; ++col) {
        sums[n16 * 16u + col]     = (lo_a[col][0] + lo_a[col][1]) + (lo_a[col][2] + lo_a[col][3]);
        sums[n16 * 16u + col + 8] = (hi_a[col][0] + hi_a[col][1]) + (hi_a[col][2] + hi_a[col][3]);
      }
    }
  }
  return 0;
}

int laneq_exl3_rotate_out_f32_oracle(
    const float* sums, const uint16_t* svh, uint32_t B, uint32_t N, float* y_f32) {
  if (!sums || !svh || !y_f32 || N == 0u || (N & 127u) != 0u) return -1;
  const float inv = 0.08838834764831845f;
  for (uint32_t b = 0; b < B; ++b) {
    const float* sb = sums + (size_t)b * N;
    float* yb = y_f32 + (size_t)b * N;
    for (uint32_t blk = 0; blk < N / 128u; ++blk) {
      float v[128];
      memcpy(v, sb + blk * 128u, sizeof(v));
      fwht128_f32_inplace(v);
      for (uint32_t i = 0; i < 128u; ++i) {
        yb[blk * 128u + i] = (v[i] * inv) * laneq_fp16_to_f32(svh[blk * 128u + i]);
      }
    }
  }
  return 0;
}

int laneq_exl3_swiglu_prerotate_f16_oracle(
    const float* w1_sums, const float* w3_sums,
    const uint16_t* w1_svh, const uint16_t* w3_svh, const uint16_t* w2_suh,
    const float* route_w, uint32_t B, uint32_t N,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_rot_f16) {
  if (!w1_sums || !w3_sums || !w1_svh || !w3_svh || !w2_suh || !route_w || !act_rot_f16 ||
      N == 0u || (N & 127u) != 0u) return -1;
  size_t total = (size_t)B * N;
  float* g_f32 = (float*)malloc(total * sizeof(float));
  float* u_f32 = (float*)malloc(total * sizeof(float));
  uint16_t* act_bf16 = (uint16_t*)malloc(total * sizeof(uint16_t));
  if (!g_f32 || !u_f32 || !act_bf16) { free(g_f32); free(u_f32); free(act_bf16); return -3; }
  int rc = laneq_exl3_rotate_out_f32_oracle(w1_sums, w1_svh, B, N, g_f32);
  if (rc == 0) rc = laneq_exl3_rotate_out_f32_oracle(w3_sums, w3_svh, B, N, u_f32);
  if (rc == 0) {
    laneq_apply_swiglu_bf16(g_f32, u_f32, route_w, B, N, clamp_limit, apply_act_quant, act_bf16);
    rc = laneq_exl3_rotate_in_f16_oracle(act_bf16, w2_suh, B, N, act_rot_f16);
  }
  free(act_bf16);
  free(u_f32);
  free(g_f32);
  return rc;
}

int laneq_exl3_k64_gemm_bf16_oracle(
    const uint32_t* trellis_k64, const uint16_t* suh, const uint16_t* svh,
    uint32_t N, uint32_t K, const uint16_t* x_bf16, uint32_t B, float* y_f32) {
  if (!trellis_k64 || !suh || !svh || !x_bf16 || !y_f32 || N == 0u || K == 0u ||
      (N & 127u) != 0u || (K & 127u) != 0u) return -1;
  uint16_t* x_rot = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* sums = (float*)malloc((size_t)B * N * sizeof(float));
  if (!x_rot || !sums) { free(x_rot); free(sums); return -3; }
  int rc = laneq_exl3_rotate_in_f16_oracle(x_bf16, suh, B, K, x_rot);
  if (rc == 0) rc = laneq_exl3_k64_raw_gemm_f16_oracle(trellis_k64, N, K, x_rot, B, sums);
  if (rc == 0) rc = laneq_exl3_rotate_out_f32_oracle(sums, svh, B, N, y_f32);
  free(sums);
  free(x_rot);
  return rc;
}
