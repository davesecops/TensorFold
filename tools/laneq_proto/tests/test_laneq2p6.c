// TDD test suite for LaneQ-2.6 (2.626 bpw Speed Tier).
// Tests public seams: pack/unpack round-trip, independent naive direct-search equality,
// residual selection & ordering, exact effective bpw, Metal-order BF16 GEMV & SwiGLU oracles,
// and error/invalid-argument guards.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../laneq_codec.h"

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                        \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
      g_fails++;                                                                     \
    }                                                                                \
  } while (0)

static uint64_t xorshift64(uint64_t* s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *s = x;
  return x;
}

static void naive_encode_laneq2p6_block(
    const double w32[32], uint8_t out_idx[16], uint8_t* out_mode, double out_recon[32]) {
  uint32_t tab[32];
  float coeff[16];
  laneq2p6_get_table_u32(tab);
  laneq2p6_get_coeff_f32(coeff);

  double c0[32], c1[32];
  for (int i = 0; i < 32; ++i) {
    c0[i] = laneq_fp16_to_f64((uint16_t)(tab[i] & 0xFFFFu));
    c1[i] = laneq_fp16_to_f64((uint16_t)(tab[i] >> 16));
  }

  double best_blk_err = INFINITY;
  uint8_t best_m = 0;
  uint8_t best_i[16];
  memset(best_i, 0, sizeof(best_i));

  for (int m = 0; m < 16; ++m) {
    double sc = (double)coeff[m];
    double blk_err = 0.0;
    uint8_t cur_i[16];
    for (int p = 0; p < 16; ++p) {
      double x0 = w32[2 * p], x1 = w32[2 * p + 1];
      double best_pe = INFINITY;
      uint8_t best_k = 0;
      for (int k = 0; k < 32; ++k) {
        double d0 = x0 - c0[k] * sc;
        double d1 = x1 - c1[k] * sc;
        double e = d0 * d0 + d1 * d1;
        if (e < best_pe) {
          best_pe = e;
          best_k = (uint8_t)k;
        }
      }
      cur_i[p] = best_k;
      blk_err += best_pe;
    }
    if (blk_err < best_blk_err) {
      best_blk_err = blk_err;
      best_m = (uint8_t)m;
      memcpy(best_i, cur_i, 16);
    }
  }

  *out_mode = best_m;
  memcpy(out_idx, best_i, 16);
  double sc = (double)coeff[best_m];
  for (int p = 0; p < 16; ++p) {
    out_recon[2 * p] = c0[best_i[p]] * sc;
    out_recon[2 * p + 1] = c1[best_i[p]] * sc;
  }
}

static void test_laneq2p6_invalid_args(void) {
  uint8_t w[64] = {0};
  uint8_t s[4] = {120, 120, 120, 120};
  LaneQ2p6Packed p;
  memset(&p, 0, sizeof(p));
  CHECK(laneq2p6_pack_mxfp4(w, s, 7, 128, 1, &p) != 0, "N not multiple of 8 must fail");
  CHECK(laneq2p6_pack_mxfp4(w, s, 8, 64, 1, &p) != 0, "K not multiple of 128 must fail");
  CHECK(laneq2p6_pack_mxfp4(w, s, 8, 8320, 1, &p) != 0, "K > 8192 must fail (13-bit K field)");
  CHECK(laneq2p6_pack_mxfp4(NULL, s, 8, 128, 1, &p) != 0, "NULL weight must fail");
  CHECK(laneq2p6_pack_mxfp4(w, s, 8, 128, 1, NULL) != 0, "NULL out must fail");
}

static void test_laneq2p6_pack_unpack_and_residuals(void) {
  const uint32_t N = 32;
  const uint32_t K = 256;
  uint8_t* wp = (uint8_t*)malloc((size_t)N * (K / 2));
  uint8_t* sc = (uint8_t*)malloc((size_t)N * (K / 32));
  double* ref = (double*)malloc((size_t)N * K * sizeof(double));
  double* rec = (double*)malloc((size_t)N * K * sizeof(double));

  uint64_t rng = 0x123456789ABCDEF0ull;
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) sc[i] = (uint8_t)(120 + (xorshift64(&rng) & 1u));
  // Inject outlier block to exercise sparse residual path
  sc[3 * (K / 32) + 2] = 127;
  wp[3 * (K / 2) + 32 + 5] = 0x77;

  CHECK(laneq_dequant_mxfp4_f64(wp, sc, N, K, ref) == 0, "native mxfp4 dequant");

  LaneQ2p6Packed p1, p4;
  memset(&p1, 0, sizeof(p1));
  memset(&p4, 0, sizeof(p4));
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 1, &p1) == 0, "laneq2p6 pack 1T");
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 4, &p4) == 0, "laneq2p6 pack 4T");

  CHECK(p1.num_slabs == p4.num_slabs, "num_slabs deterministic");
  CHECK(p1.num_res == p4.num_res && p1.num_res > 0, "num_res deterministic and > 0");
  CHECK(memcmp(p1.qw, p4.qw, p1.num_slabs * 64 * sizeof(uint32_t)) == 0, "qw deterministic");
  CHECK(memcmp(p1.tails, p4.tails, p1.num_slabs * 32 * sizeof(uint16_t)) == 0, "tails deterministic");
  CHECK(memcmp(p1.tags, p4.tags, p1.num_slabs * 16) == 0, "tags deterministic");
  CHECK(memcmp(p1.res_offsets, p4.res_offsets, (N / 8 + 1) * sizeof(uint32_t)) == 0, "res_offsets deterministic");
  CHECK(memcmp(p1.res_entries, p4.res_entries, p1.num_res * sizeof(uint32_t)) == 0, "res_entries deterministic");

  CHECK(laneq2p6_unpack_f64(&p1, rec) == 0, "laneq2p6 unpack f64");

  double* base_only = (double*)malloc((size_t)N * K * sizeof(double));
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t g = 0; g < K / 32; ++g) {
      uint8_t idx[16], mode;
      naive_encode_laneq2p6_block(ref + (size_t)r * K + g * 32, idx, &mode, base_only + (size_t)r * K + g * 32);
      uint32_t n8 = r >> 3, rn = r & 7u, k128 = g >> 2, g32 = g & 3u;
      uint32_t slab = n8 * (K / 128) + k128;
      uint32_t lane = (rn << 2) | g32;
      uint8_t tag_byte = p1.tags[slab * 16 + (lane >> 1)];
      uint8_t got_mode = (lane & 1u) ? (tag_byte >> 4) : (tag_byte & 0xFu);
      CHECK(got_mode == mode, "mode mismatch at r=%u g=%u", r, g);
    }
  }

  for (uint32_t n8 = 0; n8 < N / 8; ++n8) {
    uint32_t b = p1.res_offsets[n8], e = p1.res_offsets[n8 + 1];
    CHECK(b <= e && e <= p1.num_res, "valid res_offsets range");
    int prev_key = -1;
    for (uint32_t i = b; i < e; ++i) {
      uint32_t ent = p1.res_entries[i];
      uint32_t k = ent & 0x1FFFu;
      uint32_t rn = (ent >> 13) & 7u;
      int key = (int)(rn * K + k);
      CHECK(key > prev_key, "residual entries sorted in N8=%u", n8);
      prev_key = key;
      base_only[(size_t)(n8 * 8 + rn) * K + k] += laneq_fp16_to_f64((uint16_t)(ent >> 16));
    }
  }

  double max_diff = 0.0;
  for (size_t i = 0; i < (size_t)N * K; ++i) {
    double d = fabs(rec[i] - base_only[i]);
    if (d > max_diff) max_diff = d;
  }
  CHECK(max_diff == 0.0, "unpacked must equal naive+residuals bit-for-bit, max_diff=%g", max_diff);
  CHECK(fabs(ref[3 * K + 64 + 10] - rec[3 * K + 64 + 10]) < 1e-2, "outlier residual must heal peak");

  const uint32_t B = 4;
  uint16_t* x_bf16 = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* y_ora = (float*)malloc((size_t)B * N * sizeof(float));
  for (size_t i = 0; i < (size_t)B * K; ++i) {
    x_bf16[i] = laneq_f32_to_bf16(((float)((int)(xorshift64(&rng) % 2001) - 1000)) * 0.001f);
  }
  CHECK(laneq2p6_gemm_bf16_oracle(&p1, x_bf16, B, y_ora) == 0, "laneq2p6 gemm oracle");

  double max_gemm_err = 0.0;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t r = 0; r < N; ++r) {
      double ref_dot = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        ref_dot += (double)laneq_bf16_to_f32(x_bf16[(size_t)b * K + k]) * rec[(size_t)r * K + k];
      }
      double err = fabs((double)y_ora[(size_t)b * N + r] - ref_dot);
      if (err > max_gemm_err) max_gemm_err = err;
    }
  }
  CHECK(max_gemm_err < 1e-4, "laneq2p6 gemm oracle matches FP64 dot, max_err=%g", max_gemm_err);

  // Distinct W3 projection to verify W1 and W3 are never swapped or aliased in SwiGLU
  uint8_t* wp3 = (uint8_t*)malloc((size_t)N * (K / 2));
  uint8_t* sc3 = (uint8_t*)malloc((size_t)N * (K / 32));
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp3[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) sc3[i] = (uint8_t)(121 + (xorshift64(&rng) & 1u));
  LaneQ2p6Packed p3;
  memset(&p3, 0, sizeof(p3));
  CHECK(laneq2p6_pack_mxfp4(wp3, sc3, N, K, 2, &p3) == 0, "laneq2p6 pack distinct w3");
  float* y3_ora = (float*)malloc((size_t)B * N * sizeof(float));
  CHECK(laneq2p6_gemm_bf16_oracle(&p3, x_bf16, B, y3_ora) == 0, "laneq2p6 gemm w3 oracle");

  uint16_t* act_bf16 = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  uint16_t* act_aq   = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  float rw[4] = {0.5f, 0.25f, 0.15f, 0.10f};
  const float clamps[3] = {0.05f, 0.0f, INFINITY};
  int clamp_triggered = 0;
  for (int ci = 0; ci < 3; ++ci) {
    float cl = clamps[ci];
    CHECK(laneq2p6_w13_swiglu_oracle(&p1, &p3, x_bf16, rw, B, cl, 0u, act_bf16) == 0, "laneq2p6 swiglu oracle");
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t r = 0; r < N; ++r) {
        float g = laneq_bf16_to_f32(laneq_f32_to_bf16(y_ora[(size_t)b * N + r]));
        float u = laneq_bf16_to_f32(laneq_f32_to_bf16(y3_ora[(size_t)b * N + r]));
        if (cl > 0.0f && isfinite(cl)) {
          if (g > cl) { g = cl; clamp_triggered = 1; }
          if (u > cl) { u = cl; clamp_triggered = 1; }
          if (u < -cl) { u = -cl; clamp_triggered = 1; }
        }
        uint16_t want = laneq_f32_to_bf16((g / (1.0f + expf(-g))) * u * rw[b]);
        CHECK(act_bf16[(size_t)b * N + r] == want, "laneq2p6 swiglu mismatch (cl=%g)", cl);
      }
    }
  }
  CHECK(clamp_triggered, "laneq2p6 swiglu clamp path must be exercised");

  // Block-32 E4M3 act_quant path (default TensorFold clamp=10.0, apply_act_quant=1)
  CHECK(laneq2p6_w13_swiglu_oracle(&p1, &p3, x_bf16, rw, B, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act_aq) == 0,
        "laneq2p6 swiglu+act_quant oracle");
  uint16_t* act_ref_aq = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  laneq_apply_swiglu_bf16(y_ora, y3_ora, rw, B, N, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act_ref_aq);
  CHECK(memcmp(act_aq, act_ref_aq, (size_t)B * N * sizeof(uint16_t)) == 0,
        "laneq2p6 act_quant must match shared TensorFold E4M3 act_quant bit-for-bit");
  free(act_ref_aq); free(act_aq);

  free(act_bf16); free(y3_ora); laneq2p6_free(&p3); free(sc3); free(wp3);
  free(y_ora); free(x_bf16); free(base_only);
  free(rec); free(ref); free(sc); free(wp);
  laneq2p6_free(&p1);
  laneq2p6_free(&p4);
}

int main(void) {
  test_laneq2p6_invalid_args();
  test_laneq2p6_pack_unpack_and_residuals();
  if (g_fails == 0) {
    printf("PASS: test_laneq2p6 (all checks passed)\n");
    return 0;
  }
  fprintf(stderr, "FAIL: test_laneq2p6 (%d failures)\n", g_fails);
  return 1;
}
