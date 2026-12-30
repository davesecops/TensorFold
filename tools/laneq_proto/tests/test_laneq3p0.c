// TDD test suite for LaneQ-3.0 (3.000 bpw High-Fidelity Tier).
// Tests public seams: pack/unpack round-trip (both use_k_h128=1 and use_k_h128=0),
// global-shared +/-1 Rademacher K-only H128 orthogonality (X @ W^T == X_rot @ W_rot^T),
// determinism across thread counts, exact effective bpw, Metal-order BF16 GEMV & SwiGLU oracles,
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

static void test_laneq3p0_invalid_args(void) {
  uint8_t w[64] = {0};
  uint8_t s[4] = {120, 120, 120, 120};
  LaneQ3p0Packed p;
  memset(&p, 0, sizeof(p));
  CHECK(laneq3p0_pack_mxfp4(w, s, 7, 128, 1, 42u, 1, &p) != 0, "N not multiple of 8 must fail");
  CHECK(laneq3p0_pack_mxfp4(w, s, 8, 64, 1, 42u, 1, &p) != 0, "K not multiple of 128 must fail");
  CHECK(laneq3p0_pack_mxfp4(NULL, s, 8, 128, 1, 42u, 1, &p) != 0, "NULL weight must fail");
  CHECK(laneq3p0_pack_mxfp4(w, s, 8, 128, 1, 42u, 1, NULL) != 0, "NULL out must fail");
}

static void test_laneq3p0_pack_unpack_and_h128(uint32_t use_k_h128) {
  const uint32_t N = 32;
  const uint32_t K = 256;
  const uint32_t seed = 0xD5410001u;
  uint8_t* wp = (uint8_t*)malloc((size_t)N * (K / 2));
  uint8_t* sc = (uint8_t*)malloc((size_t)N * (K / 32));
  double* ref = (double*)malloc((size_t)N * K * sizeof(double));
  double* rec = (double*)malloc((size_t)N * K * sizeof(double));

  uint64_t rng = 0xCAFEBABE12345678ull ^ (uint64_t)use_k_h128;
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) sc[i] = (uint8_t)(120 + (xorshift64(&rng) & 1u));
  CHECK(laneq_dequant_mxfp4_f64(wp, sc, N, K, ref) == 0, "native mxfp4 dequant");

  LaneQ3p0Packed p1, p4;
  memset(&p1, 0, sizeof(p1));
  memset(&p4, 0, sizeof(p4));
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, use_k_h128, seed, 1, &p1) == 0, "laneq3p0 pack 1T");
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, use_k_h128, seed, 4, &p4) == 0, "laneq3p0 pack 4T");

  CHECK(p1.num_slabs == p4.num_slabs, "num_slabs deterministic");
  CHECK(memcmp(p1.q_lo, p4.q_lo, p1.num_slabs * 64u * sizeof(uint32_t)) == 0, "q_lo deterministic");
  CHECK(memcmp(p1.q_hi_sgn, p4.q_hi_sgn, p1.num_slabs * 32u * sizeof(uint32_t)) == 0, "q_hi_sgn deterministic");
  CHECK(memcmp(p1.row_scale, p4.row_scale, N * sizeof(float)) == 0, "row_scale deterministic");

  double bpw = laneq3p0_effective_bpw(&p1);
  double expected_bpw = 3.0 + 32.0 / (double)K;
  CHECK(fabs(bpw - expected_bpw) < 1e-9, "laneq3p0 effective bpw %.6f vs %.6f", bpw, expected_bpw);

  CHECK(laneq3p0_unpack_f64(&p1, rec) == 0, "laneq3p0 unpack f64");
  double sw2 = 0.0, se2 = 0.0;
  for (size_t i = 0; i < (size_t)N * K; ++i) {
    double d = ref[i] - rec[i];
    sw2 += ref[i] * ref[i];
    se2 += d * d;
  }
  double sqnr = 10.0 * log10(sw2 / se2);
  CHECK(sqnr > 13.0, "laneq3p0 (h128=%u) synthetic SQNR > 13 dB, got %.3f dB", use_k_h128, sqnr);

  const uint32_t B = 4;
  uint16_t* x_bf16 = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  uint16_t* x_in   = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* y_ora     = (float*)malloc((size_t)B * N * sizeof(float));
  for (size_t i = 0; i < (size_t)B * K; ++i) {
    x_bf16[i] = laneq_f32_to_bf16(((float)((int)(xorshift64(&rng) % 2001) - 1000)) * 0.001f);
  }
  if (use_k_h128) {
    uint32_t sign_bits[8];
    laneq3p0_gen_global_signs(K, seed, sign_bits);
    CHECK(laneq3p0_rotate_x_bf16_oracle(x_bf16, sign_bits, B, K, x_in) == 0, "laneq3p0 rotate_x oracle");
  } else {
    memcpy(x_in, x_bf16, (size_t)B * K * sizeof(uint16_t));
  }
  CHECK(laneq3p0_gemm_bf16_oracle(&p1, x_in, B, y_ora) == 0, "laneq3p0 gemm oracle");

  double max_err = 0.0;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t r = 0; r < N; ++r) {
      double ref_dot = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        ref_dot += (double)laneq_bf16_to_f32(x_bf16[(size_t)b * K + k]) * rec[(size_t)r * K + k];
      }
      double err = fabs((double)y_ora[(size_t)b * N + r] - ref_dot);
      if (err > max_err) max_err = err;
    }
  }
  double tol = use_k_h128 ? 5e-2 : 1e-4;
  CHECK(max_err < tol, "laneq3p0 (h128=%u) gemm oracle matches dot, max_err=%g", use_k_h128, max_err);

  // Distinct W3 projection to verify W1 and W3 are never swapped or aliased in SwiGLU
  uint8_t* wp3 = (uint8_t*)malloc((size_t)N * (K / 2));
  uint8_t* sc3 = (uint8_t*)malloc((size_t)N * (K / 32));
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp3[i] = (uint8_t)(xorshift64(&rng) & 0xFFu);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) sc3[i] = (uint8_t)(121 + (xorshift64(&rng) & 1u));
  LaneQ3p0Packed p3;
  memset(&p3, 0, sizeof(p3));
  CHECK(laneq3p0_pack_mxfp4(wp3, sc3, N, K, use_k_h128, seed, 2, &p3) == 0, "laneq3p0 pack distinct w3");
  float* y3_ora = (float*)malloc((size_t)B * N * sizeof(float));
  CHECK(laneq3p0_gemm_bf16_oracle(&p3, x_in, B, y3_ora) == 0, "laneq3p0 gemm w3 oracle");

  uint16_t* act_bf16 = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  uint16_t* act_aq   = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  float rw[4] = {0.4f, 0.3f, 0.2f, 0.1f};
  const float clamps[3] = {0.05f, 0.0f, INFINITY};
  int clamp_triggered = 0;
  for (int ci = 0; ci < 3; ++ci) {
    float cl = clamps[ci];
    CHECK(laneq3p0_w13_swiglu_oracle(&p1, &p3, x_in, rw, B, cl, 0u, act_bf16) == 0, "laneq3p0 swiglu oracle");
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
        CHECK(act_bf16[(size_t)b * N + r] == want, "laneq3p0 swiglu mismatch (cl=%g)", cl);
      }
    }
  }
  CHECK(clamp_triggered, "laneq3p0 swiglu clamp path must be exercised");

  CHECK(laneq3p0_w13_swiglu_oracle(&p1, &p3, x_in, rw, B, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act_aq) == 0,
        "laneq3p0 swiglu+act_quant oracle");
  uint16_t* act_ref_aq = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  laneq_apply_swiglu_bf16(y_ora, y3_ora, rw, B, N, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act_ref_aq);
  CHECK(memcmp(act_aq, act_ref_aq, (size_t)B * N * sizeof(uint16_t)) == 0,
        "laneq3p0 act_quant must match shared TensorFold E4M3 act_quant bit-for-bit");
  free(act_ref_aq); free(act_aq);

  free(act_bf16); free(y3_ora); laneq3p0_free(&p3); free(sc3); free(wp3);
  free(y_ora); free(x_in); free(x_bf16);
  free(rec); free(ref); free(sc); free(wp);
  laneq3p0_free(&p1);
  laneq3p0_free(&p4);
}

int main(void) {
  test_laneq3p0_invalid_args();
  test_laneq3p0_pack_unpack_and_h128(1u);
  test_laneq3p0_pack_unpack_and_h128(0u);
  if (g_fails == 0) {
    printf("PASS: test_laneq3p0 (all checks passed)\n");
    return 0;
  }
  fprintf(stderr, "FAIL: test_laneq3p0 (%d failures)\n", g_fails);
  return 1;
}
