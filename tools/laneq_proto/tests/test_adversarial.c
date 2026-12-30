// Adversarial boundary, edge-case, EXL3 K64 repack, and mutation-erosion tests
// for LaneQ-2.6, LaneQ-3.0, EXL3 K64 repacker, and MXFP4 baseline oracle.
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

static uint64_t rng_next(uint64_t* s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *s = x;
  return x;
}

// 1. All-zero matrix, single non-zero row, and extreme exponents (outside fast LUT [108..132])
static void test_zero_and_extreme_exponents(void) {
  const uint32_t N = 16, K = 128;
  uint8_t* wp = (uint8_t*)calloc((size_t)N * (K / 2), 1);
  uint8_t* sc = (uint8_t*)malloc((size_t)N * (K / 32));
  memset(sc, 120, (size_t)N * (K / 32));

  // Case A: All-zero matrix must pack/unpack cleanly with zero NaN/Inf
  LaneQ2p6Packed p26;
  LaneQ3p0Packed p30;
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 2, &p26) == 0, "all-zero laneq2p6 pack");
  CHECK(p26.num_res == 0u, "all-zero laneq2p6 must emit zero residuals (got %u)", p26.num_res);
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) == 0, "all-zero laneq3p0 pack");
  double rec26[16 * 128], rec30[16 * 128];
  CHECK(laneq2p6_unpack_f64(&p26, rec26) == 0, "all-zero laneq2p6 unpack");
  CHECK(laneq3p0_unpack_f64(&p30, rec30) == 0, "all-zero laneq3p0 unpack");
  double max26 = 0.0, max30 = 0.0;
  for (int i = 0; i < 16 * 128; ++i) {
    CHECK(isfinite(rec26[i]) && isfinite(rec30[i]), "all-zero finite");
    if (fabs(rec26[i]) > max26) max26 = fabs(rec26[i]);
    if (fabs(rec30[i]) > max30) max30 = fabs(rec30[i]);
  }
  CHECK(max30 == 0.0, "all-zero laneq3p0 exact zero, got %g", max30);
  // [P3-2] LaneQ-2.6 LUT has no (0,0) centroid; bound and assert its exact analytical non-zero floor.
  uint32_t tab26[32];
  float coeff26[16];
  laneq2p6_get_table_u32(tab26);
  laneq2p6_get_coeff_f32(coeff26);
  double min_c2 = INFINITY, floor26 = 0.0, min_sc = INFINITY;
  for (int m = 0; m < 16; ++m) if (fabs((double)coeff26[m]) < min_sc) min_sc = fabs((double)coeff26[m]);
  for (int k = 0; k < 32; ++k) {
    double c0 = laneq_fp16_to_f64((uint16_t)(tab26[k] & 0xFFFFu));
    double c1 = laneq_fp16_to_f64((uint16_t)(tab26[k] >> 16));
    double e = c0 * c0 + c1 * c1;
    if (e < min_c2) {
      min_c2 = e;
      floor26 = (fabs(c0) > fabs(c1) ? fabs(c0) : fabs(c1)) * min_sc;
    }
  }
  CHECK(fabs(max26 - floor26) <= 1e-12 && max26 < 2e-3,
        "all-zero laneq2p6 floor mismatch: got %.9g expected %.9g", max26, floor26);
  laneq2p6_free(&p26);
  laneq3p0_free(&p30);

  // Case A2: Ultra-tiny sub-threshold UE8M0 exponent eb=0 (2^-127) must never overflow float inv_rms to NaN/Inf
  memset(wp, 0x77, (size_t)N * (K / 2));
  memset(sc, 0, (size_t)N * (K / 32));
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) == 0, "tiny-exp eb=0 laneq3p0 pack");
  CHECK(laneq3p0_unpack_f64(&p30, rec30) == 0, "tiny-exp eb=0 laneq3p0 unpack");
  double max_tiny = 0.0;
  for (uint32_t r = 0; r < N; ++r) {
    CHECK(isfinite(p30.row_scale[r]) && p30.row_scale[r] > 0.0f, "tiny-exp row_scale finite > 0");
  }
  for (int i = 0; i < 16 * 128; ++i) {
    CHECK(isfinite(rec30[i]), "tiny-exp eb=0 laneq3p0 finite");
    if (fabs(rec30[i]) > max_tiny) max_tiny = fabs(rec30[i]);
  }
  CHECK(max_tiny > 0.0, "tiny-exp eb=0 laneq3p0 non-zero");
  laneq3p0_free(&p30);

  // Case A3 [P2-6]: Invalid MXFP4 scale 255 MUST fail closed in both packers & MXFP4 oracle
  memset(wp, 0x22, (size_t)N * (K / 2));
  memset(sc, 120, (size_t)N * (K / 32));
  sc[3] = 255u;
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 2, &p26) != 0, "scale 255 must fail laneq2p6 pack");
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) != 0, "scale 255 must fail laneq3p0 pack");
  {
    uint16_t dummy_x[128] = {0};
    float dummy_y[16] = {0};
    CHECK(laneq_mxfp4_gemm_bf16_oracle(wp, sc, N, K, dummy_x, 1u, dummy_y) != 0,
          "scale 255 must fail mxfp4 oracle");
  }

  // Case A4 [P2-6]: Scale 141 overflows FP16 residual (>65504) -> LaneQ-2.6 MUST fail closed
  memset(wp, 0x77, (size_t)N * (K / 2));
  memset(sc, 120, (size_t)N * (K / 32));
  sc[1] = 141u;
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 2, &p26) != 0, "scale 141 FP16 residual overflow must fail laneq2p6 pack");

  // Case A5 [P2-6]: Scale 249 in LaneQ-3.0 MUST stay finite via double-precision FWHT; scale 254 (FP32 row_scale Inf) MUST fail closed
  memset(wp, 0x77, (size_t)N * (K / 2));
  memset(sc, 249, (size_t)N * (K / 32));
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) == 0, "scale 249 laneq3p0 double-FWHT pack must succeed");
  CHECK(laneq3p0_unpack_f64(&p30, rec30) == 0, "scale 249 laneq3p0 unpack");
  for (uint32_t r = 0; r < N; ++r) {
    CHECK(isfinite(p30.row_scale[r]) && p30.row_scale[r] > 0.0f, "scale 249 row_scale finite");
  }
  for (int i = 0; i < 16 * 128; ++i) CHECK(isfinite(rec30[i]), "scale 249 unpacked finite");
  laneq3p0_free(&p30);

  memset(sc, 254, (size_t)N * (K / 32));
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) != 0, "scale 254 unrepresentable FP32 row_scale must fail laneq3p0 pack");

  // Case A6 [P3-1]: uint32 slab count overflow (N=K=2,097,152 -> 262144*16384 = 2^32 wraps to 0 in u32) MUST fail before alloc
  CHECK(laneq3p0_pack_mxfp4(wp, sc, 2097152u, 2097152u, 1, 7u, 1, &p30) != 0,
        "laneq3p0 N=K=2097152 slab overflow must fail closed");

  // Case B: Extreme exponents e=90 (tiny) and e=140 (outside [108..132] LUT -> triggers exact fallback)
  uint64_t rng = 0x9988112233445566ull;
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
  for (uint32_t r = 0; r < N; ++r) {
    for (uint32_t g = 0; g < K / 32; ++g) {
      sc[r * (K / 32) + g] = (r == 0) ? 90u : (r == 1 ? 140u : 120u);
    }
  }
  CHECK(laneq2p6_pack_mxfp4(wp, sc, N, K, 2, &p26) == 0, "extreme-exp laneq2p6 pack");
  CHECK(laneq3p0_pack_mxfp4(wp, sc, N, K, 1, 7u, 2, &p30) == 0, "extreme-exp laneq3p0 pack");
  CHECK(laneq2p6_unpack_f64(&p26, rec26) == 0, "extreme-exp laneq2p6 unpack");
  CHECK(laneq3p0_unpack_f64(&p30, rec30) == 0, "extreme-exp laneq3p0 unpack");
  for (int i = 0; i < 16 * 128; ++i) {
    CHECK(isfinite(rec26[i]) && isfinite(rec30[i]), "extreme-exp finite");
  }
  // Row 1 has huge magnitude (2^13), so LaneQ-2.6 residual list MUST fire and bound peak error!
  CHECK(p26.num_res > 0, "extreme-exp row 1 must trigger residuals");

  // Case C: Mutation/erosion check — corrupting 1 bit in packed planes MUST alter unpacked output
  double rec26_mut[16 * 128], rec30_mut[16 * 128];
  p26.qw[0] ^= 1u;
  laneq2p6_unpack_f64(&p26, rec26_mut);
  int diff26 = (memcmp(rec26, rec26_mut, sizeof(rec26)) != 0);
  CHECK(diff26, "erosion check: flipping qw bit must change LaneQ-2.6 unpack");
  p26.qw[0] ^= 1u;

  p30.q_hi_sgn[0] ^= (1u << 16);
  laneq3p0_unpack_f64(&p30, rec30_mut);
  int diff30 = (memcmp(rec30, rec30_mut, sizeof(rec30)) != 0);
  CHECK(diff30, "erosion check: flipping antipodal sign bit must change LaneQ-3.0 unpack");
  p30.q_hi_sgn[0] ^= (1u << 16);

  laneq2p6_free(&p26);
  laneq3p0_free(&p30);
  free(sc);
  free(wp);
}

// 2. Verify EXL3 2.5 bpw K64-interleaved repack preserves every 16-bit circular state bit-for-bit!
static void test_exl3_k64_repack_exact(void) {
  const uint32_t K = 128, N = 32;
  const uint32_t tiles_k = K / 16u, tiles_n = N / 16u;
  uint16_t* tr_kn = (uint16_t*)malloc((size_t)tiles_k * tiles_n * 40u * sizeof(uint16_t));
  uint32_t* tr_k64 = (uint32_t*)malloc((size_t)tiles_n * (K / 64u) * 80u * sizeof(uint32_t));
  uint64_t rng = 0xDEADBEEFCAFEBABEull;
  for (size_t i = 0; i < (size_t)tiles_k * tiles_n * 40u; ++i) {
    tr_kn[i] = (uint16_t)(rng_next(&rng) & 0xFFFFu);
  }
  CHECK(laneq_exl3_repack_to_k64(tr_kn, K, N, tr_k64) == 0, "exl3 k64 repack");

  // Verify every (tn, kb, c, lane, j) extracted by baseline_kernels.metal's circular shift math
  // equals the direct 640-bit ring bit-extraction from tr_kn!
  for (uint32_t tn = 0; tn < tiles_n; ++tn) {
    for (uint32_t kb = 0; kb < K / 64u; ++kb) {
      const uint32_t* unit = tr_k64 + ((size_t)tn * (K / 64u) + kb) * 80u;
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        uint32_t p = (20u * lane + 626u) % 640u;
        uint32_t u0 = p >> 5u;
        uint32_t u1 = (u0 + 1u == 20u) ? 0u : (u0 + 1u);
        uint32_t off = p & 31u;
        uint32_t sh32 = 32u - off;
        uint32_t sh30 = 30u - off;
        for (uint32_t c = 0; c < 4u; ++c) {
          uint32_t tk = kb * 4u + c;
          const uint16_t* tile = tr_kn + ((size_t)tk * tiles_n + tn) * 40u;
          uint32_t aw = unit[u0 * 4u + c];
          uint32_t bw = unit[u1 * 4u + c];
          uint32_t head = (off == 0u) ? aw : ((aw << off) | (bw >> sh32));
          uint32_t tail = (off <= 30u) ? ((head << 2u) | (bw >> sh30)) : (bw << (off - 30u));
          uint32_t got[8] = {
            (head >> 16u) & 0xFFFFu, (head >> 13u) & 0xFFFFu,
            (head >> 11u) & 0xFFFFu, (head >>  8u) & 0xFFFFu,
            (head >>  6u) & 0xFFFFu, (head >>  3u) & 0xFFFFu,
            (head >>  1u) & 0xFFFFu, tail & 0xFFFFu
          };
          for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t pos = lane * 8u + j;
            uint32_t end = ((pos + 1u) * 5u - ((pos + 1u) & 1u)) >> 1;
            uint32_t st = (end + 640u - 16u) % 640u;
            uint32_t wi = st >> 5u, bo = st & 31u;
            uint32_t wn = (wi + 1u == 20u) ? 0u : (wi + 1u);
            uint32_t lo = (uint32_t)tile[2u * wi] | ((uint32_t)tile[2u * wi + 1u] << 16);
            uint32_t want;
            if (bo <= 16u) {
              want = (lo >> (16u - bo)) & 0xFFFFu;
            } else {
              uint32_t hi = (uint32_t)tile[2u * wn] | ((uint32_t)tile[2u * wn + 1u] << 16);
              want = ((lo << (bo - 16u)) | (hi >> (48u - bo))) & 0xFFFFu;
            }
            CHECK(got[j] == want, "exl3 state mismatch tn=%u kb=%u c=%u lane=%u j=%u: got %04x want %04x",
                  tn, kb, c, lane, j, got[j], want);
          }
        }
      }
    }
  }
  free(tr_k64);
  free(tr_kn);
}

// 3. Verify MXFP4 oracle matches exact FP64 matmul
static void test_mxfp4_oracle_vs_fp64(void) {
  const uint32_t N = 32, K = 256, B = 4;
  uint8_t* wp = (uint8_t*)malloc((size_t)N * (K / 2));
  uint8_t* sc = (uint8_t*)malloc((size_t)N * (K / 32));
  double* w64 = (double*)malloc((size_t)N * K * sizeof(double));
  uint16_t* x = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* y = (float*)malloc((size_t)B * N * sizeof(float));

  uint64_t rng = 0x55AA55AA11223344ull;
  for (size_t i = 0; i < (size_t)N * (K / 2); ++i) wp[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
  for (size_t i = 0; i < (size_t)N * (K / 32); ++i) sc[i] = (uint8_t)(118u + (rng_next(&rng) % 7u));
  for (size_t i = 0; i < (size_t)B * K; ++i) {
    x[i] = laneq_f32_to_bf16(((float)((int)(rng_next(&rng) % 2001) - 1000)) * 0.001f);
  }
  CHECK(laneq_dequant_mxfp4_f64(wp, sc, N, K, w64) == 0, "mxfp4 dequant");
  CHECK(laneq_mxfp4_gemm_bf16_oracle(wp, sc, N, K, x, B, y) == 0, "mxfp4 oracle");

  double max_err = 0.0;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t r = 0; r < N; ++r) {
      double dot = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        dot += (double)laneq_bf16_to_f32(x[(size_t)b * K + k]) * w64[(size_t)r * K + k];
      }
      double d = fabs((double)y[(size_t)b * N + r] - dot);
      if (d > max_err) max_err = d;
    }
  }
  CHECK(max_err < 1e-4, "mxfp4 oracle matches FP64 dot, max_err=%g", max_err);
  free(y); free(x); free(w64); free(sc); free(wp);
}

// 4. Verify EXL3 dequant boundary guards (K=0/N=0/unaligned) and full 2-sided H128 BF16 GEMM oracle
static void test_exl3_dequant_and_oracle(void) {
  const uint32_t K = 128, N = 128, B = 4;
  uint16_t* tr = (uint16_t*)malloc((size_t)(K / 16u) * (N / 16u) * 40u * sizeof(uint16_t));
  uint16_t* suh = (uint16_t*)malloc(K * sizeof(uint16_t));
  uint16_t* svh = (uint16_t*)malloc(N * sizeof(uint16_t));
  double* w64 = (double*)malloc((size_t)N * K * sizeof(double));
  CHECK(laneq_exl3_dequant_f64(tr, suh, svh, 0u, N, w64, 1) != 0, "exl3 dequant K=0 must fail");
  CHECK(laneq_exl3_dequant_f64(tr, suh, svh, K, 0u, w64, 1) != 0, "exl3 dequant N=0 must fail");
  CHECK(laneq_exl3_dequant_f64(tr, suh, svh, 64u, N, w64, 1) != 0, "exl3 dequant K%%128!=0 must fail");
  CHECK(laneq_exl3_dequant_f64(tr, suh, svh, K, 64u, w64, 1) != 0, "exl3 dequant N%%128!=0 must fail");

  uint64_t rng = 0x13579BDF2468ACE0ull;
  for (size_t i = 0; i < (size_t)(K / 16u) * (N / 16u) * 40u; ++i) tr[i] = (uint16_t)(rng_next(&rng) & 0xFFFFu);
  for (uint32_t i = 0; i < K; ++i) suh[i] = (rng_next(&rng) & 1u) ? 0x3C00u : 0xBC00u;
  for (uint32_t i = 0; i < N; ++i) svh[i] = (rng_next(&rng) & 1u) ? 0x3800u : 0xB800u;
  CHECK(laneq_exl3_dequant_f64(tr, suh, svh, K, N, w64, 2) == 0, "exl3 dequant f64");

  uint32_t* tr_k64 = (uint32_t*)malloc((size_t)(N / 16u) * (K / 64u) * 80u * sizeof(uint32_t));
  CHECK(laneq_exl3_repack_to_k64(tr, K, N, tr_k64) == 0, "exl3 k64 repack for oracle");

  uint16_t* x = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* y = (float*)malloc((size_t)B * N * sizeof(float));
  for (size_t i = 0; i < (size_t)B * K; ++i) {
    x[i] = laneq_f32_to_bf16(((float)((int)(rng_next(&rng) % 2001) - 1000)) * 0.001f);
  }
  CHECK(laneq_exl3_k64_gemm_bf16_oracle(tr_k64, suh, svh, N, K, x, B, y) == 0, "exl3 2-sided H128 oracle");

  double max_err = 0.0, sum_e2 = 0.0, sum_y2 = 0.0;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t r = 0; r < N; ++r) {
      double dot = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        dot += (double)laneq_bf16_to_f32(x[(size_t)b * K + k]) * w64[(size_t)r * K + k];
      }
      double d = (double)y[(size_t)b * N + r] - dot;
      sum_e2 += d * d;
      sum_y2 += dot * dot;
      if (fabs(d) > max_err) max_err = fabs(d);
    }
  }
  double rel_l2 = sqrt(sum_e2 / sum_y2);
  // Apple9 FP16 quantization of intermediate x_rot introduces <0.05% rel L2 noise.
  CHECK(rel_l2 < 1e-3, "exl3 k64 half-rot oracle rel_l2 vs exact FP64 dequant dot must be < 0.1%%, got %.6f", rel_l2);
  CHECK(max_err < 1e-2, "exl3 k64 half-rot oracle max_err vs exact FP64 dequant dot, max_err=%g", max_err);

  // Also test full 4-stage EXL3 SwiGLU + block-32 E4M3 act_quant + prerotate chain
  uint16_t* xrot = (uint16_t*)malloc((size_t)B * K * sizeof(uint16_t));
  float* raw_sums = (float*)malloc((size_t)B * N * sizeof(float));
  uint16_t* act_rot = (uint16_t*)malloc((size_t)B * N * sizeof(uint16_t));
  float rw[4] = {0.4f, 0.3f, 0.2f, 0.1f};
  CHECK(laneq_exl3_rotate_in_f16_oracle(x, suh, B, K, xrot) == 0, "exl3 rotate_in f16");
  CHECK(laneq_exl3_k64_raw_gemm_f16_oracle(tr_k64, N, K, xrot, B, raw_sums) == 0, "exl3 raw gemm f16");
  CHECK(laneq_exl3_swiglu_prerotate_f16_oracle(raw_sums, raw_sums, svh, svh, suh, rw, B, N,
                                               LANEQ_DSV41_SWIGLU_LIMIT, 1u, act_rot) == 0,
        "exl3 swiglu+act_quant prerotate f16");
  for (size_t i = 0; i < (size_t)B * N; ++i) {
    CHECK(isfinite(laneq_fp16_to_f32(act_rot[i])), "exl3 act_rot f16 finite");
  }
  free(act_rot); free(raw_sums); free(xrot);
  free(y); free(x); free(tr_k64); free(w64); free(svh); free(suh); free(tr);
}

int main(void) {
  test_zero_and_extreme_exponents();
  test_exl3_k64_repack_exact();
  test_mxfp4_oracle_vs_fp64();
  test_exl3_dequant_and_oracle();
  if (g_fails == 0) {
    printf("PASS: test_adversarial (all boundary, EXL3 K64 repack/oracle, and erosion checks passed)\n");
    return 0;
  }
  fprintf(stderr, "FAIL: test_adversarial (%d failures)\n", g_fails);
  return 1;
}
