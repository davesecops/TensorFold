// LaneQ-3.0 (High-Fidelity Tier, 3.000 bpw antipodal 64-centroid 2D Pair-LUT, Neon XHigh design)
// Fast multi-threaded ARM64 NEON packer directly from native MXFP4 with optional K-only
// global-shared +/-1 Rademacher signs + 128-pt FWHT, plus exact FP64 unpacker.
#include "laneq_codec.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LQ_HAS_NEON 1
#else
#define LQ_HAS_NEON 0
#endif

#define LQ30_MAX_THREADS 24

static const float kE2M1F32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static const double kE2M1F64[16] = {
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

static pthread_once_t g_lq30_once = PTHREAD_ONCE_INIT;
static float  g_lq30_c0_f32[32], g_lq30_c1_f32[32], g_lq30_hc2_f32[32];
static double g_lq30_c0_f64[32], g_lq30_c1_f64[32];
static float  g_lq30_max_abs_c = 0.0f;

static void lq30_init_tables(void) {
  uint32_t tab[32];
  laneq3p0_get_table_u32_inline(tab);
  float mx = 0.0f;
  for (int i = 0; i < 32; ++i) {
    g_lq30_c0_f64[i] = laneq_fp16_to_f64((uint16_t)(tab[i] & 0xFFFFu));
    g_lq30_c1_f64[i] = laneq_fp16_to_f64((uint16_t)(tab[i] >> 16));
    g_lq30_c0_f32[i] = (float)g_lq30_c0_f64[i];
    g_lq30_c1_f32[i] = (float)g_lq30_c1_f64[i];
    g_lq30_hc2_f32[i] = 0.5f * (g_lq30_c0_f32[i] * g_lq30_c0_f32[i] + g_lq30_c1_f32[i] * g_lq30_c1_f32[i]);
    if (fabsf(g_lq30_c0_f32[i]) > mx) mx = fabsf(g_lq30_c0_f32[i]);
    if (fabsf(g_lq30_c1_f32[i]) > mx) mx = fabsf(g_lq30_c1_f32[i]);
  }
  g_lq30_max_abs_c = mx;
}

void laneq3p0_get_table_u32(uint32_t out[32]) {
  laneq3p0_get_table_u32_inline(out);
}

static inline uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

void laneq3p0_gen_global_signs(uint32_t K, uint32_t seed, uint32_t* sign_bits_out) {
  if (!sign_bits_out || K == 0u) return;
  uint32_t words = (K + 31u) / 32u;
  uint64_t st = ((uint64_t)seed << 32) ^ (uint64_t)K ^ 0xA9F2D601C3E57B29ull;
  for (uint32_t w = 0; w < words; ++w) {
    sign_bits_out[w] = (uint32_t)(splitmix64(&st) & 0xFFFFFFFFull);
  }
}

static inline void fwht128_f32(float x[128]) {
  const float inv = 0.08838834764831845f;
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        float u = x[i + j];
        float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}

static inline void fwht128_f64(double x[128]) {
  const double inv = 0.088388347648318442987;
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        double u = x[i + j];
        double v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}

static inline void lq30_pack_16x6(
    const uint8_t idx[16], uint16_t sgn_mask,
    uint32_t* qlo0, uint32_t* qlo1, uint32_t* qhs) {
  uint64_t q64 = 0;
  uint16_t t16 = 0;
  for (uint32_t j = 0; j < 16u; ++j) {
    uint32_t bit = j * 5u;
    uint64_t v = (uint64_t)(idx[j] & 31u);
    if (bit <= 59u) {
      q64 |= v << bit;
    } else if (bit < 64u) {
      q64 |= v << bit;
      t16 |= (uint16_t)(v >> (64u - bit));
    } else {
      t16 |= (uint16_t)(v << (bit - 64u));
    }
  }
  *qlo0 = (uint32_t)(q64 & 0xFFFFFFFFull);
  *qlo1 = (uint32_t)(q64 >> 32);
  *qhs  = (uint32_t)t16 | ((uint32_t)sgn_mask << 16);
}

static inline void lq30_find_best_pair(float u0, float u1, uint8_t* out_idx, uint8_t* out_sgn) {
#if LQ_HAS_NEON
  float32x4_t vu0 = vdupq_n_f32(u0);
  float32x4_t vu1 = vdupq_n_f32(u1);
  float32x4_t best_sc = vdupq_n_f32(-1e30f);
  float32x4_t best_dot = vdupq_n_f32(0.0f);
  uint32x4_t  best_id = vdupq_n_u32(0u);
  const uint32_t base_lanes[4] = {0u, 1u, 2u, 3u};
  uint32x4_t lane_id = vld1q_u32(base_lanes);
  const uint32x4_t four = vdupq_n_u32(4u);

  for (int i = 0; i < 32; i += 4) {
    float32x4_t c0 = vld1q_f32(g_lq30_c0_f32 + i);
    float32x4_t c1 = vld1q_f32(g_lq30_c1_f32 + i);
    float32x4_t hc = vld1q_f32(g_lq30_hc2_f32 + i);
    float32x4_t dot = vfmaq_f32(vmulq_f32(vu0, c0), vu1, c1);
    float32x4_t sc = vsubq_f32(vabsq_f32(dot), hc);
    uint32x4_t gt = vcgtq_f32(sc, best_sc);
    best_sc  = vbslq_f32(gt, sc, best_sc);
    best_dot = vbslq_f32(gt, dot, best_dot);
    best_id  = vbslq_u32(gt, lane_id, best_id);
    lane_id  = vaddq_u32(lane_id, four);
  }
  float sc_arr[4], dot_arr[4];
  uint32_t id_arr[4];
  vst1q_f32(sc_arr, best_sc);
  vst1q_f32(dot_arr, best_dot);
  vst1q_u32(id_arr, best_id);

  int b = 0;
  for (int j = 1; j < 4; ++j) {
    if (sc_arr[j] > sc_arr[b] || (sc_arr[j] == sc_arr[b] && id_arr[j] < id_arr[b])) b = j;
  }
  *out_idx = (uint8_t)id_arr[b];
  *out_sgn = (dot_arr[b] < 0.0f) ? 1u : 0u;
#else
  float best_sc = -1e30f;
  float best_dot = 0.0f;
  uint8_t best_id = 0u;
  for (int k = 0; k < 32; ++k) {
    float dot = fmaf(u1, g_lq30_c1_f32[k], u0 * g_lq30_c0_f32[k]);
    float sc = fabsf(dot) - g_lq30_hc2_f32[k];
    if (sc > best_sc) {
      best_sc = sc;
      best_dot = dot;
      best_id = (uint8_t)k;
    }
  }
  *out_idx = best_id;
  *out_sgn = (best_dot < 0.0f) ? 1u : 0u;
#endif
}

typedef struct {
  const uint8_t*  w_packed;
  const uint8_t*  scales;
  const uint32_t* sign_bits;
  uint32_t N, K;
  uint32_t use_k_h128;
  uint32_t n8_0, n8_1;
  uint32_t* q_lo;
  uint32_t* q_hi_sgn;
  float*    row_scale;
  int       oom;
  int       bad_scale;
  int       overflow;
} Lq30PackJob;

static void* lq30_pack_worker(void* arg) {
  Lq30PackJob* a = (Lq30PackJob*)arg;
  const uint32_t K = a->K;
  const uint32_t n_k128 = K / 128u;
  const uint32_t groups_k = K / 32u;
  const uint32_t k_half = K / 2u;

  float* row_buf = (float*)malloc((size_t)K * sizeof(float));
  double* row_f64 = NULL;
  if (!row_buf) { a->oom = 1; return NULL; }

  for (uint32_t n8 = a->n8_0; n8 < a->n8_1; ++n8) {
    for (uint32_t rn = 0; rn < 8u; ++rn) {
      uint32_t r = n8 * 8u + rn;
      const uint8_t* wr = a->w_packed + (size_t)r * k_half;
      const uint8_t* sr = a->scales + (size_t)r * groups_k;

      uint8_t max_eb = 0u, min_eb = 254u;
      for (uint32_t g = 0; g < groups_k; ++g) {
        uint8_t eb = sr[g];
        if (eb == 255u) { a->bad_scale = 1; free(row_f64); free(row_buf); return NULL; }
        if (eb > max_eb) max_eb = eb;
        if (eb < min_eb) min_eb = eb;
      }

      // Use double-precision dequant + FWHT for extreme exponents (>=230 or <=20) to prevent FP32 overflow/underflow.
      int use_f64 = (max_eb >= 230u || min_eb <= 20u);
      double sum_w2 = 0.0;
      if (use_f64) {
        if (!row_f64) {
          row_f64 = (double*)malloc((size_t)K * sizeof(double));
          if (!row_f64) { a->oom = 1; free(row_buf); return NULL; }
        }
        for (uint32_t g = 0; g < groups_k; ++g) {
          double sc = ldexp(1.0, (int)sr[g] - 127);
          const uint8_t* wg = wr + g * 16u;
          double* dst = row_f64 + g * 32u;
          for (int p = 0; p < 16; ++p) {
            uint8_t byte = wg[p];
            dst[2 * p]     = kE2M1F64[byte & 0x0Fu] * sc;
            dst[2 * p + 1] = kE2M1F64[(byte >> 4) & 0x0Fu] * sc;
          }
        }
        if (a->use_k_h128) {
          for (uint32_t k = 0; k < K; ++k) {
            if ((a->sign_bits[k >> 5] >> (k & 31u)) & 1u) row_f64[k] = -row_f64[k];
          }
          for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
            fwht128_f64(row_f64 + k128 * 128u);
          }
        }
        for (uint32_t k = 0; k < K; ++k) sum_w2 += row_f64[k] * row_f64[k];
      } else {
        for (uint32_t g = 0; g < groups_k; ++g) {
          float sc = ldexpf(1.0f, (int)sr[g] - 127);
          const uint8_t* wg = wr + g * 16u;
          float* dst = row_buf + g * 32u;
          for (int p = 0; p < 16; ++p) {
            uint8_t byte = wg[p];
            dst[2 * p]     = kE2M1F32[byte & 0x0Fu] * sc;
            dst[2 * p + 1] = kE2M1F32[(byte >> 4) & 0x0Fu] * sc;
          }
        }
        if (a->use_k_h128) {
          for (uint32_t k = 0; k < K; ++k) {
            if ((a->sign_bits[k >> 5] >> (k & 31u)) & 1u) row_buf[k] = -row_buf[k];
          }
          for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
            fwht128_f32(row_buf + k128 * 128u);
          }
        }
        for (uint32_t k = 0; k < K; ++k) {
          double v = (double)row_buf[k];
          sum_w2 += v * v;
        }
      }

      if (!isfinite(sum_w2)) { a->overflow = 1; free(row_f64); free(row_buf); return NULL; }
      if (sum_w2 <= 0.0) {
        a->row_scale[r] = 0.0f;
        for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
          uint32_t slab = n8 * n_k128 + k128;
          for (uint32_t g32 = 0; g32 < 4u; ++g32) {
            uint32_t lane = (rn << 2) | g32;
            a->q_lo[(size_t)slab * 64u + 2u * lane] = 0u;
            a->q_lo[(size_t)slab * 64u + 2u * lane + 1u] = 0u;
            a->q_hi_sgn[(size_t)slab * 32u + lane] = 0u;
          }
        }
        continue;
      }

      double inv_rms = 1.0 / sqrt(sum_w2 / (double)K);
      if (!isfinite(inv_rms)) { a->overflow = 1; free(row_f64); free(row_buf); return NULL; }
      double dot_wq = 0.0, sum_q2 = 0.0;

      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        uint32_t slab = n8 * n_k128 + k128;
        uint32_t* slab_qlo = a->q_lo + (size_t)slab * 64u;
        uint32_t* slab_qhs = a->q_hi_sgn + (size_t)slab * 32u;
        for (uint32_t g32 = 0; g32 < 4u; ++g32) {
          uint32_t k_off = k128 * 128u + g32 * 32u;
          uint8_t idx[16];
          uint16_t sgn_mask = 0u;
          for (uint32_t j = 0; j < 16u; ++j) {
            double w0 = use_f64 ? row_f64[k_off + 2u * j] : (double)row_buf[k_off + 2u * j];
            double w1 = use_f64 ? row_f64[k_off + 2u * j + 1u] : (double)row_buf[k_off + 2u * j + 1u];
            uint8_t best_i, best_s;
            lq30_find_best_pair((float)(w0 * inv_rms), (float)(w1 * inv_rms), &best_i, &best_s);
            idx[j] = best_i;
            if (best_s) sgn_mask |= (uint16_t)(1u << j);
            double s = best_s ? -1.0 : 1.0;
            double q0 = g_lq30_c0_f64[best_i] * s;
            double q1 = g_lq30_c1_f64[best_i] * s;
            dot_wq += w0 * q0 + w1 * q1;
            sum_q2 += q0 * q0 + q1 * q1;
          }
          uint32_t lane = (rn << 2) | g32;
          lq30_pack_16x6(idx, sgn_mask,
                         &slab_qlo[2u * lane], &slab_qlo[2u * lane + 1u], &slab_qhs[lane]);
        }
      }
      float rsc = (sum_q2 > 0.0) ? (float)(dot_wq / sum_q2) : 0.0f;
      if (!isfinite(rsc) || !isfinite(rsc * g_lq30_max_abs_c)) {
        a->overflow = 1;
        free(row_f64);
        free(row_buf);
        return NULL;
      }
      a->row_scale[r] = rsc;
    }
  }
  free(row_f64);
  free(row_buf);
  return NULL;
}

void laneq3p0_free(LaneQ3p0Packed* p) {
  if (!p) return;
  free(p->q_lo);
  free(p->q_hi_sgn);
  free(p->row_scale);
  memset(p, 0, sizeof(*p));
}

int laneq3p0_pack_mxfp4(
    const uint8_t* w_packed, const uint8_t* scales,
    uint32_t N, uint32_t K, uint32_t use_k_h128, uint32_t sign_seed,
    int nthreads, LaneQ3p0Packed* out) {
  if (!w_packed || !scales || !out || N == 0u || K == 0u || (N & 7u) != 0u || (K & 127u) != 0u) {
    return -1;
  }
  pthread_once(&g_lq30_once, lq30_init_tables);
  memset(out, 0, sizeof(*out));

  uint32_t n_n8 = N / 8u;
  uint32_t n_k128 = K / 128u;
  uint64_t num_slabs64 = (uint64_t)n_n8 * (uint64_t)n_k128;
  if (num_slabs64 == 0ull || num_slabs64 > (uint64_t)UINT32_MAX ||
      num_slabs64 > (SIZE_MAX / (64u * sizeof(uint32_t)))) return -2;
  uint32_t num_slabs = (uint32_t)num_slabs64;

  out->N = N;
  out->K = K;
  out->num_slabs = num_slabs;
  out->use_k_h128 = use_k_h128 ? 1u : 0u;
  out->sign_seed = sign_seed;
  out->q_lo = (uint32_t*)malloc((size_t)num_slabs * 64u * sizeof(uint32_t));
  out->q_hi_sgn = (uint32_t*)malloc((size_t)num_slabs * 32u * sizeof(uint32_t));
  out->row_scale = (float*)calloc(N, sizeof(float));
  uint32_t* sign_bits = (uint32_t*)malloc(((size_t)K + 31u) / 32u * sizeof(uint32_t));

  if (!out->q_lo || !out->q_hi_sgn || !out->row_scale || !sign_bits) {
    free(sign_bits);
    laneq3p0_free(out);
    return -3;
  }
  if (out->use_k_h128) laneq3p0_gen_global_signs(K, sign_seed, sign_bits);

  if (nthreads < 1) nthreads = 1;
  if (nthreads > LQ30_MAX_THREADS) nthreads = LQ30_MAX_THREADS;
  if ((uint32_t)nthreads > n_n8) nthreads = (int)n_n8;

  pthread_t th[LQ30_MAX_THREADS];
  int spawned[LQ30_MAX_THREADS];
  Lq30PackJob jobs[LQ30_MAX_THREADS];
  memset(spawned, 0, sizeof(spawned));
  for (int t = 0; t < nthreads; ++t) {
    jobs[t].w_packed = w_packed;
    jobs[t].scales = scales;
    jobs[t].sign_bits = sign_bits;
    jobs[t].N = N;
    jobs[t].K = K;
    jobs[t].use_k_h128 = out->use_k_h128;
    jobs[t].n8_0 = (uint32_t)(((uint64_t)n_n8 * (uint64_t)t) / (uint64_t)nthreads);
    jobs[t].n8_1 = (uint32_t)(((uint64_t)n_n8 * (uint64_t)(t + 1)) / (uint64_t)nthreads);
    jobs[t].q_lo = out->q_lo;
    jobs[t].q_hi_sgn = out->q_hi_sgn;
    jobs[t].row_scale = out->row_scale;
    jobs[t].oom = 0;
    jobs[t].bad_scale = 0;
    jobs[t].overflow = 0;
    if (t > 0) {
      if (pthread_create(&th[t], NULL, lq30_pack_worker, &jobs[t]) == 0) spawned[t] = 1;
      else lq30_pack_worker(&jobs[t]);
    }
  }
  lq30_pack_worker(&jobs[0]);
  int any_oom = jobs[0].oom;
  int any_bad = jobs[0].bad_scale;
  int any_ovf = jobs[0].overflow;
  for (int t = 1; t < nthreads; ++t) {
    if (spawned[t]) pthread_join(th[t], NULL);
    any_oom |= jobs[t].oom;
    any_bad |= jobs[t].bad_scale;
    any_ovf |= jobs[t].overflow;
  }

  free(sign_bits);
  if (any_bad) { laneq3p0_free(out); return -4; }
  if (any_ovf) { laneq3p0_free(out); return -5; }
  if (any_oom) { laneq3p0_free(out); return -3; }
  return 0;
}

int laneq3p0_unpack_f64(const LaneQ3p0Packed* p, double* out_nk) {
  if (!p || !out_nk || !p->q_lo || !p->q_hi_sgn || !p->row_scale) return -1;
  for (uint32_t r = 0; r < p->N; ++r) {
    if (!isfinite(p->row_scale[r])) return -4;
  }
  pthread_once(&g_lq30_once, lq30_init_tables);
  uint32_t n_n8 = p->N / 8u;
  uint32_t n_k128 = p->K / 128u;

  uint32_t* sign_bits = NULL;
  if (p->use_k_h128) {
    sign_bits = (uint32_t*)malloc(((size_t)p->K + 31u) / 32u * sizeof(uint32_t));
    if (!sign_bits) return -2;
    laneq3p0_gen_global_signs(p->K, p->sign_seed, sign_bits);
  }

  for (uint32_t n8 = 0; n8 < n_n8; ++n8) {
    for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
      uint32_t slab = n8 * n_k128 + k128;
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        uint32_t rn = lane >> 2;
        uint32_t g32 = lane & 3u;
        uint32_t r = n8 * 8u + rn;
        double rsc = (double)p->row_scale[r];
        uint32_t w0 = p->q_lo[(size_t)slab * 64u + 2u * lane];
        uint32_t w1 = p->q_lo[(size_t)slab * 64u + 2u * lane + 1u];
        uint32_t qhs = p->q_hi_sgn[(size_t)slab * 32u + lane];
        uint32_t z = qhs & 0xFFFFu;
        double* dst = out_nk + (size_t)r * p->K + k128 * 128u + g32 * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
          uint32_t idx = laneq_get5_u32(w0, w1, z, j);
          double sgn = ((qhs >> (16u + j)) & 1u) ? -1.0 : 1.0;
          dst[2u * j]     = g_lq30_c0_f64[idx] * sgn * rsc;
          dst[2u * j + 1] = g_lq30_c1_f64[idx] * sgn * rsc;
        }
      }
    }
  }

  if (p->use_k_h128) {
    for (uint32_t r = 0; r < p->N; ++r) {
      double* row = out_nk + (size_t)r * p->K;
      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        fwht128_f64(row + k128 * 128u);
      }
      for (uint32_t k = 0; k < p->K; ++k) {
        if ((sign_bits[k >> 5] >> (k & 31u)) & 1u) row[k] = -row[k];
      }
    }
    free(sign_bits);
  }
  return 0;
}

size_t laneq3p0_packed_bytes(const LaneQ3p0Packed* p) {
  if (!p) return 0;
  return (size_t)p->num_slabs * LANEQ3P0_BYTES_PER_SLAB + (size_t)p->N * sizeof(float);
}

double laneq3p0_effective_bpw(const LaneQ3p0Packed* p) {
  if (!p || p->N == 0u || p->K == 0u) return 0.0;
  return (8.0 * (double)laneq3p0_packed_bytes(p)) / ((double)p->N * (double)p->K);
}
