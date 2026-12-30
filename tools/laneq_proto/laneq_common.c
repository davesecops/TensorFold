// Shared IEEE-754 conversion utilities, native MXFP4 dequantizer, EXL3 2.5 bpw MCG
// dequantizer + K64 repacker, and baseline MXFP4 Metal-order BF16 GEMV/SwiGLU oracles.
#include "laneq_codec.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static const double kE2M1F64[16] = {
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

static const float kE2M1F32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

double laneq_fp16_to_f64(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t bits = 0;
  if (e == 31u) {
    bits = sign | 0x7F800000u | (m << 13);
  } else if (e != 0u) {
    bits = sign | ((e + 112u) << 23) | (m << 13);
  } else if (m == 0u) {
    bits = sign;
  } else {
    uint32_t exp = 113u;
    while (m < 1024u) {
      m <<= 1;
      --exp;
    }
    bits = sign | (exp << 23) | ((m & 1023u) << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof(f));
  return (double)f;
}

float laneq_fp16_to_f32(uint16_t h) {
  return (float)laneq_fp16_to_f64(h);
}

uint16_t laneq_f64_to_fp16(double v) {
  uint64_t bits;
  memcpy(&bits, &v, sizeof(bits));
  uint16_t sign = (uint16_t)((bits >> 48) & 0x8000u);
  uint64_t a = bits & 0x7FFFFFFFFFFFFFFFull;
  uint32_t e = (uint32_t)(a >> 52);
  uint64_t mant = a & 0x000FFFFFFFFFFFFFull;
  if (e == 2047u) return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
  int32_t unbiased = (int32_t)e - 1023;
  if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);
  if (unbiased >= -14) {
    uint64_t shifted = mant >> 42;
    uint64_t rem = mant & ((1ull << 42) - 1ull);
    uint64_t mid = 1ull << 41;
    uint64_t rounded = shifted + ((rem > mid || (rem == mid && (shifted & 1ull))) ? 1ull : 0ull);
    return (uint16_t)(sign | (((uint32_t)(unbiased + 15) << 10) + (uint32_t)rounded));
  }
  if (unbiased < -25) return sign;
  uint32_t shift = (uint32_t)(-14 - unbiased) + 42u;
  uint64_t full = mant | (1ull << 52);
  uint64_t shifted = full >> shift;
  uint64_t rem = full & ((1ull << shift) - 1ull);
  uint64_t mid = 1ull << (shift - 1u);
  uint64_t rounded = shifted + ((rem > mid || (rem == mid && (shifted & 1ull))) ? 1ull : 0ull);
  return (uint16_t)(sign | (uint32_t)rounded);
}

uint16_t laneq_f32_to_fp16(float v) {
  return laneq_f64_to_fp16((double)v);
}

float laneq_bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

uint16_t laneq_f32_to_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline double ue8m0_to_f64(uint8_t b) {
  if (b == 255u) return NAN;
  return ldexp(1.0, (int)b - 127);
}

static inline float ue8m0_to_f32(uint8_t b) {
  if (b == 0u) {
    uint32_t u = 0x00400000u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
  }
  if (b == 255u) return NAN;
  uint32_t u = ((uint32_t)b) << 23;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

int64_t laneq_dequant_mxfp4_f64(
    const uint8_t* w_packed, const uint8_t* scales, int64_t N, int64_t K, double* out_f64) {
  if (!w_packed || !scales || !out_f64 || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
  int64_t groups_k = K / 32;
  int64_t bad = 0;
  for (int64_t r = 0; r < N; ++r) {
    const uint8_t* wr = w_packed + r * (K / 2);
    const uint8_t* sr = scales + r * groups_k;
    double* dr = out_f64 + r * K;
    for (int64_t g = 0; g < groups_k; ++g) {
      uint8_t sb = sr[g];
      if (sb == 255u) {
        bad++;
        for (int k = 0; k < 32; ++k) dr[g * 32 + k] = NAN;
        continue;
      }
      double sc = ue8m0_to_f64(sb);
      const uint8_t* wg = wr + g * 16;
      double* dg = dr + g * 32;
      for (int b = 0; b < 16; ++b) {
        uint8_t byte = wg[b];
        dg[2 * b]     = kE2M1F64[byte & 0x0Fu] * sc;
        dg[2 * b + 1] = kE2M1F64[(byte >> 4) & 0x0Fu] * sc;
      }
    }
  }
  return bad;
}

int laneq_mxfp4_gemm_bf16_oracle(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    const uint16_t* x_bf16, uint32_t B, float* y_f32) {
  if (!w_packed || !scales || !x_bf16 || !y_f32 || N == 0u || K == 0u || (K & 127u) != 0u) return -1;
  uint32_t n_k128 = K / 128u;
  uint32_t groups_k = K / 32u;
  for (uint32_t b = 0; b < B; ++b) {
    const uint16_t* xb = x_bf16 + (size_t)b * K;
    float* yb = y_f32 + (size_t)b * N;
    for (uint32_t r = 0; r < N; ++r) {
      const uint8_t* wr = w_packed + (size_t)r * (K / 2u);
      const uint8_t* sr = scales + (size_t)r * groups_k;
      float lane_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t g128 = 0; g128 < n_k128; ++g128) {
        for (uint32_t g32 = 0; g32 < 4u; ++g32) {
          uint32_t g = g128 * 4u + g32;
          if (sr[g] == 255u) return -4;
          float sc = ue8m0_to_f32(sr[g]);
          const uint8_t* wg = wr + g * 16u;
          const uint16_t* xg = xb + g * 32u;
          float bx = 0.0f, by = 0.0f;
          for (uint32_t p = 0; p < 16u; ++p) {
            uint8_t byte = wg[p];
            float w0 = kE2M1F32[byte & 0x0Fu];
            float w1 = kE2M1F32[(byte >> 4) & 0x0Fu];
            bx = fmaf(w0, laneq_bf16_to_f32(xg[2u * p]), bx);
            by = fmaf(w1, laneq_bf16_to_f32(xg[2u * p + 1u]), by);
          }
          lane_sum[g32] = fmaf(bx + by, sc, lane_sum[g32]);
        }
      }
      yb[r] = (lane_sum[0] + lane_sum[1]) + (lane_sum[2] + lane_sum[3]);
    }
  }
  return 0;
}

static inline float mx_clip_f32(float x, float lo, float hi) {
  if (isnan(x)) return x;
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static inline int lq_e4m3_exp(float amax) {
  float x = ((amax > 1e-4f) ? amax : 1e-4f) * (1.0f / 448.0f);
  uint32_t b;
  memcpy(&b, &x, sizeof(b));
  return (int)((b >> 23) & 0xFFu) - 127 + (((b & 0x7FFFFFu) != 0u) ? 1 : 0);
}

static inline float lq_e4m3_pow2(int e) {
  uint32_t u = (uint32_t)(e + 127) << 23;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint32_t lq_e4m3_code(float a, int neg) {
  uint32_t b;
  memcpy(&b, &a, sizeof(b));
  uint32_t br = b + 0x7FFFFu + ((b >> 20) & 1u);
  uint32_t c = (a < 0.015625f) ? (uint32_t)rintf(a * 512.0f)
                               : ((((br >> 23) - 120u) << 3) | ((br >> 20) & 7u));
  return neg ? (c | 0x80u) : c;
}

static inline float lq_e4m3_val(uint32_t c) {
  uint16_t h = (uint16_t)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
  return laneq_fp16_to_f32(h) * 256.0f;
}

void laneq_apply_swiglu_bf16(
    const float* g_buf, const float* u_buf, const float* route_w,
    uint32_t B, uint32_t N, float clamp_limit, uint32_t apply_act_quant,
    uint16_t* act_bf16) {
  if (!g_buf || !u_buf || !route_w || !act_bf16 || B == 0u || N == 0u) return;
  int use_clamp = (clamp_limit > 0.0f && isfinite(clamp_limit));
  for (uint32_t b = 0; b < B; ++b) {
    float rw = route_w[b];
    for (uint32_t blk = 0; blk < N; blk += 32u) {
      uint32_t cnt = (blk + 32u <= N) ? 32u : (N - blk);
      float vq[32];
      float amax = 0.0f;
      int bad = 0;
      for (uint32_t j = 0; j < cnt; ++j) {
        size_t off = (size_t)b * N + blk + j;
        float g = laneq_bf16_to_f32(laneq_f32_to_bf16(g_buf[off]));
        float u = laneq_bf16_to_f32(laneq_f32_to_bf16(u_buf[off]));
        if (use_clamp) {
          g = mx_clip_f32(g, -INFINITY, clamp_limit);
          u = mx_clip_f32(u, -clamp_limit, clamp_limit);
        }
        float s = (g / (1.0f + expf(-g))) * u * rw;
        uint16_t bf = laneq_f32_to_bf16(s);
        if (!apply_act_quant) {
          act_bf16[off] = bf;
        } else {
          float v = laneq_bf16_to_f32(bf);
          vq[j] = v;
          if (isfinite(v)) {
            float av = fabsf(v);
            if (av > amax) amax = av;
          } else {
            bad = 1;
          }
        }
      }
      if (apply_act_quant) {
        int e = lq_e4m3_exp(amax);
        float inv_sc = lq_e4m3_pow2(-e);
        float sc = lq_e4m3_pow2(e);
        for (uint32_t j = 0; j < cnt; ++j) {
          size_t off = (size_t)b * N + blk + j;
          if (bad) {
            act_bf16[off] = laneq_f32_to_bf16(NAN);
          } else {
            float scaled = fabsf(vq[j]) * inv_sc;
            if (scaled > 448.0f) scaled = 448.0f;
            float q = lq_e4m3_val(lq_e4m3_code(scaled, signbit(vq[j]) ? 1 : 0)) * sc;
            act_bf16[off] = laneq_f32_to_bf16(q);
          }
        }
      }
    }
  }
}

int laneq_mxfp4_w13_swiglu_oracle(
    const uint8_t* w1_packed, const uint8_t* s1,
    const uint8_t* w3_packed, const uint8_t* s3,
    uint32_t N, uint32_t K, const uint16_t* x_bf16, const float* route_w,
    uint32_t B, float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16) {
  if (!w1_packed || !s1 || !w3_packed || !s3 || !x_bf16 || !route_w || !act_bf16) return -1;
  size_t total = (size_t)B * N;
  float* g_buf = (float*)malloc(total * sizeof(float));
  float* u_buf = (float*)malloc(total * sizeof(float));
  if (!g_buf || !u_buf) { free(g_buf); free(u_buf); return -3; }
  int rc1 = laneq_mxfp4_gemm_bf16_oracle(w1_packed, s1, N, K, x_bf16, B, g_buf);
  int rc3 = laneq_mxfp4_gemm_bf16_oracle(w3_packed, s3, N, K, x_bf16, B, u_buf);
  if (rc1 == 0 && rc3 == 0) {
    laneq_apply_swiglu_bf16(g_buf, u_buf, route_w, B, N, clamp_limit, apply_act_quant, act_bf16);
  }
  free(g_buf);
  free(u_buf);
  return (rc1 != 0) ? rc1 : rc3;
}

// ---- EXL3 2.5 bpw MCG CPU tables & dequantizer ----
static pthread_once_t g_exl3_once = PTHREAD_ONCE_INIT;
static double g_mcg_f64[65536];
static uint8_t g_exl_row[256];
static uint8_t g_exl_col[256];

static void exl3_init_tables(void) {
  for (uint32_t s = 0; s < 65536u; ++s) {
    uint32_t x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    double lo = laneq_fp16_to_f64((uint16_t)(x & 0xFFFFu));
    double hi = laneq_fp16_to_f64((uint16_t)(x >> 16));
    uint16_t h16 = laneq_f64_to_fp16(lo + hi);
    g_mcg_f64[s] = laneq_fp16_to_f64(h16);
  }
  for (uint32_t p = 0; p < 256u; ++p) {
    uint32_t lane = p >> 3;
    uint32_t j = p & 7u;
    g_exl_row[p] = (uint8_t)(2u * (lane & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u));
    g_exl_col[p] = (uint8_t)((lane >> 2) + 8u * (j >> 2));
  }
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

int laneq_exl3_repack_to_k64(
    const uint16_t* trellis_kn, uint32_t K, uint32_t N, uint32_t* trellis_k64_out) {
  if (!trellis_kn || !trellis_k64_out || K == 0u || N == 0u || (K & 63u) != 0u || (N & 15u) != 0u) return -1;
  uint32_t tiles_n = N / 16u;
  uint32_t k64_cnt = K / 64u;
  for (uint32_t tn = 0; tn < tiles_n; ++tn) {
    for (uint32_t kb = 0; kb < k64_cnt; ++kb) {
      uint32_t* dst = trellis_k64_out + ((size_t)tn * k64_cnt + kb) * 80u;
      for (uint32_t c = 0; c < 4u; ++c) {
        uint32_t tk = kb * 4u + c;
        const uint16_t* src = trellis_kn + ((size_t)tk * tiles_n + tn) * 40u;
        for (uint32_t w = 0; w < 20u; ++w) {
          uint32_t word = (uint32_t)src[2u * w] | ((uint32_t)src[2u * w + 1u] << 16);
          dst[w * 4u + c] = word;
        }
      }
    }
  }
  return 0;
}

typedef struct {
  const uint16_t* trellis;
  const uint16_t* suh;
  const uint16_t* svh;
  double* out_nk;
  uint32_t K, N;
  uint32_t nb0, nb1;
  uint32_t wi_tbl[256];
  uint32_t next_tbl[256];
  uint32_t off_tbl[256];
  int oom;
} Exl3Job;

static void* exl3_worker(void* arg) {
  Exl3Job* a = (Exl3Job*)arg;
  uint32_t tiles_n = a->N / 16u;
  uint32_t n_kblocks = a->K / 128u;
  double* suh_f64 = (double*)malloc((size_t)a->K * sizeof(double));
  if (!suh_f64) { a->oom = 1; return NULL; }
  for (uint32_t k = 0; k < a->K; ++k) suh_f64[k] = laneq_fp16_to_f64(a->suh[k]);

  double block[128][128];
  double col_buf[128];
  double sv_blk[128];
  for (uint32_t nb = a->nb0; nb < a->nb1; ++nb) {
    uint32_t n0 = nb * 128u;
    for (int j = 0; j < 128; ++j) sv_blk[j] = laneq_fp16_to_f64(a->svh[n0 + (uint32_t)j]);
    for (uint32_t kb = 0; kb < n_kblocks; ++kb) {
      uint32_t k0 = kb * 128u;
      for (uint32_t tk_l = 0; tk_l < 8u; ++tk_l) {
        uint32_t tk = kb * 8u + tk_l;
        for (uint32_t tn_l = 0; tn_l < 8u; ++tn_l) {
          uint32_t tn = nb * 8u + tn_l;
          const uint16_t* tile = a->trellis + ((size_t)tk * tiles_n + tn) * 40u;
          for (uint32_t p = 0; p < 256u; ++p) {
            uint32_t wi = a->wi_tbl[p];
            uint32_t off = a->off_tbl[p];
            uint32_t lo = (uint32_t)tile[2u * wi] | ((uint32_t)tile[2u * wi + 1u] << 16);
            uint32_t state;
            if (off <= 16u) {
              state = (lo >> (16u - off)) & 0xFFFFu;
            } else {
              uint32_t nxt = a->next_tbl[p];
              uint32_t hi = (uint32_t)tile[2u * nxt] | ((uint32_t)tile[2u * nxt + 1u] << 16);
              state = ((lo << (off - 16u)) | (hi >> (48u - off))) & 0xFFFFu;
            }
            block[tk_l * 16u + g_exl_row[p]][tn_l * 16u + g_exl_col[p]] = g_mcg_f64[state];
          }
        }
      }
      for (int c = 0; c < 128; ++c) {
        for (int r = 0; r < 128; ++r) col_buf[r] = block[r][c];
        fwht128_f64(col_buf);
        for (int r = 0; r < 128; ++r) block[r][c] = col_buf[r] * suh_f64[k0 + (uint32_t)r];
      }
      for (int r = 0; r < 128; ++r) {
        fwht128_f64(block[r]);
        uint32_t k_abs = k0 + (uint32_t)r;
        for (int c = 0; c < 128; ++c) {
          a->out_nk[(size_t)(n0 + (uint32_t)c) * a->K + k_abs] = block[r][c] * sv_blk[c];
        }
      }
    }
  }
  free(suh_f64);
  return NULL;
}

int laneq_exl3_dequant_f64(
    const uint16_t* trellis_kn, const uint16_t* suh, const uint16_t* svh,
    uint32_t K, uint32_t N, double* out_nk, int nthreads) {
  if (!trellis_kn || !suh || !svh || !out_nk || K == 0u || N == 0u || (K & 127u) != 0u || (N & 127u) != 0u) return -1;
  pthread_once(&g_exl3_once, exl3_init_tables);
  uint32_t n_nblocks = N / 128u;
  if (nthreads < 1) nthreads = 1;
  if (nthreads > 16) nthreads = 16;
  if ((uint32_t)nthreads > n_nblocks) nthreads = (int)n_nblocks;

  uint32_t wi_tbl[256], next_tbl[256], off_tbl[256];
  const uint32_t halves = 5u;
  const uint32_t ring = 128u * halves;
  const uint32_t words = 4u * halves;
  for (uint32_t p = 0; p < 256u; ++p) {
    uint32_t end = ((p + 1u) * halves - ((p + 1u) & 1u)) >> 1;
    uint32_t start = (end + ring - 16u) % ring;
    uint32_t wi = start >> 5;
    wi_tbl[p] = wi;
    off_tbl[p] = start & 31u;
    next_tbl[p] = (wi + 1u == words) ? 0u : (wi + 1u);
  }

  pthread_t th[16];
  int spawned[16];
  Exl3Job jobs[16];
  memset(spawned, 0, sizeof(spawned));
  for (int t = 0; t < nthreads; ++t) {
    jobs[t].trellis = trellis_kn;
    jobs[t].suh = suh;
    jobs[t].svh = svh;
    jobs[t].out_nk = out_nk;
    jobs[t].K = K;
    jobs[t].N = N;
    jobs[t].nb0 = (uint32_t)(((uint64_t)n_nblocks * (uint64_t)t) / (uint64_t)nthreads);
    jobs[t].nb1 = (uint32_t)(((uint64_t)n_nblocks * (uint64_t)(t + 1)) / (uint64_t)nthreads);
    jobs[t].oom = 0;
    memcpy(jobs[t].wi_tbl, wi_tbl, sizeof(wi_tbl));
    memcpy(jobs[t].next_tbl, next_tbl, sizeof(next_tbl));
    memcpy(jobs[t].off_tbl, off_tbl, sizeof(off_tbl));
    if (t > 0) {
      if (pthread_create(&th[t], NULL, exl3_worker, &jobs[t]) == 0) spawned[t] = 1;
      else exl3_worker(&jobs[t]);
    }
  }
  exl3_worker(&jobs[0]);
  int any_oom = jobs[0].oom;
  for (int t = 1; t < nthreads; ++t) {
    if (spawned[t]) pthread_join(th[t], NULL);
    any_oom |= jobs[t].oom;
  }
  return any_oom ? -3 : 0;
}
