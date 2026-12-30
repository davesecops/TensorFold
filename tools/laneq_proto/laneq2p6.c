// LaneQ-2.6 (Speed Tier, 2.626 bpw Astra XHigh Pair-LUT + 4-bit signed K32 scale + sparse residuals)
// Fast multi-threaded C11 packer directly from native MXFP4 + exact FP64/FP32 unpacker.
#include "laneq_codec.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define LQ26_EXP_MIN 108
#define LQ26_EXP_MAX 132
#define LQ26_EXP_CNT (LQ26_EXP_MAX - LQ26_EXP_MIN + 1)
#define LQ26_MAX_THREADS 24

static const double kE2M1[16] = {
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

static pthread_once_t g_lq26_once = PTHREAD_ONCE_INIT;
static double  g_lq26_c0_f64[32], g_lq26_c1_f64[32];
static double  g_lq26_coeff_f64[16];
static float   g_lq26_coeff_f32[16];
static uint8_t g_lq26_pair_idx[LQ26_EXP_CNT][16][256];
static double  g_lq26_pair_err[LQ26_EXP_CNT][16][256];
static double  g_lq26_pair_max[LQ26_EXP_CNT][16][256];
static double  g_lq26_byte_w2[256];

static void lq26_init_tables(void) {
  uint32_t tab[32];
  laneq2p6_get_table_u32(tab);
  laneq2p6_get_coeff_f32(g_lq26_coeff_f32);
  for (int m = 0; m < 16; ++m) g_lq26_coeff_f64[m] = (double)g_lq26_coeff_f32[m];
  for (int k = 0; k < 32; ++k) {
    g_lq26_c0_f64[k] = laneq_fp16_to_f64((uint16_t)(tab[k] & 0xFFFFu));
    g_lq26_c1_f64[k] = laneq_fp16_to_f64((uint16_t)(tab[k] >> 16));
  }
  for (int b = 0; b < 256; ++b) {
    double a0 = kE2M1[b & 0x0Fu];
    double a1 = kE2M1[(b >> 4) & 0x0Fu];
    g_lq26_byte_w2[b] = a0 * a0 + a1 * a1;
  }
  for (int e = LQ26_EXP_MIN; e <= LQ26_EXP_MAX; ++e) {
    int ei = e - LQ26_EXP_MIN;
    double sc_nat = ldexp(1.0, e - 127);
    for (int m = 0; m < 16; ++m) {
      double sc_m = g_lq26_coeff_f64[m];
      for (int b = 0; b < 256; ++b) {
        double x0 = kE2M1[b & 0x0Fu] * sc_nat;
        double x1 = kE2M1[(b >> 4) & 0x0Fu] * sc_nat;
        double best_e = INFINITY;
        double best_mx = 0.0;
        uint8_t best_k = 0;
        for (int k = 0; k < 32; ++k) {
          double d0 = x0 - g_lq26_c0_f64[k] * sc_m;
          double d1 = x1 - g_lq26_c1_f64[k] * sc_m;
          double err = d0 * d0 + d1 * d1;
          if (err < best_e) {
            best_e = err;
            double ad0 = fabs(d0), ad1 = fabs(d1);
            best_mx = ad0 > ad1 ? ad0 : ad1;
            best_k = (uint8_t)k;
          }
        }
        g_lq26_pair_idx[ei][m][b] = best_k;
        g_lq26_pair_err[ei][m][b] = best_e;
        g_lq26_pair_max[ei][m][b] = best_mx;
      }
    }
  }
}

static inline void lq26_pack_16x5(const uint8_t idx[16], uint32_t* lo, uint32_t* hi, uint16_t* tail) {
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
  *lo = (uint32_t)(q64 & 0xFFFFFFFFull);
  *hi = (uint32_t)(q64 >> 32);
  *tail = t16;
}

static void lq26_encode_block_fallback(
    const uint8_t wp[16], uint8_t e_byte,
    uint8_t out_idx[16], uint8_t* out_m, double* out_e2, double* out_mx) {
  double sc_nat = ldexp(1.0, (int)e_byte - 127);
  double x0[16], x1[16];
  for (int p = 0; p < 16; ++p) {
    x0[p] = kE2M1[wp[p] & 0x0Fu] * sc_nat;
    x1[p] = kE2M1[(wp[p] >> 4) & 0x0Fu] * sc_nat;
  }
  double best_se = INFINITY;
  double best_mx = 0.0;
  uint8_t best_m = 0;
  uint8_t best_i[16];
  memset(best_i, 0, sizeof(best_i));
  for (int m = 0; m < 16; ++m) {
    double sc_m = g_lq26_coeff_f64[m];
    double se = 0.0, mx = 0.0;
    uint8_t cur_i[16];
    for (int p = 0; p < 16; ++p) {
      double pe = INFINITY, pmx = 0.0;
      uint8_t pk = 0;
      for (int k = 0; k < 32; ++k) {
        double d0 = x0[p] - g_lq26_c0_f64[k] * sc_m;
        double d1 = x1[p] - g_lq26_c1_f64[k] * sc_m;
        double err = d0 * d0 + d1 * d1;
        if (err < pe) {
          pe = err;
          double ad0 = fabs(d0), ad1 = fabs(d1);
          pmx = ad0 > ad1 ? ad0 : ad1;
          pk = (uint8_t)k;
        }
      }
      cur_i[p] = pk;
      se += pe;
      if (pmx > mx) mx = pmx;
    }
    if (se < best_se) {
      best_se = se;
      best_mx = mx;
      best_m = (uint8_t)m;
      memcpy(best_i, cur_i, 16);
    }
  }
  memcpy(out_idx, best_i, 16);
  *out_m = best_m;
  *out_e2 = best_se;
  *out_mx = best_mx;
}

typedef struct {
  const uint8_t* w_packed;
  const uint8_t* scales;
  uint32_t N, K;
  uint32_t n8_0, n8_1;
  uint32_t* qw;
  uint16_t* tails;
  uint8_t*  tags;
  double*   row_w2;
  double*   row_e2;
  double*   row_max_err;
  double    sum_w2;
  int       bad_scale;
  int       overflow;
} Lq26PackJob;

static void* lq26_pack_worker(void* arg) {
  Lq26PackJob* a = (Lq26PackJob*)arg;
  const uint32_t K = a->K;
  const uint32_t n_k128 = K / 128u;
  const uint32_t groups_k = K / 32u;
  const uint32_t k_half = K / 2u;
  double tot_w2 = 0.0;

  for (uint32_t n8 = a->n8_0; n8 < a->n8_1; ++n8) {
    for (uint32_t rn = 0; rn < 8u; ++rn) {
      uint32_t r = n8 * 8u + rn;
      const uint8_t* wr = a->w_packed + (size_t)r * k_half;
      const uint8_t* sr = a->scales + (size_t)r * groups_k;
      double rw2 = 0.0, re2 = 0.0, rmx = 0.0;

      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        uint32_t slab = n8 * n_k128 + k128;
        uint32_t* slab_qw = a->qw + (size_t)slab * 64u;
        uint16_t* slab_tails = a->tails + (size_t)slab * 32u;
        uint8_t*  slab_tags = a->tags + (size_t)slab * 16u;

        uint8_t modes[4];
        for (uint32_t g32 = 0; g32 < 4u; ++g32) {
          uint32_t g = k128 * 4u + g32;
          const uint8_t* wg = wr + g * 16u;
          uint8_t eb = sr[g];
          if (eb == 255u) { a->bad_scale = 1; return NULL; }
          double sc_nat = ldexp(1.0, (int)eb - 127);
          double bw2 = 0.0;
          for (int p = 0; p < 16; ++p) bw2 += g_lq26_byte_w2[wg[p]];
          rw2 += bw2 * (sc_nat * sc_nat);

          uint8_t idx[16];
          uint8_t best_m = 0;
          double blk_e2 = 0.0, blk_mx = 0.0;
          if (eb >= LQ26_EXP_MIN && eb <= LQ26_EXP_MAX) {
            int ei = (int)eb - LQ26_EXP_MIN;
            double best_se = INFINITY;
            for (int m = 0; m < 16; ++m) {
              const double* et = g_lq26_pair_err[ei][m];
              double se = 0.0;
              for (int p = 0; p < 16; ++p) se += et[wg[p]];
              if (se < best_se) {
                best_se = se;
                best_m = (uint8_t)m;
              }
            }
            blk_e2 = best_se;
            const uint8_t* it = g_lq26_pair_idx[ei][best_m];
            const double* mt = g_lq26_pair_max[ei][best_m];
            for (int p = 0; p < 16; ++p) {
              idx[p] = it[wg[p]];
              if (mt[wg[p]] > blk_mx) blk_mx = mt[wg[p]];
            }
          } else {
            lq26_encode_block_fallback(wg, eb, idx, &best_m, &blk_e2, &blk_mx);
          }

          re2 += blk_e2;
          if (blk_mx > rmx) rmx = blk_mx;
          modes[g32] = best_m;

          uint32_t lane = (rn << 2) | g32;
          lq26_pack_16x5(idx, &slab_qw[2u * lane], &slab_qw[2u * lane + 1u], &slab_tails[lane]);
        }
        uint32_t tag_base = rn * 2u;
        slab_tags[tag_base]     = (uint8_t)((modes[0] & 0xFu) | ((modes[1] & 0xFu) << 4));
        slab_tags[tag_base + 1] = (uint8_t)((modes[2] & 0xFu) | ((modes[3] & 0xFu) << 4));
      }
      if (!isfinite(rw2) || !isfinite(re2) || !isfinite(rmx)) { a->overflow = 1; return NULL; }
      a->row_w2[r] = rw2;
      a->row_e2[r] = re2;
      a->row_max_err[r] = rmx;
      tot_w2 += rw2;
    }
  }
  if (!isfinite(tot_w2)) { a->overflow = 1; return NULL; }
  a->sum_w2 = tot_w2;
  return NULL;
}

typedef struct {
  double   e2;
  uint32_t k;
} ErrIdx;

static int cmp_err_desc(const void* pa, const void* pb) {
  const ErrIdx* a = (const ErrIdx*)pa;
  const ErrIdx* b = (const ErrIdx*)pb;
  if (a->e2 > b->e2) return -1;
  if (a->e2 < b->e2) return 1;
  return (a->k < b->k) ? -1 : (a->k > b->k ? 1 : 0);
}

void laneq2p6_free(LaneQ2p6Packed* p) {
  if (!p) return;
  free(p->qw);
  free(p->tails);
  free(p->tags);
  free(p->res_offsets);
  free(p->res_entries);
  memset(p, 0, sizeof(*p));
}

int laneq2p6_pack_mxfp4(
    const uint8_t* w_packed, const uint8_t* scales,
    uint32_t N, uint32_t K, int nthreads, LaneQ2p6Packed* out) {
  if (!w_packed || !scales || !out || N == 0u || K == 0u || (N & 7u) != 0u || (K & 127u) != 0u) {
    return -1;
  }
  if (K > 8192u) return -2;
  pthread_once(&g_lq26_once, lq26_init_tables);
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
  out->qw = (uint32_t*)malloc((size_t)num_slabs * 64u * sizeof(uint32_t));
  out->tails = (uint16_t*)malloc((size_t)num_slabs * 32u * sizeof(uint16_t));
  out->tags = (uint8_t*)malloc((size_t)num_slabs * 16u);
  out->res_offsets = (uint32_t*)calloc((size_t)n_n8 + 1u, sizeof(uint32_t));
  double* row_w2 = (double*)calloc(N, sizeof(double));
  double* row_e2 = (double*)calloc(N, sizeof(double));
  double* row_mx = (double*)calloc(N, sizeof(double));

  if (!out->qw || !out->tails || !out->tags || !out->res_offsets || !row_w2 || !row_e2 || !row_mx) {
    free(row_w2); free(row_e2); free(row_mx);
    laneq2p6_free(out);
    return -3;
  }

  if (nthreads < 1) nthreads = 1;
  if (nthreads > LQ26_MAX_THREADS) nthreads = LQ26_MAX_THREADS;
  if ((uint32_t)nthreads > n_n8) nthreads = (int)n_n8;

  pthread_t th[LQ26_MAX_THREADS];
  int spawned[LQ26_MAX_THREADS];
  Lq26PackJob jobs[LQ26_MAX_THREADS];
  memset(spawned, 0, sizeof(spawned));
  for (int t = 0; t < nthreads; ++t) {
    jobs[t].w_packed = w_packed;
    jobs[t].scales = scales;
    jobs[t].N = N;
    jobs[t].K = K;
    jobs[t].n8_0 = (uint32_t)(((uint64_t)n_n8 * (uint64_t)t) / (uint64_t)nthreads);
    jobs[t].n8_1 = (uint32_t)(((uint64_t)n_n8 * (uint64_t)(t + 1)) / (uint64_t)nthreads);
    jobs[t].qw = out->qw;
    jobs[t].tails = out->tails;
    jobs[t].tags = out->tags;
    jobs[t].row_w2 = row_w2;
    jobs[t].row_e2 = row_e2;
    jobs[t].row_max_err = row_mx;
    jobs[t].sum_w2 = 0.0;
    jobs[t].bad_scale = 0;
    jobs[t].overflow = 0;
    if (t > 0) {
      if (pthread_create(&th[t], NULL, lq26_pack_worker, &jobs[t]) == 0) spawned[t] = 1;
      else lq26_pack_worker(&jobs[t]);
    }
  }
  lq26_pack_worker(&jobs[0]);
  double total_w2 = jobs[0].sum_w2;
  int any_bad = jobs[0].bad_scale;
  int any_ovf = jobs[0].overflow;
  for (int t = 1; t < nthreads; ++t) {
    if (spawned[t]) pthread_join(th[t], NULL);
    total_w2 += jobs[t].sum_w2;
    any_bad |= jobs[t].bad_scale;
    any_ovf |= jobs[t].overflow;
  }
  if (any_bad || any_ovf || !isfinite(total_w2)) {
    free(row_w2); free(row_e2); free(row_mx);
    laneq2p6_free(out);
    return any_bad ? -4 : -5;
  }

  // Skip residual emission on all-zero matrices to avoid emitting N*K zero-threshold entries.
  if (total_w2 <= 0.0) {
    out->num_res = 0u;
    out->res_entries = NULL;
    free(row_w2); free(row_e2); free(row_mx);
    return 0;
  }

  double rms = sqrt(total_w2 / ((double)N * (double)K));
  double thresh = 3.0 * rms;

  uint32_t res_cap = 64u, res_cnt = 0u;
  uint32_t* res_buf = (uint32_t*)malloc((size_t)res_cap * sizeof(uint32_t));
  uint8_t* picked = (uint8_t*)malloc(K);
  double* w_row = (double*)malloc((size_t)K * sizeof(double));
  double* r_row = (double*)malloc((size_t)K * sizeof(double));
  ErrIdx* ev = (ErrIdx*)malloc((size_t)K * sizeof(ErrIdx));
  if (!res_buf || !picked || !w_row || !r_row || !ev) {
    free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
    free(row_w2); free(row_e2); free(row_mx);
    laneq2p6_free(out);
    return -3;
  }

  uint32_t groups_k = K / 32u;
  for (uint32_t n8 = 0; n8 < n_n8; ++n8) {
    out->res_offsets[n8] = res_cnt;
    for (uint32_t rn = 0; rn < 8u; ++rn) {
      uint32_t r = n8 * 8u + rn;
      int need_peak = (row_mx[r] > thresh);
      int need_row = (row_w2[r] > 0.0 && row_e2[r] > 0.077 * row_w2[r]);
      if (!need_peak && !need_row) continue;

      const uint8_t* wr = w_packed + (size_t)r * (K / 2u);
      const uint8_t* sr = scales + (size_t)r * groups_k;
      for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
        uint32_t slab = n8 * n_k128 + k128;
        for (uint32_t g32 = 0; g32 < 4u; ++g32) {
          uint32_t g = k128 * 4u + g32;
          double sc_nat = ldexp(1.0, (int)sr[g] - 127);
          const uint8_t* wg = wr + g * 16u;
          uint32_t lane = (rn << 2) | g32;
          uint32_t w0 = out->qw[(size_t)slab * 64u + 2u * lane];
          uint32_t w1 = out->qw[(size_t)slab * 64u + 2u * lane + 1u];
          uint32_t z = out->tails[(size_t)slab * 32u + lane];
          uint8_t tb = out->tags[(size_t)slab * 16u + (lane >> 1)];
          uint32_t m = (lane & 1u) ? (tb >> 4) : (tb & 0xFu);
          double sc_m = g_lq26_coeff_f64[m];
          for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t k0 = g * 32u + 2u * j;
            w_row[k0]     = kE2M1[wg[j] & 0x0Fu] * sc_nat;
            w_row[k0 + 1] = kE2M1[(wg[j] >> 4) & 0x0Fu] * sc_nat;
            uint32_t idx = laneq_get5_u32(w0, w1, z, j);
            r_row[k0]     = g_lq26_c0_f64[idx] * sc_m;
            r_row[k0 + 1] = g_lq26_c1_f64[idx] * sc_m;
          }
        }
      }

      memset(picked, 0, K);
      double rem_e2 = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        double d = w_row[k] - r_row[k];
        if (!isfinite(d)) {
          free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
          free(row_w2); free(row_e2); free(row_mx);
          laneq2p6_free(out);
          return -5;
        }
        if (fabs(d) > thresh) {
          uint16_t h16 = laneq_f64_to_fp16(d);
          if ((h16 & 0x7C00u) == 0x7C00u) {
            free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
            free(row_w2); free(row_e2); free(row_mx);
            laneq2p6_free(out);
            return -5;
          }
          picked[k] = 1u;
          double rh = laneq_fp16_to_f64(h16);
          double dr = d - rh;
          rem_e2 += dr * dr;
        } else {
          rem_e2 += d * d;
        }
      }

      if (need_row && rem_e2 > 0.075 * row_w2[r]) {
        uint32_t nev = 0;
        for (uint32_t k = 0; k < K; ++k) {
          if (picked[k]) continue;
          double d = w_row[k] - r_row[k];
          ev[nev].e2 = d * d;
          ev[nev].k = k;
          nev++;
        }
        qsort(ev, nev, sizeof(ErrIdx), cmp_err_desc);
        double target = 0.075 * row_w2[r];
        for (uint32_t i = 0; i < nev && rem_e2 > target; ++i) {
          uint32_t k = ev[i].k;
          double d = w_row[k] - r_row[k];
          uint16_t h16 = laneq_f64_to_fp16(d);
          if ((h16 & 0x7C00u) == 0x7C00u) {
            free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
            free(row_w2); free(row_e2); free(row_mx);
            laneq2p6_free(out);
            return -5;
          }
          double rh = laneq_fp16_to_f64(h16);
          double dr = d - rh;
          picked[k] = 1u;
          rem_e2 -= ev[i].e2 - dr * dr;
        }
      }

      for (uint32_t k = 0; k < K; ++k) {
        if (!picked[k]) continue;
        if (res_cnt == res_cap) {
          if (res_cap > (UINT32_MAX / 2u)) {
            free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
            free(row_w2); free(row_e2); free(row_mx);
            laneq2p6_free(out);
            return -3;
          }
          res_cap *= 2u;
          uint32_t* nb = (uint32_t*)realloc(res_buf, (size_t)res_cap * sizeof(uint32_t));
          if (!nb) {
            free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
            free(row_w2); free(row_e2); free(row_mx);
            laneq2p6_free(out);
            return -3;
          }
          res_buf = nb;
        }
        uint16_t h16 = laneq_f64_to_fp16(w_row[k] - r_row[k]);
        if ((h16 & 0x7C00u) == 0x7C00u) {
          free(res_buf); free(picked); free(w_row); free(r_row); free(ev);
          free(row_w2); free(row_e2); free(row_mx);
          laneq2p6_free(out);
          return -5;
        }
        res_buf[res_cnt++] = (k & 0x1FFFu) | ((rn & 7u) << 13) | ((uint32_t)h16 << 16);
      }
    }
  }
  out->res_offsets[n_n8] = res_cnt;
  out->num_res = res_cnt;
  out->res_entries = res_buf;

  free(picked); free(w_row); free(r_row); free(ev);
  free(row_w2); free(row_e2); free(row_mx);
  return 0;
}

int laneq2p6_unpack_f64(const LaneQ2p6Packed* p, double* out_nk) {
  if (!p || !out_nk || !p->qw || !p->tails || !p->tags || !p->res_offsets) return -1;
  if (p->num_res > 0u && !p->res_entries) return -1;
  pthread_once(&g_lq26_once, lq26_init_tables);
  uint32_t n_n8 = p->N / 8u;
  uint32_t n_k128 = p->K / 128u;
  for (uint32_t n8 = 0; n8 < n_n8; ++n8) {
    for (uint32_t k128 = 0; k128 < n_k128; ++k128) {
      uint32_t slab = n8 * n_k128 + k128;
      for (uint32_t lane = 0; lane < 32u; ++lane) {
        uint32_t rn = lane >> 2;
        uint32_t g32 = lane & 3u;
        uint32_t r = n8 * 8u + rn;
        uint32_t k_base = k128 * 128u + g32 * 32u;
        uint32_t w0 = p->qw[(size_t)slab * 64u + 2u * lane];
        uint32_t w1 = p->qw[(size_t)slab * 64u + 2u * lane + 1u];
        uint32_t z = p->tails[(size_t)slab * 32u + lane];
        uint8_t tb = p->tags[(size_t)slab * 16u + (lane >> 1)];
        uint32_t m = (lane & 1u) ? (tb >> 4) : (tb & 0xFu);
        double sc_m = g_lq26_coeff_f64[m];
        double* dst = out_nk + (size_t)r * p->K + k_base;
        for (uint32_t j = 0; j < 16u; ++j) {
          uint32_t idx = laneq_get5_u32(w0, w1, z, j);
          dst[2u * j]     = g_lq26_c0_f64[idx] * sc_m;
          dst[2u * j + 1] = g_lq26_c1_f64[idx] * sc_m;
        }
      }
    }
    uint32_t rb = p->res_offsets[n8], re = p->res_offsets[n8 + 1u];
    if (rb > re || re > p->num_res) return -4;
    for (uint32_t i = rb; i < re; ++i) {
      uint32_t ent = p->res_entries[i];
      uint32_t k = ent & 0x1FFFu;
      uint32_t rn = (ent >> 13) & 7u;
      uint16_t h16 = (uint16_t)(ent >> 16);
      if (k >= p->K || (h16 & 0x7C00u) == 0x7C00u) return -4;
      double rv = laneq_fp16_to_f64(h16);
      out_nk[(size_t)(n8 * 8u + rn) * p->K + k] += rv;
    }
  }
  return 0;
}

int laneq2p6_unpack_f32(const LaneQ2p6Packed* p, float* out_nk) {
  if (!p || !out_nk) return -1;
  size_t total = (size_t)p->N * p->K;
  double* tmp = (double*)malloc(total * sizeof(double));
  if (!tmp) return -2;
  int rc = laneq2p6_unpack_f64(p, tmp);
  if (rc == 0) {
    for (size_t i = 0; i < total; ++i) out_nk[i] = (float)tmp[i];
  }
  free(tmp);
  return rc;
}

size_t laneq2p6_packed_bytes(const LaneQ2p6Packed* p) {
  if (!p) return 0;
  size_t payload = (size_t)p->num_slabs * LANEQ2P6_BYTES_PER_SLAB;
  size_t offsets = (size_t)(p->N / 8u + 1u) * sizeof(uint32_t);
  size_t entries = (size_t)p->num_res * sizeof(uint32_t);
  return payload + offsets + entries;
}

double laneq2p6_effective_bpw(const LaneQ2p6Packed* p) {
  if (!p || p->N == 0u || p->K == 0u) return 0.0;
  return (8.0 * (double)laneq2p6_packed_bytes(p)) / ((double)p->N * (double)p->K);
}
