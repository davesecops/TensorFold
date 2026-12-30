// Pure-CPU IEEE-754 FP64 fidelity metrics, matmul, and C-ABI ctypes helpers for
// LaneQ-2.6 / LaneQ-3.0 real-weight evaluation and packing throughput benchmarks.
// Zero GPU, zero Metal, zero Accelerate, zero lock touches.
#include "laneq_codec.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define FE_MAX_THREADS 16

typedef struct {
  const double* W;
  const double* Wh;
  double* row_w2;
  double* row_e2;
  uint32_t N, K, r0, r1;
  double sw2, swh2, se2, swwh, max_abs;
  int64_t nonfinite;
} FeErrJob;

static void* fe_err_worker(void* arg) {
  FeErrJob* a = (FeErrJob*)arg;
  const uint32_t K = a->K;
  double sw2 = 0.0, swh2 = 0.0, se2 = 0.0, swwh = 0.0, mx = 0.0;
  int64_t nf = 0;
  for (uint32_t r = a->r0; r < a->r1; ++r) {
    const double* wr = a->W + (size_t)r * K;
    const double* whr = a->Wh + (size_t)r * K;
    double rw2 = 0.0, re2 = 0.0;
    for (uint32_t c = 0; c < K; ++c) {
      double w = wr[c], wh = whr[c];
      if (!isfinite(w) || !isfinite(wh)) { nf++; continue; }
      double d = w - wh;
      double ad = fabs(d);
      double w2 = w * w;
      double e2 = d * d;
      sw2 += w2;
      swh2 += wh * wh;
      se2 += e2;
      swwh += w * wh;
      if (ad > mx) mx = ad;
      rw2 += w2;
      re2 += e2;
    }
    a->row_w2[r] = rw2;
    a->row_e2[r] = re2;
  }
  a->sw2 = sw2;
  a->swh2 = swh2;
  a->se2 = se2;
  a->swwh = swwh;
  a->max_abs = mx;
  a->nonfinite = nf;
  return NULL;
}

int64_t laneq_eval_weight_metrics_f64(
    const double* W, const double* Wh, uint32_t N, uint32_t K,
    double out_scalars[7], int nthreads) {
  if (!W || !Wh || !out_scalars || N == 0u || K == 0u) return -1;
  if (nthreads < 1) nthreads = 1;
  if (nthreads > FE_MAX_THREADS) nthreads = FE_MAX_THREADS;
  if ((uint32_t)nthreads > N) nthreads = (int)N;

  double* row_w2 = (double*)calloc(N, sizeof(double));
  double* row_e2 = (double*)calloc(N, sizeof(double));
  if (!row_w2 || !row_e2) { free(row_w2); free(row_e2); return -2; }

  pthread_t th[FE_MAX_THREADS];
  int spawned[FE_MAX_THREADS];
  FeErrJob jobs[FE_MAX_THREADS];
  memset(spawned, 0, sizeof(spawned));
  for (int t = 0; t < nthreads; ++t) {
    memset(&jobs[t], 0, sizeof(jobs[t]));
    jobs[t].W = W;
    jobs[t].Wh = Wh;
    jobs[t].row_w2 = row_w2;
    jobs[t].row_e2 = row_e2;
    jobs[t].N = N;
    jobs[t].K = K;
    jobs[t].r0 = (uint32_t)(((uint64_t)N * (uint64_t)t) / (uint64_t)nthreads);
    jobs[t].r1 = (uint32_t)(((uint64_t)N * (uint64_t)(t + 1)) / (uint64_t)nthreads);
    if (t > 0) {
      if (pthread_create(&th[t], NULL, fe_err_worker, &jobs[t]) == 0) spawned[t] = 1;
      else fe_err_worker(&jobs[t]);
    }
  }
  fe_err_worker(&jobs[0]);

  double sw2 = jobs[0].sw2, swh2 = jobs[0].swh2, se2 = jobs[0].se2;
  double swwh = jobs[0].swwh, mx = jobs[0].max_abs;
  int64_t nf = jobs[0].nonfinite;
  for (int t = 1; t < nthreads; ++t) {
    if (spawned[t]) pthread_join(th[t], NULL);
    sw2 += jobs[t].sw2;
    swh2 += jobs[t].swh2;
    se2 += jobs[t].se2;
    swwh += jobs[t].swwh;
    if (jobs[t].max_abs > mx) mx = jobs[t].max_abs;
    nf += jobs[t].nonfinite;
  }

  double worst_row_sqnr = 999.0;
  for (uint32_t r = 0; r < N; ++r) {
    if (row_w2[r] <= 0.0) continue;
    double sq = (row_e2[r] > 0.0) ? (10.0 * log10(row_w2[r] / row_e2[r])) : 999.0;
    if (sq < worst_row_sqnr) worst_row_sqnr = sq;
  }

  double w_rms = sqrt(sw2 / ((double)N * (double)K));
  out_scalars[0] = (sw2 <= 0.0) ? 0.0 : ((se2 > 0.0) ? (10.0 * log10(sw2 / se2)) : 999.0);
  out_scalars[1] = (sw2 > 0.0) ? (100.0 * sqrt(se2 / sw2)) : 0.0;
  out_scalars[2] = (sw2 > 0.0) ? sqrt(swh2 / sw2) : 0.0;
  out_scalars[3] = (sw2 > 0.0 && swh2 > 0.0) ? (swwh / sqrt(sw2 * swh2)) : 0.0;
  out_scalars[4] = worst_row_sqnr;
  out_scalars[5] = (w_rms > 0.0) ? (mx / w_rms) : 0.0;
  out_scalars[6] = w_rms;

  free(row_w2);
  free(row_e2);
  return nf;
}

typedef struct {
  const double* X;
  const double* W;
  double* Y;
  uint32_t B, N, K, n0, n1;
} FeMmJob;

static void* fe_mm_worker(void* arg) {
  FeMmJob* a = (FeMmJob*)arg;
  const uint32_t B = a->B, N = a->N, K = a->K;
  for (uint32_t n = a->n0; n < a->n1; ++n) {
    const double* wn = a->W + (size_t)n * K;
    uint32_t b = 0;
    for (; b + 3u < B; b += 4u) {
      const double* x0 = a->X + (size_t)(b + 0u) * K;
      const double* x1 = a->X + (size_t)(b + 1u) * K;
      const double* x2 = a->X + (size_t)(b + 2u) * K;
      const double* x3 = a->X + (size_t)(b + 3u) * K;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        double wv = wn[k];
        s0 += x0[k] * wv;
        s1 += x1[k] * wv;
        s2 += x2[k] * wv;
        s3 += x3[k] * wv;
      }
      a->Y[(size_t)(b + 0u) * N + n] = s0;
      a->Y[(size_t)(b + 1u) * N + n] = s1;
      a->Y[(size_t)(b + 2u) * N + n] = s2;
      a->Y[(size_t)(b + 3u) * N + n] = s3;
    }
    for (; b < B; ++b) {
      const double* xb = a->X + (size_t)b * K;
      double s = 0.0;
      for (uint32_t k = 0; k < K; ++k) s += xb[k] * wn[k];
      a->Y[(size_t)b * N + n] = s;
    }
  }
  return NULL;
}

void laneq_matmul_xwt_f64(
    const double* X, const double* W, double* Y,
    uint32_t B, uint32_t N, uint32_t K, int nthreads) {
  if (!X || !W || !Y || B == 0u || N == 0u || K == 0u) return;
  if (nthreads < 1) nthreads = 1;
  if (nthreads > FE_MAX_THREADS) nthreads = FE_MAX_THREADS;
  if ((uint32_t)nthreads > N) nthreads = (int)N;
  pthread_t th[FE_MAX_THREADS];
  int spawned[FE_MAX_THREADS];
  FeMmJob jobs[FE_MAX_THREADS];
  memset(spawned, 0, sizeof(spawned));
  for (int t = 0; t < nthreads; ++t) {
    jobs[t].X = X;
    jobs[t].W = W;
    jobs[t].Y = Y;
    jobs[t].B = B;
    jobs[t].N = N;
    jobs[t].K = K;
    jobs[t].n0 = (uint32_t)(((uint64_t)N * (uint64_t)t) / (uint64_t)nthreads);
    jobs[t].n1 = (uint32_t)(((uint64_t)N * (uint64_t)(t + 1)) / (uint64_t)nthreads);
    if (t > 0) {
      if (pthread_create(&th[t], NULL, fe_mm_worker, &jobs[t]) == 0) spawned[t] = 1;
      else fe_mm_worker(&jobs[t]);
    }
  }
  fe_mm_worker(&jobs[0]);
  for (int t = 1; t < nthreads; ++t) {
    if (spawned[t]) pthread_join(th[t], NULL);
  }
}

int laneq2p6_pack_unpack_f64(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    int nthreads, double* out_nk_f64, uint64_t out_meta[5]) {
  LaneQ2p6Packed p;
  memset(&p, 0, sizeof(p));
  int rc = laneq2p6_pack_mxfp4(w_packed, scales, N, K, nthreads, &p);
  if (rc != 0) return rc;
  if (out_nk_f64) rc = laneq2p6_unpack_f64(&p, out_nk_f64);
  if (rc == 0 && out_meta) {
    out_meta[0] = (uint64_t)laneq2p6_packed_bytes(&p);
    out_meta[1] = (uint64_t)p.num_res;
    out_meta[2] = (uint64_t)p.num_slabs;
    uint32_t max_grp = 0u, nz_grp = 0u;
    for (uint32_t g = 0; g < N / 8u; ++g) {
      uint32_t cnt = p.res_offsets[g + 1u] - p.res_offsets[g];
      if (cnt > 0u) nz_grp++;
      if (cnt > max_grp) max_grp = cnt;
    }
    out_meta[3] = (uint64_t)max_grp;
    out_meta[4] = (uint64_t)nz_grp;
  }
  laneq2p6_free(&p);
  return rc;
}

int laneq2p6_pack_only(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    int nthreads, uint64_t out_meta[2]) {
  LaneQ2p6Packed p;
  memset(&p, 0, sizeof(p));
  int rc = laneq2p6_pack_mxfp4(w_packed, scales, N, K, nthreads, &p);
  if (rc == 0 && out_meta) {
    out_meta[0] = (uint64_t)laneq2p6_packed_bytes(&p);
    out_meta[1] = (uint64_t)p.num_res;
  }
  laneq2p6_free(&p);
  return rc;
}

int laneq2p6_pack_and_dump(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K, int nthreads,
    uint8_t** out_stream, size_t* out_stream_len, float* out_f32, uint32_t* out_num_res) {
  if (!out_stream || !out_stream_len) return -1;
  LaneQ2p6Packed p;
  memset(&p, 0, sizeof(p));
  int rc = laneq2p6_pack_mxfp4(w_packed, scales, N, K, nthreads, &p);
  if (rc != 0) return rc;
  size_t b_qw = (size_t)p.num_slabs * 64u * sizeof(uint32_t);
  size_t b_tl = (size_t)p.num_slabs * 32u * sizeof(uint16_t);
  size_t b_tg = (size_t)p.num_slabs * 16u;
  size_t b_ro = (size_t)(N / 8u + 1u) * sizeof(uint32_t);
  size_t b_re = (size_t)p.num_res * sizeof(uint32_t);
  size_t tot = b_qw + b_tl + b_tg + b_ro + b_re;
  uint8_t* buf = (uint8_t*)malloc(tot);
  if (!buf) { laneq2p6_free(&p); return -3; }
  size_t off = 0;
  memcpy(buf + off, p.qw, b_qw); off += b_qw;
  memcpy(buf + off, p.tails, b_tl); off += b_tl;
  memcpy(buf + off, p.tags, b_tg); off += b_tg;
  memcpy(buf + off, p.res_offsets, b_ro); off += b_ro;
  if (b_re) memcpy(buf + off, p.res_entries, b_re);
  if (out_f32) rc = laneq2p6_unpack_f32(&p, out_f32);
  if (rc != 0) { free(buf); laneq2p6_free(&p); return rc; }
  *out_stream = buf;
  *out_stream_len = tot;
  if (out_num_res) *out_num_res = p.num_res;
  laneq2p6_free(&p);
  return 0;
}

void laneq_free_buf(void* p) { free(p); }

int laneq3p0_pack_unpack_f64(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    uint32_t use_k_h128, uint32_t sign_seed, int nthreads,
    double* out_nk_f64, uint64_t out_meta[2]) {
  LaneQ3p0Packed p;
  memset(&p, 0, sizeof(p));
  int rc = laneq3p0_pack_mxfp4(w_packed, scales, N, K, use_k_h128, sign_seed, nthreads, &p);
  if (rc != 0) return rc;
  if (out_nk_f64) rc = laneq3p0_unpack_f64(&p, out_nk_f64);
  if (rc == 0 && out_meta) {
    out_meta[0] = (uint64_t)laneq3p0_packed_bytes(&p);
    out_meta[1] = (uint64_t)p.num_slabs;
  }
  laneq3p0_free(&p);
  return rc;
}

int laneq3p0_pack_only(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    uint32_t use_k_h128, uint32_t sign_seed, int nthreads, uint64_t out_meta[2]) {
  LaneQ3p0Packed p;
  memset(&p, 0, sizeof(p));
  int rc = laneq3p0_pack_mxfp4(w_packed, scales, N, K, use_k_h128, sign_seed, nthreads, &p);
  if (rc == 0 && out_meta) {
    out_meta[0] = (uint64_t)laneq3p0_packed_bytes(&p);
    out_meta[1] = (uint64_t)p.num_slabs;
  }
  laneq3p0_free(&p);
  return rc;
}
