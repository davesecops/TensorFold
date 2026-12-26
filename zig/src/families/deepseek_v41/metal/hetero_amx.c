// Native prompt only. BNNS FP16 GEMMs over NEON-decoded MXFP4 expert strips.
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct TfDsv41HostExpertPtrs {
  const uint8_t* w1p;
  const uint8_t* w1s;
  const uint8_t* w3p;
  const uint8_t* w3s;
  const uint8_t* w2p;
  const uint8_t* w2s;
} TfDsv41HostExpertPtrs;

typedef struct Buf {
  void* ptr;
  size_t bytes;
} Buf;

static bool buf_ensure(Buf* b, size_t need_bytes) {
  if (need_bytes <= b->bytes) return true;
  void* p = NULL;
  if (posix_memalign(&p, 64, need_bytes) != 0) return false;
  free(b->ptr);
  b->ptr = p;
  b->bytes = need_bytes;
  return true;
}

typedef struct ThreadScratch {
  Buf x16;
  Buf act16;
  Buf w16;
  Buf g32;
  Buf u32;
  Buf out32;
  Buf tmp32;
  Buf ws;
} ThreadScratch;

static pthread_key_t g_ts_key;
static pthread_once_t g_ts_once = PTHREAD_ONCE_INIT;

static void ts_destroy(void* p) {
  ThreadScratch* ts = (ThreadScratch*)p;
  if (!ts) return;
  free(ts->x16.ptr);
  free(ts->act16.ptr);
  free(ts->w16.ptr);
  free(ts->g32.ptr);
  free(ts->u32.ptr);
  free(ts->out32.ptr);
  free(ts->tmp32.ptr);
  free(ts->ws.ptr);
  free(ts);
}

static int g_ts_error;
static void ts_make_key(void) { g_ts_error = pthread_key_create(&g_ts_key, ts_destroy); }

static ThreadScratch* get_ts(void) {
  if (pthread_once(&g_ts_once, ts_make_key) != 0 || g_ts_error != 0) return NULL;
  ThreadScratch* ts = (ThreadScratch*)pthread_getspecific(g_ts_key);
  if (!ts) {
    ts = (ThreadScratch*)calloc(1, sizeof(ThreadScratch));
    if (ts && pthread_setspecific(g_ts_key, ts) != 0) { free(ts); return NULL; }
  }
  return ts;
}

static void run_amx_shards(size_t shards, void (^work)(size_t)) {
  dispatch_apply(shards, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
}

static inline BNNSNDArrayDescriptor make_desc(void* p, int rows, int cols, BNNSDataType dt) {
  BNNSNDArrayDescriptor d;
  memset(&d, 0, sizeof(d));
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = (size_t)cols;
  d.size[1] = (size_t)rows;
  d.data = p;
  d.data_type = dt;
  d.data_scale = 1.0f;
  return d;
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline uint16_t f32_to_bf16(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) return 0x7FC0u;
  return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

// Fast NEON f32 -> bf16 row conversion (round-to-nearest-even, NaN canonicalized).
static inline void f32_to_bf16_row(const float* src, uint16_t* dst, int N) {
  const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
  const uint32x4_t v_one = vdupq_n_u32(1u);
  const uint32x4_t v_exp = vdupq_n_u32(0x7F800000u);
  const uint32x4_t v_man = vdupq_n_u32(0x007FFFFFu);
  const uint32x4_t v_nan = vdupq_n_u32(0x7FC0u);
  int i = 0;
  for (; i + 8 <= N; i += 8) {
    uint32x4_t b0 = vreinterpretq_u32_f32(vld1q_f32(src + i));
    uint32x4_t b1 = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
    uint32x4_t r0 = vshrq_n_u32(vaddq_u32(vaddq_u32(b0, v_7fff), vandq_u32(vshrq_n_u32(b0, 16), v_one)), 16);
    uint32x4_t r1 = vshrq_n_u32(vaddq_u32(vaddq_u32(b1, v_7fff), vandq_u32(vshrq_n_u32(b1, 16), v_one)), 16);
    uint32x4_t nan0 = vandq_u32(vceqq_u32(vandq_u32(b0, v_exp), v_exp), vtstq_u32(b0, v_man));
    uint32x4_t nan1 = vandq_u32(vceqq_u32(vandq_u32(b1, v_exp), v_exp), vtstq_u32(b1, v_man));
    r0 = vbslq_u32(nan0, v_nan, r0);
    r1 = vbslq_u32(nan1, v_nan, r1);
    vst1q_u16(dst + i, vcombine_u16(vmovn_u32(r0), vmovn_u32(r1)));
  }
  for (; i < N; ++i) dst[i] = f32_to_bf16(src[i]);
}

// Fast NEON bf16 rounding in fp32 (matches float(bfloat(x))).
static inline float32x4_t bf16_round_v4(float32x4_t v) {
  uint32x4_t b = vreinterpretq_u32_f32(v);
  uint32x4_t r = vaddq_u32(vaddq_u32(b, vdupq_n_u32(0x7FFFu)), vandq_u32(vshrq_n_u32(b, 16), vdupq_n_u32(1u)));
  return vreinterpretq_f32_u32(vandq_u32(r, vdupq_n_u32(0xFFFF0000u)));
}

static inline int ds_exp(float amax) {
  float x = (amax > 1e-4f ? amax : 1e-4f) * (1.0f / 448.0f);
  uint32_t b;
  memcpy(&b, &x, 4);
  return (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

static inline float ds_pow2(int e) {
  uint32_t u = (uint32_t)(e + 127) << 23;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Fast NEON 32-element DeepSeek E4M3 act_quant directly to fp16!
static inline void act_quant_32_neon_to_f16(const float* src, __fp16* dst) {
  float32x4_t v[8];
  float32x4_t vm = vdupq_n_f32(0.0f);
  for (int i = 0; i < 8; ++i) {
    v[i] = vld1q_f32(src + 4 * i);
    vm = vmaxq_f32(vm, vabsq_f32(v[i]));
  }
  const float amax = vmaxvq_f32(vm);
  if (!isfinite(amax)) {
    for (int j = 0; j < 32; ++j) dst[j] = (__fp16)NAN;
    return;
  }
  const int e = ds_exp(amax);
  const float32x4_t vinv = vdupq_n_f32(ds_pow2(-e));
  const float32x4_t vsc = vdupq_n_f32(ds_pow2(e));
  const float32x4_t v448 = vdupq_n_f32(448.0f);
  const float32x4_t vsub_thr = vdupq_n_f32(0.015625f);
  const float32x4_t v512 = vdupq_n_f32(512.0f);
  const float32x4_t v256 = vdupq_n_f32(256.0f);
  const uint32x4_t v_7ffff = vdupq_n_u32(0x7FFFFu);
  const uint32x4_t v_1 = vdupq_n_u32(1u);
  const uint32x4_t v_7 = vdupq_n_u32(7u);
  const uint32x4_t v_120 = vdupq_n_u32(120u);
  const uint32x4_t v_sgnmask = vdupq_n_u32(0x80000000u);

  for (int i = 0; i < 8; i += 2) {
    float16x4_t h[2];
    for (int k = 0; k < 2; ++k) {
      float32x4_t x = v[i + k];
      uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(x), v_sgnmask);
      float32x4_t a = vminq_f32(vmulq_f32(vabsq_f32(x), vinv), v448);
      uint32x4_t ab = vreinterpretq_u32_f32(a);
      uint32x4_t rb = vaddq_u32(vaddq_u32(ab, v_7ffff), vandq_u32(vshrq_n_u32(ab, 20), v_1));
      uint32x4_t norm_c = vorrq_u32(vshlq_n_u32(vsubq_u32(vshrq_n_u32(rb, 23), v_120), 3),
                                    vandq_u32(vshrq_n_u32(rb, 20), v_7));
      uint32x4_t sub_c = vcvtq_u32_f32(vrndnq_f32(vmulq_f32(a, v512)));
      uint32x4_t c = vbslq_u32(vcltq_f32(a, vsub_thr), sub_c, norm_c);
      // ds_val(c | neg): ((c & 0x7F) << 7) | (sgn >> 16) as half * 256.0f * sc
      uint16x4_t hbits = vorr_u16(vshl_n_u16(vmovn_u32(c), 7), vmovn_u32(vshrq_n_u32(sgn, 16)));
      float32x4_t q = vmulq_f32(vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(hbits)), v256), vsc);
      h[k] = vcvt_f16_f32(q);
    }
    vst1q_f16(dst + 4 * i, vcombine_f16(h[0], h[1]));
  }
}

// Fast vectorized DeepSeek SwiGLU (+ optional route weight) + exact 32-group E4M3 act_quant -> act16!
static inline void swiglu_actq_rows(const float* g32, const float* u32, __fp16* act16, float* tmp32, uint32_t rows,
                                    uint32_t nn, uint32_t act_stride, const float* row_wt, float limit) {
  const float32x4_t v_hi = vdupq_n_f32(limit);
  const float32x4_t v_lo = vdupq_n_f32(-limit);
  const float32x4_t v_one = vdupq_n_f32(1.0f);
  const int n_int = (int)nn;
  for (uint32_t r = 0; r < rows; ++r) {
    const float* gp = g32 + (size_t)r * nn;
    const float* up = u32 + (size_t)r * nn;
    __fp16* ap = act16 + (size_t)r * act_stride;
    // Step 1: clamp bf16-rounded gate to <= limit and store -gv into tmp32 for vvexpf
    for (uint32_t j = 0; j < nn; j += 4) {
      float32x4_t gv = vminq_f32(bf16_round_v4(vld1q_f32(gp + j)), v_hi);
      vst1q_f32(tmp32 + j, vnegq_f32(gv));
    }
    // Step 2: SIMD vectorized expf(-gv) via Accelerate vForce
    vvexpf(tmp32, tmp32, &n_int);
    // Step 3: silu(gv) * clamp(uv) [* wt], bf16-round, then NEON 32-group act_quant -> fp16
    const float32x4_t v_wt = vdupq_n_f32(row_wt ? row_wt[r] : 1.0f);
    for (uint32_t j = 0; j < nn; j += 4) {
      float32x4_t gv = vminq_f32(bf16_round_v4(vld1q_f32(gp + j)), v_hi);
      float32x4_t uv = vmaxq_f32(vminq_f32(bf16_round_v4(vld1q_f32(up + j)), v_hi), v_lo);
      float32x4_t denom = vaddq_f32(v_one, vld1q_f32(tmp32 + j));
      float32x4_t prod = vmulq_f32(vdivq_f32(gv, denom), uv);
      if (row_wt) prod = vmulq_f32(prod, v_wt);
      vst1q_f32(tmp32 + j, bf16_round_v4(prod));
    }
    for (uint32_t g = 0; g < nn; g += 32u) {
      act_quant_32_neon_to_f16(tmp32 + g, ap + g);
    }
  }
}

static inline void bf16_to_f16_row(const uint16_t* src, __fp16* dst, int K) {
  int i = 0;
  for (; i + 8 <= K; i += 8) {
    uint16x8_t b = vld1q_u16(src + i);
    uint32x4_t lo = vshll_n_u16(vget_low_u16(b), 16);
    uint32x4_t hi = vshll_n_u16(vget_high_u16(b), 16);
    float16x4_t hlo = vcvt_f16_f32(vreinterpretq_f32_u32(lo));
    float16x4_t hhi = vcvt_f16_f32(vreinterpretq_f32_u32(hi));
    vst1q_f16(dst + i, vcombine_f16(hlo, hhi));
  }
  for (; i < K; ++i) dst[i] = (__fp16)bf16_to_f32(src[i]);
}

static inline float dequant_mxfp4_neon(const uint8_t* wp, const uint8_t* sp, __fp16* dst, int N, int K, uint32_t striped) {
  const int G = K / 32;
  const size_t n_sc = (size_t)N * (size_t)G;
  uint8x16_t vmax = vdupq_n_u8(0);
  const uint8x16_t v255 = vdupq_n_u8(255);
  size_t si = 0;
  for (; si + 16 <= n_sc; si += 16) {
    uint8x16_t v = vld1q_u8(sp + si);
    vmax = vmaxq_u8(vmax, vbicq_u8(v, vceqq_u8(v, v255)));
  }
  uint8_t s_max = vmaxvq_u8(vmax);
  for (; si < n_sc; ++si) {
    uint8_t c = sp[si];
    if (c != 255u && c > s_max) s_max = c;
  }
  const int shift = (s_max > 0) ? (130 - (int)s_max) : 0;
  const float shift_mul = ds_pow2(shift);
  const float inv_scale = ds_pow2(-shift);

  // E2M1 values have zero low bytes in binary16. Include the sign bit
  // in each table entry to preserve negative zero without a separate sign path.
  static const uint8_t tbl_hi[16] = {
      0x00, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, 0x80, 0xb8, 0xbc, 0xbe, 0xc0, 0xc2, 0xc4, 0xc6};
  const uint8x16_t lut = vld1q_u8(tbl_hi);
  for (int row = 0; row < N; ++row) {
    // Strip starts are multiples of four. The scales always remain row-major.
    const uint8_t* wr = striped ? wp + (size_t)(row & ~3) * (K / 2) + (row & 3) * 16
                                : wp + (size_t)row * (K / 2);
    const uint8_t* sr = sp + (size_t)row * G;
    __fp16* dr = dst + (size_t)row * K;
    for (int g = 0; g < G; ++g) {
      const uint8_t sc_code = sr[g];
      float sc;
      if (sc_code == 255u) {
        sc = NAN;
      } else {
        uint32_t sb = (sc_code == 0u) ? 0x00400000u : ((uint32_t)sc_code << 23);
        memcpy(&sc, &sb, 4);
        sc *= shift_mul;
      }
      const float16x8_t vsc = vdupq_n_f16((__fp16)sc);
      const uint8x16_t bytes = vld1q_u8(wr + g * (striped ? 64 : 16));
      const uint8x16_t lo = vqtbl1q_u8(lut, vandq_u8(bytes, vdupq_n_u8(15)));
      const uint8x16_t hi = vqtbl1q_u8(lut, vshrq_n_u8(bytes, 4));
      const uint8x16x2_t z = vzipq_u8(lo, hi);
      for (unsigned j = 0; j < 2; ++j) {
        const float16x8_t p = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(z.val[j]), 8));
        const float16x8_t q = vreinterpretq_f16_u16(vshll_n_u8(vget_high_u8(z.val[j]), 8));
        vst1q_f16(dr + g * 32 + j * 16, vmulq_f16(p, vsc));
        vst1q_f16(dr + g * 32 + j * 16 + 8, vmulq_f16(q, vsc));
      }
    }
  }
  return inv_scale;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static inline bool bnns_gemm(const void* a_ptr, int m, int k, const void* b_ptr, int n, void* c_ptr, float alpha,
                             Buf* ws_buf) {
  BNNSNDArrayDescriptor ad = make_desc((void*)a_ptr, m, k, BNNSDataTypeFloat16);
  BNNSNDArrayDescriptor bd = make_desc((void*)b_ptr, n, k, BNNSDataTypeFloat16);
  BNNSNDArrayDescriptor cd = make_desc(c_ptr, m, n, BNNSDataTypeFloat32);
  BNNSFilterParameters fp;
  memset(&fp, 0, sizeof(fp));
  fp.n_threads = 1;
  const ssize_t need = BNNSMatMulWorkspaceSize(false, true, alpha, &ad, &bd, &cd, &fp);
  if (need < 0) return false;
  if (need > 0 && !buf_ensure(ws_buf, (size_t)need)) return false;
  return BNNSMatMul(false, true, alpha, &ad, &bd, &cd, need > 0 ? ws_buf->ptr : NULL, &fp) == 0;
}
#pragma clang diagnostic pop

int tf_dsv41_amx_experts(const uint16_t* hq2_bf16, const float* wts_f32, const uint32_t* slots, const uint32_t* pairs,
                         const TfDsv41HostExpertPtrs* table, const uint32_t* tiles0, uint16_t* eout_bf16, uint32_t H,
                         uint32_t W, uint32_t topk, float swiglu_limit, uint32_t striped) {
  const uint32_t n_gpu_tiles = tiles0[0];
  const uint32_t n_cpu = tiles0[1];
  if (n_cpu == 0) return 0;

  const uint32_t m = n_cpu < 512u ? n_cpu : 512u;
  const uint32_t* cpu_slots_raw = tiles0 + 4u * (1u + n_gpu_tiles);
  uint32_t order[512];
  for (uint32_t i = 0; i < m; ++i) order[i] = cpu_slots_raw[i];
  // Sort descending by row count (LPT scheduling) so heaviest experts start first -> zero tail stragglers.
  for (uint32_t i = 1; i < m; ++i) {
    const uint32_t key = order[i];
    const uint32_t key_nr = slots[3u * key + 2u];
    uint32_t j = i;
    while (j > 0 && slots[3u * order[j - 1u] + 2u] < key_nr) {
      order[j] = order[j - 1u];
      --j;
    }
    order[j] = key;
  }

  const size_t kShards = 4u * 4u;  // 4 P-clusters * tpc threads/cluster
  const uint32_t kNbUp = 384u;             // L2-hot strip (multiple of 32 for act_quant!)
  const uint32_t kNbDown = 512u;           // L2-hot strip
  _Atomic uint32_t next_idx = 0;
  _Atomic int err = 0;
  _Atomic uint32_t* p_next = &next_idx;
  _Atomic int* p_err = &err;
  const uint32_t* p_order = order;

  run_amx_shards(kShards, ^(size_t tid) {
    (void)tid;
    ThreadScratch* ts = get_ts();
    if (!ts) {
      atomic_store_explicit(p_err, 4, memory_order_relaxed);
      return;
    }
    const size_t w_cap = ((size_t)kNbUp * H > (size_t)kNbDown * W) ? ((size_t)kNbUp * H) : ((size_t)kNbDown * W);
    if (!buf_ensure(&ts->w16, w_cap * sizeof(__fp16))) {
      atomic_store_explicit(p_err, 4, memory_order_relaxed);
      return;
    }

    while (true) {
      const uint32_t idx = atomic_fetch_add_explicit(p_next, 1u, memory_order_relaxed);
      if (idx >= m) break;
      const uint32_t s = p_order[idx];
      const uint32_t exp_id = slots[3u * s];
      const uint32_t first = slots[3u * s + 1u];
      const uint32_t nr = slots[3u * s + 2u];
      if (nr == 0) continue;
      const TfDsv41HostExpertPtrs w = table[exp_id];

      const size_t x_need = (size_t)nr * H;
      const size_t act_need = (size_t)nr * W;
      const size_t g_need = (size_t)nr * kNbUp;
      const size_t o_need = (size_t)nr * kNbDown;
      if (!buf_ensure(&ts->x16, x_need * sizeof(__fp16)) || !buf_ensure(&ts->act16, act_need * sizeof(__fp16)) ||
          !buf_ensure(&ts->g32, g_need * sizeof(float)) || !buf_ensure(&ts->u32, g_need * sizeof(float)) ||
          !buf_ensure(&ts->out32, o_need * sizeof(float)) ||
          !buf_ensure(&ts->tmp32, ((size_t)kNbUp + (size_t)nr) * sizeof(float))) {
        atomic_store_explicit(p_err, 4, memory_order_relaxed);
        return;
      }

      __fp16* x16 = (__fp16*)ts->x16.ptr;
      __fp16* act16 = (__fp16*)ts->act16.ptr;
      __fp16* w16 = (__fp16*)ts->w16.ptr;
      float* g32 = (float*)ts->g32.ptr;
      float* u32 = (float*)ts->u32.ptr;
      float* out32 = (float*)ts->out32.ptr;
      float* tmp32 = (float*)ts->tmp32.ptr;
      float* rw = tmp32 + kNbUp;

      for (uint32_t r = 0; r < nr; ++r) {
        const uint32_t pair = pairs[first + r];
        rw[r] = wts_f32[pair];
        bf16_to_f16_row(hq2_bf16 + (size_t)(pair / topk) * H, x16 + (size_t)r * H, (int)H);
      }

      for (uint32_t n0 = 0; n0 < W; n0 += kNbUp) {
        const uint32_t nn = (n0 + kNbUp <= W) ? kNbUp : (W - n0);
        const float inv1 = dequant_mxfp4_neon(w.w1p + (size_t)n0 * (H / 2u), w.w1s + (size_t)n0 * (H / 32u), w16,
                                              (int)nn, (int)H, striped);
        if (!bnns_gemm(x16, (int)nr, (int)H, w16, (int)nn, g32, inv1, &ts->ws)) {
          atomic_store_explicit(p_err, 1, memory_order_relaxed);
          return;
        }
        const float inv3 = dequant_mxfp4_neon(w.w3p + (size_t)n0 * (H / 2u), w.w3s + (size_t)n0 * (H / 32u), w16,
                                              (int)nn, (int)H, striped);
        if (!bnns_gemm(x16, (int)nr, (int)H, w16, (int)nn, u32, inv3, &ts->ws)) {
          atomic_store_explicit(p_err, 2, memory_order_relaxed);
          return;
        }
        swiglu_actq_rows(g32, u32, act16 + n0, tmp32, nr, nn, W, rw, swiglu_limit);
      }

      for (uint32_t n0 = 0; n0 < H; n0 += kNbDown) {
        const uint32_t nn = (n0 + kNbDown <= H) ? kNbDown : (H - n0);
        const float inv2 = dequant_mxfp4_neon(w.w2p + (size_t)n0 * (W / 2u), w.w2s + (size_t)n0 * (W / 32u), w16,
                                              (int)nn, (int)W, striped);
        if (!bnns_gemm(act16, (int)nr, (int)W, w16, (int)nn, out32, inv2, &ts->ws)) {
          atomic_store_explicit(p_err, 3, memory_order_relaxed);
          return;
        }
        for (uint32_t r = 0; r < nr; ++r) {
          f32_to_bf16_row(out32 + (size_t)r * nn, eout_bf16 + (size_t)(first + r) * H + n0, (int)nn);
        }
      }
    }
  });
  return atomic_load_explicit(&err, memory_order_relaxed);
}

// Fast 8x8 NEON transpose for 16-bit elements in registers.
static inline void transpose_8x8_u16(uint16x8_t* r) {
  uint16x8_t t0 = vtrn1q_u16(r[0], r[1]);
  uint16x8_t t1 = vtrn2q_u16(r[0], r[1]);
  uint16x8_t t2 = vtrn1q_u16(r[2], r[3]);
  uint16x8_t t3 = vtrn2q_u16(r[2], r[3]);
  uint16x8_t t4 = vtrn1q_u16(r[4], r[5]);
  uint16x8_t t5 = vtrn2q_u16(r[4], r[5]);
  uint16x8_t t6 = vtrn1q_u16(r[6], r[7]);
  uint16x8_t t7 = vtrn2q_u16(r[6], r[7]);

  uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
  uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
  uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
  uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
  uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
  uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
  uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
  uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

  r[0] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
  r[1] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
  r[2] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
  r[3] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
  r[4] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
  r[5] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
  r[6] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
  r[7] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
}

// TF-13B: Pack row-major bf16 [R_valid][H] -> ANE planar fp16 [H][S] (zero-padded for r >= R_valid).
void tf_dsv41_bf16_to_ane_f16(const uint16_t* src, uint16_t* dst, uint32_t R_valid, uint32_t H, uint32_t S) {
  const uint16x8_t vzero = vdupq_n_u16(0);
  for (uint32_t r0 = 0; r0 < S; r0 += 8u) {
    for (uint32_t h0 = 0; h0 < H; h0 += 8u) {
      uint16x8_t blk[8];
      for (uint32_t k = 0; k < 8u; ++k) {
        if (r0 + k < R_valid) {
          uint16x8_t b = vld1q_u16(src + (size_t)(r0 + k) * H + h0);
          uint32x4_t lo = vshll_n_u16(vget_low_u16(b), 16);
          uint32x4_t hi = vshll_n_u16(vget_high_u16(b), 16);
          float16x8_t f = vcombine_f16(vcvt_f16_f32(vreinterpretq_f32_u32(lo)), vcvt_f16_f32(vreinterpretq_f32_u32(hi)));
          blk[k] = vreinterpretq_u16_f16(f);
        } else {
          blk[k] = vzero;
        }
      }
      transpose_8x8_u16(blk);
      for (uint32_t k = 0; k < 8u; ++k) {
        vst1q_u16(dst + (size_t)(h0 + k) * S + r0, blk[k]);
      }
    }
  }
}

// TF-13B: Unpack ANE planar fp16 [H][S] * inv_scale -> row-major bf16 [R_valid][H].
void tf_dsv41_ane_f16_to_bf16(const uint16_t* src, uint16_t* dst, uint32_t R_valid, uint32_t H, uint32_t S,
                              float inv_scale) {
  const float32x4_t vsc = vdupq_n_f32(inv_scale);
  const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
  const uint32x4_t v_one = vdupq_n_u32(1u);
  const uint32x4_t v_exp = vdupq_n_u32(0x7F800000u);
  const uint32x4_t v_man = vdupq_n_u32(0x007FFFFFu);
  const uint32x4_t v_nan = vdupq_n_u32(0x7FC0u);
  for (uint32_t r0 = 0; r0 < R_valid; r0 += 8u) {
    const uint32_t rmax = (r0 + 8u <= R_valid) ? 8u : (R_valid - r0);
    for (uint32_t h0 = 0; h0 < H; h0 += 8u) {
      uint16x8_t blk[8];
      for (uint32_t k = 0; k < 8u; ++k) {
        float16x8_t f = vreinterpretq_f16_u16(vld1q_u16(src + (size_t)(h0 + k) * S + r0));
        float32x4_t lo = vmulq_f32(vcvt_f32_f16(vget_low_f16(f)), vsc);
        float32x4_t hi = vmulq_f32(vcvt_f32_f16(vget_high_f16(f)), vsc);
        uint32x4_t b0 = vreinterpretq_u32_f32(lo);
        uint32x4_t b1 = vreinterpretq_u32_f32(hi);
        uint32x4_t q0 = vshrq_n_u32(vaddq_u32(vaddq_u32(b0, v_7fff), vandq_u32(vshrq_n_u32(b0, 16), v_one)), 16);
        uint32x4_t q1 = vshrq_n_u32(vaddq_u32(vaddq_u32(b1, v_7fff), vandq_u32(vshrq_n_u32(b1, 16), v_one)), 16);
        uint32x4_t nan0 = vandq_u32(vceqq_u32(vandq_u32(b0, v_exp), v_exp), vtstq_u32(b0, v_man));
        uint32x4_t nan1 = vandq_u32(vceqq_u32(vandq_u32(b1, v_exp), v_exp), vtstq_u32(b1, v_man));
        q0 = vbslq_u32(nan0, v_nan, q0);
        q1 = vbslq_u32(nan1, v_nan, q1);
        blk[k] = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
      }
      transpose_8x8_u16(blk);
      for (uint32_t k = 0; k < rmax; ++k) {
        vst1q_u16(dst + (size_t)(r0 + k) * H + h0, blk[k]);
      }
    }
  }
}
