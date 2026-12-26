// INNOV-42 v3: Intra-expert ALL-P-CORE parallel CPU SME2 (M4 Max 12P / 2 SME2) & AMX (M3 Ultra 24P / 4 AMX)
// EXL3 MCG/MUL1 routed-expert prefill co-execution.
// DeepSeek-V4.1's router concentrates 10-25% of all 24,576 routes into just 1-6 heavy experts (M = 600..2200 rows each!).
// Rather than 1 thread/expert (which left 21/24 cores idle!), v3 parallelizes EVERY stage of each heavy expert across
// ALL P-cores: shared L2/SLC-hot W_slab[K, NB] (dequantized ONCE across all P-cores), multi-core row-sliced
// BNNSMatMul(transB=false, n_threads=1) + fused WHT-128 rotate_out + lock-free direct yr_f32 accumulate.
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

typedef struct TfDsv41HostExl3Mat {
  const uint8_t* trellis;
  const uint16_t* su;
  const uint16_t* sv;
  uint64_t tile_k_stride;
  uint64_t tile_n_stride;
  uint32_t halves;
  uint32_t codebook;
  uint32_t su_signs;
  uint32_t sv_signs;
} TfDsv41HostExl3Mat;

typedef struct SmeBuf {
  void* ptr;
  size_t bytes;
} SmeBuf;

static bool sme_buf_ensure(SmeBuf* b, size_t need) {
  if (need <= b->bytes) return true;
  void* p = NULL;
  if (posix_memalign(&p, 64, need) != 0) return false;
  free(b->ptr);
  b->ptr = p;
  b->bytes = need;
  return true;
}

typedef struct SmeSharedScratch {
  SmeBuf x_rot_g;  // [M, H] fp16
  SmeBuf x_rot_u;  // [M, H] fp16
  SmeBuf w_slab;   // [K, NB] fp16 (shared read-only across all P-cores, <= 7.5 MiB -> SLC-hot!)
  SmeBuf y_slab;   // [M, NB] f32
  SmeBuf gate_bf;  // [M, W] bf16
  SmeBuf up_bf;    // [M, W] bf16
  SmeBuf act_rot;  // [M, W] fp16
} SmeSharedScratch;

static pthread_mutex_t g_sme_mu = PTHREAD_MUTEX_INITIALIZER;
static SmeSharedScratch g_sme_sc = {0};

static int detect_pcores(void) {
  static int cached = 0;
  if (cached > 0) return cached;
  int n = 0;
  size_t len = sizeof(n);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, NULL, 0) != 0 || n <= 0) {
    len = sizeof(n);
    if (sysctlbyname("hw.physicalcpu", &n, &len, NULL, 0) != 0 || n <= 0) n = 8;
  }
  if (n > 24) n = 24;
  cached = n;
  return cached;
}

static int sme_profile_enabled(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* e = getenv("TF_DSV41_SME_PROFILE");
    cached = (e && e[0] == '1') ? 1 : 0;
  }
  return cached;
}

static inline uint64_t sme_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline float sme_bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline uint16_t sme_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline uint16x4_t sme_f32x4_to_bf16x4(float32x4_t v) {
  uint32x4_t u = vreinterpretq_u32_f32(v);
  uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7fffffffu));
  uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7f800000u));
  uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
  uint32x4_t rounded = vshrq_n_u32(vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), lsb), 16);
  uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x40u));
  return vmovn_u32(vbslq_u32(is_nan, nan_val, rounded));
}

static inline float sme_scale(const uint16_t* p, uint32_t i, uint32_t signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  __fp16 h;
  memcpy(&h, p + i, 2);
  return (float)h;
}

static inline void unpack_scales_128(const uint16_t* p, uint32_t b, uint32_t signs, float out[128]) {
  if (signs) {
    for (uint32_t w = 0; w < 8u; ++w) {
      uint32_t bits = p[(b >> 4) + w];
      float* dst = out + w * 16u;
      for (uint32_t k = 0; k < 16u; ++k) dst[k] = ((bits >> k) & 1u) ? -1.0f : 1.0f;
    }
  } else {
    const __fp16* hp = (const __fp16*)(p + b);
    for (uint32_t i = 0; i < 128u; i += 4u) {
      vst1q_f32(out + i, vcvt_f32_f16(vld1_f16(hp + i)));
    }
  }
}

// Inline NEON 4-wide bit-exact MCG decode (0/65536 mismatches vs Metal tf_fast_mcg).
static inline float16x4_t mcg_neon4(uint32x4_t st) {
  const uint32x4_t v_mul  = vdupq_n_u32(0xCBAC1FEDu);
  const uint32x4_t v_mask = vdupq_n_u32(0x8FFF8FFFu);
  const uint32x4_t v_xor  = vdupq_n_u32(0x3B603B60u);
  uint32x4_t v = veorq_u32(vandq_u32(vmulq_u32(st, v_mul), v_mask), v_xor);
  float16x8_t h8 = vreinterpretq_f16_u32(v);
  return vget_low_f16(vpaddq_f16(h8, h8));
}

// Inline NEON 4-wide bit-exact MUL1 decode (0/65536 mismatches vs Metal tf_fast_mul1).
static inline float16x4_t mul1_neon4(uint32x4_t st) {
  const uint32x4_t v_mul = vdupq_n_u32(0x83DCD12Du);
  const uint32x4_t v_mff = vdupq_n_u32(0x00FF00FFu);
  uint32x4_t x = vmulq_u32(st, v_mul);
  uint32x4_t bs = vaddq_u32(vandq_u32(x, v_mff), vandq_u32(vshrq_n_u32(x, 8), v_mff));
  uint32x4_t sum = vorrq_u32(vaddq_u32(bs, vshrq_n_u32(bs, 16)), vdupq_n_u32(0x6400u));
  uint16x4_t u16 = vmovn_u32(sum);
  float16x4_t hs = vreinterpret_f16_u16(u16);
  const uint16_t a_bits = 0x1EEEu, b_bits = 0xC931u;
  __fp16 a_h, b_h;
  memcpy(&a_h, &a_bits, 2);
  memcpy(&b_h, &b_bits, 2);
  return vfma_f16(vdup_n_f16(b_h), hs, vdup_n_f16(a_h));
}

static inline float16x4_t decode_book_neon4(uint32x4_t st, uint32_t codebook) {
  return (codebook == 1u) ? mcg_neon4(st) : mul1_neon4(st);
}

static inline void transpose_store_8x8_f16(const __fp16* src, int src_stride, __fp16* dst, int dst_stride) {
  uint16x8_t r0 = vreinterpretq_u16_f16(vld1q_f16(src + 0 * src_stride));
  uint16x8_t r1 = vreinterpretq_u16_f16(vld1q_f16(src + 1 * src_stride));
  uint16x8_t r2 = vreinterpretq_u16_f16(vld1q_f16(src + 2 * src_stride));
  uint16x8_t r3 = vreinterpretq_u16_f16(vld1q_f16(src + 3 * src_stride));
  uint16x8_t r4 = vreinterpretq_u16_f16(vld1q_f16(src + 4 * src_stride));
  uint16x8_t r5 = vreinterpretq_u16_f16(vld1q_f16(src + 5 * src_stride));
  uint16x8_t r6 = vreinterpretq_u16_f16(vld1q_f16(src + 6 * src_stride));
  uint16x8_t r7 = vreinterpretq_u16_f16(vld1q_f16(src + 7 * src_stride));

  uint16x8_t a0 = vtrn1q_u16(r0, r1), a1 = vtrn2q_u16(r0, r1);
  uint16x8_t a2 = vtrn1q_u16(r2, r3), a3 = vtrn2q_u16(r2, r3);
  uint16x8_t a4 = vtrn1q_u16(r4, r5), a5 = vtrn2q_u16(r4, r5);
  uint16x8_t a6 = vtrn1q_u16(r6, r7), a7 = vtrn2q_u16(r6, r7);

  uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
  uint32x4_t b2 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
  uint32x4_t b1 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
  uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
  uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
  uint32x4_t b6 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
  uint32x4_t b5 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
  uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));

  uint64x2_t c0 = vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4));
  uint64x2_t c4 = vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b4));
  uint64x2_t c1 = vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5));
  uint64x2_t c5 = vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b5));
  uint64x2_t c2 = vtrn1q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6));
  uint64x2_t c6 = vtrn2q_u64(vreinterpretq_u64_u32(b2), vreinterpretq_u64_u32(b6));
  uint64x2_t c3 = vtrn1q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7));
  uint64x2_t c7 = vtrn2q_u64(vreinterpretq_u64_u32(b3), vreinterpretq_u64_u32(b7));

  vst1q_f16(dst + 0 * dst_stride, vreinterpretq_f16_u64(c0));
  vst1q_f16(dst + 1 * dst_stride, vreinterpretq_f16_u64(c1));
  vst1q_f16(dst + 2 * dst_stride, vreinterpretq_f16_u64(c2));
  vst1q_f16(dst + 3 * dst_stride, vreinterpretq_f16_u64(c3));
  vst1q_f16(dst + 4 * dst_stride, vreinterpretq_f16_u64(c4));
  vst1q_f16(dst + 5 * dst_stride, vreinterpretq_f16_u64(c5));
  vst1q_f16(dst + 6 * dst_stride, vreinterpretq_f16_u64(c6));
  vst1q_f16(dst + 7 * dst_stride, vreinterpretq_f16_u64(c7));
}

static inline void store_tile16x16_colmajor(const __fp16 t[16][16], __fp16* dst, int nb_cols) {
  transpose_store_8x8_f16(&t[0][0], 16, dst + 0 * nb_cols + 0, nb_cols);
  transpose_store_8x8_f16(&t[8][0], 16, dst + 0 * nb_cols + 8, nb_cols);
  transpose_store_8x8_f16(&t[0][8], 16, dst + 8 * nb_cols + 0, nb_cols);
  transpose_store_8x8_f16(&t[8][8], 16, dst + 8 * nb_cols + 8, nb_cols);
}

static inline uint32_t st_h4(const uint32_t ws[3], int M) {
  int bit = 16 + (M + 1) * 2;
  int wi = bit >> 5, off = bit & 31;
  if (off <= 16) return (ws[wi] >> (16 - off)) & 0xFFFFu;
  return ((ws[wi] << (off - 16)) | (ws[wi + 1] >> (48 - off))) & 0xFFFFu;
}

static inline uint32_t st_h5(const uint32_t ws[4], int M) {
  int bit = 16 + ((5 * M + 4 + (M & 1)) >> 1);
  int wi = bit >> 5, off = bit & 31;
  if (off <= 16) return (ws[wi] >> (16 - off)) & 0xFFFFu;
  return ((ws[wi] << (off - 16)) | (ws[wi + 1] >> (48 - off))) & 0xFFFFu;
}

static inline uint32_t st_h6(const uint32_t ws[4], int M) {
  int bit = 16 + (M + 1) * 3;
  int wi = bit >> 5, off = bit & 31;
  if (off <= 16) return (ws[wi] >> (16 - off)) & 0xFFFFu;
  return ((ws[wi] << (off - 16)) | (ws[wi + 1] >> (48 - off))) & 0xFFFFu;
}

// Dequant column tiles [nt_start .. nt_end) inside slab [n0 .. n0 + nb_cols) directly into W_slab[K][nb_cols].
static void dequant_exl3_nt_range(
    const TfDsv41HostExl3Mat* m, int K, int n0, int nb_cols, int nt_start, int nt_end, __fp16* __restrict W_slab) {
  const int kt_cnt = K >> 4;
  const int nt0 = n0 >> 4;
  const uint64_t ks = m->tile_k_stride;
  const uint64_t ns = m->tile_n_stride;
  const uint32_t H = m->halves;
  const uint32_t book = m->codebook;
  __fp16 tile[16][16] __attribute__((aligned(32)));

  if (H == 5u) {
    for (int nt = nt_start; nt < nt_end; ++nt) {
      const uint8_t* col_base = m->trellis + (uint64_t)(nt0 + nt) * ns;
      for (int kt = 0; kt < kt_cnt; ++kt) {
        const uint32_t* q = (const uint32_t*)(col_base + (uint64_t)kt * ks);
        uint32_t prev_w2 = q[19];
        for (int l = 0; l < 8; l += 2) {
          int b32 = (l >> 1) * 5;
          uint32_t q0 = q[b32 + 0], q1 = q[b32 + 1], q2 = q[b32 + 2], q3 = q[b32 + 3], q4 = q[b32 + 4];
          uint32_t wse[4] = { prev_w2, q0, q1, q2 };
          uint32_t wso[4] = { q2 >> 16, (q2 << 16) | (q3 >> 16), (q3 << 16) | (q4 >> 16), q4 << 16 };
          prev_w2 = q4;
          #define DO_L5(WS, LIDX) do { \
            __fp16* r0 = &tile[(LIDX)][0]; \
            __fp16* r8 = &tile[(LIDX) + 8][0]; \
            uint32x4_t s0 = { st_h5(WS,0),  st_h5(WS,1),  st_h5(WS,8),  st_h5(WS,9)  }; \
            uint32x4_t s1 = { st_h5(WS,16), st_h5(WS,17), st_h5(WS,24), st_h5(WS,25) }; \
            uint32x4_t s2 = { st_h5(WS,2),  st_h5(WS,3),  st_h5(WS,10), st_h5(WS,11) }; \
            uint32x4_t s3 = { st_h5(WS,18), st_h5(WS,19), st_h5(WS,26), st_h5(WS,27) }; \
            uint32x4_t s4 = { st_h5(WS,4),  st_h5(WS,5),  st_h5(WS,12), st_h5(WS,13) }; \
            uint32x4_t s5 = { st_h5(WS,20), st_h5(WS,21), st_h5(WS,28), st_h5(WS,29) }; \
            uint32x4_t s6 = { st_h5(WS,6),  st_h5(WS,7),  st_h5(WS,14), st_h5(WS,15) }; \
            uint32x4_t s7 = { st_h5(WS,22), st_h5(WS,23), st_h5(WS,30), st_h5(WS,31) }; \
            vst1_f16(r0 + 0,  decode_book_neon4(s0, book)); \
            vst1_f16(r0 + 4,  decode_book_neon4(s1, book)); \
            vst1_f16(r0 + 8,  decode_book_neon4(s2, book)); \
            vst1_f16(r0 + 12, decode_book_neon4(s3, book)); \
            vst1_f16(r8 + 0,  decode_book_neon4(s4, book)); \
            vst1_f16(r8 + 4,  decode_book_neon4(s5, book)); \
            vst1_f16(r8 + 8,  decode_book_neon4(s6, book)); \
            vst1_f16(r8 + 12, decode_book_neon4(s7, book)); \
          } while (0)
          DO_L5(wse, l);
          DO_L5(wso, l + 1);
          #undef DO_L5
        }
        store_tile16x16_colmajor(tile, W_slab + (size_t)(kt * 16) * nb_cols + nt * 16, nb_cols);
      }
    }
  } else if (H == 4u) {
    for (int nt = nt_start; nt < nt_end; ++nt) {
      const uint8_t* col_base = m->trellis + (uint64_t)(nt0 + nt) * ns;
      for (int kt = 0; kt < kt_cnt; ++kt) {
        const uint32_t* q = (const uint32_t*)(col_base + (uint64_t)kt * ks);
        uint32_t prev = q[15];
        for (int l = 0; l < 8; ++l) {
          uint32_t ws[3] = { prev, q[l * 2], q[l * 2 + 1] };
          prev = ws[2];
          __fp16* r0 = &tile[l][0];
          __fp16* r8 = &tile[l + 8][0];
          uint32x4_t s0 = { st_h4(ws,0),  st_h4(ws,1),  st_h4(ws,8),  st_h4(ws,9)  };
          uint32x4_t s1 = { st_h4(ws,16), st_h4(ws,17), st_h4(ws,24), st_h4(ws,25) };
          uint32x4_t s2 = { st_h4(ws,2),  st_h4(ws,3),  st_h4(ws,10), st_h4(ws,11) };
          uint32x4_t s3 = { st_h4(ws,18), st_h4(ws,19), st_h4(ws,26), st_h4(ws,27) };
          uint32x4_t s4 = { st_h4(ws,4),  st_h4(ws,5),  st_h4(ws,12), st_h4(ws,13) };
          uint32x4_t s5 = { st_h4(ws,20), st_h4(ws,21), st_h4(ws,28), st_h4(ws,29) };
          uint32x4_t s6 = { st_h4(ws,6),  st_h4(ws,7),  st_h4(ws,14), st_h4(ws,15) };
          uint32x4_t s7 = { st_h4(ws,22), st_h4(ws,23), st_h4(ws,30), st_h4(ws,31) };
          vst1_f16(r0 + 0,  decode_book_neon4(s0, book));
          vst1_f16(r0 + 4,  decode_book_neon4(s1, book));
          vst1_f16(r0 + 8,  decode_book_neon4(s2, book));
          vst1_f16(r0 + 12, decode_book_neon4(s3, book));
          vst1_f16(r8 + 0,  decode_book_neon4(s4, book));
          vst1_f16(r8 + 4,  decode_book_neon4(s5, book));
          vst1_f16(r8 + 8,  decode_book_neon4(s6, book));
          vst1_f16(r8 + 12, decode_book_neon4(s7, book));
        }
        store_tile16x16_colmajor(tile, W_slab + (size_t)(kt * 16) * nb_cols + nt * 16, nb_cols);
      }
    }
  } else { // H == 6u
    for (int nt = nt_start; nt < nt_end; ++nt) {
      const uint8_t* col_base = m->trellis + (uint64_t)(nt0 + nt) * ns;
      for (int kt = 0; kt < kt_cnt; ++kt) {
        const uint32_t* q = (const uint32_t*)(col_base + (uint64_t)kt * ks);
        uint32_t prev = q[23];
        for (int l = 0; l < 8; ++l) {
          uint32_t ws[4] = { prev, q[l * 3], q[l * 3 + 1], q[l * 3 + 2] };
          prev = ws[3];
          __fp16* r0 = &tile[l][0];
          __fp16* r8 = &tile[l + 8][0];
          uint32x4_t s0 = { st_h6(ws,0),  st_h6(ws,1),  st_h6(ws,8),  st_h6(ws,9)  };
          uint32x4_t s1 = { st_h6(ws,16), st_h6(ws,17), st_h6(ws,24), st_h6(ws,25) };
          uint32x4_t s2 = { st_h6(ws,2),  st_h6(ws,3),  st_h6(ws,10), st_h6(ws,11) };
          uint32x4_t s3 = { st_h6(ws,18), st_h6(ws,19), st_h6(ws,26), st_h6(ws,27) };
          uint32x4_t s4 = { st_h6(ws,4),  st_h6(ws,5),  st_h6(ws,12), st_h6(ws,13) };
          uint32x4_t s5 = { st_h6(ws,20), st_h6(ws,21), st_h6(ws,28), st_h6(ws,29) };
          uint32x4_t s6 = { st_h6(ws,6),  st_h6(ws,7),  st_h6(ws,14), st_h6(ws,15) };
          uint32x4_t s7 = { st_h6(ws,22), st_h6(ws,23), st_h6(ws,30), st_h6(ws,31) };
          vst1_f16(r0 + 0,  decode_book_neon4(s0, book));
          vst1_f16(r0 + 4,  decode_book_neon4(s1, book));
          vst1_f16(r0 + 8,  decode_book_neon4(s2, book));
          vst1_f16(r0 + 12, decode_book_neon4(s3, book));
          vst1_f16(r8 + 0,  decode_book_neon4(s4, book));
          vst1_f16(r8 + 4,  decode_book_neon4(s5, book));
          vst1_f16(r8 + 8,  decode_book_neon4(s6, book));
          vst1_f16(r8 + 12, decode_book_neon4(s7, book));
        }
        store_tile16x16_colmajor(tile, W_slab + (size_t)(kt * 16) * nb_cols + nt * 16, nb_cols);
      }
    }
  }
}

static inline void wht128_neon(float* __restrict v) {
  for (int i = 0; i < 128; i += 4) {
    float a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
    float e = a + b, f = a - b, g = c + d, h = c - d;
    v[i] = e + g; v[i + 1] = f + h; v[i + 2] = e - g; v[i + 3] = f - h;
  }
  for (int step = 4; step <= 64; step <<= 1) {
    for (int i = 0; i < 128; i += (step << 1)) {
      for (int j = 0; j < step; j += 4) {
        float32x4_t x = vld1q_f32(v + i + j);
        float32x4_t y = vld1q_f32(v + i + j + step);
        vst1q_f32(v + i + j, vaddq_f32(x, y));
        vst1q_f32(v + i + j + step, vsubq_f32(x, y));
      }
    }
  }
}

static inline BNNSNDArrayDescriptor sme_desc(void* p, int rows, int cols, BNNSDataType dt) {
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

static inline int e4m3_exp(float amax) {
  float sc = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  uint32_t b;
  memcpy(&b, &sc, 4);
  return (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

static inline float pow2_f32(int e) {
  uint32_t u = (uint32_t)(e + 127) << 23;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline uint32_t e4m3_code(float a, int neg) {
  uint32_t b;
  memcpy(&b, &a, 4);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  uint32_t c = (a < 0.015625f) ? (uint32_t)rintf(a * 512.0f) : ((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u));
  return neg ? (c | 0x80u) : c;
}

static inline float e4m3_val(uint32_t c) {
  uint16_t hbits = (uint16_t)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
  __fp16 h;
  memcpy(&h, &hbits, 2);
  return (float)h * 256.0f;
}

static inline bool mat_supported(const TfDsv41HostExl3Mat* m) {
  return m->trellis != NULL && m->su != NULL && m->sv != NULL &&
         (m->halves == 4u || m->halves == 5u || m->halves == 6u) &&
         (m->codebook == 1u || m->codebook == 2u);
}

uint32_t tf_dsv41_exl3_partition(
    const uint32_t* picks_orig,
    uint32_t* picks_gpu,
    const TfDsv41HostExl3Mat* gate_tab,
    const TfDsv41HostExl3Mat* up_tab,
    const TfDsv41HostExl3Mat* down_tab,
    uint32_t R,
    uint32_t K,
    uint32_t E,
    uint32_t cpu_pct,
    uint32_t* cpu_experts_out) {
  if (cpu_pct == 0u || E == 0u || E > 512u || R < 512u) return 0u;
  const uint32_t slots = R * K;
  uint32_t cnt[512];
  memset(cnt, 0, E * sizeof(uint32_t));
  for (uint32_t i = 0; i < slots; ++i) {
    uint32_t e = picks_orig[i];
    if (e < E) cnt[e]++;
  }

  uint32_t order[512];
  uint32_t elig = 0;
  const uint32_t min_m = (R >= 2048u) ? 64u : 32u;
  for (uint32_t e = 0; e < E; ++e) {
    if (cnt[e] >= min_m && mat_supported(&gate_tab[e]) && mat_supported(&up_tab[e]) && mat_supported(&down_tab[e])) {
      order[elig++] = e;
    }
  }
  if (elig == 0u) return 0u;

  for (uint32_t i = 1; i < elig; ++i) {
    uint32_t key = order[i];
    uint32_t kc = cnt[key];
    uint32_t j = i;
    while (j > 0 && cnt[order[j - 1]] < kc) {
      order[j] = order[j - 1];
      --j;
    }
    order[j] = key;
  }

  uint8_t is_cpu[512];
  memset(is_cpu, 0, E);
  const uint32_t target_routes = (uint32_t)(((uint64_t)slots * cpu_pct + 50u) / 100u);
  uint32_t assigned = 0;
  uint32_t n_cpu = 0;
  for (uint32_t i = 0; i < elig; ++i) {
    uint32_t e = order[i];
    if (n_cpu > 0u && assigned + cnt[e] > target_routes + cnt[e] / 2u) break;
    is_cpu[e] = 1;
    cpu_experts_out[n_cpu++] = e;
    assigned += cnt[e];
    if (assigned >= target_routes) break;
  }
  if (n_cpu == 0u) return 0u;

  for (uint32_t i = 0; i < slots; ++i) {
    uint32_t e = picks_orig[i];
    picks_gpu[i] = (e < E && is_cpu[e]) ? 0xFFFFFFFFu : e;
  }
  return n_cpu;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

int tf_dsv41_sme_exl3_experts(
    const uint16_t* hq2_bf16,
    const uint32_t* picks_orig,
    const float* wts_f32,
    const TfDsv41HostExl3Mat* gate_tab,
    const TfDsv41HostExl3Mat* up_tab,
    const TfDsv41HostExl3Mat* down_tab,
    const uint32_t* cpu_experts,
    uint32_t n_cpu,
    float* yr_f32,
    uint32_t R,
    uint32_t H,
    uint32_t W,
    uint32_t K,
    uint32_t E,
    float swiglu_limit) {
  const int do_prof = sme_profile_enabled();
  const uint64_t t_start = do_prof ? sme_now_ns() : 0;

  memset(yr_f32, 0, (size_t)R * H * sizeof(float));
  if (n_cpu == 0u) return 0;
  if (H > 5120u || W > 3072u) return -7;

  int16_t e2idx[512];
  for (uint32_t e = 0; e < E; ++e) e2idx[e] = -1;
  for (uint32_t i = 0; i < n_cpu; ++i) e2idx[cpu_experts[i]] = (int16_t)i;

  const uint32_t slots = R * K;
  uint32_t counts[512];
  uint32_t offsets[513];
  memset(counts, 0, n_cpu * sizeof(uint32_t));
  for (uint32_t s = 0; s < slots; ++s) {
    uint32_t e = picks_orig[s];
    if (e < E && e2idx[e] >= 0) counts[e2idx[e]]++;
  }
  uint32_t total_routes = 0;
  uint32_t max_M = 0;
  for (uint32_t i = 0; i < n_cpu; ++i) {
    offsets[i] = total_routes;
    total_routes += counts[i];
    if (counts[i] > max_M) max_M = counts[i];
  }
  offsets[n_cpu] = total_routes;
  if (total_routes == 0u) return 0;

  uint32_t* route_rows = (uint32_t*)malloc((size_t)total_routes * sizeof(uint32_t));
  float* route_wts = (float*)malloc((size_t)total_routes * sizeof(float));
  if (!route_rows || !route_wts) { free(route_rows); free(route_wts); return -1; }

  uint32_t cursor[512];
  memcpy(cursor, offsets, n_cpu * sizeof(uint32_t));
  for (uint32_t s = 0; s < slots; ++s) {
    uint32_t e = picks_orig[s];
    if (e < E) {
      int16_t idx = e2idx[e];
      if (idx >= 0) {
        uint32_t pos = cursor[idx]++;
        route_rows[pos] = s / K;
        route_wts[pos] = wts_f32[s];
      }
    }
  }

  const uint32_t NB_W = (W % 768u == 0u) ? 768u : ((W % 512u == 0u) ? 512u : 256u);
  const uint32_t NB_H = (H % 1024u == 0u) ? 1024u : ((H % 512u == 0u) ? 512u : 256u);
  const uint32_t NB_MAX = (NB_H > NB_W) ? NB_H : NB_W;
  const size_t w_need = ((size_t)H * NB_W > (size_t)W * NB_H) ? ((size_t)H * NB_W * 2) : ((size_t)W * NB_H * 2);

  pthread_mutex_lock(&g_sme_mu);
  if (!sme_buf_ensure(&g_sme_sc.x_rot_g, (size_t)max_M * H * 2) ||
      !sme_buf_ensure(&g_sme_sc.x_rot_u, (size_t)max_M * H * 2) ||
      !sme_buf_ensure(&g_sme_sc.w_slab,  w_need) ||
      !sme_buf_ensure(&g_sme_sc.y_slab,  (size_t)max_M * NB_MAX * 4) ||
      !sme_buf_ensure(&g_sme_sc.gate_bf, (size_t)max_M * W * 2) ||
      !sme_buf_ensure(&g_sme_sc.up_bf,   (size_t)max_M * W * 2) ||
      !sme_buf_ensure(&g_sme_sc.act_rot, (size_t)max_M * W * 2)) {
    pthread_mutex_unlock(&g_sme_mu);
    free(route_rows);
    free(route_wts);
    return -3;
  }

  __fp16* x_rot_g = (__fp16*)g_sme_sc.x_rot_g.ptr;
  __fp16* x_rot_u = (__fp16*)g_sme_sc.x_rot_u.ptr;
  __fp16* w_slab  = (__fp16*)g_sme_sc.w_slab.ptr;
  float*  y_slab  = (float*)g_sme_sc.y_slab.ptr;
  uint16_t* gate_bf = (uint16_t*)g_sme_sc.gate_bf.ptr;
  uint16_t* up_bf   = (uint16_t*)g_sme_sc.up_bf.ptr;
  __fp16* act_rot = (__fp16*)g_sme_sc.act_rot.ptr;

  const uint32_t P = (uint32_t)detect_pcores();
  const dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  const float inv_s128 = 0.08838834764831845f;
  const float32x4_t v_inv = vdupq_n_f32(inv_s128);

  BNNSFilterParameters fp;
  memset(&fp, 0, sizeof(fp));
  fp.n_threads = 1;
  fp.flags = BNNSFlagsUseClientPtr;
  const BNNSFilterParameters* fp_ptr = &fp;

  atomic_int failed = 0;
  atomic_int* fail_p = &failed;
  uint64_t prof_deq_ns = 0, prof_gemm_ns = 0, prof_rot_ns = 0;

  atomic_flag dup_locks[256];
  for (int i = 0; i < 256; ++i) atomic_flag_clear(&dup_locks[i]);
  atomic_flag* locks_p = dup_locks;

  for (uint32_t idx = 0; idx < n_cpu && atomic_load_explicit(fail_p, memory_order_relaxed) == 0; ++idx) {
    const uint32_t e = cpu_experts[idx];
    const uint32_t M = counts[idx];
    if (M == 0u) continue;
    const uint32_t off = offsets[idx];
    const uint32_t* r_rows = route_rows + off;
    const float* r_wts = route_wts + off;

    // Check monotonic row uniqueness (always unique in real top-k routing -> lock-free accumulate!)
    bool has_dup = false;
    for (uint32_t m = 1; m < M; ++m) {
      if (r_rows[m] == r_rows[m - 1]) { has_dup = true; break; }
    }

    const TfDsv41HostExl3Mat* mg = &gate_tab[e];
    const TfDsv41HostExl3Mat* mu = &up_tab[e];
    const TfDsv41HostExl3Mat* md = &down_tab[e];

    bool shared_su = (mg->su_signs == mu->su_signs) &&
                     (mg->su == mu->su || memcmp(mg->su, mu->su, mg->su_signs ? (H / 8u) : (H * 2u)) == 0);

    // Pre-unpack 1D scale vectors once per expert (tiny: 5120*4 = 20 KiB -> L1 hot across all M rows!)
    float su_g[5120], su_u[5120], sv_g[3072], sv_u[3072], su_d[3072], sv_d[5120];
    for (uint32_t b = 0; b < H; b += 128u) unpack_scales_128(mg->su, b, mg->su_signs, su_g + b);
    if (!shared_su) {
      for (uint32_t b = 0; b < H; b += 128u) unpack_scales_128(mu->su, b, mu->su_signs, su_u + b);
    }
    for (uint32_t b = 0; b < W; b += 128u) {
      unpack_scales_128(mg->sv, b, mg->sv_signs, sv_g + b);
      unpack_scales_128(mu->sv, b, mu->sv_signs, sv_u + b);
      unpack_scales_128(md->su, b, md->su_signs, su_d + b);
    }
    for (uint32_t b = 0; b < H; b += 128u) unpack_scales_128(md->sv, b, md->sv_signs, sv_d + b);

    const float* su_g_p = su_g;
    const float* su_u_p = su_u;
    const float* sv_g_p = sv_g;
    const float* sv_u_p = sv_u;
    const float* su_d_p = su_d;
    const float* sv_d_p = sv_d;

    const uint32_t nt_rot = (M < P) ? M : P;
    const uint32_t nt_gemm = ((M + 31u) / 32u < P) ? ((M + 31u) / 32u) : P;

    // 1. ALL-P-CORE input rotation for gate (and up if distinct)
    uint64_t t0 = do_prof ? sme_now_ns() : 0;
    dispatch_apply(nt_rot, dq, ^(size_t tid) {
      uint32_t m0 = (uint32_t)((uint64_t)tid * M / nt_rot);
      uint32_t m1 = (uint32_t)((uint64_t)(tid + 1) * M / nt_rot);
      for (uint32_t m = m0; m < m1; ++m) {
        const uint16_t* src = hq2_bf16 + (size_t)r_rows[m] * H;
        __fp16* dg = x_rot_g + (size_t)m * H;
        for (uint32_t b = 0; b < H; b += 128u) {
          float tmp[128];
          for (uint32_t i = 0; i < 128u; i += 4u) {
            float32x4_t fv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(src + b + i), 16));
            vst1q_f32(tmp + i, vmulq_f32(fv, vld1q_f32(su_g_p + b + i)));
          }
          wht128_neon(tmp);
          for (uint32_t i = 0; i < 128u; i += 4u) {
            vst1_f16(dg + b + i, vcvt_f16_f32(vmulq_f32(vld1q_f32(tmp + i), v_inv)));
          }
        }
        if (!shared_su) {
          __fp16* du = x_rot_u + (size_t)m * H;
          for (uint32_t b = 0; b < H; b += 128u) {
            float tmp[128];
            for (uint32_t i = 0; i < 128u; i += 4u) {
              float32x4_t fv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(src + b + i), 16));
              vst1q_f32(tmp + i, vmulq_f32(fv, vld1q_f32(su_u_p + b + i)));
            }
            wht128_neon(tmp);
            for (uint32_t i = 0; i < 128u; i += 4u) {
              vst1_f16(du + b + i, vcvt_f16_f32(vmulq_f32(vld1q_f32(tmp + i), v_inv)));
            }
          }
        }
      }
    });
    if (do_prof) prof_rot_ns += sme_now_ns() - t0;
    __fp16* xu_ptr = shared_su ? x_rot_g : x_rot_u;

    // 2. Gate projection: slabbed over NB_W=768 (dequant ONCE across all P cores -> row-parallel GEMM + fused rot_out)
    for (uint32_t n0 = 0; n0 < W; n0 += NB_W) {
      const uint32_t nb = (W - n0 < NB_W) ? (W - n0) : NB_W;
      const uint32_t nt_cnt = nb >> 4;
      const uint32_t nt_deq = (nt_cnt < P) ? nt_cnt : P;
      if (do_prof) t0 = sme_now_ns();
      dispatch_apply(nt_deq, dq, ^(size_t tid) {
        int s0 = (int)((uint64_t)tid * nt_cnt / nt_deq);
        int s1 = (int)((uint64_t)(tid + 1) * nt_cnt / nt_deq);
        dequant_exl3_nt_range(mg, (int)H, (int)n0, (int)nb, s0, s1, w_slab);
      });
      if (do_prof) { uint64_t t1 = sme_now_ns(); prof_deq_ns += t1 - t0; t0 = t1; }

      dispatch_apply(nt_gemm, dq, ^(size_t tid) {
        uint32_t m0 = (uint32_t)((uint64_t)tid * M / nt_gemm);
        uint32_t m1 = (uint32_t)((uint64_t)(tid + 1) * M / nt_gemm);
        uint32_t mc = m1 - m0;
        if (mc == 0u) return;
        BNNSNDArrayDescriptor dX = sme_desc(x_rot_g + (size_t)m0 * H, (int)mc, (int)H, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dW = sme_desc(w_slab, (int)H, (int)nb, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dY = sme_desc(y_slab + (size_t)m0 * nb, (int)mc, (int)nb, BNNSDataTypeFloat32);
        if (BNNSMatMul(false, false, 1.0f, &dX, &dW, &dY, NULL, fp_ptr) != 0) {
          atomic_store_explicit(fail_p, -4, memory_order_relaxed);
          return;
        }
        for (uint32_t m = m0; m < m1; ++m) {
          float* yr = y_slab + (size_t)m * nb;
          uint16_t* dst = gate_bf + (size_t)m * W + n0;
          for (uint32_t b = 0; b < nb; b += 128u) {
            wht128_neon(yr + b);
            const float* svp = sv_g_p + n0 + b;
            for (uint32_t i = 0; i < 128u; i += 4u) {
              float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(yr + b + i), v_inv), vld1q_f32(svp + i));
              vst1_u16(dst + b + i, sme_f32x4_to_bf16x4(v));
            }
          }
        }
      });
      if (do_prof) prof_gemm_ns += sme_now_ns() - t0;
      if (atomic_load_explicit(fail_p, memory_order_relaxed) != 0) break;
    }
    if (atomic_load_explicit(fail_p, memory_order_relaxed) != 0) break;

    // 3. Up projection: slabbed over NB_W=768
    for (uint32_t n0 = 0; n0 < W; n0 += NB_W) {
      const uint32_t nb = (W - n0 < NB_W) ? (W - n0) : NB_W;
      const uint32_t nt_cnt = nb >> 4;
      const uint32_t nt_deq = (nt_cnt < P) ? nt_cnt : P;
      if (do_prof) t0 = sme_now_ns();
      dispatch_apply(nt_deq, dq, ^(size_t tid) {
        int s0 = (int)((uint64_t)tid * nt_cnt / nt_deq);
        int s1 = (int)((uint64_t)(tid + 1) * nt_cnt / nt_deq);
        dequant_exl3_nt_range(mu, (int)H, (int)n0, (int)nb, s0, s1, w_slab);
      });
      if (do_prof) { uint64_t t1 = sme_now_ns(); prof_deq_ns += t1 - t0; t0 = t1; }

      dispatch_apply(nt_gemm, dq, ^(size_t tid) {
        uint32_t m0 = (uint32_t)((uint64_t)tid * M / nt_gemm);
        uint32_t m1 = (uint32_t)((uint64_t)(tid + 1) * M / nt_gemm);
        uint32_t mc = m1 - m0;
        if (mc == 0u) return;
        BNNSNDArrayDescriptor dX = sme_desc(xu_ptr + (size_t)m0 * H, (int)mc, (int)H, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dW = sme_desc(w_slab, (int)H, (int)nb, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dY = sme_desc(y_slab + (size_t)m0 * nb, (int)mc, (int)nb, BNNSDataTypeFloat32);
        if (BNNSMatMul(false, false, 1.0f, &dX, &dW, &dY, NULL, fp_ptr) != 0) {
          atomic_store_explicit(fail_p, -5, memory_order_relaxed);
          return;
        }
        for (uint32_t m = m0; m < m1; ++m) {
          float* yr = y_slab + (size_t)m * nb;
          uint16_t* dst = up_bf + (size_t)m * W + n0;
          for (uint32_t b = 0; b < nb; b += 128u) {
            wht128_neon(yr + b);
            const float* svp = sv_u_p + n0 + b;
            for (uint32_t i = 0; i < 128u; i += 4u) {
              float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(yr + b + i), v_inv), vld1q_f32(svp + i));
              vst1_u16(dst + b + i, sme_f32x4_to_bf16x4(v));
            }
          }
        }
      });
      if (do_prof) prof_gemm_ns += sme_now_ns() - t0;
      if (atomic_load_explicit(fail_p, memory_order_relaxed) != 0) break;
    }
    if (atomic_load_explicit(fail_p, memory_order_relaxed) != 0) break;

    // 4. ALL-P-CORE clamped SwiGLU * route weight + exact per-32 E4M3 act_quant + down rotate_in (vvexpf vectorized)
    if (do_prof) t0 = sme_now_ns();
    dispatch_apply(nt_rot, dq, ^(size_t tid) {
      uint32_t m0 = (uint32_t)((uint64_t)tid * M / nt_rot);
      uint32_t m1 = (uint32_t)((uint64_t)(tid + 1) * M / nt_rot);
      const int blk128 = 128;
      for (uint32_t m = m0; m < m1; ++m) {
        const uint16_t* gr = gate_bf + (size_t)m * W;
        const uint16_t* ur = up_bf + (size_t)m * W;
        const float wt = r_wts[m];
        __fp16* da = act_rot + (size_t)m * W;
        for (uint32_t b = 0; b < W; b += 128u) {
          float g_arr[128], u_arr[128], neg_g[128], exp_g[128], tmp[128];
          for (uint32_t i = 0; i < 128u; i += 4u) {
            float32x4_t gv4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(gr + b + i), 16));
            float32x4_t uv4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(ur + b + i), 16));
            vst1q_f32(g_arr + i, gv4);
            vst1q_f32(u_arr + i, uv4);
          }
          for (uint32_t i = 0; i < 128u; ++i) {
            float gv = g_arr[i];
            if (gv == gv && gv > swiglu_limit) gv = swiglu_limit;
            g_arr[i] = gv;
            neg_g[i] = -gv;
            float uv = u_arr[i];
            if (uv == uv) {
              if (uv > swiglu_limit) uv = swiglu_limit;
              else if (uv < -swiglu_limit) uv = -swiglu_limit;
            }
            u_arr[i] = uv;
          }
          vvexpf(exp_g, neg_g, &blk128);
          for (uint32_t g32 = 0; g32 < 128u; g32 += 32u) {
            float vals[32];
            float amax = 0.0f;
            int bad = 0;
            for (uint32_t i = 0; i < 32u; i += 4u) {
              float32x4_t gv4 = vld1q_f32(g_arr + g32 + i);
              float32x4_t uv4 = vld1q_f32(u_arr + g32 + i);
              float32x4_t ex4 = vld1q_f32(exp_g + g32 + i);
              float32x4_t s4 = vmulq_f32(vmulq_f32(vdivq_f32(gv4, vaddq_f32(vdupq_n_f32(1.0f), ex4)), uv4), vdupq_n_f32(wt));
              float32x4_t bf4 = vreinterpretq_f32_u32(vshll_n_u16(sme_f32x4_to_bf16x4(s4), 16));
              vst1q_f32(vals + i, bf4);
            }
            for (uint32_t i = 0; i < 32u; ++i) {
              float bf = vals[i];
              if (isfinite(bf)) {
                float af = fabsf(bf);
                if (af > amax) amax = af;
              } else {
                bad = 1;
              }
            }
            int e_q = e4m3_exp(amax);
            float inv_p2 = pow2_f32(-e_q);
            float p2 = pow2_f32(e_q);
            const float* sud = su_d_p + b + g32;
            for (uint32_t i = 0; i < 32u; ++i) {
              float qv;
              if (bad) {
                qv = NAN;
              } else {
                float a = fminf(fabsf(vals[i]) * inv_p2, 448.0f);
                qv = sme_bf16_to_f32(sme_f32_to_bf16(e4m3_val(e4m3_code(a, signbit(vals[i]))) * p2));
              }
              tmp[g32 + i] = qv * sud[i];
            }
          }
          wht128_neon(tmp);
          for (uint32_t i = 0; i < 128u; i += 4u) {
            vst1_f16(da + b + i, vcvt_f16_f32(vmulq_f32(vld1q_f32(tmp + i), v_inv)));
          }
        }
      }
    });
    if (do_prof) prof_rot_ns += sme_now_ns() - t0;

    // 5. Down projection: slabbed over NB_H=1024 + fused rotate_out + lock-free direct yr_f32 accumulate!
    for (uint32_t n0 = 0; n0 < H; n0 += NB_H) {
      const uint32_t nb = (H - n0 < NB_H) ? (H - n0) : NB_H;
      const uint32_t nt_cnt = nb >> 4;
      const uint32_t nt_deq = (nt_cnt < P) ? nt_cnt : P;
      if (do_prof) t0 = sme_now_ns();
      dispatch_apply(nt_deq, dq, ^(size_t tid) {
        int s0 = (int)((uint64_t)tid * nt_cnt / nt_deq);
        int s1 = (int)((uint64_t)(tid + 1) * nt_cnt / nt_deq);
        dequant_exl3_nt_range(md, (int)W, (int)n0, (int)nb, s0, s1, w_slab);
      });
      if (do_prof) { uint64_t t1 = sme_now_ns(); prof_deq_ns += t1 - t0; t0 = t1; }

      dispatch_apply(nt_gemm, dq, ^(size_t tid) {
        uint32_t m0 = (uint32_t)((uint64_t)tid * M / nt_gemm);
        uint32_t m1 = (uint32_t)((uint64_t)(tid + 1) * M / nt_gemm);
        uint32_t mc = m1 - m0;
        if (mc == 0u) return;
        BNNSNDArrayDescriptor dA = sme_desc(act_rot + (size_t)m0 * W, (int)mc, (int)W, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dW = sme_desc(w_slab, (int)W, (int)nb, BNNSDataTypeFloat16);
        BNNSNDArrayDescriptor dY = sme_desc(y_slab + (size_t)m0 * nb, (int)mc, (int)nb, BNNSDataTypeFloat32);
        if (BNNSMatMul(false, false, 1.0f, &dA, &dW, &dY, NULL, fp_ptr) != 0) {
          atomic_store_explicit(fail_p, -6, memory_order_relaxed);
          return;
        }
        for (uint32_t m = m0; m < m1; ++m) {
          float* yr = y_slab + (size_t)m * nb;
          uint32_t row = r_rows[m];
          float* dst = yr_f32 + (size_t)row * H + n0;
          uint32_t lk = row & 255u;
          if (has_dup) {
            while (atomic_flag_test_and_set_explicit(&locks_p[lk], memory_order_acquire)) {}
          }
          for (uint32_t b = 0; b < nb; b += 128u) {
            wht128_neon(yr + b);
            const float* svp = sv_d_p + n0 + b;
            for (uint32_t i = 0; i < 128u; i += 4u) {
              float32x4_t v = vmulq_f32(vmulq_f32(vld1q_f32(yr + b + i), v_inv), vld1q_f32(svp + i));
              // Match GPU exact BF16-rounded expert down output before FP32 combine accumulation.
              float32x4_t bf = vreinterpretq_f32_u32(vshll_n_u16(sme_f32x4_to_bf16x4(v), 16));
              vst1q_f32(dst + b + i, vaddq_f32(vld1q_f32(dst + b + i), bf));
            }
          }
          if (has_dup) {
            atomic_flag_clear_explicit(&locks_p[lk], memory_order_release);
          }
        }
      });
      if (do_prof) prof_gemm_ns += sme_now_ns() - t0;
      if (atomic_load_explicit(fail_p, memory_order_relaxed) != 0) break;
    }
  }

  pthread_mutex_unlock(&g_sme_mu);

  if (do_prof) {
    static atomic_uint call_cnt = 0;
    uint32_t c = atomic_fetch_add_explicit(&call_cnt, 1u, memory_order_relaxed);
    if ((c % 20u) == 0u) {
      double wall_ms = (double)(sme_now_ns() - t_start) * 1e-6;
      fprintf(stderr, "info: [INNOV-42 v3] call=%u R=%u n_cpu=%u routes=%u/%u (%.1f%%) P=%u wall=%.1fms (deq=%.1f gemm+out=%.1f rot+act=%.1f)\n",
              c, R, n_cpu, total_routes, slots, 100.0 * total_routes / slots, P, wall_ms,
              (double)prof_deq_ns * 1e-6, (double)prof_gemm_ns * 1e-6, (double)prof_rot_ns * 1e-6);
    }
  }

  free(route_rows);
  free(route_wts);
  return atomic_load_explicit(&failed, memory_order_relaxed);
}

#pragma clang diagnostic pop
