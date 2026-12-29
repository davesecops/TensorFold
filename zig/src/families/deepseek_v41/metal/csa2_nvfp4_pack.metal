// DeepSeek V4.1 Packed NVFP4 (288 B/row) KV packers and shared Flash-MLA-512 staging helpers (MSL 3.2/4.0, zero half).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp contract(off)

#define TF_ATTN_D 512u
#define TF_ATTN_WIN 128u
#define TF_ATTN_SEL 512u
#define TF_NVFP4_ROW_BYTES 288u
#define TF_NVFP4_SCALES_OFF 256u
#define TF_NVFP4_NAN_SCALE 0x7Fu
#define TF_NVFP4_NAN_NIBBLE_BYTE 0x11u
#define TF_NVFP4_H_TILE 16u
#define TF_NVFP4_K_TILE 16u
#define TF_NVFP4_D_SLICE 128u
#define TF_NVFP4_K_STRIDE 520u
#define TF_NVFP4_PART_STRIDE 516u
#define TF_NVFP4_SEGS 8u

constant constexpr float kTfNvfp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct TfAttnMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

struct TfNvfp4PackArgs {
  uint row0;
  uint count;
  uint pad0;
  uint pad1;
};

struct TfNvfp4PackRowsArgs {
  uint rows;
  uint max_rows;
  uint pad0;
  uint pad1;
};

struct TfAttnNvfp4Args {
  uint rows;
  uint heads;
  float scale;
  uint splits;
  uint o_groups;
  uint pad0;
};

static_assert(sizeof(TfAttnMeta) == 32u, "TfAttnMeta ABI mismatch");
static_assert(sizeof(TfNvfp4PackArgs) == 16u, "TfNvfp4PackArgs ABI mismatch");
static_assert(sizeof(TfNvfp4PackRowsArgs) == 16u, "TfNvfp4PackRowsArgs ABI mismatch");
static_assert(sizeof(TfAttnNvfp4Args) == 24u, "TfAttnNvfp4Args ABI mismatch");

// Width-independent keys per logical segment derived solely from the row's own key count (16-key aligned).
__attribute__((always_inline)) inline uint tf_nvfp4_per(uint total) {
  if (total <= TF_ATTN_WIN) return total;
  return ((total + TF_NVFP4_K_TILE * TF_NVFP4_SEGS - 1u) / (TF_NVFP4_K_TILE * TF_NVFP4_SEGS)) * TF_NVFP4_K_TILE;
}

// Power-of-two scale helpers for exact 0-ULP fused block-32 act_quant (matches csa2_attn.metal).
__attribute__((always_inline)) inline int tf_nvfp4_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

__attribute__((always_inline)) inline float tf_nvfp4_pow2(int e) {
  return as_type<float>(uint(e + 127) << 23u);
}

// Exact E4M3 magnitude encoder (0-ULP match to fused.metal tf_f_e4m3, zero half).
inline uint tf_nvfp4_e4m3_code(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
}

// Pure-FP32 IEEE E4M3 magnitude decode (0-ULP match to tf_f_e4m3v, 0x7F -> NAN, zero half).
__attribute__((always_inline)) inline float tf_nvfp4_e4m3_scale(uint c) {
  const uint u = c & 0x7Fu;
  if (u == TF_NVFP4_NAN_SCALE) return NAN;
  const uint e = (u >> 3u) & 15u;
  const uint m = u & 7u;
  return (e == 0u) ? (float(m) * 0x1p-9f) : as_type<float>(((e + 120u) << 23u) | (m << 20u));
}

// Ties-to-even E2M1 magnitude code (0..7), exact match to fused.metal tf_f_e2m1.
__attribute__((always_inline)) inline uint tf_nvfp4_e2m1_mag(float q) {
  const float m = min(fabs(q), 6.0f);
  if (m <= 0.25f) return 0u;
  if (m < 0.75f) return 1u;
  if (m <= 1.25f) return 2u;
  if (m < 1.75f) return 3u;
  if (m <= 2.5f) return 4u;
  if (m < 3.5f) return 5u;
  if (m <= 5.0f) return 6u;
  return 7u;
}

// Convergent simd_shuffle E2M1 LUT unpack (0-ULP bit-exact including -0.0 and NaN scales, zero half).
template <bool Uncond = false>
__attribute__((always_inline)) inline void tf_nvfp4_unpack8_shuffle(
    float fp4_lut, uint word, float scale, bool write, threadgroup bfloat* dst) {
  const float4 lo = float4(simd_shuffle(fp4_lut, word & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 4u) & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 8u) & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 12u) & 0xFu));
  if (Uncond || write) *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(lo * scale);
  const float4 hi = float4(simd_shuffle(fp4_lut, (word >> 16u) & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 20u) & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 24u) & 0xFu),
                           simd_shuffle(fp4_lut, (word >> 28u) & 0xFu));
  if (Uncond || write) *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(hi * scale);
}

// Pack one 512-dim BF16 compressed latent row into 288 B NVFP4 (0-ULP idempotent for all fp4rt rows, zero barriers).
__attribute__((always_inline)) inline void tf_nvfp4_pack_row_impl(
    const device bfloat* src, device uchar* dst, uint sg, uint lane) {
  const uint hw = (sg << 1u) | (lane >> 4u);
  const uint sub = lane & 15u;
  #pragma unroll
  for (uint iter = 0u; iter < 2u; ++iter) {
    const uint blk = hw + iter * 16u;
    const bfloat xb = src[blk * 16u + sub];
    const float v = float(xb);
    float amax = fabs(v);
    uint bad = !isfinite(v) ? 1u : 0u;
    #pragma unroll
    for (ushort m = 1u; m < 16u; m <<= 1u) {
      amax = max(amax, simd_shuffle_xor(amax, m));
      bad |= simd_shuffle_xor(bad, m);
    }
    if (bad != 0u) {
      if ((sub & 1u) == 0u) dst[blk * 8u + (sub >> 1u)] = uchar(TF_NVFP4_NAN_NIBBLE_BYTE);
      if (sub == 0u) dst[TF_NVFP4_SCALES_OFF + blk] = uchar(TF_NVFP4_NAN_SCALE);
    } else {
      const float sv = min(precise::divide(max(amax, 6.0f * 0x1p-9f), 6.0f), 448.0f);
      uint sc_code = tf_nvfp4_e4m3_code(sv);
      float s = tf_nvfp4_e4m3_scale(sc_code);
      if (amax <= 12.0f * 0x1p-9f && amax > 0.0f) {
        const uint cm = tf_nvfp4_e2m1_mag(precise::divide(v, s));
        const float qv = kTfNvfp4Lut[cm] * s;
        const bfloat rb = bfloat(signbit(v) ? -qv : qv);
        uint mis = (as_type<ushort>(rb) != as_type<ushort>(xb)) ? 1u : 0u;
        #pragma unroll
        for (ushort m = 1u; m < 16u; m <<= 1u) mis |= simd_shuffle_xor(mis, m);
        if (mis != 0u) {
          const uint alt = tf_nvfp4_e4m3_code(amax * 0.25f);
          if (alt >= 1u && alt < TF_NVFP4_NAN_SCALE) {
            sc_code = alt;
            s = tf_nvfp4_e4m3_scale(sc_code);
          }
        }
      }
      const uint code = tf_nvfp4_e2m1_mag(precise::divide(v, s)) | (signbit(v) ? 8u : 0u);
      const uint code_hi = simd_shuffle_xor(code, ushort(1));
      if ((sub & 1u) == 0u) dst[blk * 8u + (sub >> 1u)] = uchar(code | (code_hi << 4u));
      if (sub == 0u) dst[TF_NVFP4_SCALES_OFF + blk] = uchar(sc_code);
    }
  }
}

// Pack contiguous BF16 pool rows [row0..row0+count) into NVFP4 cache; Grid = (count, 1, 1), TG = (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_kv_pack_nvfp4(
    const device bfloat* POOL [[buffer(0)]],
    device uchar* FP4 [[buffer(1)]],
    constant TfNvfp4PackArgs& a [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.count) return;
  const ulong row = ulong(a.row0 + tg);
  tf_nvfp4_pack_row_impl(POOL + row * TF_ATTN_D, FP4 + row * TF_NVFP4_ROW_BYTES, sg, lane);
}

// Pack decode launch's newly published rows DEST[0..rows-1] (>= 0) into NVFP4 cache; Grid = (rows, 1, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_kv_pack_nvfp4_rows(
    const device bfloat* POOL [[buffer(0)]],
    device uchar* FP4 [[buffer(1)]],
    const device int* DEST [[buffer(2)]],
    constant TfNvfp4PackRowsArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const int at = DEST[tg];
  if (at < 0 || uint(at) >= a.max_rows) return;
  const ulong row = ulong(uint(at));
  tf_nvfp4_pack_row_impl(POOL + row * TF_ATTN_D, FP4 + row * TF_NVFP4_ROW_BYTES, sg, lane);
}

// Apple9 simdgroup_matrix lane mapping and register-resident BF16 MMA helper (zero stack allocas).
struct TfNvfp4Lane {
  ushort fm;
  ushort fn;
};

__attribute__((always_inline)) inline TfNvfp4Lane tf_nvfp4_lane_map(uint lane) {
  const uint qid = lane >> 2u;
  return {ushort((qid & 4u) | ((lane >> 1u) & 3u)), ushort(((qid & 2u) << 1u) | ((lane & 1u) << 1u))};
}

__attribute__((always_inline)) inline void tf_nvfp4_mma_bf16(thread float2& c, bfloat2 a, bfloat2 b) {
  simdgroup_matrix<bfloat, 8, 8> A;
  simdgroup_matrix<bfloat, 8, 8> B;
  simdgroup_matrix<float, 8, 8> C, D;
  reinterpret_cast<thread bfloat2&>(A.thread_elements()) = a;
  reinterpret_cast<thread bfloat2&>(B.thread_elements()) = b;
  reinterpret_cast<thread float2&>(C.thread_elements()) = c;
  simdgroup_multiply_accumulate(D, A, B, C);
  c = reinterpret_cast<thread float2&>(D.thread_elements());
}

template <uint HeadGroups>
struct TfNvfp4Scratch {
  alignas(16) bfloat k_tg[TF_NVFP4_K_TILE * TF_NVFP4_K_STRIDE];
  alignas(16) float partial[HeadGroups * 4u * 256u];
  alignas(16) bfloat p_tg[HeadGroups * TF_NVFP4_H_TILE * TF_NVFP4_K_TILE];
  float factor_tg[HeadGroups * TF_NVFP4_H_TILE];
  float m_tg[HeadGroups * TF_NVFP4_H_TILE];
  float l_tg[HeadGroups * TF_NVFP4_H_TILE];
  uchar k_valid[TF_NVFP4_K_TILE];
};

template <>
struct TfNvfp4Scratch<4u> {
  alignas(16) bfloat k_tg[TF_NVFP4_K_TILE * TF_NVFP4_K_STRIDE];
  struct Slot {
    alignas(16) float partial[3u * 256u];
  } slot[4u];
  alignas(16) bfloat p_tg[4u * TF_NVFP4_H_TILE * TF_NVFP4_K_TILE];
  float factor_tg[4u * TF_NVFP4_H_TILE];
  float m_tg[4u * TF_NVFP4_H_TILE];
  float l_tg[4u * TF_NVFP4_H_TILE];
  uchar k_valid[TF_NVFP4_K_TILE];
};

static_assert(sizeof(TfNvfp4Scratch<1u>) <= 32768u &&
                  sizeof(TfNvfp4Scratch<2u>) <= 32768u &&
                  sizeof(TfNvfp4Scratch<4u>) <= 32768u,
              "NVFP4 Flash-MLA threadgroup scratch must fit within 32 KiB");

struct TfNvfp4Prefetch16 {
  uint row_idx;
  float sc;
  uint2 w;
  uchar kind;
};

__attribute__((always_inline)) inline TfNvfp4Prefetch16 tf_nvfp4_resolve_key(
    thread const TfAttnMeta& m, const device int* I, uint r, uint slot, uint end, uint win_cnt, int win_lo) {
  TfNvfp4Prefetch16 st{0u, 0.0f, uint2(0u), 0u};
  if (slot >= end) return st;
  if (slot < win_cnt) {
    const int t = win_lo + int(slot);
    st.row_idx = uint(m.wofs + (m.wbase < 0 ? (t & int(TF_ATTN_WIN - 1u)) : (t - m.wbase)));
    st.kind = 1u;
    return st;
  }
  const int sel = I[ulong(r) * TF_ATTN_SEL + (slot - win_cnt)];
  if (sel >= 0) {
    st.row_idx = uint(m.cofs + sel);
    st.kind = 2u;
  }
  return st;
}

__attribute__((always_inline)) inline void tf_nvfp4_prefetch_load(
    const device uchar* C_FP4, thread TfNvfp4Prefetch16& st, uint lane) {
  if (st.kind == 2u) {
    const device uchar* kp = C_FP4 + ulong(st.row_idx) * TF_NVFP4_ROW_BYTES;
    st.sc = tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + lane]);
    st.w = *reinterpret_cast<const device uint2*>(kp + lane * 8u);
  }
}

__attribute__((always_inline)) inline void tf_nvfp4_stage_prefetched_16(
    const device bfloat* W, const device bfloat* C_BF16, bool use_bf16_c, TfNvfp4Prefetch16 st, float fp4_lut,
    threadgroup bfloat* dst, uint lane) {
  if (st.kind == 2u && !use_bf16_c) {
    tf_nvfp4_unpack8_shuffle<true>(fp4_lut, st.w.x, st.sc, true, dst + 0u);
    tf_nvfp4_unpack8_shuffle<true>(fp4_lut, st.w.y, st.sc, true, dst + 8u);
  } else if (st.kind == 1u || (st.kind == 2u && use_bf16_c)) {
    const device bfloat* base = (st.kind == 1u) ? W : C_BF16;
    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(base + ulong(st.row_idx) * TF_ATTN_D + lane * 16u);
    *reinterpret_cast<threadgroup bfloat4*>(dst + 0u) = src4[0];
    *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = src4[1];
    *reinterpret_cast<threadgroup bfloat4*>(dst + 8u) = src4[2];
    *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = src4[3];
  } else {
    const bfloat4 z = bfloat4(bfloat(0.0f));
    *reinterpret_cast<threadgroup bfloat4*>(dst + 0u) = z;
    *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = z;
    *reinterpret_cast<threadgroup bfloat4*>(dst + 8u) = z;
    *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = z;
  }
}

template <uint HeadGroups, bool UseBf16Comp>
__attribute__((always_inline)) inline void tf_nvfp4_stage_k(
    const device bfloat* W, const device uchar* C_FP4, const device bfloat* C_BF16, const device int* I,
    thread const TfAttnMeta& m, uint r, uint k0, uint end, uint win_cnt, int win_lo, uint tid, float fp4_lut,
    threadgroup TfNvfp4Scratch<HeadGroups>& sh) {
  constexpr uint kThreadsPerKey = HeadGroups * 8u;
  constexpr uint kDimsPerThread = TF_ATTN_D / kThreadsPerKey;
  const uint stage_key = tid / kThreadsPerKey;
  const uint stage_lane = tid % kThreadsPerKey;
  const uint stage_off = stage_lane * kDimsPerThread;
  const TfNvfp4Prefetch16 st = tf_nvfp4_resolve_key(m, I, r, k0 + stage_key, end, win_cnt, win_lo);
  if (stage_lane == 0u) sh.k_valid[stage_key] = (st.kind != 0u) ? uchar(1u) : uchar(0u);
  threadgroup bfloat* dst = sh.k_tg + stage_key * TF_NVFP4_K_STRIDE + stage_off;
  const bool is_fp4 = (!UseBf16Comp && st.kind == 2u);
  if (simd_any(is_fp4)) {
    if (kDimsPerThread == 64u) {
      float4 sc = float4(0.0f);
      uint4 w0 = uint4(0u), w1 = uint4(0u);
      if (is_fp4) {
        const device uchar* kp = C_FP4 + ulong(st.row_idx) * TF_NVFP4_ROW_BYTES;
        const uint b0 = stage_off >> 4u;
        sc = float4(tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0]),
                    tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0 + 1u]),
                    tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0 + 2u]),
                    tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0 + 3u]));
        const device uint4* wp = reinterpret_cast<const device uint4*>(kp + (stage_off >> 1u));
        w0 = wp[0];
        w1 = wp[1];
      }
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.x, sc.x, is_fp4, dst + 0u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.y, sc.x, is_fp4, dst + 8u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.z, sc.y, is_fp4, dst + 16u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.w, sc.y, is_fp4, dst + 24u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w1.x, sc.z, is_fp4, dst + 32u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w1.y, sc.z, is_fp4, dst + 40u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w1.z, sc.w, is_fp4, dst + 48u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w1.w, sc.w, is_fp4, dst + 56u);
    } else {
      float2 sc = float2(0.0f);
      uint4 w0 = uint4(0u);
      if (is_fp4) {
        const device uchar* kp = C_FP4 + ulong(st.row_idx) * TF_NVFP4_ROW_BYTES;
        const uint b0 = stage_off >> 4u;
        sc = float2(tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0]),
                    tf_nvfp4_e4m3_scale(kp[TF_NVFP4_SCALES_OFF + b0 + 1u]));
        w0 = *reinterpret_cast<const device uint4*>(kp + (stage_off >> 1u));
      }
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.x, sc.x, is_fp4, dst + 0u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.y, sc.x, is_fp4, dst + 8u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.z, sc.y, is_fp4, dst + 16u);
      tf_nvfp4_unpack8_shuffle<false>(fp4_lut, w0.w, sc.y, is_fp4, dst + 24u);
    }
  }
  if (simd_any(!is_fp4) && !is_fp4) {
    if (st.kind == 1u || (UseBf16Comp && st.kind == 2u)) {
      const device bfloat* base = (st.kind == 1u) ? W : C_BF16;
      const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(base + ulong(st.row_idx) * TF_ATTN_D + stage_off);
      #pragma unroll
      for (uint i = 0u; i < kDimsPerThread / 4u; ++i) {
        *reinterpret_cast<threadgroup bfloat4*>(dst + i * 4u) = src4[i];
      }
    } else {
      const bfloat4 z = bfloat4(bfloat(0.0f));
      #pragma unroll
      for (uint i = 0u; i < kDimsPerThread / 4u; ++i) {
        *reinterpret_cast<threadgroup bfloat4*>(dst + i * 4u) = z;
      }
    }
  }
}
