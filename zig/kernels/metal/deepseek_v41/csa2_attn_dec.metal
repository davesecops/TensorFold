// DeepSeek V4.1 CSA2 decode specialisations: 1-SG sliding-window-only and 2-SG short-context kernels.

// Sliding-window-only decode (no selected compressed rows): one simdgroup per head, no threadgroup memory or barriers.
template <typename T, bool PF>
inline void tf_attn_dec_swa_row(const device uint4* Q, const device uint4* W, const device TfAttnMeta* M,
                                const device float* SK, const device float* CS, device T* O, constant TfAttnArgs& a,
                                uint2 tg, uint lane) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfAttnMeta wm = m;
  if (TF_CTL == 2 && wm.pos > 0) wm.pos -= 1;
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane);
  TfAcc s;
  tf_attn_zero(s);
  tf_attn_window<PF>(s, q, W, wm, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_out(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, a, r, h0 + hh, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_swa(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)C;
  (void)I;
  tf_attn_dec_swa_row<T, PF>(Q, W, M, SK, CS, O, a, tg, lane);
}

// Sliding-window-only decode over several slots in one launch; control 6 reads slot 0's window.
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_segs_swa(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)I;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_swa_row<T, PF>(Q, (const device uint4*)seg.window, M, SK, CS, O, a, tg, lane);
}

// Short-context compressed-KV decode (at most one run of 128 selected rows): chunk 1 state and staged indices.
struct TfAttnDec2SgShared {
  float tacc[TF_ATTN_HS][TF_ATTN_D];
  float tml[TF_ATTN_HS][2];
  uint tn;
  int tidx[TF_ATTN_RUN];
};

// Two simdgroups: sg 0 holds the window in registers while sg 1 runs chunk 1, then sg 0 joins and stores.
template <typename T, bool PF>
inline void tf_attn_dec_2sg_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                                const device int* I, const device TfAttnMeta* M, const device float* SK,
                                const device float* CS, device T* O, constant TfAttnArgs& a, uint2 tg, uint sg,
                                uint lane, threadgroup TfAttnDec2SgShared& sh) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfAcc s;
  tf_attn_zero(s);
  if (sg == 0) {
    TfQ q;
    tf_attn_loadq(q, Q, r, h0, a.heads, lane);
    tf_attn_window<PF>(s, q, W, m, a.scale, lane);
  } else if (m.ncomp > 0) {
    for (uint u = 0; u < TF_ATTN_RUN / 32; ++u) {
      const uint j = 32 * u + lane;
      sh.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    TfQ q;
    tf_attn_loadq(q, Q, r, h0, a.heads, lane);
    tf_attn_selected<PF>(s, q, C, (const threadgroup int*)sh.tidx, m, 0, a.scale, lane);
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
      for (uint i = 0; i < 16; ++i) sh.tacc[hh][16 * lane + i] = s.acc[hh][i];
    if (lane < 2 * TF_ATTN_HS) sh.tml[lane / 2][lane % 2] = (lane % 2) ? s.l[lane / 2] : s.m[lane / 2];
    if (lane == 0) sh.tn = s.n;
  } else if (lane == 0) {
    sh.tn = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  if (sh.tn != 0) {
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
      float ac[16];
      for (uint i = 0; i < 16; ++i) ac[i] = sh.tacc[hh][16 * lane + i];
      tf_attn_join(s, hh, sh.tml[hh][0], sh.tml[hh][1], ac);
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_out(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, a, r, h0 + hh, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_attn_dec_2sg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec2SgShared sh;
  tf_attn_dec_2sg_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

// Short-context compressed-KV decode over several slots in one launch; control 6 reads slot 0's keys.
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_attn_dec_segs_2sg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec2SgShared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_2sg_row<T, PF>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg, sg,
                             lane, sh);
}

template [[host_name("tf_dsv41_attn_dec_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, false>) tf_dsv41_attn_dec_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, true>) tf_dsv41_attn_dec_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, false>) tf_dsv41_attn_dec_segs_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, true>) tf_dsv41_attn_dec_segs_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_2sg<bfloat, true>) tf_dsv41_attn_dec_2sg<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_2sg<bfloat, true>) tf_dsv41_attn_dec_segs_2sg<bfloat, true>;

// ---------------------------------------------------------------------------
// Packed NVFP4 (288 B/row: 256 B E2M1 nibbles + 32 B E4M3 scales) KV Packers
// and Apple9 simdgroup_matrix Online FP32 Flash-MLA-512 Decode Kernels
// (0-ULP bit-exact to fused.metal fp4rt, strict FP32/BF16, zero half).
// ---------------------------------------------------------------------------
#include <metal_simdgroup_matrix>

#define TF_NVFP4_ROW_BYTES 288u
#define TF_NVFP4_SCALES_OFF 256u
#define TF_NVFP4_NAN_SCALE 0x7Fu
#define TF_NVFP4_NAN_NIBBLE_BYTE 0x11u
#define TF_NVFP4_H_TILE 16u
#define TF_NVFP4_K_TILE 16u
#define TF_NVFP4_D_SLICE 128u
#define TF_NVFP4_K_STRIDE 520u
#define TF_NVFP4_PART_STRIDE 516u

constant constexpr float kTfNvfp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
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

static_assert(sizeof(TfNvfp4PackArgs) == 16u, "TfNvfp4PackArgs ABI mismatch");
static_assert(sizeof(TfNvfp4PackRowsArgs) == 16u, "TfNvfp4PackRowsArgs ABI mismatch");
static_assert(sizeof(TfAttnNvfp4Args) == 24u, "TfAttnNvfp4Args ABI mismatch");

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

// Pack one 512-dim BF16 compressed latent row into 288 B NVFP4 (0-ULP idempotent for all fp4rt rows,
// including E4M3 subnormal scales c in {1,2,3} and strict NaN/Inf block propagation via scale 0x7F).
// TG = 256 threads (8 SGs = 16 half-warps x 2 blocks = 32 blocks of 16 dims), zero TGSM, zero barriers.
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
      // Subnormal E4M3 scales (c in {1,2,3}, amax <= 12*2^-9) can have q_max = 4*s instead of 6*s.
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

// Pack contiguous BF16 pool rows [row0 .. row0 + count) into packed NVFP4 cache.
// Grid = (count, 1, 1), TG = (256, 1, 1).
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

// Pack decode launch's newly published rows DEST[0..rows-1] (>= 0) from BF16 pool into NVFP4 cache.
// Grid = (rows, 1, 1), TG = (256, 1, 1).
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

// Apple9 simdgroup_matrix lane mapping & short-lived register-resident MMA helper (zero stack allocas).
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
  uchar kind; // 0 = masked/inactive, 1 = BF16 window, 2 = packed NVFP4 compressed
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
    const device bfloat* W, TfNvfp4Prefetch16 st, float fp4_lut, threadgroup bfloat* dst, uint lane) {
  if (st.kind == 2u) {
    tf_nvfp4_unpack8_shuffle<true>(fp4_lut, st.w.x, st.sc, true, dst + 0u);
    tf_nvfp4_unpack8_shuffle<true>(fp4_lut, st.w.y, st.sc, true, dst + 8u);
  } else if (st.kind == 1u) {
    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(W + ulong(st.row_idx) * TF_ATTN_D + lane * 16u);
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

template <uint HeadGroups>
__attribute__((always_inline)) inline void tf_nvfp4_stage_k(
    const device bfloat* W, const device uchar* C_FP4, const device int* I, thread const TfAttnMeta& m,
    uint r, uint k0, uint end, uint win_cnt, int win_lo, uint tid, float fp4_lut,
    threadgroup TfNvfp4Scratch<HeadGroups>& sh) {
  constexpr uint kThreadsPerKey = HeadGroups * 8u;
  constexpr uint kDimsPerThread = TF_ATTN_D / kThreadsPerKey;
  const uint stage_key = tid / kThreadsPerKey;
  const uint stage_lane = tid % kThreadsPerKey;
  const uint stage_off = stage_lane * kDimsPerThread;
  const TfNvfp4Prefetch16 st = tf_nvfp4_resolve_key(m, I, r, k0 + stage_key, end, win_cnt, win_lo);
  if (stage_lane == 0u) sh.k_valid[stage_key] = (st.kind != 0u) ? uchar(1u) : uchar(0u);
  threadgroup bfloat* dst = sh.k_tg + stage_key * TF_NVFP4_K_STRIDE + stage_off;
  const bool is_fp4 = (st.kind == 2u);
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
    if (st.kind == 1u) {
      const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(W + ulong(st.row_idx) * TF_ATTN_D + stage_off);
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

// 8-lane-per-head online FP32 softmax (2 keys/lane) for HeadGroups in {1, 2}, respecting k_valid[k].
__attribute__((always_inline)) inline void tf_nvfp4_softmax_lane8(
    float v0, float v1, bool ok0, bool ok1, bool valid_h, uint k0, uint sub, uint base,
    threadgroup float& m_slot, threadgroup float& l_slot, threadgroup float& factor_slot,
    threadgroup bfloat* p_row) {
  const bool nan_lane = valid_h && ((ok0 && (v0 != v0)) || (ok1 && (v1 != v1)));
  uint nan_u = nan_lane ? 1u : 0u;
  nan_u |= simd_shuffle_xor(nan_u, ushort(1));
  nan_u |= simd_shuffle_xor(nan_u, ushort(2));
  nan_u |= simd_shuffle_xor(nan_u, ushort(4));
  const bool any_nan = (nan_u != 0u);

  float bmax = -INFINITY;
  if (valid_h) {
    if (ok0 && !(v0 != v0) && v0 > bmax) bmax = v0;
    if (ok1 && !(v1 != v1) && v1 > bmax) bmax = v1;
  }
  {
    const float p1 = simd_shuffle_xor(bmax, ushort(1));
    bmax = (p1 > bmax) ? p1 : bmax;
    const float p2 = simd_shuffle_xor(bmax, ushort(2));
    bmax = (p2 > bmax) ? p2 : bmax;
    const float p4 = simd_shuffle_xor(bmax, ushort(4));
    bmax = (p4 > bmax) ? p4 : bmax;
  }
  bmax = simd_shuffle(bmax, base);

  const float prev_m_0 = (sub == 0u) ? m_slot : 0.0f;
  const float prev_m = simd_shuffle(prev_m_0, base);
  const bool prev_nan = (prev_m != prev_m);
  const float new_m = (any_nan || prev_nan) ? NAN : ((bmax > prev_m) ? bmax : prev_m);
  const bool all_neg_inf = (new_m == -INFINITY);

  const float factor =
      (sub != 0u || !valid_h || all_neg_inf || (isfinite(prev_m) && new_m == prev_m))
          ? 1.0f
          : ((prev_m == -INFINITY) ? 0.0f : precise::exp(prev_m - new_m));
  const float pw0 = (valid_h && !all_neg_inf && ok0 && (v0 != -INFINITY)) ? precise::exp(v0 - new_m) : 0.0f;
  const float pw1 = (valid_h && !all_neg_inf && ok1 && (v1 != -INFINITY)) ? precise::exp(v1 - new_m) : 0.0f;

  float new_l = (sub == 0u) ? (l_slot * factor) : 0.0f;
  new_l += pw0;
  new_l += pw1;
  #pragma unroll
  for (uint j = 1u; j < 8u; ++j) {
    new_l += simd_shuffle(pw0, base + j);
    new_l += simd_shuffle(pw1, base + j);
  }

  *reinterpret_cast<threadgroup bfloat2*>(p_row + k0) = bfloat2(bfloat(pw0), bfloat(pw1));

  if (sub == 0u) {
    factor_slot = factor;
    if (valid_h && !all_neg_inf) {
      m_slot = new_m;
      l_slot = new_l;
    }
  }
}

template <uint HeadGroups>
__attribute__((always_inline)) inline void tf_nvfp4_online_softmax(
    threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint heads, float scale, uint sg, uint lane) {
  const uint h = sg * 4u + (lane >> 3u);
  const uint sub = lane & 7u;
  const uint base = lane & ~7u;
  const uint k0 = sub * 2u;
  const uint k1 = k0 + 1u;
  const bool valid_h = h < heads;
  const bool ok0 = (sh.k_valid[k0] != 0u);
  const bool ok1 = (sh.k_valid[k1] != 0u);

  float v0 = -INFINITY;
  float v1 = -INFINITY;
  if (valid_h) {
    const uint h_grp = h >> 4u;
    const uint h_in = h & 15u;
    const threadgroup float* gp = sh.partial + (h_grp * 4u) * 256u;
    if (ok0) {
      const uint off0 = h_in * TF_NVFP4_K_TILE + k0;
      v0 = (((gp[0u * 256u + off0] + gp[1u * 256u + off0]) + gp[2u * 256u + off0]) + gp[3u * 256u + off0]) * scale;
    }
    if (ok1) {
      const uint off1 = h_in * TF_NVFP4_K_TILE + k1;
      v1 = (((gp[0u * 256u + off1] + gp[1u * 256u + off1]) + gp[2u * 256u + off1]) + gp[3u * 256u + off1]) * scale;
    }
  }
  tf_nvfp4_softmax_lane8(v0, v1, ok0, ok1, valid_h, k0, sub, base,
                         sh.m_tg[h], sh.l_tg[h], sh.factor_tg[h], sh.p_tg + h * TF_NVFP4_K_TILE);
}

// 2-way parallel dim-slice reduction + exact FP32 online softmax for HeadGroups == 4 (H64).
template <uint Octet>
__attribute__((always_inline)) inline void tf_nvfp4_reduce_softmax_octet(
    threadgroup TfNvfp4Scratch<4u>& sh, uint sg_h, uint sg_heads, float scale,
    TfNvfp4Lane ml, uint lane, float2 reg0, float2 reg1) {
  const threadgroup float* part = sh.slot[sg_h].partial + Octet * 3u * 128u;
  const uint off0 = ml.fm * TF_NVFP4_K_TILE + ml.fn;
  const uint off1 = off0 + 8u;
  const float2 s0_0 = *reinterpret_cast<const threadgroup float2*>(part + 0u * 128u + off0);
  const float2 s1_0 = *reinterpret_cast<const threadgroup float2*>(part + 1u * 128u + off0);
  const float2 so_0 = *reinterpret_cast<const threadgroup float2*>(part + 2u * 128u + off0);
  const float2 s0_1 = *reinterpret_cast<const threadgroup float2*>(part + 0u * 128u + off1);
  const float2 s1_1 = *reinterpret_cast<const threadgroup float2*>(part + 1u * 128u + off1);
  const float2 so_1 = *reinterpret_cast<const threadgroup float2*>(part + 2u * 128u + off1);
  const float2 d0 = (Octet == 0u) ? (((s0_0 + s1_0) + reg0) + so_0) : (((s0_0 + s1_0) + so_0) + reg0);
  const float2 d1 = (Octet == 0u) ? (((s0_1 + s1_1) + reg1) + so_1) : (((s0_1 + s1_1) + so_1) + reg1);

  const uint base = lane & ~9u;
  const bool is_owner = (lane == base);
  const uint k00 = ml.fn;
  const uint k01 = ml.fn + 1u;
  const uint k10 = 8u + ml.fn;
  const uint k11 = 8u + ml.fn + 1u;
  const uint h_loc = Octet * 8u + ml.fm;
  const uint h_tile = sg_h * TF_NVFP4_H_TILE + h_loc;
  const bool valid_h = h_loc < sg_heads;
  const bool ok00 = (sh.k_valid[k00] != 0u);
  const bool ok01 = (sh.k_valid[k01] != 0u);
  const bool ok10 = (sh.k_valid[k10] != 0u);
  const bool ok11 = (sh.k_valid[k11] != 0u);

  const float v00 = (valid_h && ok00) ? (d0.x * scale) : -INFINITY;
  const float v01 = (valid_h && ok01) ? (d0.y * scale) : -INFINITY;
  const float v10 = (valid_h && ok10) ? (d1.x * scale) : -INFINITY;
  const float v11 = (valid_h && ok11) ? (d1.y * scale) : -INFINITY;

  const bool nan_lane = valid_h && ((ok00 && (v00 != v00)) || (ok01 && (v01 != v01)) ||
                                    (ok10 && (v10 != v10)) || (ok11 && (v11 != v11)));
  uint nan_u = nan_lane ? 1u : 0u;
  nan_u |= simd_shuffle_xor(nan_u, ushort(1));
  nan_u |= simd_shuffle_xor(nan_u, ushort(8));
  const bool any_nan = (nan_u != 0u);

  float bmax_lo = -INFINITY;
  float bmax_hi = -INFINITY;
  if (valid_h) {
    if (ok00 && !(v00 != v00) && v00 > bmax_lo) bmax_lo = v00;
    if (ok01 && !(v01 != v01) && v01 > bmax_lo) bmax_lo = v01;
    if (ok10 && !(v10 != v10) && v10 > bmax_hi) bmax_hi = v10;
    if (ok11 && !(v11 != v11) && v11 > bmax_hi) bmax_hi = v11;
  }
  {
    const float lo1 = simd_shuffle_xor(bmax_lo, ushort(1));
    bmax_lo = (lo1 > bmax_lo) ? lo1 : bmax_lo;
    const float lo8 = simd_shuffle_xor(bmax_lo, ushort(8));
    bmax_lo = (lo8 > bmax_lo) ? lo8 : bmax_lo;
    const float hi1 = simd_shuffle_xor(bmax_hi, ushort(1));
    bmax_hi = (hi1 > bmax_hi) ? hi1 : bmax_hi;
    const float hi8 = simd_shuffle_xor(bmax_hi, ushort(8));
    bmax_hi = (hi8 > bmax_hi) ? hi8 : bmax_hi;
  }
  const float bmax = simd_shuffle((bmax_hi > bmax_lo) ? bmax_hi : bmax_lo, base);

  const float prev_m_0 = is_owner ? sh.m_tg[h_tile] : 0.0f;
  const float prev_m = simd_shuffle(prev_m_0, base);
  const bool prev_nan = (prev_m != prev_m);
  const float new_m = (any_nan || prev_nan) ? NAN : ((bmax > prev_m) ? bmax : prev_m);
  const bool all_neg_inf = (new_m == -INFINITY);

  const float factor =
      (!is_owner || !valid_h || all_neg_inf || (isfinite(prev_m) && new_m == prev_m))
          ? 1.0f
          : ((prev_m == -INFINITY) ? 0.0f : precise::exp(prev_m - new_m));
  const float pw00 = (valid_h && !all_neg_inf && ok00 && (v00 != -INFINITY)) ? precise::exp(v00 - new_m) : 0.0f;
  const float pw01 = (valid_h && !all_neg_inf && ok01 && (v01 != -INFINITY)) ? precise::exp(v01 - new_m) : 0.0f;
  const float pw10 = (valid_h && !all_neg_inf && ok10 && (v10 != -INFINITY)) ? precise::exp(v10 - new_m) : 0.0f;
  const float pw11 = (valid_h && !all_neg_inf && ok11 && (v11 != -INFINITY)) ? precise::exp(v11 - new_m) : 0.0f;

  float new_l = is_owner ? (sh.l_tg[h_tile] * factor) : 0.0f;
  new_l += pw00;
  new_l += pw01;
  new_l += simd_shuffle(pw00, base + 1u);
  new_l += simd_shuffle(pw01, base + 1u);
  new_l += simd_shuffle(pw00, base + 8u);
  new_l += simd_shuffle(pw01, base + 8u);
  new_l += simd_shuffle(pw00, base + 9u);
  new_l += simd_shuffle(pw01, base + 9u);
  new_l += pw10;
  new_l += pw11;
  new_l += simd_shuffle(pw10, base + 1u);
  new_l += simd_shuffle(pw11, base + 1u);
  new_l += simd_shuffle(pw10, base + 8u);
  new_l += simd_shuffle(pw11, base + 8u);
  new_l += simd_shuffle(pw10, base + 9u);
  new_l += simd_shuffle(pw11, base + 9u);

  threadgroup bfloat* p_dst = sh.p_tg + sg_h * 256u;
  *reinterpret_cast<threadgroup bfloat2*>(p_dst + h_loc * TF_NVFP4_K_TILE + k00) = bfloat2(bfloat(pw00), bfloat(pw01));
  *reinterpret_cast<threadgroup bfloat2*>(p_dst + h_loc * TF_NVFP4_K_TILE + k10) = bfloat2(bfloat(pw10), bfloat(pw11));

  if (is_owner) {
    sh.factor_tg[h_tile] = factor;
    if (valid_h && !all_neg_inf) {
      sh.m_tg[h_tile] = new_m;
      sh.l_tg[h_tile] = new_l;
    }
  }
}

template <uint HeadGroups>
struct TfNvfp4SoftmaxStage {
  __attribute__((always_inline)) static void run(
      threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint sg, uint sg_h, uint sg_d, uint sg_heads, uint heads,
      float scale, TfNvfp4Lane ml, uint lane, float2 qk00, float2 qk01, float2 qk10, float2 qk11) {
    if (sg_heads > 0u) {
      threadgroup float* sp = sh.partial + (sg_h * 4u + sg_d) * 256u;
      const uint off00 = ml.fm * TF_NVFP4_K_TILE + ml.fn;
      const uint off10 = (8u + ml.fm) * TF_NVFP4_K_TILE + ml.fn;
      *reinterpret_cast<threadgroup float2*>(sp + off00) = qk00;
      *reinterpret_cast<threadgroup float2*>(sp + off00 + 8u) = qk01;
      *reinterpret_cast<threadgroup float2*>(sp + off10) = qk10;
      *reinterpret_cast<threadgroup float2*>(sp + off10 + 8u) = qk11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_nvfp4_online_softmax<HeadGroups>(sh, heads, scale, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

template <>
struct TfNvfp4SoftmaxStage<4u> {
  __attribute__((always_inline)) static void run(
      threadgroup TfNvfp4Scratch<4u>& sh, uint, uint sg_h, uint sg_d, uint sg_heads, uint,
      float scale, TfNvfp4Lane ml, uint lane, float2 qk00, float2 qk01, float2 qk10, float2 qk11) {
    if (sg_heads > 0u) {
      threadgroup float* part = sh.slot[sg_h].partial;
      const uint off = ml.fm * TF_NVFP4_K_TILE + ml.fn;
      if (sg_d < 2u) {
        *reinterpret_cast<threadgroup float2*>(part + sg_d * 128u + off) = qk00;
        *reinterpret_cast<threadgroup float2*>(part + sg_d * 128u + off + 8u) = qk01;
        *reinterpret_cast<threadgroup float2*>(part + (3u + sg_d) * 128u + off) = qk10;
        *reinterpret_cast<threadgroup float2*>(part + (3u + sg_d) * 128u + off + 8u) = qk11;
      } else if (sg_d == 2u) {
        *reinterpret_cast<threadgroup float2*>(part + 5u * 128u + off) = qk10;
        *reinterpret_cast<threadgroup float2*>(part + 5u * 128u + off + 8u) = qk11;
      } else {
        *reinterpret_cast<threadgroup float2*>(part + 2u * 128u + off) = qk00;
        *reinterpret_cast<threadgroup float2*>(part + 2u * 128u + off + 8u) = qk01;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_heads > 0u) {
      if (sg_d == 2u) {
        tf_nvfp4_reduce_softmax_octet<0u>(sh, sg_h, sg_heads, scale, ml, lane, qk00, qk01);
      } else if (sg_d == 3u) {
        tf_nvfp4_reduce_softmax_octet<1u>(sh, sg_h, sg_heads, scale, ml, lane, qk10, qk11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

#define TF_NVFP4_FOR16(OP)                                                                          \
  do {                                                                                              \
    OP(0u);  OP(1u);  OP(2u);  OP(3u);  OP(4u);  OP(5u);  OP(6u);  OP(7u);                          \
    OP(8u);  OP(9u);  OP(10u); OP(11u); OP(12u); OP(13u); OP(14u); OP(15u);                         \
  } while (false)

// Core Apple9 simdgroup_matrix Online FP32 Flash-MLA-512 body over Packed NVFP4 compressed KV + BF16 window.
// Supports HeadGroups in {1, 2, 4} (16/32/64 heads per TG) and SplitK in {false, true}.
template <bool SplitK, uint HeadGroups>
inline void tf_attn_nvfp4_sgmm_body(
    const device bfloat* Q, const device bfloat* W, const device uchar* C_FP4,
    const device int* I, const device TfAttnMeta* M, const device float* SK, const device float* CS,
    device bfloat* O, device float* PARTS, constant TfAttnNvfp4Args& a,
    threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint3 tg, uint tid, uint sg, uint lane) {
  constexpr uint kHeadTile = HeadGroups * TF_NVFP4_H_TILE;
  constexpr bool kPipeFp4 = (HeadGroups == 4u);
  const uint r = tg.x;
  const uint h0 = tg.y * kHeadTile;
  const uint split = SplitK ? tg.z : 0u;
  if (r >= a.rows || h0 >= a.heads || (SplitK && split >= a.splits)) return;
  const uint heads = min(kHeadTile, a.heads - h0);

  const TfAttnMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.wlo);
  const uint win_cnt = (m.pos >= win_lo) ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = (m.ncomp > 0) ? min(uint(m.ncomp), TF_ATTN_SEL) : 0u;
  const uint total = win_cnt + ncomp;
  const uint begin = SplitK ? (split * total / a.splits) : 0u;
  const uint end = SplitK ? ((split + 1u) * total / a.splits) : total;

  const uint sg_h = sg >> 2u;
  const uint sg_d = sg & 3u;
  const uint sg_h0 = h0 + sg_h * TF_NVFP4_H_TILE;
  const uint sg_heads = (sg_h0 < a.heads) ? min(TF_NVFP4_H_TILE, a.heads - sg_h0) : 0u;
  const uint d0 = sg_d * TF_NVFP4_D_SLICE;

  // Empty split fast exit (SplitK only): write (-inf, 0.0) sentinel and return without loading Q.
  if (SplitK && begin >= end) {
    if (sg_d == 0u && lane < sg_heads) {
      device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + lane) * TF_NVFP4_PART_STRIDE;
      po[TF_ATTN_D] = -INFINITY;
      po[TF_ATTN_D + 1u] = 0.0f;
    }
    return;
  }

  if (tid < kHeadTile) {
    sh.m_tg[tid] = -INFINITY;
    sh.l_tg[tid] = 0.0f;
    sh.factor_tg[tid] = 1.0f;
  }

  const TfNvfp4Lane ml = tf_nvfp4_lane_map(lane);
  const uint odd = ml.fm & 1u;
  const uint fm_even = ml.fm & ~1u;
  const uint k_row0 = (ml.fn + odd) * TF_NVFP4_K_STRIDE;
  const uint k_row1 = (8u + ml.fn + odd) * TF_NVFP4_K_STRIDE;

  const device bfloat* row_q = Q + ulong(r) * a.heads * TF_ATTN_D;
  const uint h_abs0 = sg_h0 + ml.fm;
  const uint h_abs1 = sg_h0 + 8u + ml.fm;
  const device bfloat* qh0 = (h_abs0 < a.heads) ? (row_q + ulong(h_abs0) * TF_ATTN_D + d0 + ml.fn) : nullptr;
  const device bfloat* qh1 = (h_abs1 < a.heads) ? (row_q + ulong(h_abs1) * TF_ATTN_D + d0 + ml.fn) : nullptr;

  bfloat2 q_reg0[16];
  bfloat2 q_reg1[16];
  TF_NVFP4_FOR16([&](uint t) {
    q_reg0[t] = qh0 ? *reinterpret_cast<const device bfloat2*>(qh0 + t * 8u) : bfloat2(bfloat(0.0f));
    q_reg1[t] = qh1 ? *reinterpret_cast<const device bfloat2*>(qh1 + t * 8u) : bfloat2(bfloat(0.0f));
  });

  float2 acc0[16];
  float2 acc1[16];
  TF_NVFP4_FOR16([&](uint b) {
    acc0[b] = float2(0.0f);
    acc1[b] = float2(0.0f);
  });

  const float fp4_lut = kTfNvfp4Lut[lane & 15u];

  TfNvfp4Prefetch16 cur_fp4{0u, 0.0f, uint2(0u), 0u};
  if (kPipeFp4 && begin < end) {
    cur_fp4 = tf_nvfp4_resolve_key(m, I, r, begin + sg, end, win_cnt, win_lo);
    tf_nvfp4_prefetch_load(C_FP4, cur_fp4, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k0 = begin; k0 < end; k0 += TF_NVFP4_K_TILE) {
    const uint k1 = k0 + TF_NVFP4_K_TILE;
    if (kPipeFp4) {
      if (lane == 0u) sh.k_valid[sg] = (cur_fp4.kind != 0u) ? uchar(1u) : uchar(0u);
      tf_nvfp4_stage_prefetched_16(W, cur_fp4, fp4_lut, sh.k_tg + sg * TF_NVFP4_K_STRIDE + lane * 16u, lane);
    } else {
      tf_nvfp4_stage_k<HeadGroups>(W, C_FP4, I, m, r, k0, end, win_cnt, win_lo, tid, fp4_lut, sh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hop 1 (hidden behind 64 QK^T MMAs): resolve next tile's key index.
    TfNvfp4Prefetch16 next_fp4{0u, 0.0f, uint2(0u), 0u};
    if (kPipeFp4 && k1 < end) {
      next_fp4 = tf_nvfp4_resolve_key(m, I, r, k1 + sg, end, win_cnt, win_lo);
    }

    // Conflict-free QK^T: 2 vectorized bfloat2 TGSM loads + 2x2 lane^2 transpose -> 4 BF16 8x8 MMAs/step.
    float2 qk00 = float2(0.0f), qk01 = float2(0.0f), qk10 = float2(0.0f), qk11 = float2(0.0f);
    if (sg_heads > 0u) {
      TF_NVFP4_FOR16([&](uint t) {
        const uint d_even = d0 + t * 8u + fm_even;
        const bfloat2 k_lo = *reinterpret_cast<const threadgroup bfloat2*>(sh.k_tg + k_row0 + d_even);
        const bfloat2 k_hi = *reinterpret_cast<const threadgroup bfloat2*>(sh.k_tg + k_row1 + d_even);
        const bfloat2 k_lo_peer = as_type<bfloat2>(simd_shuffle_xor(as_type<uint>(k_lo), ushort(2)));
        const bfloat2 k_hi_peer = as_type<bfloat2>(simd_shuffle_xor(as_type<uint>(k_hi), ushort(2)));
        const bfloat2 kv0 = odd ? bfloat2(k_lo_peer.y, k_lo.y) : bfloat2(k_lo.x, k_lo_peer.x);
        const bfloat2 kv1 = odd ? bfloat2(k_hi_peer.y, k_hi.y) : bfloat2(k_hi.x, k_hi_peer.x);
        tf_nvfp4_mma_bf16(qk00, q_reg0[t], kv0);
        tf_nvfp4_mma_bf16(qk10, q_reg1[t], kv0);
        tf_nvfp4_mma_bf16(qk01, q_reg0[t], kv1);
        tf_nvfp4_mma_bf16(qk11, q_reg1[t], kv1);
      });
    }

    TfNvfp4SoftmaxStage<HeadGroups>::run(sh, sg, sg_h, sg_d, sg_heads, heads, a.scale, ml, lane, qk00, qk01, qk10,
                                         qk11);

    // Hop 2 (hidden behind 64 PV MMAs): prefetch next tile's NVFP4 scale & nibbles.
    if (kPipeFp4 && k1 < end) {
      tf_nvfp4_prefetch_load(C_FP4, next_fp4, lane);
    }

    // BF16 softmax weights x BF16 values -> strict FP32 accumulation.
    if (sg_heads > 0u) {
      const float fac0 = sh.factor_tg[sg_h * TF_NVFP4_H_TILE + ml.fm];
      if (fac0 != 1.0f) {
        TF_NVFP4_FOR16([&](uint b) { acc0[b] *= fac0; });
      }
      const float fac1 = sh.factor_tg[sg_h * TF_NVFP4_H_TILE + 8u + ml.fm];
      if (fac1 != 1.0f) {
        TF_NVFP4_FOR16([&](uint b) { acc1[b] *= fac1; });
      }
      const threadgroup bfloat* p_sg = sh.p_tg + sg_h * 256u;
      {
        const bfloat2 w0 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + ml.fm * TF_NVFP4_K_TILE + ml.fn);
        const bfloat2 w1 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + (8u + ml.fm) * TF_NVFP4_K_TILE + ml.fn);
        const threadgroup bfloat* v_row = sh.k_tg + ml.fm * TF_NVFP4_K_STRIDE + d0 + ml.fn;
        TF_NVFP4_FOR16([&](uint b) {
          const bfloat2 vv = *reinterpret_cast<const threadgroup bfloat2*>(v_row + b * 8u);
          tf_nvfp4_mma_bf16(acc0[b], w0, vv);
          tf_nvfp4_mma_bf16(acc1[b], w1, vv);
        });
      }
      {
        const bfloat2 w0 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + ml.fm * TF_NVFP4_K_TILE + 8u + ml.fn);
        const bfloat2 w1 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + (8u + ml.fm) * TF_NVFP4_K_TILE + 8u + ml.fn);
        const threadgroup bfloat* v_row = sh.k_tg + (8u + ml.fm) * TF_NVFP4_K_STRIDE + d0 + ml.fn;
        TF_NVFP4_FOR16([&](uint b) {
          const bfloat2 vv = *reinterpret_cast<const threadgroup bfloat2*>(v_row + b * 8u);
          tf_nvfp4_mma_bf16(acc0[b], w0, vv);
          tf_nvfp4_mma_bf16(acc1[b], w1, vv);
        });
      }
    }
    if (k1 < end) {
      if (kPipeFp4) cur_fp4 = next_fp4;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Epilogue: store either Split-K partials [acc[512], m, l] or single-pass BF16 + sink + inverse RoPE.
#define TF_NVFP4_STORE_H(H_LOC, ACC_H)                                                                             \
  do {                                                                                                             \
    const uint h_loc_ = (H_LOC);                                                                                   \
    if (h_loc_ < sg_heads) {                                                                                       \
      const uint h_tile_ = sg_h * TF_NVFP4_H_TILE + h_loc_;                                                        \
      const uint h_abs_ = sg_h0 + h_loc_;                                                                          \
      if (SplitK) {                                                                                                \
        device float* po_ =                                                                                        \
            PARTS + ((ulong(r) * a.splits + split) * a.heads + h_abs_) * TF_NVFP4_PART_STRIDE + d0 + ml.fn;        \
        TF_NVFP4_FOR16([&](uint b) { *reinterpret_cast<device float2*>(po_ + b * 8u) = (ACC_H)[b]; });             \
      } else {                                                                                                     \
        const float m_val_ = sh.m_tg[h_tile_];                                                                     \
        const float sink_ = SK[h_abs_];                                                                            \
        const device float* cs_row_ = CS + ulong(m.pos + m.rope) * 64ul;                                           \
        device bfloat* ob_ = O + (ulong(r) * a.heads + h_abs_) * TF_ATTN_D + d0 + ml.fn;                           \
        if (m_val_ == -INFINITY) {                                                                                 \
          const float z_ = precise::divide(0.0f, precise::exp(sink_ - sink_));                                     \
          const bfloat2 zb_ = bfloat2(bfloat(z_), bfloat(z_));                                                     \
          TF_NVFP4_FOR16([&](uint b) { *reinterpret_cast<device bfloat2*>(ob_ + b * 8u) = zb_; });                 \
        } else {                                                                                                   \
          const float top_ = (sink_ != sink_ || m_val_ != m_val_) ? NAN : (sink_ > m_val_ ? sink_ : m_val_);       \
          const float af_ = precise::exp(m_val_ - top_);                                                           \
          const float e_ = precise::exp(sink_ - top_);                                                             \
          const float den_ = fma(sh.l_tg[h_tile_], af_, e_);                                                       \
          TF_NVFP4_FOR16([&](uint b) {                                                                             \
            float x0_ = precise::divide((ACC_H)[b].x * af_, den_);                                                 \
            float x1_ = precise::divide((ACC_H)[b].y * af_, den_);                                                 \
            if (sg_d == 3u && b >= 8u) {                                                                           \
              const uint pr_ = ((d0 + b * 8u + ml.fn) - 448u) >> 1u;                                               \
              const float cc_ = cs_row_[pr_];                                                                      \
              const float sn_ = cs_row_[32u + pr_];                                                                \
              const float ne_ = fma(x0_, cc_, x1_ * sn_);                                                          \
              const float no_ = fma(x1_, cc_, -(x0_ * sn_));                                                       \
              x0_ = ne_;                                                                                           \
              x1_ = no_;                                                                                           \
            }                                                                                                      \
            *reinterpret_cast<device bfloat2*>(ob_ + b * 8u) = bfloat2(bfloat(x0_), bfloat(x1_));                  \
          });                                                                                                      \
        }                                                                                                          \
      }                                                                                                            \
    }                                                                                                              \
  } while (false)

  TF_NVFP4_STORE_H(ml.fm, acc0);
  TF_NVFP4_STORE_H(8u + ml.fm, acc1);
#undef TF_NVFP4_STORE_H

  if (SplitK && sg_d == 0u && lane < sg_heads) {
    const uint h_tile = sg_h * TF_NVFP4_H_TILE + lane;
    device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + lane) * TF_NVFP4_PART_STRIDE;
    po[TF_ATTN_D] = sh.m_tg[h_tile];
    po[TF_ATTN_D + 1u] = sh.l_tg[h_tile];
  }
}

#undef TF_NVFP4_FOR16

#define TF_NVFP4_SINGLE_ENTRY(Name, HeadGroups)                                                                    \
  [[kernel, max_total_threads_per_threadgroup((HeadGroups) * 128u)]] void Name(                                    \
      const device bfloat* Q [[buffer(0)]], const device bfloat* W [[buffer(1)]],                                  \
      const device uchar* C_FP4 [[buffer(2)]], const device int* I [[buffer(3)]],                                  \
      const device TfAttnMeta* M [[buffer(4)]], const device float* SK [[buffer(5)]],                              \
      const device float* CS [[buffer(6)]], device bfloat* O [[buffer(7)]],                                        \
      constant TfAttnNvfp4Args& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],                        \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup TfNvfp4Scratch<HeadGroups> sh;                                                                     \
    tf_attn_nvfp4_sgmm_body<false, HeadGroups>(Q, W, C_FP4, I, M, SK, CS, O, nullptr, a, sh, tg, tid, sg, lane);   \
  }

#define TF_NVFP4_PART_ENTRY(Name, HeadGroups)                                                                      \
  [[kernel, max_total_threads_per_threadgroup((HeadGroups) * 128u)]] void Name(                                    \
      const device bfloat* Q [[buffer(0)]], const device bfloat* W [[buffer(1)]],                                  \
      const device uchar* C_FP4 [[buffer(2)]], const device int* I [[buffer(3)]],                                  \
      const device TfAttnMeta* M [[buffer(4)]], device float* PARTS [[buffer(5)]],                                 \
      constant TfAttnNvfp4Args& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                        \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]]) {                                                                   \
    threadgroup TfNvfp4Scratch<HeadGroups> sh;                                                                     \
    tf_attn_nvfp4_sgmm_body<true, HeadGroups>(Q, W, C_FP4, I, M, nullptr, nullptr, nullptr, PARTS, a, sh, tg, tid, \
                                              sg, lane);                                                           \
  }

TF_NVFP4_SINGLE_ENTRY(tf_dsv41_attn_nvfp4_single_h16_bf16, 1u)
TF_NVFP4_SINGLE_ENTRY(tf_dsv41_attn_nvfp4_single_h32_bf16, 2u)
TF_NVFP4_SINGLE_ENTRY(tf_dsv41_attn_nvfp4_single_h64_bf16, 4u)
TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h16, 1u)
TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h32, 2u)
TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h64, 4u)

#undef TF_NVFP4_SINGLE_ENTRY
#undef TF_NVFP4_PART_ENTRY

// Zero-alloca helper: inverse RoPE on one float2 pair.
__attribute__((always_inline)) inline float2 tf_nvfp4_inv_rope2(float2 xy, float c, float s) {
  return float2(fma(xy.x, c, xy.y * s), fma(xy.y, c, -(xy.x * s)));
}

// Zero-alloca helper: pure-FP32 block-32 FP8 E4M3 quantization of float4 matching tf_attn_store_out 0-ULP.
__attribute__((always_inline)) inline bfloat4 tf_nvfp4_actq4(float4 v, float inv_s, float sc, uint bad) {
  if (bad != 0u) return bfloat4(bfloat(NAN));
  const float q0 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.x) * inv_s, 448.0f))) * sc;
  const float q1 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.y) * inv_s, 448.0f))) * sc;
  const float q2 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.z) * inv_s, 448.0f))) * sc;
  const float q3 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.w) * inv_s, 448.0f))) * sc;
  return bfloat4(bfloat(signbit(v.x) ? -q0 : q0), bfloat(signbit(v.y) ? -q1 : q1),
                 bfloat(signbit(v.z) ? -q2 : q2), bfloat(signbit(v.w) ? -q3 : q3));
}

// Coalesced Split-K merge + deferred sink + inverse RoPE (dims 448..511) + fused 0-ULP o_groups act_quant!
// Grid = (rows, heads, 1), TG = (32, 1, 1): lane l owns 16 contiguous dims [16*l .. 16*l + 15] in float4 a0..a3.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_nvfp4_merge_bf16(
    const device float* PARTS [[buffer(0)]],
    const device TfAttnMeta* M [[buffer(1)]],
    const device float* SK [[buffer(2)]],
    const device float* CS [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    constant TfAttnNvfp4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y;
  if (r >= a.rows || h >= a.heads || a.splits == 0u) return;

  const float sink = SK[h];
  const ulong row_base = ulong(r) * a.splits * a.heads * TF_NVFP4_PART_STRIDE;
  const ulong split_stride = ulong(a.heads) * TF_NVFP4_PART_STRIDE;
  const ulong h_off = ulong(h) * TF_NVFP4_PART_STRIDE;
  const uint d = lane * 16u;

  float m_top = -INFINITY;
  bool any_nan = (sink != sink);
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = PARTS[row_base + ulong(sp) * split_stride + h_off + TF_ATTN_D];
    if (ms != ms) any_nan = true;
    else if (ms > m_top) m_top = ms;
  }

  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  if (!any_nan && m_top == -INFINITY) {
    const float z = precise::divide(0.0f, precise::exp(sink - sink));
    a0 = float4(z);
    a1 = float4(z);
    a2 = float4(z);
    a3 = float4(z);
  } else {
    const float top = any_nan ? NAN : (sink > m_top ? sink : m_top);
    float den = precise::exp(sink - top);
    for (uint sp = 0u; sp < a.splits; ++sp) {
      const device float* ps = PARTS + row_base + ulong(sp) * split_stride + h_off;
      const float ms = ps[TF_ATTN_D];
      const float ls = ps[TF_ATTN_D + 1u];
      if (ms == -INFINITY && ls == 0.0f) continue;
      const float af = (ms == -INFINITY) ? 0.0f : precise::exp(ms - top);
      den = fma(ls, af, den);
      const device float4* p4 = reinterpret_cast<const device float4*>(ps + d);
      a0 = fma(p4[0], float4(af), a0);
      a1 = fma(p4[1], float4(af), a1);
      a2 = fma(p4[2], float4(af), a2);
      a3 = fma(p4[3], float4(af), a3);
    }
    a0 = float4(precise::divide(a0.x, den), precise::divide(a0.y, den),
                precise::divide(a0.z, den), precise::divide(a0.w, den));
    a1 = float4(precise::divide(a1.x, den), precise::divide(a1.y, den),
                precise::divide(a1.z, den), precise::divide(a1.w, den));
    a2 = float4(precise::divide(a2.x, den), precise::divide(a2.y, den),
                precise::divide(a2.z, den), precise::divide(a2.w, den));
    a3 = float4(precise::divide(a3.x, den), precise::divide(a3.y, den),
                precise::divide(a3.z, den), precise::divide(a3.w, den));
  }

  if (lane >= 28u) {
    const TfAttnMeta m = M[r];
    const device float* cs = CS + ulong(m.pos + m.rope) * 64ul;
    const uint pr0 = 8u * (lane - 28u);
    const float2 r0 = tf_nvfp4_inv_rope2(a0.xy, cs[pr0 + 0u], cs[32u + pr0 + 0u]);
    const float2 r1 = tf_nvfp4_inv_rope2(a0.zw, cs[pr0 + 1u], cs[32u + pr0 + 1u]);
    const float2 r2 = tf_nvfp4_inv_rope2(a1.xy, cs[pr0 + 2u], cs[32u + pr0 + 2u]);
    const float2 r3 = tf_nvfp4_inv_rope2(a1.zw, cs[pr0 + 3u], cs[32u + pr0 + 3u]);
    const float2 r4 = tf_nvfp4_inv_rope2(a2.xy, cs[pr0 + 4u], cs[32u + pr0 + 4u]);
    const float2 r5 = tf_nvfp4_inv_rope2(a2.zw, cs[pr0 + 5u], cs[32u + pr0 + 5u]);
    const float2 r6 = tf_nvfp4_inv_rope2(a3.xy, cs[pr0 + 6u], cs[32u + pr0 + 6u]);
    const float2 r7 = tf_nvfp4_inv_rope2(a3.zw, cs[pr0 + 7u], cs[32u + pr0 + 7u]);
    a0 = float4(r0, r1);
    a1 = float4(r2, r3);
    a2 = float4(r4, r5);
    a3 = float4(r6, r7);
  }

  if (a.o_groups == 0u) {
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(O + (ulong(r) * a.heads + h) * TF_ATTN_D + d);
    o4[0] = bfloat4(a0);
    o4[1] = bfloat4(a1);
    o4[2] = bfloat4(a2);
    o4[3] = bfloat4(a3);
    return;
  }

  // Exact 0-ULP fused block-32 act_quant + group transpose (matches tf_attn_store_out in csa2_attn.metal).
  const float4 v0 = float4(bfloat4(a0));
  const float4 v1 = float4(bfloat4(a1));
  const float4 v2 = float4(bfloat4(a2));
  const float4 v3 = float4(bfloat4(a3));
  uint bad = (!isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w) ||
              !isfinite(v1.x) || !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w) ||
              !isfinite(v2.x) || !isfinite(v2.y) || !isfinite(v2.z) || !isfinite(v2.w) ||
              !isfinite(v3.x) || !isfinite(v3.y) || !isfinite(v3.z) || !isfinite(v3.w)) ? 1u : 0u;
  const float4 m01 = max(fabs(v0), fabs(v1));
  const float4 m23 = max(fabs(v2), fabs(v3));
  const float4 m4 = max(m01, m23);
  float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  bad |= simd_shuffle_xor(bad, ushort(1));
  const int ex = tf_attn_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv_s = tf_attn_pow2(-ex);
  const float sc = tf_attn_pow2(ex);
  const uint hpg = a.heads / a.o_groups;
  const uint gi = h / hpg;
  const uint hi = h % hpg;
  const ulong kg = ulong(hpg) * TF_ATTN_D;
  device bfloat4* o4 = reinterpret_cast<device bfloat4*>(
      O + (ulong(gi) * a.rows + r) * kg + ulong(hi) * TF_ATTN_D + d);
  o4[0] = tf_nvfp4_actq4(v0, inv_s, sc, bad);
  o4[1] = tf_nvfp4_actq4(v1, inv_s, sc, bad);
  o4[2] = tf_nvfp4_actq4(v2, inv_s, sc, bad);
  o4[3] = tf_nvfp4_actq4(v3, inv_s, sc, bad);
}
