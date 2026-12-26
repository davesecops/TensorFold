// Relaxed prompt-only projections. Compiled separately from the strict kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define MV_UNR _Pragma("clang loop unroll(full)")

struct TfDsv41MvMmaArgs {
  uint k, n, rows;
};

struct TfDsv41Fp8MmaArgs { uint K, N, R; };
// Opt-in TF-3 relaxed 64x64 double-buffered MMA (TF_DSV41_FAST_MMA=1) + TF-12E FP16 shadow
// 8 simdgroups = 256 threads arranged as 4 row-groups (16 rows each = 64 rows) x 2 col-groups (32 cols each = 64 cols).
#define TFF_T 256
#define TFF_LD 40                   // padded stride in halfs (80B = 16B aligned, bank-conflict-free)
#define TFF_WBLK (64 * TFF_LD)       // 64 cols x 32 K halfs = 5,120 bytes per buffer (double-buffered = 10,240 bytes)
#define TFF_XBLK (64 * TFF_LD)       // 64 rows x 32 K halfs = 5,120 bytes per buffer (double-buffered = 10,240 bytes)

inline half tff_dsv41_mma_e4m3_h(uint code) {
  if ((code & 0x7Fu) == 0x7Fu) return half(NAN);
  const half v = as_type<half>(ushort((code & 0x7Fu) << 7)) * half(256.0h);
  return (code & 0x80u) ? -v : v;
}

inline float tff_dsv41_mma_e8m0(uint code) {
  if (code == 255u) return NAN;
  return as_type<float>(code == 0u ? 0x00400000u : code << 23);
}

inline half2 tff_dsv41_mma_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8)) * half2(256.0h);
}

inline half tff_dsv41_mma_x_h(uint bits) {
  const float v = as_type<float>(bits);
  return half((TF_CTL == 1 && !isfinite(v)) ? 0.0f : v);
}

// Each of 256 threads stages 8 E4M3 weights (64 cols x 32 K = 2048 weights / 256 = 8) and 8 bf16 X elems (64 rows x 32 K = 2048 / 256 = 8).
inline void tff_dsv41_stage_w(threadgroup half* w_dst, uint2 w) {
  const uint2 mag = w & 0x7F7F7F7Fu;
  threadgroup half4* dst = (threadgroup half4*)w_dst;
  if (any(((mag + 0x01010101u) & 0x80808080u) != 0u)) {
    half v[8];
    for (uint b = 0; b < 8; ++b) v[b] = tff_dsv41_mma_e4m3_h(((b < 4 ? w.x : w.y) >> (8 * (b & 3))) & 0xFFu);
    dst[0] = half4(v[0], v[1], v[2], v[3]);
    dst[1] = half4(v[4], v[5], v[6], v[7]);
  } else {
    const half2 p0 = tff_dsv41_mma_h2(w.x), q0 = tff_dsv41_mma_h2(w.x >> 8);
    const half2 p1 = tff_dsv41_mma_h2(w.y), q1 = tff_dsv41_mma_h2(w.y >> 8);
    dst[0] = half4(p0.x, q0.x, p0.y, q0.y);
    dst[1] = half4(p1.x, q1.x, p1.y, q1.y);
  }
}

inline void tff_dsv41_stage_x(threadgroup half* x_dst, uint4 x4) {
  threadgroup half4* dst = (threadgroup half4*)x_dst;
  dst[0] = half4(tff_dsv41_mma_x_h(x4.x << 16), tff_dsv41_mma_x_h(x4.x & 0xFFFF0000u),
                 tff_dsv41_mma_x_h(x4.y << 16), tff_dsv41_mma_x_h(x4.y & 0xFFFF0000u));
  dst[1] = half4(tff_dsv41_mma_x_h(x4.z << 16), tff_dsv41_mma_x_h(x4.z & 0xFFFF0000u),
                 tff_dsv41_mma_x_h(x4.w << 16), tff_dsv41_mma_x_h(x4.w & 0xFFFF0000u));
}

inline void tff_dsv41_mma_64x64_group(thread float4 (&c0)[2], thread float4 (&c1)[2],
                                     const threadgroup half* x_sg, const threadgroup half* w_sg, float sc) {
  simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
  _Pragma("unroll")
  for (uint j = 0; j < 4; ++j) {
    acc0[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  _Pragma("unroll")
  for (uint s = 0; s < 4; ++s) {
    simdgroup_matrix<half, 8, 8> xa0, xa1;
    simdgroup_load(xa0, x_sg + 0 * TFF_LD + 8 * s, TFF_LD, ulong2(0, 0), false);
    simdgroup_load(xa1, x_sg + 8 * TFF_LD + 8 * s, TFF_LD, ulong2(0, 0), false);
    _Pragma("unroll")
    for (uint j = 0; j < 4; ++j) {
      simdgroup_matrix<half, 8, 8> wb;
      simdgroup_load(wb, w_sg + 8 * j * TFF_LD + 8 * s, TFF_LD, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0[j], xa0, wb, acc0[j]);
      simdgroup_multiply_accumulate(acc1[j], xa1, wb, acc1[j]);
    }
  }
  _Pragma("unroll")
  for (uint h = 0; h < 2; ++h) {
    const float4 v0 = float4(acc0[2 * h].thread_elements()[0], acc0[2 * h].thread_elements()[1],
                             acc0[2 * h + 1].thread_elements()[0], acc0[2 * h + 1].thread_elements()[1]);
    const float4 v1 = float4(acc1[2 * h].thread_elements()[0], acc1[2 * h].thread_elements()[1],
                             acc1[2 * h + 1].thread_elements()[0], acc1[2 * h + 1].thread_elements()[1]);
    c0[h] = fma(TF_CTL == 3 ? float4(half4(v0)) : v0, sc, c0[h]);
    c1[h] = fma(TF_CTL == 3 ? float4(half4(v1)) : v1, sc, c1[h]);
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(TFF_T)]] void tf_dsv41_fp8_mma_fast(
    const device ushort* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device T* Y [[buffer(3)]],
    constant TfDsv41Fp8MmaArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half wt[2][TFF_WBLK]; // 10,240 bytes
  threadgroup half xt[2][TFF_XBLK]; // 10,240 bytes (total = 20,480 bytes)

  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4);
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;

  const uint sg_r = sg >> 1;      // 0..3 (16 rows each = 64 rows)
  const uint sg_c = sg & 1u;      // 0..1 (32 cols each = 64 cols)
  const uint n_tile = tg.x * 64;
  const uint n_sg = n_tile + sg_c * 32;
  const bool col_live = n_sg < a.N;

  const uint r_tile = tg.y * 64;
  const uint r0 = r_tile + sg_r * 16 + fm;
  const uint r1 = r0 + 8;
  const bool live0 = col_live && (r0 < a.R);
  const bool live1 = col_live && (r1 < a.R);

  const uint groups = a.K / 32;
  // Cooperative staging indices: 256 threads -> 64 rows/cols x 4 chunks of 8 elements
  const uint st_rc = tid >> 2;         // 0..63
  const uint st_k = (tid & 3u) << 3;   // 0, 8, 16, 24
  const uint st_slot = st_rc * TFF_LD + st_k;
  const uint w_col = min(n_tile + st_rc, a.N - 1);
  const uint x_row = min(r_tile + st_rc, a.R - 1);
  const bool w_in = (n_tile + st_rc) < a.N;
  const bool x_in = (r_tile + st_rc) < a.R;

  const device uchar* W_ptr = W + ulong(w_col) * a.K + st_k;
  const device ushort* X_ptr = X + ulong(x_row) * a.K + st_k;
  const device uchar* S_ptr = S + ulong(min(n_sg, a.N - 32) / 32) * groups;

  // Prefetch group 0
  uint2 w_cur = w_in ? *(const device uint2*)(W_ptr) : uint2(0u);
  uint4 x_cur = x_in ? *(const device uint4*)(X_ptr) : uint4(0u);
  tff_dsv41_stage_w(wt[0] + st_slot, w_cur);
  tff_dsv41_stage_x(xt[0] + st_slot, x_cur);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 c0[2] = {float4(0.0f), float4(0.0f)};
  float4 c1[2] = {float4(0.0f), float4(0.0f)};

  for (uint g = 0; g < groups; ++g) {
    const bool more = (g + 1) < groups;
    uint2 w_nxt;
    uint4 x_nxt;
    if (more) {
      w_nxt = w_in ? *(const device uint2*)(W_ptr + (g + 1) * 32) : uint2(0u);
      x_nxt = x_in ? *(const device uint4*)(X_ptr + (g + 1) * 32) : uint4(0u);
    }
    const float sc = tff_dsv41_mma_e8m0(S_ptr[g]);
    tff_dsv41_mma_64x64_group(c0, c1, xt[g & 1] + sg_r * 16 * TFF_LD, wt[g & 1] + sg_c * 32 * TFF_LD, sc);
    if (more) {
      tff_dsv41_stage_w(wt[(g + 1) & 1] + st_slot, w_nxt);
      tff_dsv41_stage_x(xt[(g + 1) & 1] + st_slot, x_nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (live0)
    _Pragma("unroll")
    for (uint j = 0; j < 4; ++j)
      _Pragma("unroll")
      for (uint d = 0; d < 2; ++d) Y[ulong(r0) * a.N + n_sg + 8 * j + fn + d] = T(c0[j / 2][(j % 2) * 2 + d]);
  if (live1)
    _Pragma("unroll")
    for (uint j = 0; j < 4; ++j)
      _Pragma("unroll")
      for (uint d = 0; d < 2; ++d) Y[ulong(r1) * a.N + n_sg + 8 * j + fn + d] = T(c1[j / 2][(j % 2) * 2 + d]);
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && tid == 0) Y[ulong(a.R) * a.N] = T(1.0f);
}

template [[host_name("tf_dsv41_fp8_mma_fast_f32")]] [[kernel]] decltype(tf_dsv41_fp8_mma_fast<float>) tf_dsv41_fp8_mma_fast<float>;
template [[host_name("tf_dsv41_fp8_mma_fast_bf16")]] [[kernel]] decltype(tf_dsv41_fp8_mma_fast<bfloat>) tf_dsv41_fp8_mma_fast<bfloat>;

// =================================================================================================
// TF-12: Pre-scaled FP16 dense prefill shadow (exact E4M3 * E8M0 * 2^shift -> half, zero K=32 scale pauses)
// =================================================================================================

struct TfDsv41F16UnpackArgs {
  uint K, N;
  float scale_mul;
};

[[kernel]] void tf_dsv41_fp8_to_f16(
    const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]],
    device half* H [[buffer(2)]], constant TfDsv41F16UnpackArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint g = gid.x;
  const uint n = gid.y;
  const uint groups = a.K / 32u;
  if (g >= groups || n >= a.N) return;
  const float sc = tff_dsv41_mma_e8m0(S[(n / 32u) * groups + g]) * a.scale_mul;
  const device uchar* src = W + ulong(n) * a.K + g * 32u;
  device half* dst = H + ulong(n) * a.K + g * 32u;
  for (uint i = 0; i < 32u; ++i) {
    dst[i] = half(float(tff_dsv41_mma_e4m3_h(src[i])) * sc);
  }
}

struct TfDsv41F16MmaArgs {
  uint K, N, R;
  float inv_scale;
};

#define TF_F16_T 128u
#define TF_F16_LD 24u
#define TF_F16_BLK (64u * TF_F16_LD)

// TF-12E: 64x64 tile, 4 simdgroups (128t, 2x2 -> 32x32 = 4x4 MMA/sg), BK=16 double-buffered (12,288 B < 16KB -> 2 TGs/core + prefetched!).
template <typename T>
[[kernel, max_total_threads_per_threadgroup(TF_F16_T)]] void tf_dsv41_f16_mma(
    const device ushort* X [[buffer(0)]], const device half* W [[buffer(1)]],
    device T* Y [[buffer(2)]], constant TfDsv41F16MmaArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half wt[2][TF_F16_BLK]; // 6,144 bytes
  threadgroup half xt[2][TF_F16_BLK]; // 6,144 bytes (total = 12,288 bytes -> 2 TGs/core on M3U!)

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

  const uint sg_r = sg >> 1u;      // 0..1 (32 rows each = 64 rows)
  const uint sg_c = sg & 1u;       // 0..1 (32 cols each = 64 cols)
  const uint n_tile = tg.x * 64u;
  const uint n_sg = n_tile + sg_c * 32u;
  const bool col_live = n_sg < a.N;

  const uint r_tile = tg.y * 64u;
  const uint r_base = r_tile + sg_r * 32u + fm;

  const uint steps = a.K / 16u;
  // 128 threads stage 64 rows/cols x 16 K = 1024 elems -> 8 elems (1 uint4) per thread!
  const uint st_rc = tid >> 1u;         // 0..63
  const uint st_k = (tid & 1u) << 3u;   // 0 or 8
  const uint st_slot = st_rc * TF_F16_LD + st_k;
  const uint w_col = min(n_tile + st_rc, a.N - 1u);
  const uint x_row = min(r_tile + st_rc, a.R - 1u);
  const bool w_in = (n_tile + st_rc) < a.N;
  const bool x_in = (r_tile + st_rc) < a.R;

  const device half* W_ptr = W + ulong(w_col) * a.K + st_k;
  const device ushort* X_ptr = X + ulong(x_row) * a.K + st_k;

  simdgroup_matrix<float, 8, 8> acc[4][4];
  _Pragma("unroll")
  for (uint i = 0; i < 4u; ++i)
    _Pragma("unroll")
    for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

  // Prefetch step 0
  *(threadgroup uint4*)(wt[0] + st_slot) = w_in ? *(const device uint4*)(W_ptr) : uint4(0u);
  tff_dsv41_stage_x(xt[0] + st_slot, x_in ? *(const device uint4*)(X_ptr) : uint4(0u));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = 0; g < steps; ++g) {
    const uint buf = g & 1u;
    const bool more = (g + 1u) < steps;
    uint4 w_nxt = uint4(0u), x_nxt = uint4(0u);
    if (more) {
      const uint ko = (g + 1u) * 16u;
      w_nxt = w_in ? *(const device uint4*)(W_ptr + ko) : uint4(0u);
      x_nxt = x_in ? *(const device uint4*)(X_ptr + ko) : uint4(0u);
    }
    const threadgroup half* x_sg = xt[buf] + sg_r * 32u * TF_F16_LD;
    const threadgroup half* w_sg = wt[buf] + sg_c * 32u * TF_F16_LD;
    _Pragma("unroll")
    for (uint s = 0; s < 2u; ++s) {
      simdgroup_matrix<half, 8, 8> xa[4], wb[4];
      _Pragma("unroll")
      for (uint i = 0; i < 4u; ++i)
        simdgroup_load(xa[i], x_sg + 8u * i * TF_F16_LD + 8u * s, TF_F16_LD, ulong2(0, 0), false);
      _Pragma("unroll")
      for (uint j = 0; j < 4u; ++j)
        simdgroup_load(wb[j], w_sg + 8u * j * TF_F16_LD + 8u * s, TF_F16_LD, ulong2(0, 0), true);
      _Pragma("unroll")
      for (uint i = 0; i < 4u; ++i)
        _Pragma("unroll")
        for (uint j = 0; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
    if (more) {
      const uint nb = 1u - buf;
      *(threadgroup uint4*)(wt[nb] + st_slot) = w_nxt;
      tff_dsv41_stage_x(xt[nb] + st_slot, x_nxt);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float inv = a.inv_scale;
  if (col_live) {
    _Pragma("unroll")
    for (uint i = 0; i < 4u; ++i) {
      const uint r = r_base + 8u * i;
      if (r < a.R) {
        _Pragma("unroll")
        for (uint j = 0; j < 4u; ++j)
          _Pragma("unroll")
          for (uint d = 0; d < 2u; ++d)
            Y[ulong(r) * a.N + n_sg + 8u * j + fn + d] = T(acc[i][j].thread_elements()[d] * inv);
      }
    }
  }
}

template [[host_name("tf_dsv41_f16_mma_f32")]] [[kernel]] decltype(tf_dsv41_f16_mma<float>) tf_dsv41_f16_mma<float>;
template [[host_name("tf_dsv41_f16_mma_bf16")]] [[kernel]] decltype(tf_dsv41_f16_mma<bfloat>) tf_dsv41_f16_mma<bfloat>;

// Opt-in TF-9A relaxed 64x64 half-TG MMA (TF_DSV41_FAST_MMA=1)

#define MVF_T 256u
#define MVF_LD 40u
#define MVF_BLK (64u * MVF_LD)

inline half mvf_bf16_h(uint bits) {
  const float v = as_type<float>(bits);
  return half((TF_CTL == 1 && !isfinite(v)) ? 0.0f : v);
}

inline void mvf_stage_vec8(threadgroup half* dst, uint4 x4) {
  threadgroup half4* d = (threadgroup half4*)dst;
  d[0] = half4(mvf_bf16_h(x4.x << 16u), mvf_bf16_h(x4.x & 0xFFFF0000u),
               mvf_bf16_h(x4.y << 16u), mvf_bf16_h(x4.y & 0xFFFF0000u));
  d[1] = half4(mvf_bf16_h(x4.z << 16u), mvf_bf16_h(x4.z & 0xFFFF0000u),
               mvf_bf16_h(x4.w << 16u), mvf_bf16_h(x4.w & 0xFFFF0000u));
}

inline void mvf_stage_tail(threadgroup half* dst, const device ushort* src, uint k_base, uint k_lim, bool in_bounds) {
  for (uint i = 0; i < 8u; ++i) {
    const uint k = k_base + i;
    dst[i] = (in_bounds && k < k_lim) ? mvf_bf16_h(uint(src[k]) << 16u) : half(0.0h);
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(MVF_T)]] void tf_dsv41_mv_mma_fast(
    const device ushort* X [[buffer(0)]], const device ushort* Wt [[buffer(1)]], device T* Y [[buffer(2)]],
    constant TfDsv41MvMmaArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half xt[2][MVF_BLK]; // 10,240 B
  threadgroup half wt[2][MVF_BLK]; // 10,240 B (total 20,480 B)

  const uint qid = lane >> 2u;
  const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
  const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

  const uint sg_r = sg >> 1u;     // 0..3 (16 rows each = 64 rows)
  const uint sg_c = sg & 1u;      // 0..1 (32 cols each = 64 cols)
  const uint n_tile = tg.x * 64u;
  const uint n_sg = n_tile + sg_c * 32u;
  const uint r_tile = tg.y * 64u;
  const uint r0 = r_tile + sg_r * 16u + fm;
  const uint r1 = r0 + 8u;

  const uint k_lim = (TF_CTL == 2) ? (a.k & ~31u) : a.k;
  const uint full_groups = k_lim / 32u;
  const bool vec8 = ((a.k & 7u) == 0u) && (((ulong(X) | ulong(Wt)) & 15u) == 0u);

  const uint st_rc = tid >> 2u;         // 0..63
  const uint st_k = (tid & 3u) << 3u;   // 0, 8, 16, 24
  const uint st_slot = st_rc * MVF_LD + st_k;
  const uint w_col = min(n_tile + st_rc, a.n - 1u);
  const uint x_row = min(r_tile + st_rc, a.rows - 1u);
  const bool w_in = (n_tile + st_rc) < a.n;
  const bool x_in = (r_tile + st_rc) < a.rows;

  const device ushort* X_row_ptr = X + ulong(x_row) * a.k;
  const device ushort* W_col_ptr = Wt + ulong(w_col) * a.k;

  simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
  _Pragma("unroll")
  for (uint j = 0; j < 4u; ++j) {
    acc0[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[j] = simdgroup_matrix<float, 8, 8>(0.0f);
  }

  if (full_groups > 0u) {
    if (vec8) {
      const uint4 x_cur = x_in ? *(const device uint4*)(X_row_ptr + st_k) : uint4(0u);
      const uint4 w_cur = w_in ? *(const device uint4*)(W_col_ptr + st_k) : uint4(0u);
      mvf_stage_vec8(xt[0] + st_slot, x_cur);
      mvf_stage_vec8(wt[0] + st_slot, w_cur);
    } else {
      mvf_stage_tail(xt[0] + st_slot, X_row_ptr, st_k, k_lim, x_in);
      mvf_stage_tail(wt[0] + st_slot, W_col_ptr, st_k, k_lim, w_in);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0; g < full_groups; ++g) {
      const uint buf = g & 1u;
      const bool more = (g + 1u) < full_groups;
      uint4 x_nxt = uint4(0u), w_nxt = uint4(0u);
      if (more && vec8) {
        const uint nk = (g + 1u) * 32u + st_k;
        x_nxt = x_in ? *(const device uint4*)(X_row_ptr + nk) : uint4(0u);
        w_nxt = w_in ? *(const device uint4*)(W_col_ptr + nk) : uint4(0u);
      }
      const threadgroup half* x_sg = xt[buf] + sg_r * 16u * MVF_LD;
      const threadgroup half* w_sg = wt[buf] + sg_c * 32u * MVF_LD;
      _Pragma("unroll")
      for (uint s = 0; s < 4u; ++s) {
        simdgroup_matrix<half, 8, 8> xa0, xa1;
        simdgroup_load(xa0, x_sg + 0u * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), false);
        simdgroup_load(xa1, x_sg + 8u * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), false);
        _Pragma("unroll")
        for (uint j = 0; j < 4u; ++j) {
          simdgroup_matrix<half, 8, 8> wb;
          simdgroup_load(wb, w_sg + 8u * j * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc0[j], xa0, wb, acc0[j]);
          simdgroup_multiply_accumulate(acc1[j], xa1, wb, acc1[j]);
        }
      }
#if TF_CTL == 3
      _Pragma("unroll")
      for (uint j = 0; j < 4u; ++j) {
        acc0[j].thread_elements()[0] = float(half(acc0[j].thread_elements()[0]));
        acc0[j].thread_elements()[1] = float(half(acc0[j].thread_elements()[1]));
        acc1[j].thread_elements()[0] = float(half(acc1[j].thread_elements()[0]));
        acc1[j].thread_elements()[1] = float(half(acc1[j].thread_elements()[1]));
      }
#endif
      if (more) {
        const uint nb = 1u - buf;
        if (vec8) {
          mvf_stage_vec8(xt[nb] + st_slot, x_nxt);
          mvf_stage_vec8(wt[nb] + st_slot, w_nxt);
        } else {
          const uint nk = (g + 1u) * 32u + st_k;
          mvf_stage_tail(xt[nb] + st_slot, X_row_ptr, nk, k_lim, x_in);
          mvf_stage_tail(wt[nb] + st_slot, W_col_ptr, nk, k_lim, w_in);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Handle K tail when K is not a multiple of 32
  const uint k_tail = full_groups * 32u;
  if (k_tail < k_lim) {
    if (full_groups > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    mvf_stage_tail(xt[0] + st_slot, X_row_ptr, k_tail + st_k, k_lim, x_in);
    mvf_stage_tail(wt[0] + st_slot, W_col_ptr, k_tail + st_k, k_lim, w_in);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* x_sg = xt[0] + sg_r * 16u * MVF_LD;
    const threadgroup half* w_sg = wt[0] + sg_c * 32u * MVF_LD;
    _Pragma("unroll")
    for (uint s = 0; s < 4u; ++s) {
      simdgroup_matrix<half, 8, 8> xa0, xa1;
      simdgroup_load(xa0, x_sg + 0u * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), false);
      simdgroup_load(xa1, x_sg + 8u * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), false);
      _Pragma("unroll")
      for (uint j = 0; j < 4u; ++j) {
        simdgroup_matrix<half, 8, 8> wb;
        simdgroup_load(wb, w_sg + 8u * j * MVF_LD + 8u * s, MVF_LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0[j], xa0, wb, acc0[j]);
        simdgroup_multiply_accumulate(acc1[j], xa1, wb, acc1[j]);
      }
    }
  }

  if (r0 < a.rows) {
    _Pragma("unroll")
    for (uint j = 0; j < 4u; ++j) {
      const uint c = n_sg + 8u * j + fn;
      if (c < a.n) Y[ulong(r0) * a.n + c] = T(acc0[j].thread_elements()[0]);
      if (c + 1u < a.n) Y[ulong(r0) * a.n + c + 1u] = T(acc0[j].thread_elements()[1]);
    }
  }
  if (r1 < a.rows) {
    _Pragma("unroll")
    for (uint j = 0; j < 4u; ++j) {
      const uint c = n_sg + 8u * j + fn;
      if (c < a.n) Y[ulong(r1) * a.n + c] = T(acc1[j].thread_elements()[0]);
      if (c + 1u < a.n) Y[ulong(r1) * a.n + c + 1u] = T(acc1[j].thread_elements()[1]);
    }
  }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && tid == 0) Y[ulong(a.rows) * a.n] = T(1.0f);
}

template [[host_name("tf_dsv41_mv_mma_fast_f32")]] [[kernel]] decltype(tf_dsv41_mv_mma_fast<float>) tf_dsv41_mv_mma_fast<float>;
template [[host_name("tf_dsv41_mv_mma_fast_bf16")]] [[kernel]] decltype(tf_dsv41_mv_mma_fast<bfloat>) tf_dsv41_mv_mma_fast<bfloat>;
