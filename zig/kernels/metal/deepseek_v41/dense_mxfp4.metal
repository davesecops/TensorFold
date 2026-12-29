// DeepSeek-V4.1 native MXFP4 decode: register-only E2M1, r<=2 STRIPE8 GEMV, and zero-K-TGSM register-shuffle MMA.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#define DMX_UNROLL _Pragma("clang loop unroll(full)")
#define DMX_K(NAME, ...) template [[host_name(NAME)]] [[kernel]] decltype(__VA_ARGS__) __VA_ARGS__;

// Eight E2M1 codes of a 32-bit word as four half2 planes scaled by 2^-14: (n0,n4), (n1,n5), (n2,n6), (n3,n7).
inline void dmx_fp4_planes4(uint w, thread half2& a, thread half2& b, thread half2& c, thread half2& d) {
  const uint even = ((w & 0x07070707u) << 1u) | ((w & 0x08080808u) << 4u);
  const uint odd  = ((w & 0x70707070u) >> 3u) | (w & 0x80808080u);
  a = as_type<half2>((even & 0x00ff00ffu) << 8u);
  b = as_type<half2>((odd  & 0x00ff00ffu) << 8u);
  c = as_type<half2>(even & 0xff00ff00u);
  d = as_type<half2>(odd  & 0xff00ff00u);
}

// Two E2M1 nibbles at shift `sh` of (w0, w1) as a half2 scaled by 2^-14 (zero IMUL, preserves -0.0).
__attribute__((always_inline)) inline half2 dmx_fp4_pair(uint w0, uint w1, uint sh) {
  const uint b = ((w0 >> sh) & 0xFu) | (((w1 >> sh) & 0xFu) << 16u);
  return as_type<half2>(((b & 0x00070007u) << 9u) | ((b & 0x00080008u) << 12u));
}

// Fast-path E8M0 scale with 2^14 E2M1 offset folded into FP32 exponent (exact for e <= 240).
__attribute__((always_inline)) inline float dmx_fast_scale(uchar e) {
  return as_type<float>((uint(e) + 14u) << 23u);
}

// Split-scale fma(p * 2^14 * 2^(e-127), 1, acc): exact for every E8M0 byte 0..254, NaN for 255.
inline float dmx_scaled_fma(float p, uchar e, float acc) {
  if (e <= 240u) return fma(p, dmx_fast_scale(e), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23u),
             as_type<float>(uint(d - d1 + 127) << 23u), acc);
}

inline float dmx_dot8_planes(half2 a, half2 b, half2 c, half2 d,
                             float2 x01, float2 x23, float2 x45, float2 x67, float p) {
  p = fma(x01.x, float(a.x), p);
  p = fma(x01.y, float(b.x), p);
  p = fma(x23.x, float(c.x), p);
  p = fma(x23.y, float(d.x), p);
  p = fma(x45.x, float(a.y), p);
  p = fma(x45.y, float(b.y), p);
  p = fma(x67.x, float(c.y), p);
  return fma(x67.y, float(d.y), p);
}

// Exact base KC=4 binary tree across c = lane >> 3 (0..3) holding contiguous sub = lane & 7.
inline float dmx_sum4_s8(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  return v;
}

inline float2 dmx_red4(const threadgroup float2* p, uint stride) {
  return (p[0u * stride] + p[1u * stride]) + (p[2u * stride] + p[3u * stride]);
}

inline float2 dmx_red8(const threadgroup float2* p, uint stride) {
  return dmx_red4(p, stride) + dmx_red4(p + 4u * stride, stride);
}

inline float2 dmx_red16(const threadgroup float2* p, uint stride) {
  return dmx_red8(p, stride) + dmx_red8(p + 8u * stride, stride);
}

template <uint NS>
__attribute__((always_inline)) inline float2 dmx_red_ns(const threadgroup float2* p, uint stride);
template <>
__attribute__((always_inline)) inline float2 dmx_red_ns<4u>(const threadgroup float2* p, uint stride) {
  return dmx_red4(p, stride);
}
template <>
__attribute__((always_inline)) inline float2 dmx_red_ns<16u>(const threadgroup float2* p, uint stride) {
  return dmx_red16(p, stride);
}

// Shared GEMV hot/cold scaling epilogue using single-source dmx_fast_scale.
template <uint RP>
__attribute__((always_inline)) inline void dmx_gemv_scale_acc(
    thread float (&acc)[RP], const thread float (&pv)[RP], uchar sc) {
  if (sc <= 240u) {
    const float sf = dmx_fast_scale(sc);
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) acc[r] = fma(pv[r], sf, acc[r]);
  } else {
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) acc[r] = dmx_scaled_fma(pv[r], sc, acc[r]);
  }
}

// Shared GEMV 32-element group dot + single-source scale accumulation across NT tiles.
template <uint RP, uint NT>
__attribute__((always_inline)) inline void dmx_gemv_group(
    const device uint4* const (&xp)[RP], const thread uint4 (&q)[NT], const thread uchar (&sc)[NT],
    uint g, thread float (&acc)[NT][RP]) {
  float pv[NT][RP];
  DMX_UNROLL for (uint j = 0u; j < NT; ++j)
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) pv[j][r] = 0.0f;
  DMX_UNROLL for (uint u = 0u; u < 4u; ++u) {
    half2 h04[NT], h15[NT], h26[NT], h37[NT];
    DMX_UNROLL for (uint j = 0u; j < NT; ++j) dmx_fp4_planes4(q[j][u], h04[j], h15[j], h26[j], h37[j]);
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) {
      const uint4 xv = xp[r][4u * g + u];
      const float2 x01 = float2(as_type<bfloat2>(xv.x)), x23 = float2(as_type<bfloat2>(xv.y));
      const float2 x45 = float2(as_type<bfloat2>(xv.z)), x67 = float2(as_type<bfloat2>(xv.w));
      DMX_UNROLL for (uint j = 0u; j < NT; ++j)
        pv[j][r] = dmx_dot8_planes(h04[j], h15[j], h26[j], h37[j], x01, x23, x45, x67, pv[j][r]);
    }
  }
  DMX_UNROLL for (uint j = 0u; j < NT; ++j) dmx_gemv_scale_acc<RP>(acc[j], pv[j], sc[j]);
}

// Single-source MMA scale accumulation: exact hot fast-scale FMA for e <= 240, exact split-scale otherwise.
__attribute__((always_inline)) inline void dmx_mma_scale_pair(thread float2& acc, float2 p, uchar2 sc) {
  if (sc.x <= 240u && sc.y <= 240u) {
    acc.x = fma(p.x, dmx_fast_scale(sc.x), acc.x);
    acc.y = fma(p.y, dmx_fast_scale(sc.y), acc.y);
  } else {
    acc.x = dmx_scaled_fma(p.x, sc.x, acc.x);
    acc.y = dmx_scaled_fma(p.y, sc.y, acc.y);
  }
}

// Zero-TGSM GEMV (exact base KC=4 for K < 2048, 64T = 32 cols/TG, 512B coalesced uint4 loads).
template <uint RP>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_dense_mx_g4(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint G = a.x >> 5u, n8_0 = tile.x * 4u + sg * 2u, t8_0 = tile.z * (a.y >> 3u) + n8_0;
  const uint c = lane >> 3u, sub = lane & 7u;
  const ulong xs4 = ulong(a.x >> 3u);
  const device uint4* xp[RP];
  DMX_UNROLL for (uint r = 0u; r < RP; ++r) xp[r] = X + ulong(tile.z * a.z + min(r, a.z - 1u)) * xs4;
  float acc[2][RP];
  DMX_UNROLL for (uint j = 0u; j < 2u; ++j)
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) acc[j][r] = 0.0f;
  if (c < G) {
    ulong bw[2];
    uint4 q[2];
    uchar sc[2];
    DMX_UNROLL for (uint j = 0u; j < 2u; ++j) {
      bw[j] = ulong(t8_0 + j) * ulong(G) * 8ul + ulong(sub);
      q[j] = W[bw[j] + ulong(c) * 8ul];
      sc[j] = S[bw[j] + ulong(c) * 8ul];
    }
    for (uint g = c; g < G; g += 4u) {
      const uint gn = g + 4u;
      uint4 qn[2] = {q[0], q[1]};
      uchar scn[2] = {sc[0], sc[1]};
      if (gn < G) {
        const ulong off = ulong(gn) * 8ul;
        DMX_UNROLL for (uint j = 0u; j < 2u; ++j) qn[j] = W[bw[j] + off], scn[j] = S[bw[j] + off];
      }
      dmx_gemv_group<RP, 2>(xp, q, sc, g, acc);
      DMX_UNROLL for (uint j = 0u; j < 2u; ++j) q[j] = qn[j], sc[j] = scn[j];
    }
  }
  DMX_UNROLL for (uint r = 0u; r < RP; ++r) {
    const float v0 = dmx_sum4_s8(acc[0][r]), v0_hi = simd_shuffle_xor(v0, 1u);
    const float v1 = dmx_sum4_s8(acc[1][r]), v1_hi = simd_shuffle_xor(v1, 1u);
    if (c == 0u && (sub & 1u) == 0u && r < a.z) {
      const ulong y_off = ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(n8_0 * 4u + (sub >> 1u));
      Y[y_off] = bfloat2(float2(v0, v0_hi));
      Y[y_off + 4ul] = bfloat2(float2(v1, v1_hi));
    }
  }
}

// Coalesced GEMV (exact base KC=16 for K >= 2048, 128T = 4 SGs, NT=1 or 2 tiles/TG, 0 K-loop barriers).
template <uint RP, uint NT>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dense_mx_g16(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4][NT * RP * 8u];
  const uint G = a.x >> 5u, n8_0 = tile.x * NT, t8_0 = tile.z * (a.y >> 3u) + n8_0;
  const uint c_in_sg = lane >> 3u, sub = lane & 7u, c = sg * 4u + c_in_sg;
  const ulong xs4 = ulong(a.x >> 3u);
  const device uint4* xp[RP];
  DMX_UNROLL for (uint r = 0u; r < RP; ++r) xp[r] = X + ulong(tile.z * a.z + min(r, a.z - 1u)) * xs4;
  float acc[NT][RP];
  DMX_UNROLL for (uint j = 0u; j < NT; ++j)
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) acc[j][r] = 0.0f;
  if (c < G) {
    ulong bw[NT];
    uint4 q[NT];
    uchar sc[NT];
    DMX_UNROLL for (uint j = 0u; j < NT; ++j) {
      bw[j] = ulong(t8_0 + j) * ulong(G) * 8ul + ulong(sub);
      q[j] = W[bw[j] + ulong(c) * 8ul];
      sc[j] = S[bw[j] + ulong(c) * 8ul];
    }
    for (uint g = c; g < G; g += 16u) {
      const uint gn = g + 16u;
      uint4 qn[NT];
      uchar scn[NT];
      DMX_UNROLL for (uint j = 0u; j < NT; ++j) qn[j] = q[j], scn[j] = sc[j];
      if (gn < G) {
        const ulong off = ulong(gn) * 8ul;
        DMX_UNROLL for (uint j = 0u; j < NT; ++j) qn[j] = W[bw[j] + off], scn[j] = S[bw[j] + off];
      }
      dmx_gemv_group<RP, NT>(xp, q, sc, g, acc);
      DMX_UNROLL for (uint j = 0u; j < NT; ++j) q[j] = qn[j], sc[j] = scn[j];
    }
  }
  DMX_UNROLL for (uint j = 0u; j < NT; ++j)
    DMX_UNROLL for (uint r = 0u; r < RP; ++r) {
      const float v = dmx_sum4_s8(acc[j][r]);
      if (c_in_sg == 0u) red[sg][(j * RP + r) * 8u + sub] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    DMX_UNROLL for (uint j = 0u; j < NT; ++j)
      DMX_UNROLL for (uint r = 0u; r < RP; ++r) {
        const uint off = (j * RP + r) * 8u + sub;
        const float sum = (c_in_sg == 0u) ? ((red[0][off] + red[1][off]) + (red[2][off] + red[3][off])) : 0.0f;
        const float sum_hi = simd_shuffle_xor(sum, 1u);
        if (c_in_sg == 0u && (sub & 1u) == 0u && r < a.z)
          Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong((n8_0 + j) * 4u + (sub >> 1u))] = bfloat2(float2(sum, sum_hi));
      }
  }
}

// Zero-K-TGSM register-shuffle STRIPE8 MMA matching Wave 2 exact NS/TN geometry and KC=4/16 reduction order.
template <uint NS, uint TN>
[[kernel, max_total_threads_per_threadgroup(32u * NS)]] void tf_dsv41_dense_mx_m(
    const device bfloat2* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar2* S2 [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
  const uint fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const uint fn2 = fn >> 1u, fm_sh = fm << 2u, l0 = fn << 2u, l1 = l0 + 4u;
  const uint r = tile.y * 8u + fm, G = a.x >> 5u, t0 = tile.x * TN;
  const ulong base0 = ulong(tile.z * (a.y >> 3u) + t0) * ulong(G);
  const device bfloat2* x = X + ulong(tile.z * a.z + min(r, a.z - 1u)) * ulong(a.x >> 1u) + fn2;
  float2 sum[TN];
  DMX_UNROLL for (uint t = 0u; t < TN; ++t) sum[t] = float2(0.0f);
  for (uint g = sg; g < G; g += NS) {
    bfloat2 z[4];
    DMX_UNROLL for (uint s = 0u; s < 4u; ++s) z[s] = x[ulong(g) * 16ul + 4ul * s];
    uint words[TN];
    uchar2 scales[TN];
    DMX_UNROLL for (uint t = 0u; t < TN; ++t) {
      const ulong bg = base0 + ulong(t) * ulong(G) + ulong(g);
      words[t] = W[bg * 32ul + lane];
      scales[t] = S2[bg * 4ul + fn2];
    }
    DMX_UNROLL for (uint t = 0u; t < TN; ++t) {
      const uint word = words[t];
      simdgroup_matrix<float, 8, 8> dot(0.0f);
      DMX_UNROLL for (uint s = 0u; s < 4u; ++s) {
        const uint w0 = simd_shuffle(word, l0 + s);
        const uint w1 = simd_shuffle(word, l1 + s);
        const bfloat2 bv = bfloat2(dmx_fp4_pair(w0, w1, fm_sh));
        simdgroup_matrix<bfloat, 8, 8> xa, wb;
        xa.thread_elements()[0] = z[s].x;
        xa.thread_elements()[1] = z[s].y;
        wb.thread_elements()[0] = bv.x;
        wb.thread_elements()[1] = bv.y;
        simdgroup_multiply_accumulate(dot, xa, wb, dot);
      }
      dmx_mma_scale_pair(sum[t], float2(dot.thread_elements()[0], dot.thread_elements()[1]), scales[t]);
    }
  }
  threadgroup float2 parts[TN * NS * 32u];
  DMX_UNROLL for (uint t = 0u; t < TN; ++t) parts[(t * NS + sg) * 32u + lane] = sum[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < TN && r < a.z) {
    const threadgroup float2* p = parts + sg * NS * 32u + lane;
    Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(t0 + sg) * 4ul + fn2] = bfloat2(dmx_red_ns<NS>(p, 32u));
  }
}

DMX_K("tf_dsv41_dense_mx_g4_r1", tf_dsv41_dense_mx_g4<1>)
DMX_K("tf_dsv41_dense_mx_g4_r2", tf_dsv41_dense_mx_g4<2>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r1", tf_dsv41_dense_mx_g16<1, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r2", tf_dsv41_dense_mx_g16<2, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r1", tf_dsv41_dense_mx_g16<1, 2>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r2", tf_dsv41_dense_mx_g16<2, 2>)
DMX_K("tf_dsv41_dense_mx_m4_4", tf_dsv41_dense_mx_m<4, 4>)
DMX_K("tf_dsv41_dense_mx_m16_1", tf_dsv41_dense_mx_m<16, 1>)
DMX_K("tf_dsv41_dense_mx_m16_2", tf_dsv41_dense_mx_m<16, 2>)
