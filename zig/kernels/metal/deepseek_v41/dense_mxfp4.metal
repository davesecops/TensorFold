// DeepSeek-V4.1 native MXFP4 decode: register-only bit-plane E2M1 + coalesced STRIPE8 GEMV/MMA.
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

inline void dmx_stage8(threadgroup bfloat* dst, uint word) {
  half2 h04, h15, h26, h37;
  dmx_fp4_planes4(word, h04, h15, h26, h37);
  const bfloat2 b04 = bfloat2(h04), b15 = bfloat2(h15), b26 = bfloat2(h26), b37 = bfloat2(h37);
  *(threadgroup bfloat4*)(dst) = bfloat4(b04.x, b15.x, b26.x, b37.x);
  *(threadgroup bfloat4*)(dst + 4u) = bfloat4(b04.y, b15.y, b26.y, b37.y);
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

// Broadcast per-column E8M0 scales across MMA lanes and accumulate into FP32 tile registers.
template <uint RT, uint NJ>
__attribute__((always_inline)) inline void dmx_mma_scale_acc(
    thread float (&acc)[RT][NJ][2], const thread simdgroup_matrix<float, 8, 8> (&p)[RT][NJ],
    uchar sc_b, uint fn) {
  const bool fast = simd_all(sc_b <= 240u);
  DMX_UNROLL for (uint j = 0u; j < NJ; ++j) {
    const uchar s0 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn));
    const uchar s1 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn + 1u));
    if (fast) {
      const float f0 = dmx_fast_scale(s0), f1 = dmx_fast_scale(s1);
      DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
        acc[rt][j][0] = fma(p[rt][j].thread_elements()[0], f0, acc[rt][j][0]);
        acc[rt][j][1] = fma(p[rt][j].thread_elements()[1], f1, acc[rt][j][1]);
      }
    } else {
      DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
        acc[rt][j][0] = dmx_scaled_fma(p[rt][j].thread_elements()[0], s0, acc[rt][j][0]);
        acc[rt][j][1] = dmx_scaled_fma(p[rt][j].thread_elements()[1], s1, acc[rt][j][1]);
      }
    }
  }
}

// Shared half-staged 32-column MMA group step (LD=20 read-bank-free TGSM, uint4 W).
template <uint RT>
__attribute__((always_inline)) inline void dmx_mma_c32_step(
    threadgroup bfloat* wt_sg, const device bfloat* const (&xr)[RT], uint4 q, uint g,
    uint lane, bool more, thread simdgroup_matrix<float, 8, 8> (&p)[RT][4]) {
  constexpr uint LD = 20u;
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt)
    DMX_UNROLL for (uint j = 0u; j < 4u; ++j) p[rt][j] = simdgroup_matrix<float, 8, 8>(0.0f);
  DMX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    dmx_stage8(wt_sg + lane * LD, q[2u * h]);
    dmx_stage8(wt_sg + lane * LD + 8u, q[2u * h + 1u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    DMX_UNROLL for (uint s = 0u; s < 2u; ++s) {
      simdgroup_matrix<bfloat, 8, 8> wb[4];
      DMX_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_load(wb[j], wt_sg + 8u * j * LD + s * 8u, LD, ulong2(0, 0), true);
      DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
        const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + (2u * h + s) * 8u));
        simdgroup_matrix<bfloat, 8, 8> xa;
        xa.thread_elements()[0] = x2.x;
        xa.thread_elements()[1] = x2.y;
        DMX_UNROLL for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(p[rt][j], xa, wb[j], p[rt][j]);
      }
    }
    if (h == 0u || more) simdgroup_barrier(mem_flags::mem_threadgroup);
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

// Bit-equal MMA (exact base KC=4 for K < 2048, 4 SGs = 128T, 32 cols/TG, 5 KiB read-bank-free TGSM).
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dense_mx_m4_c32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup uint sm[1280];
  threadgroup bfloat* wt_sg = ((threadgroup bfloat*)sm) + sg * (32u * 20u);
  const uint G = a.x >> 5u, t8_0 = tile.z * (a.y >> 3u) + tile.x * 4u;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u), fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const device bfloat* xr[RT];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][4][2];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt)
    DMX_UNROLL for (uint j = 0u; j < 4u; ++j) acc[rt][j][0] = 0.0f, acc[rt][j][1] = 0.0f;
  if (sg < G) {
    const ulong base_w = ulong(t8_0 + (lane >> 3u)) * ulong(G) * 8ul + ulong(lane & 7u);
    uint4 q = W[base_w + ulong(sg) * 8ul];
    uchar sc_b = S[base_w + ulong(sg) * 8ul];
    for (uint g = sg; g < G; g += 4u) {
      const uint gn = g + 4u;
      uint4 qn = q;
      uchar sc_bn = sc_b;
      if (gn < G) { const ulong wn = base_w + ulong(gn) * 8ul; qn = W[wn]; sc_bn = S[wn]; }
      simdgroup_matrix<float, 8, 8> p[RT][4];
      dmx_mma_c32_step<RT>(wt_sg, xr, q, g, lane, gn < G, p);
      dmx_mma_scale_acc<RT, 4>(acc, p, sc_b, fn);
      q = qn;
      sc_b = sc_bn;
    }
  }
  threadgroup float* red = (threadgroup float*)sm;
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DMX_UNROLL for (uint j = 0u; j < 4u; ++j) {
      red[(sg * 8u + fm) * 32u + 8u * j + fn] = acc[rt][j][0];
      red[(sg * 8u + fm) * 32u + 8u * j + fn + 1u] = acc[rt][j][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const uint lr = tid >> 4u, c2 = tid & 15u, r = rt * 8u + lr;
      if (r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 16u + c2)] =
          bfloat2(dmx_red4((const threadgroup float2*)red + lr * 16u + c2, 128u));
    }
  }
}

// Bit-equal MMA (exact base KC=16 for K >= 2048, 16 SGs = 512T, 8 cols/TG, 9 KiB read-bank-free TGSM).
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dense_mx_m16_c8(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD = 36u;
  alignas(16) threadgroup bfloat wt[16][8u * LD];
  const uint G = a.x >> 5u, t8 = tile.z * (a.y >> 3u) + tile.x;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u), fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const device uint* Wu = (const device uint*)W;
  const device bfloat* xr[RT];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][1][2];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) acc[rt][0][0] = 0.0f, acc[rt][0][1] = 0.0f;
  if (sg < G) {
    const ulong g_base = ulong(t8) * ulong(G);
    uint word = Wu[(g_base + sg) * 32ul + lane];
    uchar sc_b = (lane < 8u) ? S[(g_base + sg) * 8ul + lane] : 127u;
    for (uint g = sg; g < G; g += 16u) {
      dmx_stage8(wt[sg] + (lane >> 2u) * LD + (lane & 3u) * 8u, word);
      const uint gn = g + 16u;
      uint word_n = word;
      uchar sc_bn = sc_b;
      if (gn < G) { word_n = Wu[(g_base + gn) * 32ul + lane]; sc_bn = (lane < 8u) ? S[(g_base + gn) * 8ul + lane] : 127u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<float, 8, 8> p[RT][1];
      DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) p[rt][0] = simdgroup_matrix<float, 8, 8>(0.0f);
      DMX_UNROLL for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<bfloat, 8, 8> wb;
        simdgroup_load(wb, wt[sg] + s * 8u, LD, ulong2(0, 0), true);
        DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
          const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + s * 8u));
          simdgroup_matrix<bfloat, 8, 8> xa;
          xa.thread_elements()[0] = x2.x;
          xa.thread_elements()[1] = x2.y;
          simdgroup_multiply_accumulate(p[rt][0], xa, wb, p[rt][0]);
        }
      }
      dmx_mma_scale_acc<RT, 1>(acc, p, sc_b, fn);
      if (gn < G) simdgroup_barrier(mem_flags::mem_threadgroup);
      word = word_n;
      sc_b = sc_bn;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)&wt[0][0];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
    const uint r = rt * 8u + fm;
    red[(sg * (RT * 8u) + r) * 8u + fn] = acc[rt][0][0];
    red[(sg * (RT * 8u) + r) * 8u + fn + 1u] = acc[rt][0][1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < RT * 32u) {
    const uint r = tid >> 2u, c2 = tid & 3u;
    if (r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 4u + c2)] =
        bfloat2(dmx_red16((const threadgroup float2*)red + r * 4u + c2, RT * 32u));
  }
}

// Bit-equal MMA (exact base KC=16, 16 SGs = 512T, 16 cols/TG, 10 KiB read-bank-free TGSM, uint2 W).
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dense_mx_m16_c16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD = 20u;
  alignas(16) threadgroup uint sm[2560];
  threadgroup bfloat* wt_sg = ((threadgroup bfloat*)sm) + sg * (16u * LD);
  const uint G = a.x >> 5u, t8_0 = tile.z * (a.y >> 3u) + tile.x * 2u;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u), fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const uint col16 = lane >> 1u, wt_hk = lane & 1u;
  const device uint2* W2 = (const device uint2*)W;
  const device bfloat* xr[RT];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][2][2];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt)
    DMX_UNROLL for (uint j = 0u; j < 2u; ++j) acc[rt][j][0] = 0.0f, acc[rt][j][1] = 0.0f;
  if (sg < G) {
    const ulong w_base = ulong(t8_0 + (lane >> 4u)) * ulong(G), s_base = ulong(t8_0 + (lane >> 3u)) * ulong(G);
    uint2 q = W2[(w_base + sg) * 16ul + (lane & 15u)];
    uchar sc_b = (lane < 16u) ? S[(s_base + sg) * 8ul + (lane & 7u)] : 127u;
    for (uint g = sg; g < G; g += 16u) {
      const uint gn = g + 16u;
      uint2 qn = q;
      uchar sc_bn = sc_b;
      if (gn < G) { qn = W2[(w_base + gn) * 16ul + (lane & 15u)]; sc_bn = (lane < 16u) ? S[(s_base + gn) * 8ul + (lane & 7u)] : 127u; }
      const uint qy_s = simd_shuffle_xor(q.y, 1u), qx_s = simd_shuffle_xor(q.x, 1u);
      simdgroup_matrix<float, 8, 8> p[RT][2];
      DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt)
        DMX_UNROLL for (uint j = 0u; j < 2u; ++j) p[rt][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      DMX_UNROLL for (uint h = 0u; h < 2u; ++h) {
        dmx_stage8(wt_sg + col16 * LD + wt_hk * 8u, (h == 0u) ? ((wt_hk == 0u) ? q.x : qy_s) : ((wt_hk == 0u) ? qx_s : q.y));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        DMX_UNROLL for (uint s = 0u; s < 2u; ++s) {
          simdgroup_matrix<bfloat, 8, 8> wb0, wb1;
          simdgroup_load(wb0, wt_sg + s * 8u, LD, ulong2(0, 0), true);
          simdgroup_load(wb1, wt_sg + 8u * LD + s * 8u, LD, ulong2(0, 0), true);
          DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
            const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + (2u * h + s) * 8u));
            simdgroup_matrix<bfloat, 8, 8> xa;
            xa.thread_elements()[0] = x2.x;
            xa.thread_elements()[1] = x2.y;
            simdgroup_multiply_accumulate(p[rt][0], xa, wb0, p[rt][0]);
            simdgroup_multiply_accumulate(p[rt][1], xa, wb1, p[rt][1]);
          }
        }
        if (h == 0u || gn < G) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      dmx_mma_scale_acc<RT, 2>(acc, p, sc_b, fn);
      q = qn;
      sc_b = sc_bn;
    }
  }
  threadgroup float* red = (threadgroup float*)sm;
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DMX_UNROLL for (uint j = 0u; j < 2u; ++j) {
      red[(sg * 8u + fm) * 16u + 8u * j + fn] = acc[rt][j][0];
      red[(sg * 8u + fm) * 16u + 8u * j + fn + 1u] = acc[rt][j][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
      const uint lr = tid >> 3u, c2 = tid & 7u, r = rt * 8u + lr;
      if (r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 8u + c2)] =
          bfloat2(dmx_red16((const threadgroup float2*)red + lr * 8u + c2, 64u));
    }
  }
}

// Bit-equal MMA (exact base KC=16 via 2 chains/SG, 8 SGs = 256T, 32 cols/TG, 10 KiB TGSM, uint4 W).
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dense_mx_m16_c32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup uint sm[2560];
  threadgroup bfloat* wt_sg = ((threadgroup bfloat*)sm) + sg * (32u * 20u);
  const uint G = a.x >> 5u, t8_0 = tile.z * (a.y >> 3u) + tile.x * 4u, c0 = 2u * sg;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u), fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const device bfloat* xr[RT];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc0[RT][4][2], acc1[RT][4][2];
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt)
    DMX_UNROLL for (uint j = 0u; j < 4u; ++j)
      acc0[rt][j][0] = 0.0f, acc0[rt][j][1] = 0.0f, acc1[rt][j][0] = 0.0f, acc1[rt][j][1] = 0.0f;
  if (c0 < G) {
    const ulong base_w = ulong(t8_0 + (lane >> 3u)) * ulong(G) * 8ul + ulong(lane & 7u);
    uint4 q0 = W[base_w + ulong(c0) * 8ul];
    uchar sc0 = S[base_w + ulong(c0) * 8ul];
    for (uint g0 = c0; g0 < G; g0 += 16u) {
      const uint g1 = g0 + 1u;
      uint4 q1 = q0;
      uchar sc1 = sc0;
      if (g1 < G) { const ulong w1 = base_w + ulong(g1) * 8ul; q1 = W[w1]; sc1 = S[w1]; }
      simdgroup_matrix<float, 8, 8> p[RT][4];
      dmx_mma_c32_step<RT>(wt_sg, xr, q0, g0, lane, g1 < G, p);
      dmx_mma_scale_acc<RT, 4>(acc0, p, sc0, fn);
      if (g1 < G) {
        const uint gn = g0 + 16u;
        if (gn < G) { const ulong wn = base_w + ulong(gn) * 8ul; q0 = W[wn]; sc0 = S[wn]; }
        dmx_mma_c32_step<RT>(wt_sg, xr, q1, g1, lane, gn < G, p);
        dmx_mma_scale_acc<RT, 4>(acc1, p, sc1, fn);
      }
    }
  }
  threadgroup float* red = (threadgroup float*)sm;
  DMX_UNROLL for (uint rt = 0u; rt < RT; ++rt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    DMX_UNROLL for (uint j = 0u; j < 4u; ++j) {
      red[(sg * 8u + fm) * 32u + 8u * j + fn] = acc0[rt][j][0] + acc1[rt][j][0];
      red[(sg * 8u + fm) * 32u + 8u * j + fn + 1u] = acc0[rt][j][1] + acc1[rt][j][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const uint lr = tid >> 4u, c2 = tid & 15u, r = rt * 8u + lr;
      if (r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 16u + c2)] =
          bfloat2(dmx_red8((const threadgroup float2*)red + lr * 16u + c2, 128u));
    }
  }
}

DMX_K("tf_dsv41_dense_mx_g4_r1", tf_dsv41_dense_mx_g4<1>)
DMX_K("tf_dsv41_dense_mx_g4_r2", tf_dsv41_dense_mx_g4<2>)
DMX_K("tf_dsv41_dense_mx_g4_r3", tf_dsv41_dense_mx_g4<3>)
DMX_K("tf_dsv41_dense_mx_g4_r4", tf_dsv41_dense_mx_g4<4>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r1", tf_dsv41_dense_mx_g16<1, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r2", tf_dsv41_dense_mx_g16<2, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r3", tf_dsv41_dense_mx_g16<3, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c8_r4", tf_dsv41_dense_mx_g16<4, 1>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r1", tf_dsv41_dense_mx_g16<1, 2>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r2", tf_dsv41_dense_mx_g16<2, 2>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r3", tf_dsv41_dense_mx_g16<3, 2>)
DMX_K("tf_dsv41_dense_mx_g16_c16_r4", tf_dsv41_dense_mx_g16<4, 2>)
DMX_K("tf_dsv41_dense_mx_m4_c32_r8", tf_dsv41_dense_mx_m4_c32<1>)
DMX_K("tf_dsv41_dense_mx_m4_c32_r16", tf_dsv41_dense_mx_m4_c32<2>)
DMX_K("tf_dsv41_dense_mx_m16_c8_r8", tf_dsv41_dense_mx_m16_c8<1>)
DMX_K("tf_dsv41_dense_mx_m16_c8_r16", tf_dsv41_dense_mx_m16_c8<2>)
DMX_K("tf_dsv41_dense_mx_m16_c16_r8", tf_dsv41_dense_mx_m16_c16<1>)
DMX_K("tf_dsv41_dense_mx_m16_c16_r16", tf_dsv41_dense_mx_m16_c16<2>)
DMX_K("tf_dsv41_dense_mx_m16_c32_r8", tf_dsv41_dense_mx_m16_c32<1>)
