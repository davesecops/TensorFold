// DeepSeek-V4.1 native MXFP4 decode: register-only bit-plane E2M1 + coalesced STRIPE8 GEMV/MMA.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Eight E2M1 codes of a 32-bit word as four half2 planes scaled by 2^-14: (n0,n4), (n1,n5), (n2,n6), (n3,n7).
inline void dmx_fp4_planes4(uint w, thread half2& a, thread half2& b, thread half2& c, thread half2& d) {
  const uint even = ((w & 0x07070707u) << 1u) | ((w & 0x08080808u) << 4u);
  const uint odd  = ((w & 0x70707070u) >> 3u) | (w & 0x80808080u);
  a = as_type<half2>((even & 0x00ff00ffu) << 8u);
  b = as_type<half2>((odd  & 0x00ff00ffu) << 8u);
  c = as_type<half2>(even & 0xff00ff00u);
  d = as_type<half2>(odd  & 0xff00ff00u);
}

// Split-scale fma(p * 2^14 * 2^(e-127), 1, acc): exact for every E8M0 byte 0..254, NaN for 255.
inline float dmx_scaled_fma(float p, uchar e, float acc) {
  if (e <= 240u) return fma(p, as_type<float>((uint(e) + 14u) << 23u), acc);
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

inline float dmx_sum8(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 4u);
  return v;
}

inline float dmx_sum16(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 8u);
  return v;
}

inline float2 dmx_red8(const threadgroup float2* p, uint stride) {
  return ((p[0u * stride] + p[1u * stride]) + (p[2u * stride] + p[3u * stride])) +
         ((p[4u * stride] + p[5u * stride]) + (p[6u * stride] + p[7u * stride]));
}

inline float2 dmx_red16(const threadgroup float2* p, uint stride) {
  return dmx_red8(p, stride) + dmx_red8(p + 8u * stride, stride);
}

// Zero-TGSM register-only GEMV (KC=8, 2 SGs = 16 cols/TG, 2 cols/lane, 128-bit uint4 STRIPE8 loads).
template <uint RP>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_dense_mx_g8(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint G = a.x >> 5u;
  const uint n8 = tile.x * 2u + sg;
  const uint t8 = tile.z * (a.y >> 3u) + n8;
  const uint p = lane >> 3u;
  const uint c = lane & 7u;
  const ulong xs4 = ulong(a.x >> 3u);
  const device uint4* xp[RP];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) xp[r] = X + ulong(tile.z * a.z + min(r, a.z - 1u)) * xs4;
  float acc0[RP], acc1[RP];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) acc0[r] = 0.0f, acc1[r] = 0.0f;
  if (c < G) {
    const ulong base_w = ulong(t8) * ulong(G) * 8ul + ulong(2u * p);
    uint4 q0 = W[base_w + ulong(c) * 8ul];
    uint4 q1 = W[base_w + ulong(c) * 8ul + 1ul];
    uchar2 sc = *(const device uchar2*)(S + base_w + ulong(c) * 8ul);
    for (uint g = c; g < G; g += 8u) {
      const uint gn = g + 8u;
      uint4 q0n = q0, q1n = q1;
      uchar2 scn = sc;
      if (gn < G) {
        const ulong wn = base_w + ulong(gn) * 8ul;
        q0n = W[wn];
        q1n = W[wn + 1ul];
        scn = *(const device uchar2*)(S + wn);
      }
      float p0[RP], p1[RP];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0u; r < RP; ++r) p0[r] = 0.0f, p1[r] = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0u; u < 4u; ++u) {
        half2 a0, b0, c0, d0, a1, b1, c1, d1;
        dmx_fp4_planes4(q0[u], a0, b0, c0, d0);
        dmx_fp4_planes4(q1[u], a1, b1, c1, d1);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) {
          const uint4 xv = xp[r][4u * g + u];
          const float2 x01 = float2(as_type<bfloat2>(xv.x));
          const float2 x23 = float2(as_type<bfloat2>(xv.y));
          const float2 x45 = float2(as_type<bfloat2>(xv.z));
          const float2 x67 = float2(as_type<bfloat2>(xv.w));
          p0[r] = dmx_dot8_planes(a0, b0, c0, d0, x01, x23, x45, x67, p0[r]);
          p1[r] = dmx_dot8_planes(a1, b1, c1, d1, x01, x23, x45, x67, p1[r]);
        }
      }
      if (sc.x <= 240u && sc.y <= 240u) {
        const float sx = as_type<float>((uint(sc.x) + 14u) << 23u);
        const float sy = as_type<float>((uint(sc.y) + 14u) << 23u);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) {
          acc0[r] = fma(p0[r], sx, acc0[r]);
          acc1[r] = fma(p1[r], sy, acc1[r]);
        }
      } else {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) {
          acc0[r] = dmx_scaled_fma(p0[r], sc.x, acc0[r]);
          acc1[r] = dmx_scaled_fma(p1[r], sc.y, acc1[r]);
        }
      }
      q0 = q0n;
      q1 = q1n;
      sc = scn;
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) {
    const float v0 = dmx_sum8(acc0[r]);
    const float v1 = dmx_sum8(acc1[r]);
    if (c == 0u && r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(n8 * 4u + p)] = bfloat2(float2(v0, v1));
  }
}

// Zero-TGSM register-only GEMV (KC=16, 4 SGs = 8 cols/TG, 1 col/lane) saturating small-N wkv/wq_a.
template <uint RP>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dense_mx_g16(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint G = a.x >> 5u;
  const uint n8 = tile.x;
  const uint t8 = tile.z * (a.y >> 3u) + n8;
  const uint sub = sg * 2u + (lane >> 4u);
  const uint c = lane & 15u;
  const ulong xs4 = ulong(a.x >> 3u);
  const device uint4* xp[RP];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) xp[r] = X + ulong(tile.z * a.z + min(r, a.z - 1u)) * xs4;
  float acc[RP];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;
  if (c < G) {
    const ulong base_w = ulong(t8) * ulong(G) * 8ul + ulong(sub);
    uint4 q = W[base_w + ulong(c) * 8ul];
    uchar sc = S[base_w + ulong(c) * 8ul];
    for (uint g = c; g < G; g += 16u) {
      const uint gn = g + 16u;
      uint4 qn = q;
      uchar scn = sc;
      if (gn < G) {
        const ulong wn = base_w + ulong(gn) * 8ul;
        qn = W[wn];
        scn = S[wn];
      }
      float pv[RP];
      _Pragma("clang loop unroll(full)")
      for (uint r = 0u; r < RP; ++r) pv[r] = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint u = 0u; u < 4u; ++u) {
        half2 h04, h15, h26, h37;
        dmx_fp4_planes4(q[u], h04, h15, h26, h37);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) {
          const uint4 xv = xp[r][4u * g + u];
          const float2 x01 = float2(as_type<bfloat2>(xv.x));
          const float2 x23 = float2(as_type<bfloat2>(xv.y));
          const float2 x45 = float2(as_type<bfloat2>(xv.z));
          const float2 x67 = float2(as_type<bfloat2>(xv.w));
          pv[r] = dmx_dot8_planes(h04, h15, h26, h37, x01, x23, x45, x67, pv[r]);
        }
      }
      if (sc <= 240u) {
        const float sf = as_type<float>((uint(sc) + 14u) << 23u);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) acc[r] = fma(pv[r], sf, acc[r]);
      } else {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RP; ++r) acc[r] = dmx_scaled_fma(pv[r], sc, acc[r]);
      }
      q = qn;
      sc = scn;
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0u; r < RP; ++r) {
    const float v = dmx_sum16(acc[r]);
    const float v_hi = simd_shuffle(v, 16u);
    if (lane == 0u && r < a.z) Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(n8 * 4u + sg)] = bfloat2(float2(v, v_hi));
  }
}

// Bit-equal MMA (KC=16, 16 SGs = 512T, NT=8 cols/TG, 9 KiB bank-free TGSM) matching g16 bit-for-bit.
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dense_mx_m16_c8(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD = 36u;
  alignas(16) threadgroup bfloat wt[16][8u * LD];
  const uint G = a.x >> 5u;
  const uint t8 = tile.z * (a.y >> 3u) + tile.x;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
  const uint fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const uint w_col = lane >> 2u;
  const uint w_s = lane & 3u;
  const device uint* Wu = (const device uint*)W;
  const device bfloat* xr[RT];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) acc[rt][0] = 0.0f, acc[rt][1] = 0.0f;
  if (sg < G) {
    const ulong g_base = ulong(t8) * ulong(G);
    uint word = Wu[(g_base + sg) * 32ul + lane];
    uchar sc_b = (lane < 8u) ? S[(g_base + sg) * 8ul + lane] : 127u;
    for (uint g = sg; g < G; g += 16u) {
      dmx_stage8(wt[sg] + w_col * LD + w_s * 8u, word);
      const uint gn = g + 16u;
      uint word_n = word;
      uchar sc_bn = sc_b;
      if (gn < G) {
        word_n = Wu[(g_base + gn) * 32ul + lane];
        sc_bn = (lane < 8u) ? S[(g_base + gn) * 8ul + lane] : 127u;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<float, 8, 8> p[RT];
      _Pragma("clang loop unroll(full)")
      for (uint rt = 0u; rt < RT; ++rt) p[rt] = simdgroup_matrix<float, 8, 8>(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<bfloat, 8, 8> wb;
        simdgroup_load(wb, wt[sg] + s * 8u, LD, ulong2(0, 0), true);
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0u; rt < RT; ++rt) {
          const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + s * 8u));
          simdgroup_matrix<bfloat, 8, 8> xa;
          xa.thread_elements()[0] = x2.x;
          xa.thread_elements()[1] = x2.y;
          simdgroup_multiply_accumulate(p[rt], xa, wb, p[rt]);
        }
      }
      const uchar s0 = uchar(simd_shuffle(uint(sc_b), fn));
      const uchar s1 = uchar(simd_shuffle(uint(sc_b), fn + 1u));
      if (simd_all(sc_b <= 240u)) {
        const float f0 = as_type<float>((uint(s0) + 14u) << 23u);
        const float f1 = as_type<float>((uint(s1) + 14u) << 23u);
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0u; rt < RT; ++rt) {
          acc[rt][0] = fma(p[rt].thread_elements()[0], f0, acc[rt][0]);
          acc[rt][1] = fma(p[rt].thread_elements()[1], f1, acc[rt][1]);
        }
      } else {
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0u; rt < RT; ++rt) {
          acc[rt][0] = dmx_scaled_fma(p[rt].thread_elements()[0], s0, acc[rt][0]);
          acc[rt][1] = dmx_scaled_fma(p[rt].thread_elements()[1], s1, acc[rt][1]);
        }
      }
      if (gn < G) simdgroup_barrier(mem_flags::mem_threadgroup);
      word = word_n;
      sc_b = sc_bn;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)&wt[0][0];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) {
    const uint r = rt * 8u + fm;
    red[(sg * (RT * 8u) + r) * 8u + fn] = acc[rt][0];
    red[(sg * (RT * 8u) + r) * 8u + fn + 1u] = acc[rt][1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < RT * 32u) {
    const uint r = tid >> 2u;
    const uint c2 = tid & 3u;
    if (r < a.z) {
      const float2 res = dmx_red16((const threadgroup float2*)red + r * 4u + c2, RT * 32u);
      Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 4u + c2)] = bfloat2(res);
    }
  }
}

// Bit-equal MMA (KC=8, 8 SGs = 256T, NT=16 cols/TG, 9 KiB bank-free TGSM) matching g8 bit-for-bit.
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dense_mx_m8_c16(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD = 36u;
  alignas(16) threadgroup bfloat wt[8][16u * LD];
  const uint G = a.x >> 5u;
  const uint t8_0 = tile.z * (a.y >> 3u) + tile.x * 2u;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
  const uint fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const uint wt_t = lane >> 4u;
  const uint wt_col = (lane >> 1u) & 7u;
  const uint wt_hk = lane & 1u;
  const device uint2* W2 = (const device uint2*)W;
  const device bfloat* xr[RT];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][2][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt)
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 2u; ++j) acc[rt][j][0] = 0.0f, acc[rt][j][1] = 0.0f;
  if (sg < G) {
    const ulong w_base = ulong(t8_0 + wt_t) * ulong(G);
    const ulong s_base = ulong(t8_0 + (lane >> 3u)) * ulong(G);
    uint2 q = W2[(w_base + sg) * 16ul + (lane & 15u)];
    uchar sc_b = (lane < 16u) ? S[(s_base + sg) * 8ul + (lane & 7u)] : 127u;
    for (uint g = sg; g < G; g += 8u) {
      threadgroup bfloat* dst = wt[sg] + (wt_t * 8u + wt_col) * LD + wt_hk * 16u;
      dmx_stage8(dst, q.x);
      dmx_stage8(dst + 8u, q.y);
      const uint gn = g + 8u;
      uint2 qn = q;
      uchar sc_bn = sc_b;
      if (gn < G) {
        qn = W2[(w_base + gn) * 16ul + (lane & 15u)];
        sc_bn = (lane < 16u) ? S[(s_base + gn) * 8ul + (lane & 7u)] : 127u;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_matrix<float, 8, 8> p[RT][2];
      _Pragma("clang loop unroll(full)")
      for (uint rt = 0u; rt < RT; ++rt)
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 2u; ++j) p[rt][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint s = 0u; s < 4u; ++s) {
        simdgroup_matrix<bfloat, 8, 8> wb0, wb1;
        simdgroup_load(wb0, wt[sg] + s * 8u, LD, ulong2(0, 0), true);
        simdgroup_load(wb1, wt[sg] + 8u * LD + s * 8u, LD, ulong2(0, 0), true);
        _Pragma("clang loop unroll(full)")
        for (uint rt = 0u; rt < RT; ++rt) {
          const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + s * 8u));
          simdgroup_matrix<bfloat, 8, 8> xa;
          xa.thread_elements()[0] = x2.x;
          xa.thread_elements()[1] = x2.y;
          simdgroup_multiply_accumulate(p[rt][0], xa, wb0, p[rt][0]);
          simdgroup_multiply_accumulate(p[rt][1], xa, wb1, p[rt][1]);
        }
      }
      const bool fast = simd_all(sc_b <= 240u);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0u; j < 2u; ++j) {
        const uchar s0 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn));
        const uchar s1 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn + 1u));
        if (fast) {
          const float f0 = as_type<float>((uint(s0) + 14u) << 23u);
          const float f1 = as_type<float>((uint(s1) + 14u) << 23u);
          _Pragma("clang loop unroll(full)")
          for (uint rt = 0u; rt < RT; ++rt) {
            acc[rt][j][0] = fma(p[rt][j].thread_elements()[0], f0, acc[rt][j][0]);
            acc[rt][j][1] = fma(p[rt][j].thread_elements()[1], f1, acc[rt][j][1]);
          }
        } else {
          _Pragma("clang loop unroll(full)")
          for (uint rt = 0u; rt < RT; ++rt) {
            acc[rt][j][0] = dmx_scaled_fma(p[rt][j].thread_elements()[0], s0, acc[rt][j][0]);
            acc[rt][j][1] = dmx_scaled_fma(p[rt][j].thread_elements()[1], s1, acc[rt][j][1]);
          }
        }
      }
      if (gn < G) simdgroup_barrier(mem_flags::mem_threadgroup);
      q = qn;
      sc_b = sc_bn;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)&wt[0][0];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) {
    const uint r = rt * 8u + fm;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 2u; ++j) {
      red[(sg * (RT * 8u) + r) * 16u + 8u * j + fn] = acc[rt][j][0];
      red[(sg * (RT * 8u) + r) * 16u + 8u * j + fn + 1u] = acc[rt][j][1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < RT * 64u) {
    const uint r = tid >> 3u;
    const uint c2 = tid & 7u;
    if (r < a.z) {
      const float2 res = dmx_red8((const threadgroup float2*)red + r * 8u + c2, RT * 64u);
      Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 8u + c2)] = bfloat2(res);
    }
  }
}

// Bit-equal MMA (KC=8, 8 SGs = 256T, NT=32 cols/TG, 10 KiB bank-free TGSM, uint4 W) for wide-N wo_a/wq_b.
template <uint RT>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dense_mx_m8_c32(
    const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD = 20u;
  alignas(16) threadgroup uint sm[2560];
  threadgroup bfloat* wt_sg = ((threadgroup bfloat*)sm) + sg * (32u * LD);
  const uint G = a.x >> 5u;
  const uint t8_0 = tile.z * (a.y >> 3u) + tile.x * 4u;
  const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
  const uint fn = ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
  const uint wt_t = lane >> 3u;
  const uint wt_sub = lane & 7u;
  const device bfloat* xr[RT];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) xr[rt] = X + ulong(tile.z * a.z + min(rt * 8u + fm, a.z - 1u)) * ulong(a.x) + fn;
  float acc[RT][4][2];
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt)
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) acc[rt][j][0] = 0.0f, acc[rt][j][1] = 0.0f;
  if (sg < G) {
    const ulong base_w = ulong(t8_0 + wt_t) * ulong(G) * 8ul + ulong(wt_sub);
    uint4 q = W[base_w + ulong(sg) * 8ul];
    uchar sc_b = S[base_w + ulong(sg) * 8ul];
    for (uint g = sg; g < G; g += 8u) {
      const uint gn = g + 8u;
      uint4 qn = q;
      uchar sc_bn = sc_b;
      if (gn < G) {
        const ulong wn = base_w + ulong(gn) * 8ul;
        qn = W[wn];
        sc_bn = S[wn];
      }
      simdgroup_matrix<float, 8, 8> p[RT][4];
      _Pragma("clang loop unroll(full)")
      for (uint rt = 0u; rt < RT; ++rt)
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) p[rt][j] = simdgroup_matrix<float, 8, 8>(0.0f);
      _Pragma("clang loop unroll(full)")
      for (uint h = 0u; h < 2u; ++h) {
        dmx_stage8(wt_sg + lane * LD, q[2u * h]);
        dmx_stage8(wt_sg + lane * LD + 8u, q[2u * h + 1u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 2u; ++s) {
          simdgroup_matrix<bfloat, 8, 8> wb[4];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0u; j < 4u; ++j) simdgroup_load(wb[j], wt_sg + 8u * j * LD + s * 8u, LD, ulong2(0, 0), true);
          _Pragma("clang loop unroll(full)")
          for (uint rt = 0u; rt < RT; ++rt) {
            const bfloat2 x2 = *(const device bfloat2*)(xr[rt] + ulong(g * 32u + (2u * h + s) * 8u));
            simdgroup_matrix<bfloat, 8, 8> xa;
            xa.thread_elements()[0] = x2.x;
            xa.thread_elements()[1] = x2.y;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(p[rt][j], xa, wb[j], p[rt][j]);
          }
        }
        if (h == 0u || gn < G) simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      const bool fast = simd_all(sc_b <= 240u);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0u; j < 4u; ++j) {
        const uchar s0 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn));
        const uchar s1 = uchar(simd_shuffle(uint(sc_b), 8u * j + fn + 1u));
        if (fast) {
          const float f0 = as_type<float>((uint(s0) + 14u) << 23u);
          const float f1 = as_type<float>((uint(s1) + 14u) << 23u);
          _Pragma("clang loop unroll(full)")
          for (uint rt = 0u; rt < RT; ++rt) {
            acc[rt][j][0] = fma(p[rt][j].thread_elements()[0], f0, acc[rt][j][0]);
            acc[rt][j][1] = fma(p[rt][j].thread_elements()[1], f1, acc[rt][j][1]);
          }
        } else {
          _Pragma("clang loop unroll(full)")
          for (uint rt = 0u; rt < RT; ++rt) {
            acc[rt][j][0] = dmx_scaled_fma(p[rt][j].thread_elements()[0], s0, acc[rt][j][0]);
            acc[rt][j][1] = dmx_scaled_fma(p[rt][j].thread_elements()[1], s1, acc[rt][j][1]);
          }
        }
      }
      q = qn;
      sc_b = sc_bn;
    }
  }
  threadgroup float* red = (threadgroup float*)sm;
  _Pragma("clang loop unroll(full)")
  for (uint rt = 0u; rt < RT; ++rt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) {
      red[(sg * 8u + fm) * 32u + 8u * j + fn] = acc[rt][j][0];
      red[(sg * 8u + fm) * 32u + 8u * j + fn + 1u] = acc[rt][j][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const uint lr = tid >> 4u;
      const uint c2 = tid & 15u;
      const uint r = rt * 8u + lr;
      if (r < a.z) {
        const float2 res = dmx_red8((const threadgroup float2*)red + lr * 16u + c2, 128u);
        Y[ulong(tile.z * a.z + r) * ulong(a.y >> 1u) + ulong(tile.x * 16u + c2)] = bfloat2(res);
      }
    }
  }
}

#define DMX_G8(RP) template [[host_name("tf_dsv41_dense_mx_g8_r" #RP)]] [[kernel]] decltype(tf_dsv41_dense_mx_g8<RP>) tf_dsv41_dense_mx_g8<RP>;
#define DMX_G16(RP) template [[host_name("tf_dsv41_dense_mx_g16_r" #RP)]] [[kernel]] decltype(tf_dsv41_dense_mx_g16<RP>) tf_dsv41_dense_mx_g16<RP>;
DMX_G8(1)
DMX_G8(2)
DMX_G8(3)
DMX_G8(4)
DMX_G16(1)
DMX_G16(2)
DMX_G16(3)
DMX_G16(4)
template [[host_name("tf_dsv41_dense_mx_m16_c8_r8")]] [[kernel]] decltype(tf_dsv41_dense_mx_m16_c8<1>) tf_dsv41_dense_mx_m16_c8<1>;
template [[host_name("tf_dsv41_dense_mx_m16_c8_r16")]] [[kernel]] decltype(tf_dsv41_dense_mx_m16_c8<2>) tf_dsv41_dense_mx_m16_c8<2>;
template [[host_name("tf_dsv41_dense_mx_m8_c16_r8")]] [[kernel]] decltype(tf_dsv41_dense_mx_m8_c16<1>) tf_dsv41_dense_mx_m8_c16<1>;
template [[host_name("tf_dsv41_dense_mx_m8_c16_r16")]] [[kernel]] decltype(tf_dsv41_dense_mx_m8_c16<2>) tf_dsv41_dense_mx_m8_c16<2>;
template [[host_name("tf_dsv41_dense_mx_m8_c32_r8")]] [[kernel]] decltype(tf_dsv41_dense_mx_m8_c32<1>) tf_dsv41_dense_mx_m8_c32<1>;
template [[host_name("tf_dsv41_dense_mx_m8_c32_r16")]] [[kernel]] decltype(tf_dsv41_dense_mx_m8_c32<2>) tf_dsv41_dense_mx_m8_c32<2>;
