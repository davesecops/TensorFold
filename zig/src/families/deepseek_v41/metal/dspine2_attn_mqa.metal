// DeepSeek-V4.1 DSpine2-b8 Shared-KV Online Flash-MQA (BF16 and Packed NVFP4 L20 Global-768 Split-K + Merge).
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#define TF_DS2_D 512u
#define TF_DS2_NEG (-1e30f)
#define TF_DS2_PART_STRIDE 516u

inline float tf_ds2_mqa_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

inline int tf_ds2_mqa_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_ds2_mqa_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}

inline float tf_ds2_mqa_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

struct TfDs2AttnAsk {
  uint own_base;
  uint win_first_mod;
  uint win_count;
  uint start_pos;
  uint glob_pool_row0;
  uint glob_count;
  uint anchor_pos;
  uint pad;
};

struct TfDs2AttnArgs {
  uint asks;
  uint n;
  uint heads;
  uint window;
  uint sparse_topk;
  uint causal_block;
  float scale;
  uint o_groups;
};

struct TfDs2AttnSplitArgs {
  uint asks;
  uint n;
  uint heads;
  uint window;
  uint sparse_topk;
  uint causal_block;
  float scale;
  uint o_groups;
  uint splits;
  uint pad;
};

struct TfDs2Key {
  uint4 a, b;
};

struct TfDs2Acc {
  float m;
  float l;
  float acc[16];
};

inline float tf_ds2_lo(uint w) { return float(as_type<bfloat2>(w).x); }
inline float tf_ds2_hi(uint w) { return float(as_type<bfloat2>(w).y); }

inline void tf_ds2_x16(TfDs2Key k, thread float* x) {
  for (uint j = 0; j < 4u; ++j) {
    x[2u * j] = tf_ds2_lo(k.a[j]);
    x[2u * j + 1u] = tf_ds2_hi(k.a[j]);
    x[8u + 2u * j] = tf_ds2_lo(k.b[j]);
    x[8u + 2u * j + 1u] = tf_ds2_hi(k.b[j]);
  }
}

inline float tf_ds2_dot(thread const float* q, TfDs2Key k) {
  float x[16];
  tf_ds2_x16(k, x);
  float v = 0.0f;
  for (uint i = 0; i < 16u; ++i) v = fma(q[i], x[i], v);
  return v;
}

inline float tf_ds2_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0u;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, 1);
  for (uint m = 2u; m < 32u; m <<= 1) w += simd_shuffle_xor(w, m);
  return w;
}

inline void tf_ds2_update(thread TfDs2Acc& s, float sc, thread const float* x) {
  float m = s.m;
  if (sc > m) {
    const float a = precise::exp(m - sc);
    s.l = s.l * a;
    for (uint i = 0; i < 16u; ++i) s.acc[i] = s.acc[i] * a;
    s.m = sc;
    m = sc;
  }
  const float p = precise::exp(sc - m);
  s.l = s.l + p;
  for (uint i = 0; i < 16u; ++i) s.acc[i] = fma(p, x[i], s.acc[i]);
}

inline void tf_ds2_batch(thread TfDs2Acc& s, thread const float* q, thread const TfDs2Key* k, uint valid, float scale,
                         uint lane) {
  if (valid == 0u) return;
  const float w = tf_ds2_reduce2(tf_ds2_dot(q, k[0]), tf_ds2_dot(q, k[1]), lane) * scale;
  const bool mine = ((valid >> (lane & 1u)) & 1u) != 0u;
  if (!simd_any(mine && (w > s.m))) {
    const float p = precise::exp(w - s.m);
    for (uint u = 0; u < 2u; ++u) {
      if ((valid >> u) & 1u) {
        float x[16];
        tf_ds2_x16(k[u], x);
        const float pu = simd_broadcast(p, u);
        s.l = s.l + pu;
        for (uint i = 0; i < 16u; ++i) s.acc[i] = fma(pu, x[i], s.acc[i]);
      }
    }
    return;
  }
  for (uint u = 0; u < 2u; ++u) {
    if ((valid >> u) & 1u) {
      float x[16];
      tf_ds2_x16(k[u], x);
      tf_ds2_update(s, simd_broadcast(w, u), x);
    }
  }
}

inline void tf_ds2_store_out(thread float* x, const device float* CS, device bfloat* O, uint start_pos, uint sg,
                             uint row, uint h, uint asks, uint n, uint heads, uint o_groups, uint lane) {
  if (lane >= 28u) {
    const device float* cs = CS + ulong(start_pos + sg) * 64u;
    for (uint i = 0; i < 16u; i += 2u) {
      const uint pr = 8u * (lane - 28u) + i / 2u;
      const float c = cs[pr], sn = cs[32u + pr];
      const float ne = fma(x[i], c, x[i + 1u] * sn);
      const float no = fma(x[i + 1u], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1u] = no;
    }
  }
  if (o_groups == 0u) {
    device bfloat* out = O + (ulong(row) * heads + h) * TF_DS2_D;
    for (uint i = 0; i < 16u; ++i) out[16u * lane + i] = bfloat(x[i]);
    return;
  }
  float v[16];
  float amax = 0.0f;
  uint bad = 0u;
  for (uint i = 0; i < 16u; ++i) {
    v[i] = float(bfloat(x[i]));
    if (!isfinite(v[i])) bad = 1u;
    amax = max(amax, fabs(v[i]));
  }
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  bad |= simd_shuffle_xor(bad, ushort(1));
  const int ex = tf_ds2_mqa_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv_s = tf_ds2_mqa_pow2(-ex);
  const float sc = tf_ds2_mqa_pow2(ex);
  const uint hpg = heads / o_groups;
  const uint gi = h / hpg;
  const uint hi = h % hpg;
  const ulong total_rows = ulong(asks) * n;
  const ulong kg = ulong(hpg) * TF_DS2_D;
  device bfloat* out = O + (ulong(gi) * total_rows + row) * kg + ulong(hi) * TF_DS2_D;
  for (uint i = 0; i < 16u; ++i) {
    const float qv = tf_ds2_mqa_e4m3v(tf_ds2_mqa_e4m3(min(fabs(v[i]) * inv_s, 448.0f))) * sc;
    out[16u * lane + i] = bfloat(bad != 0u ? NAN : (signbit(v[i]) ? -qv : qv));
  }
}

// DSpine2 Shared-KV Online Flash-MQA over [Win_128 | Global_768 (L20) | Causal_Block_8 | Sink_1] + inverse YaRN RoPE.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dspine2_attn_bf16(
    const device uint4* Q [[buffer(0)]],
    const device uint4* OWN_RING [[buffer(1)]],
    const device uint4* GLOB_POOL [[buffer(2)]],
    const device int* GLOB_SLOTS [[buffer(3)]],
    const device uint4* BLOCK_KV [[buffer(4)]],
    const device TfDs2AttnAsk* ASKS [[buffer(5)]],
    const device float* SK [[buffer(6)]],
    const device float* CS [[buffer(7)]],
    device bfloat* O [[buffer(8)]],
    constant TfDs2AttnArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 kbuf[4][64];
  threadgroup uchar kval[4];
  const uint h = tg.x, j = tg.y;
  if (h >= a.heads || j >= a.asks || sg >= a.n) return;

  const TfDs2AttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const uint nthreads = 32u * a.n;

  float q[16];
  const ulong qat = (ulong(row) * a.heads + h) * (TF_DS2_D / 8u) + 2u * lane;
  tf_ds2_x16(TfDs2Key{Q[qat], Q[qat + 1u]}, q);

  TfDs2Acc s;
  s.m = TF_DS2_NEG;
  s.l = 0.0f;
  for (uint i = 0; i < 16u; ++i) s.acc[i] = 0.0f;

  for (uint k0 = 0; k0 < ask.win_count; k0 += 4u) {
    const uint kn = min(4u, ask.win_count - k0);
    for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
      const uint u = idx >> 6, w = idx & 63u;
      const uint krow = ask.own_base + ((ask.win_first_mod + k0 + u) % a.window);
      kbuf[u][w] = OWN_RING[ulong(krow) * 64u + w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < kn; u += 2u) {
      TfDs2Key kk[2];
      kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
      const bool has1 = (u + 1u) < kn;
      kk[1] = has1 ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
      tf_ds2_batch(s, q, kk, has1 ? 3u : 1u, a.scale, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ask.anchor_pos > 0u && ask.glob_count > 0u) {
    const device int* gslots = GLOB_SLOTS + ulong(j) * a.sparse_topk;
    for (uint k0 = 0; k0 < ask.glob_count; k0 += 4u) {
      const uint kn = min(4u, ask.glob_count - k0);
      if (tid < 4u) kval[tid] = (tid < kn && gslots[k0 + tid] >= 0) ? 1u : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
        const uint u = idx >> 6, w = idx & 63u;
        const int gslot = gslots[k0 + u];
        kbuf[u][w] = (gslot >= 0) ? GLOB_POOL[ulong(ask.glob_pool_row0 + uint(gslot)) * 64u + w] : uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0; u < kn; u += 2u) {
        const uint v0 = kval[u] != 0u ? 1u : 0u;
        const uint v1 = ((u + 1u) < kn && kval[u + 1u] != 0u) ? 2u : 0u;
        const uint mask = v0 | v1;
        if (mask != 0u) {
          TfDs2Key kk[2];
          kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
          kk[1] = ((u + 1u) < kn) ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
          tf_ds2_batch(s, q, kk, mask, a.scale, lane);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (uint k0 = 0; k0 < a.n; k0 += 4u) {
    const uint kn = min(4u, a.n - k0);
    for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
      const uint u = idx >> 6, w = idx & 63u;
      kbuf[u][w] = BLOCK_KV[ulong(j * a.n + k0 + u) * 64u + w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < kn; u += 2u) {
      const uint kt0 = k0 + u;
      const uint kt1 = k0 + u + 1u;
      const uint v0 = (a.causal_block == 0u || kt0 <= sg) ? 1u : 0u;
      const uint v1 = ((u + 1u) < kn && (a.causal_block == 0u || kt1 <= sg)) ? 2u : 0u;
      const uint mask = v0 | v1;
      if (mask != 0u) {
        TfDs2Key kk[2];
        kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
        kk[1] = ((u + 1u) < kn) ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
        tf_ds2_batch(s, q, kk, mask, a.scale, lane);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = precise::exp(s.m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l, af, e);
  float x[16];
  for (uint i = 0; i < 16u; ++i) x[i] = (s.acc[i] * af) / den;
  tf_ds2_store_out(x, CS, O, ask.start_pos, sg, row, h, a.asks, a.n, a.heads, a.o_groups, lane);
}

constant constexpr float kTfDs2Fp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__attribute__((always_inline)) inline float tf_ds2_nvfp4_scale(uint c) {
  const uint u = c & 0x7Fu;
  if (u == 0x7Fu) return NAN;
  const uint e = (u >> 3u) & 15u;
  const uint m = u & 7u;
  return (e == 0u) ? (float(m) * 0x1p-9f) : as_type<float>(((e + 120u) << 23u) | (m << 20u));
}

template <bool UseFp4>
inline void tf_ds2_attn_part_impl(
    const device uint4* Q,
    const device uint4* OWN_RING,
    const device uint4* GLOB_POOL,
    const device uchar* GLOB_FP4,
    const device int* GLOB_SLOTS,
    const device uint4* BLOCK_KV,
    const device TfDs2AttnAsk* ASKS,
    device float* PARTS,
    constant TfDs2AttnSplitArgs& a,
    threadgroup uint4 (*kbuf)[64],
    threadgroup uchar* kval,
    uint3 tg,
    uint tid,
    uint sg,
    uint lane) {
  const uint h = tg.x, sp = tg.y, j = tg.z;
  if (h >= a.heads || sp >= a.splits || j >= a.asks || sg >= a.n) return;

  const TfDs2AttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const uint nthreads = 32u * a.n;
  const float fp4_lut = kTfDs2Fp4Lut[lane & 15u];

  float q[16];
  const ulong qat = (ulong(row) * a.heads + h) * (TF_DS2_D / 8u) + 2u * lane;
  tf_ds2_x16(TfDs2Key{Q[qat], Q[qat + 1u]}, q);

  TfDs2Acc s;
  s.m = TF_DS2_NEG;
  s.l = 0.0f;
  for (uint i = 0; i < 16u; ++i) s.acc[i] = 0.0f;

  const uint win_per = (ask.win_count + a.splits - 1u) / a.splits;
  const uint w0 = sp * win_per;
  const uint w1 = min(ask.win_count, w0 + win_per);
  for (uint k0 = w0; k0 < w1; k0 += 4u) {
    const uint kn = min(4u, w1 - k0);
    for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
      const uint u = idx >> 6, w = idx & 63u;
      const uint krow = ask.own_base + ((ask.win_first_mod + k0 + u) % a.window);
      kbuf[u][w] = OWN_RING[ulong(krow) * 64u + w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0; u < kn; u += 2u) {
      TfDs2Key kk[2];
      kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
      const bool has1 = (u + 1u) < kn;
      kk[1] = has1 ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
      tf_ds2_batch(s, q, kk, has1 ? 3u : 1u, a.scale, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ask.anchor_pos > 0u && ask.glob_count > 0u) {
    const device int* gslots = GLOB_SLOTS + ulong(j) * a.sparse_topk;
    const uint glob_per = (ask.glob_count + a.splits - 1u) / a.splits;
    const uint g0 = sp * glob_per;
    const uint g1 = min(ask.glob_count, g0 + glob_per);
    for (uint k0 = g0; k0 < g1; k0 += 4u) {
      const uint kn = min(4u, g1 - k0);
      if (tid < 4u) kval[tid] = (tid < kn && gslots[k0 + tid] >= 0) ? 1u : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool any_valid = (kval[0] | kval[1] | kval[2] | kval[3]) != 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!any_valid) continue;
      if (UseFp4) {
        for (uint u = sg; u < kn; u += a.n) {
          const int gslot = gslots[k0 + u];
          threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(kbuf[u]) + lane * 4u;
          if (gslot >= 0) {
            const device uchar* kp = GLOB_FP4 + ulong(ask.glob_pool_row0 + uint(gslot)) * 288ul;
            const float sc = tf_ds2_nvfp4_scale(kp[256u + lane]);
            const uint2 w = *reinterpret_cast<const device uint2*>(kp + lane * 8u);
            const float4 lo0 = float4(simd_shuffle(fp4_lut, w.x & 0xFu), simd_shuffle(fp4_lut, (w.x >> 4u) & 0xFu),
                                      simd_shuffle(fp4_lut, (w.x >> 8u) & 0xFu), simd_shuffle(fp4_lut, (w.x >> 12u) & 0xFu));
            const float4 hi0 = float4(simd_shuffle(fp4_lut, (w.x >> 16u) & 0xFu), simd_shuffle(fp4_lut, (w.x >> 20u) & 0xFu),
                                      simd_shuffle(fp4_lut, (w.x >> 24u) & 0xFu), simd_shuffle(fp4_lut, (w.x >> 28u) & 0xFu));
            const float4 lo1 = float4(simd_shuffle(fp4_lut, w.y & 0xFu), simd_shuffle(fp4_lut, (w.y >> 4u) & 0xFu),
                                      simd_shuffle(fp4_lut, (w.y >> 8u) & 0xFu), simd_shuffle(fp4_lut, (w.y >> 12u) & 0xFu));
            const float4 hi1 = float4(simd_shuffle(fp4_lut, (w.y >> 16u) & 0xFu), simd_shuffle(fp4_lut, (w.y >> 20u) & 0xFu),
                                      simd_shuffle(fp4_lut, (w.y >> 24u) & 0xFu), simd_shuffle(fp4_lut, (w.y >> 28u) & 0xFu));
            dst4[0] = bfloat4(lo0 * sc);
            dst4[1] = bfloat4(hi0 * sc);
            dst4[2] = bfloat4(lo1 * sc);
            dst4[3] = bfloat4(hi1 * sc);
          } else {
            const bfloat4 z = bfloat4(bfloat(0.0f));
            dst4[0] = z;
            dst4[1] = z;
            dst4[2] = z;
            dst4[3] = z;
          }
        }
      } else {
        for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
          const uint u = idx >> 6, w = idx & 63u;
          const int gslot = gslots[k0 + u];
          kbuf[u][w] = (gslot >= 0) ? GLOB_POOL[ulong(ask.glob_pool_row0 + uint(gslot)) * 64u + w] : uint4(0u);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0; u < kn; u += 2u) {
        const uint v0 = kval[u] != 0u ? 1u : 0u;
        const uint v1 = ((u + 1u) < kn && kval[u + 1u] != 0u) ? 2u : 0u;
        const uint mask = v0 | v1;
        if (mask != 0u) {
          TfDs2Key kk[2];
          kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
          kk[1] = ((u + 1u) < kn) ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
          tf_ds2_batch(s, q, kk, mask, a.scale, lane);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sp == 0u) {
    for (uint k0 = 0; k0 < a.n; k0 += 4u) {
      const uint kn = min(4u, a.n - k0);
      for (uint idx = tid; idx < kn * 64u; idx += nthreads) {
        const uint u = idx >> 6, w = idx & 63u;
        kbuf[u][w] = BLOCK_KV[ulong(j * a.n + k0 + u) * 64u + w];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0; u < kn; u += 2u) {
        const uint kt0 = k0 + u;
        const uint kt1 = k0 + u + 1u;
        const uint v0 = (a.causal_block == 0u || kt0 <= sg) ? 1u : 0u;
        const uint v1 = ((u + 1u) < kn && (a.causal_block == 0u || kt1 <= sg)) ? 2u : 0u;
        const uint mask = v0 | v1;
        if (mask != 0u) {
          TfDs2Key kk[2];
          kk[0] = TfDs2Key{kbuf[u][2u * lane], kbuf[u][2u * lane + 1u]};
          kk[1] = ((u + 1u) < kn) ? TfDs2Key{kbuf[u + 1u][2u * lane], kbuf[u + 1u][2u * lane + 1u]} : kk[0];
          tf_ds2_batch(s, q, kk, mask, a.scale, lane);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const ulong pidx = ((ulong(j) * a.heads + h) * a.n + sg) * a.splits + sp;
  device float* dst = PARTS + pidx * TF_DS2_PART_STRIDE;
  for (uint i = 0; i < 16u; ++i) dst[16u * lane + i] = s.acc[i];
  if (lane == 0u) {
    dst[512u] = s.m;
    dst[513u] = s.l;
  }
}

// Split-K Shared-KV Flash-MQA Part over BF16 Global-768: Grid = (heads, splits, asks), TG = (32 * n, 1, 1).
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dspine2_attn_part(
    const device uint4* Q [[buffer(0)]],
    const device uint4* OWN_RING [[buffer(1)]],
    const device uint4* GLOB_POOL [[buffer(2)]],
    const device int* GLOB_SLOTS [[buffer(3)]],
    const device uint4* BLOCK_KV [[buffer(4)]],
    const device TfDs2AttnAsk* ASKS [[buffer(5)]],
    device float* PARTS [[buffer(6)]],
    constant TfDs2AttnSplitArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 kbuf[4][64];
  threadgroup uchar kval[4];
  tf_ds2_attn_part_impl<false>(Q, OWN_RING, GLOB_POOL, nullptr, GLOB_SLOTS, BLOCK_KV, ASKS, PARTS, a, kbuf, kval, tg, tid, sg, lane);
}

// Packed NVFP4 (288 B/row) Global-768 variant of tf_dsv41_dspine2_attn_part (3.56x fewer L20 KV bytes, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dspine2_attn_part_fp4(
    const device uint4* Q [[buffer(0)]],
    const device uint4* OWN_RING [[buffer(1)]],
    const device uchar* GLOB_FP4 [[buffer(2)]],
    const device int* GLOB_SLOTS [[buffer(3)]],
    const device uint4* BLOCK_KV [[buffer(4)]],
    const device TfDs2AttnAsk* ASKS [[buffer(5)]],
    device float* PARTS [[buffer(6)]],
    constant TfDs2AttnSplitArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 kbuf[4][64];
  threadgroup uchar kval[4];
  tf_ds2_attn_part_impl<true>(Q, OWN_RING, nullptr, GLOB_FP4, GLOB_SLOTS, BLOCK_KV, ASKS, PARTS, a, kbuf, kval, tg, tid, sg, lane);
}

// Split-K Shared-KV Flash-MQA Merge + Sink + Inverse Compressed YaRN RoPE + optional fused o_groups act_quant.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_dspine2_attn_merge(
    const device float* PARTS [[buffer(0)]],
    const device TfDs2AttnAsk* ASKS [[buffer(1)]],
    const device float* SK [[buffer(2)]],
    const device float* CS [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    constant TfDs2AttnSplitArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, j = tg.y;
  if (h >= a.heads || j >= a.asks || sg >= a.n) return;
  const TfDs2AttnAsk ask = ASKS[j];
  const uint row = j * a.n + sg;
  const ulong base_p = ((ulong(j) * a.heads + h) * a.n + sg) * a.splits;

  float m_top = SK[h];
  for (uint sp = 0; sp < a.splits; ++sp) {
    const float mp = PARTS[(base_p + sp) * TF_DS2_PART_STRIDE + 512u];
    if (mp > m_top) m_top = mp;
  }

  float den = precise::exp(SK[h] - m_top);
  float x[16];
  for (uint i = 0; i < 16u; ++i) x[i] = 0.0f;

  for (uint sp = 0; sp < a.splits; ++sp) {
    const device float* p = PARTS + (base_p + sp) * TF_DS2_PART_STRIDE;
    const float lp = p[513u];
    if (lp == 0.0f) continue;
    const float mp = p[512u];
    const float af = precise::exp(mp - m_top);
    den = fma(lp, af, den);
    for (uint i = 0; i < 16u; ++i) x[i] = fma(p[16u * lane + i], af, x[i]);
  }
  const float inv_den = 1.0f / den;
  for (uint i = 0; i < 16u; ++i) x[i] = x[i] * inv_den;
  tf_ds2_store_out(x, CS, O, ask.start_pos, sg, row, h, a.asks, a.n, a.heads, a.o_groups, lane);
}
