// Production Metal 3.2/4.0 LaneQ-3.0 routed MoE: K-H128, GPU planner, Metal 9 Opt decode, MMA prefill.
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#define LQ3_INLINE __attribute__((always_inline))
#define LQ3_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint lq3_book[32] = {
  0x32c52d17u, 0xaf153689u, 0xb81f32a8u, 0x35a33804u, 0x3a1a3220u, 0xb8593981u, 0xadee3affu, 0xbb913558u,
  0x35cb3bc9u, 0x3a6739e9u, 0x3cd237d0u, 0xb7e63cf7u, 0x3d5d2628u, 0xbc063b67u, 0x2d483dabu, 0x39f83d47u,
  0xbdbd3838u, 0x3d693c32u, 0xbc2c3e41u, 0x3f513864u, 0xb5853f83u, 0xbfd53235u, 0x37a13faeu, 0xbea73c4du,
  0x3d153ed0u, 0x40503da4u, 0xbbec40dcu, 0xc10b3aadu, 0x2d4c4150u, 0xbfa33f66u, 0x4157363du, 0x3d124104u
};

struct Lq3Matrix {
  const device uint2* q_lo;
  const device uint* q_hi_sgn;
  const device float* row_scale;
  ulong pad0;
};
struct Lq3Expert { Lq3Matrix w1; Lq3Matrix w3; Lq3Matrix w2; };
struct Lq3Slot { uint expert_idx, num_hits, out_base, pad0; uint token_ids[8]; float weights[8]; };
struct Lq3MmaTile { uint expert_idx, out_base, num_hits, pad0; };
struct Lq3DispatchArgs { uint N, K, bucket_idx, pad0; float clamp_limit; uint apply_act_quant, pad1, pad2; };
struct Lq3KH128Args { uint rows, K, pad0, pad1; };
struct Lq3PlanArgs {
  uint rows, topk, experts, n_w13_blocks, n_w2_blocks, mma_min_hits, mma_bm;
  uint cap_slots_b0, cap_slots_b1, cap_slots_b2, cap_slots_b3, cap_mma_tiles;
};
struct Lq3MmaArgs { uint N, K, topk, pad0; float clamp_limit; uint apply_act_quant, pad1, pad2; };

static_assert(sizeof(Lq3Matrix) == 32u && sizeof(Lq3Expert) == 96u, "Lq3Expert ABI mismatch");
static_assert(sizeof(Lq3Slot) == 80u && sizeof(Lq3MmaTile) == 16u, "Lq3Slot/Tile ABI mismatch");
static_assert(sizeof(Lq3DispatchArgs) == 32u && sizeof(Lq3KH128Args) == 16u, "Lq3Args ABI mismatch");
static_assert(sizeof(Lq3PlanArgs) == 48u && sizeof(Lq3MmaArgs) == 32u, "Lq3Plan/MmaArgs ABI mismatch");

template <uint J>
LQ3_INLINE inline uint lq3_get5(uint w0, uint w1, uint z) {
  constexpr uint bit = J * 5u;
  if (bit < 28u) return (w0 >> (bit & 31u)) & 31u;
  if (bit < 32u) return ((w0 >> (bit & 31u)) | (w1 << ((32u - bit) & 31u))) & 31u;
  if (bit < 60u) return (w1 >> ((bit - 32u) & 31u)) & 31u;
  if (bit < 64u) return ((w1 >> ((bit - 32u) & 31u)) | (z << ((64u - bit) & 31u))) & 31u;
  return (z >> ((bit - 64u) & 31u)) & 31u;
}

template <uint J, typename Book>
LQ3_INLINE inline half2 lq3_pair(Book book, uint2 lo, uint hi) {
  const uint id = lq3_get5<J>(lo.x, lo.y, hi);
  const uint sign = (hi & (1u << (16u + J))) ? 0x80008000u : 0u;
  return as_type<half2>(book[id] ^ sign);
}

LQ3_INLINE inline float lq3_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }

LQ3_INLINE inline bfloat lq3_swiglu_bf16(float gate_f32, float up_f32, float route_w, float clamp_limit) {
  float g = float(bfloat(gate_f32));
  float u = float(bfloat(up_f32));
  if (clamp_limit > 0.0f && isfinite(clamp_limit)) {
    g = lq3_clip(g, -INFINITY, clamp_limit);
    u = lq3_clip(u, -clamp_limit, clamp_limit);
  }
  return bfloat((g / (1.0f + precise::exp(-g))) * u * route_w);
}

LQ3_INLINE inline int lq3_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

LQ3_INLINE inline float lq3_e4m3_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

LQ3_INLINE inline uint lq3_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

LQ3_INLINE inline float lq3_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

LQ3_INLINE inline bfloat lq3_e4m3_quant_bf16(float v, float amax, float bad) {
  const int e = lq3_e4m3_exp(amax);
  const float q = lq3_e4m3_val(lq3_e4m3_code(min(fabs(v) * lq3_e4m3_pow2(-e), 448.0f), signbit(v))) * lq3_e4m3_pow2(e);
  return bfloat(bad != 0.0f ? NAN : q);
}

LQ3_INLINE inline float lq3_quad_reduce(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  return v;
}

LQ3_INLINE inline float2 lq3_fma4_bf16(uint4 xq, half2 w0, half2 w1, half2 w2, half2 w3, float2 acc) {
  acc = fma(float2(w0), float2(as_type<bfloat2>(xq.x)), acc);
  acc = fma(float2(w1), float2(as_type<bfloat2>(xq.y)), acc);
  acc = fma(float2(w2), float2(as_type<bfloat2>(xq.z)), acc);
  acc = fma(float2(w3), float2(as_type<bfloat2>(xq.w)), acc);
  return acc;
}

LQ3_INLINE inline void lq3_fwht128_simd(thread float (&v)[4], uint lane) {
  LQ3_UNROLL
  for (uint d = 1u; d < 32u; d <<= 1) {
    LQ3_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// 1. Token / activation K-only global +/-1 signs + 128-pt FWHT.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lq3_k_h128_bf16(
    const device bfloat* x_in [[buffer(0)]], const device uint* sign_bits [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]], constant Lq3KH128Args& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.K) return;
  float v[4];
  LQ3_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    const float s = ((sign_bits[k >> 5u] >> (k & 31u)) & 1u) ? -1.0f : 1.0f;
    v[j] = float(x_in[ulong(row) * ulong(a.K) + k]) * s;
  }
  lq3_fwht128_simd(v, lane);
  LQ3_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    x_rot[ulong(row) * ulong(a.K) + k] = bfloat(v[j] * 0.08838834764831845f);
  }
}

// 2. Deterministic GPU route planner: buckets r1/r2/r4/r8 (slicing >8 hits) + optional MMA prefill tiles.
LQ3_INLINE inline void lq3_emit_slot(
    device Lq3Slot* dst_arr, uint slot_idx, uint cap, uint e, uint out_base, uint nhits,
    const device uint* pairs, const device float* wts, uint topk) {
  if (slot_idx >= cap) return;
  device Lq3Slot& sl = dst_arr[slot_idx];
  sl.expert_idx = e; sl.num_hits = nhits; sl.out_base = out_base; sl.pad0 = 0u;
  LQ3_UNROLL
  for (uint i = 0u; i < 8u; ++i) {
    if (i < nhits) {
      const uint p = pairs[out_base + i];
      sl.token_ids[i] = p / topk;
      sl.weights[i] = wts[p];
    } else {
      sl.token_ids[i] = 0u;
      sl.weights[i] = 0.0f;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_lq3_plan(
    const device uint* ids [[buffer(0)]], const device float* wts [[buffer(1)]],
    device uint* pairs [[buffer(2)]], device uint* where [[buffer(3)]],
    device Lq3Slot* slots_b0 [[buffer(4)]], device Lq3Slot* slots_b1 [[buffer(5)]],
    device Lq3Slot* slots_b2 [[buffer(6)]], device Lq3Slot* slots_b3 [[buffer(7)]],
    device Lq3MmaTile* mma_tiles [[buffer(8)]], device uint* indirect [[buffer(9)]],
    device uint* counts [[buffer(10)]], constant Lq3PlanArgs& a [[buffer(11)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint cnt[1024], cur[1024];
  threadgroup uint start[1024], pn[32], pb0[32], pb1[32], pb2[32], pb3[32], pmma[32];

  atomic_store_explicit(&cnt[t], 0u, memory_order_relaxed);
  atomic_store_explicit(&cur[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_pairs = a.rows * a.topk;
  for (uint p = t; p < total_pairs; p += 1024u) {
    const uint e = ids[p];
    if (e < a.experts) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = t < a.experts ? atomic_load_explicit(&cnt[t], memory_order_relaxed) : 0u;
  uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, cm = 0u;
  if (n > 0u) {
    if (n >= a.mma_min_hits) {
      cm = (n + a.mma_bm - 1u) / a.mma_bm;
    } else {
      const uint full8 = n >> 3u, rem = n & 7u;
      c3 = full8 + (rem >= 5u ? 1u : 0u);
      c2 = (rem == 3u || rem == 4u) ? 1u : 0u;
      c1 = (rem == 2u) ? 1u : 0u;
      c0 = (rem == 1u) ? 1u : 0u;
    }
  }
  const uint ex_n = simd_prefix_exclusive_sum(n), ex_0 = simd_prefix_exclusive_sum(c0);
  const uint ex_1 = simd_prefix_exclusive_sum(c1), ex_2 = simd_prefix_exclusive_sum(c2);
  const uint ex_3 = simd_prefix_exclusive_sum(c3), ex_m = simd_prefix_exclusive_sum(cm);
  if (lane == 31u) {
    pn[sg] = ex_n + n; pb0[sg] = ex_0 + c0; pb1[sg] = ex_1 + c1;
    pb2[sg] = ex_2 + c2; pb3[sg] = ex_3 + c3; pmma[sg] = ex_m + cm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint bn = 0u, b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, bm = 0u;
  for (uint g = 0u; g < sg; ++g) {
    bn += pn[g]; b0 += pb0[g]; b1 += pb1[g]; b2 += pb2[g]; b3 += pb3[g]; bm += pmma[g];
  }
  if (t < a.experts) start[t] = bn + ex_n;
  if (t == 1023u) {
    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, tm = 0u;
    for (uint g = 0u; g < 32u; ++g) { t0 += pb0[g]; t1 += pb1[g]; t2 += pb2[g]; t3 += pb3[g]; tm += pmma[g]; }
    t0 = min(t0, a.cap_slots_b0); t1 = min(t1, a.cap_slots_b1);
    t2 = min(t2, a.cap_slots_b2); t3 = min(t3, a.cap_slots_b3); tm = min(tm, a.cap_mma_tiles);
    counts[0] = t0; counts[1] = t1; counts[2] = t2; counts[3] = t3; counts[4] = tm;
    const uint bcnt[4] = { t0, t1, t2, t3 };
    LQ3_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
      indirect[k * 4u + 0u] = a.n_w13_blocks; indirect[k * 4u + 1u] = bcnt[k];
      indirect[k * 4u + 2u] = 1u; indirect[k * 4u + 3u] = 0u;
      indirect[(4u + k) * 4u + 0u] = a.n_w2_blocks; indirect[(4u + k) * 4u + 1u] = bcnt[k];
      indirect[(4u + k) * 4u + 2u] = 1u; indirect[(4u + k) * 4u + 3u] = 0u;
    }
    indirect[32u] = a.n_w13_blocks; indirect[33u] = tm; indirect[34u] = 1u; indirect[35u] = 0u;
    indirect[36u] = a.n_w2_blocks;  indirect[37u] = tm; indirect[38u] = 1u; indirect[39u] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint p = t; p < total_pairs; p += 1024u) {
    const uint e = ids[p];
    uint pos = 0xFFFFFFFFu;
    if (e < a.experts) {
      pos = start[e] + atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (t < a.experts && n > 0u) {
    const uint st = start[t];
    if (n >= a.mma_min_hits) {
      uint idx = bm + ex_m;
      for (uint off = 0u; off < n; off += a.mma_bm, ++idx) {
        if (idx < a.cap_mma_tiles) {
          mma_tiles[idx].expert_idx = t; mma_tiles[idx].out_base = st + off;
          mma_tiles[idx].num_hits = min(a.mma_bm, n - off); mma_tiles[idx].pad0 = 0u;
        }
      }
    } else {
      uint i3 = b3 + ex_3, off = 0u;
      for (; off + 8u <= n; off += 8u)
        lq3_emit_slot(slots_b3, i3++, a.cap_slots_b3, t, st + off, 8u, pairs, wts, a.topk);
      const uint rem = n - off;
      if (rem >= 5u) lq3_emit_slot(slots_b3, i3, a.cap_slots_b3, t, st + off, rem, pairs, wts, a.topk);
      else if (rem >= 3u) lq3_emit_slot(slots_b2, b2 + ex_2, a.cap_slots_b2, t, st + off, rem, pairs, wts, a.topk);
      else if (rem == 2u) lq3_emit_slot(slots_b1, b1 + ex_1, a.cap_slots_b1, t, st + off, 2u, pairs, wts, a.topk);
      else if (rem == 1u) lq3_emit_slot(slots_b0, b0 + ex_0, a.cap_slots_b0, t, st + off, 1u, pairs, wts, a.topk);
    }
  }
}

// 3. Exact Metal 9 Opt (338d0a4f9) decode kernels: 0 allocas, 0 IMUL, 0 shuffles, 0 K-barriers.
template <uint J, bool Twice, uint M, uint R, typename Book>
LQ3_INLINE inline void lq3_dot_chunk(
    Book book, thread const uint2 (&lo)[M], thread const uint (&hi)[M],
    const device uint4* const thread (&x)[R], thread float2 (&acc)[M][R]) {
  constexpr uint next = Twice ? J + 4u : 0u;
  half2 weights[M][8];
  LQ3_UNROLL
  for (uint m = 0u; m < M; ++m) {
    weights[m][0] = lq3_pair<J + 0u>(book, lo[m], hi[m]);
    weights[m][1] = lq3_pair<J + 1u>(book, lo[m], hi[m]);
    weights[m][2] = lq3_pair<J + 2u>(book, lo[m], hi[m]);
    weights[m][3] = lq3_pair<J + 3u>(book, lo[m], hi[m]);
    if (Twice) {
      weights[m][4] = lq3_pair<next + 0u>(book, lo[m], hi[m]);
      weights[m][5] = lq3_pair<next + 1u>(book, lo[m], hi[m]);
      weights[m][6] = lq3_pair<next + 2u>(book, lo[m], hi[m]);
      weights[m][7] = lq3_pair<next + 3u>(book, lo[m], hi[m]);
    }
  }
  LQ3_UNROLL
  for (uint r = 0u; r < R; ++r) {
    const uint4 q = x[r][J / 4u], q2 = Twice ? x[r][J / 4u + 1u] : uint4(0u);
    LQ3_UNROLL
    for (uint m = 0u; m < M; ++m) {
      acc[m][r] = lq3_fma4_bf16(q, weights[m][0], weights[m][1], weights[m][2], weights[m][3], acc[m][r]);
      if (Twice)
        acc[m][r] = lq3_fma4_bf16(q2, weights[m][4], weights[m][5], weights[m][6], weights[m][7], acc[m][r]);
    }
  }
}

template <uint R, uint S, uint M>
LQ3_INLINE inline void lq3_store_w13(
    thread float (&sum)[M][R], const device Lq3Slot& sl, uint hits, uint row, uint sg, uint lane,
    constant Lq3DispatchArgs& a, threadgroup float* peaks, device bfloat* act) {
  constexpr uint groups = 4u / S;
  const bool writer = (lane & 3u) == 0u;
  float v[S][R] = {};
  LQ3_UNROLL
  for (uint r = 0u; r < R; ++r) {
    float peak = 0.0f;
    LQ3_UNROLL
    for (uint s = 0u; s < S; ++s) {
      const uint n = row + s * 8u;
      if (writer && n < a.N && r < hits) {
        const float z = float(lq3_swiglu_bf16(sum[s][r], sum[S + s][r], sl.weights[r], a.clamp_limit));
        v[s][r] = z;
        peak = max(peak, isfinite(z) ? fabs(z) : INFINITY);
      }
    }
    const float p = simd_max(peak);
    if (lane == 0u) peaks[r * groups + sg] = p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!writer) return;
  LQ3_UNROLL
  for (uint r = 0u; r < R; ++r) {
    if (r >= hits) continue;
    float peak = 0.0f;
    LQ3_UNROLL
    for (uint i = 0u; i < groups; ++i) peak = max(peak, peaks[r * groups + i]);
    LQ3_UNROLL
    for (uint s = 0u; s < S; ++s) {
      const uint n = row + s * 8u;
      if (n < a.N) {
        const float z = v[s][r];
        act[ulong(sl.out_base + r) * a.N + n] =
            a.apply_act_quant ? lq3_e4m3_quant_bf16(z, isfinite(peak) ? peak : 0.0f, float(!isfinite(peak))) : bfloat(z);
      }
    }
  }
}

template <uint R, uint S, bool Fused, typename Book>
LQ3_INLINE inline void lq3_project(
    const device bfloat* X, const device Lq3Expert* experts, const device Lq3Slot* slots,
    const device uint* counts, device bfloat* out, constant Lq3DispatchArgs& a,
    Book book, threadgroup float* peaks, uint2 tg, uint sg, uint lane) {
  constexpr uint M = Fused ? 2u * S : S;
  const uint base = tg.x * 4u + sg * S, row = base * 8u + (lane >> 2u);
  if (tg.y >= counts[a.bucket_idx] || tg.x * 32u >= a.N) return;
  const device Lq3Slot& sl = slots[tg.y];
  const uint hits = min(sl.num_hits, R);
  if (!hits) return;
  const device Lq3Expert& ex = experts[sl.expert_idx];
  const uint blocks = a.K >> 7u;
  const device uint4* x[R];
  LQ3_UNROLL
  for (uint r = 0u; r < R; ++r) {
    const uint h = r < hits ? r : 0u;
    const uint tok = Fused ? sl.token_ids[h] : sl.out_base + h;
    x[r] = reinterpret_cast<const device uint4*>(X) + ulong(tok) * (a.K >> 3u) + (lane & 3u) * 4u;
  }
  float sum[M][R] = {};
  float2 acc[M][R] = {};
  ulong offset[M];
  LQ3_UNROLL
  for (uint m = 0u; m < M; ++m) {
    const uint n8 = base + m % S;
    offset[m] = ulong(n8 * 8u < a.N ? n8 : 0u) * blocks * 32u + lane;
  }
  for (uint g = 0u; g < blocks; ++g) {
    uint2 lo[M];
    uint hi[M];
    LQ3_UNROLL
    for (uint m = 0u; m < M; ++m) {
      const auto mat = Fused ? (m < S ? ex.w1 : ex.w3) : ex.w2;
      const ulong i = offset[m] + ulong(g) * 32u;
      lo[m] = mat.q_lo[i];
      hi[m] = mat.q_hi_sgn[i];
    }
    constexpr bool twice = R >= 4u;
    lq3_dot_chunk<0u, twice, M, R>(book, lo, hi, x, acc);
    if (!twice) lq3_dot_chunk<4u, false, M, R>(book, lo, hi, x, acc);
    lq3_dot_chunk<8u, twice, M, R>(book, lo, hi, x, acc);
    if (!twice) lq3_dot_chunk<12u, false, M, R>(book, lo, hi, x, acc);
    LQ3_UNROLL
    for (uint r = 0u; r < R; ++r) x[r] += 16u;
  }
  LQ3_UNROLL
  for (uint m = 0u; m < M; ++m) {
    const auto mat = Fused ? (m < S ? ex.w1 : ex.w3) : ex.w2;
    const uint n = row + (m % S) * 8u;
    const float sc = n < a.N ? mat.row_scale[n] : 0.0f;
    LQ3_UNROLL
    for (uint r = 0u; r < R; ++r) sum[m][r] = lq3_quad_reduce(acc[m][r].x + acc[m][r].y) * sc;
    if (!Fused && (lane & 3u) == 0u && n < a.N) {
      LQ3_UNROLL
      for (uint r = 0u; r < R; ++r)
        if (r < hits) out[ulong(sl.out_base + r) * a.N + n] = bfloat(sum[m][r]);
    }
  }
  if (Fused) lq3_store_w13<R, S, M>(sum, sl, hits, row, sg, lane, a, peaks, out);
}

#define LQ3_TG \
  threadgroup uint table[32]; \
  if (sg == 0u) table[lane] = lq3_book[lane]; \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  const threadgroup uint* lut = table;
#define LQ3_CONST const constant uint* lut = lq3_book;

#define LQ3_W13(NAME, R, S, LOOKUP, TG_THR) \
  [[kernel, max_total_threads_per_threadgroup(TG_THR)]] void NAME( \
      const device bfloat* X [[buffer(0)]], const device Lq3Expert* experts [[buffer(1)]], \
      const device Lq3Slot* slots [[buffer(2)]], const device uint* counts [[buffer(3)]], \
      device bfloat* act [[buffer(4)]], constant Lq3DispatchArgs& a [[buffer(5)]], \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    LOOKUP \
    threadgroup float peaks[R * 4u / S]; \
    lq3_project<R, S, true>(X, experts, slots, counts, act, a, lut, peaks, tg, sg, lane); \
  }

#define LQ3_W2(NAME, R, S, LOOKUP, TG_THR) \
  [[kernel, max_total_threads_per_threadgroup(TG_THR)]] void NAME( \
      const device bfloat* X [[buffer(0)]], const device Lq3Expert* experts [[buffer(1)]], \
      const device Lq3Slot* slots [[buffer(2)]], const device uint* counts [[buffer(3)]], \
      device bfloat* out [[buffer(4)]], constant Lq3DispatchArgs& a [[buffer(5)]], \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
    LOOKUP \
    lq3_project<R, S, false>(X, experts, slots, counts, out, a, lut, nullptr, tg, sg, lane); \
  }

LQ3_W13(tf_dsv41_lq3_w13_r1, 1u, 1u, LQ3_TG, 128)
LQ3_W13(tf_dsv41_lq3_w13_r2, 2u, 2u, LQ3_TG, 64)
LQ3_W13(tf_dsv41_lq3_w13_r4, 4u, 2u, LQ3_TG, 64)
LQ3_W13(tf_dsv41_lq3_w13_r8, 8u, 1u, LQ3_TG, 128)
LQ3_W2(tf_dsv41_lq3_w2_r1, 1u, 2u, LQ3_TG, 64)
LQ3_W2(tf_dsv41_lq3_w2_r2, 2u, 2u, LQ3_CONST, 64)
LQ3_W2(tf_dsv41_lq3_w2_r4, 4u, 2u, LQ3_TG, 64)
LQ3_W2(tf_dsv41_lq3_w2_r8, 8u, 2u, LQ3_TG, 64)

// 4. Prefill simdgroup_half8x8 MMA kernels (BM=32, BN=32, BK=128, padded stride 136, 0 allocas).
LQ3_INLINE inline void lq3_unpack_slab_to_tg(
    const threadgroup uint* lut, Lq3Matrix mat, ulong slab_idx, threadgroup half* tg_w_sg, uint lane) {
  const uint2 lo = mat.q_lo[slab_idx];
  const uint hi = mat.q_hi_sgn[slab_idx];
  threadgroup half2* dst = reinterpret_cast<threadgroup half2*>(tg_w_sg + (lane >> 2u) * 136u + (lane & 3u) * 32u);
  dst[0] = lq3_pair<0u>(lut, lo, hi);   dst[1] = lq3_pair<1u>(lut, lo, hi);
  dst[2] = lq3_pair<2u>(lut, lo, hi);   dst[3] = lq3_pair<3u>(lut, lo, hi);
  dst[4] = lq3_pair<4u>(lut, lo, hi);   dst[5] = lq3_pair<5u>(lut, lo, hi);
  dst[6] = lq3_pair<6u>(lut, lo, hi);   dst[7] = lq3_pair<7u>(lut, lo, hi);
  dst[8] = lq3_pair<8u>(lut, lo, hi);   dst[9] = lq3_pair<9u>(lut, lo, hi);
  dst[10] = lq3_pair<10u>(lut, lo, hi); dst[11] = lq3_pair<11u>(lut, lo, hi);
  dst[12] = lq3_pair<12u>(lut, lo, hi); dst[13] = lq3_pair<13u>(lut, lo, hi);
  dst[14] = lq3_pair<14u>(lut, lo, hi); dst[15] = lq3_pair<15u>(lut, lo, hi);
}

LQ3_INLINE inline void lq3_mma_k128(
    const threadgroup half* tg_x, const threadgroup half* tg_w_sg,
    thread simdgroup_float8x8& a0, thread simdgroup_float8x8& a1,
    thread simdgroup_float8x8& a2, thread simdgroup_float8x8& a3) {
  for (uint kk = 0u; kk < 128u; kk += 8u) {
    simdgroup_half8x8 mb, ma0, ma1, ma2, ma3;
    simdgroup_load(mb, tg_w_sg + kk, 136u, ulong2(0u, 0u), true);
    simdgroup_load(ma0, tg_x + 0u * 136u + kk, 136u);  simdgroup_multiply_accumulate(a0, ma0, mb, a0);
    simdgroup_load(ma1, tg_x + 8u * 136u + kk, 136u);  simdgroup_multiply_accumulate(a1, ma1, mb, a1);
    simdgroup_load(ma2, tg_x + 16u * 136u + kk, 136u); simdgroup_multiply_accumulate(a2, ma2, mb, a2);
    simdgroup_load(ma3, tg_x + 24u * 136u + kk, 136u); simdgroup_multiply_accumulate(a3, ma3, mb, a3);
  }
}

LQ3_INLINE inline void lq3_load_x_tile(
    const device uint4* X_u4, const device uint* pairs, uint out_base, uint nhits,
    uint topk, bool by_pair_token, uint g, uint k_u4, uint tid, threadgroup half* tg_x) {
  const uint r0 = tid >> 4u, kg = tid & 15u;
  LQ3_UNROLL
  for (uint s = 0u; s < 4u; ++s) {
    const uint r = r0 + s * 8u;
    threadgroup half2* dst = reinterpret_cast<threadgroup half2*>(tg_x + r * 136u + kg * 8u);
    if (r < nhits) {
      const uint tok = by_pair_token ? (pairs[out_base + r] / topk) : (out_base + r);
      const uint4 xv = X_u4[ulong(tok) * ulong(k_u4) + ulong(g) * 16u + kg];
      dst[0] = half2(float2(as_type<bfloat2>(xv.x))); dst[1] = half2(float2(as_type<bfloat2>(xv.y)));
      dst[2] = half2(float2(as_type<bfloat2>(xv.z))); dst[3] = half2(float2(as_type<bfloat2>(xv.w)));
    } else {
      dst[0] = half2(0.0h); dst[1] = half2(0.0h); dst[2] = half2(0.0h); dst[3] = half2(0.0h);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lq3_prefill_w13_mma(
    const device bfloat* X [[buffer(0)]], const device Lq3Expert* experts [[buffer(1)]],
    const device Lq3MmaTile* tiles [[buffer(2)]], const device uint* counts [[buffer(3)]],
    const device uint* pairs [[buffer(4)]], const device float* route_wts [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant Lq3MmaArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_lut[32];
  threadgroup float tg_buf[4352];
  if (tg.y >= counts[4] || tg.x * 32u >= a.N) return;
  if (sg == 0u) tg_lut[lane] = lq3_book[lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const Lq3MmaTile tl = tiles[tg.y];
  const uint nhits = min(tl.num_hits, 32u);
  if (!nhits) return;
  const device Lq3Expert& ex = experts[tl.expert_idx];
  const uint blocks = a.K >> 7u, tid = sg * 32u + lane;
  const ulong w_base = ulong(tg.x * 4u + sg) * ulong(blocks) * 32u + lane;
  const device uint4* X_u4 = reinterpret_cast<const device uint4*>(X);
  threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf);
  threadgroup half* tg_w_sg = tg_x + 32u * 136u + sg * 8u * 136u;
  simdgroup_float8x8 g0(0.0f), g1(0.0f), g2(0.0f), g3(0.0f), u0(0.0f), u1(0.0f), u2(0.0f), u3(0.0f);
  for (uint g = 0u; g < blocks; ++g) {
    lq3_load_x_tile(X_u4, pairs, tl.out_base, nhits, a.topk, true, g, a.K >> 3u, tid, tg_x);
    lq3_unpack_slab_to_tg(tg_lut, ex.w1, w_base + ulong(g) * 32u, tg_w_sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq3_mma_k128(tg_x, tg_w_sg, g0, g1, g2, g3);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    lq3_unpack_slab_to_tg(tg_lut, ex.w3, w_base + ulong(g) * 32u, tg_w_sg, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    lq3_mma_k128(tg_x, tg_w_sg, u0, u1, u2, u3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* tg_g = tg_buf;
  threadgroup float* tg_u = tg_buf + 1024u;
  simdgroup_store(g0, tg_g + 0u * 32u + sg * 8u, 32u);  simdgroup_store(g1, tg_g + 8u * 32u + sg * 8u, 32u);
  simdgroup_store(g2, tg_g + 16u * 32u + sg * 8u, 32u); simdgroup_store(g3, tg_g + 24u * 32u + sg * 8u, 32u);
  simdgroup_store(u0, tg_u + 0u * 32u + sg * 8u, 32u);  simdgroup_store(u1, tg_u + 8u * 32u + sg * 8u, 32u);
  simdgroup_store(u2, tg_u + 16u * 32u + sg * 8u, 32u); simdgroup_store(u3, tg_u + 24u * 32u + sg * 8u, 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = tg.x * 32u + lane;
  const float sc1 = n < a.N ? ex.w1.row_scale[n] : 0.0f;
  const float sc3 = n < a.N ? ex.w3.row_scale[n] : 0.0f;
  for (uint r = sg; r < nhits; r += 4u) {
    const float rw = route_wts[pairs[tl.out_base + r]];
    const float z = n < a.N ? float(lq3_swiglu_bf16(tg_g[r * 32u + lane] * sc1, tg_u[r * 32u + lane] * sc3, rw, a.clamp_limit)) : 0.0f;
    const float amax = simd_max(isfinite(z) ? fabs(z) : 0.0f);
    const bool bad = simd_any(!isfinite(z));
    if (n < a.N)
      act[ulong(tl.out_base + r) * a.N + n] = a.apply_act_quant ? lq3_e4m3_quant_bf16(z, amax, float(bad)) : bfloat(z);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_lq3_prefill_w2_mma(
    const device bfloat* X [[buffer(0)]], const device Lq3Expert* experts [[buffer(1)]],
    const device Lq3MmaTile* tiles [[buffer(2)]], const device uint* counts [[buffer(3)]],
    device bfloat* out [[buffer(4)]], constant Lq3MmaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_lut[32];
  threadgroup float tg_buf[4352];
  if (tg.y >= counts[4] || tg.x * 32u >= a.N) return;
  if (sg == 0u) tg_lut[lane] = lq3_book[lane];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const Lq3MmaTile tl = tiles[tg.y];
  const uint nhits = min(tl.num_hits, 32u);
  if (!nhits) return;
  const device Lq3Expert& ex = experts[tl.expert_idx];
  const uint blocks = a.K >> 7u, tid = sg * 32u + lane;
  const ulong w_base = ulong(tg.x * 4u + sg) * ulong(blocks) * 32u + lane;
  const device uint4* X_u4 = reinterpret_cast<const device uint4*>(X);
  threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_buf);
  threadgroup half* tg_w_sg = tg_x + 32u * 136u + sg * 8u * 136u;
  simdgroup_float8x8 y0(0.0f), y1(0.0f), y2(0.0f), y3(0.0f);
  for (uint g = 0u; g < blocks; ++g) {
    lq3_load_x_tile(X_u4, nullptr, tl.out_base, nhits, a.topk, false, g, a.K >> 3u, tid, tg_x);
    lq3_unpack_slab_to_tg(tg_lut, ex.w2, w_base + ulong(g) * 32u, tg_w_sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lq3_mma_k128(tg_x, tg_w_sg, y0, y1, y2, y3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* tg_y = tg_buf;
  simdgroup_store(y0, tg_y + 0u * 32u + sg * 8u, 32u);  simdgroup_store(y1, tg_y + 8u * 32u + sg * 8u, 32u);
  simdgroup_store(y2, tg_y + 16u * 32u + sg * 8u, 32u); simdgroup_store(y3, tg_y + 24u * 32u + sg * 8u, 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = tg.x * 32u + lane;
  const float sc2 = n < a.N ? ex.w2.row_scale[n] : 0.0f;
  for (uint r = sg; r < nhits; r += 4u)
    if (n < a.N) out[ulong(tl.out_base + r) * a.N + n] = bfloat(tg_y[r * 32u + lane] * sc2);
}
