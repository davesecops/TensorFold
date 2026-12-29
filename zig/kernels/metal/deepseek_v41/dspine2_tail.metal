// DeepSeek-V4.1 DSpine2-b8 Pass-1 Exact Top-1024 Shortlist & Hoisted 7-Step Single-Vocab E SwiGLU Tail kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_tl_silu(float x) { return x / (1.0f + precise::exp(-x)); }

// Order-preserving float -> sortable uint32 key (NaN mapped to 0 so it never beats finite values).
inline uint tf_tl_f32_key(float v) {
  if (isnan(v)) return 0u;
  const uint b = as_type<uint>(v);
  return ((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u);
}

inline float tf_tl_e4m3_val(uchar c) {
  const float mag = float(as_type<half>(ushort((uint(c) & 0x7Fu) << 7))) * 256.0f;
  return ((c & 0x80u) != 0u) ? -mag : mag;
}

inline uchar tf_tl_e4m3_encode(float v) {
  const uint bits = as_type<uint>(v);
  const uchar sign = uchar((bits >> 24u) & 0x80u);
  const uint a = bits & 0x7FFFFFFFu;
  if (a >= 0x43E00000u) return sign | uchar(0x7Eu);
  if (a < 0x3C800000u) {
    const float x = as_type<float>(a) * 512.0f;
    const float f = floor(x);
    const float d = x - f;
    const uint q = uint(f);
    const uint inc = (d > 0.5f || (d == 0.5f && (q & 1u) == 1u)) ? 1u : 0u;
    return sign | uchar(q + inc);
  }
  const uint r = (a + 0x7FFFFu + ((a >> 20u) & 1u)) >> 20u;
  const uint code = (((r >> 3u) - 120u) << 3u) | (r & 7u);
  return sign | uchar(min(code, 0x7Eu));
}

struct TfDs2QuantRowArgs {
  uint rows;
  uint dim;
  uint out_stride; // row stride in OUT_CODES (e.g. 2 * I for packed [G_E | U_E])
  uint out_col0;   // column offset in OUT_CODES (0 for G_E, I for U_E)
  uint scale_stride; // stride in OUT_SCALES (e.g. 2 for [g_scale, u_scale])
  uint scale_col0;   // index offset in OUT_SCALES (0 for G_E, 1 for U_E)
};

// One-shot boot kernel: quantize BF16 [rows, dim] row-wise to E4M3FN codes + FP32 row scale into packed cache.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_quant_rowwise_fp8(
    const device bfloat* SRC [[buffer(0)]],
    device uchar* OUT_CODES [[buffer(1)]],
    device float* OUT_SCALES [[buffer(2)]],
    constant TfDs2QuantRowArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint D = a.dim;
  const device bfloat* src = SRC + ulong(tg) * D;
  device uchar* dst = OUT_CODES + ulong(tg) * a.out_stride + a.out_col0;

  threadgroup float sg_max[8];
  float l_max = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    l_max = max(l_max, fabs(float(src[d])));
  }
  l_max = simd_max(l_max);
  if (lane == 0u) sg_max[sg] = l_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_max = (tid < 8u) ? sg_max[tid] : 0.0f;
  t_max = simd_max(t_max);
  threadgroup float inv_sh[1];
  if (tid == 0u) {
    const float sc = max(t_max, 1.0e-12f) * (1.0f / 448.0f);
    OUT_SCALES[ulong(tg) * a.scale_stride + a.scale_col0] = sc;
    inv_sh[0] = 1.0f / sc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_sh[0];
  for (uint d = tid; d < D; d += 256u) {
    const float v = clamp(float(src[d]) * inv, -448.0f, 448.0f);
    dst[d] = tf_tl_e4m3_encode(v);
  }
}

struct TfDs2TopkArgs {
  uint rows;
  uint vocab;
  uint k_cand; // <= 1024
  uint pad;
};

// 32-lane descending bitonic sort in registers (lane 0 = max, lane 15 = 16th-largest, lane 31 = min).
inline uint tf_tl_sg_sort32_desc(uint val, uint lane) {
#pragma clang loop unroll(full)
  for (uint size = 2u; size <= 32u; size <<= 1u) {
    const bool dir_asc = (lane & size) != 0u;
#pragma clang loop unroll(full)
    for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
      const uint other = simd_shuffle_xor(val, ushort(stride));
      const bool upper = (lane & stride) != 0u;
      const bool want_hi = (upper == dir_asc);
      val = want_hi ? max(val, other) : min(val, other);
    }
  }
  return val;
}

// Exact Top-K (K <= 1024) over Pass-1 vocab logits [rows, vocab] using Pigeonhole lower-bound pruning
// and single-pass TGSM candidate collect (exact device-scan fallback when >2816 entries pass the bound).
// Guarantees exact Top-K threshold + places the exact argmax (max score, lowest token ID) at slot 0.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_dspine2_pass1_topk(
    const device float* LOGITS [[buffer(0)]],
    device uint* OUT_IDS [[buffer(1)]],
    device float* OUT_VALS [[buffer(2)]],
    constant TfDs2TopkArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint V = a.vocab;
  const uint K = min(a.k_cand, V);
  if (K == 0u) return;
  const device float* row = LOGITS + ulong(tg) * V;
  device uint* dst_ids = OUT_IDS + ulong(tg) * a.k_cand;
  device float* dst_vals = OUT_VALS + ulong(tg) * a.k_cand;

  constexpr uint kCandCap = 2816u;
  threadgroup atomic_uint hist[2048];
  threadgroup uint s_cand_id[kCandCap];
  threadgroup float s_cand_val[kCandCap];
  threadgroup uint sg_lb[32];
  threadgroup uint lb_sh[1];
  threadgroup uint prefix_key;
  threadgroup uint rem_k;
  threadgroup atomic_uint cand_cnt;
  threadgroup atomic_uint write_pos;
  threadgroup atomic_uint eq_rem;

  // Pass 0 (zero atomics): Pigeonhole lower bound lb = min_{sg=0..31} (16th-largest m2 in sg).
  // When K <= 1024 and V >= 2048, >= 512 distinct threads own m1 >= m2 >= lb -> >= 1024 elements >= lb -> thresh >= lb!
  if (K <= 1024u && V >= 2048u) {
    uint m1 = 0u, m2 = 0u;
    if ((V & 3u) == 0u) {
      const device float4* row4 = (const device float4*)row;
      const uint V4 = V >> 2u;
      for (uint v4 = tid; v4 < V4; v4 += 1024u) {
        const float4 x = row4[v4];
        const uint k0 = tf_tl_f32_key(x.x);
        if (k0 > m1) { m2 = m1; m1 = k0; } else if (k0 > m2) { m2 = k0; }
        const uint k1 = tf_tl_f32_key(x.y);
        if (k1 > m1) { m2 = m1; m1 = k1; } else if (k1 > m2) { m2 = k1; }
        const uint k2 = tf_tl_f32_key(x.z);
        if (k2 > m1) { m2 = m1; m1 = k2; } else if (k2 > m2) { m2 = k2; }
        const uint k3 = tf_tl_f32_key(x.w);
        if (k3 > m1) { m2 = m1; m1 = k3; } else if (k3 > m2) { m2 = k3; }
      }
    } else {
      for (uint v = tid; v < V; v += 1024u) {
        const uint k = tf_tl_f32_key(row[v]);
        if (k > m1) { m2 = m1; m1 = k; } else if (k > m2) { m2 = k; }
      }
    }
    const uint sorted_m2 = tf_tl_sg_sort32_desc(m2, lane);
    if (lane == 15u) sg_lb[sg] = sorted_m2;
    for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) {
      prefix_key = 0u;
      rem_k = K;
      atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint g_lb = simd_min(sg_lb[lane]);
      if (lane == 0u) lb_sh[0] = g_lb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) {
      lb_sh[0] = 0u;
      prefix_key = 0u;
      rem_k = K;
      atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint lb = lb_sh[0];

  // Pass 1: top 11 bits [31..21] ONLY for elements >= lb + collect into TGSM s_cand (<= 2816)
  if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint base = v4 << 2u;
      const uint k0 = tf_tl_f32_key(x.x);
      if (k0 >= lb) {
        atomic_fetch_add_explicit(&hist[k0 >> 21u], 1u, memory_order_relaxed);
        const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
        if (cp < kCandCap) { s_cand_id[cp] = base; s_cand_val[cp] = x.x; }
      }
      const uint k1 = tf_tl_f32_key(x.y);
      if (k1 >= lb) {
        atomic_fetch_add_explicit(&hist[k1 >> 21u], 1u, memory_order_relaxed);
        const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
        if (cp < kCandCap) { s_cand_id[cp] = base + 1u; s_cand_val[cp] = x.y; }
      }
      const uint k2 = tf_tl_f32_key(x.z);
      if (k2 >= lb) {
        atomic_fetch_add_explicit(&hist[k2 >> 21u], 1u, memory_order_relaxed);
        const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
        if (cp < kCandCap) { s_cand_id[cp] = base + 2u; s_cand_val[cp] = x.z; }
      }
      const uint k3 = tf_tl_f32_key(x.w);
      if (k3 >= lb) {
        atomic_fetch_add_explicit(&hist[k3 >> 21u], 1u, memory_order_relaxed);
        const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
        if (cp < kCandCap) { s_cand_id[cp] = base + 3u; s_cand_val[cp] = x.w; }
      }
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const float xv = row[v];
      const uint k = tf_tl_f32_key(xv);
      if (k >= lb) {
        atomic_fetch_add_explicit(&hist[k >> 21u], 1u, memory_order_relaxed);
        const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
        if (cp < kCandCap) { s_cand_id[cp] = v; s_cand_val[cp] = xv; }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint need = rem_k;
    uint chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) {
        chosen = uint(b);
        break;
      }
      need -= cnt;
    }
    prefix_key = chosen << 21u;
    rem_k = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
  const bool in_tgsm = (n_cands <= kCandCap);

  // Pass 2: middle 11 bits [20..10] among entries matching top 11 bits
  for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p1 = prefix_key;
  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const uint key = tf_tl_f32_key(s_cand_val[i]);
      if ((key & 0xFFE00000u) == p1) {
        atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      }
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint k0 = tf_tl_f32_key(x.x);
      const uint k1 = tf_tl_f32_key(x.y);
      const uint k2 = tf_tl_f32_key(x.z);
      const uint k3 = tf_tl_f32_key(x.w);
      if ((k0 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k1 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k2 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k3 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const uint key = tf_tl_f32_key(row[v]);
      if ((key & 0xFFE00000u) == p1) {
        atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint need = rem_k;
    uint chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) {
        chosen = uint(b);
        break;
      }
      need -= cnt;
    }
    prefix_key = p1 | (chosen << 10u);
    rem_k = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 3: low 10 bits [9..0] among entries matching top 22 bits
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p2 = prefix_key;
  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const uint key = tf_tl_f32_key(s_cand_val[i]);
      if ((key & 0xFFFFFC00u) == p2) {
        atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
      }
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint k0 = tf_tl_f32_key(x.x);
      const uint k1 = tf_tl_f32_key(x.y);
      const uint k2 = tf_tl_f32_key(x.z);
      const uint k3 = tf_tl_f32_key(x.w);
      if ((k0 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k1 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k1 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k2 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k2 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k3 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k3 & 0x3FFu], 1u, memory_order_relaxed);
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const uint key = tf_tl_f32_key(row[v]);
      if ((key & 0xFFFFFC00u) == p2) {
        atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint need = rem_k;
    uint chosen = 0u;
    for (int b = 1023; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) {
        chosen = uint(b);
        break;
      }
      need -= cnt;
    }
    prefix_key = p2 | chosen;
    rem_k = need;
    atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    atomic_store_explicit(&eq_rem, need, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Collect all entries > thresh, then exact `rem_k` entries == thresh
  const uint thresh = prefix_key;
  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const float val = s_cand_val[i];
      if (tf_tl_f32_key(val) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) {
          dst_ids[pos] = s_cand_id[i];
          dst_vals[pos] = val;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_cands; i += 1024u) {
      const float val = s_cand_val[i];
      if (tf_tl_f32_key(val) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) {
            dst_ids[pos] = s_cand_id[i];
            dst_vals[pos] = val;
          }
        }
      }
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint base = v4 << 2u;
      if (tf_tl_f32_key(x.x) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) { dst_ids[pos] = base; dst_vals[pos] = x.x; }
      }
      if (tf_tl_f32_key(x.y) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) { dst_ids[pos] = base + 1u; dst_vals[pos] = x.y; }
      }
      if (tf_tl_f32_key(x.z) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) { dst_ids[pos] = base + 2u; dst_vals[pos] = x.z; }
      }
      if (tf_tl_f32_key(x.w) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) { dst_ids[pos] = base + 3u; dst_vals[pos] = x.w; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint base = v4 << 2u;
      if (tf_tl_f32_key(x.x) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) { dst_ids[pos] = base; dst_vals[pos] = x.x; }
        }
      }
      if (tf_tl_f32_key(x.y) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) { dst_ids[pos] = base + 1u; dst_vals[pos] = x.y; }
        }
      }
      if (tf_tl_f32_key(x.z) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) { dst_ids[pos] = base + 2u; dst_vals[pos] = x.z; }
        }
      }
      if (tf_tl_f32_key(x.w) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) { dst_ids[pos] = base + 3u; dst_vals[pos] = x.w; }
        }
      }
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const float val = row[v];
      if (tf_tl_f32_key(val) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) {
          dst_ids[pos] = v;
          dst_vals[pos] = val;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = tid; v < V; v += 1024u) {
      const float val = row[v];
      if (tf_tl_f32_key(val) == thresh) {
        const uint prev = atomic_fetch_sub_explicit(&eq_rem, 1u, memory_order_relaxed);
        if (prev > 0u && prev <= K) {
          const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
          if (pos < K) {
            dst_ids[pos] = v;
            dst_vals[pos] = val;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Place exact argmax (max score, lowest token ID on tie) at index 0 via simd + 32-sg reduction
  threadgroup float sg_v[32];
  threadgroup uint sg_id[32];
  threadgroup uint sg_pos[32];
  float lv = -INFINITY;
  uint lid = 0xFFFFFFFFu;
  uint lpos = 0u;
  for (uint i = tid; i < K; i += 1024u) {
    const float v = dst_vals[i];
    const uint id = dst_ids[i];
    if (v > lv || (v == lv && id < lid)) {
      lv = v;
      lid = id;
      lpos = i;
    }
  }
  for (uint m = 16u; m > 0u; m >>= 1u) {
    const float ov = simd_shuffle_xor(lv, ushort(m));
    const uint oid = simd_shuffle_xor(lid, ushort(m));
    const uint opos = simd_shuffle_xor(lpos, ushort(m));
    if (ov > lv || (ov == lv && oid < lid)) {
      lv = ov;
      lid = oid;
      lpos = opos;
    }
  }
  if (lane == 0u) {
    sg_v[sg] = lv;
    sg_id[sg] = lid;
    sg_pos[sg] = lpos;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u && K > 0u) {
    float bv = -INFINITY;
    uint bid = 0xFFFFFFFFu;
    uint bp = 0u;
    for (uint s = 0u; s < 32u; ++s) {
      if (sg_v[s] > bv || (sg_v[s] == bv && sg_id[s] < bid)) {
        bv = sg_v[s];
        bid = sg_id[s];
        bp = sg_pos[s];
      }
    }
    if (bp != 0u) {
      const uint tmp_id = dst_ids[0];
      const float tmp_val = dst_vals[0];
      dst_ids[0] = dst_ids[bp];
      dst_vals[0] = dst_vals[bp];
      dst_ids[bp] = tmp_id;
      dst_vals[bp] = tmp_val;
    }
  }
}

struct TfDs2TailRmsArgs {
  uint asks;
  uint block_size;
  uint hidden;
  float eps;
};

// Hoist rms_base [asks, B-1] (clamp_min(1e-8)) and tail_h_norm(h_base[:, 1:B]) [asks * (B-1), H] bf16.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_hoist_norm(
    const device bfloat* H_BASE [[buffer(0)]], // [asks * B, H]
    const device float* H_NORM [[buffer(1)]],  // [H]
    device float* RMS_BASE [[buffer(2)]],      // [asks * (B - 1)]
    device bfloat* HN_OUT [[buffer(3)]],       // [asks * (B - 1), H]
    constant TfDs2TailRmsArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint bm1 = a.block_size - 1u;
  if (tg >= a.asks * bm1) return;
  const uint j = tg / bm1;
  const uint s = (tg % bm1) + 1u;
  const uint H = a.hidden;
  const device bfloat* src = H_BASE + ulong(j * a.block_size + s) * H;
  device bfloat* dst = HN_OUT + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(src[d]);
    l_ss = fma(v, v, l_ss);
  }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float inv_sh[1];
  if (tid == 0u) {
    const float mean_sq = t_ss / float(H);
    RMS_BASE[tg] = sqrt(max(mean_sq, 1e-8f));
    inv_sh[0] = rsqrt(mean_sq + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_sh[0];
  for (uint d = tid; d < H; d += 256u) {
    dst[d] = bfloat(H_NORM[d] * (float(src[d]) * inv));
  }
}

struct TfDs2TailEmbedArgs {
  uint asks;
  uint block_size;
  uint step_s; // 1..B-1
  uint hidden;
  uint vocab;
  float eps;
};

// Gather E[out_tokens[j * B + (step_s - 1)]] and apply tail_embed_norm (eps = 1e-6) -> EN_OUT [asks, H].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_embed_norm(
    const device uint* OUT_TOKENS [[buffer(0)]], // [asks * B]
    const device bfloat* FULL_EMBED [[buffer(1)]],
    const device float* EMB_NORM [[buffer(2)]],
    device bfloat* EN_OUT [[buffer(3)]],
    constant TfDs2TailEmbedArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint H = a.hidden;
  const uint prev_id = min(OUT_TOKENS[tg * a.block_size + (a.step_s - 1u)], a.vocab - 1u);
  const device bfloat* src = FULL_EMBED + ulong(prev_id) * H;
  device bfloat* dst = EN_OUT + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(src[d]);
    l_ss = fma(v, v, l_ss);
  }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float inv_sh[1];
  if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_sh[0];
  for (uint d = tid; d < H; d += 256u) {
    dst[d] = bfloat(EMB_NORM[d] * (float(src[d]) * inv));
  }
}

struct TfDs2TailActArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint inter;
};

// Combine hoisted g_h/u_h [asks * (B-1), I] with step g_e/u_e [asks, I] -> act = bf16(silu(g) * u).
kernel void tf_dsv41_dspine2_tail_swiglu_act(
    const device bfloat* G_H [[buffer(0)]],
    const device bfloat* G_E [[buffer(1)]],
    const device bfloat* U_H [[buffer(2)]],
    const device bfloat* U_E [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant TfDs2TailActArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.inter || gid.y >= a.asks) return;
  const uint bm1 = a.block_size - 1u;
  const ulong h_idx = ulong(gid.y * bm1 + (a.step_s - 1u)) * a.inter + gid.x;
  const ulong e_idx = ulong(gid.y) * a.inter + gid.x;
  const float g = float(bfloat(float(G_H[h_idx]) + float(G_E[e_idx])));
  const float u = float(bfloat(float(U_H[h_idx]) + float(U_E[e_idx])));
  ACT[e_idx] = bfloat(tf_tl_silu(g) * u);
}

struct TfDs2TailCachedActArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint inter;
  uint vocab;
  uint pad;
};

// Cached Tail SwiGLU activation: reads precomputed rowwise-FP8 `GU_CODES [vocab, 2*I]` + `GU_SCALES [vocab, 2]`
// for `prev_id = OUT_TOKENS[j * B + (step_s - 1)]`, adds hoisted `G_H`/`U_H`, and writes `ACT = bf16(silu(g) * u)`.
// Replaces `tail_embed_norm` + `tail_gate_e` + `tail_up_e` (7 x 104 MB = 728 MB GEMVs -> 70 KB cache lookup!).
kernel void tf_dsv41_dspine2_tail_swiglu_cached(
    const device uint* OUT_TOKENS [[buffer(0)]],
    const device bfloat* G_H [[buffer(1)]],
    const device bfloat* U_H [[buffer(2)]],
    const device uchar* GU_CODES [[buffer(3)]],
    const device float* GU_SCALES [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant TfDs2TailCachedActArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint base = gid.x * 4u;
  if (base >= a.inter || gid.y >= a.asks) return;
  const uint bm1 = a.block_size - 1u;
  const uint prev_id = min(OUT_TOKENS[gid.y * a.block_size + (a.step_s - 1u)], a.vocab - 1u);
  const float g_sc = GU_SCALES[ulong(prev_id) * 2u];
  const float u_sc = GU_SCALES[ulong(prev_id) * 2u + 1u];
  const ulong h_row = ulong(gid.y * bm1 + (a.step_s - 1u)) * a.inter;
  const ulong e_row = ulong(gid.y) * a.inter;
  const ulong c_row = ulong(prev_id) * (2u * a.inter);

  if (base + 3u < a.inter) {
    const bfloat4 gh = *((const device bfloat4*)(G_H + h_row + base));
    const bfloat4 uh = *((const device bfloat4*)(U_H + h_row + base));
    const uchar4 gc = *((const device uchar4*)(GU_CODES + c_row + base));
    const uchar4 uc = *((const device uchar4*)(GU_CODES + c_row + a.inter + base));
    bfloat4 out;
    const float g0 = float(bfloat(fma(tf_tl_e4m3_val(gc.x), g_sc, float(gh.x))));
    const float u0 = float(bfloat(fma(tf_tl_e4m3_val(uc.x), u_sc, float(uh.x))));
    out.x = bfloat(tf_tl_silu(g0) * u0);
    const float g1 = float(bfloat(fma(tf_tl_e4m3_val(gc.y), g_sc, float(gh.y))));
    const float u1 = float(bfloat(fma(tf_tl_e4m3_val(uc.y), u_sc, float(uh.y))));
    out.y = bfloat(tf_tl_silu(g1) * u1);
    const float g2 = float(bfloat(fma(tf_tl_e4m3_val(gc.z), g_sc, float(gh.z))));
    const float u2 = float(bfloat(fma(tf_tl_e4m3_val(uc.z), u_sc, float(uh.z))));
    out.z = bfloat(tf_tl_silu(g2) * u2);
    const float g3 = float(bfloat(fma(tf_tl_e4m3_val(gc.w), g_sc, float(gh.w))));
    const float u3 = float(bfloat(fma(tf_tl_e4m3_val(uc.w), u_sc, float(uh.w))));
    out.w = bfloat(tf_tl_silu(g3) * u3);
    *((device bfloat4*)(ACT + e_row + base)) = out;
  } else {
    for (uint k = 0u; k < 4u && (base + k) < a.inter; ++k) {
      const uint col = base + k;
      const float g = float(bfloat(fma(tf_tl_e4m3_val(GU_CODES[c_row + col]), g_sc, float(G_H[h_row + col]))));
      const float u = float(bfloat(fma(tf_tl_e4m3_val(GU_CODES[c_row + a.inter + col]), u_sc, float(U_H[h_row + col]))));
      ACT[e_row + col] = bfloat(tf_tl_silu(g) * u);
    }
  }
}

struct TfDs2TailAlignArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint hidden;
  float tail_scale1;
  uint pad;
};

// Exact FP32 RMS re-alignment: m = bf16(h_base + tail_scales[1] * down_out); h_corr = bf16(m * (rms_base / rms_corr)).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_rms_align(
    const device bfloat* H_BASE [[buffer(0)]],   // [asks * B, H]
    const device bfloat* DOWN_OUT [[buffer(1)]], // [asks, H]
    const device float* RMS_BASE [[buffer(2)]],  // [asks * (B - 1)]
    device bfloat* H_CORR [[buffer(3)]],         // [asks, H]
    constant TfDs2TailAlignArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint H = a.hidden;
  const device bfloat* hb = H_BASE + ulong(tg * a.block_size + a.step_s) * H;
  const device bfloat* dn = DOWN_OUT + ulong(tg) * H;
  device bfloat* dst = H_CORR + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* hb4 = reinterpret_cast<const device bfloat4*>(hb);
    const device bfloat4* dn4 = reinterpret_cast<const device bfloat4*>(dn);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst);
    const bool reg_ok = (H4 <= 5u * 256u);
    bfloat4 loc0, loc1, loc2, loc3, loc4;
    uint iter = 0u;
    for (uint d4 = tid; d4 < H4; d4 += 256u, ++iter) {
      const bfloat4 mb = bfloat4(fma(float4(a.tail_scale1), float4(dn4[d4]), float4(hb4[d4])));
      const float4 mf = float4(mb);
      l_ss = fma(mf.x, mf.x, fma(mf.y, mf.y, fma(mf.z, mf.z, fma(mf.w, mf.w, l_ss))));
      if (reg_ok) {
        if (iter == 0u) loc0 = mb;
        else if (iter == 1u) loc1 = mb;
        else if (iter == 2u) loc2 = mb;
        else if (iter == 3u) loc3 = mb;
        else loc4 = mb;
      } else {
        dst4[d4] = mb;
      }
    }
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float ratio_sh[1];
    if (tid == 0u) {
      const float rms_corr = sqrt(max(t_ss / float(H), 1e-8f));
      const float rms_base = RMS_BASE[tg * (a.block_size - 1u) + (a.step_s - 1u)];
      ratio_sh[0] = rms_base / rms_corr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ratio = ratio_sh[0];
    if (reg_ok) {
      uint it = 0u;
      for (uint d4 = tid; d4 < H4; d4 += 256u, ++it) {
        const bfloat4 mb = (it == 0u) ? loc0 : (it == 1u ? loc1 : (it == 2u ? loc2 : (it == 3u ? loc3 : loc4)));
        dst4[d4] = bfloat4(float4(mb) * ratio);
      }
    } else {
      for (uint d4 = tid; d4 < H4; d4 += 256u) {
        dst4[d4] = bfloat4(float4(dst4[d4]) * ratio);
      }
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const bfloat mb = bfloat(fma(a.tail_scale1, float(dn[d]), float(hb[d])));
      dst[d] = mb;
      const float mf = float(mb);
      l_ss = fma(mf, mf, l_ss);
    }
    l_ss = simd_sum(l_ss);
    if (lane == 0u) sg_ss[sg] = l_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
    t_ss = simd_sum(t_ss);
    threadgroup float ratio_sh[1];
    if (tid == 0u) {
      const float rms_corr = sqrt(max(t_ss / float(H), 1e-8f));
      const float rms_base = RMS_BASE[tg * (a.block_size - 1u) + (a.step_s - 1u)];
      ratio_sh[0] = rms_base / rms_corr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ratio = ratio_sh[0];
    for (uint d = tid; d < H; d += 256u) {
      dst[d] = bfloat(float(dst[d]) * ratio);
    }
  }
}

struct TfDs2TailScoreArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint k_cand;
  uint hidden;
  uint vocab;
};

// Score K_cand candidate rows of BF16 lm_head against h_corr [asks, H] -> SCORES [asks, k_cand] fp32.
// Grid = ((k_cand + 7) / 8, asks), TG = (256, 1, 1) (8 simdgroups, 1 candidate per simdgroup, TG-cached h_corr).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_score_bf16(
    const device bfloat* H_CORR [[buffer(0)]],
    const device bfloat* LM_HEAD [[buffer(1)]],
    const device uint* CAND_IDS [[buffer(2)]], // [asks * B, k_cand]
    device float* SCORES [[buffer(3)]],        // [asks, k_cand]
    constant TfDs2TailScoreArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.y;
  if (j >= a.asks) return;
  const device bfloat* hc = H_CORR + ulong(j) * a.hidden;
  threadgroup bfloat sh_hc[5120];
  const bool use_sh = (a.hidden <= 5120u && (a.hidden & 3u) == 0u);
  if (use_sh) {
    const device bfloat4* hc4 = (const device bfloat4*)hc;
    threadgroup bfloat4* sh4 = (threadgroup bfloat4*)sh_hc;
    const uint h4 = a.hidden >> 2u;
    for (uint d = tid; d < h4; d += 256u) sh4[d] = hc4[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint ci = tg.x * 8u + sg;
  if (ci >= a.k_cand) return;
  const uint cid = min(CAND_IDS[ulong(j * a.block_size + a.step_s) * a.k_cand + ci], a.vocab - 1u);
  const device bfloat* w = LM_HEAD + ulong(cid) * a.hidden;
  float acc = 0.0f;
  if (use_sh) {
    const threadgroup bfloat4* sh4 = (const threadgroup bfloat4*)sh_hc;
    const device bfloat4* w4 = (const device bfloat4*)w;
    const uint h4 = a.hidden >> 2u;
    for (uint d = lane; d < h4; d += 32u) {
      const bfloat4 wv = w4[d];
      const bfloat4 hv = sh4[d];
      acc = fma(float(wv.x), float(hv.x), acc);
      acc = fma(float(wv.y), float(hv.y), acc);
      acc = fma(float(wv.z), float(hv.z), acc);
      acc = fma(float(wv.w), float(hv.w), acc);
    }
  } else if ((a.hidden & 3u) == 0u) {
    const device bfloat4* hc4 = (const device bfloat4*)hc;
    const device bfloat4* w4 = (const device bfloat4*)w;
    const uint h4 = a.hidden >> 2u;
    for (uint d = lane; d < h4; d += 32u) {
      const bfloat4 wv = w4[d];
      const bfloat4 hv = hc4[d];
      acc = fma(float(wv.x), float(hv.x), acc);
      acc = fma(float(wv.y), float(hv.y), acc);
      acc = fma(float(wv.z), float(hv.z), acc);
      acc = fma(float(wv.w), float(hv.w), acc);
    }
  } else {
    for (uint d = lane; d < a.hidden; d += 32u) {
      acc = fma(float(w[d]), float(hc[d]), acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) SCORES[ulong(j) * a.k_cand + ci] = acc;
}

// Same as above using Row-wise FP8 lm_head (codes [vocab, H] uchar + scales [vocab] float), TG-cached h_corr.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_score_fp8(
    const device bfloat* H_CORR [[buffer(0)]],
    const device uchar* LM_CODES [[buffer(1)]],
    const device float* LM_SCALES [[buffer(2)]],
    const device uint* CAND_IDS [[buffer(3)]], // [asks * B, k_cand]
    device float* SCORES [[buffer(4)]],        // [asks, k_cand]
    constant TfDs2TailScoreArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.y;
  if (j >= a.asks) return;
  const device bfloat* hc = H_CORR + ulong(j) * a.hidden;
  threadgroup bfloat sh_hc[5120];
  const bool use_sh = (a.hidden <= 5120u && (a.hidden & 3u) == 0u);
  if (use_sh) {
    const device bfloat4* hc4 = (const device bfloat4*)hc;
    threadgroup bfloat4* sh4 = (threadgroup bfloat4*)sh_hc;
    const uint h4 = a.hidden >> 2u;
    for (uint d = tid; d < h4; d += 256u) sh4[d] = hc4[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint ci = tg.x * 8u + sg;
  if (ci >= a.k_cand) return;
  const uint cid = min(CAND_IDS[ulong(j * a.block_size + a.step_s) * a.k_cand + ci], a.vocab - 1u);
  const device uchar* w = LM_CODES + ulong(cid) * a.hidden;
  float acc = 0.0f;
  if (use_sh) {
    const threadgroup bfloat4* sh4 = (const threadgroup bfloat4*)sh_hc;
    const device uchar4* w4 = (const device uchar4*)w;
    const uint h4 = a.hidden >> 2u;
    for (uint d = lane; d < h4; d += 32u) {
      const uchar4 wv = w4[d];
      const bfloat4 hv = sh4[d];
      acc = fma(tf_tl_e4m3_val(wv.x), float(hv.x), acc);
      acc = fma(tf_tl_e4m3_val(wv.y), float(hv.y), acc);
      acc = fma(tf_tl_e4m3_val(wv.z), float(hv.z), acc);
      acc = fma(tf_tl_e4m3_val(wv.w), float(hv.w), acc);
    }
  } else if ((a.hidden & 3u) == 0u) {
    const device bfloat4* hc4 = (const device bfloat4*)hc;
    const device uchar4* w4 = (const device uchar4*)w;
    const uint h4 = a.hidden >> 2u;
    for (uint d = lane; d < h4; d += 32u) {
      const uchar4 wv = w4[d];
      const bfloat4 hv = hc4[d];
      acc = fma(tf_tl_e4m3_val(wv.x), float(hv.x), acc);
      acc = fma(tf_tl_e4m3_val(wv.y), float(hv.y), acc);
      acc = fma(tf_tl_e4m3_val(wv.z), float(hv.z), acc);
      acc = fma(tf_tl_e4m3_val(wv.w), float(hv.w), acc);
    }
  } else {
    for (uint d = lane; d < a.hidden; d += 32u) {
      acc = fma(tf_tl_e4m3_val(w[d]), float(hc[d]), acc);
    }
  }
  acc = simd_sum(acc) * LM_SCALES[cid];
  if (lane == 0u) SCORES[ulong(j) * a.k_cand + ci] = acc;
}

struct TfDs2TailPickAsk {
  ulong seed;
  ulong pos0;
  float temp;
  uint sampled;
};

struct TfDs2TailPickArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint k_cand;
  float conf_scale_greedy;
  float conf_scale_sampled;
};

// Pick next draft token y_{step_s} from SCORES [asks, k_cand] using exact TensorFold keyed Gumbel-Max
// coupling (`tf_key_base` + `tf_key_mix` + `tf_key_gumbel` from `keyed.metal`, matching Target's
// `sampling.zig` / `early_filtered.metal` bit-for-bit!) + calibrated acceptance confidence.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_pick(
    const device float* SCORES [[buffer(0)]],   // [asks, k_cand] (for step_s == 0: pass1 s0_vals [asks * B, k_cand])
    const device uint* CAND_IDS [[buffer(1)]],  // [asks * B, k_cand]
    const device TfDs2TailPickAsk* PICK_ASKS [[buffer(2)]],
    device uint* OUT_TOKENS [[buffer(3)]],      // [asks * B]
    device float* OUT_CONF [[buffer(4)]],       // [asks * B]
    constant TfDs2TailPickArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint K = a.k_cand;
  const uint slot_row = tg * a.block_size + a.step_s;
  const device float* sc = SCORES + ulong(a.step_s == 0u ? slot_row : tg) * K;
  const device uint* cids = CAND_IDS + ulong(slot_row) * K;
  const TfDs2TailPickAsk pa = PICK_ASKS[tg];
  const bool do_sample = (pa.sampled != 0u && pa.temp > 1e-5f);
  const float inv_t = do_sample ? (1.0f / pa.temp) : 1.0f;
  const ulong key_base = do_sample ? tf_key_base(pa.seed, pa.pos0 + ulong(a.step_s)) : 0ul;

  // 1. Find winning candidate using exact `keyed.metal` Gumbel-Max coupling & tie-breaking (`tf_key_beats`).
  //    Scalar-register cache (eff0..eff3, zero stack alloca!) so K <= 1024 never recomputes Gumbel noise!
  threadgroup float sg_win_sc[8];
  threadgroup float sg_win_raw[8];
  threadgroup uint sg_win_ci[8];
  threadgroup uint sg_win_id[8];
  float l_win_sc = -INFINITY;
  float l_win_raw = -INFINITY;
  uint l_win_ci = 0u;
  uint l_win_id = 0xFFFFFFFFu;
  float eff0 = 0.0f, eff1 = 0.0f, eff2 = 0.0f, eff3 = 0.0f;
  uint loc_n = 0u;

  if (K <= 1024u) {
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint ci = k * 256u + tid;
      if (ci < K) {
        const float r = sc[ci];
        const uint cid = cids[ci];
        const float eff = do_sample ? (r * inv_t + tf_key_gumbel(tf_key_mix(key_base ^ ulong(cid)))) : r;
        if (k == 0u) eff0 = eff;
        else if (k == 1u) eff1 = eff;
        else if (k == 2u) eff2 = eff;
        else eff3 = eff;
        loc_n += 1u;
        if (eff > l_win_sc || (eff == l_win_sc && (r > l_win_raw || (r == l_win_raw && cid < l_win_id)))) {
          l_win_sc = eff;
          l_win_raw = r;
          l_win_ci = ci;
          l_win_id = cid;
        }
      }
    }
  } else {
    for (uint ci = tid; ci < K; ci += 256u) {
      const float r = sc[ci];
      const uint cid = cids[ci];
      const float eff = do_sample ? (r * inv_t + tf_key_gumbel(tf_key_mix(key_base ^ ulong(cid)))) : r;
      if (eff > l_win_sc || (eff == l_win_sc && (r > l_win_raw || (r == l_win_raw && cid < l_win_id)))) {
        l_win_sc = eff;
        l_win_raw = r;
        l_win_ci = ci;
        l_win_id = cid;
      }
    }
  }

  // Simdgroup argmax reduction matching `tf_key_beats`
  float w_sc = l_win_sc;
  float w_raw = l_win_raw;
  uint w_ci = l_win_ci;
  uint w_id = l_win_id;
  for (uint m = 16u; m > 0u; m >>= 1u) {
    const float osc = simd_shuffle_xor(w_sc, ushort(m));
    const float oraw = simd_shuffle_xor(w_raw, ushort(m));
    const uint oci = simd_shuffle_xor(w_ci, ushort(m));
    const uint oid = simd_shuffle_xor(w_id, ushort(m));
    if (osc > w_sc || (osc == w_sc && (oraw > w_raw || (oraw == w_raw && oid < w_id)))) {
      w_sc = osc;
      w_raw = oraw;
      w_ci = oci;
      w_id = oid;
    }
  }
  if (lane == 0u) {
    sg_win_sc[sg] = w_sc;
    sg_win_raw[sg] = w_raw;
    sg_win_ci[sg] = w_ci;
    sg_win_id[sg] = w_id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float win_sc_sh[1];
  threadgroup uint win_ci_sh[1];
  if (tid == 0u) {
    float bs = -INFINITY;
    float braw = -INFINITY;
    uint bci = 0u;
    uint bid = 0xFFFFFFFFu;
    for (uint s = 0; s < 8u; ++s) {
      if (sg_win_sc[s] > bs || (sg_win_sc[s] == bs && (sg_win_raw[s] > braw || (sg_win_raw[s] == braw && sg_win_id[s] < bid)))) {
        bs = sg_win_sc[s];
        braw = sg_win_raw[s];
        bci = sg_win_ci[s];
        bid = sg_win_id[s];
      }
    }
    win_sc_sh[0] = bs;
    win_ci_sh[0] = bci;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Acceptance probability calibration over the effective race margins `eff_j - eff_win`:
  //    - Greedy (T=0): `eff_j = r_j`, default scale 2.0 (`T_conf = 0.5`).
  //    - Coupled Gumbel-Max (T>0): `eff_j = r_j/T + g_j` shares exact Gumbel noise with Target,
  //      default scale 1.0 (configurable via `TF_DSV41_DSPINE2_CONF_SCALE`).
  const float conf_scale = do_sample ? (a.conf_scale_sampled > 0.0f ? a.conf_scale_sampled : 1.0f)
                                     : (a.conf_scale_greedy > 0.0f ? a.conf_scale_greedy : 2.0f);
  const float win_eff = win_sc_sh[0];
  float l_sum = 0.0f;
  if (K <= 1024u) {
    if (loc_n > 0u) l_sum += precise::exp((eff0 - win_eff) * conf_scale);
    if (loc_n > 1u) l_sum += precise::exp((eff1 - win_eff) * conf_scale);
    if (loc_n > 2u) l_sum += precise::exp((eff2 - win_eff) * conf_scale);
    if (loc_n > 3u) l_sum += precise::exp((eff3 - win_eff) * conf_scale);
  } else {
    for (uint ci = tid; ci < K; ci += 256u) {
      const float r = sc[ci];
      const uint cid = cids[ci];
      const float eff = do_sample ? (r * inv_t + tf_key_gumbel(tf_key_mix(key_base ^ ulong(cid)))) : r;
      l_sum += precise::exp((eff - win_eff) * conf_scale);
    }
  }
  l_sum = simd_sum(l_sum);
  if (lane == 0u) sg_win_raw[sg] = l_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total_sum = 0.0f;
    for (uint s = 0; s < 8u; ++s) total_sum += sg_win_raw[s];
    const uint chosen_ci = win_ci_sh[0];
    OUT_TOKENS[slot_row] = cids[chosen_ci];
    const float p = 1.0f / max(total_sum, 1.0f);
    OUT_CONF[slot_row] = clamp(p, 0.0f, 1.0f);
  }
}
