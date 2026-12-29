// DeepSeek-V4.1 DSpine2-b8 Pass-1 Exact Top-1024 Shortlist and Hoisted Tail Norm kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Order-preserving float -> sortable uint32 key (NaN -> 0; -0.0 canonicalized to +0.0 so -0.0 == +0.0 ties by ID).
inline uint tf_tl_f32_key(float v) {
  if (isnan(v)) return 0u;
  const uint raw = as_type<uint>(v);
  const uint b = (raw == 0x80000000u) ? 0u : raw;
  return ((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u);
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
  uint out_stride;
  uint out_col0;
  uint scale_stride;
  uint scale_col0;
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
  for (uint d = tid; d < D; d += 256u) l_max = max(l_max, fabs(float(src[d])));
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
  for (uint d = tid; d < D; d += 256u) dst[d] = tf_tl_e4m3_encode(clamp(float(src[d]) * inv, -448.0f, 448.0f));
}

struct TfDs2TopkArgs {
  uint rows;
  uint vocab;
  uint k_cand;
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
      val = (upper == dir_asc) ? max(val, other) : min(val, other);
    }
  }
  return val;
}

// Store one shortlist entry into TGSM hist[0..1023]/[1024..2047] (K <= 1024) or device dst (K > 1024).
__attribute__((always_inline)) inline void tf_tl_put_entry(
    bool tgsm_out, uint pos, uint id, float val,
    threadgroup atomic_uint* hist, device uint* dst_ids, device float* dst_vals) {
  if (tgsm_out) {
    atomic_store_explicit(&hist[pos], id, memory_order_relaxed);
    atomic_store_explicit(&hist[1024u + pos], as_type<uint>(val), memory_order_relaxed);
  } else {
    dst_ids[pos] = id;
    dst_vals[pos] = val;
  }
}

// Exact Top-K with Pigeonhole TGSM fast path, exact lowest-ID tie breaking, and TGSM shortlist/swap (zero device race).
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
  threadgroup uint sg_tmp[32];
  threadgroup uint sg_off_sh[32];
  threadgroup uint sg_pos[32];
  threadgroup uint lb_sh[1];
  threadgroup uint chunk_tot_sh[1];
  threadgroup uint prefix_key;
  threadgroup uint rem_k;
  threadgroup atomic_uint cand_cnt;
  threadgroup atomic_uint write_pos;
  threadgroup atomic_uint eq_cnt;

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
    if (lane == 15u) sg_tmp[sg] = sorted_m2;
    for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) { prefix_key = 0u; rem_k = K; atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint g_lb = simd_min(sg_tmp[lane]);
      if (lane == 0u) lb_sh[0] = g_lb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    if (tid == 0u) { lb_sh[0] = 0u; prefix_key = 0u; rem_k = K; atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint lb = lb_sh[0];

  if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint base = v4 << 2u;
      const uint k0 = tf_tl_f32_key(x.x);
      if (k0 >= lb) { atomic_fetch_add_explicit(&hist[k0 >> 21u], 1u, memory_order_relaxed); const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed); if (cp < kCandCap) { s_cand_id[cp] = base; s_cand_val[cp] = x.x; } }
      const uint k1 = tf_tl_f32_key(x.y);
      if (k1 >= lb) { atomic_fetch_add_explicit(&hist[k1 >> 21u], 1u, memory_order_relaxed); const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed); if (cp < kCandCap) { s_cand_id[cp] = base + 1u; s_cand_val[cp] = x.y; } }
      const uint k2 = tf_tl_f32_key(x.z);
      if (k2 >= lb) { atomic_fetch_add_explicit(&hist[k2 >> 21u], 1u, memory_order_relaxed); const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed); if (cp < kCandCap) { s_cand_id[cp] = base + 2u; s_cand_val[cp] = x.z; } }
      const uint k3 = tf_tl_f32_key(x.w);
      if (k3 >= lb) { atomic_fetch_add_explicit(&hist[k3 >> 21u], 1u, memory_order_relaxed); const uint cp = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed); if (cp < kCandCap) { s_cand_id[cp] = base + 3u; s_cand_val[cp] = x.w; } }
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
    uint need = rem_k, chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) { chosen = uint(b); break; }
      need -= cnt;
    }
    prefix_key = chosen << 21u;
    rem_k = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
  const bool in_tgsm = (n_cands <= kCandCap);

  for (uint i = tid; i < 2048u; i += 1024u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p1 = prefix_key;
  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const uint key = tf_tl_f32_key(s_cand_val[i]);
      if ((key & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint k0 = tf_tl_f32_key(x.x), k1 = tf_tl_f32_key(x.y), k2 = tf_tl_f32_key(x.z), k3 = tf_tl_f32_key(x.w);
      if ((k0 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k1 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k2 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
      if ((k3 & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(k3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const uint key = tf_tl_f32_key(row[v]);
      if ((key & 0xFFE00000u) == p1) atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint need = rem_k, chosen = 0u;
    for (int b = 2047; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) { chosen = uint(b); break; }
      need -= cnt;
    }
    prefix_key = p1 | (chosen << 10u);
    rem_k = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint p2 = prefix_key;
  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const uint key = tf_tl_f32_key(s_cand_val[i]);
      if ((key & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint k0 = tf_tl_f32_key(x.x), k1 = tf_tl_f32_key(x.y), k2 = tf_tl_f32_key(x.z), k3 = tf_tl_f32_key(x.w);
      if ((k0 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k1 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k1 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k2 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k2 & 0x3FFu], 1u, memory_order_relaxed);
      if ((k3 & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[k3 & 0x3FFu], 1u, memory_order_relaxed);
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const uint key = tf_tl_f32_key(row[v]);
      if ((key & 0xFFFFFC00u) == p2) atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint need = rem_k, chosen = 0u;
    for (int b = 1023; b >= 0; --b) {
      const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (cnt >= need) { chosen = uint(b); break; }
      need -= cnt;
    }
    prefix_key = p2 | chosen;
    rem_k = need;
    atomic_store_explicit(&write_pos, 0u, memory_order_relaxed);
    atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint thresh = prefix_key;
  const uint need_eq = rem_k;
  const bool tgsm_out = (K <= 1024u);

  if (in_tgsm) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const float val = s_cand_val[i];
      const uint key = tf_tl_f32_key(val);
      if (key > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) tf_tl_put_entry(tgsm_out, pos, s_cand_id[i], val, hist, dst_ids, dst_vals);
      } else if (key == thresh) {
        atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed);
      }
    }
  } else if ((V & 3u) == 0u) {
    const device float4* row4 = (const device float4*)row;
    const uint V4 = V >> 2u;
    for (uint v4 = tid; v4 < V4; v4 += 1024u) {
      const float4 x = row4[v4];
      const uint base = v4 << 2u;
      if (tf_tl_f32_key(x.x) > thresh) { const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed); if (pos < K) tf_tl_put_entry(tgsm_out, pos, base, x.x, hist, dst_ids, dst_vals); }
      if (tf_tl_f32_key(x.y) > thresh) { const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed); if (pos < K) tf_tl_put_entry(tgsm_out, pos, base + 1u, x.y, hist, dst_ids, dst_vals); }
      if (tf_tl_f32_key(x.z) > thresh) { const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed); if (pos < K) tf_tl_put_entry(tgsm_out, pos, base + 2u, x.z, hist, dst_ids, dst_vals); }
      if (tf_tl_f32_key(x.w) > thresh) { const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed); if (pos < K) tf_tl_put_entry(tgsm_out, pos, base + 3u, x.w, hist, dst_ids, dst_vals); }
    }
  } else {
    for (uint v = tid; v < V; v += 1024u) {
      const float val = row[v];
      if (tf_tl_f32_key(val) > thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) tf_tl_put_entry(tgsm_out, pos, v, val, hist, dst_ids, dst_vals);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_gt = atomic_load_explicit(&write_pos, memory_order_relaxed);
  const uint eq_total = atomic_load_explicit(&eq_cnt, memory_order_relaxed);

  // Fast path: when all tied candidates in TGSM fit inside need_eq (no tie overflow), emit directly from s_cand.
  if (in_tgsm && eq_total <= need_eq) {
    for (uint i = tid; i < n_cands; i += 1024u) {
      const float val = s_cand_val[i];
      if (tf_tl_f32_key(val) == thresh) {
        const uint pos = atomic_fetch_add_explicit(&write_pos, 1u, memory_order_relaxed);
        if (pos < K) tf_tl_put_entry(tgsm_out, pos, s_cand_id[i], val, hist, dst_ids, dst_vals);
      }
    }
  } else {
    // Deterministic ascending-ID prefix-sum chunk scan guarantees exact lowest-token-ID tie breaking on every tie.
    uint eq_found = 0u;
    for (uint base = 0u; base < V && eq_found < need_eq; base += 1024u) {
      const uint v = base + tid;
      float xv = 0.0f;
      uint is_eq = 0u;
      if (v < V) {
        xv = row[v];
        if (tf_tl_f32_key(xv) == thresh) is_eq = 1u;
      }
      const uint in_sg = simd_prefix_exclusive_sum(is_eq);
      const uint sg_tot = simd_sum(is_eq);
      if (lane == 0u) sg_tmp[sg] = sg_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint c = sg_tmp[lane];
        const uint pref = simd_prefix_exclusive_sum(c);
        sg_off_sh[lane] = pref;
        if (lane == 31u) chunk_tot_sh[0] = pref + c;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (is_eq != 0u) {
        const uint rank = eq_found + sg_off_sh[sg] + in_sg;
        if (rank < need_eq && (n_gt + rank) < K) {
          tf_tl_put_entry(tgsm_out, n_gt + rank, v, xv, hist, dst_ids, dst_vals);
        }
      }
      eq_found += chunk_tot_sh[0];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tgsm_out) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Exact argmax using sortable keys (lowest ID on ties, -0.0 == +0.0, and deterministic ID 0 on all-NaN).
  uint lk = 0u;
  uint lid = 0xFFFFFFFFu;
  uint lpos = 0u;
  for (uint i = tid; i < K; i += 1024u) {
    const uint id = tgsm_out ? atomic_load_explicit(&hist[i], memory_order_relaxed) : dst_ids[i];
    const float v = tgsm_out ? as_type<float>(atomic_load_explicit(&hist[1024u + i], memory_order_relaxed)) : dst_vals[i];
    const uint kv = tf_tl_f32_key(v);
    if (kv > lk || (kv == lk && id < lid)) {
      lk = kv;
      lid = id;
      lpos = i;
    }
  }
  for (uint m = 16u; m > 0u; m >>= 1u) {
    const uint ok = simd_shuffle_xor(lk, ushort(m));
    const uint oid = simd_shuffle_xor(lid, ushort(m));
    const uint opos = simd_shuffle_xor(lpos, ushort(m));
    if (ok > lk || (ok == lk && oid < lid)) { lk = ok; lid = oid; lpos = opos; }
  }
  if (lane == 0u) {
    sg_tmp[sg] = lk;
    sg_off_sh[sg] = lid;
    sg_pos[sg] = lpos;
  }
  if (tgsm_out) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
  if (tid == 0u && K > 0u) {
    uint bk = 0u;
    uint bid = 0xFFFFFFFFu;
    uint bp = 0u;
    for (uint s = 0u; s < 32u; ++s) {
      const uint sk = sg_tmp[s];
      const uint sid = sg_off_sh[s];
      if (sk > bk || (sk == bk && sid < bid)) { bk = sk; bid = sid; bp = sg_pos[s]; }
    }
    if (bp != 0u) {
      if (tgsm_out) {
        const uint id0 = atomic_load_explicit(&hist[0], memory_order_relaxed);
        const uint v0 = atomic_load_explicit(&hist[1024u], memory_order_relaxed);
        const uint idb = atomic_load_explicit(&hist[bp], memory_order_relaxed);
        const uint vb = atomic_load_explicit(&hist[1024u + bp], memory_order_relaxed);
        atomic_store_explicit(&hist[0], idb, memory_order_relaxed);
        atomic_store_explicit(&hist[1024u], vb, memory_order_relaxed);
        atomic_store_explicit(&hist[bp], id0, memory_order_relaxed);
        atomic_store_explicit(&hist[1024u + bp], v0, memory_order_relaxed);
      } else {
        const uint tmp_id = dst_ids[0];
        const float tmp_val = dst_vals[0];
        dst_ids[0] = dst_ids[bp];
        dst_vals[0] = dst_vals[bp];
        dst_ids[bp] = tmp_id;
        dst_vals[bp] = tmp_val;
      }
    }
  }
  if (tgsm_out) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < K) {
      dst_ids[tid] = atomic_load_explicit(&hist[tid], memory_order_relaxed);
      dst_vals[tid] = as_type<float>(atomic_load_explicit(&hist[1024u + tid], memory_order_relaxed));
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
    const device bfloat* H_BASE [[buffer(0)]],
    const device float* H_NORM [[buffer(1)]],
    device float* RMS_BASE [[buffer(2)]],
    device bfloat* HN_OUT [[buffer(3)]],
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
  for (uint d = tid; d < H; d += 256u) { const float v = float(src[d]); l_ss = fma(v, v, l_ss); }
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
  for (uint d = tid; d < H; d += 256u) dst[d] = bfloat(H_NORM[d] * (float(src[d]) * inv));
}

struct TfDs2TailEmbedArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint hidden;
  uint vocab;
  float eps;
};

// Gather E[out_tokens[j * B + (step_s - 1)]] and apply tail_embed_norm (eps = 1e-6) -> EN_OUT [asks, H].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_embed_norm(
    const device uint* OUT_TOKENS [[buffer(0)]],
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
  for (uint d = tid; d < H; d += 256u) { const float v = float(src[d]); l_ss = fma(v, v, l_ss); }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float inv_sh[1];
  if (tid == 0u) inv_sh[0] = rsqrt(t_ss / float(H) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = inv_sh[0];
  for (uint d = tid; d < H; d += 256u) dst[d] = bfloat(EMB_NORM[d] * (float(src[d]) * inv));
}
