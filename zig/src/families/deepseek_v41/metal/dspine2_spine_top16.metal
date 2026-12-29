// DeepSeek-V4.1 DSpine2-b8 Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine and ALiBi Prefix Attention kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_sp_t16_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

struct TfDs2Top16Args {
  uint asks;
  uint block_size;
  uint hidden;
  uint core_k;
  uint top_m;
  uint vocab;
  float beta;
  uint pad;
};

// Exact Top-16 over Core-8192 logits + sharp softmax soft-token expectation from emb_core + slot 0 E[x_a].
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_soft_emb(
    const device bfloat* LOGITS_CORE [[buffer(0)]],
    const device bfloat* EMB_CORE [[buffer(1)]],
    const device bfloat* FULL_EMBED [[buffer(2)]],
    const device uint* ANCHOR_IDS [[buffer(3)]],
    device bfloat* E_IN [[buffer(4)]],
    constant TfDs2Top16Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint B = a.block_size;
  const uint H = a.hidden;
  const uint j = tg / B;
  const uint s = tg % B;
  if (j >= a.asks) return;
  device bfloat* dst = E_IN + ulong(tg) * H;

  if (s == 0u) {
    const uint aid = min(ANCHOR_IDS[j], a.vocab - 1u);
    const device bfloat* src = FULL_EMBED + ulong(aid) * H;
    for (uint d = tid; d < H; d += 256u) dst[d] = src[d];
    return;
  }

  const uint snd_row = j * (B - 1u) + (s - 1u);
  const device bfloat* row = LOGITS_CORE + ulong(snd_row) * a.core_k;
  const uint top_m = min(a.top_m, 16u);

  float lval[16];
  uint lidx[16];
  for (uint m = 0; m < 16u; ++m) {
    lval[m] = -INFINITY;
    lidx[m] = 0xFFFFFFFFu;
  }
  for (uint col = tid; col < a.core_k; col += 256u) {
    const float v = float(row[col]);
    if (v > lval[top_m - 1u] || (v == lval[top_m - 1u] && col < lidx[top_m - 1u])) {
      uint pos = top_m - 1u;
      while (pos > 0u && (v > lval[pos - 1u] || (v == lval[pos - 1u] && col < lidx[pos - 1u]))) {
        lval[pos] = lval[pos - 1u];
        lidx[pos] = lidx[pos - 1u];
        pos -= 1u;
      }
      lval[pos] = v;
      lidx[pos] = col;
    }
  }

  threadgroup float red_v[256];
  threadgroup uint red_i[256];
  threadgroup float g_vals[16];
  threadgroup uint g_idxs[16];
  uint cursor = 0u;

  for (uint k = 0; k < top_m; ++k) {
    red_v[tid] = (cursor < top_m) ? lval[cursor] : -INFINITY;
    red_i[tid] = (cursor < top_m) ? lidx[cursor] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
      if (tid < stride) {
        const float rv = red_v[tid + stride];
        const uint ri = red_i[tid + stride];
        const float lv = red_v[tid];
        const uint li = red_i[tid];
        if (rv > lv || (rv == lv && ri < li)) {
          red_v[tid] = rv;
          red_i[tid] = ri;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint win_idx = red_i[0];
    if (tid == 0u) {
      g_vals[k] = red_v[0];
      g_idxs[k] = win_idx;
    }
    if (cursor < top_m && lidx[cursor] == win_idx) cursor += 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float p_top[16];
  if (tid == 0u) {
    float max_b = -INFINITY;
    for (uint k = 0; k < top_m; ++k) max_b = max(max_b, g_vals[k] * a.beta);
    float sum_e = 0.0f;
    for (uint k = 0; k < top_m; ++k) {
      const float e = precise::exp(g_vals[k] * a.beta - max_b);
      p_top[k] = e;
      sum_e += e;
    }
    const float inv = 1.0f / sum_e;
    for (uint k = 0; k < top_m; ++k) p_top[k] = float(bfloat(p_top[k] * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint d = tid; d < H; d += 256u) {
    float acc = 0.0f;
    for (uint k = 0; k < top_m; ++k) {
      acc = fma(p_top[k], float(EMB_CORE[ulong(g_idxs[k]) * H + d]), acc);
    }
    dst[d] = bfloat(acc);
  }
}

inline bool tf_sp_bf16_isnan(ushort bits) { return (bits & 0x7FFFu) > 0x7F80u; }

// Canonical order-preserving BF16 -> uint16 sortable key (-0.0 canonicalized to +0.0 so -0.0 == +0.0 ties by col).
inline ushort tf_sp_bf16_key(ushort bits) {
  const ushort b = (bits == 0x8000u) ? ushort(0u) : bits;
  return ((b & 0x8000u) != 0u) ? ushort(~b) : ushort(b ^ 0x8000u);
}

// Two-pass 16-bit BF16 radix Top-16 + sharp softmax over Core-8192 (exact lowest-col tie-breaking, zero allocas).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_select(
    const device bfloat* LOGITS_CORE [[buffer(0)]],
    device uint* OUT_IDX [[buffer(1)]],
    device float* OUT_PROB [[buffer(2)]],
    constant TfDs2Top16Args& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_snd = a.asks * (a.block_size - 1u);
  const uint top_m = min(a.top_m, 16u);
  if (tg >= total_snd || top_m == 0u) return;
  const device ushort* row = reinterpret_cast<const device ushort*>(LOGITS_CORE + ulong(tg) * a.core_k);
  const uint K = a.core_k;

  threadgroup atomic_uint hist[256];
  threadgroup uint sg_cnt[8];
  threadgroup uint g_idxs[16];
  threadgroup float g_vals[16];
  threadgroup ushort g_keys[16];
  threadgroup float ex_sh[16];
  threadgroup atomic_uint gt_cnt;
  threadgroup uint sh_meta[5];

  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint l_valid = 0u;
  if ((K & 3u) == 0u) {
    const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
    const uint K4 = K >> 2u;
    for (uint c4 = tid; c4 < K4; c4 += 256u) {
      const ushort4 v = row4[c4];
      if (!tf_sp_bf16_isnan(v.x)) { l_valid += 1u; atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.x) >> 8u], 1u, memory_order_relaxed); }
      if (!tf_sp_bf16_isnan(v.y)) { l_valid += 1u; atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.y) >> 8u], 1u, memory_order_relaxed); }
      if (!tf_sp_bf16_isnan(v.z)) { l_valid += 1u; atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.z) >> 8u], 1u, memory_order_relaxed); }
      if (!tf_sp_bf16_isnan(v.w)) { l_valid += 1u; atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(v.w) >> 8u], 1u, memory_order_relaxed); }
    }
  } else {
    for (uint col = tid; col < K; col += 256u) {
      const ushort b = row[col];
      if (!tf_sp_bf16_isnan(b)) {
        l_valid += 1u;
        atomic_fetch_add_explicit(&hist[tf_sp_bf16_key(b) >> 8u], 1u, memory_order_relaxed);
      }
    }
  }
  l_valid = simd_sum(l_valid);
  if (lane == 0u) sg_cnt[sg] = l_valid;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint tot = 0u;
    for (uint s = 0u; s < 8u; ++s) tot += sg_cnt[s];
    sh_meta[0] = tot;
    uint need = min(top_m, tot);
    uint chosen = 0u;
    if (need > 0u) {
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (cnt >= need) { chosen = uint(b); break; }
        need -= cnt;
      }
    }
    sh_meta[1] = chosen;
    sh_meta[2] = need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint want_valid = min(top_m, sh_meta[0]);
  const uint hi_thresh = sh_meta[1];

  if (want_valid > 0u) {
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 3u) == 0u) {
      const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
      const uint K4 = K >> 2u;
      for (uint c4 = tid; c4 < K4; c4 += 256u) {
        const ushort4 v = row4[c4];
        if (!tf_sp_bf16_isnan(v.x)) { const ushort k = tf_sp_bf16_key(v.x); if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed); }
        if (!tf_sp_bf16_isnan(v.y)) { const ushort k = tf_sp_bf16_key(v.y); if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed); }
        if (!tf_sp_bf16_isnan(v.z)) { const ushort k = tf_sp_bf16_key(v.z); if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed); }
        if (!tf_sp_bf16_isnan(v.w)) { const ushort k = tf_sp_bf16_key(v.w); if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed); }
      }
    } else {
      for (uint col = tid; col < K; col += 256u) {
        const ushort b = row[col];
        if (!tf_sp_bf16_isnan(b)) {
          const ushort k = tf_sp_bf16_key(b);
          if ((k >> 8u) == hi_thresh) atomic_fetch_add_explicit(&hist[k & 0xFFu], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint need = sh_meta[2];
      uint chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (cnt >= need) { chosen = uint(b); break; }
        need -= cnt;
      }
      sh_meta[3] = (hi_thresh << 8u) | chosen;
      sh_meta[4] = need;
      atomic_store_explicit(&gt_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort thresh16 = ushort(sh_meta[3]);
    const uint rem_eq = sh_meta[4];

    if ((K & 3u) == 0u) {
      const device ushort4* row4 = reinterpret_cast<const device ushort4*>(row);
      const uint K4 = K >> 2u;
      for (uint c4 = tid; c4 < K4; c4 += 256u) {
        const ushort4 v = row4[c4];
        const uint base = c4 << 2u;
        if (!tf_sp_bf16_isnan(v.x)) { const ushort k = tf_sp_bf16_key(v.x); if (k > thresh16) { const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed); if (p < want_valid) { g_idxs[p] = base; g_keys[p] = k; g_vals[p] = float(as_type<bfloat>(v.x)); } } }
        if (!tf_sp_bf16_isnan(v.y)) { const ushort k = tf_sp_bf16_key(v.y); if (k > thresh16) { const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed); if (p < want_valid) { g_idxs[p] = base + 1u; g_keys[p] = k; g_vals[p] = float(as_type<bfloat>(v.y)); } } }
        if (!tf_sp_bf16_isnan(v.z)) { const ushort k = tf_sp_bf16_key(v.z); if (k > thresh16) { const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed); if (p < want_valid) { g_idxs[p] = base + 2u; g_keys[p] = k; g_vals[p] = float(as_type<bfloat>(v.z)); } } }
        if (!tf_sp_bf16_isnan(v.w)) { const ushort k = tf_sp_bf16_key(v.w); if (k > thresh16) { const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed); if (p < want_valid) { g_idxs[p] = base + 3u; g_keys[p] = k; g_vals[p] = float(as_type<bfloat>(v.w)); } } }
      }
    } else {
      for (uint col = tid; col < K; col += 256u) {
        const ushort b = row[col];
        if (!tf_sp_bf16_isnan(b)) {
          const ushort k = tf_sp_bf16_key(b);
          if (k > thresh16) {
            const uint p = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (p < want_valid) { g_idxs[p] = col; g_keys[p] = k; g_vals[p] = float(as_type<bfloat>(b)); }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_gt = atomic_load_explicit(&gt_cnt, memory_order_relaxed);
    uint eq_found = 0u;
    for (uint base = 0u; base < K && eq_found < rem_eq; base += 256u) {
      const uint col = base + tid;
      uint is_eq = 0u;
      ushort b = 0u;
      if (col < K) {
        b = row[col];
        if (!tf_sp_bf16_isnan(b) && tf_sp_bf16_key(b) == thresh16) is_eq = 1u;
      }
      const uint in_sg = simd_prefix_exclusive_sum(is_eq);
      const uint sg_tot = simd_sum(is_eq);
      if (lane == 0u) sg_cnt[sg] = sg_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint sg_off = 0u;
      for (uint s = 0u; s < sg; ++s) sg_off += sg_cnt[s];
      uint chunk_tot = 0u;
      for (uint s = 0u; s < 8u; ++s) chunk_tot += sg_cnt[s];
      if (is_eq != 0u) {
        const uint rank = eq_found + sg_off + in_sg;
        if (rank < rem_eq && (n_gt + rank) < want_valid) {
          g_idxs[n_gt + rank] = col;
          g_keys[n_gt + rank] = thresh16;
          g_vals[n_gt + rank] = float(as_type<bfloat>(b));
        }
      }
      eq_found += chunk_tot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid == 0u) {
    for (uint k = want_valid; k < top_m; ++k) { g_idxs[k] = 0xFFFFFFFFu; g_keys[k] = 0u; g_vals[k] = -INFINITY; }
    for (uint i = 1u; i < want_valid; ++i) {
      const ushort kv = g_keys[i];
      const uint iv = g_idxs[i];
      const float vv = g_vals[i];
      uint pos = i;
      while (pos > 0u && (kv > g_keys[pos - 1u] || (kv == g_keys[pos - 1u] && iv < g_idxs[pos - 1u]))) {
        g_keys[pos] = g_keys[pos - 1u];
        g_idxs[pos] = g_idxs[pos - 1u];
        g_vals[pos] = g_vals[pos - 1u];
        pos -= 1u;
      }
      g_keys[pos] = kv;
      g_idxs[pos] = iv;
      g_vals[pos] = vv;
    }
    device uint* oi = OUT_IDX + ulong(tg) * 16u;
    device float* op = OUT_PROB + ulong(tg) * 16u;
    if (want_valid == 0u) {
      for (uint k = 0u; k < top_m; ++k) { oi[k] = 0xFFFFFFFFu; op[k] = 0.0f; }
    } else {
      float max_b = -INFINITY;
      for (uint k = 0u; k < want_valid; ++k) max_b = max(max_b, g_vals[k] * a.beta);
      float sum_e = 0.0f;
      for (uint k = 0u; k < want_valid; ++k) { ex_sh[k] = precise::exp(g_vals[k] * a.beta - max_b); sum_e += ex_sh[k]; }
      const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
      for (uint k = 0u; k < top_m; ++k) { oi[k] = g_idxs[k]; op[k] = (k < want_valid) ? float(bfloat(ex_sh[k] * inv)) : 0.0f; }
    }
  }
}

// Grid = ((H + 255) / 256, asks * B), TG = (256, 1, 1) -> 160 TGs across M3 Ultra cores with core_k bounds guard.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_gather(
    const device uint* TOP_IDX [[buffer(0)]],
    const device float* TOP_PROB [[buffer(1)]],
    const device bfloat* EMB_CORE [[buffer(2)]],
    const device bfloat* FULL_EMBED [[buffer(3)]],
    const device uint* ANCHOR_IDS [[buffer(4)]],
    device bfloat* E_IN [[buffer(5)]],
    constant TfDs2Top16Args& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tg.x * 256u + tid;
  const uint row = tg.y;
  const uint B = a.block_size;
  const uint H = a.hidden;
  const uint j = row / B;
  const uint s = row % B;
  if (j >= a.asks) return;
  if (s == 0u) {
    if (d < H) {
      const uint aid = min(ANCHOR_IDS[j], a.vocab - 1u);
      E_IN[ulong(row) * H + d] = FULL_EMBED[ulong(aid) * H + d];
    }
    return;
  }
  const uint snd_row = j * (B - 1u) + (s - 1u);
  const uint top_m = min(a.top_m, 16u);
  threadgroup uint s_idx[16];
  threadgroup float s_prob[16];
  if (tid < top_m) {
    s_idx[tid] = TOP_IDX[ulong(snd_row) * 16u + tid];
    s_prob[tid] = TOP_PROB[ulong(snd_row) * 16u + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d >= H) return;
  float acc = 0.0f;
  for (uint k = 0; k < top_m; ++k) {
    if (s_idx[k] < a.core_k) acc = fma(s_prob[k], float(EMB_CORE[ulong(s_idx[k]) * H + d]), acc);
  }
  E_IN[ulong(row) * H + d] = bfloat(acc);
}

struct TfDs2SpineAttnArgs {
  uint asks;
  uint block_size;
  uint spine_dim;
  uint num_heads;
  uint hop;
  float inv_sqrt_hd;
};

// 8-head causal ALiBi prefix attention over B slots + hop-1 gated recurrence (sigmoid(rec_gate_biases) * u_prev + msg).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dspine2_spine_alibi_attn(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device float* SLOPES [[buffer(3)]],
    const device float* REC_BIAS [[buffer(4)]],
    const device float* U_PREV [[buffer(5)]],
    device float* U_NEXT_F32 [[buffer(6)]],
    device bfloat* U_NEXT_BF16 [[buffer(7)]],
    constant TfDs2SpineAttnArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint hh = tg.x;
  const uint j = tg.y;
  const uint HD = a.spine_dim / a.num_heads;
  if (hh >= a.num_heads || j >= a.asks || tid >= HD) return;

  const uint B = a.block_size;
  const uint S = a.spine_dim;
  const uint col = hh * HD + tid;
  const float slope = SLOPES[hh];
  const uint nsg = (HD + 31u) >> 5u;

  float q_reg[16], k_reg[16], v_reg[16];
  for (uint s = 0; s < B; ++s) {
    const ulong off = ulong(j * B + s) * S + col;
    q_reg[s] = float(Q[off]);
    k_reg[s] = float(K[off]);
    v_reg[s] = float(V[off]);
  }

  threadgroup float sg_red[4];
  const float rg = (a.hop >= 1u) ? tf_sp_t16_sigmoid(REC_BIAS[col]) : 0.0f;

  for (uint qi = 0; qi < B; ++qi) {
    float sc[16];
    float max_sc = -INFINITY;
    for (uint ki = 0; ki <= qi; ++ki) {
      float dot = simd_sum(q_reg[qi] * k_reg[ki]);
      if (nsg > 1u) {
        if (lane == 0u) sg_red[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dot = 0.0f;
        for (uint u = 0u; u < nsg; ++u) dot += sg_red[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const float val = dot * a.inv_sqrt_hd - slope * float(qi - ki);
      sc[ki] = val;
      max_sc = max(max_sc, val);
    }
    float sum_e = 0.0f;
    for (uint ki = 0; ki <= qi; ++ki) {
      sc[ki] = precise::exp(sc[ki] - max_sc);
      sum_e += sc[ki];
    }
    const float inv_e = 1.0f / sum_e;
    float msg = 0.0f;
    for (uint ki = 0; ki <= qi; ++ki) msg = fma(sc[ki] * inv_e, v_reg[ki], msg);
    const ulong out_off = ulong(j * B + qi) * S + col;
    const float u_val = (a.hop >= 1u) ? fma(rg, U_PREV[out_off], msg) : msg;
    U_NEXT_F32[out_off] = u_val;
    U_NEXT_BF16[out_off] = bfloat(u_val);
  }
}
