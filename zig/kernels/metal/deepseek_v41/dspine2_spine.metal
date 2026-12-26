// DeepSeek-V4.1 DSpine2-b8 Aux-Hidden Fusion, Slot-0/Ctx Entry Fusion + 4-Stream Expand,
// and Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine + mHC Lift kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_sp_silu(float x) { return x / (1.0f + precise::exp(-x)); }
inline float tf_sp_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

struct TfDs2AuxGateArgs {
  uint rows;
  uint rank;
};

// prod = bf16(silu(a_lat) * sigmoid(g_lat + g_bias))
kernel void tf_dsv41_dspine2_aux_gate_silu(
    const device bfloat* A_LAT [[buffer(0)]],
    const device bfloat* G_LAT [[buffer(1)]],
    const device float* G_BIAS [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    constant TfDs2AuxGateArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.rank || gid.y >= a.rows) return;
  const ulong idx = ulong(gid.y) * a.rank + gid.x;
  const float av = float(A_LAT[idx]);
  const float gv = float(G_LAT[idx]) + G_BIAS[gid.x];
  OUT[idx] = bfloat(tf_sp_silu(av) * tf_sp_sigmoid(gv));
}

struct TfDs2ScaleAddArgs {
  uint count;
  float scale;
};

// out[i] = bf16(float(a[i]) + scale * float(b[i]))
kernel void tf_dsv41_dspine2_bf16_scale_add(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant TfDs2ScaleAddArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(fma(a.scale, float(B[gid]), float(A[gid])));
}

struct TfDs2ElemArgs {
  uint count;
};

// out[i] = bf16(silu(float(x[i])))
kernel void tf_dsv41_dspine2_silu(
    const device bfloat* X [[buffer(0)]],
    device bfloat* OUT [[buffer(1)]],
    constant TfDs2ElemArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(tf_sp_silu(float(X[gid])));
}

// out[i] = bf16(silu(float(g[i])) * float(d[i]))
kernel void tf_dsv41_dspine2_swiglu(
    const device bfloat* G [[buffer(0)]],
    const device bfloat* D [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant TfDs2ElemArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.count) return;
  OUT[gid] = bfloat(tf_sp_silu(float(G[gid])) * float(D[gid]));
}

struct TfDs2ConcatNormArgs {
  uint rows;
  uint hidden;
  uint has_valid_mask;
  float eps;
};

// Build [enorm(E[x_a]); valid * hnorm(h_prev)] [rows, 2*H] bf16 for mtp_fusion or ctx_slot_init.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_concat_eh_norm(
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [rows * B, H]
    const device bfloat* PREV_H [[buffer(1)]],     // [rows, H]
    const device float* ENORM [[buffer(2)]],       // [H]
    const device float* HNORM [[buffer(3)]],       // [H]
    const device uint* ANC_POS [[buffer(4)]],      // [rows]
    device bfloat* OUT_EH [[buffer(5)]],           // [rows, 2*H]
    constant TfDs2ConcatNormArgs& a [[buffer(6)]],
    constant uint& block_size [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint H = a.hidden;
  const device bfloat* e_row = RAW_EMBEDS + ulong(tg * block_size) * H;
  const device bfloat* h_row = PREV_H + ulong(tg) * H;
  device bfloat* dst = OUT_EH + ulong(tg) * (2u * H);

  threadgroup float ss_e[8];
  threadgroup float ss_h[8];
  float le = 0.0f, lh = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float ev = float(e_row[d]);
    const float hv = float(h_row[d]);
    le = fma(ev, ev, le);
    lh = fma(hv, hv, lh);
  }
  le = simd_sum(le);
  lh = simd_sum(lh);
  if (lane == 0u) {
    ss_e[sg] = le;
    ss_h[sg] = lh;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float te = (tid < 8u) ? ss_e[tid] : 0.0f;
  float th = (tid < 8u) ? ss_h[tid] : 0.0f;
  te = simd_sum(te);
  th = simd_sum(th);
  threadgroup float inv_sh[2];
  if (tid == 0u) {
    inv_sh[0] = rsqrt(te / float(H) + a.eps);
    inv_sh[1] = rsqrt(th / float(H) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_e = inv_sh[0];
  const float inv_h = inv_sh[1];
  const bool valid = (a.has_valid_mask == 0u) || (ANC_POS[tg] > 0u);

  for (uint d = tid; d < H; d += 256u) {
    dst[d] = bfloat(ENORM[d] * (float(e_row[d]) * inv_e));
    dst[H + d] = valid ? bfloat(HNORM[d] * (float(h_row[d]) * inv_h)) : bfloat(0.0f);
  }
}

struct TfDs2EntryArgs {
  uint asks;
  uint block_size;
  uint hidden;
  uint hc_mult;
  uint has_mtp;
  uint has_slot_embed;
  uint has_ctx_init;
  uint pad;
};

// Slot-0 MTP fusion + SlotEmbedOnly (fused_rms) + ContextAwareSlotInit (raw_rms) + 4-stream mHC expansion.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_entry_fuse_expand(
    const device bfloat* RAW_EMBEDS [[buffer(0)]], // [asks * B, H]
    const device bfloat* MTP_PROJ [[buffer(1)]],   // [asks, H]
    const device float* MTP_GATE [[buffer(2)]],    // [H]
    const device bfloat* SLOT_EMBED [[buffer(3)]], // [H, B - 1]
    const device bfloat* CTX_DELTAS [[buffer(4)]], // [asks, B - 1, H]
    const device uint* ANC_POS [[buffer(5)]],      // [asks]
    device bfloat* STREAMS [[buffer(6)]],          // [asks * B, 4, H]
    device float* PRES [[buffer(7)]],              // [asks * B, 4]
    constant TfDs2EntryArgs& a [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.asks) return;
  const uint H = a.hidden;
  const uint B = a.block_size;
  const uint M = a.hc_mult;
  const bool valid = ANC_POS[tg] > 0u;
  const device bfloat* raw0 = RAW_EMBEDS + ulong(tg * B) * H;
  const device bfloat* mp = MTP_PROJ + ulong(tg) * H;

  threadgroup float ss_raw[8];
  threadgroup float ss_fused[8];
  float l_raw = 0.0f, l_fused = 0.0f;

  // Step 1: compute slot0_fused, accumulate raw_rms and fused_rms, write slot 0 across M streams
  for (uint d = tid; d < H; d += 256u) {
    const float r0 = float(raw0[d]);
    l_raw = fma(r0, r0, l_raw);
    float f0 = r0;
    if (a.has_mtp != 0u && valid) {
      const float delta = float(bfloat(float(mp[d]) * MTP_GATE[d]));
      f0 = float(bfloat(r0 + delta));
    }
    l_fused = fma(f0, f0, l_fused);
    const bfloat f0_b = bfloat(f0);
    for (uint m = 0; m < M; ++m) {
      STREAMS[(ulong(tg * B) * M + m) * H + d] = f0_b;
    }
  }
  l_raw = simd_sum(l_raw);
  l_fused = simd_sum(l_fused);
  if (lane == 0u) {
    ss_raw[sg] = l_raw;
    ss_fused[sg] = l_fused;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tr = (tid < 8u) ? ss_raw[tid] : 0.0f;
  float tf = (tid < 8u) ? ss_fused[tid] : 0.0f;
  tr = simd_sum(tr);
  tf = simd_sum(tf);
  threadgroup float rms_sh[2];
  if (tid == 0u) {
    rms_sh[0] = sqrt(max(tr / float(H), 1e-6f));
    rms_sh[1] = sqrt(max(tf / float(H), 1e-6f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float raw_rms = rms_sh[0];
  const float fused_rms = rms_sh[1];

  // Step 2: write slots 1..B-1 with fused_rms * slot_embed + raw_rms * ctx_deltas
  for (uint s = 1u; s < B; ++s) {
    const device bfloat* base_in = RAW_EMBEDS + ulong(tg * B + s) * H;
    const device bfloat* cd = CTX_DELTAS + ulong(tg * (B - 1u) + (s - 1u)) * H;
    for (uint d = tid; d < H; d += 256u) {
      float v = float(base_in[d]);
      if (a.has_slot_embed != 0u) {
        const float se = float(SLOT_EMBED[ulong(d) * (B - 1u) + (s - 1u)]);
        v = float(bfloat(fma(fused_rms, se, v)));
      }
      if (a.has_ctx_init != 0u) {
        v = float(bfloat(fma(raw_rms, float(cd[d]), v)));
      }
      const bfloat vb = bfloat(v);
      for (uint m = 0; m < M; ++m) {
        STREAMS[(ulong(tg * B + s) * M + m) * H + d] = vb;
      }
    }
  }

  // Step 3: initialize one-hot pre_mix [1, 0, 0, 0] for all B slots
  if (tid < B * M) {
    const uint s = tid / M;
    const uint m = tid % M;
    PRES[(tg * B + s) * M + m] = (m == 0u) ? 1.0f : 0.0f;
  }
}

struct TfDs2Top16Args {
  uint asks;
  uint block_size; // B (8)
  uint hidden;     // H (5120)
  uint core_k;     // 8192
  uint top_m;      // 16
  uint vocab;      // 129280
  float beta;      // 0.5 + 11.5 * sigmoid(raw_inv_temp[hop])
  uint pad;
};

// Exact Top-16 over Core-8192 logits + sharp softmax soft-token expectation from emb_core + slot 0 E[x_a].
// Dispatched with grid.x = asks * block_size: slot 0 copies E[anchor], slots 1..B-1 run Top-16 soft-emb.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_soft_emb(
    const device bfloat* LOGITS_CORE [[buffer(0)]], // [asks * (B - 1), core_k]
    const device bfloat* EMB_CORE [[buffer(1)]],    // [core_k, H]
    const device bfloat* FULL_EMBED [[buffer(2)]],  // [vocab, H]
    const device uint* ANCHOR_IDS [[buffer(3)]],    // [asks]
    device bfloat* E_IN [[buffer(4)]],              // [asks * B, H]
    constant TfDs2Top16Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint B = a.block_size;
  const uint H = a.hidden;
  const uint j = tg / B;
  const uint s = tg % B;
  if (j >= a.asks) return;
  device bfloat* dst = E_IN + ulong(tg) * H;

  // Slot 0: exact frozen anchor embedding E[x_a]
  if (s == 0u) {
    const uint aid = min(ANCHOR_IDS[j], a.vocab - 1u);
    const device bfloat* src = FULL_EMBED + ulong(aid) * H;
    for (uint d = tid; d < H; d += 256u) dst[d] = src[d];
    return;
  }

  // Slots 1..B-1: sender index is (s - 1)
  const uint snd_row = j * (B - 1u) + (s - 1u);
  const device bfloat* row = LOGITS_CORE + ulong(snd_row) * a.core_k;
  const uint top_m = min(a.top_m, 16u);

  // Per-thread local top-16 insertion (each thread scans core_k / 256 = 32 entries)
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

  // Store best candidate per thread iteratively across top_m rounds (16 rounds x 256-thread max reduction!)
  // Guaranteed 100% exact global Top-16 with deterministic lowest-index tie-breaking in ~2 us!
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

  // Sharp softmax over Top-16 -> BF16 probabilities (matching runtime.py:630)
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
    for (uint k = 0; k < top_m; ++k) {
      p_top[k] = float(bfloat(p_top[k] * inv));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Weighted gather from EMB_CORE -> E_IN
  for (uint d = tid; d < H; d += 256u) {
    float acc = 0.0f;
    for (uint k = 0; k < top_m; ++k) {
      acc = fma(p_top[k], float(EMB_CORE[ulong(g_idxs[k]) * H + d]), acc);
    }
    dst[d] = bfloat(acc);
  }
}

// Fast 2-stage Top-16 soft-token expectation:
//   Stage A (`top16_select`): SIMD-accelerated Top-16 + sharp softmax over Core-8192 (16 barriers instead of 128!).
//   Stage B (`top16_gather`): 160-TG parallel weighted gather across all 80 M3 Ultra cores!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_select(
    const device bfloat* LOGITS_CORE [[buffer(0)]], // [asks * (B - 1), core_k]
    device uint* OUT_IDX [[buffer(1)]],             // [asks * (B - 1), 16]
    device float* OUT_PROB [[buffer(2)]],           // [asks * (B - 1), 16]
    constant TfDs2Top16Args& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_snd = a.asks * (a.block_size - 1u);
  if (tg >= total_snd) return;
  const device bfloat* row = LOGITS_CORE + ulong(tg) * a.core_k;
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

  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  threadgroup float g_vals[16];
  threadgroup uint g_idxs[16];
  threadgroup uint win_sh[1];
  uint cursor = 0u;

  for (uint k = 0; k < top_m; ++k) {
    float v = (cursor < top_m) ? lval[cursor] : -INFINITY;
    uint idx = (cursor < top_m) ? lidx[cursor] : 0xFFFFFFFFu;
    for (uint m = 16u; m > 0u; m >>= 1u) {
      const float ov = simd_shuffle_xor(v, ushort(m));
      const uint oi = simd_shuffle_xor(idx, ushort(m));
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0u) {
      sg_v[sg] = v;
      sg_i[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float bv = -INFINITY;
      uint bi = 0xFFFFFFFFu;
      for (uint s = 0u; s < 8u; ++s) {
        if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) {
          bv = sg_v[s];
          bi = sg_i[s];
        }
      }
      g_vals[k] = bv;
      g_idxs[k] = bi;
      win_sh[0] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cursor < top_m && lidx[cursor] == win_sh[0]) cursor += 1u;
  }

  if (tid == 0u) {
    float max_b = -INFINITY;
    for (uint k = 0; k < top_m; ++k) max_b = max(max_b, g_vals[k] * a.beta);
    float sum_e = 0.0f;
    float ex[16];
    for (uint k = 0; k < top_m; ++k) {
      ex[k] = precise::exp(g_vals[k] * a.beta - max_b);
      sum_e += ex[k];
    }
    const float inv = 1.0f / sum_e;
    device uint* oi = OUT_IDX + ulong(tg) * 16u;
    device float* op = OUT_PROB + ulong(tg) * 16u;
    for (uint k = 0; k < top_m; ++k) {
      oi[k] = g_idxs[k];
      op[k] = float(bfloat(ex[k] * inv));
    }
  }
}

// Grid = ((H + 255) / 256, asks * B), TG = (256, 1, 1) -> 160 TGs across all M3 Ultra GPU cores!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_top16_gather(
    const device uint* TOP_IDX [[buffer(0)]],       // [asks * (B - 1), 16]
    const device float* TOP_PROB [[buffer(1)]],     // [asks * (B - 1), 16]
    const device bfloat* EMB_CORE [[buffer(2)]],    // [core_k, H]
    const device bfloat* FULL_EMBED [[buffer(3)]],  // [vocab, H]
    const device uint* ANCHOR_IDS [[buffer(4)]],    // [asks]
    device bfloat* E_IN [[buffer(5)]],              // [asks * B, H]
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
    acc = fma(s_prob[k], float(EMB_CORE[ulong(s_idx[k]) * H + d]), acc);
  }
  E_IN[ulong(row) * H + d] = bfloat(acc);
}

struct TfDs2SpineAttnArgs {
  uint asks;
  uint block_size; // B (8)
  uint spine_dim;  // 512
  uint num_heads;  // 8
  uint hop;        // 0 or 1
  float inv_sqrt_hd;
};

// 8-head causal ALiBi prefix attention over B slots + hop-1 gated recurrence (sigmoid(rec_gate_biases) * u_prev + msg).
// Dispatched with grid = (num_heads, asks), TG = (head_dim, 1, 1) (64 threads -> 2 simdgroups, SIMD-reduced).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_dspine2_spine_alibi_attn(
    const device bfloat* Q [[buffer(0)]],       // [asks * B, S]
    const device bfloat* K [[buffer(1)]],       // [asks * B, S]
    const device bfloat* V [[buffer(2)]],       // [asks * B, S]
    const device float* SLOPES [[buffer(3)]],   // [num_heads]
    const device float* REC_BIAS [[buffer(4)]], // [S]
    const device float* U_PREV [[buffer(5)]],   // [asks * B, S] (read when hop >= 1)
    device float* U_NEXT_F32 [[buffer(6)]],     // [asks * B, S]
    device bfloat* U_NEXT_BF16 [[buffer(7)]],   // [asks * B, S]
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

  // Load Q, K and V for all B slots for this head's dim `tid` into registers (B <= 16)
  float q_reg[16], k_reg[16], v_reg[16];
  for (uint s = 0; s < B; ++s) {
    const ulong off = ulong(j * B + s) * S + col;
    q_reg[s] = float(Q[off]);
    k_reg[s] = float(K[off]);
    v_reg[s] = float(V[off]);
  }

  threadgroup float sg_red[4];
  const float rg = (a.hop >= 1u) ? tf_sp_sigmoid(REC_BIAS[col]) : 0.0f;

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
    for (uint ki = 0; ki <= qi; ++ki) {
      msg = fma(sc[ki] * inv_e, v_reg[ki], msg);
    }
    const ulong out_off = ulong(j * B + qi) * S + col;
    const float u_val = (a.hop >= 1u) ? fma(rg, U_PREV[out_off], msg) : msg;
    U_NEXT_F32[out_off] = u_val;
    U_NEXT_BF16[out_off] = bfloat(u_val);
  }
}

struct TfDs2SpineLiftArgs {
  uint rows;
  uint block_size;
  uint hidden;
  uint hc_mult;
  uint protect_slot0;
  float write_scale;
};

// RMS-scaled Spine residual writeback lifted into 4-stream mHC:
// delta = bf16(rms_h * write_scale * write_out), streams[r, m, d] += delta / max(sum(pre_mix[r]), 1e-6).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_spine_write_lift(
    const device bfloat* H_PRE [[buffer(0)]],     // [rows, H]
    const device bfloat* WRITE_OUT [[buffer(1)]], // [rows, H]
    const device float* PRE_MIX [[buffer(2)]],    // [rows, hc_mult]
    device bfloat* STREAMS [[buffer(3)]],         // [rows, hc_mult, H] (updated in place)
    constant TfDs2SpineLiftArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  if (a.protect_slot0 != 0u && (tg % a.block_size) == 0u) return;

  const uint H = a.hidden;
  const uint M = a.hc_mult;
  const device bfloat* hp = H_PRE + ulong(tg) * H;
  const device bfloat* wo = WRITE_OUT + ulong(tg) * H;

  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const float v = float(hp[d]);
    l_ss = fma(v, v, l_ss);
  }
  l_ss = simd_sum(l_ss);
  if (lane == 0u) sg_ss[sg] = l_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  t_ss = simd_sum(t_ss);
  threadgroup float sh[2];
  if (tid == 0u) {
    sh[0] = sqrt(max(t_ss / float(H), 1e-6f));
    float psum = 0.0f;
    for (uint m = 0; m < M; ++m) psum += PRE_MIX[tg * M + m];
    sh[1] = 1.0f / max(psum, 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rms_h = sh[0];
  const float inv_denom = sh[1];

  for (uint d = tid; d < H; d += 256u) {
    const float delta_bf16 = float(bfloat(rms_h * a.write_scale * float(wo[d])));
    const float lift = delta_bf16 * inv_denom;
    for (uint m = 0; m < M; ++m) {
      const ulong idx = (ulong(tg) * M + m) * H + d;
      STREAMS[idx] = bfloat(float(STREAMS[idx]) + lift);
    }
  }
}
