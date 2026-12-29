// DeepSeek-V4.1 DSpine2-b8 Shared-KV Online Flash-MQA, union_l32_l36, and Hybrid Own-SWA Residual kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#define TF_DS2_D 512u
#define TF_DS2_NEG (-1e30f)

struct TfDs2UnionArgs {
  uint rows;
  uint base_k;  // 512 (L36)
  uint aux_k;   // 512 (L32)
  uint out_k;   // 768 (sparse_topk)
};

// Lock-free open-addressed hash table + parallel prefix-sum order-preserving union_l32_l36:
// keeps all L36 slots, appends first novel (>=0 and not in L36) from L32 in exact original order, pads -1.
inline void tf_ds2_union_impl(
    const device int* row36,
    const device int* row32,
    device int* out_a,
    device int* out_b,
    bool write_b,
    constant TfDs2UnionArgs& a,
    threadgroup atomic_uint* htab,
    threadgroup uchar* novel,
    threadgroup uint* sg_cnt,
    uint tid,
    uint sg,
    uint lane) {
  for (uint i = tid; i < 1024u; i += 256u) {
    atomic_store_explicit(&htab[i], 0xFFFFFFFFu, memory_order_relaxed);
  }
  const uint copy_base = min(a.base_k, a.out_k);
  for (uint i = tid; i < copy_base; i += 256u) {
    const int v = row36[i];
    out_a[i] = v;
    if (write_b) out_b[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.out_k <= a.base_k) return;

  const uint check_base = min(a.base_k, 512u);
  const uint check_aux = min(a.aux_k, 512u);
  for (uint i = tid; i < check_base; i += 256u) {
    const int v = row36[i];
    if (v >= 0) {
      const uint uv = uint(v);
      uint slot = (uv * 2654435761u) >> 22u;
      for (uint probe = 0u; probe < 1024u;) {
        uint expected = 0xFFFFFFFFu;
        if (atomic_compare_exchange_weak_explicit(
                &htab[slot], &expected, uv, memory_order_relaxed, memory_order_relaxed)) {
          break;
        }
        if (expected == uv) break;
        if (expected == 0xFFFFFFFFu) continue;
        slot = (slot + 1u) & 1023u;
        ++probe;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < check_aux; i += 256u) {
    const int c = row32[i];
    uchar is_nov = (c >= 0) ? 1u : 0u;
    if (is_nov != 0u) {
      const uint uc = uint(c);
      uint slot = (uc * 2654435761u) >> 22u;
      for (uint probe = 0u; probe < 1024u; ++probe) {
        const uint cur = atomic_load_explicit(&htab[slot], memory_order_relaxed);
        if (cur == uc) {
          is_nov = 0u;
          break;
        }
        if (cur == 0xFFFFFFFFu) break;
        slot = (slot + 1u) & 1023u;
      }
    }
    novel[i] = is_nov;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Two-chunk 256-thread parallel prefix sum & scatter (0 serial loops, exact ascending order).
  uint base_pos = a.base_k;
  for (uint chunk = 0u; chunk < 2u; ++chunk) {
    const uint idx = chunk * 256u + tid;
    const uint f = (idx < check_aux) ? uint(novel[idx]) : 0u;
    const uint in_sg = simd_prefix_exclusive_sum(f);
    const uint sg_tot = simd_sum(f);
    if (lane == 0u) sg_cnt[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off += sg_cnt[s];
    uint chunk_tot = 0u;
    for (uint s = 0u; s < 8u; ++s) chunk_tot += sg_cnt[s];
    if (f != 0u) {
      const uint pos = base_pos + sg_off + in_sg;
      if (pos < a.out_k) {
        const int v = row32[idx];
        out_a[pos] = v;
        if (write_b) out_b[pos] = v;
      }
    }
    base_pos += chunk_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint written = min(base_pos, a.out_k);
  for (uint pos = written + tid; pos < a.out_k; pos += 256u) {
    out_a[pos] = -1;
    if (write_b) out_b[pos] = -1;
  }
}

// Order-preserving union_l32_l36: keep all L36 slots, append first novel (>=0 and not in L36) from L32, pad -1.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_union_l32_l36(
    const device int* L36 [[buffer(0)]],
    const device int* L32 [[buffer(1)]],
    device int* OUT [[buffer(2)]],
    constant TfDs2UnionArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  threadgroup atomic_uint htab[1024];
  threadgroup uchar novel[512];
  threadgroup uint sg_cnt[8];
  const device int* row36 = L36 + ulong(tg) * a.base_k;
  const device int* row32 = L32 + ulong(tg) * a.aux_k;
  device int* dst = OUT + ulong(tg) * a.out_k;
  tf_ds2_union_impl(row36, row32, dst, dst, false, a, htab, novel, sg_cnt, tid, sg, lane);
}

inline float tf_ds2_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

inline int tf_ds2_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_ds2_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}

inline float tf_ds2_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

struct TfDs2SwaCommitArgs {
  uint rows;
  uint head_dim;
  uint rope_dim;
  uint tgt_win_slots;
  uint own_window;
  uint own_slot_base;
  uint mode;      // 1 = residual (add target SWA KV), 2 = replace (block-32 FP8 round-trip)
  uint positions; // max RoPE positions
  float eps;
  uint pad;
};

// Stage Own-SWA KV commit: kv_norm -> (* swa_gate if residual) -> compressed YaRN RoPE -> (+ target SWA if residual) -> own ring.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_swa_commit(
    const device bfloat* K_RAW [[buffer(0)]],
    const device float* KV_NORM [[buffer(1)]],
    const device float* SWA_GATE [[buffer(2)]],
    const device float* CS [[buffer(3)]],
    const device int* POS [[buffer(4)]],
    const device bfloat* TGT_WIN [[buffer(5)]],
    device bfloat* OWN_RING [[buffer(6)]],
    constant TfDs2SwaCommitArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows) return;
  const uint D = a.head_dim;
  const device bfloat* src = K_RAW + ulong(tg) * D;
  threadgroup float sg_ss[8];
  threadgroup float kbuf[TF_DS2_D];

  float local_ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    const float v = float(src[d]);
    local_ss = fma(v, v, local_ss);
  }
  local_ss = simd_sum(local_ss);
  if (lane == 0u) sg_ss[sg] = local_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_ss = 0.0f;
  if (tid < 8u) total_ss = sg_ss[tid];
  total_ss = simd_sum(total_ss);
  threadgroup float inv_rms_sh[1];
  if (tid == 0u) inv_rms_sh[0] = rsqrt(total_ss / float(D) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = inv_rms_sh[0];

  for (uint d = tid; d < D; d += 256u) {
    float v = float(bfloat(KV_NORM[d] * (float(src[d]) * inv_rms)));
    if (a.mode == 1u) {
      v = float(bfloat(v * SWA_GATE[d]));
    }
    kbuf[d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int raw_pos = POS[tg];
  const uint pos = raw_pos < 0 ? 0u : min(uint(raw_pos), a.positions - 1u);
  const uint rd = a.rope_dim;
  const uint half_rd = rd / 2u;
  if (tid < half_rd) {
    const uint base = D - rd + 2u * tid;
    const float re = kbuf[base];
    const float im = kbuf[base + 1u];
    const device float* cs = CS + ulong(pos) * rd;
    const float c = cs[tid];
    const float s = cs[half_rd + tid];
    kbuf[base] = float(bfloat(fma(re, c, -(im * s))));
    kbuf[base + 1u] = float(bfloat(fma(re, s, im * c)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.mode == 2u) {
    // Block-32 FP8 cache quantization in replace mode
    const uint blk = tid / 32u;
    const uint lane32 = tid & 31u;
    for (uint b = blk; b * 32u < D; b += 8u) {
      const uint idx = b * 32u + lane32;
      const float v = idx < D ? kbuf[idx] : 0.0f;
      const float amax = simd_max(fabs(v));
      const int ex = tf_ds2_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
      const float inv_s = tf_ds2_pow2(-ex);
      const float sc = tf_ds2_pow2(ex);
      if (idx < D) {
        const float q = tf_ds2_e4m3v(tf_ds2_e4m3(min(fabs(v) * inv_s, 448.0f))) * sc;
        kbuf[idx] = float(bfloat(signbit(v) ? -q : q));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint dst_row = a.own_slot_base + (pos % a.own_window);
  device bfloat* dst = OWN_RING + ulong(dst_row) * D;
  const device bfloat* tgt = TGT_WIN + ulong(pos % a.tgt_win_slots) * D;
  for (uint d = tid; d < D; d += 256u) {
    const float kv = kbuf[d];
    dst[d] = (a.mode == 1u) ? bfloat(float(tgt[d]) + kv) : bfloat(kv);
  }
}

// Dynamic-length variant of `swa_commit` for behind-verify chaining: only commits rows `tg <= RESULT[0]` (`acc`).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_swa_commit_dyn(
    const device bfloat* K_RAW [[buffer(0)]],
    const device float* KV_NORM [[buffer(1)]],
    const device float* SWA_GATE [[buffer(2)]],
    const device float* CS [[buffer(3)]],
    const device int* POS [[buffer(4)]],
    const device bfloat* TGT_WIN [[buffer(5)]],
    device bfloat* OWN_RING [[buffer(6)]],
    constant TfDs2SwaCommitArgs& a [[buffer(7)]],
    const device uint* RESULT [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg >= a.rows || tg > RESULT[0]) return;
  const uint D = a.head_dim;
  const device bfloat* src = K_RAW + ulong(tg) * D;
  threadgroup float sg_ss[8];
  threadgroup float kbuf[TF_DS2_D];

  float local_ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    const float v = float(src[d]);
    local_ss = fma(v, v, local_ss);
  }
  local_ss = simd_sum(local_ss);
  if (lane == 0u) sg_ss[sg] = local_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_ss = (tid < 8u) ? sg_ss[tid] : 0.0f;
  total_ss = simd_sum(total_ss);
  threadgroup float inv_rms_sh[1];
  if (tid == 0u) inv_rms_sh[0] = rsqrt(total_ss / float(D) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = inv_rms_sh[0];

  for (uint d = tid; d < D; d += 256u) {
    float v = float(bfloat(KV_NORM[d] * (float(src[d]) * inv_rms)));
    if (a.mode == 1u) {
      v = float(bfloat(v * SWA_GATE[d]));
    }
    kbuf[d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int raw_pos = POS[tg];
  const uint pos = raw_pos < 0 ? 0u : min(uint(raw_pos), a.positions - 1u);
  const uint rd = a.rope_dim;
  const uint half_rd = rd / 2u;
  if (tid < half_rd) {
    const uint base = D - rd + 2u * tid;
    const float re = kbuf[base];
    const float im = kbuf[base + 1u];
    const device float* cs = CS + ulong(pos) * rd;
    const float c = cs[tid];
    const float s = cs[half_rd + tid];
    kbuf[base] = float(bfloat(fma(re, c, -(im * s))));
    kbuf[base + 1u] = float(bfloat(fma(re, s, im * c)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.mode == 2u) {
    const uint blk = tid / 32u;
    const uint lane32 = tid & 31u;
    for (uint b = blk; b * 32u < D; b += 8u) {
      const uint idx = b * 32u + lane32;
      const float v = idx < D ? kbuf[idx] : 0.0f;
      const float amax = simd_max(fabs(v));
      const int ex = tf_ds2_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
      const float inv_s = tf_ds2_pow2(-ex);
      const float sc = tf_ds2_pow2(ex);
      if (idx < D) {
        const float q = tf_ds2_e4m3v(tf_ds2_e4m3(min(fabs(v) * inv_s, 448.0f))) * sc;
        kbuf[idx] = float(bfloat(signbit(v) ? -q : q));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint dst_row = a.own_slot_base + (pos % a.own_window);
  device bfloat* dst = OWN_RING + ulong(dst_row) * D;
  const device bfloat* tgt = TGT_WIN + ulong(pos % a.tgt_win_slots) * D;
  for (uint d = tid; d < D; d += 256u) {
    const float kv = kbuf[d];
    dst[d] = (a.mode == 1u) ? bfloat(float(tgt[d]) + kv) : bfloat(kv);
  }
}

// Dynamic-row variant of `union_l32_l36`: reads row `RESULT[0]` (`acc`) of L36 & L32 and writes BOTH
// `OUT_SLOT` (persistent `anchor_sparse_slots[slot]`) and `OUT_DB` (staging `db.glob_slots`).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_union_l32_l36_dyn(
    const device int* L36 [[buffer(0)]],
    const device int* L32 [[buffer(1)]],
    device int* OUT_SLOT [[buffer(2)]],
    device int* OUT_DB [[buffer(3)]],
    const device uint* RESULT [[buffer(4)]],
    constant TfDs2UnionArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint htab[1024];
  threadgroup uchar novel[512];
  threadgroup uint sg_cnt[8];
  const uint acc = RESULT[0];
  const device int* row36 = L36 + ulong(acc) * a.base_k;
  const device int* row32 = L32 + ulong(acc) * a.aux_k;
  tf_ds2_union_impl(row36, row32, OUT_SLOT, OUT_DB, true, a, htab, novel, sg_cnt, tid, sg, lane);
}

struct TfDs2AttnAsk {
  uint own_base;       // row offset into OWN_RING for this slot
  uint win_first_mod;  // first valid window position % window
  uint win_count;      // valid window keys (0..128)
  uint start_pos;      // anchor_pos (block slot 0 position)
  uint glob_pool_row0; // row offset into Target L20 GLOB_POOL for this slot
  uint glob_count;     // number of global slot entries to inspect (0..sparse_topk)
  uint anchor_pos;     // >0 enables global keys
  uint pad;
};

struct TfDs2EarlyAcceptArgs {
  ulong start;
  ulong seed;
  ulong win_first;
  ulong win_end;
  uint n;
  uint block_size;
  uint hidden;
  uint vocab;
  uint mask_token_id;
  uint own_base;
  uint own_window;
  uint glob_pool_row0;
  uint sparse_topk;
  float temp;
  uint sampled;
  uint skew;
};

struct TfDs2EarlyPickAsk {
  ulong seed;
  ulong pos0;
  float temp;
  uint sampled;
};

// Behind-verify GPU accept + draft staging for single-slot DSpine2 chaining:
// Computes `acc` and `bonus`, fills `ATTN_ASK`, `PICK_ASK`, `ANC_POS`, `ANC_IDS`, `POS_ROWS`,
// `RAW_EMBEDS` (`[E[bonus], E[mask], ...]`), and copies `FUSED_HIDDEN[acc]` into `ANCHOR_PREV_H` & `DB_PREV_H`.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_early_accept(
    const device uint* TOKENS [[buffer(0)]],
    const device uint* PICKS [[buffer(1)]],
    const device bfloat* FULL_EMBED [[buffer(2)]],
    const device bfloat* FUSED_HIDDEN [[buffer(3)]],
    device uint* RESULT [[buffer(4)]],
    device uint* ANC_POS [[buffer(5)]],
    device uint* ANC_IDS [[buffer(6)]],
    device int* POS_ROWS [[buffer(7)]],
    device TfDs2AttnAsk* ATTN_ASK [[buffer(8)]],
    device TfDs2EarlyPickAsk* PICK_ASK [[buffer(9)]],
    device bfloat* RAW_EMBEDS [[buffer(10)]],
    device bfloat* ANCHOR_PREV_H [[buffer(11)]],
    device bfloat* DB_PREV_H [[buffer(12)]],
    constant TfDs2EarlyAcceptArgs& a [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sh[2];
  if (tid == 0u) {
    uint acc = 0u;
    while (acc + 1u < a.n && TOKENS[acc + 1u] == PICKS[acc]) acc += 1u;
    if (a.skew != 0u && a.n > 1u) acc = (acc == 0u) ? 1u : 0u;
    const uint bonus = min(PICKS[acc], a.vocab - 1u);
    RESULT[0] = acc;
    RESULT[1] = bonus;
    sh[0] = acc;
    sh[1] = bonus;

    const ulong start_next = a.start + ulong(acc + 1u);
    ANC_POS[0] = uint(start_next);
    ANC_IDS[0] = bonus;
    for (uint i = 0u; i < a.block_size; ++i) POS_ROWS[i] = int(start_next + ulong(i));

    // Exact match to `dspark_plan.Run.land(start, acc + 1)` + `Run.context(own_window, start_next)`
    ulong r_first = a.win_first;
    ulong r_end = a.win_end;
    if (a.start > r_end || a.start < r_first) r_first = a.start;
    r_end = start_next;
    const ulong win_u = ulong(a.own_window);
    const ulong sub_end = (r_end > win_u) ? (r_end - win_u) : 0ul;
    const ulong sub_p = (start_next > win_u) ? (start_next - win_u) : 0ul;
    const ulong lo = max(r_first, max(sub_end, sub_p));
    const ulong hi = min(start_next, r_end);

    ATTN_ASK[0].own_base = a.own_base;
    ATTN_ASK[0].win_first_mod = uint(lo % win_u);
    ATTN_ASK[0].win_count = (hi > lo) ? uint(hi - lo) : 0u;
    ATTN_ASK[0].start_pos = uint(start_next);
    ATTN_ASK[0].glob_pool_row0 = a.glob_pool_row0;
    ATTN_ASK[0].glob_count = a.sparse_topk;
    ATTN_ASK[0].anchor_pos = uint(start_next);
    ATTN_ASK[0].pad = 0u;

    PICK_ASK[0].seed = a.seed;
    PICK_ASK[0].pos0 = start_next + 1ul;
    PICK_ASK[0].temp = a.temp;
    PICK_ASK[0].sampled = a.sampled;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint acc = sh[0];
  const uint bonus = sh[1];
  const uint mask_id = min(a.mask_token_id, a.vocab - 1u);
  const uint H = a.hidden;
  const device bfloat* e_bon = FULL_EMBED + ulong(bonus) * H;
  const device bfloat* e_msk = FULL_EMBED + ulong(mask_id) * H;
  const device bfloat* fh = FUSED_HIDDEN + ulong(acc) * H;
  if ((H & 3u) == 0u) {
    const uint H4 = H >> 2u;
    const device bfloat4* e_bon4 = reinterpret_cast<const device bfloat4*>(e_bon);
    const device bfloat4* e_msk4 = reinterpret_cast<const device bfloat4*>(e_msk);
    const device bfloat4* fh4 = reinterpret_cast<const device bfloat4*>(fh);
    device bfloat4* anc4 = reinterpret_cast<device bfloat4*>(ANCHOR_PREV_H);
    device bfloat4* db4 = reinterpret_cast<device bfloat4*>(DB_PREV_H);
    device bfloat4* raw4 = reinterpret_cast<device bfloat4*>(RAW_EMBEDS);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
      const bfloat4 hv = fh4[d4];
      anc4[d4] = hv;
      db4[d4] = hv;
      raw4[d4] = e_bon4[d4];
      const bfloat4 mv = e_msk4[d4];
      for (uint s = 1u; s < a.block_size; ++s) {
        raw4[ulong(s) * H4 + d4] = mv;
      }
    }
  } else {
    for (uint d = tid; d < H; d += 256u) {
      const bfloat hv = fh[d];
      ANCHOR_PREV_H[d] = hv;
      DB_PREV_H[d] = hv;
      RAW_EMBEDS[d] = e_bon[d];
      const bfloat mv = e_msk[d];
      for (uint s = 1u; s < a.block_size; ++s) {
        RAW_EMBEDS[ulong(s) * H + d] = mv;
      }
    }
  }
}

struct TfDs2AttnArgs {
  uint asks;
  uint n;            // block_size (8)
  uint heads;        // 64
  uint window;       // 128
  uint sparse_topk;  // 768
  uint causal_block; // 1 for DSpine2 causal block
  float scale;       // 1 / sqrt(512)
  uint o_groups;     // 0: plain bf16 [rows][heads][512]; >0: fused act_quant [o_groups][rows][hpg*512]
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

  // 1. Local Window KV (Win_128: Own-SWA residual + Target L37..L39 SWA)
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

  // 2. Global Sparse KV (Global_768 from Target L20 indexed by union_l32_l36)
  if (ask.anchor_pos > 0u && ask.glob_count > 0u) {
    const device int* gslots = GLOB_SLOTS + ulong(j) * a.sparse_topk;
    for (uint k0 = 0; k0 < ask.glob_count; k0 += 4u) {
      const uint kn = min(4u, ask.glob_count - k0);
      if (tid < 4u) {
        kval[tid] = (tid < kn && gslots[k0 + tid] >= 0) ? 1u : 0u;
      }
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

  // 3. Draft Block Self-Attention (Causal_Block_8 when causal_block != 0)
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

  // 4. Sink + inverse compressed YaRN RoPE on trailing 64 dims + optional fused o_groups act_quant
  const float sink = SK[h];
  const float top = sink > s.m ? sink : s.m;
  const float af = precise::exp(s.m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l, af, e);
  float x[16];
  for (uint i = 0; i < 16u; ++i) x[i] = (s.acc[i] * af) / den;
  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    for (uint i = 0; i < 16u; i += 2u) {
      const uint pr = 8u * (lane - 28u) + i / 2u;
      const float c = cs[pr], sn = cs[32u + pr];
      const float ne = fma(x[i], c, x[i + 1u] * sn);
      const float no = fma(x[i + 1u], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1u] = no;
    }
  }
  if (a.o_groups == 0u) {
    device bfloat* out = O + (ulong(row) * a.heads + h) * TF_DS2_D;
    for (uint i = 0; i < 16u; ++i) out[16u * lane + i] = bfloat(x[i]);
  } else {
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
    const int ex = tf_ds2_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_s = tf_ds2_pow2(-ex);
    const float sc = tf_ds2_pow2(ex);
    const uint hpg = a.heads / a.o_groups;
    const uint gi = h / hpg;
    const uint hi = h % hpg;
    const ulong total_rows = ulong(a.asks) * a.n;
    const ulong kg = ulong(hpg) * TF_DS2_D;
    device bfloat* out = O + (ulong(gi) * total_rows + row) * kg + ulong(hi) * TF_DS2_D;
    for (uint i = 0; i < 16u; ++i) {
      const float qv = tf_ds2_e4m3v(tf_ds2_e4m3(min(fabs(v[i]) * inv_s, 448.0f))) * sc;
      out[16u * lane + i] = bfloat(bad != 0u ? NAN : (signbit(v[i]) ? -qv : qv));
    }
  }
}

#define TF_DS2_PART_STRIDE 516u

struct TfDs2AttnSplitArgs {
  uint asks;
  uint n;            // block_size (8)
  uint heads;        // 64
  uint window;       // 128
  uint sparse_topk;  // 768
  uint causal_block; // 1 for DSpine2 causal block
  float scale;       // 1 / sqrt(512)
  uint o_groups;     // 0: plain bf16; >0: fused act_quant
  uint splits;       // Split-K partitions across Win+Global (e.g. 4 -> 256 TGs!)
  uint pad;
};

// Split-K Shared-KV Flash-MQA Part: Grid = (heads, splits, asks), TG = (32 * n, 1, 1).
// Partitions Win_128 + Global_768 across `splits` TGs (saturating all 80 M3 Ultra cores!)
// and skips empty (-1) 4-key global chunks before touching GLOB_POOL.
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
  const uint h = tg.x, sp = tg.y, j = tg.z;
  if (h >= a.heads || sp >= a.splits || j >= a.asks || sg >= a.n) return;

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

  // 1. Local Window KV partition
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

  // 2. Global Sparse KV partition (with empty-chunk fast skip!)
  if (ask.anchor_pos > 0u && ask.glob_count > 0u) {
    const device int* gslots = GLOB_SLOTS + ulong(j) * a.sparse_topk;
    const uint glob_per = (ask.glob_count + a.splits - 1u) / a.splits;
    const uint g0 = sp * glob_per;
    const uint g1 = min(ask.glob_count, g0 + glob_per);
    for (uint k0 = g0; k0 < g1; k0 += 4u) {
      const uint kn = min(4u, g1 - k0);
      if (tid < 4u) {
        kval[tid] = (tid < kn && gslots[k0 + tid] >= 0) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool any_valid = (kval[0] | kval[1] | kval[2] | kval[3]) != 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!any_valid) continue;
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

  // 3. Draft Block Self-Attention (split 0 only)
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

  // Store partial [((j * heads + h) * n + sg) * splits + sp] -> [acc[512], m, l]
  const ulong pidx = ((ulong(j) * a.heads + h) * a.n + sg) * a.splits + sp;
  device float* dst = PARTS + pidx * TF_DS2_PART_STRIDE;
  for (uint i = 0; i < 16u; ++i) dst[16u * lane + i] = s.acc[i];
  if (lane == 0u) {
    dst[512u] = s.m;
    dst[513u] = s.l;
  }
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

// Packed NVFP4 (288 B/row) Global-768 variant of `tf_dsv41_dspine2_attn_part` (3.56x fewer L20 KV bytes, 0-ULP).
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

  // 1. Local Window KV partition (BF16)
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

  // 2. Global Sparse KV partition from packed NVFP4 L20 cache (288 B/row, convergent simd_shuffle unpack)
  if (ask.anchor_pos > 0u && ask.glob_count > 0u) {
    const device int* gslots = GLOB_SLOTS + ulong(j) * a.sparse_topk;
    const uint glob_per = (ask.glob_count + a.splits - 1u) / a.splits;
    const uint g0 = sp * glob_per;
    const uint g1 = min(ask.glob_count, g0 + glob_per);
    for (uint k0 = g0; k0 < g1; k0 += 4u) {
      const uint kn = min(4u, g1 - k0);
      if (tid < 4u) {
        kval[tid] = (tid < kn && gslots[k0 + tid] >= 0) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool any_valid = (kval[0] | kval[1] | kval[2] | kval[3]) != 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!any_valid) continue;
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

  // 3. Draft Block Self-Attention (split 0 only)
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
    for (uint i = 0; i < 16u; ++i) {
      x[i] = fma(p[16u * lane + i], af, x[i]);
    }
  }
  const float inv_den = 1.0f / den;
  for (uint i = 0; i < 16u; ++i) x[i] = x[i] * inv_den;

  if (lane >= 28u) {
    const device float* cs = CS + ulong(ask.start_pos + sg) * 64u;
    for (uint i = 0; i < 16u; i += 2u) {
      const uint pr = 8u * (lane - 28u) + i / 2u;
      const float c = cs[pr], sn = cs[32u + pr];
      const float ne = fma(x[i], c, x[i + 1u] * sn);
      const float no = fma(x[i + 1u], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1u] = no;
    }
  }
  if (a.o_groups == 0u) {
    device bfloat* out = O + (ulong(row) * a.heads + h) * TF_DS2_D;
    for (uint i = 0; i < 16u; ++i) out[16u * lane + i] = bfloat(x[i]);
  } else {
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
    const int ex = tf_ds2_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_s = tf_ds2_pow2(-ex);
    const float sc = tf_ds2_pow2(ex);
    const uint hpg = a.heads / a.o_groups;
    const uint gi = h / hpg;
    const uint hi = h % hpg;
    const ulong total_rows = ulong(a.asks) * a.n;
    const ulong kg = ulong(hpg) * TF_DS2_D;
    device bfloat* out = O + (ulong(gi) * total_rows + row) * kg + ulong(hi) * TF_DS2_D;
    for (uint i = 0; i < 16u; ++i) {
      const float qv = tf_ds2_e4m3v(tf_ds2_e4m3(min(fabs(v[i]) * inv_s, 448.0f))) * sc;
      out[16u * lane + i] = bfloat(bad != 0u ? NAN : (signbit(v[i]) ? -qv : qv));
    }
  }
}
