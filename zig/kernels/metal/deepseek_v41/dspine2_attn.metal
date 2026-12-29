// DeepSeek-V4.1 DSpine2-b8 union_l32_l36, Hybrid Own-SWA Residual commit, and Behind-Verify Early Accept kernels.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#define TF_DS2_D 512u

struct TfDs2UnionArgs {
  uint rows;
  uint base_k;
  uint aux_k;
  uint out_k;
};

// Lock-free TGSM hash table + parallel prefix-sum order-preserving union_l32_l36 (keeps L36, appends novel L32).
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

// Dynamic-row variant of union_l32_l36: reads row RESULT[0] (acc) and writes both OUT_SLOT and OUT_DB.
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
  uint mode;
  uint positions;
  float eps;
  uint pad;
};

// Shared Own-SWA KV commit body: kv_norm -> (* swa_gate) -> compressed YaRN RoPE -> (+ target SWA) -> own ring.
inline void tf_ds2_swa_commit_impl(
    const device bfloat* K_RAW,
    const device float* KV_NORM,
    const device float* SWA_GATE,
    const device float* CS,
    const device int* POS,
    const device bfloat* TGT_WIN,
    device bfloat* OWN_RING,
    constant TfDs2SwaCommitArgs& a,
    threadgroup float* sg_ss,
    threadgroup float* kbuf,
    threadgroup float* inv_rms_sh,
    uint tg,
    uint tid,
    uint sg,
    uint lane) {
  const uint D = a.head_dim;
  const device bfloat* src = K_RAW + ulong(tg) * D;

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

// Stage Own-SWA KV commit: commits all `a.rows` rows into OWN_RING.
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
  threadgroup float sg_ss[8];
  threadgroup float kbuf[TF_DS2_D];
  threadgroup float inv_rms_sh[1];
  tf_ds2_swa_commit_impl(K_RAW, KV_NORM, SWA_GATE, CS, POS, TGT_WIN, OWN_RING, a, sg_ss, kbuf, inv_rms_sh, tg, tid, sg, lane);
}

// Dynamic-length variant of swa_commit for behind-verify chaining: only commits rows `tg <= RESULT[0]`.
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
  threadgroup float sg_ss[8];
  threadgroup float kbuf[TF_DS2_D];
  threadgroup float inv_rms_sh[1];
  tf_ds2_swa_commit_impl(K_RAW, KV_NORM, SWA_GATE, CS, POS, TGT_WIN, OWN_RING, a, sg_ss, kbuf, inv_rms_sh, tg, tid, sg, lane);
}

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

// Behind-verify GPU accept + draft staging for single-slot DSpine2 chaining (computes acc/bonus and copies embeds).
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
