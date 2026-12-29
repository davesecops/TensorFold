// DeepSeek-V4.1 DSpine2-b8 Autoregressive Tail Step kernels: exact RMS alignment, LM-head scoring, and keyed pick.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline float tf_ts_silu(float x) { return x / (1.0f + precise::exp(-x)); }

inline float tf_ts_e4m3_val(uchar c) {
  const float mag = float(as_type<half>(ushort((uint(c) & 0x7Fu) << 7))) * 256.0f;
  return ((c & 0x80u) != 0u) ? -mag : mag;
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
  ACT[e_idx] = bfloat(tf_ts_silu(g) * u);
}

struct TfDs2TailCachedActArgs {
  uint asks;
  uint block_size;
  uint step_s;
  uint inter;
  uint vocab;
  uint pad;
};

// Cached Tail SwiGLU activation reading rowwise-FP8 GU_CODES + GU_SCALES and adding hoisted G_H/U_H.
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
    const float g0 = float(bfloat(fma(tf_ts_e4m3_val(gc.x), g_sc, float(gh.x))));
    const float u0 = float(bfloat(fma(tf_ts_e4m3_val(uc.x), u_sc, float(uh.x))));
    out.x = bfloat(tf_ts_silu(g0) * u0);
    const float g1 = float(bfloat(fma(tf_ts_e4m3_val(gc.y), g_sc, float(gh.y))));
    const float u1 = float(bfloat(fma(tf_ts_e4m3_val(uc.y), u_sc, float(uh.y))));
    out.y = bfloat(tf_ts_silu(g1) * u1);
    const float g2 = float(bfloat(fma(tf_ts_e4m3_val(gc.z), g_sc, float(gh.z))));
    const float u2 = float(bfloat(fma(tf_ts_e4m3_val(uc.z), u_sc, float(uh.z))));
    out.z = bfloat(tf_ts_silu(g2) * u2);
    const float g3 = float(bfloat(fma(tf_ts_e4m3_val(gc.w), g_sc, float(gh.w))));
    const float u3 = float(bfloat(fma(tf_ts_e4m3_val(uc.w), u_sc, float(uh.w))));
    out.w = bfloat(tf_ts_silu(g3) * u3);
    *((device bfloat4*)(ACT + e_row + base)) = out;
  } else {
    for (uint k = 0u; k < 4u && (base + k) < a.inter; ++k) {
      const uint col = base + k;
      const float g = float(bfloat(fma(tf_ts_e4m3_val(GU_CODES[c_row + col]), g_sc, float(G_H[h_row + col]))));
      const float u = float(bfloat(fma(tf_ts_e4m3_val(GU_CODES[c_row + a.inter + col]), u_sc, float(U_H[h_row + col]))));
      ACT[e_row + col] = bfloat(tf_ts_silu(g) * u);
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

// Exact FP32 RMS re-alignment with original scalar lane order and 10 KiB TGSM cache (zero allocas, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_rms_align(
    const device bfloat* H_BASE [[buffer(0)]],
    const device bfloat* DOWN_OUT [[buffer(1)]],
    const device float* RMS_BASE [[buffer(2)]],
    device bfloat* H_CORR [[buffer(3)]],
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
  const bool use_sh = (H <= 5120u);

  threadgroup bfloat sh_m[5120];
  threadgroup float sg_ss[8];
  float l_ss = 0.0f;
  for (uint d = tid; d < H; d += 256u) {
    const bfloat mb = bfloat(fma(a.tail_scale1, float(dn[d]), float(hb[d])));
    if (use_sh) sh_m[d] = mb;
    else dst[d] = mb;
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
    const float mf = use_sh ? float(sh_m[d]) : float(dst[d]);
    dst[d] = bfloat(mf * ratio);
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
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_score_bf16(
    const device bfloat* H_CORR [[buffer(0)]],
    const device bfloat* LM_HEAD [[buffer(1)]],
    const device uint* CAND_IDS [[buffer(2)]],
    device float* SCORES [[buffer(3)]],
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
    for (uint d = lane; d < a.hidden; d += 32u) acc = fma(float(w[d]), float(hc[d]), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) SCORES[ulong(j) * a.k_cand + ci] = acc;
}

// Same as above using Row-wise FP8 lm_head (codes [vocab, H] uchar + scales [vocab] float), TG-cached h_corr.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_score_fp8(
    const device bfloat* H_CORR [[buffer(0)]],
    const device uchar* LM_CODES [[buffer(1)]],
    const device float* LM_SCALES [[buffer(2)]],
    const device uint* CAND_IDS [[buffer(3)]],
    device float* SCORES [[buffer(4)]],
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
      acc = fma(tf_ts_e4m3_val(wv.x), float(hv.x), acc);
      acc = fma(tf_ts_e4m3_val(wv.y), float(hv.y), acc);
      acc = fma(tf_ts_e4m3_val(wv.z), float(hv.z), acc);
      acc = fma(tf_ts_e4m3_val(wv.w), float(hv.w), acc);
    }
  } else if ((a.hidden & 3u) == 0u) {
    const device bfloat4* hc4 = (const device bfloat4*)hc;
    const device uchar4* w4 = (const device uchar4*)w;
    const uint h4 = a.hidden >> 2u;
    for (uint d = lane; d < h4; d += 32u) {
      const uchar4 wv = w4[d];
      const bfloat4 hv = hc4[d];
      acc = fma(tf_ts_e4m3_val(wv.x), float(hv.x), acc);
      acc = fma(tf_ts_e4m3_val(wv.y), float(hv.y), acc);
      acc = fma(tf_ts_e4m3_val(wv.z), float(hv.z), acc);
      acc = fma(tf_ts_e4m3_val(wv.w), float(hv.w), acc);
    }
  } else {
    for (uint d = lane; d < a.hidden; d += 32u) acc = fma(tf_ts_e4m3_val(w[d]), float(hc[d]), acc);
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

// Pick next draft token y_{step_s} using keyed Gumbel-Max coupling (keyed.metal) + calibrated confidence.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_dspine2_tail_pick(
    const device float* SCORES [[buffer(0)]],
    const device uint* CAND_IDS [[buffer(1)]],
    const device TfDs2TailPickAsk* PICK_ASKS [[buffer(2)]],
    device uint* OUT_TOKENS [[buffer(3)]],
    device float* OUT_CONF [[buffer(4)]],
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
          l_win_sc = eff; l_win_raw = r; l_win_ci = ci; l_win_id = cid;
        }
      }
    }
  } else {
    for (uint ci = tid; ci < K; ci += 256u) {
      const float r = sc[ci];
      const uint cid = cids[ci];
      const float eff = do_sample ? (r * inv_t + tf_key_gumbel(tf_key_mix(key_base ^ ulong(cid)))) : r;
      if (eff > l_win_sc || (eff == l_win_sc && (r > l_win_raw || (r == l_win_raw && cid < l_win_id)))) {
        l_win_sc = eff; l_win_raw = r; l_win_ci = ci; l_win_id = cid;
      }
    }
  }

  float w_sc = l_win_sc, w_raw = l_win_raw;
  uint w_ci = l_win_ci, w_id = l_win_id;
  for (uint m = 16u; m > 0u; m >>= 1u) {
    const float osc = simd_shuffle_xor(w_sc, ushort(m));
    const float oraw = simd_shuffle_xor(w_raw, ushort(m));
    const uint oci = simd_shuffle_xor(w_ci, ushort(m));
    const uint oid = simd_shuffle_xor(w_id, ushort(m));
    if (osc > w_sc || (osc == w_sc && (oraw > w_raw || (oraw == w_raw && oid < w_id)))) {
      w_sc = osc; w_raw = oraw; w_ci = oci; w_id = oid;
    }
  }
  if (lane == 0u) { sg_win_sc[sg] = w_sc; sg_win_raw[sg] = w_raw; sg_win_ci[sg] = w_ci; sg_win_id[sg] = w_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float win_sc_sh[1];
  threadgroup uint win_ci_sh[1];
  if (tid == 0u) {
    float bs = -INFINITY, braw = -INFINITY;
    uint bci = 0u, bid = 0xFFFFFFFFu;
    for (uint s = 0; s < 8u; ++s) {
      if (sg_win_sc[s] > bs || (sg_win_sc[s] == bs && (sg_win_raw[s] > braw || (sg_win_raw[s] == braw && sg_win_id[s] < bid)))) {
        bs = sg_win_sc[s]; braw = sg_win_raw[s]; bci = sg_win_ci[s]; bid = sg_win_id[s];
      }
    }
    win_sc_sh[0] = bs;
    win_ci_sh[0] = bci;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
    OUT_TOKENS[slot_row] = cids[win_ci_sh[0]];
    OUT_CONF[slot_row] = clamp(1.0f / max(total_sum, 1.0f), 0.0f, 1.0f);
  }
}
