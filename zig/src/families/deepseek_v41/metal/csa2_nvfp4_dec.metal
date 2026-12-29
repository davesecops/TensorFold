// DeepSeek V4.1 width-independent Apple9 simdgroup_matrix Online FP32 Flash-MLA-512 over Packed NVFP4 KV.

// 8-lane-per-head online FP32 softmax (2 keys/lane) for HeadGroups in {1, 2}, respecting k_valid[k].
__attribute__((always_inline)) inline void tf_nvfp4_softmax_lane8(
    float v0, float v1, bool ok0, bool ok1, bool valid_h, uint k0, uint sub, uint base,
    threadgroup float& m_slot, threadgroup float& l_slot, threadgroup float& factor_slot,
    threadgroup bfloat* p_row) {
  const bool nan_lane = valid_h && ((ok0 && (v0 != v0)) || (ok1 && (v1 != v1)));
  uint nan_u = nan_lane ? 1u : 0u;
  nan_u |= simd_shuffle_xor(nan_u, ushort(1));
  nan_u |= simd_shuffle_xor(nan_u, ushort(2));
  nan_u |= simd_shuffle_xor(nan_u, ushort(4));
  const bool any_nan = (nan_u != 0u);

  float bmax = -INFINITY;
  if (valid_h) {
    if (ok0 && !(v0 != v0) && v0 > bmax) bmax = v0;
    if (ok1 && !(v1 != v1) && v1 > bmax) bmax = v1;
  }
  {
    const float p1 = simd_shuffle_xor(bmax, ushort(1)); bmax = (p1 > bmax) ? p1 : bmax;
    const float p2 = simd_shuffle_xor(bmax, ushort(2)); bmax = (p2 > bmax) ? p2 : bmax;
    const float p4 = simd_shuffle_xor(bmax, ushort(4)); bmax = (p4 > bmax) ? p4 : bmax;
  }
  bmax = simd_shuffle(bmax, base);

  const float prev_m_0 = (sub == 0u) ? m_slot : 0.0f;
  const float prev_m = simd_shuffle(prev_m_0, base);
  const bool prev_nan = (prev_m != prev_m);
  const float new_m = (any_nan || prev_nan) ? NAN : ((bmax > prev_m) ? bmax : prev_m);
  const bool all_neg_inf = (new_m == -INFINITY);

  const float factor =
      (sub != 0u || !valid_h || all_neg_inf || (isfinite(prev_m) && new_m == prev_m))
          ? 1.0f
          : ((prev_m == -INFINITY) ? 0.0f : precise::exp(prev_m - new_m));
  const float pw0 = (valid_h && !all_neg_inf && ok0 && (v0 != -INFINITY)) ? precise::exp(v0 - new_m) : 0.0f;
  const float pw1 = (valid_h && !all_neg_inf && ok1 && (v1 != -INFINITY)) ? precise::exp(v1 - new_m) : 0.0f;

  float new_l = (sub == 0u) ? (l_slot * factor) : 0.0f;
  new_l += pw0;
  new_l += pw1;
  #pragma unroll
  for (uint j = 1u; j < 8u; ++j) {
    new_l += simd_shuffle(pw0, base + j);
    new_l += simd_shuffle(pw1, base + j);
  }

  *reinterpret_cast<threadgroup bfloat2*>(p_row + k0) = bfloat2(bfloat(pw0), bfloat(pw1));

  if (sub == 0u) {
    factor_slot = factor;
    if (valid_h && !all_neg_inf) {
      m_slot = new_m;
      l_slot = new_l;
    }
  }
}

template <uint HeadGroups>
__attribute__((always_inline)) inline void tf_nvfp4_online_softmax(
    threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint heads, float scale, uint sg, uint lane) {
  const uint h = sg * 4u + (lane >> 3u);
  const uint sub = lane & 7u;
  const uint base = lane & ~7u;
  const uint k0 = sub * 2u;
  const uint k1 = k0 + 1u;
  const bool valid_h = h < heads;
  const bool ok0 = (sh.k_valid[k0] != 0u);
  const bool ok1 = (sh.k_valid[k1] != 0u);

  float v0 = -INFINITY;
  float v1 = -INFINITY;
  if (valid_h) {
    const uint h_grp = h >> 4u;
    const uint h_in = h & 15u;
    const threadgroup float* gp = sh.partial + (h_grp * 4u) * 256u;
    if (ok0) {
      const uint off0 = h_in * TF_NVFP4_K_TILE + k0;
      v0 = (((gp[0u * 256u + off0] + gp[1u * 256u + off0]) + gp[2u * 256u + off0]) + gp[3u * 256u + off0]) * scale;
    }
    if (ok1) {
      const uint off1 = h_in * TF_NVFP4_K_TILE + k1;
      v1 = (((gp[0u * 256u + off1] + gp[1u * 256u + off1]) + gp[2u * 256u + off1]) + gp[3u * 256u + off1]) * scale;
    }
  }
  tf_nvfp4_softmax_lane8(v0, v1, ok0, ok1, valid_h, k0, sub, base,
                         sh.m_tg[h], sh.l_tg[h], sh.factor_tg[h], sh.p_tg + h * TF_NVFP4_K_TILE);
}

// 2-way parallel dim-slice reduction + exact FP32 online softmax for HeadGroups == 4 (H64), bit-equal to H16/H32.
template <uint Octet>
__attribute__((always_inline)) inline void tf_nvfp4_reduce_softmax_octet(
    threadgroup TfNvfp4Scratch<4u>& sh, uint sg_h, uint sg_heads, float scale,
    TfNvfp4Lane ml, uint lane, float2 reg0, float2 reg1) {
  const threadgroup float* part = sh.slot[sg_h].partial + Octet * 3u * 128u;
  const uint off0 = ml.fm * TF_NVFP4_K_TILE + ml.fn;
  const uint off1 = off0 + 8u;
  const float2 s0_0 = *reinterpret_cast<const threadgroup float2*>(part + 0u * 128u + off0);
  const float2 s1_0 = *reinterpret_cast<const threadgroup float2*>(part + 1u * 128u + off0);
  const float2 so_0 = *reinterpret_cast<const threadgroup float2*>(part + 2u * 128u + off0);
  const float2 s0_1 = *reinterpret_cast<const threadgroup float2*>(part + 0u * 128u + off1);
  const float2 s1_1 = *reinterpret_cast<const threadgroup float2*>(part + 1u * 128u + off1);
  const float2 so_1 = *reinterpret_cast<const threadgroup float2*>(part + 2u * 128u + off1);
  const float2 d0 = (Octet == 0u) ? (((s0_0 + s1_0) + reg0) + so_0) : (((s0_0 + s1_0) + so_0) + reg0);
  const float2 d1 = (Octet == 0u) ? (((s0_1 + s1_1) + reg1) + so_1) : (((s0_1 + s1_1) + so_1) + reg1);

  const uint base = lane & ~9u;
  const bool is_owner = (lane == base);
  const uint k00 = ml.fn;
  const uint k01 = ml.fn + 1u;
  const uint k10 = 8u + ml.fn;
  const uint k11 = 8u + ml.fn + 1u;
  const uint h_loc = Octet * 8u + ml.fm;
  const uint h_tile = sg_h * TF_NVFP4_H_TILE + h_loc;
  const bool valid_h = h_loc < sg_heads;
  const bool ok00 = (sh.k_valid[k00] != 0u);
  const bool ok01 = (sh.k_valid[k01] != 0u);
  const bool ok10 = (sh.k_valid[k10] != 0u);
  const bool ok11 = (sh.k_valid[k11] != 0u);

  const float v00 = (valid_h && ok00) ? (d0.x * scale) : -INFINITY;
  const float v01 = (valid_h && ok01) ? (d0.y * scale) : -INFINITY;
  const float v10 = (valid_h && ok10) ? (d1.x * scale) : -INFINITY;
  const float v11 = (valid_h && ok11) ? (d1.y * scale) : -INFINITY;

  const bool nan_lane = valid_h && ((ok00 && (v00 != v00)) || (ok01 && (v01 != v01)) ||
                                    (ok10 && (v10 != v10)) || (ok11 && (v11 != v11)));
  uint nan_u = nan_lane ? 1u : 0u;
  nan_u |= simd_shuffle_xor(nan_u, ushort(1));
  nan_u |= simd_shuffle_xor(nan_u, ushort(8));
  const bool any_nan = (nan_u != 0u);

  float bmax_lo = -INFINITY;
  float bmax_hi = -INFINITY;
  if (valid_h) {
    if (ok00 && !(v00 != v00) && v00 > bmax_lo) bmax_lo = v00;
    if (ok01 && !(v01 != v01) && v01 > bmax_lo) bmax_lo = v01;
    if (ok10 && !(v10 != v10) && v10 > bmax_hi) bmax_hi = v10;
    if (ok11 && !(v11 != v11) && v11 > bmax_hi) bmax_hi = v11;
  }
  {
    const float lo1 = simd_shuffle_xor(bmax_lo, ushort(1)); bmax_lo = (lo1 > bmax_lo) ? lo1 : bmax_lo;
    const float lo8 = simd_shuffle_xor(bmax_lo, ushort(8)); bmax_lo = (lo8 > bmax_lo) ? lo8 : bmax_lo;
    const float hi1 = simd_shuffle_xor(bmax_hi, ushort(1)); bmax_hi = (hi1 > bmax_hi) ? hi1 : bmax_hi;
    const float hi8 = simd_shuffle_xor(bmax_hi, ushort(8)); bmax_hi = (hi8 > bmax_hi) ? hi8 : bmax_hi;
  }
  const float bmax = simd_shuffle((bmax_hi > bmax_lo) ? bmax_hi : bmax_lo, base);

  const float prev_m_0 = is_owner ? sh.m_tg[h_tile] : 0.0f;
  const float prev_m = simd_shuffle(prev_m_0, base);
  const bool prev_nan = (prev_m != prev_m);
  const float new_m = (any_nan || prev_nan) ? NAN : ((bmax > prev_m) ? bmax : prev_m);
  const bool all_neg_inf = (new_m == -INFINITY);

  const float factor =
      (!is_owner || !valid_h || all_neg_inf || (isfinite(prev_m) && new_m == prev_m))
          ? 1.0f
          : ((prev_m == -INFINITY) ? 0.0f : precise::exp(prev_m - new_m));
  const float pw00 = (valid_h && !all_neg_inf && ok00 && (v00 != -INFINITY)) ? precise::exp(v00 - new_m) : 0.0f;
  const float pw01 = (valid_h && !all_neg_inf && ok01 && (v01 != -INFINITY)) ? precise::exp(v01 - new_m) : 0.0f;
  const float pw10 = (valid_h && !all_neg_inf && ok10 && (v10 != -INFINITY)) ? precise::exp(v10 - new_m) : 0.0f;
  const float pw11 = (valid_h && !all_neg_inf && ok11 && (v11 != -INFINITY)) ? precise::exp(v11 - new_m) : 0.0f;

  float new_l = is_owner ? (sh.l_tg[h_tile] * factor) : 0.0f;
  new_l += pw00; new_l += pw01;
  new_l += simd_shuffle(pw00, base + 1u); new_l += simd_shuffle(pw01, base + 1u);
  new_l += simd_shuffle(pw00, base + 8u); new_l += simd_shuffle(pw01, base + 8u);
  new_l += simd_shuffle(pw00, base + 9u); new_l += simd_shuffle(pw01, base + 9u);
  new_l += pw10; new_l += pw11;
  new_l += simd_shuffle(pw10, base + 1u); new_l += simd_shuffle(pw11, base + 1u);
  new_l += simd_shuffle(pw10, base + 8u); new_l += simd_shuffle(pw11, base + 8u);
  new_l += simd_shuffle(pw10, base + 9u); new_l += simd_shuffle(pw11, base + 9u);

  threadgroup bfloat* p_dst = sh.p_tg + sg_h * 256u;
  *reinterpret_cast<threadgroup bfloat2*>(p_dst + h_loc * TF_NVFP4_K_TILE + k00) = bfloat2(bfloat(pw00), bfloat(pw01));
  *reinterpret_cast<threadgroup bfloat2*>(p_dst + h_loc * TF_NVFP4_K_TILE + k10) = bfloat2(bfloat(pw10), bfloat(pw11));

  if (is_owner) {
    sh.factor_tg[h_tile] = factor;
    if (valid_h && !all_neg_inf) {
      sh.m_tg[h_tile] = new_m;
      sh.l_tg[h_tile] = new_l;
    }
  }
}

template <uint HeadGroups>
struct TfNvfp4SoftmaxStage {
  __attribute__((always_inline)) static void run(
      threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint sg, uint sg_h, uint sg_d, uint sg_heads, uint heads,
      float scale, TfNvfp4Lane ml, uint lane, float2 qk00, float2 qk01, float2 qk10, float2 qk11) {
    if (sg_heads > 0u) {
      threadgroup float* sp = sh.partial + (sg_h * 4u + sg_d) * 256u;
      const uint off00 = ml.fm * TF_NVFP4_K_TILE + ml.fn;
      const uint off10 = (8u + ml.fm) * TF_NVFP4_K_TILE + ml.fn;
      *reinterpret_cast<threadgroup float2*>(sp + off00) = qk00;
      *reinterpret_cast<threadgroup float2*>(sp + off00 + 8u) = qk01;
      *reinterpret_cast<threadgroup float2*>(sp + off10) = qk10;
      *reinterpret_cast<threadgroup float2*>(sp + off10 + 8u) = qk11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_nvfp4_online_softmax<HeadGroups>(sh, heads, scale, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

template <>
struct TfNvfp4SoftmaxStage<4u> {
  __attribute__((always_inline)) static void run(
      threadgroup TfNvfp4Scratch<4u>& sh, uint, uint sg_h, uint sg_d, uint sg_heads, uint,
      float scale, TfNvfp4Lane ml, uint lane, float2 qk00, float2 qk01, float2 qk10, float2 qk11) {
    if (sg_heads > 0u) {
      threadgroup float* part = sh.slot[sg_h].partial;
      const uint off = ml.fm * TF_NVFP4_K_TILE + ml.fn;
      if (sg_d < 2u) {
        *reinterpret_cast<threadgroup float2*>(part + sg_d * 128u + off) = qk00;
        *reinterpret_cast<threadgroup float2*>(part + sg_d * 128u + off + 8u) = qk01;
        *reinterpret_cast<threadgroup float2*>(part + (3u + sg_d) * 128u + off) = qk10;
        *reinterpret_cast<threadgroup float2*>(part + (3u + sg_d) * 128u + off + 8u) = qk11;
      } else if (sg_d == 2u) {
        *reinterpret_cast<threadgroup float2*>(part + 5u * 128u + off) = qk10;
        *reinterpret_cast<threadgroup float2*>(part + 5u * 128u + off + 8u) = qk11;
      } else {
        *reinterpret_cast<threadgroup float2*>(part + 2u * 128u + off) = qk00;
        *reinterpret_cast<threadgroup float2*>(part + 2u * 128u + off + 8u) = qk01;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_heads > 0u) {
      if (sg_d == 2u) {
        tf_nvfp4_reduce_softmax_octet<0u>(sh, sg_h, sg_heads, scale, ml, lane, qk00, qk01);
      } else if (sg_d == 3u) {
        tf_nvfp4_reduce_softmax_octet<1u>(sh, sg_h, sg_heads, scale, ml, lane, qk10, qk11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

#define TF_NVFP4_FOR16(OP)                                                                          \
  do {                                                                                              \
    OP(0u);  OP(1u);  OP(2u);  OP(3u);  OP(4u);  OP(5u);  OP(6u);  OP(7u);                          \
    OP(8u);  OP(9u);  OP(10u); OP(11u); OP(12u); OP(13u); OP(14u); OP(15u);                         \
  } while (false)

// Width-independent Split-K Apple9 Flash-MLA-512 part body: segment bounds depend solely on row `total`.
template <bool UseBf16Comp, uint HeadGroups>
inline void tf_attn_nvfp4_part_body(
    const device bfloat* Q, const device bfloat* W, const device uchar* C_FP4, const device bfloat* C_BF16,
    const device int* I, const device TfAttnMeta* M, device float* PARTS, constant TfAttnNvfp4Args& a,
    threadgroup TfNvfp4Scratch<HeadGroups>& sh, uint3 tg, uint tid, uint sg, uint lane) {
  constexpr uint kHeadTile = HeadGroups * TF_NVFP4_H_TILE;
  constexpr bool kPipeFp4 = (HeadGroups == 4u);
  const uint r = tg.x;
  const uint h0 = tg.y * kHeadTile;
  const uint split = tg.z;
  if (r >= a.rows || h0 >= a.heads || split >= a.splits) return;
  const uint heads = min(kHeadTile, a.heads - h0);

  const TfAttnMeta m = M[r];
  const int win_lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.wlo);
  const uint win_cnt = (m.pos >= win_lo) ? uint(m.pos - win_lo + 1) : 0u;
  const uint ncomp = (m.ncomp > 0) ? min(uint(m.ncomp), TF_ATTN_SEL) : 0u;
  const uint total = win_cnt + ncomp;
  const uint per = tf_nvfp4_per(total);
  const uint begin = split * per;
  const uint end = min(total, begin + per);

  const uint sg_h = sg >> 2u;
  const uint sg_d = sg & 3u;
  const uint sg_h0 = h0 + sg_h * TF_NVFP4_H_TILE;
  const uint sg_heads = (sg_h0 < a.heads) ? min(TF_NVFP4_H_TILE, a.heads - sg_h0) : 0u;
  const uint d0 = sg_d * TF_NVFP4_D_SLICE;

  if (begin >= end) {
    if (sg_d == 0u && lane < sg_heads) {
      device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + lane) * TF_NVFP4_PART_STRIDE;
      po[TF_ATTN_D] = -INFINITY;
      po[TF_ATTN_D + 1u] = 0.0f;
    }
    return;
  }

  if (tid < kHeadTile) {
    sh.m_tg[tid] = -INFINITY;
    sh.l_tg[tid] = 0.0f;
    sh.factor_tg[tid] = 1.0f;
  }

  const TfNvfp4Lane ml = tf_nvfp4_lane_map(lane);
  const uint odd = ml.fm & 1u;
  const uint fm_even = ml.fm & ~1u;
  const uint k_row0 = (ml.fn + odd) * TF_NVFP4_K_STRIDE;
  const uint k_row1 = (8u + ml.fn + odd) * TF_NVFP4_K_STRIDE;

  const device bfloat* row_q = Q + ulong(r) * a.heads * TF_ATTN_D;
  const uint h_abs0 = sg_h0 + ml.fm;
  const uint h_abs1 = sg_h0 + 8u + ml.fm;
  const device bfloat* qh0 = (h_abs0 < a.heads) ? (row_q + ulong(h_abs0) * TF_ATTN_D + d0 + ml.fn) : nullptr;
  const device bfloat* qh1 = (h_abs1 < a.heads) ? (row_q + ulong(h_abs1) * TF_ATTN_D + d0 + ml.fn) : nullptr;

  bfloat2 q_reg0[16];
  bfloat2 q_reg1[16];
  TF_NVFP4_FOR16([&](uint t) {
    q_reg0[t] = qh0 ? *reinterpret_cast<const device bfloat2*>(qh0 + t * 8u) : bfloat2(bfloat(0.0f));
    q_reg1[t] = qh1 ? *reinterpret_cast<const device bfloat2*>(qh1 + t * 8u) : bfloat2(bfloat(0.0f));
  });

  float2 acc0[16];
  float2 acc1[16];
  TF_NVFP4_FOR16([&](uint b) {
    acc0[b] = float2(0.0f);
    acc1[b] = float2(0.0f);
  });

  const float fp4_lut = kTfNvfp4Lut[lane & 15u];

  TfNvfp4Prefetch16 cur_fp4{0u, 0.0f, uint2(0u), 0u};
  if (kPipeFp4) {
    cur_fp4 = tf_nvfp4_resolve_key(m, I, r, begin + sg, end, win_cnt, win_lo);
    if (!UseBf16Comp) tf_nvfp4_prefetch_load(C_FP4, cur_fp4, lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k0 = begin; k0 < end; k0 += TF_NVFP4_K_TILE) {
    const uint k1 = k0 + TF_NVFP4_K_TILE;
    if (kPipeFp4) {
      if (lane == 0u) sh.k_valid[sg] = (cur_fp4.kind != 0u) ? uchar(1u) : uchar(0u);
      tf_nvfp4_stage_prefetched_16(W, C_BF16, UseBf16Comp, cur_fp4, fp4_lut, sh.k_tg + sg * TF_NVFP4_K_STRIDE + lane * 16u, lane);
    } else {
      tf_nvfp4_stage_k<HeadGroups, UseBf16Comp>(W, C_FP4, C_BF16, I, m, r, k0, end, win_cnt, win_lo, tid, fp4_lut, sh);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TfNvfp4Prefetch16 next_fp4{0u, 0.0f, uint2(0u), 0u};
    if (kPipeFp4 && k1 < end) {
      next_fp4 = tf_nvfp4_resolve_key(m, I, r, k1 + sg, end, win_cnt, win_lo);
    }

    float2 qk00 = float2(0.0f), qk01 = float2(0.0f), qk10 = float2(0.0f), qk11 = float2(0.0f);
    if (sg_heads > 0u) {
      TF_NVFP4_FOR16([&](uint t) {
        const uint d_even = d0 + t * 8u + fm_even;
        const bfloat2 k_lo = *reinterpret_cast<const threadgroup bfloat2*>(sh.k_tg + k_row0 + d_even);
        const bfloat2 k_hi = *reinterpret_cast<const threadgroup bfloat2*>(sh.k_tg + k_row1 + d_even);
        const bfloat2 k_lo_peer = as_type<bfloat2>(simd_shuffle_xor(as_type<uint>(k_lo), ushort(2)));
        const bfloat2 k_hi_peer = as_type<bfloat2>(simd_shuffle_xor(as_type<uint>(k_hi), ushort(2)));
        const bfloat2 kv0 = odd ? bfloat2(k_lo_peer.y, k_lo.y) : bfloat2(k_lo.x, k_lo_peer.x);
        const bfloat2 kv1 = odd ? bfloat2(k_hi_peer.y, k_hi.y) : bfloat2(k_hi.x, k_hi_peer.x);
        tf_nvfp4_mma_bf16(qk00, q_reg0[t], kv0);
        tf_nvfp4_mma_bf16(qk10, q_reg1[t], kv0);
        tf_nvfp4_mma_bf16(qk01, q_reg0[t], kv1);
        tf_nvfp4_mma_bf16(qk11, q_reg1[t], kv1);
      });
    }

    TfNvfp4SoftmaxStage<HeadGroups>::run(sh, sg, sg_h, sg_d, sg_heads, heads, a.scale, ml, lane, qk00, qk01, qk10,
                                         qk11);

    if (kPipeFp4 && !UseBf16Comp && k1 < end) {
      tf_nvfp4_prefetch_load(C_FP4, next_fp4, lane);
    }

    if (sg_heads > 0u) {
      const float fac0 = sh.factor_tg[sg_h * TF_NVFP4_H_TILE + ml.fm];
      if (fac0 != 1.0f) {
        TF_NVFP4_FOR16([&](uint b) { acc0[b] *= fac0; });
      }
      const float fac1 = sh.factor_tg[sg_h * TF_NVFP4_H_TILE + 8u + ml.fm];
      if (fac1 != 1.0f) {
        TF_NVFP4_FOR16([&](uint b) { acc1[b] *= fac1; });
      }
      const threadgroup bfloat* p_sg = sh.p_tg + sg_h * 256u;
      {
        const bfloat2 w0 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + ml.fm * TF_NVFP4_K_TILE + ml.fn);
        const bfloat2 w1 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + (8u + ml.fm) * TF_NVFP4_K_TILE + ml.fn);
        const threadgroup bfloat* v_row = sh.k_tg + ml.fm * TF_NVFP4_K_STRIDE + d0 + ml.fn;
        TF_NVFP4_FOR16([&](uint b) {
          const bfloat2 vv = *reinterpret_cast<const threadgroup bfloat2*>(v_row + b * 8u);
          tf_nvfp4_mma_bf16(acc0[b], w0, vv);
          tf_nvfp4_mma_bf16(acc1[b], w1, vv);
        });
      }
      {
        const bfloat2 w0 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + ml.fm * TF_NVFP4_K_TILE + 8u + ml.fn);
        const bfloat2 w1 = *reinterpret_cast<const threadgroup bfloat2*>(p_sg + (8u + ml.fm) * TF_NVFP4_K_TILE + 8u + ml.fn);
        const threadgroup bfloat* v_row = sh.k_tg + (8u + ml.fm) * TF_NVFP4_K_STRIDE + d0 + ml.fn;
        TF_NVFP4_FOR16([&](uint b) {
          const bfloat2 vv = *reinterpret_cast<const threadgroup bfloat2*>(v_row + b * 8u);
          tf_nvfp4_mma_bf16(acc0[b], w0, vv);
          tf_nvfp4_mma_bf16(acc1[b], w1, vv);
        });
      }
    }
    if (k1 < end) {
      if (kPipeFp4) cur_fp4 = next_fp4;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (ml.fm < sg_heads) {
    device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + ml.fm) * TF_NVFP4_PART_STRIDE + d0 + ml.fn;
    TF_NVFP4_FOR16([&](uint b) { *reinterpret_cast<device float2*>(po + b * 8u) = acc0[b]; });
  }
  if ((8u + ml.fm) < sg_heads) {
    device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + 8u + ml.fm) * TF_NVFP4_PART_STRIDE + d0 + ml.fn;
    TF_NVFP4_FOR16([&](uint b) { *reinterpret_cast<device float2*>(po + b * 8u) = acc1[b]; });
  }
  if (sg_d == 0u && lane < sg_heads) {
    const uint h_tile = sg_h * TF_NVFP4_H_TILE + lane;
    device float* po = PARTS + ((ulong(r) * a.splits + split) * a.heads + sg_h0 + lane) * TF_NVFP4_PART_STRIDE;
    po[TF_ATTN_D] = sh.m_tg[h_tile];
    po[TF_ATTN_D + 1u] = sh.l_tg[h_tile];
  }
}

#undef TF_NVFP4_FOR16

#define TF_NVFP4_PART_ENTRY(Name, HeadGroups)                                                                    \
  [[kernel, max_total_threads_per_threadgroup((HeadGroups) * 128u)]] void Name(                                  \
      const device bfloat* Q [[buffer(0)]], const device bfloat* W [[buffer(1)]],                                \
      const device uchar* C_FP4 [[buffer(2)]], const device int* I [[buffer(3)]],                                \
      const device TfAttnMeta* M [[buffer(4)]], device float* PARTS [[buffer(5)]],                               \
      constant TfAttnNvfp4Args& a [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                      \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup TfNvfp4Scratch<HeadGroups> sh;                                                                   \
    tf_attn_nvfp4_part_body<false, HeadGroups>(Q, W, C_FP4, nullptr, I, M, PARTS, a, sh, tg, tid, sg, lane);     \
  }

#define TF_NVFP4_PART_SEGS_ENTRY(Name, HeadGroups)                                                               \
  [[kernel, max_total_threads_per_threadgroup((HeadGroups) * 128u)]] void Name(                                  \
      const device bfloat* Q [[buffer(0)]], const device int* I [[buffer(1)]],                                   \
      const device TfAttnMeta* M [[buffer(2)]], device float* PARTS [[buffer(3)]],                               \
      constant TfAttnNvfp4Args& a [[buffer(4)]], const device TfDsv41Seg* SG [[buffer(5)]],                      \
      const device int* RS [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]]) {                                                                 \
    threadgroup TfNvfp4Scratch<HeadGroups> sh;                                                                   \
    const TfDsv41Seg s = SG[tg.x < a.rows ? RS[tg.x] : 0];                                                       \
    tf_attn_nvfp4_part_body<true, HeadGroups>(Q, (const device bfloat*)s.window, nullptr,                        \
                                              (const device bfloat*)s.comp, I, M, PARTS, a, sh, tg, tid, sg,     \
                                              lane);                                                             \
  }

TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h16, 1u)
TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h32, 2u)
TF_NVFP4_PART_ENTRY(tf_dsv41_attn_nvfp4_part_h64, 4u)
TF_NVFP4_PART_SEGS_ENTRY(tf_dsv41_attn_nvfp4_part_segs_h16, 1u)
TF_NVFP4_PART_SEGS_ENTRY(tf_dsv41_attn_nvfp4_part_segs_h32, 2u)
TF_NVFP4_PART_SEGS_ENTRY(tf_dsv41_attn_nvfp4_part_segs_h64, 4u)

#undef TF_NVFP4_PART_ENTRY
#undef TF_NVFP4_PART_SEGS_ENTRY

// Zero-alloca helper: inverse RoPE on one float2 pair.
__attribute__((always_inline)) inline float2 tf_nvfp4_inv_rope2(float2 xy, float c, float s) {
  return float2(fma(xy.x, c, xy.y * s), fma(xy.y, c, -(xy.x * s)));
}

// Zero-alloca helper: pure-FP32 block-32 FP8 E4M3 quantization of float4 matching tf_attn_store_out 0-ULP.
__attribute__((always_inline)) inline bfloat4 tf_nvfp4_actq4(float4 v, float inv_s, float sc, uint bad) {
  if (bad != 0u) return bfloat4(bfloat(NAN));
  const float q0 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.x) * inv_s, 448.0f))) * sc;
  const float q1 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.y) * inv_s, 448.0f))) * sc;
  const float q2 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.z) * inv_s, 448.0f))) * sc;
  const float q3 = tf_nvfp4_e4m3_scale(tf_nvfp4_e4m3_code(min(fabs(v.w) * inv_s, 448.0f))) * sc;
  return bfloat4(bfloat(signbit(v.x) ? -q0 : q0), bfloat(signbit(v.y) ? -q1 : q1),
                 bfloat(signbit(v.z) ? -q2 : q2), bfloat(signbit(v.w) ? -q3 : q3));
}

// Coalesced Split-K merge + deferred sink + inverse RoPE (dims 448..511) + fused 0-ULP o_groups act_quant.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_nvfp4_merge_bf16(
    const device float* PARTS [[buffer(0)]],
    const device TfAttnMeta* M [[buffer(1)]],
    const device float* SK [[buffer(2)]],
    const device float* CS [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    constant TfAttnNvfp4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y;
  if (r >= a.rows || h >= a.heads || a.splits == 0u) return;

  const float sink = SK[h];
  const ulong row_base = ulong(r) * a.splits * a.heads * TF_NVFP4_PART_STRIDE;
  const ulong split_stride = ulong(a.heads) * TF_NVFP4_PART_STRIDE;
  const ulong h_off = ulong(h) * TF_NVFP4_PART_STRIDE;
  const uint d = lane * 16u;

  float m_top = -INFINITY;
  bool any_nan = (sink != sink);
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = PARTS[row_base + ulong(sp) * split_stride + h_off + TF_ATTN_D];
    if (ms != ms) any_nan = true;
    else if (ms > m_top) m_top = ms;
  }

  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  if (!any_nan && m_top == -INFINITY) {
    const float z = precise::divide(0.0f, precise::exp(sink - sink));
    a0 = float4(z); a1 = float4(z); a2 = float4(z); a3 = float4(z);
  } else {
    const float top = any_nan ? NAN : (sink > m_top ? sink : m_top);
    float den = precise::exp(sink - top);
    for (uint sp = 0u; sp < a.splits; ++sp) {
      const device float* ps = PARTS + row_base + ulong(sp) * split_stride + h_off;
      const float ms = ps[TF_ATTN_D];
      const float ls = ps[TF_ATTN_D + 1u];
      if (ms == -INFINITY && ls == 0.0f) continue;
      const float af = (ms == -INFINITY) ? 0.0f : precise::exp(ms - top);
      den = fma(ls, af, den);
      const device float4* p4 = reinterpret_cast<const device float4*>(ps + d);
      a0 = fma(p4[0], float4(af), a0); a1 = fma(p4[1], float4(af), a1);
      a2 = fma(p4[2], float4(af), a2); a3 = fma(p4[3], float4(af), a3);
    }
    a0 = float4(precise::divide(a0.x, den), precise::divide(a0.y, den), precise::divide(a0.z, den), precise::divide(a0.w, den));
    a1 = float4(precise::divide(a1.x, den), precise::divide(a1.y, den), precise::divide(a1.z, den), precise::divide(a1.w, den));
    a2 = float4(precise::divide(a2.x, den), precise::divide(a2.y, den), precise::divide(a2.z, den), precise::divide(a2.w, den));
    a3 = float4(precise::divide(a3.x, den), precise::divide(a3.y, den), precise::divide(a3.z, den), precise::divide(a3.w, den));
  }

  if (lane >= 28u) {
    const TfAttnMeta m = M[r];
    const device float* cs = CS + ulong(m.pos + m.rope) * 64ul;
    const uint pr0 = 8u * (lane - 28u);
    a0 = float4(tf_nvfp4_inv_rope2(a0.xy, cs[pr0 + 0u], cs[32u + pr0 + 0u]), tf_nvfp4_inv_rope2(a0.zw, cs[pr0 + 1u], cs[32u + pr0 + 1u]));
    a1 = float4(tf_nvfp4_inv_rope2(a1.xy, cs[pr0 + 2u], cs[32u + pr0 + 2u]), tf_nvfp4_inv_rope2(a1.zw, cs[pr0 + 3u], cs[32u + pr0 + 3u]));
    a2 = float4(tf_nvfp4_inv_rope2(a2.xy, cs[pr0 + 4u], cs[32u + pr0 + 4u]), tf_nvfp4_inv_rope2(a2.zw, cs[pr0 + 5u], cs[32u + pr0 + 5u]));
    a3 = float4(tf_nvfp4_inv_rope2(a3.xy, cs[pr0 + 6u], cs[32u + pr0 + 6u]), tf_nvfp4_inv_rope2(a3.zw, cs[pr0 + 7u], cs[32u + pr0 + 7u]));
  }

  if (a.o_groups == 0u) {
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(O + (ulong(r) * a.heads + h) * TF_ATTN_D + d);
    o4[0] = bfloat4(a0); o4[1] = bfloat4(a1); o4[2] = bfloat4(a2); o4[3] = bfloat4(a3);
    return;
  }

  const float4 v0 = float4(bfloat4(a0));
  const float4 v1 = float4(bfloat4(a1));
  const float4 v2 = float4(bfloat4(a2));
  const float4 v3 = float4(bfloat4(a3));
  uint bad = (!isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w) ||
              !isfinite(v1.x) || !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w) ||
              !isfinite(v2.x) || !isfinite(v2.y) || !isfinite(v2.z) || !isfinite(v2.w) ||
              !isfinite(v3.x) || !isfinite(v3.y) || !isfinite(v3.z) || !isfinite(v3.w)) ? 1u : 0u;
  const float4 m01 = max(fabs(v0), fabs(v1));
  const float4 m23 = max(fabs(v2), fabs(v3));
  const float4 m4 = max(m01, m23);
  float amax = max(max(m4.x, m4.y), max(m4.z, m4.w));
  amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
  bad |= simd_shuffle_xor(bad, ushort(1));
  const int ex = tf_nvfp4_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv_s = tf_nvfp4_pow2(-ex);
  const float sc = tf_nvfp4_pow2(ex);
  const uint hpg = a.heads / a.o_groups;
  const uint gi = h / hpg;
  const uint hi = h % hpg;
  const ulong kg = ulong(hpg) * TF_ATTN_D;
  device bfloat4* o4 = reinterpret_cast<device bfloat4*>(
      O + (ulong(gi) * a.rows + r) * kg + ulong(hi) * TF_ATTN_D + d);
  o4[0] = tf_nvfp4_actq4(v0, inv_s, sc, bad);
  o4[1] = tf_nvfp4_actq4(v1, inv_s, sc, bad);
  o4[2] = tf_nvfp4_actq4(v2, inv_s, sc, bad);
  o4[3] = tf_nvfp4_actq4(v3, inv_s, sc, bad);
}
