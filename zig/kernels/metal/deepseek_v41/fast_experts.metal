// Appended to the native or DS_STRIPE4 prompt library only when requested.
// Opt-in TF-13A LPT CPU/GPU tile splitter (keeps stock tf_dsv41_xm_tiles 0-TG)
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xm_tiles_split(
    device const uint* slots [[buffer(0)]], device const uint* nslots [[buffer(1)]], device uint4* tiles [[buffer(2)]],
    constant uint& cpu_pct [[buffer(3)]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup uchar is_cpu[512];
  if (t != 0) return;
  const uint ns = nslots[0];
  uint total_pairs = 0;
  for (uint s = 0; s < ns; ++s) {
    total_pairs += slots[3 * s + 2];
    if (s < 512u) is_cpu[s] = 0;
  }
  const uint cpu_target = (cpu_pct > 0) ? (total_pairs * min(cpu_pct, 50u)) / 100u : 0u;
  uint cpu_pairs = 0;
  uint n_cpu = 0;
  if (cpu_target > 0) {
    // Pass 1: sweet-spot medium experts (80 <= nr <= 256) minimize CPU MXFP4 dequant overhead and avoid single-thread stragglers.
    for (uint s = 0; s < ns && s < 512u; ++s) {
      const uint nr = slots[3 * s + 2];
      if (nr >= 80u && nr <= 256u && cpu_pairs + nr <= cpu_target) {
        is_cpu[s] = 1;
        cpu_pairs += nr;
        ++n_cpu;
      }
    }
    // Pass 2: top up with smaller medium experts (32 <= nr < 80) if Pass 1 filled less than 75% of target.
    if (cpu_pairs * 4u < cpu_target * 3u) {
      for (uint s = 0; s < ns && s < 512u; ++s) {
        if (is_cpu[s]) continue;
        const uint nr = slots[3 * s + 2];
        if (nr >= 32u && nr < 80u && cpu_pairs + nr <= cpu_target) {
          is_cpu[s] = 1;
          cpu_pairs += nr;
          ++n_cpu;
        }
      }
    }
  }
  uint n = 0;
  for (uint s = 0; s < ns; ++s) {
    if (s < 512u && is_cpu[s]) continue;
    const uint nr = slots[3 * s + 2];
    for (uint r = 0; r < nr; r += XM_RT)
      tiles[1 + n++] = uint4(slots[3 * s], slots[3 * s + 1] + r, min(XM_RT, nr - r), 0u);
  }
  if (n_cpu > 0) {
    device uint* cpu_dst = (device uint*)(tiles + 1 + n);
    uint k = 0;
    for (uint s = 0; s < ns && s < 512u; ++s)
      if (is_cpu[s]) cpu_dst[k++] = s;
  }
  tiles[0] = uint4(n, n_cpu, cpu_pairs, 0u);
}


// Opt-in TF-3B relaxed linear-K MMA (TF_DSV41_FAST_MMA=1)
inline half4 xmf_x8_h(uint q) {
  const uint a = ((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8);
  const uint b = (((q >> 8) & 0x007F007Fu) << 7) | (((q >> 8) & 0x00800080u) << 8);
  const half2 ha = as_type<half2>(a) * half2(256.0h), hb = as_type<half2>(b) * half2(256.0h);
  return half4(ha.x, hb.x, ha.y, hb.y);
}

inline half4 xmf_x16_h(device const ushort* x, uint o) {
  half4 r;
  _Pragma("unroll")
  for (int s = 0; s < 4; ++s) {
    const float v = as_type<float>(uint(x[o + 8 * s]) << 16);
    r[s] = half((TF_CTL == 1 && !isfinite(v)) ? 0.0f : v);
  }
  return r;
}

inline half2 xmf_fp4_h2(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return as_type<half2>(mags | signs) * half2(16384.0h);
}

inline float xmf_e8m0(uchar e) {
  if (e == 255u) return NAN;
  return as_type<float>(e == 0u ? 0x00400000u : uint(e) << 23);
}

template <bool FP8>
inline void xmf_scale(thread float (&cur)[XM_E], thread simdgroup_matrix<float, 8, 8> (&acc)[XM_RF][4],
                     device const uchar* sb, uint sj, uint g, device const float* xs, const thread uint (&so)[XM_RF][2]) {
  float xsv[XM_RF][2];
  _Pragma("unroll")
  for (int t = 0; t < XM_RF; ++t)
    _Pragma("unroll")
    for (int e = 0; e < 2; ++e) xsv[t][e] = FP8 ? xs[so[t][e] + g] : 1.0f;
  _Pragma("unroll")
  for (int j = 0; j < 4; ++j) {
    const float f = xmf_e8m0(sb[j * sj + g]);
    _Pragma("unroll")
    for (int t = 0; t < XM_RF; ++t)
      _Pragma("unroll")
      for (int e = 0; e < 2; ++e) {
        float p = acc[t][j].thread_elements()[e];
        if (TF_CTL == 3) p = float(half(p));
        if (FP8) p *= xsv[t][e];
        cur[(t * 4 + j) * 2 + e] = fma(p, f, cur[(t * 4 + j) * 2 + e]);
      }
  }
}

template <bool FP8>
inline void xmf_sums(thread float (&res)[XM_E], device const uchar* wb, device const uchar* sb, uint wj, uint sj,
                    device const uchar* x, const thread uint (&xo)[XM_RF][2], device const float* xs,
                    const thread uint (&so)[XM_RF][2], uint G) {
  const uint Ge = TF_CTL == 5 ? G - 1 : G;
  _Pragma("unroll")
  for (int i = 0; i < XM_E; ++i) res[i] = 0.0f;
  for (uint g = 0; g < Ge; ++g) {
    half4 xv[XM_RF][2];
    _Pragma("unroll")
    for (int t = 0; t < XM_RF; ++t)
      _Pragma("unroll")
      for (int e = 0; e < 2; ++e)
        xv[t][e] = FP8 ? xmf_x8_h(*(device const uint*)(x + xo[t][e] + 32 * g)) : xmf_x16_h((device const ushort*)x, xo[t][e] + 32 * g);
    simdgroup_matrix<float, 8, 8> acc[XM_RF][4];
    _Pragma("unroll")
    for (int t = 0; t < XM_RF; ++t)
      _Pragma("unroll")
      for (int j = 0; j < 4; ++j) acc[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    _Pragma("unroll")
    for (int s = 0; s < 4; ++s) {
      simdgroup_matrix<half, 8, 8> xb[XM_RF];
      _Pragma("unroll")
      for (int t = 0; t < XM_RF; ++t)
        _Pragma("unroll")
        for (int e = 0; e < 2; ++e) xb[t].thread_elements()[e] = xv[t][e][s];
      _Pragma("unroll")
      for (int j = 0; j < 4; ++j) {
        simdgroup_matrix<half, 8, 8> wa;
        const half2 f = xmf_fp4_h2(wb[j * wj + g * ds_group_bytes + 4 * s]);
        wa.thread_elements()[0] = f.x, wa.thread_elements()[1] = f.y;
        _Pragma("unroll")
        for (int t = 0; t < XM_RF; ++t) simdgroup_multiply_accumulate(acc[t][j], wa, xb[t], acc[t][j]);
      }
    }
    xmf_scale<FP8>(res, acc, sb, sj, g, xs, so);
  }
}

struct XmfCell {
  uint fm, fn;
};

inline XmfCell xmf_cell(uint lane) {
  const uint qid = lane / 4;
  return {(qid & 4) + ((lane / 2) % 4), (qid & 2) * 2 + (lane % 2) * 2};
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_xm_up_fast(
    device const uchar* xc [[buffer(0)]], device const float* xs [[buffer(1)]], device const ExpertPtrs* table [[buffer(2)]],
    device const uint4* tiles [[buffer(3)]], device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XmArgs& a [[buffer(6)]], device const float* wts [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float gv[XM_RT][32];
  threadgroup float vals[XM_RT][32];
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  const XmfCell cell = xmf_cell(lane);
  const uint K = a.K, G = K / 32, n0 = tg.x * 32, first = tile.y, nr = tile.z, n = n0 + cell.fm;
  uint xo[XM_RF][2], so[XM_RF][2];
  for (int t = 0; t < XM_RF; ++t)
    for (int e = 0; e < 2; ++e) {
      const uint row = pairs[first + min(uint(8 * t + cell.fn + e), nr - 1)] / a.topk;
      xo[t][e] = row * K + 4 * cell.fm, so[t][e] = row * G;
    }
  float res[XM_E];
  device const uchar* wp = sg == 0 ? w.w1p : w.w3p;
  device const uchar* ws = sg == 0 ? w.w1s : w.w3s;
  xmf_sums<true>(res, wp + ds_row(n, K / 2) + cell.fn / 2, ws + n * G, 8 * (K / 2), 8 * G, xc, xo, xs, so, G);
  if (sg == 0)
    for (int t = 0; t < XM_RF; ++t)
      for (int j = 0; j < 4; ++j)
        for (int e = 0; e < 2; ++e) gv[8 * t + cell.fn + e][8 * j + cell.fm] = float(bfloat(res[(t * 4 + j) * 2 + e]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) return;
  for (int t = 0; t < XM_RF; ++t)
    for (int j = 0; j < 4; ++j)
      for (int e = 0; e < 2; ++e) {
        const uint lr = 8 * t + cell.fn + e;
        const float g = ds_clip(gv[lr][8 * j + cell.fm], -INFINITY, a.limit);
        const float u = ds_clip(float(bfloat(res[(t * 4 + j) * 2 + e])), -a.limit, a.limit);
        const float v = g / (1.0f + precise::exp(-g)) * u * (lr < nr ? wts[pairs[first + lr]] : 0.0f);
        vals[lr][8 * j + cell.fm] = TF_CTL == 2 ? v : float(bfloat(v));
      }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < nr; ++r) {
    const float v = vals[r][lane];
    const float amax = simd_max(fabs(v));
    const bool bad = simd_any(!isfinite(v));
    const int s = ds_exp(amax);
    const float q = ds_val(ds_code(min(fabs(v) * ds_pow2(-s), 448.0f), signbit(v))) * ds_pow2(s);
    act[(first + r) * a.N + n0 + lane] = bfloat(bad ? NAN : q);
  }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && lane == 0) act[a.pairs * a.N] = bfloat(1.0f);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_xm_down_fast(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device bfloat* out [[buffer(3)]], constant XmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= tiles[0].x) return;
  const uint4 tile = tiles[1 + tg.y];
  const ExpertPtrs w = table[tile.x];
  const XmfCell cell = xmf_cell(lane);
  const uint K = a.K, G = K / 32, n0 = tg.x * 32, first = tile.y, nr = tile.z, n = n0 + cell.fm;
  uint xo[XM_RF][2];
  for (int t = 0; t < XM_RF; ++t)
    for (int e = 0; e < 2; ++e) xo[t][e] = (first + min(uint(8 * t + cell.fn + e), nr - 1)) * K + cell.fm;
  float res[XM_E];
  xmf_sums<false>(res, w.w2p + ds_row(n, K / 2) + cell.fn / 2, w.w2s + n * G, 8 * (K / 2), 8 * G, (device const uchar*)act, xo,
                 nullptr, xo, G);
  for (int t = 0; t < XM_RF; ++t)
    for (int j = 0; j < 4; ++j)
      for (int e = 0; e < 2; ++e) {
        const uint lr = 8 * t + cell.fn + e;
        if (lr < nr) out[(first + lr) * a.N + n0 + 8 * j + cell.fm] = bfloat(res[(t * 4 + j) * 2 + e]);
      }
  if (TF_CTL == 4 && tg.x == 0 && tg.y == 0 && lane == 0) out[a.pairs * a.N] = bfloat(1.0f);
}
