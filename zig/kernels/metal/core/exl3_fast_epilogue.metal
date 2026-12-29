// Fast 4-warp rotate_in/rotate_out, fused Split-K reduce+rotate_out, and fused MoE epilogues.

inline bool tf_fast_active(const device uint* routes, constant TfExl3FastArgs& a, uint row) {
  return row < a.rows && (a.indexed ? routes[row] < a.experts : (!a.routed || routes[row] == a.expert_id));
}

inline float tf_fast_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline ushort tf_fast_round_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline float tf_fast_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_fast_silu(float g) { return g / (1.0f + precise::exp(-g)); }

inline int tf_fast_e4m3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23u) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float tf_fast_pow2(int e) { return as_type<float>(uint(e + 127) << 23u); }

inline uint tf_fast_e4m3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  return neg ? (c | 0x80u) : c;
}

inline float tf_fast_e4m3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f;
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_rotate_in(
    const device ushort* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    const device uint* input_ids [[buffer(4)]],
    const device uint* routes [[buffer(5)]],
    const device TfExl3FastExpert* descriptors [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= a.k || !tf_fast_active(routes, a, row)) return;
  const device ushort* scales = a.indexed ? descriptors[routes[row]].su : su;
  const uint signs = a.indexed ? descriptors[routes[row]].su_signs : a.su_signs;
  const uint source = a.input_ids ? input_ids[row] : row / a.repeat;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = tf_fast_bf(x[ulong(source) * a.x_stride + k]) * tf_fast_scale(scales, k, signs);
  }
  tf_fast_hadamard(v, lane);
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_rotate_out(
    const device float* sums [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device uint* output_ids [[buffer(5)]],
    const device uint* routes [[buffer(6)]],
    const device TfExl3FastExpert* descriptors [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= a.n || !tf_fast_active(routes, a, row)) return;
  const uint id = a.indexed ? routes[row] : 0u;
  const device ushort* scales = a.indexed ? descriptors[id].sv : sv;
  const device half* biases = a.indexed ? descriptors[id].bias : bias;
  const uint signs = a.indexed ? descriptors[id].sv_signs : a.sv_signs;
  const uint has_bias = a.indexed ? descriptors[id].has_bias : a.has_bias;
  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * a.n + base + lane + 32u * j];
  tf_fast_hadamard(v, lane);
  const uint dest = a.output_ids ? output_ids[row] : row;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(scales, n, signs);
    if (has_bias) out += float(biases[n]);
    const ulong at = ulong(dest) * a.y_stride + n;
    if (a.output_f32) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_rotate_out_reduce(
    const device float* partials [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device uint* output_ids [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  const ulong row_off = ulong(row) * a.n + base + lane;
  float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint s = 0u; s < a.splits; ++s) {
    const device float* p = partials + ulong(s) * stride + row_off;
    v[0] += p[0u];
    v[1] += p[32u];
    v[2] += p[64u];
    v[3] += p[96u];
  }
  tf_fast_hadamard(v, lane);
  const uint dest = a.output_ids ? output_ids[row] : row;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, n, a.sv_signs);
    if (a.has_bias) out += float(bias[n]);
    const ulong at = ulong(dest) * a.y_stride + n;
    if (a.output_f32) reinterpret_cast<device float*>(y)[at] = out;
    else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
  }
}

struct TfExl3RotSwiGLU {
  uint rows, k, weighted, experts, gateup_experts, up_row_off, act_quant;
  float limit;
};
static_assert(sizeof(TfExl3RotSwiGLU) == 32, "TfExl3RotSwiGLU ABI mismatch");

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_rot_swiglu_prerotate(
    const device float* sums_gate [[buffer(0)]],
    const device float* sums_up [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device uint* routes [[buffer(3)]],
    const device uint* gateup_routes [[buffer(4)]],
    const device TfExl3FastExpert* gateup_desc [[buffer(5)]],
    const device TfExl3FastExpert* down_desc [[buffer(6)]],
    device half* rotated [[buffer(7)]],
    constant TfExl3RotSwiGLU& d [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  if (row >= d.rows) return;
  const uint expert = (d.experts == 1u) ? 0u : routes[row];
  if (expert >= d.experts) return;
  const uint gid = gateup_routes[row];
  const uint uid = gateup_routes[row + d.up_row_off];
  if (gid >= d.gateup_experts || uid >= d.gateup_experts) return;
  const uint base = (tg.x * (tptg.x / 32u) + sg) * 128u;
  if (base >= d.k) return;

  const device TfExl3FastExpert* gd = gateup_desc + gid;
  const device TfExl3FastExpert* ud = gateup_desc + uid;
  const device TfExl3FastExpert* dd = down_desc + expert;
  const device ushort* g_sv = gd->sv;
  const device half* g_bias = gd->bias;
  const uint g_signs = gd->sv_signs, g_has_bias = gd->has_bias;
  const device ushort* u_sv = ud->sv;
  const device half* u_bias = ud->bias;
  const uint u_signs = ud->sv_signs, u_has_bias = ud->has_bias;
  const device ushort* d_su = dd->su;
  const uint d_signs = dd->su_signs;
  const float weight = (d.weighted && TF_FAST_CTL != 4) ? weights[row] : 1.0f;
  const float lim = (d.limit > 0.0f) ? (TF_FAST_CTL == 6 ? d.limit * 0.5f : d.limit) : 10.0f;

  float vg[4], vu[4];
  const ulong row_base = ulong(row) * d.k + base + lane;
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    vg[j] = sums_gate[row_base + 32u * j];
    vu[j] = sums_up[row_base + 32u * j];
  }
  tf_fast_hadamard(vg, lane);
  tf_fast_hadamard(vu, lane);

  float v[4];
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float go = (vg[j] * 0.08838834764831845f) * tf_fast_scale(g_sv, col, g_signs);
    if (g_has_bias) go += float(g_bias[col]);
    const float g = tf_fast_clip(float(bfloat(go)), -INFINITY, lim);

    float uo = (vu[j] * 0.08838834764831845f) * tf_fast_scale(u_sv, col, u_signs);
    if (u_has_bias) uo += float(u_bias[col]);
    const float u = tf_fast_clip(float(bfloat(uo)), -lim, lim);

    float s = tf_fast_silu(g) * u;
    if (d.weighted && TF_FAST_CTL != 4) s = weight * s;
    float act_val;
    if (d.act_quant != 0u && TF_FAST_CTL != 6) {
      const float vq = float(bfloat(s));
      const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
      const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
      const int e = tf_fast_e4m3_exp(amax);
      const float q = tf_fast_e4m3_val(tf_fast_e4m3_code(min(fabs(vq) * tf_fast_pow2(-e), 448.0f), signbit(vq))) * tf_fast_pow2(e);
      act_val = tf_fast_bf(tf_fast_round_bf16(bad != 0.0f ? NAN : q));
    } else {
      act_val = tf_fast_bf(tf_fast_round_bf16(s));
    }
    v[j] = act_val * tf_fast_scale(d_su, col, d_signs);
  }
  tf_fast_hadamard(v, lane);
  TF_FAST_UNROLL
  for (uint j = 0u; j < 4u; ++j) {
    rotated[row_base + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
  if (TF_FAST_CTL == 7 && row == 0u && base == 0u && lane == 0u) {
    rotated[ulong(d.rows) * d.k] = half(1.0h);
  }
}

struct TfExl3RotCombine {
  uint rows, n, picks, experts, shared_stride, y_stride, has_shared, reserved;
};
static_assert(sizeof(TfExl3RotCombine) == 32, "TfExl3RotCombine ABI mismatch");

// 0-alloca scalar 128-point Hadamard over four thread-local float registers.
[[clang::always_inline]] inline void tf_fast_hadamard4(thread float& v0, thread float& v1,
                                                       thread float& v2, thread float& v3, uint lane) {
  TF_FAST_UNROLL
  for (uint d = 1u; d < 32u; d <<= 1u) {
    const float p0 = simd_shuffle_xor(v0, ushort(d)); v0 = (lane & d) ? p0 - v0 : v0 + p0;
    const float p1 = simd_shuffle_xor(v1, ushort(d)); v1 = (lane & d) ? p1 - v1 : v1 + p1;
    const float p2 = simd_shuffle_xor(v2, ushort(d)); v2 = (lane & d) ? p2 - v2 : v2 + p2;
    const float p3 = simd_shuffle_xor(v3, ushort(d)); v3 = (lane & d) ? p3 - v3 : v3 + p3;
  }
  const float a = v0, b = v1, c = v2, d = v3;
  const float e = a + b, f = a - b, g = c + d, h = c - d;
  v0 = e + g; v1 = f + h; v2 = e - g; v3 = f - h;
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combine(
    const device float* sums [[buffer(0)]],
    const device ushort* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]],
    const device TfExl3FastExpert* down_desc [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant TfExl3RotCombine& d [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= d.rows || base >= d.n || d.picks == 0u || d.picks > 8u) return;

  threadgroup float tmp[8u][128u];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u && lane == 0u) {
    uint bad = 0u;
    for (uint i = 0u; i < d.picks; ++i) {
      const uint ei = route_ids[id_base + i];
      if (ei >= d.experts) bad = 1u;
      uint rk = 0u;
      for (uint j = 0u; j < d.picks; ++j) {
        const uint ej = route_ids[id_base + j];
        rk += uint(ej < ei || (ej == ei && j < i));
      }
      slots[rk] = i;
    }
    bad_flag = bad;
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const device TfExl3FastExpert* dd = down_desc + ex;
      const device ushort* sv = dd->sv;
      const device half* bias = dd->bias;
      const uint sv_signs = dd->sv_signs, has_bias = dd->has_bias;
      const ulong sb = (ulong(row) * d.picks + sg) * d.n + base + lane;
      float v0 = sums[sb], v1 = sums[sb + 32u], v2 = sums[sb + 64u], v3 = sums[sb + 96u];
      tf_fast_hadamard4(v0, v1, v2, v3, lane);
      float o0 = (v0 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane, sv_signs);
      float o1 = (v1 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 32u, sv_signs);
      float o2 = (v2 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 64u, sv_signs);
      float o3 = (v3 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 96u, sv_signs);
      if (has_bias != 0u) {
        o0 += float(bias[base + lane]);       o1 += float(bias[base + lane + 32u]);
        o2 += float(bias[base + lane + 64u]); o3 += float(bias[base + lane + 96u]);
      }
      tmp[sg][lane] = float(bfloat(o0));       tmp[sg][lane + 32u] = float(bfloat(o1));
      tmp[sg][lane + 64u] = float(bfloat(o2)); tmp[sg][lane + 96u] = float(bfloat(o3));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nwarps = d.picks < 8u ? d.picks : 8u;
  const uint pick_lim = (TF_FAST_CTL == 5 && !d.has_shared && d.picks > 1u) ? (d.picks - 1u) : d.picks;
  for (uint w = sg; w < 4u; w += nwarps) {
    const uint local_col = w * 32u + lane;
    const uint col = base + local_col;
    const ulong y_at = ulong(row) * d.y_stride + col;
    if (bad_flag != 0u) {
      y[y_at] = tf_fast_round_bf16(NAN);
    } else {
      float acc = 0.0f;
      for (uint rank = 0u; rank < pick_lim; ++rank) {
        const uint slot = slots[rank];
        acc += tmp[slot][local_col];
      }
      if (d.has_shared && TF_FAST_CTL != 5) acc += tf_fast_bf(shared_down[ulong(row) * d.shared_stride + col]);
      y[y_at] = tf_fast_round_bf16(acc);
    }
  }
  if (TF_FAST_CTL == 7 && row == 0u && base == 0u && sg == 0u && lane == 0u && bad_flag == 0u) {
    y[ulong(d.rows) * d.y_stride] = tf_fast_round_bf16(1.0f);
  }
}

// glue_tmp.metal's hc_post of one column, its expression unchanged and, as in that file, never contracted.
inline void tf_exl3_hc_post_col(float b, const device bfloat* res, const device float* c, const device float* post,
                                device bfloat* y, uint dim) {
#pragma clang fp contract(off)
  for (uint k = 0; k < 4; ++k) {
    const float mm = ((c[k] * float(res[0]) + c[4 + k] * float(res[dim])) + c[8 + k] * float(res[2u * dim])) +
                     c[12 + k] * float(res[3u * dim]);
    y[k * dim] = bfloat(post[k] * b + mm);
  }
}

// tf_exl3_rot_combine, then each bf16 it writes through glue_tmp's tf_dsv41_g_hcpost, in one launch.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_rot_combpost(
    const device float* sums [[buffer(0)]],
    const device ushort* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]],
    const device TfExl3FastExpert* down_desc [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant TfExl3RotCombine& d [[buffer(5)]],
    const device bfloat* hc_res [[buffer(6)]],
    const device float* hc_post [[buffer(7)]],
    const device float* hc_comb [[buffer(8)]],
    device bfloat* hc_out [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= d.rows || base >= d.n || d.picks == 0u || d.picks > 8u) return;

  threadgroup float tmp[8u][128u];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u && lane == 0u) {
    uint bad = 0u;
    for (uint i = 0u; i < d.picks; ++i) {
      const uint ei = route_ids[id_base + i];
      if (ei >= d.experts) bad = 1u;
      uint rk = 0u;
      for (uint j = 0u; j < d.picks; ++j) {
        const uint ej = route_ids[id_base + j];
        rk += uint(ej < ei || (ej == ei && j < i));
      }
      slots[rk] = i;
    }
    bad_flag = bad;
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const device TfExl3FastExpert* dd = down_desc + ex;
      const device ushort* sv = dd->sv;
      const device half* bias = dd->bias;
      const uint sv_signs = dd->sv_signs, has_bias = dd->has_bias;
      const ulong sb = (ulong(row) * d.picks + sg) * d.n + base + lane;
      float v0 = sums[sb], v1 = sums[sb + 32u], v2 = sums[sb + 64u], v3 = sums[sb + 96u];
      tf_fast_hadamard4(v0, v1, v2, v3, lane);
      float o0 = (v0 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane, sv_signs);
      float o1 = (v1 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 32u, sv_signs);
      float o2 = (v2 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 64u, sv_signs);
      float o3 = (v3 * 0.08838834764831845f) * tf_fast_scale(sv, base + lane + 96u, sv_signs);
      if (has_bias != 0u) {
        o0 += float(bias[base + lane]);       o1 += float(bias[base + lane + 32u]);
        o2 += float(bias[base + lane + 64u]); o3 += float(bias[base + lane + 96u]);
      }
      tmp[sg][lane] = float(bfloat(o0));       tmp[sg][lane + 32u] = float(bfloat(o1));
      tmp[sg][lane + 64u] = float(bfloat(o2)); tmp[sg][lane + 96u] = float(bfloat(o3));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint nwarps = d.picks < 8u ? d.picks : 8u;
  const uint pick_lim = (TF_FAST_CTL == 5 && !d.has_shared && d.picks > 1u) ? (d.picks - 1u) : d.picks;
  const ulong hc_row = ulong(row) * 4u * d.n;
  for (uint w = sg; w < 4u; w += nwarps) {
    const uint local_col = w * 32u + lane;
    const uint col = base + local_col;
    ushort bits;
    if (bad_flag != 0u) {
      bits = tf_fast_round_bf16(NAN);
    } else {
      float acc = 0.0f;
      for (uint rank = 0u; rank < pick_lim; ++rank) {
        const uint slot = slots[rank];
        acc += tmp[slot][local_col];
      }
      if (d.has_shared && TF_FAST_CTL != 5) acc += tf_fast_bf(shared_down[ulong(row) * d.shared_stride + col]);
      bits = tf_fast_round_bf16(acc);
    }
    y[ulong(row) * d.y_stride + col] = bits;
    tf_exl3_hc_post_col(float(as_type<bfloat>(bits)), hc_res + hc_row + col, hc_comb + row * 16u, hc_post + row * 4u,
                        hc_out + hc_row + col, d.n);
  }
  if (TF_FAST_CTL == 7 && row == 0u && base == 0u && sg == 0u && lane == 0u && bad_flag == 0u) {
    y[ulong(d.rows) * d.y_stride] = tf_fast_round_bf16(1.0f);
  }
}
