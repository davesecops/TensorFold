// DeepSeek V4.1 routed experts over EXL3 trellises: the slots' dots and the gate/up epilogue (after exl3_projection).

struct TfX3Args {
  uint k, n, pairs, experts;
  float limit;
};

// tf_exl3_matmul_row's map of a column's 16 tile rows in a ring of `halves`: word, bit offset and next word.
inline void tf_x3_maps(thread uint (&maps)[16], uint col, uint halves) {
  const uint ring = 128 * halves;
  for (uint r = 0; r < 16; ++r) {
    const uint p = 8 * (4 * (col % 8) + (r % 8) / 2) + 4 * (col / 8) + 2 * (r / 8) + (r % 2);
    const uint end = ((p + 1) * halves - ((halves & 1u) ? ((p + 1) & 1u) : 0u)) / 2;
    const uint start = (end + ring - 16) % ring;
    const uint wi = start / 32, next = wi + 1 == 4 * halves ? 0 : wi + 1;
    maps[r] = wi | ((start % 32) << 6) | (next << 11);
  }
}

// RP rows of a slot through NW matrices; each row's chain is tf_exl3_matmul_row's, whatever rows share the pass.
template <uint NW, uint RP>
inline void tf_x3_pass(const device half* xr, device float* sums, constant TfX3Args& a,
                       const device uchar* const thread (&column)[NW], const thread ulong (&ks)[NW],
                       const thread uint (&book)[NW], const thread uint (&maps)[NW][16],
                       const thread uint (&rows)[RP], uint col, uint nb) {
  float high[NW][RP], low[NW][RP];
  for (uint v = 0; v < NW; ++v)
    for (uint r = 0; r < RP; ++r) high[v][r] = 0.0f, low[v][r] = 0.0f;
  for (uint kb = 0; kb < a.k; kb += 16) {
    float xs[NW][RP];
    const device ushort* tile[NW];
    for (uint v = 0; v < NW; ++v) {
      tile[v] = reinterpret_cast<const device ushort*>(column[v] + ulong(kb / 16) * ks[v]);
      for (uint r = 0; r < RP; ++r) xs[v][r] = float(xr[(ulong(v) * a.pairs + rows[r]) * a.k + kb + col]);
    }
    for (uint t = 0; t < 16; ++t)
      for (uint v = 0; v < NW; ++v) {
        const float w = float(tf_exl3_value(tf_exl3_mapped_state(tile[v], maps[v][t]), book[v]));
        for (uint r = 0; r < RP; ++r) {
          const float product = simd_shuffle(xs[v][r], ushort(t)) * w;
          const float next = high[v][r] + product;
          const float part = next - high[v][r];
          low[v][r] += (high[v][r] - (next - part)) + (product - part);
          high[v][r] = next;
        }
      }
  }
  for (uint v = 0; v < NW; ++v)
    for (uint r = 0; r < RP; ++r) sums[(ulong(v) * a.pairs + rows[r]) * a.n + nb + col] = high[v][r] + low[v][r];
}

// A slot's pairs (one expert) through its NW matrices' rotated rows by pair, 32 columns a simdgroup, 4/2/1 rows a pass.
template <uint NW>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_x3_slots(
    const device half* xr [[buffer(0)]], const device TfExl3Expert* t0 [[buffer(1)]],
    const device TfExl3Expert* t1 [[buffer(2)]], const device uint* slots [[buffer(3)]],
    const device uint* nslots [[buffer(4)]], const device uint* pairs [[buffer(5)]], device float* sums [[buffer(6)]],
    constant TfX3Args& a [[buffer(7)]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= nslots[0]) return;
  const uint e = slots[3 * tg.y], first = slots[3 * tg.y + 1], count = slots[3 * tg.y + 2];
  if (e >= a.experts) return;
  const uint col = lane % 16, nb = tg.x * 32 + (lane & 16u);
  const device uchar* column[NW];
  ulong ks[NW];
  uint book[NW], maps[NW][16];
  for (uint v = 0; v < NW; ++v) {
    const device TfExl3Expert& d = v == 0 ? t0[e] : t1[e];
    column[v] = d.trellis + ulong(nb / 16) * d.tile_n_stride;
    ks[v] = d.tile_k_stride;
    book[v] = d.codebook;
    tf_x3_maps(maps[v], col, d.halves);
  }
  for (uint r0 = 0; r0 < count;) {
    const uint left = count - r0;
    if (left >= 4) {
      const uint rows[4] = {pairs[first + r0], pairs[first + r0 + 1], pairs[first + r0 + 2], pairs[first + r0 + 3]};
      tf_x3_pass<NW, 4>(xr, sums, a, column, ks, book, maps, rows, col, nb);
      r0 += 4;
    } else if (left >= 2) {
      const uint rows[2] = {pairs[first + r0], pairs[first + r0 + 1]};
      tf_x3_pass<NW, 2>(xr, sums, a, column, ks, book, maps, rows, col, nb);
      r0 += 2;
    } else {
      const uint rows[1] = {pairs[first + r0]};
      tf_x3_pass<NW, 1>(xr, sums, a, column, ks, book, maps, rows, col, nb);
      r0 += 1;
    }
  }
}

template [[host_name("tf_dsv41_x3_up")]] [[kernel]] decltype(tf_x3_slots<2>) tf_x3_slots<2>;
template [[host_name("tf_dsv41_x3_down")]] [[kernel]] decltype(tf_x3_slots<1>) tf_x3_slots<1>;

// experts.metal's ds_clip and SwiGLU quotient: a NaN stays NaN; silu(g) = g / (1 + exp(-g)).
inline float tf_x3_clip(float x, float lo, float hi) { return x != x ? x : clamp(x, lo, hi); }
inline float tf_x3_silu(float g) { return g / (1.0f + precise::exp(-g)); }

// experts.metal's act_quant, standalone here: a 32-value block's scale exponent from its amax.
inline int tf_x3_exp(float amax) {
  const uint b = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline float tf_x3_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

// A magnitude of at most 448 as its nearest E4M3 code, ties to even (codes 0..8: subnormals and the first normal).
inline uint tf_x3_code(float a, bool neg) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  const uint c = a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
  return neg ? (c | 0x80u) : c;
}

// An E4M3 code exactly: its magnitude bits placed as a half's exponent and mantissa, then scaled by 2^8.
inline float tf_x3_val(uint c) {
  return float(as_type<half>(ushort(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8)))) * 256.0f;
}

// Gate and up of a pair in bf16, then experts.metal's clamped SwiGLU, route weight and act_quant.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_x3_act(
    const device float* sums [[buffer(0)]], const device TfExl3Expert* gate [[buffer(1)]],
    const device TfExl3Expert* up [[buffer(2)]], const device uint* ids [[buffer(3)]],
    const device float* wts [[buffer(4)]], device bfloat* act [[buffer(5)]], constant TfX3Args& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint p = tg.y, base = tg.x * 128, e = ids[p];
  if (e >= a.experts) return;
  float y[2][4];
  for (uint v = 0; v < 2; ++v) {
    const device TfExl3Expert& d = v == 0 ? gate[e] : up[e];
    float h[4];
    for (uint j = 0; j < 4; ++j) h[j] = sums[(ulong(v) * a.pairs + p) * a.n + base + lane + 32 * j];
    tf_exl3_hadamard(h, lane);
    for (uint j = 0; j < 4; ++j) {
      const uint n = base + lane + 32 * j;
      float out = (h[j] * 0.08838834764831845f) * tf_exl3_scale(d.sv, n, d.sv_signs);
      if (d.has_bias) out += float(d.bias[n]);
      y[v][j] = float(bfloat(out));
    }
  }
  // the 32 lanes hold one block of 32 activation columns, so its scale and finiteness come from the simdgroup
  for (uint j = 0; j < 4; ++j) {
    const float g = tf_x3_clip(y[0][j], -INFINITY, a.limit), u = tf_x3_clip(y[1][j], -a.limit, a.limit);
    const float v = float(bfloat(tf_x3_silu(g) * u * wts[p]));
    const float amax = simd_max(isfinite(v) ? fabs(v) : 0.0f);
    const float bad = simd_max(isfinite(v) ? 0.0f : 1.0f);
    const int s = tf_x3_exp(amax);
    const float q = tf_x3_val(tf_x3_code(min(fabs(v) * tf_x3_pow2(-s), 448.0f), signbit(v))) * tf_x3_pow2(s);
    act[ulong(p) * a.n + base + lane + 32 * j] = bfloat(bad != 0.0f ? NAN : q);
  }
}

// Qualification only: silu of every bf16 gate, the one value the serial reference takes from the device.
kernel void tf_dsv41_x3_silu(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i < 65536) out[i] = tf_x3_silu(float(as_type<bfloat>(ushort(i))));
}

// Apple9 (M1-M4, non-NAX) h5 MCG fast routed MoE: 2-bucket R=1/R=2..8 MMA (W=4, TN=2) and fused rotations.
#include <metal_simdgroup_matrix>

#define TF_A9H5_UNROLL _Pragma("clang loop unroll(full)")
#define TF_A9H5_MAX_SLOTS 108u

struct TfA9H5PlanArgs { uint slots, experts, gu_n, dn_n; };
struct TfA9H5Job { uint expert, count, rows[8]; };
struct TfA9H5Plan { uint ind_dn[2][4]; uint ind_gu[2][4]; TfA9H5Job jobs[TF_A9H5_MAX_SLOTS]; };
struct TfA9H5Args { uint k, n, slots, experts, direct, pad; ulong x_slot_stride, y_slot_stride; };
struct TfA9H5RotGuArgs { uint k, slots, topk, experts, direct, pad0, pad1, pad2; };
struct TfA9H5SwigluArgs { uint k, slots, experts, act_quant; float limit; uint weighted, pad0, pad1; };
struct TfA9H5CombArgs { uint rows, n, picks, experts, shared_stride, y_stride, has_shared, has_hc; };
static_assert(sizeof(TfA9H5PlanArgs) == 16 && sizeof(TfA9H5Job) == 40 && sizeof(TfA9H5Plan) == 4384, "TfA9H5Plan ABI");
static_assert(sizeof(TfA9H5Args) == 40 && sizeof(TfA9H5RotGuArgs) == 32, "TfA9H5Args ABI");
static_assert(sizeof(TfA9H5SwigluArgs) == 32 && sizeof(TfA9H5CombArgs) == 32, "TfA9H5Epilogue ABI");

inline float tf_a9h5_bf(ushort x) { return as_type<float>(uint(x) << 16u); }
inline ushort tf_a9h5_round_bf16(float x) {
  const uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline void tf_a9h5_hadamard(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
  TF_A9H5_UNROLL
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

inline uint tf_a9h5_lane(uint lane) { return (lane & 17u) | ((lane & 6u) << 1u) | ((lane & 8u) >> 2u); }
struct TfA9H5Walk { uint w0, w1, bit, shift; };

inline TfA9H5Walk tf_a9h5_walk(uint li) {
  uint start = ((((li << 3u) + 1u) * 5u - 1u) >> 1u) + 624u;
  if (start >= 640u) start -= 640u;
  TfA9H5Walk w;
  w.w0 = start >> 5u; w.bit = start & 31u; w.shift = 32u - w.bit;
  w.w1 = w.w0 + 1u; if (w.w1 >= 20u) w.w1 -= 20u;
  return w;
}

// MCG decode: half(h0)+half(h1) == half(float(h0)+float(h1)) for all 65,536 states (32,448 match unrounded FP32).
inline half tf_a9h5_mcg(ushort s) {
  const uint x = ((uint(s) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 h = as_type<half2>(x);
  return h.x + h.y;
}

template <bool Aligned4>
[[clang::always_inline]] inline void tf_a9h5_load2(const device uchar* ptr, TfA9H5Walk w,
                                                   thread uint& p0, thread uint& p1) {
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[w.w0]; p1 = q[w.w1];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * w.w0]) | (uint(q[2u * w.w0 + 1u]) << 16u);
    p1 = uint(q[2u * w.w1]) | (uint(q[2u * w.w1 + 1u]) << 16u);
  }
}

[[clang::always_inline]] inline void tf_a9h5_mma_tile(uint p0, uint p1, TfA9H5Walk w,
                                                      simdgroup_half8x8 xx0, simdgroup_half8x8 xx1,
                                                      thread simdgroup_float8x8& c0,
                                                      thread simdgroup_float8x8& c1) {
  const uint c_0 = (p0 << w.bit) | (p1 >> w.shift);
  const uint c_1 = p1 << w.bit;
  simdgroup_half8x8 m0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
  simdgroup_half8x8 m1 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
  m0.thread_elements()[0] = tf_a9h5_mcg(ushort(c_0 >> 16u));
  m0.thread_elements()[1] = tf_a9h5_mcg(ushort(c_0 >> 13u));
  m1.thread_elements()[0] = tf_a9h5_mcg(ushort(c_0 >> 11u));
  m1.thread_elements()[1] = tf_a9h5_mcg(ushort(c_0 >> 8u));
  simdgroup_multiply_accumulate(c0, m0, xx0, c0);
  simdgroup_multiply_accumulate(c0, m1, xx1, c0);
  m0.thread_elements()[0] = tf_a9h5_mcg(ushort(c_0 >> 6u));
  m0.thread_elements()[1] = tf_a9h5_mcg(ushort(c_0 >> 3u));
  m1.thread_elements()[0] = tf_a9h5_mcg(ushort(c_0 >> 1u));
  m1.thread_elements()[1] = tf_a9h5_mcg(ushort((c_0 << 2u) | (c_1 >> 30u)));
  simdgroup_multiply_accumulate(c1, m0, xx0, c1);
  simdgroup_multiply_accumulate(c1, m1, xx1, c1);
}

template <bool R1, bool Aligned4>
[[clang::always_inline]] inline void tf_a9h5_loop(const device uchar* ptr0, const device uchar* ptr1, ulong ks,
                                                  const device half* xp0, const device half* xp1,
                                                  uint b0, uint b1, TfA9H5Walk w,
                                                  thread simdgroup_float8x8& c00, thread simdgroup_float8x8& c01,
                                                  thread simdgroup_float8x8& c10, thread simdgroup_float8x8& c11) {
  for (uint bb = b0; bb < b1; ++bb) {
    uint a0, a1, b0w, b1w;
    tf_a9h5_load2<Aligned4>(ptr0, w, a0, a1);
    tf_a9h5_load2<Aligned4>(ptr1, w, b0w, b1w);
    simdgroup_half8x8 xx0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 xx1 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    if (R1) {
      const half x0 = xp0[0], x1 = xp0[8];
      xx0.thread_elements()[0] = x0; xx0.thread_elements()[1] = x0;
      xx1.thread_elements()[0] = x1; xx1.thread_elements()[1] = x1;
    } else {
      xx0.thread_elements()[0] = xp0[0]; xx0.thread_elements()[1] = xp1[0];
      xx1.thread_elements()[0] = xp0[8]; xx1.thread_elements()[1] = xp1[8];
      xp1 += 16u;
    }
    ptr0 += ks; ptr1 += ks; xp0 += 16u;
    tf_a9h5_mma_tile(a0, a1, w, xx0, xx1, c00, c01);
    tf_a9h5_mma_tile(b0w, b1w, w, xx0, xx1, c10, c11);
  }
}

// Single-plan expert grouper (up to 8 rows/job) for both down (tg.z=0) and gate+up (tg.z=0..1), with zero-sync stats.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_a9_h5_moe_plan(
    const device uint* picks [[buffer(0)]], device TfA9H5Plan* plan [[buffer(1)]],
    constant TfA9H5PlanArgs& a [[buffer(2)]], device atomic_uint* stats [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tex[128];
  threadgroup uchar tbk[128];
  const uint n = min(a.slots, TF_A9H5_MAX_SLOTS);
  const uint ex = tid < n ? picks[tid] : 0xFFFFFFFFu;
  const bool valid = ex < a.experts;
  tex[tid] = valid ? ex : 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0u, after = 0u;
  uint n1 = tid, n2 = tid, n3 = tid, n4 = tid, n5 = tid, n6 = tid, n7 = tid;
  for (uint j = 0u; j < n; ++j) {
    const bool same = valid && tex[j] == ex;
    if (same && j < tid) ++before;
    if (same && j > tid) {
      if (after == 0u) n1 = j; else if (after == 1u) n2 = j; else if (after == 2u) n3 = j;
      else if (after == 3u) n4 = j; else if (after == 4u) n5 = j; else if (after == 5u) n6 = j;
      else if (after == 6u) n7 = j;
      ++after;
    }
  }
  const bool lead = valid && (before & 7u) == 0u;
  const uint count = min(8u, after + 1u), b = uint(count > 1u);
  const uint flags = (lead ? b : 3u) | (uint(valid) << 2u) | (uint(valid && before == 0u) << 3u) |
                     (uint(valid && (before & 3u) == 0u) << 4u);
  tbk[tid] = uchar(flags);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c0 = 0u, c1 = 0u, mine = 0u, v_picks = 0u, dist = 0u, c4 = 0u;
  for (uint j = 0u; j < n; ++j) {
    const uint f = tbk[j], bj = f & 3u;
    c0 += uint(bj == 0u); c1 += uint(bj == 1u); mine += uint(bj == b && j < tid);
    v_picks += (f >> 2u) & 1u; dist += (f >> 3u) & 1u; c4 += (f >> 4u) & 1u;
  }
  if (tid == 0u) {
    const uint l0 = uint(c0 > 0u), l1 = uint(c1 > 0u);
    plan->ind_dn[0][0] = l0 * (a.dn_n >> 5u); plan->ind_dn[0][1] = c0; plan->ind_dn[0][2] = l0;      plan->ind_dn[0][3] = 0u;
    plan->ind_dn[1][0] = l1 * (a.dn_n >> 5u); plan->ind_dn[1][1] = c1; plan->ind_dn[1][2] = l1;      plan->ind_dn[1][3] = c0;
    plan->ind_gu[0][0] = l0 * (a.gu_n >> 5u); plan->ind_gu[0][1] = c0; plan->ind_gu[0][2] = l0 * 2u; plan->ind_gu[0][3] = 0u;
    plan->ind_gu[1][0] = l1 * (a.gu_n >> 5u); plan->ind_gu[1][1] = c1; plan->ind_gu[1][2] = l1 * 2u; plan->ind_gu[1][3] = c0;
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[2], v_picks, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[3], dist, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[4], c4, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[5], c0 + c1, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[6], c1, memory_order_relaxed);
  }
  if (!lead) return;
  const uint at = (b == 0u ? 0u : c0) + mine;
  plan->jobs[at].expert = ex; plan->jobs[at].count = count;
  plan->jobs[at].rows[0] = tid; plan->jobs[at].rows[1] = n1; plan->jobs[at].rows[2] = n2; plan->jobs[at].rows[3] = n3;
  plan->jobs[at].rows[4] = n4;  plan->jobs[at].rows[5] = n5; plan->jobs[at].rows[6] = n6; plan->jobs[at].rows[7] = n7;
}

// Fused gate+up input rotation: reads x[src] once per slot, emits both rotated planes, and logs direct R=1 stats.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_a9_h5_rotate_gu(
    const device ushort* x [[buffer(0)]], const device uint* picks [[buffer(1)]],
    const device TfExl3Expert* gate_desc [[buffer(2)]], device half* rotated [[buffer(3)]],
    constant TfA9H5RotGuArgs& a [[buffer(4)]], device atomic_uint* stats [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (a.direct != 0u && tg.x == 0u && tg.y == 0u && sg == 0u && lane == 0u) {
    const uint n = min(a.slots, 8u);
    uint vp = 0u, dist = 0u, c4 = 0u, c8 = 0u, r28 = 0u;
    for (uint i = 0u; i < n; ++i) {
      const uint ei = picks[i];
      if (ei >= a.experts) continue;
      ++vp;
      uint bef = 0u, aft = 0u;
      for (uint j = 0u; j < n; ++j) if (picks[j] == ei) { bef += uint(j < i); aft += uint(j > i); }
      dist += uint(bef == 0u); c4 += uint((bef & 3u) == 0u);
      c8 += uint((bef & 7u) == 0u); r28 += uint((bef & 7u) == 0u && aft >= 1u);
    }
    atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[2], vp, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[3], dist, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[4], c4, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[5], c8, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[6], r28, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[7], vp, memory_order_relaxed);
  }
  const uint slot = tg.y, base = (tg.x * 4u + sg) * 128u;
  if (slot >= a.slots || base >= a.k) return;
  const uint ex = picks[slot];
  if (ex >= a.experts) return;
  const uint src = slot / a.topk;
  const device ushort* g_su = gate_desc[ex].su; const uint g_s = gate_desc[ex].su_signs;
  const device ushort* u_su = gate_desc[ex + a.experts].su; const uint u_s = gate_desc[ex + a.experts].su_signs;
  const ulong xo = ulong(src) * a.k + base + lane;
  const float x0 = tf_a9h5_bf(x[xo]), x1 = tf_a9h5_bf(x[xo + 32u]), x2 = tf_a9h5_bf(x[xo + 64u]), x3 = tf_a9h5_bf(x[xo + 96u]);
  float g0 = x0 * tf_exl3_scale(g_su, base + lane, g_s),       g1 = x1 * tf_exl3_scale(g_su, base + lane + 32u, g_s);
  float g2 = x2 * tf_exl3_scale(g_su, base + lane + 64u, g_s), g3 = x3 * tf_exl3_scale(g_su, base + lane + 96u, g_s);
  tf_a9h5_hadamard(g0, g1, g2, g3, lane);
  const ulong dg = ulong(slot) * a.k + base + lane;
  rotated[dg] = half(g0 * 0.08838834764831845f);       rotated[dg + 32u] = half(g1 * 0.08838834764831845f);
  rotated[dg + 64u] = half(g2 * 0.08838834764831845f); rotated[dg + 96u] = half(g3 * 0.08838834764831845f);
  float u0 = x0 * tf_exl3_scale(u_su, base + lane, u_s),       u1 = x1 * tf_exl3_scale(u_su, base + lane + 32u, u_s);
  float u2 = x2 * tf_exl3_scale(u_su, base + lane + 64u, u_s), u3 = x3 * tf_exl3_scale(u_su, base + lane + 96u, u_s);
  tf_a9h5_hadamard(u0, u1, u2, u3, lane);
  const ulong du = ulong(slot + a.slots) * a.k + base + lane;
  rotated[du] = half(u0 * 0.08838834764831845f);       rotated[du + 32u] = half(u1 * 0.08838834764831845f);
  rotated[du + 64u] = half(u2 * 0.08838834764831845f); rotated[du + 96u] = half(u3 * 0.08838834764831845f);
}

// Singleton / direct R=1 Apple9 MMA kernel: 32 cols (TN=2), 4 SGs (128 thr), 512 B TG mem, 0 allocas.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_a9_h5_moe_r1(
    const device half* x [[buffer(0)]], const device TfExl3Expert* descriptors [[buffer(1)]],
    const device uint* picks [[buffer(2)]], const device TfA9H5Plan* plan [[buffer(3)]],
    device float* sums [[buffer(4)]], constant TfA9H5Args& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[4u * 32u];
  uint slot, ex;
  if (a.direct != 0u) {
    slot = tg.y;
    if (slot >= a.slots) return;
    ex = picks[slot];
    if (ex >= a.experts) return;
  } else {
    const uint off = (a.x_slot_stride != 0ul) ? plan->ind_gu[0][3] : plan->ind_dn[0][3];
    const device TfA9H5Job* job = plan->jobs + off + tg.y;
    slot = job->rows[0]; ex = job->expert;
  }
  const TfExl3Expert desc = descriptors[ex + tg.z * a.experts];
  const uint nb = tg.x * 32u;
  if (nb + 32u > a.n) return;
  const uint blocks = a.k >> 4u, b0 = (blocks * sg) >> 2u, b1 = (blocks * (sg + 1u)) >> 2u;
  const uint li = tf_a9h5_lane(lane), row = li >> 2u;
  const TfA9H5Walk w = tf_a9h5_walk(li);
  const ulong ks = desc.tile_k_stride, ns = desc.tile_n_stride;
  const device uchar* ptr0 = desc.trellis + ulong(nb >> 4u) * ns + ulong(b0) * ks;
  const device half* xp = x + ulong(tg.z) * a.x_slot_stride + ulong(slot) * a.k + (b0 << 4u) + row;
  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  if (((ulong(desc.trellis) | ks | ns) & 3ul) == 0ul)
    tf_a9h5_loop<true, true>(ptr0, ptr0 + ns, ks, xp, xp, b0, b1, w, c00, c01, c10, c11);
  else
    tf_a9h5_loop<true, false>(ptr0, ptr0 + ns, ks, xp, xp, b0, b1, w, c00, c01, c10, c11);
  if ((li & 3u) == 0u) {
    red[sg * 32u + row]       = c00.thread_elements()[0]; red[sg * 32u + row + 8u]  = c01.thread_elements()[0];
    red[sg * 32u + row + 16u] = c10.thread_elements()[0]; red[sg * 32u + row + 24u] = c11.thread_elements()[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float s = (red[lane] + red[32u + lane]) + (red[64u + lane] + red[96u + lane]);
    sums[ulong(tg.z) * a.y_slot_stride + ulong(slot) * a.n + nb + lane] = s;
  }
}

// Unified R=2..8 Apple9 MMA kernel: 32 cols (TN=2), 4 SGs (128 thr), 4 KB TG mem, 0 allocas.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_a9_h5_moe_r2_8(
    const device half* x [[buffer(0)]], const device TfExl3Expert* descriptors [[buffer(1)]],
    const device TfA9H5Plan* plan [[buffer(2)]], device float* sums [[buffer(3)]],
    constant TfA9H5Args& a [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red[4u * 8u * 32u];
  const uint off = (a.x_slot_stride != 0ul) ? plan->ind_gu[1][3] : plan->ind_dn[1][3];
  const device TfA9H5Job* job = plan->jobs + off + tg.y;
  const uint count = job->count, nb = tg.x * 32u;
  if (nb + 32u > a.n) return;
  const TfExl3Expert desc = descriptors[job->expert + tg.z * a.experts];
  const uint blocks = a.k >> 4u, b0 = (blocks * sg) >> 2u, b1 = (blocks * (sg + 1u)) >> 2u;
  const uint li = tf_a9h5_lane(lane), row = li >> 2u, col = (li & 3u) << 1u;
  const TfA9H5Walk w = tf_a9h5_walk(li);
  const ulong ks = desc.tile_k_stride, ns = desc.tile_n_stride;
  const device uchar* ptr0 = desc.trellis + ulong(nb >> 4u) * ns + ulong(b0) * ks;
  const device half* xbase = x + ulong(tg.z) * a.x_slot_stride + (b0 << 4u) + row;
  const device half* xp0 = xbase + ulong(job->rows[col]) * a.k;
  const device half* xp1 = xbase + ulong(job->rows[col + 1u]) * a.k;
  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  if (((ulong(desc.trellis) | ks | ns) & 3ul) == 0ul)
    tf_a9h5_loop<false, true>(ptr0, ptr0 + ns, ks, xp0, xp1, b0, b1, w, c00, c01, c10, c11);
  else
    tf_a9h5_loop<false, false>(ptr0, ptr0 + ns, ks, xp0, xp1, b0, b1, w, c00, c01, c10, c11);
  const uint base0 = (sg * 8u + col) * 32u + row, base1 = base0 + 32u;
  red[base0]       = c00.thread_elements()[0]; red[base1]       = c00.thread_elements()[1];
  red[base0 + 8u]  = c01.thread_elements()[0]; red[base1 + 8u]  = c01.thread_elements()[1];
  red[base0 + 16u] = c10.thread_elements()[0]; red[base1 + 16u] = c10.thread_elements()[1];
  red[base0 + 24u] = c11.thread_elements()[0]; red[base1 + 24u] = c11.thread_elements()[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* sbase = sums + ulong(tg.z) * a.y_slot_stride + nb + lane;
  for (uint r = sg; r < count; r += 4u) {
    const uint ro = r * 32u + lane;
    sbase[ulong(job->rows[r]) * a.n] = (red[ro] + red[256u + ro]) + (red[512u + ro] + red[768u + ro]);
  }
}

[[clang::always_inline]] inline float tf_a9h5_swiglu_elem(
    float vg, float vu, uint col, float weight, float lim, uint weighted, uint act_quant,
    const device ushort* g_sv, const device half* g_b, uint g_s, uint g_hb,
    const device ushort* u_sv, const device half* u_b, uint u_s, uint u_hb,
    const device ushort* d_su, uint d_s) {
  float go = (vg * 0.08838834764831845f) * tf_exl3_scale(g_sv, col, g_s);
  if (g_hb != 0u) go += float(g_b[col]);
  float uo = (vu * 0.08838834764831845f) * tf_exl3_scale(u_sv, col, u_s);
  if (u_hb != 0u) uo += float(u_b[col]);
  float s = tf_x3_silu(tf_x3_clip(float(bfloat(go)), -INFINITY, lim)) * tf_x3_clip(float(bfloat(uo)), -lim, lim);
  if (weighted != 0u) s = weight * s;
  float av;
  if (act_quant != 0u) {
    const float vq = float(bfloat(s));
    const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
    const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
    const int e = tf_x3_exp(amax);
    const float q = tf_x3_val(tf_x3_code(min(fabs(vq) * tf_x3_pow2(-e), 448.0f), signbit(vq))) * tf_x3_pow2(e);
    av = tf_a9h5_bf(tf_a9h5_round_bf16(bad != 0.0f ? NAN : q));
  } else {
    av = tf_a9h5_bf(tf_a9h5_round_bf16(s));
  }
  return av * tf_exl3_scale(d_su, col, d_s);
}

// 1-SG/TG SwiGLU + act_quant + down prerotate: reads picks directly, zero wasted tail SGs, 0 allocas.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_a9_h5_swiglu_prerotate(
    const device float* sums_gate [[buffer(0)]], const device float* sums_up [[buffer(1)]],
    const device float* weights [[buffer(2)]], const device uint* picks [[buffer(3)]],
    const device TfExl3Expert* gate_desc [[buffer(4)]], const device TfExl3Expert* down_desc [[buffer(5)]],
    device half* rotated [[buffer(6)]], constant TfA9H5SwigluArgs& d [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= d.slots || base >= d.k) return;
  const uint ex = picks[row];
  if (ex >= d.experts) return;
  const device TfExl3Expert* gd = gate_desc + ex, * ud = gate_desc + ex + d.experts, * dd = down_desc + ex;
  const float weight = d.weighted != 0u ? weights[row] : 1.0f, lim = d.limit > 0.0f ? d.limit : 10.0f;
  const ulong rb = ulong(row) * d.k + base + lane;
  float vg0 = sums_gate[rb], vg1 = sums_gate[rb + 32u], vg2 = sums_gate[rb + 64u], vg3 = sums_gate[rb + 96u];
  float vu0 = sums_up[rb],   vu1 = sums_up[rb + 32u],   vu2 = sums_up[rb + 64u],   vu3 = sums_up[rb + 96u];
  tf_a9h5_hadamard(vg0, vg1, vg2, vg3, lane);
  tf_a9h5_hadamard(vu0, vu1, vu2, vu3, lane);
  float v0 = tf_a9h5_swiglu_elem(vg0, vu0, base + lane,       weight, lim, d.weighted, d.act_quant,
      gd->sv, gd->bias, gd->sv_signs, gd->has_bias, ud->sv, ud->bias, ud->sv_signs, ud->has_bias, dd->su, dd->su_signs);
  float v1 = tf_a9h5_swiglu_elem(vg1, vu1, base + lane + 32u, weight, lim, d.weighted, d.act_quant,
      gd->sv, gd->bias, gd->sv_signs, gd->has_bias, ud->sv, ud->bias, ud->sv_signs, ud->has_bias, dd->su, dd->su_signs);
  float v2 = tf_a9h5_swiglu_elem(vg2, vu2, base + lane + 64u, weight, lim, d.weighted, d.act_quant,
      gd->sv, gd->bias, gd->sv_signs, gd->has_bias, ud->sv, ud->bias, ud->sv_signs, ud->has_bias, dd->su, dd->su_signs);
  float v3 = tf_a9h5_swiglu_elem(vg3, vu3, base + lane + 96u, weight, lim, d.weighted, d.act_quant,
      gd->sv, gd->bias, gd->sv_signs, gd->has_bias, ud->sv, ud->bias, ud->sv_signs, ud->has_bias, dd->su, dd->su_signs);
  tf_a9h5_hadamard(v0, v1, v2, v3, lane);
  rotated[rb] = half(v0 * 0.08838834764831845f);       rotated[rb + 32u] = half(v1 * 0.08838834764831845f);
  rotated[rb + 64u] = half(v2 * 0.08838834764831845f); rotated[rb + 96u] = half(v3 * 0.08838834764831845f);
}

inline void tf_a9h5_hc_post_col(float b, const device bfloat* res, const device float* c,
                                const device float* post, device bfloat* y, uint dim) {
#pragma clang fp contract(off)
  for (uint k = 0u; k < 4u; ++k) {
    const float mm = ((c[k] * float(res[0]) + c[4u + k] * float(res[dim])) +
                      c[8u + k] * float(res[2u * dim])) + c[12u + k] * float(res[3u * dim]);
    y[k * dim] = bfloat(post[k] * b + mm);
  }
}

// 8-warp rotate_out + 4-warp parallel combine + uncontracted hc_post with warp-0 rank sort, 0 allocas.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_a9_h5_combpost(
    const device float* sums [[buffer(0)]], const device ushort* shared_down [[buffer(1)]],
    const device uint* route_ids [[buffer(2)]], const device TfExl3Expert* down_desc [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant TfA9H5CombArgs& d [[buffer(5)]],
    const device bfloat* hc_res [[buffer(6)]], const device float* hc_post [[buffer(7)]],
    const device float* hc_comb [[buffer(8)]], device bfloat* hc_out [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= d.rows || base >= d.n || d.picks == 0u || d.picks > 8u) return;
  threadgroup float tmp[8u][128u];
  threadgroup uint slots[8];
  threadgroup uint bad_flag;
  const ulong id_base = ulong(row) * d.picks;
  if (sg == 0u) {
    const uint my_ex = (lane < d.picks) ? route_ids[id_base + lane] : 0xFFFFFFFFu;
    const bool any_bad = simd_any(lane < d.picks && my_ex >= d.experts);
    uint rank = 0u;
    for (uint j = 0u; j < d.picks; ++j) {
      const uint ej = simd_shuffle(my_ex, ushort(j));
      rank += uint(ej < my_ex || (ej == my_ex && j < lane));
    }
    if (lane < d.picks) slots[rank] = lane;
    if (lane == 0u) bad_flag = uint(any_bad);
  }
  if (sg < d.picks) {
    const uint ex = route_ids[id_base + sg];
    if (ex < d.experts) {
      const device TfExl3Expert* dd = down_desc + ex;
      const ulong sb = (ulong(row) * d.picks + sg) * d.n + base + lane;
      float v0 = sums[sb], v1 = sums[sb + 32u], v2 = sums[sb + 64u], v3 = sums[sb + 96u];
      tf_a9h5_hadamard(v0, v1, v2, v3, lane);
      float o0 = (v0 * 0.08838834764831845f) * tf_exl3_scale(dd->sv, base + lane, dd->sv_signs);
      float o1 = (v1 * 0.08838834764831845f) * tf_exl3_scale(dd->sv, base + lane + 32u, dd->sv_signs);
      float o2 = (v2 * 0.08838834764831845f) * tf_exl3_scale(dd->sv, base + lane + 64u, dd->sv_signs);
      float o3 = (v3 * 0.08838834764831845f) * tf_exl3_scale(dd->sv, base + lane + 96u, dd->sv_signs);
      if (dd->has_bias != 0u) {
        o0 += float(dd->bias[base + lane]);       o1 += float(dd->bias[base + lane + 32u]);
        o2 += float(dd->bias[base + lane + 64u]); o3 += float(dd->bias[base + lane + 96u]);
      }
      tmp[sg][lane] = float(bfloat(o0));       tmp[sg][lane + 32u] = float(bfloat(o1));
      tmp[sg][lane + 64u] = float(bfloat(o2)); tmp[sg][lane + 96u] = float(bfloat(o3));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= 4u) return;
  const uint local_col = sg * 32u + lane, col = base + local_col;
  ushort bits;
  if (bad_flag != 0u) {
    bits = tf_a9h5_round_bf16(NAN);
  } else {
    float acc = 0.0f;
    for (uint rank = 0u; rank < d.picks; ++rank) acc += tmp[slots[rank]][local_col];
    if (d.has_shared != 0u) acc += tf_a9h5_bf(shared_down[ulong(row) * d.shared_stride + col]);
    bits = tf_a9h5_round_bf16(acc);
  }
  y[ulong(row) * d.y_stride + col] = bits;
  if (d.has_hc != 0u) {
    const ulong hc_row = ulong(row) * 4u * d.n;
    tf_a9h5_hc_post_col(float(as_type<bfloat>(bits)), hc_res + hc_row + col,
                        hc_comb + row * 16u, hc_post + row * 4u, hc_out + hc_row + col, d.n);
  }
}
