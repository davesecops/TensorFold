// Native decode only. X [groups,rows,K], W [groups,N/8,K/32,32 words],
// S [groups,N/8,K/32,8], Y [groups,rows,N]. TN 8x8 tiles per TG (TN=1,2,4).
// Keep the DSpark nibble mapping. Accumulate each 32-wide dot in FP32,
// then apply its two per-column powers of two once, outside the MMA loop.
#include <metal_stdlib>
using namespace metal;

template<uint NS, uint TN>
[[kernel, max_total_threads_per_threadgroup(32 * NS)]] void tf_dsv41_dense_mx(
    const device bfloat2* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device uchar2* S2 [[buffer(2)]], device bfloat2* Y [[buffer(3)]],
    constant uint4& a [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint fm = (lane / 4 & 4) + lane / 2 % 4;
  const uint fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
  const uint fn2 = fn >> 1;
  const uint r = tile.y * 8 + fm, G = a.x / 32;
  const uint t0 = tile.x * TN;
  const uint base0 = (tile.z * (a.y / 8) + t0) * G;
  const device bfloat2* x = X + (tile.z * a.z + min(r, a.z - 1)) * (a.x / 2) + fn2;
  float2 sum[TN];
  _Pragma("unroll")
  for (uint t = 0; t < TN; ++t) sum[t] = 0;
  for (uint g = sg; g < G; g += NS) {
    bfloat2 z[4];
    _Pragma("unroll")
    for (uint i = 0; i < 4; ++i) z[i] = x[g * 16 + 4 * i];
    uint words[TN];
    float2 scales[TN];
    _Pragma("unroll")
    for (uint t = 0; t < TN; ++t) {
      const uint bg = base0 + t * G + g;
      words[t] = W[bg * 32 + lane];
      const uchar2 sc = S2[bg * 4 + fn2];
      scales[t] = as_type<float2>(uint2(sc.x, sc.y) << 23);
    }
    _Pragma("unroll")
    for (uint t = 0; t < TN; ++t) {
      const uint word = words[t];
      simdgroup_matrix<float, 8, 8> dot(0.0f);
      _Pragma("unroll")
      for (uint i = 0; i < 4; ++i) {
        const uint b = (word >> (8 * i)) & 255u;
        const uint m = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
        const uint s = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
        const half2 v = as_type<half2>(m | s) * 16384.0h;
        simdgroup_matrix<bfloat, 8, 8> xa, wb;
        xa.thread_elements()[0] = z[i].x;
        xa.thread_elements()[1] = z[i].y;
        wb.thread_elements()[0] = bfloat(v.x);
        wb.thread_elements()[1] = bfloat(v.y);
        simdgroup_multiply_accumulate(dot, xa, wb, dot);
      }
      sum[t] += float2(dot.thread_elements()[0], dot.thread_elements()[1]) * scales[t];
    }
  }
  threadgroup float2 parts[TN * NS * 32];
  _Pragma("unroll")
  for (uint t = 0; t < TN; ++t) parts[(t * NS + sg) * 32 + lane] = sum[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < TN && r < a.z) {
    float2 v[NS];
    _Pragma("unroll")
    for (uint i = 0; i < NS; ++i) v[i] = parts[(sg * NS + i) * 32 + lane];
    for (uint s = 1; s < NS; s *= 2)
      for (uint i = 0; i < NS; i += 2 * s) v[i] += v[i + s];
    Y[(tile.z * a.z + r) * (a.y / 2) + (t0 + sg) * 4 + fn2] = bfloat2(v[0]);
  }
}
template [[host_name("tf_dsv41_dense_mx4_4")]] [[kernel]] decltype(tf_dsv41_dense_mx<4, 4>) tf_dsv41_dense_mx<4, 4>;
template [[host_name("tf_dsv41_dense_mx16_1")]] [[kernel]] decltype(tf_dsv41_dense_mx<16, 1>) tf_dsv41_dense_mx<16, 1>;
template [[host_name("tf_dsv41_dense_mx16_2")]] [[kernel]] decltype(tf_dsv41_dense_mx<16, 2>) tf_dsv41_dense_mx<16, 2>;
