// Compact FP8 copy in the order consumed by a single SIMD matrix fragment.
// Each lane reads eight codes for its four pairs in a 32-value group.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
kernel void tf_dsv41_lane8_pack(const device uchar* W [[buffer(0)]], const device uchar* S [[buffer(1)]],
                          device uint2* P [[buffer(2)]], device atomic_uint* invalid [[buffer(3)]],
                          constant uint& K [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
  const uint lane = idx % 32, G = K / 32;
  const uint fm = (lane / 4 & 4) + lane / 2 % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
  const uint g = idx / 32 % G, n = idx / 32 / G * 8 + fn;
  const uint scale = S[(n / 32) * G + g];
  uint2 word = 0;
  bool bad = scale < 10 || scale > 246;
  for (uint j = 0; j < 4; ++j) {
    const uint at = n * K + g * 32 + 8 * j + fm;
    const uint a = W[at], b = W[at + K];
    bad |= ((a & 127) == 127 || (b & 127) == 127);
    word[j / 2] |= (a | (b << 16)) << (8 * (j % 2));
  }
  if (bad) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
  P[idx] = word;
}

template<uint P, uint NS>
[[kernel, max_total_threads_per_threadgroup(32 * NS)]] void tf_dsv41_lane8(
    const device bfloat2* X [[buffer(0)]], const device uint2* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
#ifdef TF_DSV41_TARGET_128
    device float2* Y [[buffer(3)]],
#else
    device bfloat2* Y [[buffer(3)]],
#endif
    constant uint4& a [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint fm = (lane / 4 & 4) + lane / 2 % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
  // tile.y is the group for a block diagonal wo_a, zero for a single matrix.
#ifdef TF_DSV41_TARGET_128
  // All row tiles use the same weights. Lane fn reads two adjacent output columns.
  const uint tg = tile.x;
  const uint r = tile.y * 8 + fm;
#else
  const uint tg = tile.x + tile.y * (a.y / 8);
#endif
  const uint G = a.x / 32;
#ifdef TF_DSV41_TARGET_128
  const device bfloat2* x = X + min(r, a.z-1) * (a.x/2) + fn/2;
#else
  const device bfloat2* x = X + (tile.y * a.z + min(fm, a.z-1)) * (a.x/2) + fn/2;
#endif
  float2 roots[P];
  for (uint i = 0; i < P; ++i) {
    const uint g = sg * P + i;
    simdgroup_matrix<float,8,8> dot(0.0f);
    if (g < G) {
      const uint2 word = W[(tg*G + g)*32 + lane];
#ifdef TF_DSV41_TARGET_128
      const uint si = (tg * (G / 4) + g / 4) * 8 + fn;
      const float2 factor = as_type<float2>((uint2(S[si], S[si+1]) + 8u) << 23);
#else
      const float scale = as_type<float>((uint(S[tg/4*G+g]) + 8u) << 23);
#endif
      for (uint j=0; j<4; ++j) {
        const uint v = word[j/2] >> (8*(j%2));
        const half2 h = as_type<half2>(((v & 0x007f007fu)<<7) | ((v & 0x00800080u)<<8));
        const bfloat2 z = x[g*16+4*j];
        simdgroup_matrix<bfloat,8,8> xa,wb;
        xa.thread_elements()[0]=z.x;
        xa.thread_elements()[1]=z.y;
#ifdef TF_DSV41_TARGET_128
        wb.thread_elements()[0]=bfloat(float(h.x)*factor.x);
        wb.thread_elements()[1]=bfloat(float(h.y)*factor.y);
#else
        wb.thread_elements()[0]=bfloat(float(h.x)*scale);
        wb.thread_elements()[1]=bfloat(float(h.y)*scale);
#endif
        simdgroup_multiply_accumulate(dot,xa,wb,dot);
      }
    }
    roots[i]=float2(dot.thread_elements()[0],dot.thread_elements()[1]);
  }
  // Preserve the canonical complete binary tree over 32-value roots, including padding.
  for (uint s=1;s<P;s*=2) for(uint i=0;i<P;i+=s*2) roots[i]+=roots[i+s];
  threadgroup float2 sums[NS*32];
  sums[sg*32+lane]=roots[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TF_DSV41_TARGET_128
  if (sg==0 && r<a.z) {
#else
  if (sg==0 && fm<a.z) {
#endif
    float2 v[NS];
    for(uint i=0;i<NS;++i) v[i]=sums[i*32+lane];
    for (uint s=1;s<NS;s*=2) for(uint i=0;i<NS;i+=s*2) v[i]+=v[i+s];
#ifdef TF_DSV41_TARGET_128
    Y[r*(a.y/2)+tile.x*4+fn/2]=v[0];
#else
    Y[(tile.y*a.z+fm)*(a.y/2)+tile.x*4+fn/2]=bfloat2(v[0]);
#endif
  }
}
#define DIRECT(P,NS) template [[host_name("tf_dsv41_lane8_" #P "_" #NS)]] [[kernel]] decltype(tf_dsv41_lane8<P,NS>) tf_dsv41_lane8<P,NS>;
DIRECT(4,16)
DIRECT(8,16)
DIRECT(16,16)
