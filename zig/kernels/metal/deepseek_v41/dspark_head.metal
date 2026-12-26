// Draft-only vocabulary projection. A block of eight columns shares the X loads.
// Each 32-wide K group stores a four-byte word per MMA lane, two columns per byte.
#include <metal_stdlib>
using namespace metal;

kernel void tf_dsv41_draft_fp4(const device bfloat2* X [[buffer(0)]],
                               const device uint* W [[buffer(1)]],
                               const device uchar* S [[buffer(2)]],
                               device float* Y [[buffer(3)]],
                               constant uint4& shape [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint fm = (lane / 4 & 4) + lane / 2 % 4, fn = (lane / 4 & 2) * 2 + lane % 2 * 2;
  const uint G = shape.x / 32, r = tg.y * 8 + fm;
  const uint base = tg.x * G;
  const device bfloat2* x = X + min(r, shape.z - 1) * (shape.x / 2) + fn / 2;
  float2 sum = 0;
  for (uint g = sg; g < G; g += 4) {
    const uint word = W[(base + g) * 32 + lane];
    const uint p = (base + g) * 8 + fn;
    const float2 scale = as_type<float2>(uint2(S[p], S[p+1]) << 23);
    simdgroup_matrix<float, 8, 8> dot(0.0f);
    for (uint i = 0; i < 4; ++i) {
      const uint b = (word >> (8*i)) & 255u;
      const uint m = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
      const uint s = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
      const half2 v = as_type<half2>(m | s) * 16384.0h;
      const bfloat2 z = x[g * 16 + 4 * i];
      simdgroup_matrix<bfloat, 8, 8> a, w;
      a.thread_elements()[0] = z.x;
      a.thread_elements()[1] = z.y;
      w.thread_elements()[0] = bfloat(v.x);
      w.thread_elements()[1] = bfloat(v.y);
      simdgroup_multiply_accumulate(dot, a, w, dot);
    }
    sum += float2(dot.thread_elements()[0], dot.thread_elements()[1]) * scale;
  }
  threadgroup float2 parts[128];
  parts[sg * 32 + lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && r < shape.z) {
    const float2 val = (parts[lane] + parts[lane+32]) + (parts[lane+64] + parts[lane+96]);
    const uint col = tg.x * 8 + fn;
    Y[r * shape.y + col] = val.x;
    Y[r * shape.y + col + 1] = val.y;
  }
}
