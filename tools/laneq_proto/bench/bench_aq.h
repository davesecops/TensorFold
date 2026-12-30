// CPU reference for the separate block-32 E4M3 gate in the GPU benchmark.
// Round to the nearest E4M3 grid point, including the fixed subnormal grid.
// The Metal path constructs packed E4M3 codes by integer operations instead.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "../laneq_codec.h"

namespace laneq {

// At a BF16 midpoint, expf and Metal precise::exp can yield adjacent BF16
// inputs that round to different E4M3 codes. Require any alternate BF16
// value to agree with an independent wider evaluation on the CPU.
inline uint16_t reference_swiglu_wide(float gate, float up, float weight, float limit) {
  double g = laneq_bf16_to_f32(laneq_f32_to_bf16(gate));
  double u = laneq_bf16_to_f32(laneq_f32_to_bf16(up));
  if (limit > 0 && std::isfinite(limit)) {
    g = std::min(g, double(limit));
    u = std::clamp(u, -double(limit), double(limit));
  }
  return laneq_f32_to_bf16(float(g / (1.0 + std::exp(-g)) * u * weight));
}

inline bool reference_aq(const uint16_t* input, uint16_t* output, size_t count) {
  if (!input || !output || !count || count % 32) return false;
  for (size_t block = 0; block < count; block += 32) {
    float peak = 1e-4f;
    for (size_t j = block; j < block + 32; ++j) {
      const float x = laneq_bf16_to_f32(input[j]);
      if (!std::isfinite(x)) return false;
      peak = std::max(peak, std::fabs(x));
    }
    int e = 0;
    if (std::frexp(peak * (1.0f / 448.0f), &e) == 0.5f) --e;
    for (size_t j = block; j < block + 32; ++j) {
      const float x = std::ldexp(laneq_bf16_to_f32(input[j]), -e);
      const float mag = std::min(std::fabs(x), 448.0f);
      const int step = mag < 0.015625f ? -9 : std::ilogb(mag) - 3;
      const float units = std::nearbyint(std::ldexp(mag, -step));
      output[j] = laneq_f32_to_bf16(std::copysign(std::ldexp(units, step + e), x));
    }
  }
  return true;
}

} // namespace laneq
