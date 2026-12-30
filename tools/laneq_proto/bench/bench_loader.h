// C++ loader, slot builder, and CPU self-test harness for the standalone
// ADR-0004 LaneQ-2.6 / LaneQ-3.0 silicon micro-benchmark (Zero Metal / Zero GPU).
#ifndef LANEQ_BENCH_LOADER_H
#define LANEQ_BENCH_LOADER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../laneq_codec.h"
#include "bench_cli.h"

namespace laneq {

struct RawMatrixU8 {
  uint32_t N = 0;
  uint32_t K = 0;
  std::vector<uint8_t> weight; // [N, K/2]
  std::vector<uint8_t> scale;  // [N, K/32]
};

struct RawExl3Matrix {
  uint32_t N = 0;
  uint32_t K = 0;
  std::vector<uint32_t> trellis_k64; // [N/16, K/64, 20 x uint4]
  std::vector<uint16_t> suh;         // [K]
  std::vector<uint16_t> svh;         // [N]
};

struct LoadedExpert {
  uint32_t layer = 0;
  uint32_t expert_id = 0;
  RawMatrixU8 mx_w1, mx_w3, mx_w2;
  RawExl3Matrix exl_w1, exl_w3, exl_w2;
  LaneQ2p6Packed lq26_w1{}, lq26_w3{}, lq26_w2{};
  LaneQ3p0Packed lq30_w1{}, lq30_w3{}, lq30_w2{};

  LoadedExpert() = default;
  LoadedExpert(const LoadedExpert&) = delete;
  LoadedExpert& operator=(const LoadedExpert&) = delete;
  LoadedExpert(LoadedExpert&& o) noexcept;
  LoadedExpert& operator=(LoadedExpert&& o) noexcept;
  ~LoadedExpert();
};

struct ExpertDataset {
  uint32_t hidden = LANEQ_DSV41_HIDDEN;
  uint32_t inter  = LANEQ_DSV41_INTER;
  uint32_t lq30_sign_seed = 0xD541C201u;
  std::vector<uint32_t> lq30_signs_w13; // K=hidden bits
  std::vector<uint32_t> lq30_signs_w2;  // K=inter bits
  std::vector<LoadedExpert> experts;
  double lq26_pack_sec = 0.0;
  double lq30_pack_sec = 0.0;

  size_t total_bytes_mxfp4() const;
  size_t total_bytes_exl3() const;
  size_t total_bytes_laneq2p6() const;
  size_t total_bytes_laneq3p0() const;
  size_t expert_bytes(size_t idx, CodecKind codec) const;
  size_t touched_bytes_for_slots(CodecKind codec, const std::vector<LaneQSlot>& slots) const;
};

bool load_real_experts(
    const std::string& native_dir,
    const std::string& exl3_dir,
    uint32_t layer,
    uint32_t num_experts,
    int pack_threads,
    ExpertDataset& out,
    std::string& err,
    uint32_t hidden = LANEQ_DSV41_HIDDEN,
    uint32_t inter  = LANEQ_DSV41_INTER);

bool build_synthetic_experts(
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t inter,
    int pack_threads,
    ExpertDataset& out,
    std::string& err);

std::vector<uint16_t> make_deterministic_x_bf16(uint32_t num_rows, uint32_t K, uint64_t seed);

std::vector<LaneQSlot> make_uniform_slots(
    uint32_t num_slots, uint32_t hits_per_slot, uint32_t batch_tokens);

int run_cpu_selftest(int pack_threads);

} // namespace laneq

#endif // LANEQ_BENCH_LOADER_H
