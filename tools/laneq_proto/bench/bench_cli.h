// Pure-C++ CLI parser, realistic Row 03 / stress schedule builder, ABBA scheduler,
// timing statistics validator, RFC 8259 UTF-8 JSON escaper, and shared parity checkers.
// Zero Metal / zero GPU — linked directly by both laneq_bench and test_bench_host.
#ifndef LANEQ_BENCH_CLI_H
#define LANEQ_BENCH_CLI_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../laneq_abi.h"

namespace laneq {

enum class CodecKind { kMxfp4, kExl3, kLaneQ2p6, kLaneQ3p0 };
enum class ScheduleMode { kTop6Row03, kTop6DecodeB1, kUniformStress };
enum class OrderMode { kAbba, kSequential };

struct BenchConfig {
  std::string native_dir;
  std::string exl3_dir;
  std::string metallib_path;
  std::vector<std::string> comparisons;
  std::string rc_metallib;
  std::string lock_file = "/tmp/open_pareto_bench.lock";
  std::string out_json;
  std::string codec = "all";
  std::string schedule = "top6_row03";
  std::string order = "abba";
  uint32_t layer = 0u;
  uint32_t experts = 48u;
  uint32_t reps = 20u;
  uint32_t warmup = 3u;
  uint32_t cold_banks = 0u; // 0 = auto disjoint cold banks
  int pack_threads = 16;
  float clamp_limit = LANEQ_DSV41_SWIGLU_LIMIT;
  bool act_quant = true;
  bool synthetic = false;
  bool verify = true;
  bool cpu_selftest = false;
  bool no_internal_lock = false;
};

struct ScheduledBank {
  uint32_t batch_tokens = 0u;
  uint32_t tot_rows = 0u;
  uint32_t touched_experts = 0u;
  std::vector<LaneQSlot> slots;
};

struct SweepStep {
  uint32_t rep = 0u;
  size_t codec_idx = 0u;
};

struct TimingStats {
  double med_us = 0.0;
  double p10_us = 0.0;
  double p90_us = 0.0;
  double gbs = 0.0;
  size_t touched_bytes = 0u;
  uint32_t touched_experts = 0u;
  uint32_t batch_tokens = 0u;
  uint32_t total_hits = 0u;
  uint32_t cold_banks = 1u;
  std::string kernels;
  std::vector<double> samples_us;
  bool ok = false;
};

const char* codec_name(CodecKind c);
const char* schedule_mode_name(ScheduleMode m);
const char* order_mode_name(OrderMode m);

bool parse_codecs(const std::string& spec, std::vector<CodecKind>& out);
bool parse_schedule_mode(const std::string& spec, ScheduleMode& out);
bool parse_order_mode(const std::string& spec, OrderMode& out);

bool parse_bench_args(
    int argc, char** argv, BenchConfig& cfg, std::string& err, bool& help_requested);

void print_bench_usage(const char* argv0);

bool build_schedule_banks(
    ScheduleMode mode, uint32_t R, uint32_t num_experts, uint32_t requested_cold_banks,
    std::vector<ScheduledBank>& banks, std::string& err);

std::vector<SweepStep> build_sweep_order(size_t num_codecs, uint32_t reps, OrderMode mode);

bool compute_timing_stats(
    const std::vector<double>& samples, size_t touched_bytes, TimingStats& out, std::string& err);

std::string json_escape_utf8(const std::string& s);

// Shared parity comparators used by both bench_verify.mm and host unit tests.
bool check_f32_parity(
    const char* label, const float* got, const float* ref, size_t n,
    bool bit_exact, double max_tol, bool quiet = false);

bool check_bf16_ulp_parity(
    const char* label, const uint16_t* got, const uint16_t* ref, size_t n,
    uint32_t max_ulp, bool quiet = false);

bool check_f16_ulp_parity(
    const char* label, const uint16_t* got, const uint16_t* ref, size_t n,
    uint32_t max_ulp, bool quiet = false);

} // namespace laneq

#endif // LANEQ_BENCH_CLI_H
