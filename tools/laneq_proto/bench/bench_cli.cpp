// Pure-C++ CLI parser, realistic Row 03 / stress schedule builder, ABBA scheduler,
// timing validator, RFC 8259 UTF-8 JSON escaper, and shared parity comparators.
#include "bench_cli.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include "../laneq_codec.h"

namespace laneq {

namespace {

constexpr uint32_t kMaxReps = 100000u;
constexpr uint32_t kMaxWarmup = 10000u;
constexpr float kTop6Weights[6] = {0.28f, 0.22f, 0.18f, 0.14f, 0.10f, 0.08f};

bool parse_strict_u32(const std::string& s, uint32_t& out) {
  if (s.empty()) return false;
  uint64_t val = 0ull;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    val = val * 10ull + static_cast<uint64_t>(c - '0');
    if (val > UINT32_MAX) return false;
  }
  out = static_cast<uint32_t>(val);
  return true;
}

bool parse_option_value(int argc, char** argv, int& i, const std::string& opt, std::string& dst, std::string& err) {
  if (i + 1 >= argc) {
    err = "Missing value for " + opt;
    return false;
  }
  std::string val = argv[++i];
  if (val.empty()) {
    err = "Empty value is not allowed for " + opt;
    return false;
  }
  if (val[0] == '-') {
    err = "Flag-like value '" + val + "' is not allowed for " + opt;
    return false;
  }
  dst = std::move(val);
  return true;
}

} // namespace

const char* codec_name(CodecKind c) {
  switch (c) {
    case CodecKind::kMxfp4:    return "mxfp4";
    case CodecKind::kExl3:     return "exl3";
    case CodecKind::kLaneQ2p6: return "laneq2p6";
    case CodecKind::kLaneQ3p0: return "laneq3p0";
  }
  return "unknown";
}

const char* schedule_mode_name(ScheduleMode m) {
  switch (m) {
    case ScheduleMode::kTop6Row03:    return "top6_row03";
    case ScheduleMode::kTop6DecodeB1: return "top6_b1";
    case ScheduleMode::kUniformStress: return "uniform_stress";
  }
  return "unknown";
}

const char* order_mode_name(OrderMode m) {
  switch (m) {
    case OrderMode::kAbba:       return "abba";
    case OrderMode::kSequential: return "sequential";
  }
  return "unknown";
}

bool parse_codecs(const std::string& spec, std::vector<CodecKind>& out) {
  out.clear();
  if (spec == "all") {
    out = {CodecKind::kMxfp4, CodecKind::kExl3, CodecKind::kLaneQ2p6, CodecKind::kLaneQ3p0};
    return true;
  }
  if (spec == "mxfp4")    { out.push_back(CodecKind::kMxfp4); return true; }
  if (spec == "exl3")     { out.push_back(CodecKind::kExl3); return true; }
  if (spec == "laneq2p6") { out.push_back(CodecKind::kLaneQ2p6); return true; }
  if (spec == "laneq3p0") { out.push_back(CodecKind::kLaneQ3p0); return true; }
  return false;
}

bool parse_schedule_mode(const std::string& spec, ScheduleMode& out) {
  if (spec == "top6_row03")     { out = ScheduleMode::kTop6Row03; return true; }
  if (spec == "top6_b1")        { out = ScheduleMode::kTop6DecodeB1; return true; }
  if (spec == "uniform_stress") { out = ScheduleMode::kUniformStress; return true; }
  return false;
}

bool parse_order_mode(const std::string& spec, OrderMode& out) {
  if (spec == "abba")       { out = OrderMode::kAbba; return true; }
  if (spec == "sequential") { out = OrderMode::kSequential; return true; }
  return false;
}

void print_bench_usage(const char* argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "  --cpu-selftest             Run CPU-only self-test (ZERO Metal/GPU/lock touches)\n"
      "  --native-dir PATH          Native MXFP4 DeepSeek-V4.1 weights directory\n"
      "  --exl3-dir PATH            EXL3 2.5 bpw MCG weights directory\n"
      "  --metallib PATH            Precompiled laneq_metal40.metallib or laneq_metal32.metallib\n"
      "  --compare-metallib PATH    Interleave another verified LaneQ library (repeatable)\n"
      "  --rc-metallib PATH         Compare the shuffle RC (use r4 for two active hits)\n"
      "  --layer N                  Layer index (default: 0; also supports 20)\n"
      "  --experts N                Loaded experts per sweep (default: 48, >= 6 for top6 modes)\n"
      "  --reps N                   Timed repetitions per (codec, r) point (default: 20, 1..100000)\n"
      "  --warmup N                 Warmup repetitions (default: 3, 0..10000)\n"
      "  --codec NAME               all | laneq2p6 | laneq3p0 | exl3 | mxfp4 (default: all)\n"
      "  --schedule MODE            top6_row03 | top6_b1 | uniform_stress (default: top6_row03)\n"
      "  --order MODE               abba | sequential (default: abba)\n"
      "  --cold-banks N             Disjoint cold expert banks (default: 0 = auto)\n"
      "  --pack-threads N           CPU packing threads (default: 16, 1..64)\n"
      "  --no-act-quant             Disable block-32 E4M3 act_quant (default: enabled)\n"
      "  --synthetic                Use deterministic synthetic weights instead of safetensors\n"
      "  --no-verify                Skip bit-exact CPU oracle validation\n"
      "  --lock-file PATH           flock path (default: /tmp/open_pareto_bench.lock, non-empty)\n"
      "  --no-internal-lock         Skip internal flock when caller already holds lock\n"
      "  --out-json PATH            Write machine-readable JSON benchmark receipt\n",
      argv0);
}

bool parse_bench_args(
    int argc, char** argv, BenchConfig& cfg, std::string& err, bool& help_requested) {
  help_requested = false;
  err.clear();
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") { help_requested = true; return true; }
    else if (a == "--cpu-selftest") cfg.cpu_selftest = true;
    else if (a == "--synthetic") cfg.synthetic = true;
    else if (a == "--no-verify") cfg.verify = false;
    else if (a == "--no-act-quant") cfg.act_quant = false;
    else if (a == "--no-internal-lock") cfg.no_internal_lock = true;
    else if (a == "--native-dir") { if (!parse_option_value(argc, argv, i, a, cfg.native_dir, err)) return false; }
    else if (a == "--exl3-dir")   { if (!parse_option_value(argc, argv, i, a, cfg.exl3_dir, err)) return false; }
    else if (a == "--metallib")   { if (!parse_option_value(argc, argv, i, a, cfg.metallib_path, err)) return false; }
    else if (a == "--rc-metallib") {
      if (!parse_option_value(argc, argv, i, a, cfg.rc_metallib, err)) return false;
    } else if (a == "--compare-metallib") {
      std::string path;
      if (!parse_option_value(argc, argv, i, a, path, err)) return false;
      cfg.comparisons.push_back(path);
    } else if (a == "--lock-file")  { if (!parse_option_value(argc, argv, i, a, cfg.lock_file, err)) return false; }
    else if (a == "--out-json")   { if (!parse_option_value(argc, argv, i, a, cfg.out_json, err)) return false; }
    else if (a == "--codec")      { if (!parse_option_value(argc, argv, i, a, cfg.codec, err)) return false; }
    else if (a == "--schedule")   { if (!parse_option_value(argc, argv, i, a, cfg.schedule, err)) return false; }
    else if (a == "--order")      { if (!parse_option_value(argc, argv, i, a, cfg.order, err)) return false; }
    else if (a == "--layer") {
      std::string v;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, cfg.layer)) {
        if (err.empty()) err = "Invalid unsigned integer for --layer: " + v;
        return false;
      }
    } else if (a == "--experts") {
      std::string v;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, cfg.experts)) {
        if (err.empty()) err = "Invalid unsigned integer for --experts: " + v;
        return false;
      }
    } else if (a == "--reps") {
      std::string v;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, cfg.reps)) {
        if (err.empty()) err = "Invalid unsigned integer for --reps: " + v;
        return false;
      }
    } else if (a == "--warmup") {
      std::string v;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, cfg.warmup)) {
        if (err.empty()) err = "Invalid unsigned integer for --warmup: " + v;
        return false;
      }
    } else if (a == "--cold-banks") {
      std::string v;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, cfg.cold_banks)) {
        if (err.empty()) err = "Invalid unsigned integer for --cold-banks: " + v;
        return false;
      }
    } else if (a == "--pack-threads") {
      std::string v;
      uint32_t tmp = 0u;
      if (!parse_option_value(argc, argv, i, a, v, err) || !parse_strict_u32(v, tmp) || tmp < 1u || tmp > 64u) {
        if (err.empty()) err = "Invalid --pack-threads (expected 1..64): " + v;
        return false;
      }
      cfg.pack_threads = static_cast<int>(tmp);
    } else {
      err = "Unknown option: " + a;
      return false;
    }
  }

  std::vector<CodecKind> codecs;
  if (!parse_codecs(cfg.codec, codecs)) {
    err = "Invalid --codec '" + cfg.codec + "' (expected: all|mxfp4|exl3|laneq2p6|laneq3p0)";
    return false;
  }
  ScheduleMode sm = ScheduleMode::kTop6Row03;
  if (!parse_schedule_mode(cfg.schedule, sm)) {
    err = "Invalid --schedule '" + cfg.schedule + "' (expected: top6_row03|top6_b1|uniform_stress)";
    return false;
  }
  OrderMode om = OrderMode::kAbba;
  if (!parse_order_mode(cfg.order, om)) {
    err = "Invalid --order '" + cfg.order + "' (expected: abba|sequential)";
    return false;
  }
  if (!cfg.comparisons.empty() || !cfg.rc_metallib.empty()) {
    if (!cfg.verify || cfg.codec != "all") {
      err = "Library comparisons require --codec all and full verification";
      return false;
    }
  }
  if (!cfg.cpu_selftest) {
    if (cfg.experts < 1u) { err = "--experts must be >= 1"; return false; }
    if ((sm == ScheduleMode::kTop6Row03 || sm == ScheduleMode::kTop6DecodeB1) && cfg.experts < LANEQ_DSV41_TOPK) {
      err = "--experts must be >= 6 for top6 schedules";
      return false;
    }
    if (cfg.reps < 1u || cfg.reps > kMaxReps) {
      err = "--reps must be in 1..100000";
      return false;
    }
    if (cfg.warmup > kMaxWarmup) {
      err = "--warmup must be in 0..10000";
      return false;
    }
    if (!cfg.no_internal_lock && cfg.lock_file.empty()) {
      err = "--lock-file must be non-empty when internal locking is active";
      return false;
    }
  }
  return true;
}

bool build_schedule_banks(
    ScheduleMode mode, uint32_t R, uint32_t num_experts, uint32_t requested_cold_banks,
    std::vector<ScheduledBank>& banks, std::string& err) {
  banks.clear();
  if (R == 0u || R > 8u || num_experts == 0u) {
    err = "invalid R or num_experts for schedule";
    return false;
  }

  if (mode == ScheduleMode::kTop6DecodeB1) {
    if (num_experts < LANEQ_DSV41_TOPK) { err = "top6_b1 requires >= 6 experts"; return false; }
    uint32_t max_banks = num_experts / LANEQ_DSV41_TOPK;
    uint32_t nb = (requested_cold_banks == 0u) ? max_banks : requested_cold_banks;
    if (nb == 0u || nb > max_banks) { err = "invalid --cold-banks for top6_b1"; return false; }
    banks.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
      ScheduledBank& sb = banks[b];
      sb.batch_tokens = 1u;
      sb.tot_rows = LANEQ_DSV41_TOPK;
      sb.touched_experts = LANEQ_DSV41_TOPK;
      sb.slots.resize(LANEQ_DSV41_TOPK);
      for (uint32_t k = 0; k < LANEQ_DSV41_TOPK; ++k) {
        LaneQSlot sl{};
        sl.expert_idx = b * LANEQ_DSV41_TOPK + k;
        sl.num_hits = 1u;
        sl.out_base = k;
        sl.token_ids[0] = 0u;
        sl.weights[0] = kTop6Weights[k];
        sb.slots[k] = sl;
      }
    }
    return true;
  }

  if (mode == ScheduleMode::kTop6Row03) {
    if (num_experts < LANEQ_DSV41_TOPK) { err = "top6_row03 requires >= 6 experts"; return false; }
    uint32_t max_banks = num_experts / LANEQ_DSV41_TOPK;
    uint32_t nb = requested_cold_banks;
    if (nb == 0u) nb = (num_experts >= 12u) ? 2u : 1u;
    if (nb > max_banks) { err = "invalid --cold-banks for top6_row03"; return false; }
    uint32_t groups_per_bank = (num_experts / nb) / LANEQ_DSV41_TOPK;
    if (groups_per_bank == 0u) { err = "not enough experts per cold bank for top6_row03"; return false; }
    uint32_t exp_per_bank = groups_per_bank * LANEQ_DSV41_TOPK;
    banks.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
      ScheduledBank& sb = banks[b];
      sb.batch_tokens = groups_per_bank * R;
      sb.tot_rows = exp_per_bank * R;
      sb.touched_experts = exp_per_bank;
      sb.slots.resize(exp_per_bank);
      uint32_t base_e = b * exp_per_bank;
      for (uint32_t g = 0; g < groups_per_bank; ++g) {
        for (uint32_t k = 0; k < LANEQ_DSV41_TOPK; ++k) {
          uint32_t s = g * LANEQ_DSV41_TOPK + k;
          LaneQSlot sl{};
          sl.expert_idx = base_e + s;
          sl.num_hits = R;
          sl.out_base = s * R;
          for (uint32_t h = 0; h < R; ++h) {
            sl.token_ids[h] = g * R + h;
            sl.weights[h] = kTop6Weights[(k + h) % LANEQ_DSV41_TOPK];
          }
          sb.slots[s] = sl;
        }
      }
    }
    return true;
  }

  // Explicitly labeled uniform_stress schedule
  uint32_t nb = (requested_cold_banks == 0u) ? 1u : requested_cold_banks;
  if (nb > num_experts) { err = "invalid --cold-banks for uniform_stress"; return false; }
  uint32_t exp_per_bank = num_experts / nb;
  banks.resize(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    ScheduledBank& sb = banks[b];
    sb.batch_tokens = std::max(R, 8u);
    sb.tot_rows = exp_per_bank * R;
    sb.touched_experts = exp_per_bank;
    sb.slots.resize(exp_per_bank);
    uint32_t base_e = b * exp_per_bank;
    for (uint32_t s = 0; s < exp_per_bank; ++s) {
      LaneQSlot sl{};
      sl.expert_idx = base_e + s;
      sl.num_hits = R;
      sl.out_base = s * R;
      for (uint32_t h = 0; h < R; ++h) {
        sl.token_ids[h] = (s + h) % sb.batch_tokens;
        sl.weights[h] = 1.0f / static_cast<float>(R);
      }
      sb.slots[s] = sl;
    }
  }
  return true;
}

std::vector<SweepStep> build_sweep_order(size_t num_codecs, uint32_t reps, OrderMode mode) {
  std::vector<SweepStep> seq;
  seq.reserve(num_codecs * size_t(reps));
  if (mode == OrderMode::kAbba) {
    for (uint32_t r = 0; r < reps; ++r) {
      bool rev = ((r & 1u) != 0u);
      for (size_t i = 0; i < num_codecs; ++i) {
        size_t ci = rev ? (num_codecs - 1u - i) : i;
        seq.push_back({r, ci});
      }
    }
  } else {
    for (size_t ci = 0; ci < num_codecs; ++ci) {
      for (uint32_t r = 0; r < reps; ++r) {
        seq.push_back({r, ci});
      }
    }
  }
  return seq;
}

bool compute_timing_stats(
    const std::vector<double>& samples, size_t touched_bytes, TimingStats& out, std::string& err) {
  out.ok = false;
  if (samples.empty()) { err = "empty timing sample vector"; return false; }
  if (touched_bytes == 0u) { err = "touched_bytes must be > 0"; return false; }
  std::vector<double> sorted;
  sorted.reserve(samples.size());
  for (double v : samples) {
    if (!std::isfinite(v) || v <= 0.0) {
      err = "non-finite or non-positive GPU timing sample";
      return false;
    }
    sorted.push_back(v);
  }
  std::sort(sorted.begin(), sorted.end());
  size_t n = sorted.size();
  out.med_us = sorted[n / 2u];
  out.p10_us = sorted[n / 10u];
  out.p90_us = sorted[(n * 9u) / 10u];
  out.gbs = static_cast<double>(touched_bytes) / (out.med_us * 1e3);
  out.touched_bytes = touched_bytes;
  if (!std::isfinite(out.med_us) || !std::isfinite(out.p10_us) ||
      !std::isfinite(out.p90_us) || !std::isfinite(out.gbs)) {
    err = "non-finite timing summary statistic";
    return false;
  }
  out.ok = true;
  return true;
}

std::string json_escape_utf8(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8u);
  for (unsigned char c : s) {
    switch (c) {
      case '"':  o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20u || c == 0x7Fu) {
          char esc[8];
          std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
          o += esc;
        } else {
          o.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return o;
}

bool check_f32_parity(
    const char* label, const float* got, const float* ref, size_t n,
    bool bit_exact, double max_tol, bool quiet) {
  if (!got || !ref || n == 0u) return false;
  double max_abs = 0.0;
  size_t bit_diff = 0u, nf = 0u;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { nf++; continue; }
    double d = std::fabs(double(got[i]) - double(ref[i]));
    if (d > max_abs) max_abs = d;
    if (std::memcmp(&got[i], &ref[i], 4u) != 0) bit_diff++;
  }
  if (!quiet) {
    std::printf("  [VERIFY] %-30s max_abs=%.3e bit_diffs=%zu/%zu nonfinite=%zu\n",
                label, max_abs, bit_diff, n, nf);
  }
  if (nf > 0u) return false;
  return bit_exact ? (bit_diff == 0u) : (max_abs <= max_tol);
}

bool check_bf16_ulp_parity(
    const char* label, const uint16_t* got, const uint16_t* ref, size_t n,
    uint32_t max_ulp, bool quiet) {
  if (!got || !ref || n == 0u) return false;
  uint32_t worst_ulp = 0u;
  size_t diff_cnt = 0u, nf = 0u;
  for (size_t i = 0; i < n; ++i) {
    float g = laneq_bf16_to_f32(got[i]), r = laneq_bf16_to_f32(ref[i]);
    if (!std::isfinite(g) || !std::isfinite(r)) { nf++; continue; }
    if (got[i] != ref[i]) {
      diff_cnt++;
      uint32_t u = ((got[i] & 0x8000u) == (ref[i] & 0x8000u))
          ? ((got[i] > ref[i]) ? uint32_t(got[i] - ref[i]) : uint32_t(ref[i] - got[i]))
          : (uint32_t(got[i] & 0x7FFFu) + uint32_t(ref[i] & 0x7FFFu));
      if (u > worst_ulp) worst_ulp = u;
    }
  }
  if (!quiet) {
    std::printf("  [VERIFY] %-30s worst_bf16_ulp=%u diffs=%zu/%zu nonfinite=%zu\n",
                label, worst_ulp, diff_cnt, n, nf);
  }
  return nf == 0u && worst_ulp <= max_ulp;
}

bool check_f16_ulp_parity(
    const char* label, const uint16_t* got, const uint16_t* ref, size_t n,
    uint32_t max_ulp, bool quiet) {
  if (!got || !ref || n == 0u) return false;
  uint32_t worst_ulp = 0u;
  size_t diff_cnt = 0u, nf = 0u;
  for (size_t i = 0; i < n; ++i) {
    if (((got[i] & 0x7C00u) == 0x7C00u) || ((ref[i] & 0x7C00u) == 0x7C00u)) { nf++; continue; }
    if (got[i] != ref[i]) {
      diff_cnt++;
      uint32_t u = ((got[i] & 0x8000u) == (ref[i] & 0x8000u))
          ? ((got[i] > ref[i]) ? uint32_t(got[i] - ref[i]) : uint32_t(ref[i] - got[i]))
          : (uint32_t(got[i] & 0x7FFFu) + uint32_t(ref[i] & 0x7FFFu));
      if (u > worst_ulp) worst_ulp = u;
    }
  }
  if (!quiet) {
    std::printf("  [VERIFY] %-30s worst_f16_ulp=%u diffs=%zu/%zu nonfinite=%zu\n",
                label, worst_ulp, diff_cnt, n, nf);
  }
  return nf == 0u && worst_ulp <= max_ulp;
}

} // namespace laneq
