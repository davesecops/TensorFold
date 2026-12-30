// Strictly CPU-only host unit tests for bench_cli, strict C++ safetensors validation,
// top-6 Row 03 schedules, ABBA ordering, timing/JSON edge cases, and full-chain parity corruption detection.
// Zero GPU calls, zero Metal calls, zero lock touches!
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "../bench/bench_aq.h"
#include "../bench/bench_cli.h"
#include "../bench/bench_loader.h"

namespace fs = std::filesystem;

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                        \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
      g_fails++;                                                                     \
    }                                                                                \
  } while (0)

static bool parse_vec(std::vector<std::string> args, laneq::BenchConfig& cfg, std::string& err, bool& help) {
  std::vector<char*> argv;
  for (auto& s : args) argv.push_back(s.data());
  return laneq::parse_bench_args(static_cast<int>(argv.size()), argv.data(), cfg, err, help);
}

// 1. [P2-7] + [P3-4] CLI parser, lock-path validation, reps overflow, timing stats, UTF-8 JSON escaping
static void test_cli_timing_and_json() {
  laneq::BenchConfig cfg;
  std::string err;
  bool help = false;

  // Reject empty --lock-file "" and flag-swallowing --lock-file --cpu-selftest
  CHECK(!parse_vec({"laneq_bench", "--synthetic", "--lock-file", ""}, cfg, err, help),
        "empty --lock-file must fail");
  CHECK(!parse_vec({"laneq_bench", "--lock-file", "--cpu-selftest"}, cfg, err, help),
        "--lock-file --cpu-selftest must fail instead of swallowing flag");
  CHECK(!parse_vec({"laneq_bench", "--native-dir", ""}, cfg, err, help),
        "empty --native-dir must fail");
  CHECK(!parse_vec({"laneq_bench", "--reps", "4294967293"}, cfg, err, help),
        "huge --reps that would wrap warmup+reps must fail");
  CHECK(!parse_vec({"laneq_bench", "--warmup", "999999"}, cfg, err, help),
        "unbounded --warmup must fail");
  CHECK(!parse_vec({"laneq_bench", "--codec", "bogus"}, cfg, err, help), "bogus codec must fail");
  CHECK(!parse_vec({"laneq_bench", "--schedule", "bogus"}, cfg, err, help), "bogus schedule must fail");
  CHECK(!parse_vec({"laneq_bench", "--order", "bogus"}, cfg, err, help), "bogus order must fail");
  CHECK(!parse_vec({"laneq_bench", "--experts", "4", "--schedule", "top6_row03"}, cfg, err, help),
        "top6_row03 with < 6 experts must fail");

  // Valid default lock, external lock (--no-internal-lock), and early --cpu-selftest must pass
  cfg = laneq::BenchConfig{};
  CHECK(parse_vec({"laneq_bench", "--cpu-selftest"}, cfg, err, help) && cfg.cpu_selftest,
        "--cpu-selftest must pass");
  cfg = laneq::BenchConfig{};
  CHECK(parse_vec({"laneq_bench", "--synthetic", "--no-internal-lock", "--experts", "12", "--reps", "4"}, cfg, err, help) &&
        cfg.no_internal_lock && cfg.clamp_limit == 10.0f && cfg.act_quant,
        "valid external-lock synthetic config must pass");

  cfg = laneq::BenchConfig{};
  CHECK(parse_vec({"laneq_bench", "--synthetic", "--rc-metallib", "rc", "--compare-metallib", "b",
                   "--compare-metallib", "c"}, cfg, err, help) && cfg.rc_metallib == "rc" &&
        cfg.comparisons.size() == 2 && cfg.comparisons[1] == "c", "interleaved libraries");
  cfg = laneq::BenchConfig{};
  CHECK(!parse_vec({"laneq_bench", "--rc-metallib", "rc", "--no-verify"}, cfg, err, help),
        "forbid unverified comparisons");
  cfg = laneq::BenchConfig{};
  CHECK(!parse_vec({"laneq_bench", "--compare-metallib", "b", "--codec", "exl3"}, cfg, err, help),
        "require all codecs for library comparisons");

  // Reject empty or nonpositive timing samples and nonfinite values.
  laneq::TimingStats st;
  CHECK(!laneq::compute_timing_stats({}, 1024u, st, err), "empty samples must fail");
  CHECK(!laneq::compute_timing_stats({10.0, NAN}, 1024u, st, err), "NaN sample must fail");
  CHECK(!laneq::compute_timing_stats({10.0, INFINITY}, 1024u, st, err), "Inf sample must fail");
  CHECK(!laneq::compute_timing_stats({0.0, 10.0}, 1024u, st, err), "zero duration must fail");
  CHECK(!laneq::compute_timing_stats({-1.0, 10.0}, 1024u, st, err), "negative duration must fail");
  CHECK(laneq::compute_timing_stats({100.0, 50.0, 150.0}, 1000000u, st, err) &&
        st.ok && std::fabs(st.med_us - 100.0) < 1e-9 && std::fabs(st.gbs - 10.0) < 1e-9,
        "valid timing stats must compute exact median and GB/s");

  // RFC 8259 UTF-8 JSON string escaping (tabs, newlines, control chars, UTF-8 multi-byte preserved)
  std::string raw = std::string("a\tb\nc\"d\\e") + std::string(1, '\x01') + "caf\xC3\xA9";
  std::string esc = laneq::json_escape_utf8(raw);
  std::string want = "a\\tb\\nc\\\"d\\\\e\\u0001caf\xC3\xA9";
  CHECK(esc == want, "json_escape_utf8 mismatch: got '%s' want '%s'", esc.c_str(), want.c_str());
}

// 2. [P2-4] Realistic top-6 Row 03 schedule, disjoint cold banks, touched-bytes, and ABBA ordering
static void test_schedules_and_abba() {
  std::string err;
  // top6_row03 on 48 experts -> 2 disjoint banks of 24 experts; every token has exact 6 distinct experts
  for (uint32_t R : {1u, 2u, 4u, 8u}) {
    std::vector<laneq::ScheduledBank> banks;
    CHECK(laneq::build_schedule_banks(laneq::ScheduleMode::kTop6Row03, R, 48u, 0u, banks, err),
          "top6_row03 r=%u build: %s", R, err.c_str());
    CHECK(banks.size() == 2u, "48 experts auto-splits into 2 disjoint cold banks");
    std::unordered_set<uint32_t> seen_across_banks;
    for (const auto& bk : banks) {
      CHECK(bk.touched_experts == 24u && bk.slots.size() == 24u, "24 experts per bank");
      CHECK(bk.tot_rows == 24u * R && bk.batch_tokens == 4u * R, "exact top-6 batch size");
      std::vector<std::unordered_set<uint32_t>> tok_ex(bk.batch_tokens);
      std::vector<double> tok_wsum(bk.batch_tokens, 0.0);
      for (const auto& sl : bk.slots) {
        CHECK(seen_across_banks.insert(sl.expert_idx).second, "cold banks must be strictly disjoint");
        CHECK(sl.num_hits == R, "slot hits == R");
        for (uint32_t h = 0; h < sl.num_hits; ++h) {
          uint32_t t = sl.token_ids[h];
          CHECK(t < bk.batch_tokens, "token_id in range");
          CHECK(tok_ex[t].insert(sl.expert_idx).second, "token must hit distinct experts");
          tok_wsum[t] += double(sl.weights[h]);
        }
      }
      for (uint32_t t = 0; t < bk.batch_tokens; ++t) {
        CHECK(tok_ex[t].size() == 6u, "token %u has exact top-6 hits (got %zu)", t, tok_ex[t].size());
        CHECK(std::fabs(tok_wsum[t] - 1.0) < 1e-5, "token %u weights sum to 1.0 (got %g)", t, tok_wsum[t]);
      }
    }
  }

  // top6_b1 on 12 experts -> 2 disjoint 6-expert banks; touched_bytes counts ONLY 6 experts, not 12
  laneq::ExpertDataset ds;
  CHECK(laneq::build_synthetic_experts(12u, 256u, 128u, 2, ds, err), "build 12 synthetic experts");
  std::vector<laneq::ScheduledBank> b1;
  CHECK(laneq::build_schedule_banks(laneq::ScheduleMode::kTop6DecodeB1, 1u, 12u, 0u, b1, err) && b1.size() == 2u,
        "top6_b1 12 experts -> 2 disjoint banks");
  size_t b1_bytes = ds.touched_bytes_for_slots(laneq::CodecKind::kLaneQ3p0, b1[0].slots);
  CHECK(b1_bytes * 2u == ds.total_bytes_laneq3p0(), "touched_bytes counts ONLY active 6-expert bank");

  // ABBA order alternates [0,1,2,3] and [3,2,1,0]
  auto seq = laneq::build_sweep_order(4u, 2u, laneq::OrderMode::kAbba);
  CHECK(seq.size() == 8u &&
        seq[0].codec_idx == 0u && seq[3].codec_idx == 3u &&
        seq[4].codec_idx == 3u && seq[7].codec_idx == 0u,
        "ABBA order must alternate forward and reverse codec passes");
}

class ScopedTempDir {
 public:
  ScopedTempDir() = default;
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  bool create(const char* prefix, std::string& err, const char* base_override = nullptr) {
    reset();
    const char* env_tmp = base_override ? base_override : std::getenv("TMPDIR");
    fs::path base = (env_tmp && env_tmp[0] != '\0') ? fs::path(env_tmp) : fs::path("/tmp");
    std::error_code ec;
    if (!fs::is_directory(base, ec)) {
      err = "temp base directory does not exist: " + base.string();
      return false;
    }
    std::string tmpl = (base / (std::string(prefix) + "XXXXXX")).string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* created = ::mkdtemp(buf.data());
    if (!created) {
      err = std::string("mkdtemp failed: ") + std::strerror(errno);
      return false;
    }
    path_ = fs::path(created);
    owned_ = true;
    return true;
  }

  void reset() {
    if (owned_ && !path_.empty()) {
      std::error_code ec;
      fs::remove_all(path_, ec);
    }
    path_.clear();
    owned_ = false;
  }

  ~ScopedTempDir() { reset(); }

  const fs::path& path() const { return path_; }
  bool owned() const { return owned_; }

 private:
  fs::path path_;
  bool owned_ = false;
};

static void test_scoped_temp_dir_raii() {
  std::string err;
  fs::path created_normal, created_errpath;
  {
    ScopedTempDir td;
    CHECK(td.create("laneq_raii_norm_", err) && td.owned(), "ScopedTempDir normal create: %s", err.c_str());
    if (!td.owned()) return;
    created_normal = td.path();
    std::ofstream(created_normal / "marker") << "ok";
    CHECK(fs::exists(created_normal / "marker"), "marker created inside exclusive dir");
  }
  CHECK(!fs::exists(created_normal), "ScopedTempDir must remove owned dir on normal exit");

  auto early_error_scope = [&]() -> bool {
    ScopedTempDir td;
    if (!td.create("laneq_raii_err_", err) || !td.owned()) return false;
    created_errpath = td.path();
    std::ofstream(created_errpath / "marker") << "err";
    return false; // Simulate early error return
  };
  CHECK(!early_error_scope() && !created_errpath.empty() && !fs::exists(created_errpath),
        "ScopedTempDir must remove owned dir on early error return");

  // Failed create (non-existent base) must NOT claim ownership or touch any pre-existing sentinel
  ScopedTempDir outer;
  CHECK(outer.create("laneq_raii_fail_", err) && outer.owned(), "outer temp dir: %s", err.c_str());
  if (!outer.owned()) return;
  fs::path sentinel = outer.path() / "keep";
  std::ofstream(sentinel) << "untouched";
  {
    ScopedTempDir bad;
    std::string bad_base = (outer.path() / "nonexistent_base").string();
    CHECK(!bad.create("laneq_bad_", err, bad_base.c_str()) && !bad.owned(),
          "mkdtemp under nonexistent base must fail without ownership");
  }
  CHECK(fs::exists(sentinel), "failed ScopedTempDir must never touch pre-existing sentinel");
}

// 3. [P2-5] + [P3] C++ strict safetensors & RFC 8259 JSON validation + preservation of valid fixtures & real L0/L20
static void write_st_dir(
    const fs::path& dir, const std::string& shard_name,
    const std::string& wm_json, const std::string& hdr_json, const std::vector<uint8_t>& payload) {
  fs::create_directories(dir);
  { std::ofstream f(dir / "model.safetensors.index.json", std::ios::binary); f << "{\"weight_map\":" << wm_json << "}"; }
  uint64_t hl = hdr_json.size();
  std::ofstream s(dir / shard_name, std::ios::binary);
  s.write(reinterpret_cast<const char*>(&hl), 8);
  s.write(hdr_json.data(), static_cast<std::streamsize>(hl));
  if (!payload.empty()) s.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

static void make_valid_pair_dirs(
    const fs::path& nat_dir, const fs::path& exl_dir, uint32_t hidden, uint32_t inter,
    const std::string& bad_case) {
  auto build_dir = [&](const fs::path& d, bool is_exl) {
    struct Entry { std::string key, dt, sh; std::vector<uint8_t> data; };
    std::vector<Entry> ents;
    std::string base = "layers.0.ffn.experts.0.";
    struct Proj { const char* name; uint32_t N, K; };
    Proj projs[3] = {{"w1", inter, hidden}, {"w3", inter, hidden}, {"w2", hidden, inter}};
    for (const auto& p : projs) {
      std::string pfx = base + p.name;
      if (!is_exl) {
        std::vector<uint8_t> w(size_t(p.N) * (p.K / 2u), 0x22u);
        std::vector<uint8_t> s(size_t(p.N) * (p.K / 32u), 120u);
        if (bad_case == "scale255" && std::string(p.name) == "w1") s[0] = 255u;
        std::string w_dt = (bad_case == "valid_escaped_u8_utf8" && std::string(p.name) == "w1") ? "\\u00558" : "I8";
        ents.push_back({pfx + ".weight", w_dt, "[" + std::to_string(p.N) + "," + std::to_string(p.K / 2u) + "]", std::move(w)});
        ents.push_back({pfx + ".scale", "F8_E8M0", "[" + std::to_string(p.N) + "," + std::to_string(p.K / 32u) + "]", std::move(s)});
      } else {
        std::vector<uint8_t> tr(size_t(p.K / 16u) * (p.N / 16u) * 80u, 0x11u);
        std::vector<uint8_t> su(size_t(p.K) * 2u, 0u), sv(size_t(p.N) * 2u, 0u);
        for (uint32_t i = 0; i < p.K; ++i) { su[2 * i] = 0x00u; su[2 * i + 1] = 0x3Cu; }
        for (uint32_t i = 0; i < p.N; ++i) { sv[2 * i] = 0x00u; sv[2 * i + 1] = 0x3Cu; }
        if (bad_case == "nan_suh" && std::string(p.name) == "w1") { su[0] = 0x01u; su[1] = 0x7Eu; }
        std::string tr_dt = (bad_case == "wrong_dtype" && std::string(p.name) == "w1") ? "F16" : "I16";
        std::string tr_sh = (bad_case == "transposed_trellis" && std::string(p.name) == "w1")
            ? ("[" + std::to_string(p.N / 16u) + "," + std::to_string(p.K / 16u) + ",40]")
            : ("[" + std::to_string(p.K / 16u) + "," + std::to_string(p.N / 16u) + ",40]");
        ents.push_back({pfx + ".trellis", tr_dt, tr_sh, std::move(tr)});
        ents.push_back({pfx + ".suh", "F16", "[" + std::to_string(p.K) + "]", std::move(su)});
        ents.push_back({pfx + ".svh", "F16", "[" + std::to_string(p.N) + "]", std::move(sv)});
      }
    }
    std::string meta_val = "{\"note\":\"{{{ \\\"data_offsets\\\":[9,9] }\"}";
    if (is_exl && bad_case == "valid_escaped_u8_utf8") meta_val = "{\"note\":\"caf\\u00e9 \\uD83D\\uDE00\"}";
    if (is_exl && bad_case == "dup_meta_lit") meta_val = "{\"a\":\"1\",\"a\":\"2\"}";
    if (is_exl && bad_case == "dup_meta_key") meta_val = "{\"a\":\"1\",\"\\u0061\":\"2\"}";
    if (is_exl && bad_case == "meta_nan") meta_val = "{\"x\":NaN}";
    if (is_exl && bad_case == "meta_inf") meta_val = "{\"x\":Infinity}";
    if (is_exl && bad_case == "meta_neg_inf") meta_val = "{\"x\":-Infinity}";
    if (is_exl && bad_case == "bad_escape") meta_val = "{\"x\":\"\\q\"}";
    if (is_exl && bad_case == "lone_surrogate") meta_val = "{\"x\":\"\\uD800\"}";
    if (is_exl && bad_case == "unescaped_ctrl") meta_val = std::string("{\"x\":\"a") + std::string(1, '\x07') + "b\"}";
    std::string wm = "{", hdr = "{\"__metadata__\":" + meta_val;
    std::vector<uint8_t> payload;
    uint64_t off = 0ull;
    for (size_t i = 0; i < ents.size(); ++i) {
      if (i > 0) wm += ",";
      wm += "\"" + ents[i].key + "\":\"s.safetensors\"";
      uint64_t o0 = off, o1 = off + ents[i].data.size();
      if (is_exl && bad_case == "overlap" && i == 1) { o0 = 0ull; o1 = ents[i].data.size(); }
      std::string off_str = "[" + std::to_string(o0) + "," + std::to_string(o1) + "]";
      if (is_exl && bad_case == "bad_off_str" && i == 0) off_str = "[\"bad\"," + std::to_string(o1) + "]";
      if (is_exl && bad_case == "bad_off_len" && i == 0) off_str = "[0," + std::to_string(o1) + ",999999]";
      if (is_exl && bad_case == "oob_off" && i == 0) off_str = "[0," + std::to_string(o1 + 1000000ull) + "]";
      if (is_exl && bad_case == "leading_zero_off" && i == 0) off_str = "[00," + std::to_string(o1) + "]";
      std::string extra_fields;
      if (is_exl && bad_case == "dup_escaped_dtype" && i == 0) extra_fields = ",\"dt\\u0079pe\":\"" + ents[i].dt + "\"";
      if (is_exl && bad_case == "dup_escaped_offsets" && i == 0) extra_fields = ",\"data_\\u006fffsets\":" + off_str;
      hdr += ",\"" + ents[i].key + "\":{\"dtype\":\"" + ents[i].dt + "\",\"shape\":" + ents[i].sh +
             ",\"data_offsets\":" + off_str + extra_fields + "}";
      payload.insert(payload.end(), ents[i].data.begin(), ents[i].data.end());
      off += ents[i].data.size();
      if (is_exl && bad_case == "dup_tensor" && i == 0) {
        hdr += ",\"" + ents[i].key + "\":{\"dtype\":\"" + ents[i].dt + "\",\"shape\":" + ents[i].sh +
               ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ents[i].data.size()) + "]}";
        payload.insert(payload.end(), ents[i].data.begin(), ents[i].data.end());
        off += ents[i].data.size();
      }
    }
    wm += "}";
    if (is_exl && bad_case == "trunc_hdr") {
      // Omit closing '}'
    } else if (is_exl && bad_case == "trailing_junk") {
      hdr += "} junk";
    } else {
      hdr += "}";
    }
    if (is_exl && (bad_case == "null_wm" || bad_case == "idx_nan")) {
      fs::create_directories(d);
      {
        std::ofstream f(d / "model.safetensors.index.json", std::ios::binary);
        if (bad_case == "null_wm") {
          f << "{\"metadata\":{\"note\":\"weight_map\"},\"weight_map\":null,\"other\":" << wm << "}";
        } else {
          f << "{\"metadata\":{\"x\":NaN},\"weight_map\":" << wm << "}";
        }
      }
      uint64_t hl = hdr.size();
      std::ofstream s(d / "s.safetensors", std::ios::binary);
      s.write(reinterpret_cast<const char*>(&hl), 8);
      s.write(hdr.data(), static_cast<std::streamsize>(hl));
      s.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    } else {
      write_st_dir(d, "s.safetensors", wm, hdr, payload);
    }
  };
  build_dir(nat_dir, false);
  build_dir(exl_dir, true);
}

static void test_cpp_safetensors_validation() {
  ScopedTempDir tmp;
  std::string terr;
  CHECK(tmp.create("laneq_st_host_", terr) && tmp.owned(), "create exclusive temp dir: %s", terr.c_str());
  if (!tmp.owned()) return;
  auto run_case = [&](const std::string& bad_case, bool expect_ok) {
    fs::path root = tmp.path() / (bad_case.empty() ? "valid" : bad_case);
    make_valid_pair_dirs(root / "nat", root / "exl", 256u, 128u, bad_case);
    laneq::ExpertDataset ds;
    std::string err;
    bool ok = laneq::load_real_experts((root / "nat").string(), (root / "exl").string(), 0u, 1u, 2, ds, err, 256u, 128u);
    CHECK(ok == expect_ok, "safetensors case '%s': got ok=%d expect=%d (err=%s)",
          bad_case.empty() ? "valid" : bad_case.c_str(), int(ok), int(expect_ok), err.c_str());
  };

  run_case("", true);
  run_case("valid_escaped_u8_utf8", true);
  run_case("transposed_trellis", false);
  run_case("wrong_dtype", false);
  run_case("overlap", false);
  run_case("nan_suh", false);
  run_case("scale255", false);
  run_case("bad_off_str", false);
  run_case("bad_off_len", false);
  run_case("oob_off", false);
  run_case("dup_tensor", false);
  run_case("trunc_hdr", false);
  run_case("trailing_junk", false);
  run_case("null_wm", false);
  run_case("idx_nan", false);
  run_case("dup_escaped_dtype", false);
  run_case("dup_escaped_offsets", false);
  run_case("dup_meta_lit", false);
  run_case("dup_meta_key", false);
  run_case("leading_zero_off", false);
  run_case("bad_escape", false);
  run_case("meta_nan", false);
  run_case("meta_inf", false);
  run_case("meta_neg_inf", false);
  run_case("lone_surrogate", false);
  run_case("unescaped_ctrl", false);
  tmp.reset();

  // Optional real L0 & L20 preservation check when staged dirs are supplied via environment (no hardcoded home paths)
  const char* nat_env = std::getenv("LANEQ_REAL_NATIVE_DIR");
  const char* exl_env = std::getenv("LANEQ_REAL_EXL3_DIR");
  if (nat_env && exl_env && nat_env[0] != '\0' && exl_env[0] != '\0') {
    for (uint32_t layer : {0u, 20u}) {
      laneq::ExpertDataset rds;
      std::string rerr;
      bool rok = laneq::load_real_experts(nat_env, exl_env, layer, 1u, 4, rds, rerr);
      CHECK(rok && rds.experts.size() == 1u, "real L%u load preservation failed: %s", layer, rerr.c_str());
    }
  }
}

// 4. [P2-3] Prove omitting or corrupting ANY rotation, W3, act_quant, or W2 fails the shared parity checks
static void test_full_chain_parity_corruption_detection() {
  laneq::ExpertDataset ds;
  std::string err;
  CHECK(laneq::build_synthetic_experts(2u, 256u, 128u, 2, ds, err), "build parity test experts");
  const auto& ex = ds.experts[0];
  auto x = laneq::make_deterministic_x_bf16(4u, ds.hidden, 0xCAFE0001ull);
  std::vector<float> rw = {0.4f, 0.3f, 0.2f, 0.1f};

  // LaneQ-3.0 full chain: omitting W2 K-H128 rotation MUST fail W2 rotation parity AND final W2 output parity
  std::vector<uint16_t> xrot(x.size()), act(size_t(4) * ds.inter), arot(size_t(4) * ds.inter);
  std::vector<float> y_good(size_t(4) * ds.hidden), y_norot(size_t(4) * ds.hidden);
  CHECK(laneq3p0_rotate_x_bf16_oracle(x.data(), ds.lq30_signs_w13.data(), 4u, ds.hidden, xrot.data()) == 0, "lq30 rot1");
  CHECK(laneq3p0_w13_swiglu_oracle(&ex.lq30_w1, &ex.lq30_w3, xrot.data(), rw.data(), 4u, 10.0f, 1u, act.data()) == 0, "lq30 w13");
  CHECK(laneq3p0_rotate_x_bf16_oracle(act.data(), ds.lq30_signs_w2.data(), 4u, ds.inter, arot.data()) == 0, "lq30 rot2");
  CHECK(laneq3p0_gemm_bf16_oracle(&ex.lq30_w2, arot.data(), 4u, y_good.data()) == 0, "lq30 w2 good");
  CHECK(laneq3p0_gemm_bf16_oracle(&ex.lq30_w2, act.data(),  4u, y_norot.data()) == 0, "lq30 w2 norot");
  CHECK(laneq::check_bf16_ulp_parity("lq30_rot2_ok", arot.data(), arot.data(), arot.size(), 0u, true), "good rot2 passes");
  CHECK(!laneq::check_bf16_ulp_parity("lq30_rot2_omit", act.data(), arot.data(), arot.size(), 0u, true),
        "omitting W2 K-H128 rotation must fail parity");
  CHECK(!laneq::check_f32_parity("lq30_w2_norot", y_norot.data(), y_good.data(), y_good.size(), true, 0.0, true),
        "omitting W2 K-H128 rotation must fail W2 output parity");

  // EXL3 full 6-stage chain: corrupting W3, omitting act_quant, or corrupting W2 MUST fail shared parity checks
  std::vector<uint16_t> x1r(x.size()), x3r(x.size()), erot(size_t(4) * ds.inter), erot_noaq(size_t(4) * ds.inter), erot_badw3(size_t(4) * ds.inter);
  std::vector<float> r1(size_t(4) * ds.inter), r3(size_t(4) * ds.inter), ysum(size_t(4) * ds.hidden), yout(size_t(4) * ds.hidden);
  CHECK(laneq_exl3_rotate_in_f16_oracle(x.data(), ex.exl_w1.suh.data(), 4u, ds.hidden, x1r.data()) == 0, "exl3 x1r");
  CHECK(laneq_exl3_rotate_in_f16_oracle(x.data(), ex.exl_w3.suh.data(), 4u, ds.hidden, x3r.data()) == 0, "exl3 x3r");
  CHECK(laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w1.trellis_k64.data(), ds.inter, ds.hidden, x1r.data(), 4u, r1.data()) == 0, "exl3 r1");
  CHECK(laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w3.trellis_k64.data(), ds.inter, ds.hidden, x3r.data(), 4u, r3.data()) == 0, "exl3 r3");
  CHECK(laneq_exl3_swiglu_prerotate_f16_oracle(r1.data(), r3.data(), ex.exl_w1.svh.data(), ex.exl_w3.svh.data(), ex.exl_w2.suh.data(), rw.data(), 4u, ds.inter, 10.0f, 1u, erot.data()) == 0, "exl3 swi aq");
  CHECK(laneq_exl3_swiglu_prerotate_f16_oracle(r1.data(), r3.data(), ex.exl_w1.svh.data(), ex.exl_w3.svh.data(), ex.exl_w2.suh.data(), rw.data(), 4u, ds.inter, 10.0f, 0u, erot_noaq.data()) == 0, "exl3 swi noaq");
  CHECK(laneq_exl3_swiglu_prerotate_f16_oracle(r1.data(), r1.data(), ex.exl_w1.svh.data(), ex.exl_w3.svh.data(), ex.exl_w2.suh.data(), rw.data(), 4u, ds.inter, 10.0f, 1u, erot_badw3.data()) == 0, "exl3 bad w3");
  CHECK(laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w2.trellis_k64.data(), ds.hidden, ds.inter, erot.data(), 4u, ysum.data()) == 0, "exl3 w2");
  CHECK(laneq_exl3_rotate_out_f32_oracle(ysum.data(), ex.exl_w2.svh.data(), 4u, ds.hidden, yout.data()) == 0, "exl3 out");
  CHECK(!laneq::check_f16_ulp_parity("exl3_noaq", erot_noaq.data(), erot.data(), erot.size(), 2u, true),
        "omitting act_quant in EXL3 must fail parity");
  CHECK(!laneq::check_f16_ulp_parity("exl3_badw3", erot_badw3.data(), erot.data(), erot.size(), 2u, true),
        "corrupting/aliasing W3 in EXL3 must fail parity");
  CHECK(!laneq::check_f32_parity("exl3_omit_outrot", ysum.data(), yout.data(), yout.size(), true, 0.0, true),
        "omitting final W2 inverse rotation in EXL3 must fail parity");
}

static void test_activation_rounding() {
  constexpr unsigned n = 1024;
  float g[n], u[n], w = 0x1.3d70a4p-2f;
  uint16_t before[n], after[n], ref[n];
  for (unsigned i = 0; i < n; ++i) {
    g[i] = float(int(i % 23) - 11);
    u[i] = std::ldexp(float(int(i % 61) - 30), -int(i % 19));
  }
  g[0] = -0x1.52p-6f;
  u[0] = 0x1.0ap-2f;
  laneq_apply_swiglu_bf16(g, u, &w, 1, n, 10, 0, before);
  laneq_apply_swiglu_bf16(g, u, &w, 1, n, 10, 1, after);
  CHECK(laneq::reference_aq(before, ref, n) && !std::memcmp(after, ref, sizeof(ref)),
        "E4M3 grid must match CPU code-based quantization");
  CHECK(laneq::reference_swiglu_wide(g[0], u[0], w, 10) == 0xba57, "wide BF16 midpoint reference");
  std::fill_n(before, 32, 0);
  before[0] = 0xba57;
  before[1] = 0xba58;
  before[2] = laneq_f32_to_bf16(0.03125f);
  CHECK(laneq::reference_aq(before, ref, 32) && ref[0] == 0xba50 && ref[1] == 0xba60,
        "one BF16 step can change an E4M3 code");
  CHECK(!laneq::check_bf16_ulp_parity("wrong AQ", ref, ref + 1, 1, 0u, true), "reject one E4M3 step");
  before[0] = 0x7f80;
  CHECK(!laneq::reference_aq(before, ref, 32) && !laneq::reference_aq(before + 1, ref, 31),
        "reject nonfinite and incomplete AQ blocks");
}

int main() {
  test_activation_rounding();
  test_cli_timing_and_json();
  test_schedules_and_abba();
  test_scoped_temp_dir_raii();
  test_cpp_safetensors_validation();
  test_full_chain_parity_corruption_detection();
  if (g_fails == 0) {
    std::printf("PASS: test_bench_host (CLI/lock, timing/UTF-8 JSON, top6/ABBA, mkdtemp RAII, RFC 8259 safetensors, full-chain parity)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: test_bench_host (%d failures)\n", g_fails);
  return 1;
}
