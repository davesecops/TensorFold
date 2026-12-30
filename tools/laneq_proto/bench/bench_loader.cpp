// Pure-CPU strict safetensors reader, LaneQ-2.6/LaneQ-3.0 dataset packer, and CPU self-test.
#include "bench_loader.h"
#include "json_strict.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace laneq {

namespace {

uint64_t xorshift64(uint64_t& s) {
  uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (s = x);
}

size_t dtype_itemsize(const std::string& dt) {
  if (dt == "U8" || dt == "I8" || dt == "F8_E8M0" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1u;
  if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2u;
  if (dt == "U32" || dt == "I32" || dt == "F32") return 4u;
  if (dt == "U64" || dt == "I64" || dt == "F64") return 8u;
  return 0u;
}

class MiniSafetensorStore {
 public:
  bool init(const std::string& dir, std::string& err) {
    base_dir_ = dir;
    std::string idx_path = dir + "/model.safetensors.index.json";
    std::ifstream f(idx_path, std::ios::binary);
    if (!f) { err = "cannot open " + idx_path; return false; }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    bool found_wm = false;
    StrictJsonParser jp(text, err);
    bool ok = jp.parse_root_object([&](const std::string& k) -> bool {
      if (k != "weight_map") return jp.parse_value(1);
      found_wm = true;
      return jp.parse_object(1, [&](const std::string& tk) -> bool {
        std::string shard;
        if (!jp.parse_string(shard) || shard.empty() || shard.find('\0') != std::string::npos) {
          if (err.empty()) err = "invalid shard path for " + tk;
          return false;
        }
        weight_map_.emplace(tk, std::move(shard));
        return true;
      });
    });
    if (!ok) return false;
    if (!found_wm || weight_map_.empty()) { err = "missing or empty weight_map in " + idx_path; return false; }
    return true;
  }

  bool read_tensor(
      const std::string& key, const std::vector<std::string>& allowed_dtypes,
      const std::vector<uint64_t>& expected_shape,
      std::vector<uint8_t>& out, std::string& err) {
    auto it = weight_map_.find(key);
    if (it == weight_map_.end()) { err = "key not found in weight_map: " + key; return false; }
    const std::string& shard = it->second;
    const ShardHeader* hdr = get_header(shard, err);
    if (!hdr) return false;
    auto tit = hdr->tensors.find(key);
    if (tit == hdr->tensors.end()) { err = "key not found in shard header: " + key; return false; }
    const TensorMeta& tm = tit->second;

    bool dt_ok = false;
    for (const auto& ad : allowed_dtypes) if (tm.dtype == ad) { dt_ok = true; break; }
    if (!dt_ok) { err = "unsupported dtype '" + tm.dtype + "' for " + key; return false; }
    if (tm.shape != expected_shape) { err = "unexpected shape for " + key; return false; }

    size_t item_sz = dtype_itemsize(tm.dtype);
    uint64_t nelems = 1ull;
    for (uint64_t d : tm.shape) {
      if (d > 0ull && nelems > (UINT64_MAX / d)) { err = "shape overflow for " + key; return false; }
      nelems *= d;
    }
    if (item_sz == 0u || nelems > (UINT64_MAX / item_sz)) { err = "size overflow for " + key; return false; }
    uint64_t expected_bytes = nelems * item_sz;
    if ((tm.off1 - tm.off0) != expected_bytes) {
      err = "byte length mismatch vs shape*dtype for " + key;
      return false;
    }

    size_t nbytes = static_cast<size_t>(expected_bytes);
    out.resize(nbytes);
    std::ifstream f(base_dir_ + "/" + shard, std::ios::binary);
    if (!f) { err = "cannot open shard " + shard; return false; }
    f.seekg(static_cast<std::streamoff>(8ull + hdr->header_len + tm.off0));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(nbytes));
    if (!f || static_cast<size_t>(f.gcount()) != nbytes) { err = "short read on " + key; return false; }
    return true;
  }

 private:
  struct TensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off0 = 0ull;
    uint64_t off1 = 0ull;
  };
  struct ShardHeader {
    uint64_t header_len = 0ull;
    uint64_t file_size = 0ull;
    std::unordered_map<std::string, TensorMeta> tensors;
  };

  const ShardHeader* get_header(const std::string& shard, std::string& err) {
    auto it = cache_.find(shard);
    if (it != cache_.end()) return &it->second;
    std::ifstream f(base_dir_ + "/" + shard, std::ios::binary);
    if (!f) { err = "cannot open shard " + shard; return nullptr; }
    f.seekg(0, std::ios::end);
    std::streamoff fsz_off = f.tellg();
    if (fsz_off < 8) { err = "shard too small: " + shard; return nullptr; }
    uint64_t fsz = static_cast<uint64_t>(fsz_off);
    f.seekg(0, std::ios::beg);

    uint64_t hlen = 0ull;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0ull || hlen > (1ull << 28) || 8ull + hlen > fsz) { err = "invalid safetensors header length in " + shard; return nullptr; }
    std::string htext(static_cast<size_t>(hlen), '\0');
    f.read(htext.data(), static_cast<std::streamsize>(hlen));
    if (!f || static_cast<uint64_t>(f.gcount()) != hlen) { err = "short read on header of " + shard; return nullptr; }
    uint64_t data_size = fsz - (8ull + hlen);

    ShardHeader sh{hlen, fsz, {}};
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    StrictJsonParser jp(htext, err);
    bool ok = jp.parse_root_object([&](const std::string& key) -> bool {
      if (key == "__metadata__") return jp.parse_value(1);
      TensorMeta tm;
      bool has_dt = false, has_sh = false, has_off = false;
      bool inner_ok = jp.parse_object(1, [&](const std::string& fk) -> bool {
        if (fk == "dtype") {
          if (!jp.parse_string(tm.dtype) || tm.dtype.empty()) {
            if (err.empty()) err = "invalid dtype for " + key;
            return false;
          }
          has_dt = true;
          return true;
        } else if (fk == "shape") {
          if (!jp.parse_u64_array(tm.shape)) {
            if (err.empty()) err = "invalid shape for " + key;
            return false;
          }
          has_sh = true;
          return true;
        } else if (fk == "data_offsets") {
          std::vector<uint64_t> offs;
          if (!jp.parse_u64_array(offs) || offs.size() != 2u) {
            if (err.empty()) err = "invalid data_offsets (must be 2 unsigned ints) for " + key;
            return false;
          }
          tm.off0 = offs[0]; tm.off1 = offs[1]; has_off = true;
          return true;
        }
        return jp.parse_value(2);
      });
      if (!inner_ok) return false;
      if (!has_dt || !has_sh || !has_off) { err = "incomplete tensor metadata for " + key; return false; }
      if (tm.off1 < tm.off0 || tm.off1 > data_size) { err = "out-of-bounds data_offsets for " + key; return false; }
      if (tm.off1 > tm.off0) spans.emplace_back(tm.off0, tm.off1);
      sh.tensors.emplace(key, std::move(tm));
      return true;
    });
    if (!ok) return nullptr;

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].first < spans[i - 1].second) { err = "overlapping tensor spans detected in shard " + shard; return nullptr; }
    }
    auto res = cache_.emplace(shard, std::move(sh));
    return &res.first->second;
  }

  std::string base_dir_;
  std::unordered_map<std::string, std::string> weight_map_;
  std::unordered_map<std::string, ShardHeader> cache_;
};

bool pack_expert_codecs(
    LoadedExpert& ex, uint32_t lq30_seed, int threads, double& t26, double& t30, std::string& err) {
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  if (laneq2p6_pack_mxfp4(ex.mx_w1.weight.data(), ex.mx_w1.scale.data(), ex.mx_w1.N, ex.mx_w1.K, threads, &ex.lq26_w1) != 0 ||
      laneq2p6_pack_mxfp4(ex.mx_w3.weight.data(), ex.mx_w3.scale.data(), ex.mx_w3.N, ex.mx_w3.K, threads, &ex.lq26_w3) != 0 ||
      laneq2p6_pack_mxfp4(ex.mx_w2.weight.data(), ex.mx_w2.scale.data(), ex.mx_w2.N, ex.mx_w2.K, threads, &ex.lq26_w2) != 0) {
    err = "laneq2p6_pack_mxfp4 failed";
    return false;
  }
  auto t1 = clk::now();
  if (laneq3p0_pack_mxfp4(ex.mx_w1.weight.data(), ex.mx_w1.scale.data(), ex.mx_w1.N, ex.mx_w1.K, 1u, lq30_seed, threads, &ex.lq30_w1) != 0 ||
      laneq3p0_pack_mxfp4(ex.mx_w3.weight.data(), ex.mx_w3.scale.data(), ex.mx_w3.N, ex.mx_w3.K, 1u, lq30_seed, threads, &ex.lq30_w3) != 0 ||
      laneq3p0_pack_mxfp4(ex.mx_w2.weight.data(), ex.mx_w2.scale.data(), ex.mx_w2.N, ex.mx_w2.K, 1u, lq30_seed, threads, &ex.lq30_w2) != 0) {
    err = "laneq3p0_pack_mxfp4 failed";
    return false;
  }
  auto t2 = clk::now();
  t26 += std::chrono::duration<double>(t1 - t0).count();
  t30 += std::chrono::duration<double>(t2 - t1).count();
  return true;
}

} // namespace

LoadedExpert::LoadedExpert(LoadedExpert&& o) noexcept
    : layer(o.layer), expert_id(o.expert_id),
      mx_w1(std::move(o.mx_w1)), mx_w3(std::move(o.mx_w3)), mx_w2(std::move(o.mx_w2)),
      exl_w1(std::move(o.exl_w1)), exl_w3(std::move(o.exl_w3)), exl_w2(std::move(o.exl_w2)),
      lq26_w1(o.lq26_w1), lq26_w3(o.lq26_w3), lq26_w2(o.lq26_w2),
      lq30_w1(o.lq30_w1), lq30_w3(o.lq30_w3), lq30_w2(o.lq30_w2) {
  o.lq26_w1 = {}; o.lq26_w3 = {}; o.lq26_w2 = {};
  o.lq30_w1 = {}; o.lq30_w3 = {}; o.lq30_w2 = {};
}

LoadedExpert& LoadedExpert::operator=(LoadedExpert&& o) noexcept {
  if (this == &o) return *this;
  laneq2p6_free(&lq26_w1); laneq2p6_free(&lq26_w3); laneq2p6_free(&lq26_w2);
  laneq3p0_free(&lq30_w1); laneq3p0_free(&lq30_w3); laneq3p0_free(&lq30_w2);
  layer = o.layer; expert_id = o.expert_id;
  mx_w1 = std::move(o.mx_w1); mx_w3 = std::move(o.mx_w3); mx_w2 = std::move(o.mx_w2);
  exl_w1 = std::move(o.exl_w1); exl_w3 = std::move(o.exl_w3); exl_w2 = std::move(o.exl_w2);
  lq26_w1 = o.lq26_w1; lq26_w3 = o.lq26_w3; lq26_w2 = o.lq26_w2;
  lq30_w1 = o.lq30_w1; lq30_w3 = o.lq30_w3; lq30_w2 = o.lq30_w2;
  o.lq26_w1 = {}; o.lq26_w3 = {}; o.lq26_w2 = {};
  o.lq30_w1 = {}; o.lq30_w3 = {}; o.lq30_w2 = {};
  return *this;
}

LoadedExpert::~LoadedExpert() {
  laneq2p6_free(&lq26_w1); laneq2p6_free(&lq26_w3); laneq2p6_free(&lq26_w2);
  laneq3p0_free(&lq30_w1); laneq3p0_free(&lq30_w3); laneq3p0_free(&lq30_w2);
}

size_t ExpertDataset::expert_bytes(size_t idx, CodecKind codec) const {
  if (idx >= experts.size()) return 0u;
  const auto& e = experts[idx];
  switch (codec) {
    case CodecKind::kMxfp4:
      return e.mx_w1.weight.size() + e.mx_w1.scale.size() +
             e.mx_w3.weight.size() + e.mx_w3.scale.size() +
             e.mx_w2.weight.size() + e.mx_w2.scale.size();
    case CodecKind::kExl3:
      return e.exl_w1.trellis_k64.size() * 4u + (e.exl_w1.suh.size() + e.exl_w1.svh.size()) * 2u +
             e.exl_w3.trellis_k64.size() * 4u + (e.exl_w3.suh.size() + e.exl_w3.svh.size()) * 2u +
             e.exl_w2.trellis_k64.size() * 4u + (e.exl_w2.suh.size() + e.exl_w2.svh.size()) * 2u;
    case CodecKind::kLaneQ2p6:
      return laneq2p6_packed_bytes(&e.lq26_w1) + laneq2p6_packed_bytes(&e.lq26_w3) + laneq2p6_packed_bytes(&e.lq26_w2);
    case CodecKind::kLaneQ3p0:
      return laneq3p0_packed_bytes(&e.lq30_w1) + laneq3p0_packed_bytes(&e.lq30_w3) + laneq3p0_packed_bytes(&e.lq30_w2);
  }
  return 0u;
}

size_t ExpertDataset::touched_bytes_for_slots(CodecKind codec, const std::vector<LaneQSlot>& slots) const {
  std::unordered_set<uint32_t> seen;
  size_t total = 0u;
  for (const auto& sl : slots) {
    if (sl.num_hits == 0u) continue;
    if (seen.insert(sl.expert_idx).second) total += expert_bytes(sl.expert_idx, codec);
  }
  return total;
}

size_t ExpertDataset::total_bytes_mxfp4() const {
  size_t s = 0; for (size_t i = 0; i < experts.size(); ++i) s += expert_bytes(i, CodecKind::kMxfp4); return s;
}
size_t ExpertDataset::total_bytes_exl3() const {
  size_t s = 0; for (size_t i = 0; i < experts.size(); ++i) s += expert_bytes(i, CodecKind::kExl3); return s;
}
size_t ExpertDataset::total_bytes_laneq2p6() const {
  size_t s = 0; for (size_t i = 0; i < experts.size(); ++i) s += expert_bytes(i, CodecKind::kLaneQ2p6); return s;
}
size_t ExpertDataset::total_bytes_laneq3p0() const {
  size_t s = 0; for (size_t i = 0; i < experts.size(); ++i) s += expert_bytes(i, CodecKind::kLaneQ3p0); return s;
}

bool load_real_experts(
    const std::string& native_dir, const std::string& exl3_dir,
    uint32_t layer, uint32_t num_experts, int pack_threads,
    ExpertDataset& out, std::string& err, uint32_t hidden, uint32_t inter) {
  MiniSafetensorStore nat, exl;
  if (!nat.init(native_dir, err)) return false;
  if (!exl.init(exl3_dir, err)) return false;

  out.hidden = hidden;
  out.inter  = inter;
  out.lq30_signs_w13.resize((out.hidden + 31u) / 32u);
  out.lq30_signs_w2.resize((out.inter + 31u) / 32u);
  laneq3p0_gen_global_signs(out.hidden, out.lq30_sign_seed, out.lq30_signs_w13.data());
  laneq3p0_gen_global_signs(out.inter,  out.lq30_sign_seed, out.lq30_signs_w2.data());
  out.experts.clear();
  out.experts.reserve(num_experts);
  out.lq26_pack_sec = 0.0;
  out.lq30_pack_sec = 0.0;

  auto load_mx = [&](const std::string& pfx, uint32_t N, uint32_t K, RawMatrixU8& dst) -> bool {
    dst.N = N; dst.K = K;
    if (!nat.read_tensor(pfx + ".weight", {"I8", "U8"}, {N, K / 2u}, dst.weight, err)) return false;
    if (!nat.read_tensor(pfx + ".scale", {"F8_E8M0", "U8"}, {N, K / 32u}, dst.scale, err)) return false;
    for (uint8_t sb : dst.scale) {
      if (sb == 255u) { err = "invalid MXFP4 UE8M0 scale 255 in " + pfx + ".scale"; return false; }
    }
    return true;
  };

  auto load_exl = [&](const std::string& pfx, uint32_t N, uint32_t K, RawExl3Matrix& dst) -> bool {
    dst.N = N; dst.K = K;
    std::vector<uint8_t> tr_b, su_b, sv_b;
    if (!exl.read_tensor(pfx + ".trellis", {"I16", "U16"}, {K / 16u, N / 16u, 40u}, tr_b, err)) return false;
    if (!exl.read_tensor(pfx + ".suh", {"F16"}, {K}, su_b, err)) return false;
    if (!exl.read_tensor(pfx + ".svh", {"F16"}, {N}, sv_b, err)) return false;
    dst.suh.resize(K); std::memcpy(dst.suh.data(), su_b.data(), size_t(K) * 2u);
    dst.svh.resize(N); std::memcpy(dst.svh.data(), sv_b.data(), size_t(N) * 2u);
    for (uint16_t h : dst.suh) if ((h & 0x7C00u) == 0x7C00u) { err = "non-finite FP16 in " + pfx + ".suh"; return false; }
    for (uint16_t h : dst.svh) if ((h & 0x7C00u) == 0x7C00u) { err = "non-finite FP16 in " + pfx + ".svh"; return false; }
    dst.trellis_k64.resize(size_t(N / 16u) * (K / 64u) * 80u);
    if (laneq_exl3_repack_to_k64(reinterpret_cast<const uint16_t*>(tr_b.data()), K, N, dst.trellis_k64.data()) != 0) {
      err = "laneq_exl3_repack_to_k64 failed for " + pfx;
      return false;
    }
    return true;
  };

  for (uint32_t e = 0; e < num_experts; ++e) {
    LoadedExpert ex;
    ex.layer = layer;
    ex.expert_id = e;
    std::string base = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(e);
    if (!load_mx(base + ".w1", out.inter, out.hidden, ex.mx_w1)) return false;
    if (!load_mx(base + ".w3", out.inter, out.hidden, ex.mx_w3)) return false;
    if (!load_mx(base + ".w2", out.hidden, out.inter, ex.mx_w2)) return false;
    if (!load_exl(base + ".w1", out.inter, out.hidden, ex.exl_w1)) return false;
    if (!load_exl(base + ".w3", out.inter, out.hidden, ex.exl_w3)) return false;
    if (!load_exl(base + ".w2", out.hidden, out.inter, ex.exl_w2)) return false;
    if (!pack_expert_codecs(ex, out.lq30_sign_seed, pack_threads, out.lq26_pack_sec, out.lq30_pack_sec, err)) return false;
    out.experts.push_back(std::move(ex));
  }
  return true;
}

bool build_synthetic_experts(
    uint32_t num_experts, uint32_t hidden, uint32_t inter, int pack_threads,
    ExpertDataset& out, std::string& err) {
  out.hidden = hidden;
  out.inter  = inter;
  out.lq30_signs_w13.resize((hidden + 31u) / 32u);
  out.lq30_signs_w2.resize((inter + 31u) / 32u);
  laneq3p0_gen_global_signs(hidden, out.lq30_sign_seed, out.lq30_signs_w13.data());
  laneq3p0_gen_global_signs(inter,  out.lq30_sign_seed, out.lq30_signs_w2.data());
  out.experts.clear();
  out.experts.reserve(num_experts);
  out.lq26_pack_sec = 0.0;
  out.lq30_pack_sec = 0.0;

  uint64_t rng = 0x51A7E20261229ull;
  auto fill_mx = [&](uint32_t N, uint32_t K, RawMatrixU8& dst, bool inject_outlier) {
    dst.N = N; dst.K = K;
    dst.weight.resize(size_t(N) * (K / 2u));
    dst.scale.resize(size_t(N) * (K / 32u));
    for (auto& b : dst.weight) b = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
    for (auto& s : dst.scale)  s = static_cast<uint8_t>(120u + (xorshift64(rng) & 1u));
    if (inject_outlier && N > 10u && K >= 128u) {
      dst.scale[size_t(9) * (K / 32u) + 1u] = 127u;
      dst.weight[size_t(9) * (K / 2u) + 16u + 3u] = 0x77u;
    }
  };
  auto fill_exl = [&](uint32_t N, uint32_t K, RawExl3Matrix& dst) {
    dst.N = N; dst.K = K;
    dst.trellis_k64.resize(size_t(N / 16u) * (K / 64u) * 80u);
    for (auto& w : dst.trellis_k64) w = static_cast<uint32_t>(xorshift64(rng));
    dst.suh.assign(K, 0x3C00u);
    dst.svh.assign(N, 0x3C00u);
  };

  for (uint32_t e = 0; e < num_experts; ++e) {
    LoadedExpert ex;
    ex.expert_id = e;
    fill_mx(inter, hidden, ex.mx_w1, e == 0u);
    fill_mx(inter, hidden, ex.mx_w3, e == 1u);
    fill_mx(hidden, inter, ex.mx_w2, e == 0u);
    fill_exl(inter, hidden, ex.exl_w1);
    fill_exl(inter, hidden, ex.exl_w3);
    fill_exl(hidden, inter, ex.exl_w2);
    if (!pack_expert_codecs(ex, out.lq30_sign_seed, pack_threads, out.lq26_pack_sec, out.lq30_pack_sec, err)) return false;
    out.experts.push_back(std::move(ex));
  }
  return true;
}

std::vector<uint16_t> make_deterministic_x_bf16(uint32_t num_rows, uint32_t K, uint64_t seed) {
  std::vector<uint16_t> x(size_t(num_rows) * K);
  uint64_t rng = seed ? seed : 0x1337DEADBEEFull;
  for (auto& v : x) {
    float f = static_cast<float>(static_cast<int>(xorshift64(rng) % 2001u) - 1000) * 0.001f;
    v = laneq_f32_to_bf16(f);
  }
  return x;
}

std::vector<LaneQSlot> make_uniform_slots(
    uint32_t num_slots, uint32_t hits_per_slot, uint32_t batch_tokens) {
  std::vector<LaneQSlot> slots(num_slots);
  for (uint32_t s = 0; s < num_slots; ++s) {
    LaneQSlot sl{};
    sl.expert_idx = s;
    sl.num_hits = hits_per_slot;
    sl.out_base = s * hits_per_slot;
    for (uint32_t h = 0; h < hits_per_slot && h < 8u; ++h) {
      sl.token_ids[h] = (s + h) % batch_tokens;
      sl.weights[h] = 1.0f / static_cast<float>(hits_per_slot);
    }
    slots[s] = sl;
  }
  return slots;
}

int run_cpu_selftest(int pack_threads) {
  ExpertDataset ds;
  std::string err;
  if (!build_synthetic_experts(2u, 256u, 128u, pack_threads, ds, err)) {
    std::fprintf(stderr, "CPU selftest failed: %s\n", err.c_str());
    return 1;
  }
  auto x = make_deterministic_x_bf16(4u, ds.hidden, 0xABCD1234ull);
  std::vector<uint16_t> x_rot(x.size());
  if (laneq3p0_rotate_x_bf16_oracle(x.data(), ds.lq30_signs_w13.data(), 4u, ds.hidden, x_rot.data()) != 0) {
    std::fprintf(stderr, "CPU selftest LaneQ-3.0 W13 rotate failed\n");
    return 1;
  }

  std::vector<float> rw = {0.5f, 0.25f, 0.15f, 0.10f};
  std::vector<uint16_t> act26(size_t(4) * ds.inter), act30(size_t(4) * ds.inter), actmx(size_t(4) * ds.inter);
  std::vector<float> y26(size_t(4) * ds.hidden), y30(size_t(4) * ds.hidden), ymx(size_t(4) * ds.hidden);

  const auto& ex = ds.experts[0];
  if (laneq2p6_w13_swiglu_oracle(&ex.lq26_w1, &ex.lq26_w3, x.data(), rw.data(), 4u, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act26.data()) != 0 ||
      laneq2p6_gemm_bf16_oracle(&ex.lq26_w2, act26.data(), 4u, y26.data()) != 0 ||
      laneq3p0_w13_swiglu_oracle(&ex.lq30_w1, &ex.lq30_w3, x_rot.data(), rw.data(), 4u, LANEQ_DSV41_SWIGLU_LIMIT, 1u, act30.data()) != 0 ||
      laneq_mxfp4_w13_swiglu_oracle(ex.mx_w1.weight.data(), ex.mx_w1.scale.data(),
                                    ex.mx_w3.weight.data(), ex.mx_w3.scale.data(),
                                    ds.inter, ds.hidden, x.data(), rw.data(), 4u, LANEQ_DSV41_SWIGLU_LIMIT, 1u, actmx.data()) != 0) {
    std::fprintf(stderr, "CPU selftest W13 oracle failed\n");
    return 1;
  }
  std::vector<uint16_t> act30_rot(act30.size());
  if (laneq3p0_rotate_x_bf16_oracle(act30.data(), ds.lq30_signs_w2.data(), 4u, ds.inter, act30_rot.data()) != 0 ||
      laneq3p0_gemm_bf16_oracle(&ex.lq30_w2, act30_rot.data(), 4u, y30.data()) != 0 ||
      laneq_mxfp4_gemm_bf16_oracle(ex.mx_w2.weight.data(), ex.mx_w2.scale.data(), ds.hidden, ds.inter, actmx.data(), 4u, ymx.data()) != 0 ||
      laneq_exl3_k64_gemm_bf16_oracle(ex.exl_w2.trellis_k64.data(), ex.exl_w2.suh.data(), ex.exl_w2.svh.data(),
                                      ds.hidden, ds.inter, actmx.data(), 4u, ymx.data()) != 0) {
    std::fprintf(stderr, "CPU selftest W2/EXL3 oracle failed\n");
    return 1;
  }
  if (ex.lq26_w1.num_res == 0u || ex.lq26_w2.num_res == 0u) {
    std::fprintf(stderr, "CPU selftest expected injected LaneQ-2.6 outlier residuals\n");
    return 1;
  }
  for (size_t i = 0; i < y26.size(); ++i) {
    if (!std::isfinite(y26[i]) || !std::isfinite(y30[i]) || !std::isfinite(ymx[i])) {
      std::fprintf(stderr, "CPU selftest non-finite output at %zu\n", i);
      return 1;
    }
  }
  std::printf(
      "PASS: laneq_bench --cpu-selftest (0 GPU calls, 0 lock touches | bytes MX=%zu EXL3=%zu LaneQ-2.6=%zu LaneQ-3.0=%zu)\n",
      ds.total_bytes_mxfp4(), ds.total_bytes_exl3(), ds.total_bytes_laneq2p6(), ds.total_bytes_laneq3p0());
  return 0;
}

} // namespace laneq
