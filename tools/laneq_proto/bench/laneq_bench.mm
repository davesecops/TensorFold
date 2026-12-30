// Standalone ObjC++/Metal Silicon Micro-Benchmark Harness for ADR-0004 LaneQ Codecs.
// Compares Native MXFP4, EXL3 2.5 bpw MCG (Apple9 half 2-sided H128), LaneQ-2.6, and LaneQ-3.0
// using realistic top-6 Row 03 schedules (default) or uniform stress mode, paired ABBA interleaving,
// disjoint cold working-set banks, TensorFold clamp=10 + block-32 E4M3 act_quant, and shared full-chain verify.
#include "bench_gpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <vector>

namespace laneq {

id<MTLBuffer> make_gpu_buf(
    id<MTLDevice> dev, const void* src, size_t bytes, NSMutableArray<id<MTLBuffer>>* keep) {
  size_t alloc_sz = bytes > 0 ? bytes : 16;
  id<MTLBuffer> b = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
  if (!b) { std::fprintf(stderr, "Metal allocation failed (%zu bytes)\n", alloc_sz); return nil; }
  if (src && bytes > 0) std::memcpy(b.contents, src, bytes);
  else std::memset(b.contents, 0, alloc_sz);
  if (keep) [keep addObject:b];
  return b;
}

id<MTLComputePipelineState> load_gpu_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  NSString* fn = [NSString stringWithUTF8String:name];
  id<MTLFunction> f = [lib newFunctionWithName:fn];
  if (!f) { std::fprintf(stderr, "Missing Metal kernel: %s\n", name); return nil; }
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
  if (!pso) std::fprintf(stderr, "Failed PSO %s: %s\n", name, err.localizedDescription.UTF8String);
  return pso;
}

void bind_gpu_residency(id<MTLComputeCommandEncoder> enc, NSArray<id<MTLBuffer>>* bufs) {
  if (!bufs || bufs.count == 0) return;
  std::vector<__unsafe_unretained id<MTLResource>> raw;
  raw.reserve(bufs.count);
  for (id<MTLBuffer> b in bufs) raw.push_back(b);
  [enc useResources:raw.data() count:raw.size() usage:MTLResourceUsageRead];
}

bool commit_and_check(id<MTLCommandBuffer> cb, const char* label, double* out_gpu_us) {
  if (!cb) { std::fprintf(stderr, "%s: nil MTLCommandBuffer\n", label); return false; }
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    std::fprintf(stderr, "%s: GPU command buffer failed (status=%ld): %s\n",
                 label, long(cb.status),
                 cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
    return false;
  }
  if (out_gpu_us) {
    double s = cb.GPUStartTime, e = cb.GPUEndTime;
    if (!std::isfinite(s) || !std::isfinite(e) || !(s > 0.0 && e > s)) {
      std::fprintf(stderr, "%s: invalid GPU timestamps (start=%.6f end=%.6f)\n", label, s, e);
      return false;
    }
    double dt_us = (e - s) * 1e6;
    if (!std::isfinite(dt_us) || dt_us <= 0.0) {
      std::fprintf(stderr, "%s: non-finite/non-positive duration %.6f\n", label, dt_us);
      return false;
    }
    *out_gpu_us = dt_us;
  }
  return true;
}

bool upload_gpu_dataset(id<MTLDevice> dev, const ExpertDataset& ds, GpuArena& g) {
  g.res_lq26 = [NSMutableArray array];
  g.res_lq30 = [NSMutableArray array];
  g.res_exl3 = [NSMutableArray array];
  g.res_mx   = [NSMutableArray array];
  size_t ne = ds.experts.size();
  std::vector<LaneQ2p6ExpertDesc> d26(ne);
  std::vector<LaneQ3p0ExpertDesc> d30(ne);
  std::vector<BaselineExl3ExpertDesc> dexl(ne);
  std::vector<BaselineMxfp4ExpertDesc> dmx(ne);

  bool ok = true;
  auto addr_of = [&](const void* src, size_t bytes, NSMutableArray<id<MTLBuffer>>* keep) -> uint64_t {
    id<MTLBuffer> b = make_gpu_buf(dev, src, bytes, keep);
    if (!b) { ok = false; return 0ull; }
    return b.gpuAddress;
  };
  auto up_lq26 = [&](const LaneQ2p6Packed& m) -> LaneQ2p6MatrixDesc {
    return {
      addr_of(m.qw, size_t(m.num_slabs) * 64u * 4u, g.res_lq26),
      addr_of(m.tails, size_t(m.num_slabs) * 32u * 2u, g.res_lq26),
      addr_of(m.tags, size_t(m.num_slabs) * 16u, g.res_lq26),
      addr_of(m.res_offsets, size_t(m.N / 8u + 1u) * 4u, g.res_lq26),
      addr_of(m.res_entries, size_t(m.num_res) * 4u, g.res_lq26), 0ull
    };
  };
  auto up_lq30 = [&](const LaneQ3p0Packed& m) -> LaneQ3p0MatrixDesc {
    return {
      addr_of(m.q_lo, size_t(m.num_slabs) * 64u * 4u, g.res_lq30),
      addr_of(m.q_hi_sgn, size_t(m.num_slabs) * 32u * 4u, g.res_lq30),
      addr_of(m.row_scale, size_t(m.N) * 4u, g.res_lq30), 0ull
    };
  };
  auto up_exl = [&](const RawExl3Matrix& m) -> BaselineExl3MatrixDesc {
    return {
      addr_of(m.trellis_k64.data(), m.trellis_k64.size() * 4u, g.res_exl3),
      addr_of(m.suh.data(), m.suh.size() * 2u, g.res_exl3),
      addr_of(m.svh.data(), m.svh.size() * 2u, g.res_exl3), 0ull
    };
  };
  auto up_mx = [&](const RawMatrixU8& m) -> BaselineMxfp4MatrixDesc {
    return {
      addr_of(m.weight.data(), m.weight.size(), g.res_mx),
      addr_of(m.scale.data(), m.scale.size(), g.res_mx)
    };
  };

  for (size_t i = 0; i < ne && ok; ++i) {
    const auto& ex = ds.experts[i];
    d26[i]  = {up_lq26(ex.lq26_w1), up_lq26(ex.lq26_w3), up_lq26(ex.lq26_w2)};
    d30[i]  = {up_lq30(ex.lq30_w1), up_lq30(ex.lq30_w3), up_lq30(ex.lq30_w2)};
    dexl[i] = {up_exl(ex.exl_w1),   up_exl(ex.exl_w3),   up_exl(ex.exl_w2)};
    dmx[i]  = {up_mx(ex.mx_w1),     up_mx(ex.mx_w3),     up_mx(ex.mx_w2)};
  }
  g.lq26_descs     = make_gpu_buf(dev, d26.data(),  d26.size()  * sizeof(LaneQ2p6ExpertDesc),      nil);
  g.lq30_descs     = make_gpu_buf(dev, d30.data(),  d30.size()  * sizeof(LaneQ3p0ExpertDesc),      nil);
  g.exl3_descs     = make_gpu_buf(dev, dexl.data(), dexl.size() * sizeof(BaselineExl3ExpertDesc),  nil);
  g.mx_descs       = make_gpu_buf(dev, dmx.data(),  dmx.size()  * sizeof(BaselineMxfp4ExpertDesc), nil);
  g.lq30_signs_w13 = make_gpu_buf(dev, ds.lq30_signs_w13.data(), ds.lq30_signs_w13.size() * 4u,    nil);
  g.lq30_signs_w2  = make_gpu_buf(dev, ds.lq30_signs_w2.data(),  ds.lq30_signs_w2.size()  * 4u,    nil);
  return ok && g.lq26_descs && g.lq30_descs && g.exl3_descs && g.mx_descs && g.lq30_signs_w13 && g.lq30_signs_w2;
}

} // namespace laneq

namespace {

struct LockGuard {
  int fd = -1;
  bool acquire(const std::string& path) {
    if (path.empty()) return false;
    fd = open(path.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0 || flock(fd, LOCK_EX) != 0) {
      if (fd >= 0) { close(fd); fd = -1; }
      return false;
    }
    return true;
  }
  ~LockGuard() {
    if (fd >= 0) { flock(fd, LOCK_UN); close(fd); }
  }
};

bool run_tier_sweep(
    id<MTLDevice> dev, id<MTLCommandQueue> q, const std::vector<laneq::ProjectionLibrary>& libs,
    const laneq::ExpertDataset& ds, const laneq::GpuArena& gpu,
    const std::vector<laneq::CodecKind>& codecs,
    laneq::ScheduleMode smode, laneq::OrderMode omode, uint32_t R,
    uint32_t requested_banks, uint32_t warmup, uint32_t reps,
    float clamp_limit, bool apply_act_quant,
    std::vector<laneq::TimingStats>& stats_out) {
  std::vector<laneq::ScheduledBank> banks;
  std::string err;
  if (!laneq::build_schedule_banks(smode, R, static_cast<uint32_t>(ds.experts.size()), requested_banks, banks, err)) {
    std::fprintf(stderr, "Schedule build failed (r=%u): %s\n", R, err.c_str());
    return false;
  }

  const size_t n_banks = banks.size();
  const size_t n_codecs = codecs.size();
  std::vector<laneq::CodecPipelines> psos(n_codecs);
  for (size_t ci = 0; ci < n_codecs; ++ci) {
    if (!laneq::load_codec_pipelines(dev, libs[ci].lib, codecs[ci], R, psos[ci], libs[ci].legacy)) return false;
    std::printf("  [PSO] %s %s TG bytes=%lu/%lu threads=%u/%u\n", libs[ci].path.c_str(),
                psos[ci].kernels.c_str(), (unsigned long)psos[ci].p1.staticThreadgroupMemoryLength,
                (unsigned long)psos[ci].p2.staticThreadgroupMemoryLength, psos[ci].threads13, psos[ci].threads2);
  }

  uint32_t max_batch = 0u, max_rows = 0u, max_slots = 0u;
  for (const auto& bk : banks) {
    max_batch = std::max(max_batch, bk.batch_tokens);
    max_rows  = std::max(max_rows,  bk.tot_rows);
    max_slots = std::max(max_slots, static_cast<uint32_t>(bk.slots.size()));
  }

  laneq::CodecScratch sc;
  if (!laneq::alloc_codec_scratch(dev, max_batch, max_rows, max_slots, ds.hidden, ds.inter, sc)) return false;
  auto x_host = laneq::make_deterministic_x_bf16(max_batch, ds.hidden, 0x99887766ull ^ R);
  std::memcpy(sc.x_buf.contents, x_host.data(), x_host.size() * 2u);

  std::vector<id<MTLBuffer>> bank_sl_bufs(n_banks);
  for (size_t bi = 0; bi < n_banks; ++bi) {
    bank_sl_bufs[bi] = laneq::make_gpu_buf(
        dev, banks[bi].slots.data(), banks[bi].slots.size() * sizeof(LaneQSlot), nil);
    if (!bank_sl_bufs[bi]) return false;
  }

  // Warmup all selected codecs across cold banks
  for (uint32_t w = 0; w < warmup; ++w) {
    size_t bi = w % n_banks;
    sc.sl_buf = bank_sl_bufs[bi];
    for (size_t ci = 0; ci < n_codecs; ++ci) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        laneq::encode_codec_pipeline(
            enc, psos[ci], gpu, sc, codecs[ci], R,
            banks[bi].batch_tokens, banks[bi].tot_rows, static_cast<uint32_t>(banks[bi].slots.size()),
            ds.hidden, ds.inter, clamp_limit, apply_act_quant);
        [enc endEncoding];
        if (!laneq::commit_and_check(cb, laneq::codec_name(codecs[ci]), nullptr)) return false;
      }
    }
  }

  // Timed sweep using paired ABBA or sequential order across disjoint cold banks
  auto steps = laneq::build_sweep_order(n_codecs, reps, omode);
  std::vector<std::vector<double>> samples(n_codecs);
  std::vector<size_t> total_touched_bytes(n_codecs, 0u);
  for (size_t ci = 0; ci < n_codecs; ++ci) samples[ci].reserve(reps);

  for (const auto& stp : steps) {
    size_t bi = stp.rep % n_banks;
    sc.sl_buf = bank_sl_bufs[bi];
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      laneq::encode_codec_pipeline(
          enc, psos[stp.codec_idx], gpu, sc, codecs[stp.codec_idx], R,
          banks[bi].batch_tokens, banks[bi].tot_rows, static_cast<uint32_t>(banks[bi].slots.size()),
          ds.hidden, ds.inter, clamp_limit, apply_act_quant);
      [enc endEncoding];
      double dt_us = 0.0;
      if (!laneq::commit_and_check(cb, laneq::codec_name(codecs[stp.codec_idx]), &dt_us)) return false;
      samples[stp.codec_idx].push_back(dt_us);
      total_touched_bytes[stp.codec_idx] += ds.touched_bytes_for_slots(codecs[stp.codec_idx], banks[bi].slots);
    }
  }

  stats_out.resize(n_codecs);
  for (size_t ci = 0; ci < n_codecs; ++ci) {
    size_t avg_touched = total_touched_bytes[ci] / reps;
    if (!laneq::compute_timing_stats(samples[ci], avg_touched, stats_out[ci], err)) {
      std::fprintf(stderr, "Timing stats failed (%s, r=%u): %s\n", laneq::codec_name(codecs[ci]), R, err.c_str());
      return false;
    }
    stats_out[ci].touched_experts = banks[0].touched_experts;
    stats_out[ci].batch_tokens    = banks[0].batch_tokens;
    stats_out[ci].total_hits      = banks[0].tot_rows;
    stats_out[ci].cold_banks      = static_cast<uint32_t>(n_banks);
    stats_out[ci].kernels         = psos[ci].kernels;
    stats_out[ci].samples_us      = std::move(samples[ci]);
  }
  return true;
}

} // namespace

int main(int argc, char** argv) {
  laneq::BenchConfig cfg;
  std::string err;
  bool help = false;
  if (!laneq::parse_bench_args(argc, argv, cfg, err, help)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  if (help) { laneq::print_bench_usage(argv[0]); return 0; }
  if (cfg.cpu_selftest) return laneq::run_cpu_selftest(cfg.pack_threads);

  LockGuard lock;
  if (!cfg.no_internal_lock) {
    if (!lock.acquire(cfg.lock_file)) {
      std::fprintf(stderr, "Failed to acquire lock '%s'\n", cfg.lock_file.c_str());
      return 1;
    }
  }

  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "No Metal GPU device available\n"); return 1; }
    if (cfg.metallib_path.empty()) cfg.metallib_path = "build/laneq_metal40.metallib";
    auto load = [&](const std::string& path) -> id<MTLLibrary> {
      NSError* error = nil;
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
      id<MTLLibrary> result = [dev newLibraryWithURL:url error:&error];
      if (!result) std::fprintf(stderr, "Failed to load %s: %s\n", path.c_str(), error.localizedDescription.UTF8String);
      return result;
    };
    id<MTLLibrary> lib = load(cfg.metallib_path);
    if (!lib) return 1;
    std::vector<laneq::ProjectionLibrary> peers;
    if (!cfg.rc_metallib.empty()) peers.push_back({load(cfg.rc_metallib), cfg.rc_metallib, true});
    for (const auto& path : cfg.comparisons) peers.push_back({load(path), path, false});
    for (const auto& peer : peers) if (!peer.lib) return 1;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) { std::fprintf(stderr, "Failed to create MTLCommandQueue\n"); return 1; }

    laneq::ExpertDataset ds;
    bool ok = cfg.synthetic
        ? laneq::build_synthetic_experts(cfg.experts, LANEQ_DSV41_HIDDEN, LANEQ_DSV41_INTER, cfg.pack_threads, ds, err)
        : laneq::load_real_experts(cfg.native_dir, cfg.exl3_dir, cfg.layer, cfg.experts, cfg.pack_threads, ds, err);
    if (!ok) { std::fprintf(stderr, "Dataset load failed: %s\n", err.c_str()); return 1; }

    std::printf("Device: %s | Metallib: %s | Source=%s | Schedule=%s | Order=%s | Layer=%u | Experts=%u | Reps=%u | Clamp=%.1f | ActQuant=%s\n",
                dev.name.UTF8String, cfg.metallib_path.c_str(),
                cfg.synthetic ? "synthetic" : "real", cfg.schedule.c_str(), cfg.order.c_str(),
                cfg.layer, cfg.experts, cfg.reps, cfg.clamp_limit, cfg.act_quant ? "on" : "off");

    laneq::GpuArena gpu;
    if (!laneq::upload_gpu_dataset(dev, ds, gpu)) {
      std::fprintf(stderr, "GPU dataset upload failed\n");
      return 1;
    }

    if (cfg.verify) {
      std::printf("Running full-chain GPU vs CPU oracle validation (r=1, r=2, r=4, r=8, all 4 codecs, shared dispatch)...\n");
      if (!laneq::verify_all_codecs_gpu_vs_cpu(dev, q, lib, ds, gpu, cfg.clamp_limit, cfg.act_quant, peers)) {
        std::fprintf(stderr, "ORACLE VERIFICATION FAILED!\n");
        return 2;
      }
      std::printf("FULL-CHAIN VERIFY PASS\n");
    }

    std::vector<laneq::CodecKind> codecs;
    laneq::ScheduleMode smode = laneq::ScheduleMode::kTop6Row03;
    laneq::OrderMode omode = laneq::OrderMode::kAbba;
    laneq::parse_codecs(cfg.codec, codecs);
    std::vector<laneq::ProjectionLibrary> libs(codecs.size(), {lib, cfg.metallib_path, false});
    for (const auto& peer : peers) {
      for (auto kind : {laneq::CodecKind::kLaneQ2p6, laneq::CodecKind::kLaneQ3p0}) {
        codecs.push_back(kind);
        libs.push_back(peer);
      }
    }
    laneq::parse_schedule_mode(cfg.schedule, smode);
    laneq::parse_order_mode(cfg.order, omode);

    std::vector<uint32_t> r_list = (smode == laneq::ScheduleMode::kTop6DecodeB1)
        ? std::vector<uint32_t>{1u} : std::vector<uint32_t>{1u, 2u, 4u, 8u};

    std::printf("\n%-10s %3s %5s %5s %10s %10s %10s %10s %10s  %s\n",
                "Codec", "R", "TchEx", "Banks", "TchMB", "Med_us", "P10_us", "P90_us", "GB/s", "Library");

    std::string json = "{\n"
        "  \"device\": \"" + laneq::json_escape_utf8(dev.name.UTF8String) + "\",\n"
        "  \"metallib\": \"" + laneq::json_escape_utf8(cfg.metallib_path) + "\",\n"
        "  \"dataset_source\": \"" + std::string(cfg.synthetic ? "synthetic" : "real") + "\",\n"
        "  \"verified\": " + std::string(cfg.verify ? "true" : "false") + ",\n"
        "  \"schedule_mode\": \"" + std::string(laneq::schedule_mode_name(smode)) + "\",\n"
        "  \"order_mode\": \"" + std::string(laneq::order_mode_name(omode)) + "\",\n"
        "  \"clamp_limit\": " + std::to_string(cfg.clamp_limit) + ",\n"
        "  \"act_quant\": " + std::string(cfg.act_quant ? "true" : "false") + ",\n"
        "  \"layer\": " + std::to_string(cfg.layer) + ",\n"
        "  \"loaded_experts\": " + std::to_string(cfg.experts) + ",\n"
        "  \"loaded_bytes\": {\"mxfp4\":" + std::to_string(ds.total_bytes_mxfp4()) +
        ",\"exl3\":" + std::to_string(ds.total_bytes_exl3()) +
        ",\"laneq2p6\":" + std::to_string(ds.total_bytes_laneq2p6()) +
        ",\"laneq3p0\":" + std::to_string(ds.total_bytes_laneq3p0()) + "},\n"
        "  \"reps\": " + std::to_string(cfg.reps) + ",\n"
        "  \"warmup\": " + std::to_string(cfg.warmup) + ",\n"
        "  \"results\": [\n";

    bool first = true;
    for (uint32_t R : r_list) {
      std::vector<laneq::TimingStats> stats;
      if (!run_tier_sweep(dev, q, libs, ds, gpu, codecs, smode, omode, R,
                          cfg.cold_banks, cfg.warmup, cfg.reps, cfg.clamp_limit, cfg.act_quant, stats)) {
        return 3;
      }
      for (size_t ci = 0; ci < codecs.size(); ++ci) {
        const auto& st = stats[ci];
        std::printf("%-10s r=%u %5u %5u %10.2f %10.1f %10.1f %10.1f %10.2f  %s\n",
                    laneq::codec_name(codecs[ci]), R, st.touched_experts, st.cold_banks,
                    double(st.touched_bytes) / 1e6, st.med_us, st.p10_us, st.p90_us, st.gbs, libs[ci].path.c_str());
        if (!first) json += ",\n";
        first = false;
        char buf[640];
        std::snprintf(
            buf, sizeof(buf),
            "    {\"codec\":\"%s\",\"r\":%u,\"cold_banks\":%u,\"batch_tokens\":%u,\"total_hits\":%u,"
            "\"touched_experts\":%u,\"touched_bytes\":%zu,\"med_us\":%.2f,\"p10_us\":%.2f,\"p90_us\":%.2f,"
            "\"gbs\":%.2f,\"kernels\":\"%s\"",
            laneq::codec_name(codecs[ci]), R, st.cold_banks, st.batch_tokens, st.total_hits,
            st.touched_experts, st.touched_bytes, st.med_us, st.p10_us, st.p90_us, st.gbs,
            laneq::json_escape_utf8(st.kernels).c_str());
        json += buf;
        json += ",\"library\":\"" + laneq::json_escape_utf8(libs[ci].path) + "\",\"samples_us\":[";
        for (size_t i = 0; i < st.samples_us.size(); ++i) {
          if (i) json += ",";
          json += std::to_string(st.samples_us[i]);
        }
        json += "]}";
      }
    }
    json += "\n  ]\n}\n";

    if (!cfg.out_json.empty()) {
      std::string tmp_path = cfg.out_json + ".tmp";
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      out << json;
      out.flush();
      if (!out.good() || std::rename(tmp_path.c_str(), cfg.out_json.c_str()) != 0) {
        std::fprintf(stderr, "Failed to write JSON receipt to %s\n", cfg.out_json.c_str());
        return 1;
      }
    }
  }
  return 0;
}
