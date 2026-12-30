// Shared full-chain GPU dispatch helper & comprehensive GPU-vs-CPU parity verification
// across LaneQ-2.6, LaneQ-3.0, Native MXFP4, and EXL3 2.5 MCG (Apple9 half rotations).
// Verification executes the EXACT shared encode_codec_pipeline used during timing, checks
// every CPU oracle return code, and verifies BOTH intermediate rotations/activations and final W2 outputs.
#include "bench_gpu.h"
#include "bench_aq.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace laneq {

bool load_codec_pipelines(
    id<MTLDevice> dev, id<MTLLibrary> lib, CodecKind codec, uint32_t R, CodecPipelines& out, bool legacy) {
  out = CodecPipelines{};
  // Legacy and anchor libraries have only r1/r4/r8. r4 masks inactive hits.
  const bool anchor = codec == CodecKind::kMxfp4 || codec == CodecKind::kExl3;
  const uint32_t width = R == 2 && (legacy || anchor) ? 4 : R;
  std::string rs = "_r" + std::to_string(width);
  // Two N8 strips per SIMD group cover the same 32 channels in 64 threads.
  // Match the specializations in the two LaneQ Metal translation units.
  if (!anchor && !legacy) {
    const bool two_strips = R == 2 || R == 4;
    out.threads13 = two_strips ? 64 : 128;
    out.threads2 = 64;
  }
  if (codec == CodecKind::kLaneQ2p6) {
    out.kernels = "laneq2p6_w13" + rs + "+laneq2p6_w2" + rs;
    out.p1 = load_gpu_pso(dev, lib, ("laneq2p6_w13" + rs).c_str());
    out.p2 = load_gpu_pso(dev, lib, ("laneq2p6_w2" + rs).c_str());
    return out.p1 != nil && out.p2 != nil;
  }
  if (codec == CodecKind::kLaneQ3p0) {
    out.kernels = "laneq3p0_k_h128_bf16+laneq3p0_w13" + rs + "+laneq3p0_k_h128_bf16+laneq3p0_w2" + rs;
    out.ph = load_gpu_pso(dev, lib, "laneq3p0_k_h128_bf16");
    out.p1 = load_gpu_pso(dev, lib, ("laneq3p0_w13" + rs).c_str());
    out.p2 = load_gpu_pso(dev, lib, ("laneq3p0_w2" + rs).c_str());
    return out.ph != nil && out.p1 != nil && out.p2 != nil;
  }
  if (codec == CodecKind::kMxfp4) {
    out.kernels = "baseline_mxfp4_w13" + rs + "+baseline_mxfp4_w2" + rs;
    out.p1 = load_gpu_pso(dev, lib, ("baseline_mxfp4_w13" + rs).c_str());
    out.p2 = load_gpu_pso(dev, lib, ("baseline_mxfp4_w2" + rs).c_str());
    return out.p1 != nil && out.p2 != nil;
  }
  out.kernels = "baseline_exl3_rotate_in_w13+baseline_exl3_w1" + rs + "+w3" + rs +
                "+rotate_out_swiglu+w2" + rs + "+rotate_out_w2";
  out.ph    = load_gpu_pso(dev, lib, "baseline_exl3_rotate_in_w13");
  out.p1    = load_gpu_pso(dev, lib, ("baseline_exl3_w1" + rs).c_str());
  out.p3    = load_gpu_pso(dev, lib, ("baseline_exl3_w3" + rs).c_str());
  out.pro13 = load_gpu_pso(dev, lib, "baseline_exl3_rotate_out_swiglu");
  out.p2    = load_gpu_pso(dev, lib, ("baseline_exl3_w2" + rs).c_str());
  out.pro2  = load_gpu_pso(dev, lib, "baseline_exl3_rotate_out_w2");
  return out.ph != nil && out.p1 != nil && out.p3 != nil &&
         out.pro13 != nil && out.p2 != nil && out.pro2 != nil;
}

bool alloc_codec_scratch(
    id<MTLDevice> dev, uint32_t batch_tokens, uint32_t tot_rows, uint32_t nslots,
    uint32_t hidden, uint32_t inter, CodecScratch& out) {
  out = CodecScratch{};
  out.x_buf     = make_gpu_buf(dev, nullptr, size_t(batch_tokens) * hidden * 2u, nil);
  out.xrot_buf  = make_gpu_buf(dev, nullptr, size_t(batch_tokens) * hidden * 2u, nil);
  out.x1rot_buf = make_gpu_buf(dev, nullptr, size_t(tot_rows) * hidden * 2u, nil);
  out.x3rot_buf = make_gpu_buf(dev, nullptr, size_t(tot_rows) * hidden * 2u, nil);
  out.sl_buf    = make_gpu_buf(dev, nullptr, size_t(nslots) * sizeof(LaneQSlot), nil);
  out.act_buf   = make_gpu_buf(dev, nullptr, size_t(tot_rows) * inter * 2u, nil);
  out.arot_buf  = make_gpu_buf(dev, nullptr, size_t(tot_rows) * inter * 2u, nil);
  out.raw1_buf  = make_gpu_buf(dev, nullptr, size_t(tot_rows) * inter * 4u, nil);
  out.raw3_buf  = make_gpu_buf(dev, nullptr, size_t(tot_rows) * inter * 4u, nil);
  out.ysum_buf  = make_gpu_buf(dev, nullptr, size_t(tot_rows) * hidden * 4u, nil);
  out.y_buf     = make_gpu_buf(dev, nullptr, size_t(tot_rows) * hidden * 4u, nil);
  return out.x_buf && out.xrot_buf && out.x1rot_buf && out.x3rot_buf && out.sl_buf &&
         out.act_buf && out.arot_buf && out.raw1_buf && out.raw3_buf && out.ysum_buf && out.y_buf;
}

void encode_codec_pipeline(
    id<MTLComputeCommandEncoder> enc, const CodecPipelines& pso,
    const GpuArena& gpu, const CodecScratch& sc,
    CodecKind codec, uint32_t R, uint32_t batch_tokens, uint32_t tot_rows,
    uint32_t nslots, uint32_t hidden, uint32_t inter,
    float clamp_limit, bool apply_act_quant) {
  const uint32_t aq = apply_act_quant ? 1u : 0u;
  const LaneQDispatchArgs a13{inter, hidden, nslots, 1u, clamp_limit, aq, 0u, 0u};
  const LaneQDispatchArgs a2 {hidden, inter, nslots, 0u, 0.0f, 0u, 0u, 0u};
  const LaneQKH128Args ha13{batch_tokens, hidden, 0u, 0u};
  const LaneQKH128Args ha2 {tot_rows, inter, 0u, 0u};
  const MTLSize tg128 = MTLSizeMake(128u, 1u, 1u);
  const MTLSize g_w13 = MTLSizeMake((inter + 31u) / 32u, nslots, 1u);
  const MTLSize g_w2  = MTLSizeMake((hidden + 31u) / 32u, nslots, 1u);

  if (codec == CodecKind::kLaneQ2p6 || codec == CodecKind::kMxfp4) {
    bind_gpu_residency(enc, (codec == CodecKind::kLaneQ2p6) ? gpu.res_lq26 : gpu.res_mx);
    id<MTLBuffer> descs = (codec == CodecKind::kLaneQ2p6) ? gpu.lq26_descs : gpu.mx_descs;
    [enc setComputePipelineState:pso.p1];
    [enc setBuffer:sc.x_buf offset:0 atIndex:0];
    [enc setBuffer:descs offset:0 atIndex:1];
    [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
    [enc setBuffer:sc.act_buf offset:0 atIndex:3];
    [enc setBuffer:sc.raw1_buf offset:0 atIndex:4];
    [enc setBytes:&a13 length:sizeof(a13) atIndex:5];
    [enc dispatchThreadgroups:g_w13 threadsPerThreadgroup:MTLSizeMake(pso.threads13, 1, 1)];

    [enc setComputePipelineState:pso.p2];
    [enc setBuffer:sc.act_buf offset:0 atIndex:0];
    [enc setBuffer:descs offset:0 atIndex:1];
    [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
    [enc setBuffer:sc.y_buf offset:0 atIndex:3];
    [enc setBytes:&a2 length:sizeof(a2) atIndex:4];
    [enc dispatchThreadgroups:g_w2 threadsPerThreadgroup:MTLSizeMake(pso.threads2, 1, 1)];
    return;
  }

  if (codec == CodecKind::kLaneQ3p0) {
    bind_gpu_residency(enc, gpu.res_lq30);
    [enc setComputePipelineState:pso.ph];
    [enc setBuffer:sc.x_buf offset:0 atIndex:0];
    [enc setBuffer:gpu.lq30_signs_w13 offset:0 atIndex:1];
    [enc setBuffer:sc.xrot_buf offset:0 atIndex:2];
    [enc setBytes:&ha13 length:sizeof(ha13) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((hidden + 511u) / 512u, batch_tokens, 1u) threadsPerThreadgroup:tg128];

    [enc setComputePipelineState:pso.p1];
    [enc setBuffer:sc.xrot_buf offset:0 atIndex:0];
    [enc setBuffer:gpu.lq30_descs offset:0 atIndex:1];
    [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
    [enc setBuffer:sc.act_buf offset:0 atIndex:3];
    [enc setBuffer:sc.raw1_buf offset:0 atIndex:4];
    [enc setBytes:&a13 length:sizeof(a13) atIndex:5];
    [enc dispatchThreadgroups:g_w13 threadsPerThreadgroup:MTLSizeMake(pso.threads13, 1, 1)];

    [enc setComputePipelineState:pso.ph];
    [enc setBuffer:sc.act_buf offset:0 atIndex:0];
    [enc setBuffer:gpu.lq30_signs_w2 offset:0 atIndex:1];
    [enc setBuffer:sc.arot_buf offset:0 atIndex:2];
    [enc setBytes:&ha2 length:sizeof(ha2) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 511u) / 512u, tot_rows, 1u) threadsPerThreadgroup:tg128];

    [enc setComputePipelineState:pso.p2];
    [enc setBuffer:sc.arot_buf offset:0 atIndex:0];
    [enc setBuffer:gpu.lq30_descs offset:0 atIndex:1];
    [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
    [enc setBuffer:sc.y_buf offset:0 atIndex:3];
    [enc setBytes:&a2 length:sizeof(a2) atIndex:4];
    [enc dispatchThreadgroups:g_w2 threadsPerThreadgroup:MTLSizeMake(pso.threads2, 1, 1)];
    return;
  }

  // Full 6-kernel EXL3 2.5 bpw MCG Apple9 half-rotation pipeline
  bind_gpu_residency(enc, gpu.res_exl3);
  [enc setComputePipelineState:pso.ph];
  [enc setBuffer:sc.x_buf offset:0 atIndex:0];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:1];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
  [enc setBuffer:sc.x1rot_buf offset:0 atIndex:3];
  [enc setBuffer:sc.x3rot_buf offset:0 atIndex:4];
  [enc setBytes:&a13 length:sizeof(a13) atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake((hidden + 511u) / 512u, nslots, R) threadsPerThreadgroup:tg128];

  [enc setComputePipelineState:pso.p1];
  [enc setBuffer:sc.x1rot_buf offset:0 atIndex:0];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:1];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
  [enc setBuffer:sc.raw1_buf offset:0 atIndex:3];
  [enc setBytes:&a13 length:sizeof(a13) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((inter + 63u) / 64u, nslots, 1u) threadsPerThreadgroup:tg128];

  [enc setComputePipelineState:pso.p3];
  [enc setBuffer:sc.x3rot_buf offset:0 atIndex:0];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:1];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
  [enc setBuffer:sc.raw3_buf offset:0 atIndex:3];
  [enc setBytes:&a13 length:sizeof(a13) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((inter + 63u) / 64u, nslots, 1u) threadsPerThreadgroup:tg128];

  [enc setComputePipelineState:pso.pro13];
  [enc setBuffer:sc.raw1_buf offset:0 atIndex:0];
  [enc setBuffer:sc.raw3_buf offset:0 atIndex:1];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:2];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:3];
  [enc setBuffer:sc.arot_buf offset:0 atIndex:4];
  [enc setBuffer:sc.ysum_buf offset:0 atIndex:5];
  [enc setBytes:&a13 length:sizeof(a13) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake((inter + 511u) / 512u, nslots, R) threadsPerThreadgroup:tg128];

  [enc setComputePipelineState:pso.p2];
  [enc setBuffer:sc.arot_buf offset:0 atIndex:0];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:1];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
  [enc setBuffer:sc.ysum_buf offset:0 atIndex:3];
  [enc setBytes:&a2 length:sizeof(a2) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, nslots, 1u) threadsPerThreadgroup:tg128];

  [enc setComputePipelineState:pso.pro2];
  [enc setBuffer:sc.ysum_buf offset:0 atIndex:0];
  [enc setBuffer:gpu.exl3_descs offset:0 atIndex:1];
  [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
  [enc setBuffer:sc.y_buf offset:0 atIndex:3];
  [enc setBytes:&a2 length:sizeof(a2) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((hidden + 511u) / 512u, nslots, R) threadsPerThreadgroup:tg128];
}

namespace {

std::vector<LaneQSlot> make_verify_slots(uint32_t R, uint32_t num_experts, uint32_t batch, uint32_t& tot_rows) {
  uint32_t nslots = (num_experts >= 2u) ? 2u : 1u;
  std::vector<LaneQSlot> slots(nslots);
  uint32_t cursor = 0u;
  for (uint32_t s = 0; s < nslots; ++s) {
    LaneQSlot sl{};
    sl.expert_idx = s;
    sl.num_hits = (s == 1u && R > 1u) ? (R - 1u) : R;
    sl.out_base = cursor;
    for (uint32_t h = 0; h < sl.num_hits; ++h) {
      sl.token_ids[h] = (batch - 1u - ((s * 3u + h * 5u) % batch)) % batch;
      sl.weights[h] = 0.13f + 0.09f * float(h) + 0.05f * float(s);
    }
    cursor += sl.num_hits;
    slots[s] = sl;
  }
  tot_rows = cursor;
  return slots;
}

void zero_scratch_outputs(const CodecScratch& sc) {
  std::memset(sc.xrot_buf.contents,  0, sc.xrot_buf.length);
  std::memset(sc.x1rot_buf.contents, 0, sc.x1rot_buf.length);
  std::memset(sc.x3rot_buf.contents, 0, sc.x3rot_buf.length);
  std::memset(sc.act_buf.contents,   0, sc.act_buf.length);
  std::memset(sc.arot_buf.contents,  0, sc.arot_buf.length);
  std::memset(sc.raw1_buf.contents,  0, sc.raw1_buf.length);
  std::memset(sc.raw3_buf.contents,  0, sc.raw3_buf.length);
  std::memset(sc.ysum_buf.contents,  0, sc.ysum_buf.length);
  std::memset(sc.y_buf.contents,     0, sc.y_buf.length);
}

bool verify_r_tier(
    id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib,
    const ExpertDataset& ds, const GpuArena& gpu, uint32_t R,
    float clamp_limit, bool apply_act_quant, const std::vector<ProjectionLibrary>& peers) {
  const uint32_t batch = 8u;
  uint32_t tot_rows = 0u;
  auto slots = make_verify_slots(R, static_cast<uint32_t>(ds.experts.size()), batch, tot_rows);
  const uint32_t nslots = static_cast<uint32_t>(slots.size());
  auto x_host = make_deterministic_x_bf16(batch, ds.hidden, 0x20261229ull ^ R);

  CodecScratch sc;
  if (!alloc_codec_scratch(dev, batch, tot_rows, nslots, ds.hidden, ds.inter, sc)) return false;
  std::memcpy(sc.x_buf.contents, x_host.data(), x_host.size() * 2u);
  std::memcpy(sc.sl_buf.contents, slots.data(), slots.size() * sizeof(LaneQSlot));

  const uint32_t aq = apply_act_quant ? 1u : 0u;
  const std::string rs = "_r" + std::to_string(R);
  const MTLSize g_w13 = MTLSizeMake((ds.inter + 31u) / 32u, nslots, 1u);

  auto gather_x = [&](const std::vector<uint16_t>& src, const LaneQSlot& sl) -> std::vector<uint16_t> {
    std::vector<uint16_t> out(size_t(sl.num_hits) * ds.hidden);
    for (uint32_t h = 0; h < sl.num_hits; ++h) {
      std::memcpy(out.data() + size_t(h) * ds.hidden,
                  src.data() + size_t(sl.token_ids[h]) * ds.hidden, ds.hidden * 2u);
    }
    return out;
  };

  // Compare each peer with exactly the same CPU-checked intermediates. In
  // particular W2 cannot hide a different activation behind a small error.
  auto verify_laneq = [&](CodecKind codec) -> bool {
    const bool anti = codec == CodecKind::kLaneQ3p0;
    CodecScratch peer;
    if (!peers.empty()) {
      if (!alloc_codec_scratch(dev, batch, tot_rows, nslots, ds.hidden, ds.inter, peer)) return false;
      peer.x_buf = sc.x_buf;
      peer.sl_buf = sc.sl_buf;
    }
    auto run = [&](id<MTLLibrary> library, bool legacy, CodecScratch& buf) -> bool {
      zero_scratch_outputs(buf);
      CodecPipelines pso;
      if (!load_codec_pipelines(dev, library, codec, R, pso, legacy)) return false;
      LaneQDispatchArgs a_raw{ds.inter, ds.hidden, nslots, 0u, clamp_limit, aq, 0u, 0u};
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      encode_codec_pipeline(enc, pso, gpu, buf, codec, R, batch, tot_rows, nslots,
                            ds.hidden, ds.inter, clamp_limit, apply_act_quant);
      [enc setComputePipelineState:pso.p1];
      [enc setBuffer:(anti ? buf.xrot_buf : buf.x_buf) offset:0 atIndex:0];
      [enc setBuffer:(anti ? gpu.lq30_descs : gpu.lq26_descs) offset:0 atIndex:1];
      [enc setBuffer:buf.sl_buf offset:0 atIndex:2];
      [enc setBuffer:buf.act_buf offset:0 atIndex:3];
      [enc setBuffer:buf.raw1_buf offset:0 atIndex:4];
      [enc setBytes:&a_raw length:sizeof(a_raw) atIndex:5];
      [enc dispatchThreadgroups:g_w13 threadsPerThreadgroup:MTLSizeMake(pso.threads13, 1, 1)];
      [enc endEncoding];
      return commit_and_check(cb, pso.kernels.c_str(), nullptr);
    };
    if (!run(lib, false, sc)) return false;
    for (const auto& other : peers) {
      if (!run(other.lib, other.legacy, peer)) return false;
      auto equal = [](id<MTLBuffer> a, id<MTLBuffer> b) {
        return a.length == b.length && std::memcmp(a.contents, b.contents, a.length) == 0;
      };
      bool exact = equal(sc.raw1_buf, peer.raw1_buf) && equal(sc.act_buf, peer.act_buf) &&
                   equal(sc.y_buf, peer.y_buf) && (!anti ||
                   (equal(sc.xrot_buf, peer.xrot_buf) && equal(sc.arot_buf, peer.arot_buf)));
      std::printf("  [COMPARE] %s %s %s full-chain bytes %s\n", other.path.c_str(),
                  codec_name(codec), rs.c_str(), exact ? "PASS" : "FAIL");
      if (!exact) return false;
    }
    return true;
  };

  // ---- 1. LaneQ-2.6 (raw W1 bit-exact + shared full-chain act_out & W2 bit-exact) ----
  {
    if (!verify_laneq(CodecKind::kLaneQ2p6)) return false;

    std::vector<float> ref_raw(size_t(tot_rows) * ds.inter), ref_y(size_t(tot_rows) * ds.hidden);
    std::vector<uint16_t> ref_act(size_t(tot_rows) * ds.inter);
    const uint16_t* gpu_act = reinterpret_cast<const uint16_t*>(sc.act_buf.contents);
    for (const auto& sl : slots) {
      const auto& ex = ds.experts[sl.expert_idx];
      auto xs = gather_x(x_host, sl);
      if (laneq2p6_gemm_bf16_oracle(&ex.lq26_w1, xs.data(), sl.num_hits,
                                    ref_raw.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq2p6_w13_swiglu_oracle(&ex.lq26_w1, &ex.lq26_w3, xs.data(), sl.weights, sl.num_hits,
                                     clamp_limit, aq, ref_act.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq2p6_gemm_bf16_oracle(&ex.lq26_w2, gpu_act + size_t(sl.out_base) * ds.inter, sl.num_hits,
                                    ref_y.data() + size_t(sl.out_base) * ds.hidden) != 0) {
        std::fprintf(stderr, "LaneQ-2.6 CPU oracle failed\n");
        return false;
      }
    }
    if (!check_f32_parity(("LaneQ-2.6 rawW1 " + rs).c_str(), reinterpret_cast<const float*>(sc.raw1_buf.contents), ref_raw.data(), ref_raw.size(), true, 0.0)) return false;
    if (!check_bf16_ulp_parity(("LaneQ-2.6 SwiGLU+AQ " + rs).c_str(), gpu_act, ref_act.data(), ref_act.size(), 1u)) return false;
    if (!check_f32_parity(("LaneQ-2.6 W2 " + rs).c_str(), reinterpret_cast<const float*>(sc.y_buf.contents), ref_y.data(), ref_y.size(), true, 0.0)) return false;
  }

  // ---- 2. LaneQ-3.0 (BOTH K-H128 rotations verified independently + raw W1 + SwiGLU+AQ + W2) ----
  {
    if (!verify_laneq(CodecKind::kLaneQ3p0)) return false;

    std::vector<uint16_t> ref_xrot(x_host.size()), ref_act(size_t(tot_rows) * ds.inter);
    std::vector<uint16_t> ref_arot(size_t(tot_rows) * ds.inter);
    std::vector<float> ref_raw(size_t(tot_rows) * ds.inter), ref_y(size_t(tot_rows) * ds.hidden);
    if (laneq3p0_rotate_x_bf16_oracle(x_host.data(), ds.lq30_signs_w13.data(), batch, ds.hidden, ref_xrot.data()) != 0) {
      std::fprintf(stderr, "LaneQ-3.0 W13 K-H128 CPU oracle failed\n");
      return false;
    }
    const uint16_t* gpu_xrot = reinterpret_cast<const uint16_t*>(sc.xrot_buf.contents);
    const uint16_t* gpu_act  = reinterpret_cast<const uint16_t*>(sc.act_buf.contents);
    const uint16_t* gpu_arot = reinterpret_cast<const uint16_t*>(sc.arot_buf.contents);
    // Independently rotate GPU act_out on CPU with W2 signs to verify GPU W2 rotation (arot_buf)!
    if (laneq3p0_rotate_x_bf16_oracle(gpu_act, ds.lq30_signs_w2.data(), tot_rows, ds.inter, ref_arot.data()) != 0) {
      std::fprintf(stderr, "LaneQ-3.0 W2 K-H128 CPU oracle failed\n");
      return false;
    }
    for (const auto& sl : slots) {
      const auto& ex = ds.experts[sl.expert_idx];
      auto xs = gather_x(ref_xrot, sl);
      if (laneq3p0_gemm_bf16_oracle(&ex.lq30_w1, xs.data(), sl.num_hits,
                                    ref_raw.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq3p0_w13_swiglu_oracle(&ex.lq30_w1, &ex.lq30_w3, xs.data(), sl.weights, sl.num_hits,
                                     clamp_limit, aq, ref_act.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq3p0_gemm_bf16_oracle(&ex.lq30_w2, ref_arot.data() + size_t(sl.out_base) * ds.inter, sl.num_hits,
                                    ref_y.data() + size_t(sl.out_base) * ds.hidden) != 0) {
        std::fprintf(stderr, "LaneQ-3.0 CPU oracle failed\n");
        return false;
      }
    }
    if (!check_bf16_ulp_parity(("LaneQ-3.0 W13 K-H128 " + rs).c_str(), gpu_xrot, ref_xrot.data(), ref_xrot.size(), 0u)) return false;
    if (!check_f32_parity(("LaneQ-3.0 rawW1 " + rs).c_str(), reinterpret_cast<const float*>(sc.raw1_buf.contents), ref_raw.data(), ref_raw.size(), true, 0.0)) return false;
    if (!check_bf16_ulp_parity(("LaneQ-3.0 SwiGLU+AQ " + rs).c_str(), gpu_act, ref_act.data(), ref_act.size(), 1u)) return false;
    if (!check_bf16_ulp_parity(("LaneQ-3.0 W2 K-H128 " + rs).c_str(), gpu_arot, ref_arot.data(), ref_arot.size(), 0u)) return false;
    if (!check_f32_parity(("LaneQ-3.0 W2 " + rs).c_str(), reinterpret_cast<const float*>(sc.y_buf.contents), ref_y.data(), ref_y.size(), true, 0.0)) return false;
  }

  // ---- 3. Baseline MXFP4 (raw W1, pre-AQ, exact E4M3 and W2) ----
  {
    zero_scratch_outputs(sc);
    CodecPipelines pso;
    if (!load_codec_pipelines(dev, lib, CodecKind::kMxfp4, R, pso)) return false;
    LaneQDispatchArgs a_raw{ds.inter, ds.hidden, nslots, 0u, clamp_limit, aq, 0u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    bind_gpu_residency(enc, gpu.res_mx);
    [enc setComputePipelineState:pso.p1];
    [enc setBuffer:sc.x_buf offset:0 atIndex:0];
    [enc setBuffer:gpu.mx_descs offset:0 atIndex:1];
    [enc setBuffer:sc.sl_buf offset:0 atIndex:2];
    [enc setBuffer:sc.act_buf offset:0 atIndex:3];
    [enc setBuffer:sc.raw1_buf offset:0 atIndex:4];
    [enc setBytes:&a_raw length:sizeof(a_raw) atIndex:5];
    [enc dispatchThreadgroups:g_w13 threadsPerThreadgroup:MTLSizeMake(pso.threads13, 1, 1)];
    // The anchor has no rotation. Capture the BF16 input to block AQ in this
    // unused buffer, then run the unmodified timed chain in its normal buffers.
    LaneQDispatchArgs noaq{ds.inter, ds.hidden, nslots, 1u, clamp_limit, 0u, 0u, 0u};
    [enc setBytes:&noaq length:sizeof(noaq) atIndex:5];
    [enc setBuffer:sc.arot_buf offset:0 atIndex:3];
    [enc dispatchThreadgroups:g_w13 threadsPerThreadgroup:MTLSizeMake(pso.threads13, 1, 1)];
    encode_codec_pipeline(enc, pso, gpu, sc, CodecKind::kMxfp4, R, batch, tot_rows, nslots,
                          ds.hidden, ds.inter, clamp_limit, apply_act_quant);
    [enc endEncoding];
    if (!commit_and_check(cb, "verify_mxfp4", nullptr)) return false;

    std::vector<float> ref_raw(size_t(tot_rows) * ds.inter), ref_y(size_t(tot_rows) * ds.hidden);
    std::vector<uint16_t> ref_act(size_t(tot_rows) * ds.inter);
    std::vector<float> ref_up(ref_raw.size());
    const uint16_t* gpu_pre = reinterpret_cast<const uint16_t*>(sc.arot_buf.contents);
    const uint16_t* gpu_act = reinterpret_cast<const uint16_t*>(sc.act_buf.contents);
    for (const auto& sl : slots) {
      const auto& ex = ds.experts[sl.expert_idx];
      auto xs = gather_x(x_host, sl);
      if (laneq_mxfp4_gemm_bf16_oracle(ex.mx_w1.weight.data(), ex.mx_w1.scale.data(), ds.inter, ds.hidden,
                                       xs.data(), sl.num_hits, ref_raw.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq_mxfp4_gemm_bf16_oracle(ex.mx_w3.weight.data(), ex.mx_w3.scale.data(), ds.inter, ds.hidden,
                                       xs.data(), sl.num_hits, ref_up.data() + size_t(sl.out_base) * ds.inter) != 0 ||
          laneq_mxfp4_gemm_bf16_oracle(ex.mx_w2.weight.data(), ex.mx_w2.scale.data(), ds.hidden, ds.inter,
                                       gpu_act + size_t(sl.out_base) * ds.inter, sl.num_hits,
                                       ref_y.data() + size_t(sl.out_base) * ds.hidden) != 0) {
        std::fprintf(stderr, "MXFP4 CPU oracle failed\n");
        return false;
      }
      const size_t off = size_t(sl.out_base) * ds.inter;
      laneq_apply_swiglu_bf16(ref_raw.data() + off, ref_up.data() + off, sl.weights,
                              sl.num_hits, ds.inter, clamp_limit, 0u, ref_act.data() + off);
      for (size_t j = 0; j < size_t(sl.num_hits) * ds.inter; ++j) {
        const size_t i = off + j;
        if (gpu_pre[i] != ref_act[i] &&
            gpu_pre[i] != reference_swiglu_wide(ref_raw[i], ref_up[i], sl.weights[j / ds.inter], clamp_limit)) {
          std::fprintf(stderr, "MXFP4 SwiGLU disagrees with both CPU references at %zu\n", i);
          return false;
        }
      }
    }
    if (!check_f32_parity(("MXFP4 rawW1 " + rs).c_str(), reinterpret_cast<const float*>(sc.raw1_buf.contents), ref_raw.data(), ref_raw.size(), true, 0.0)) return false;
    if (!check_bf16_ulp_parity(("MXFP4 SwiGLU " + rs).c_str(), gpu_pre, ref_act.data(), ref_act.size(), 1u)) return false;
    if (apply_act_quant && !reference_aq(gpu_pre, ref_act.data(), ref_act.size())) return false;
    const uint16_t* expected = apply_act_quant ? ref_act.data() : gpu_pre;
    if (!check_bf16_ulp_parity(("MXFP4 AQ " + rs).c_str(), gpu_act, expected, ref_act.size(), 0u)) return false;
    // The ULP metric treats +0 and -0 as equal. Preserve the sign bit too.
    if (std::memcmp(gpu_act, expected, ref_act.size() * sizeof(uint16_t)) != 0) {
      std::fprintf(stderr, "MXFP4 AQ signed zero mismatch\n");
      return false;
    }
    if (!check_f32_parity(("MXFP4 W2 " + rs).c_str(), reinterpret_cast<const float*>(sc.y_buf.contents), ref_y.data(), ref_y.size(), true, 0.0)) return false;
  }

  // ---- 4. Baseline EXL3 2.5 MCG (FULL 6-kernel Apple9 half chain: x1/x3 rot, W1, W3, SwiGLU+AQ+prerot, W2, out rot) ----
  {
    zero_scratch_outputs(sc);
    CodecPipelines pso;
    if (!load_codec_pipelines(dev, lib, CodecKind::kExl3, R, pso)) return false;

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_codec_pipeline(enc, pso, gpu, sc, CodecKind::kExl3, R, batch, tot_rows, nslots,
                          ds.hidden, ds.inter, clamp_limit, apply_act_quant);
    [enc endEncoding];
    if (!commit_and_check(cb, "verify_exl3_full_chain", nullptr)) return false;

    std::vector<uint16_t> ref_x1rot(size_t(tot_rows) * ds.hidden), ref_x3rot(size_t(tot_rows) * ds.hidden);
    std::vector<float> ref_raw1(size_t(tot_rows) * ds.inter), ref_raw3(size_t(tot_rows) * ds.inter);
    std::vector<uint16_t> ref_arot(size_t(tot_rows) * ds.inter);
    std::vector<float> ref_ysum(size_t(tot_rows) * ds.hidden), ref_y(size_t(tot_rows) * ds.hidden);
    const uint16_t* gpu_arot = reinterpret_cast<const uint16_t*>(sc.arot_buf.contents);

    for (const auto& sl : slots) {
      const auto& ex = ds.experts[sl.expert_idx];
      auto xs = gather_x(x_host, sl);
      size_t off_k = size_t(sl.out_base) * ds.hidden;
      size_t off_n = size_t(sl.out_base) * ds.inter;
      if (laneq_exl3_rotate_in_f16_oracle(xs.data(), ex.exl_w1.suh.data(), sl.num_hits, ds.hidden, ref_x1rot.data() + off_k) != 0 ||
          laneq_exl3_rotate_in_f16_oracle(xs.data(), ex.exl_w3.suh.data(), sl.num_hits, ds.hidden, ref_x3rot.data() + off_k) != 0 ||
          laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w1.trellis_k64.data(), ds.inter, ds.hidden, ref_x1rot.data() + off_k, sl.num_hits, ref_raw1.data() + off_n) != 0 ||
          laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w3.trellis_k64.data(), ds.inter, ds.hidden, ref_x3rot.data() + off_k, sl.num_hits, ref_raw3.data() + off_n) != 0 ||
          laneq_exl3_swiglu_prerotate_f16_oracle(ref_raw1.data() + off_n, ref_raw3.data() + off_n,
                                                 ex.exl_w1.svh.data(), ex.exl_w3.svh.data(), ex.exl_w2.suh.data(),
                                                 sl.weights, sl.num_hits, ds.inter, clamp_limit, aq, ref_arot.data() + off_n) != 0 ||
          laneq_exl3_k64_raw_gemm_f16_oracle(ex.exl_w2.trellis_k64.data(), ds.hidden, ds.inter, gpu_arot + off_n, sl.num_hits, ref_ysum.data() + off_k) != 0 ||
          laneq_exl3_rotate_out_f32_oracle(ref_ysum.data() + off_k, ex.exl_w2.svh.data(), sl.num_hits, ds.hidden, ref_y.data() + off_k) != 0) {
        std::fprintf(stderr, "EXL3 full-chain CPU oracle failed\n");
        return false;
      }
    }
    if (!check_f16_ulp_parity(("EXL3 x1_rot f16 " + rs).c_str(), reinterpret_cast<const uint16_t*>(sc.x1rot_buf.contents), ref_x1rot.data(), ref_x1rot.size(), 0u)) return false;
    if (!check_f16_ulp_parity(("EXL3 x3_rot f16 " + rs).c_str(), reinterpret_cast<const uint16_t*>(sc.x3rot_buf.contents), ref_x3rot.data(), ref_x3rot.size(), 0u)) return false;
    if (!check_f32_parity(("EXL3 rawW1 " + rs).c_str(), reinterpret_cast<const float*>(sc.raw1_buf.contents), ref_raw1.data(), ref_raw1.size(), true, 0.0)) return false;
    if (!check_f32_parity(("EXL3 rawW3 " + rs).c_str(), reinterpret_cast<const float*>(sc.raw3_buf.contents), ref_raw3.data(), ref_raw3.size(), true, 0.0)) return false;
    if (!check_f16_ulp_parity(("EXL3 SwiGLU+AQ+rot " + rs).c_str(), gpu_arot, ref_arot.data(), ref_arot.size(), 2u)) return false;
    if (!check_f32_parity(("EXL3 rawW2 " + rs).c_str(), reinterpret_cast<const float*>(sc.ysum_buf.contents), ref_ysum.data(), ref_ysum.size(), true, 0.0)) return false;
    if (!check_f32_parity(("EXL3 outW2 " + rs).c_str(), reinterpret_cast<const float*>(sc.y_buf.contents), ref_y.data(), ref_y.size(), true, 0.0)) return false;
  }

  return true;
}

} // namespace

bool verify_all_codecs_gpu_vs_cpu(
    id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib,
    const ExpertDataset& ds, const GpuArena& gpu,
    float clamp_limit, bool apply_act_quant, const std::vector<ProjectionLibrary>& peers) {
  const uint32_t tiers[] = {1u, 2u, 4u, 8u};
  for (uint32_t R : tiers) {
    if (!verify_r_tier(dev, q, lib, ds, gpu, R, clamp_limit, apply_act_quant, peers)) return false;
  }
  return true;
}

} // namespace laneq
