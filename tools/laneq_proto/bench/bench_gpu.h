// Shared ObjC++ GPU harness declarations for laneq_bench.mm and bench_verify.mm.
#ifndef LANEQ_BENCH_GPU_H
#define LANEQ_BENCH_GPU_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "bench_cli.h"
#include "bench_loader.h"

namespace laneq {

struct GpuArena {
  NSMutableArray<id<MTLBuffer>>* res_lq26 = nil;
  NSMutableArray<id<MTLBuffer>>* res_lq30 = nil;
  NSMutableArray<id<MTLBuffer>>* res_exl3 = nil;
  NSMutableArray<id<MTLBuffer>>* res_mx   = nil;
  id<MTLBuffer> lq26_descs     = nil;
  id<MTLBuffer> lq30_descs     = nil;
  id<MTLBuffer> exl3_descs     = nil;
  id<MTLBuffer> mx_descs       = nil;
  id<MTLBuffer> lq30_signs_w13 = nil;
  id<MTLBuffer> lq30_signs_w2  = nil;
};

struct ProjectionLibrary {
  id<MTLLibrary> lib = nil;
  std::string path;
  bool legacy = false;
};

struct CodecPipelines {
  id<MTLComputePipelineState> p1    = nil;
  id<MTLComputePipelineState> p2    = nil;
  id<MTLComputePipelineState> p3    = nil;
  id<MTLComputePipelineState> ph    = nil;
  id<MTLComputePipelineState> pro13 = nil;
  id<MTLComputePipelineState> pro2  = nil;
  std::string kernels;
  uint32_t threads13 = 128;
  uint32_t threads2 = 128;
};

struct CodecScratch {
  id<MTLBuffer> x_buf     = nil;
  id<MTLBuffer> xrot_buf  = nil;
  id<MTLBuffer> x1rot_buf = nil;
  id<MTLBuffer> x3rot_buf = nil;
  id<MTLBuffer> sl_buf    = nil;
  id<MTLBuffer> act_buf   = nil;
  id<MTLBuffer> arot_buf  = nil;
  id<MTLBuffer> raw1_buf  = nil;
  id<MTLBuffer> raw3_buf  = nil;
  id<MTLBuffer> ysum_buf  = nil;
  id<MTLBuffer> y_buf     = nil;
};

id<MTLBuffer> make_gpu_buf(
    id<MTLDevice> dev, const void* src, size_t bytes, NSMutableArray<id<MTLBuffer>>* keep);

id<MTLComputePipelineState> load_gpu_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name);

void bind_gpu_residency(id<MTLComputeCommandEncoder> enc, NSArray<id<MTLBuffer>>* bufs);

bool commit_and_check(id<MTLCommandBuffer> cb, const char* label, double* out_gpu_us);

bool upload_gpu_dataset(id<MTLDevice> dev, const ExpertDataset& ds, GpuArena& out);

bool load_codec_pipelines(
    id<MTLDevice> dev, id<MTLLibrary> lib, CodecKind codec, uint32_t R, CodecPipelines& out, bool legacy = false);

bool alloc_codec_scratch(
    id<MTLDevice> dev, uint32_t batch_tokens, uint32_t tot_rows, uint32_t nslots,
    uint32_t hidden, uint32_t inter, CodecScratch& out);

// Single shared full-chain dispatch helper called identically by BOTH verification and timing.
void encode_codec_pipeline(
    id<MTLComputeCommandEncoder> enc, const CodecPipelines& pso,
    const GpuArena& gpu, const CodecScratch& sc,
    CodecKind codec, uint32_t R, uint32_t batch_tokens, uint32_t tot_rows,
    uint32_t nslots, uint32_t hidden, uint32_t inter,
    float clamp_limit, bool apply_act_quant);

// Full-chain GPU vs CPU oracle check across r=1, r=2, r=4, r=8, multi-slot, non-zero expert_idx/out_base,
// partial nhits, clamp 10.0, block-32 E4M3 act_quant, and ALL intermediate + final outputs of all 4 codecs.
bool verify_all_codecs_gpu_vs_cpu(
    id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib,
    const ExpertDataset& ds, const GpuArena& gpu,
    float clamp_limit, bool apply_act_quant, const std::vector<ProjectionLibrary>& peers);

} // namespace laneq

#endif // LANEQ_BENCH_GPU_H
