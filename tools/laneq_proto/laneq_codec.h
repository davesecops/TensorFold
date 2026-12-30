// Public C API for LaneQ-2.6 (2.626 bpw) & LaneQ-3.0 (3.000 bpw) codecs,
// baseline MXFP4 / EXL3 2.5 bpw MCG helpers, and bit-exact Metal-order CPU oracles.
#ifndef LANEQ_CODEC_H
#define LANEQ_CODEC_H

#include <stddef.h>
#include <stdint.h>
#include "laneq_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- IEEE-754 half / bfloat16 & TensorFold SwiGLU/E4M3 act_quant helpers ----
double   laneq_fp16_to_f64(uint16_t h);
float    laneq_fp16_to_f32(uint16_t h);
uint16_t laneq_f64_to_fp16(double v);
uint16_t laneq_f32_to_fp16(float v);
float    laneq_bf16_to_f32(uint16_t b);
uint16_t laneq_f32_to_bf16(float v);

void laneq_apply_swiglu_bf16(
    const float* g_buf, const float* u_buf, const float* route_w,
    uint32_t B, uint32_t N, float clamp_limit, uint32_t apply_act_quant,
    uint16_t* act_bf16);

// ---- Native MXFP4 dequantization ----
int64_t laneq_dequant_mxfp4_f64(
    const uint8_t* w_packed, const uint8_t* scales, int64_t N, int64_t K, double* out_f64);

// ---- LaneQ-2.6: 2.626 bpw 32-entry Pair-LUT + 4-bit signed K32 scale + sparse residuals ----
typedef struct {
  uint32_t N;
  uint32_t K;
  uint32_t num_slabs;    // (N / 8) * (K / 128)
  uint32_t num_res;      // total sparse residual entries
  uint32_t* qw;          // num_slabs * 64 uint32 (32 x uint2 per slab)
  uint16_t* tails;       // num_slabs * 32 uint16
  uint8_t*  tags;        // num_slabs * 16 uint8
  uint32_t* res_offsets; // (N / 8) + 1 uint32
  uint32_t* res_entries; // num_res uint32
} LaneQ2p6Packed;

void laneq2p6_free(LaneQ2p6Packed* p);

int laneq2p6_pack_mxfp4(
    const uint8_t* w_packed, const uint8_t* scales,
    uint32_t N, uint32_t K, int nthreads, LaneQ2p6Packed* out);

int laneq2p6_unpack_f64(const LaneQ2p6Packed* p, double* out_nk);
int laneq2p6_unpack_f32(const LaneQ2p6Packed* p, float* out_nk);

size_t laneq2p6_packed_bytes(const LaneQ2p6Packed* p);
double laneq2p6_effective_bpw(const LaneQ2p6Packed* p);

int laneq2p6_gemm_bf16_oracle(
    const LaneQ2p6Packed* w, const uint16_t* x_bf16, uint32_t B, float* y_f32);

int laneq2p6_w13_swiglu_oracle(
    const LaneQ2p6Packed* w1, const LaneQ2p6Packed* w3,
    const uint16_t* x_bf16, const float* route_w, uint32_t B,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16);

// ---- LaneQ-3.0: 3.000 bpw antipodal 64-centroid 2D Pair-LUT + optional K-only global H128 ----
typedef struct {
  uint32_t N;
  uint32_t K;
  uint32_t num_slabs;
  uint32_t use_k_h128;   // 1 = K-only global-shared +/-1 signs + FWHT-128, 0 = native coords
  uint32_t sign_seed;    // deterministic Rademacher sign seed (shared model-wide per K)
  uint32_t* q_lo;        // num_slabs * 64 uint32 (32 x uint2 per slab)
  uint32_t* q_hi_sgn;    // num_slabs * 32 uint32 (lo16 = idx[64..79], hi16 = 16 sign bits)
  float*    row_scale;   // N floats
} LaneQ3p0Packed;

void laneq3p0_free(LaneQ3p0Packed* p);

void laneq3p0_get_table_u32(uint32_t out[32]);

void laneq3p0_gen_global_signs(uint32_t K, uint32_t seed, uint32_t* sign_bits_out);

int laneq3p0_rotate_x_bf16_oracle(
    const uint16_t* x_bf16, const uint32_t* sign_bits, uint32_t B, uint32_t K, uint16_t* x_rot_bf16);

int laneq3p0_pack_mxfp4(
    const uint8_t* w_packed, const uint8_t* scales,
    uint32_t N, uint32_t K, uint32_t use_k_h128, uint32_t sign_seed,
    int nthreads, LaneQ3p0Packed* out);

int laneq3p0_unpack_f64(const LaneQ3p0Packed* p, double* out_nk);

size_t laneq3p0_packed_bytes(const LaneQ3p0Packed* p);
double laneq3p0_effective_bpw(const LaneQ3p0Packed* p);

int laneq3p0_gemm_bf16_oracle(
    const LaneQ3p0Packed* w, const uint16_t* x_bf16, uint32_t B, float* y_f32);

int laneq3p0_w13_swiglu_oracle(
    const LaneQ3p0Packed* w1, const LaneQ3p0Packed* w3,
    const uint16_t* x_bf16, const float* route_w, uint32_t B,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16);

// ---- EXL3 2.5 bpw MCG CPU dequantizer + K64-interleaved repacker ----
int laneq_exl3_repack_to_k64(
    const uint16_t* trellis_kn, uint32_t K, uint32_t N, uint32_t* trellis_k64_out);

int laneq_exl3_dequant_f64(
    const uint16_t* trellis_kn, const uint16_t* suh, const uint16_t* svh,
    uint32_t K, uint32_t N, double* out_nk, int nthreads);

// ---- Baseline MXFP4 & EXL3 Metal-order BF16 GEMV & SwiGLU oracles ----
int laneq_mxfp4_gemm_bf16_oracle(
    const uint8_t* w_packed, const uint8_t* scales, uint32_t N, uint32_t K,
    const uint16_t* x_bf16, uint32_t B, float* y_f32);

int laneq_mxfp4_w13_swiglu_oracle(
    const uint8_t* w1_packed, const uint8_t* s1,
    const uint8_t* w3_packed, const uint8_t* s3,
    uint32_t N, uint32_t K, const uint16_t* x_bf16, const float* route_w,
    uint32_t B, float clamp_limit, uint32_t apply_act_quant, uint16_t* act_bf16);

// ---- EXL3 Apple9 half-precision 4-stage & end-to-end CPU oracles ----
int laneq_exl3_rotate_in_f16_oracle(
    const uint16_t* x_bf16, const uint16_t* suh, uint32_t B, uint32_t K, uint16_t* x_rot_f16);

int laneq_exl3_k64_raw_gemm_f16_oracle(
    const uint32_t* trellis_k64, uint32_t N, uint32_t K,
    const uint16_t* x_rot_f16, uint32_t B, float* sums_f32);

int laneq_exl3_swiglu_prerotate_f16_oracle(
    const float* w1_sums, const float* w3_sums,
    const uint16_t* w1_svh, const uint16_t* w3_svh, const uint16_t* w2_suh,
    const float* route_w, uint32_t B, uint32_t N,
    float clamp_limit, uint32_t apply_act_quant, uint16_t* act_rot_f16);

int laneq_exl3_rotate_out_f32_oracle(
    const float* sums, const uint16_t* svh, uint32_t B, uint32_t N, float* y_f32);

int laneq_exl3_k64_gemm_bf16_oracle(
    const uint32_t* trellis_k64, const uint16_t* suh, const uint16_t* svh,
    uint32_t N, uint32_t K, const uint16_t* x_bf16, uint32_t B, float* y_f32);

#ifdef __cplusplus
}
#endif

#endif // LANEQ_CODEC_H
