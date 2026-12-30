// Shared C / C++ / Metal ABI for ADR-0004 LaneQ-2.6 and LaneQ-3.0 codecs.
#ifndef LANEQ_ABI_H
#define LANEQ_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint32_t lq_u32;
typedef uint64_t lq_u64;
typedef uint16_t lq_u16;
typedef uint8_t  lq_u8;
#define LANEQ_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#include <stddef.h>
#include <stdint.h>
typedef uint32_t lq_u32;
typedef uint64_t lq_u64;
typedef uint16_t lq_u16;
typedef uint8_t  lq_u8;
#ifdef __cplusplus
#define LANEQ_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define LANEQ_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
#endif

// N8 x K128 slab geometry (1,024 weights per slab, 1 SIMD group = 32 lanes).
#define LANEQ_SLAB_N 8u
#define LANEQ_SLAB_K 128u

// LaneQ-2.6 slab payload: 32 x uint2 qw (256 B) + 32 x ushort tails (64 B) + 16 x uchar tags (16 B) = 336 B.
#define LANEQ2P6_QW_U32_PER_SLAB    64u
#define LANEQ2P6_TAILS_U16_PER_SLAB 32u
#define LANEQ2P6_TAGS_U8_PER_SLAB   16u
#define LANEQ2P6_BYTES_PER_SLAB     336u

// LaneQ-3.0 slab payload: 32 x uint2 q_lo (256 B) + 32 x uint q_hi_sgn (128 B) = 384 B (3 x 128 B cache lines).
#define LANEQ3P0_QLO_U32_PER_SLAB    64u
#define LANEQ3P0_QHISGN_U32_PER_SLAB 32u
#define LANEQ3P0_BYTES_PER_SLAB      384u

// DeepSeek-V4.1 routed expert dimensions and Row 03 constants (matches experts.zig).
#define LANEQ_DSV41_HIDDEN       5120u
#define LANEQ_DSV41_INTER        2304u
#define LANEQ_DSV41_TOPK         6u
#define LANEQ_DSV41_SWIGLU_LIMIT 10.0f

struct LaneQSlot {
  lq_u32 expert_idx;
  lq_u32 num_hits;
  lq_u32 out_base;
  lq_u32 pad0;
  lq_u32 token_ids[8];
  float  weights[8];
};

struct LaneQDispatchArgs {
  lq_u32 N;
  lq_u32 K;
  lq_u32 num_slots;
  lq_u32 apply_swiglu;
  float  clamp_limit;
  lq_u32 apply_act_quant;
  lq_u32 pad1;
  lq_u32 pad2;
};

struct LaneQKH128Args {
  lq_u32 rows;
  lq_u32 K;
  lq_u32 pad0;
  lq_u32 pad1;
};

LANEQ_STATIC_ASSERT(sizeof(struct LaneQSlot) == 80u, "LaneQSlot ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct LaneQDispatchArgs) == 32u, "LaneQDispatchArgs ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct LaneQKH128Args) == 16u, "LaneQKH128Args ABI size mismatch");

#ifdef __METAL_VERSION__
struct LaneQ2p6Matrix {
  const device uint2*  qw;
  const device ushort* tails;
  const device uchar*  tags;
  const device uint*   res_offsets;
  const device uint*   res_entries;
  ulong                pad0;
};

struct LaneQ2p6Expert {
  LaneQ2p6Matrix w1;
  LaneQ2p6Matrix w3;
  LaneQ2p6Matrix w2;
};

struct LaneQ3p0Matrix {
  const device uint2* q_lo;
  const device uint*  q_hi_sgn;
  const device float* row_scale;
  ulong               pad0;
};

struct LaneQ3p0Expert {
  LaneQ3p0Matrix w1;
  LaneQ3p0Matrix w3;
  LaneQ3p0Matrix w2;
};

struct BaselineExl3Matrix {
  const device uint4*  trellis_k64;
  const device ushort* suh;
  const device ushort* svh;
  ulong                pad0;
};

struct BaselineExl3Expert {
  BaselineExl3Matrix w1;
  BaselineExl3Matrix w3;
  BaselineExl3Matrix w2;
};

struct BaselineMxfp4Matrix {
  const device uchar* weight;
  const device uchar* scale;
};

struct BaselineMxfp4Expert {
  BaselineMxfp4Matrix w1;
  BaselineMxfp4Matrix w3;
  BaselineMxfp4Matrix w2;
};

LANEQ_STATIC_ASSERT(sizeof(LaneQ2p6Matrix) == 48u, "LaneQ2p6Matrix ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(LaneQ2p6Expert) == 144u, "LaneQ2p6Expert ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(LaneQ3p0Matrix) == 32u, "LaneQ3p0Matrix ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(LaneQ3p0Expert) == 96u, "LaneQ3p0Expert ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(BaselineExl3Matrix) == 32u, "BaselineExl3Matrix ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(BaselineExl3Expert) == 96u, "BaselineExl3Expert ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(BaselineMxfp4Matrix) == 16u, "BaselineMxfp4Matrix ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(BaselineMxfp4Expert) == 48u, "BaselineMxfp4Expert ABI size mismatch");
#else
struct LaneQ2p6MatrixDesc {
  lq_u64 qw_addr;
  lq_u64 tails_addr;
  lq_u64 tags_addr;
  lq_u64 res_offsets_addr;
  lq_u64 res_entries_addr;
  lq_u64 pad0;
};

struct LaneQ2p6ExpertDesc {
  struct LaneQ2p6MatrixDesc w1;
  struct LaneQ2p6MatrixDesc w3;
  struct LaneQ2p6MatrixDesc w2;
};

struct LaneQ3p0MatrixDesc {
  lq_u64 q_lo_addr;
  lq_u64 q_hi_sgn_addr;
  lq_u64 row_scale_addr;
  lq_u64 pad0;
};

struct LaneQ3p0ExpertDesc {
  struct LaneQ3p0MatrixDesc w1;
  struct LaneQ3p0MatrixDesc w3;
  struct LaneQ3p0MatrixDesc w2;
};

struct BaselineExl3MatrixDesc {
  lq_u64 trellis_k64_addr;
  lq_u64 suh_addr;
  lq_u64 svh_addr;
  lq_u64 pad0;
};

struct BaselineExl3ExpertDesc {
  struct BaselineExl3MatrixDesc w1;
  struct BaselineExl3MatrixDesc w3;
  struct BaselineExl3MatrixDesc w2;
};

struct BaselineMxfp4MatrixDesc {
  lq_u64 weight_addr;
  lq_u64 scale_addr;
};

struct BaselineMxfp4ExpertDesc {
  struct BaselineMxfp4MatrixDesc w1;
  struct BaselineMxfp4MatrixDesc w3;
  struct BaselineMxfp4MatrixDesc w2;
};

LANEQ_STATIC_ASSERT(sizeof(struct LaneQ2p6MatrixDesc) == 48u, "LaneQ2p6MatrixDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct LaneQ2p6ExpertDesc) == 144u, "LaneQ2p6ExpertDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct LaneQ3p0MatrixDesc) == 32u, "LaneQ3p0MatrixDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct LaneQ3p0ExpertDesc) == 96u, "LaneQ3p0ExpertDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct BaselineExl3MatrixDesc) == 32u, "BaselineExl3MatrixDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct BaselineExl3ExpertDesc) == 96u, "BaselineExl3ExpertDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct BaselineMxfp4MatrixDesc) == 16u, "BaselineMxfp4MatrixDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(sizeof(struct BaselineMxfp4ExpertDesc) == 48u, "BaselineMxfp4ExpertDesc ABI size mismatch");
LANEQ_STATIC_ASSERT(offsetof(struct LaneQSlot, token_ids) == 16u, "LaneQSlot token_ids offset");
LANEQ_STATIC_ASSERT(offsetof(struct LaneQSlot, weights) == 48u, "LaneQSlot weights offset");

// Shared 5-bit lane index unpacker for C/C++ packers, unpackers, and oracles.
static inline lq_u32 laneq_get5_u32(lq_u32 w0, lq_u32 w1, lq_u32 z, lq_u32 j) {
  lq_u32 bit = j * 5u;
  if (bit < 28u) return (w0 >> bit) & 31u;
  if (bit < 32u) return ((w0 >> bit) | (w1 << (32u - bit))) & 31u;
  if (bit < 60u) return (w1 >> (bit - 32u)) & 31u;
  if (bit < 64u) return ((w1 >> (bit - 32u)) | (z << (64u - bit))) & 31u;
  return (z >> (bit - 64u)) & 31u;
}
#endif

// Single source of truth for LaneQ-2.6 and LaneQ-3.0 codebooks and scale coefficients.
#define LANEQ2P6_LUT32_INIT \
  { \
    0xbd8c42eeu, 0x4224b0b4u, 0xc2fa371bu, 0x37c440b9u, \
    0xabefc620u, 0x345bbd12u, 0xc665c27eu, 0x42b8c627u, \
    0x4666c081u, 0x3bde43e0u, 0x44003f7du, 0xc2e2bdb5u, \
    0xc6664281u, 0xc293433cu, 0x382c3746u, 0xc09d466au, \
    0x3fbbbf83u, 0xbcfd3e64u, 0x37a9c2eeu, 0x4294c293u, \
    0xc1e1c66au, 0x3d09c81du, 0xbde8bde9u, 0xc3304058u, \
    0xbe6d337bu, 0x4096400au, 0x3bc14673u, 0xbdebc2eeu, \
    0x46703d83u, 0xc2eec2efu, 0xc65f993eu, 0x440044c7u  \
  }

#define LANEQ2P6_COEFF16_INIT \
  { \
     1.0f / 128.0f,  0.5f / 128.0f,  0.25f / 128.0f, 0.125f / 128.0f, \
     2.0f / 128.0f,  4.0f / 128.0f,  8.0f  / 128.0f, 16.0f  / 128.0f, \
    32.0f / 128.0f, -1.0f / 128.0f, -0.5f  / 128.0f, -2.0f  / 128.0f, \
    -4.0f / 128.0f, -8.0f / 128.0f, -16.0f / 128.0f, -32.0f / 128.0f  \
  }

#define LANEQ3P0_LUT32_INIT \
  { \
    0x32c52d17u, 0xaf153689u, 0xb81f32a8u, 0x35a33804u, \
    0x3a1a3220u, 0xb8593981u, 0xadee3affu, 0xbb913558u, \
    0x35cb3bc9u, 0x3a6739e9u, 0x3cd237d0u, 0xb7e63cf7u, \
    0x3d5d2628u, 0xbc063b67u, 0x2d483dabu, 0x39f83d47u, \
    0xbdbd3838u, 0x3d693c32u, 0xbc2c3e41u, 0x3f513864u, \
    0xb5853f83u, 0xbfd53235u, 0x37a13faeu, 0xbea73c4du, \
    0x3d153ed0u, 0x40503da4u, 0xbbec40dcu, 0xc10b3aadu, \
    0x2d4c4150u, 0xbfa33f66u, 0x4157363du, 0x3d124104u  \
  }

static inline void laneq2p6_get_table_u32(lq_u32 out[32]) {
  const lq_u32 t[32] = LANEQ2P6_LUT32_INIT;
  for (lq_u32 i = 0; i < 32u; ++i) out[i] = t[i];
}

static inline void laneq2p6_get_coeff_f32(float out[16]) {
  const float c[16] = LANEQ2P6_COEFF16_INIT;
  for (lq_u32 i = 0; i < 16u; ++i) out[i] = c[i];
}

static inline void laneq3p0_get_table_u32_inline(lq_u32 out[32]) {
  const lq_u32 t[32] = LANEQ3P0_LUT32_INIT;
  for (lq_u32 i = 0; i < 32u; ++i) out[i] = t[i];
}

#endif // LANEQ_ABI_H
