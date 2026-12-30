// Shared C / C++ / Zig LQ3P v1 binary pack ABI for DeepSeek-V4.1 LaneQ-3.0 routed experts.
#ifndef LANEQ_PACK_ABI_H
#define LANEQ_PACK_ABI_H

#include "laneq_abi.h"

#define LQ3P_MAGIC_0 'L'
#define LQ3P_MAGIC_1 'Q'
#define LQ3P_MAGIC_2 '3'
#define LQ3P_MAGIC_3 'P'
#define LQ3P_VERSION 1u
#define LQ26_VERSION 2u
#define LQ3P_SIGN_SEED_DEFAULT 0xD541C201u

#define LQ3P_MAX_W13_SIGN_WORDS 160u
#define LQ3P_MAX_W2_SIGN_WORDS  72u
#define LQ3P_SECTION_ALIGN      64ull
#define LQ3P_HEADER_PAD_OFF     16384ull // 16 KiB page-aligned & 64B-aligned start of payload

// Fixed 1088-byte header (17 x 64 B) at byte 0 of layer_XX.lq3.
// Bytes [1088, w13_packed_off) are zero-filled.
//
// Section layouts:
//   w13_packed: experts * 2 * (n_slabs_w13 * 384) bytes
//     expert e: w1.q_lo [n_slabs_w13 * 256], w1.q_hi_sgn [n_slabs_w13 * 128],
//               w3.q_lo [n_slabs_w13 * 256], w3.q_hi_sgn [n_slabs_w13 * 128]
//   w13_scales: experts * 2 * align64(expert_width * 4) bytes
//     expert e: w1.row_scale [expert_width * 4], pad, w3.row_scale [expert_width * 4], pad
//   w2_packed:  experts * (n_slabs_w2 * 384) bytes
//     expert e: w2.q_lo [n_slabs_w2 * 256], w2.q_hi_sgn [n_slabs_w2 * 128]
//   w2_scales:  experts * align64(hidden * 4) bytes
//     expert e: w2.row_scale [hidden * 4], pad
struct LaneQ3p0PackHeader {
  lq_u8  magic[4];
  lq_u32 version;
  lq_u32 layer_idx;
  lq_u32 experts;
  lq_u32 hidden;
  lq_u32 expert_width;
  lq_u32 use_k_h128;
  lq_u32 sign_seed;
  lq_u64 w13_packed_off;
  lq_u64 w13_packed_size;
  lq_u64 w13_scales_off;
  lq_u64 w13_scales_size;
  lq_u64 w2_packed_off;
  lq_u64 w2_packed_size;
  lq_u64 w2_scales_off;
  lq_u64 w2_scales_size;
  lq_u64 total_file_bytes;
  lq_u64 reserved0;
  lq_u32 w13_sign_bits[LQ3P_MAX_W13_SIGN_WORDS];
  lq_u32 w2_sign_bits[LQ3P_MAX_W2_SIGN_WORDS];
  lq_u32 pad_tail[12];
};

LANEQ_STATIC_ASSERT(sizeof(struct LaneQ3p0PackHeader) == 1088u, "LaneQ3p0PackHeader must be 1088 bytes");

#ifndef __METAL_VERSION__
static inline lq_u64 lq3p_align_up(lq_u64 v, lq_u64 a) {
  return (v + (a - 1ull)) & ~(a - 1ull);
}

static inline int lq3p_compute_layout(
    lq_u32 layer_idx, lq_u32 experts, lq_u32 hidden, lq_u32 expert_width,
    lq_u32 sign_seed, struct LaneQ3p0PackHeader* hdr) {
  if (!hdr || experts == 0u || experts > 1024u || hidden == 0u || expert_width == 0u) return -1;
  if ((hidden & 127u) != 0u || (expert_width & 127u) != 0u) return -2;
  if (hidden / 32u > LQ3P_MAX_W13_SIGN_WORDS || expert_width / 32u > LQ3P_MAX_W2_SIGN_WORDS) return -3;

  const lq_u64 n_slabs_w13 = (lq_u64)(expert_width / 8u) * (lq_u64)(hidden / 128u);
  const lq_u64 n_slabs_w2  = (lq_u64)(hidden / 8u) * (lq_u64)(expert_width / 128u);
  const lq_u64 w13_mat_bytes = n_slabs_w13 * (lq_u64)LANEQ3P0_BYTES_PER_SLAB;
  const lq_u64 w2_mat_bytes  = n_slabs_w2  * (lq_u64)LANEQ3P0_BYTES_PER_SLAB;
  const lq_u64 w13_sc_stride = lq3p_align_up((lq_u64)expert_width * 4ull, LQ3P_SECTION_ALIGN);
  const lq_u64 w2_sc_stride  = lq3p_align_up((lq_u64)hidden * 4ull, LQ3P_SECTION_ALIGN);

  hdr->magic[0] = LQ3P_MAGIC_0;
  hdr->magic[1] = LQ3P_MAGIC_1;
  hdr->magic[2] = LQ3P_MAGIC_2;
  hdr->magic[3] = LQ3P_MAGIC_3;
  hdr->version = LQ3P_VERSION;
  hdr->layer_idx = layer_idx;
  hdr->experts = experts;
  hdr->hidden = hidden;
  hdr->expert_width = expert_width;
  hdr->use_k_h128 = 1u;
  hdr->sign_seed = sign_seed;

  hdr->w13_packed_off  = LQ3P_HEADER_PAD_OFF;
  hdr->w13_packed_size = (lq_u64)experts * 2ull * w13_mat_bytes;
  hdr->w13_scales_off  = lq3p_align_up(hdr->w13_packed_off + hdr->w13_packed_size, 256ull);
  hdr->w13_scales_size = (lq_u64)experts * 2ull * w13_sc_stride;
  hdr->w2_packed_off   = lq3p_align_up(hdr->w13_scales_off + hdr->w13_scales_size, 256ull);
  hdr->w2_packed_size  = (lq_u64)experts * w2_mat_bytes;
  hdr->w2_scales_off   = lq3p_align_up(hdr->w2_packed_off + hdr->w2_packed_size, 256ull);
  hdr->w2_scales_size  = (lq_u64)experts * w2_sc_stride;
  hdr->total_file_bytes = hdr->w2_scales_off + hdr->w2_scales_size;
  hdr->reserved0 = 0ull;
  for (lq_u32 i = 0; i < LQ3P_MAX_W13_SIGN_WORDS; ++i) hdr->w13_sign_bits[i] = 0u;
  for (lq_u32 i = 0; i < LQ3P_MAX_W2_SIGN_WORDS; ++i) hdr->w2_sign_bits[i] = 0u;
  for (lq_u32 i = 0; i < 12u; ++i) hdr->pad_tail[i] = 0u;
  return 0;
}

// LQ26 v2 shares the fixed header, with no signs or row scales. Each dense matrix
// is [qw:256*S][tails:64*S][tags:16*S]. W13 then W2 are followed at w2_scales_off
// by (expert, w1/w3/w2) local CSR records: u32 offsets[N/8+1], then u32 entries[].
// Entries encode [fp16 | row:3 | k:13], strictly increasing row/k per N8 strip.
static inline int lq_layout(int v2, lq_u32 layer, lq_u32 e, lq_u32 h, lq_u32 w,
                            lq_u32 seed, struct LaneQ3p0PackHeader* p) {
  if (lq3p_compute_layout(layer, e, h, w, seed, p) != 0) return -1;
  if (!v2) return 0;
  if (seed != 0) return -1;
  p->magic[2] = '2'; p->magic[3] = '6';
  p->version = LQ26_VERSION;
  p->use_k_h128 = 0;
  const lq_u64 mat = (lq_u64)(h / 128) * (w / 8) * LANEQ2P6_BYTES_PER_SLAB;
  p->w13_packed_size = e * 2 * mat;
  p->w13_scales_off = p->w13_packed_off + p->w13_packed_size;
  p->w13_scales_size = 0;
  p->w2_packed_off = p->w13_scales_off;
  p->w2_packed_size = e * mat;
  p->w2_scales_off = p->w2_packed_off + p->w2_packed_size;
  p->w2_scales_size = (lq_u64)e * (2 * (w / 8 + 1) + h / 8 + 1) * 4;
  p->total_file_bytes = p->w2_scales_off + p->w2_scales_size; // minimum before encoding
  return 0;
}

static inline int lq_set_length(struct LaneQ3p0PackHeader* p, lq_u64 bytes) {
  if (p->version == LQ3P_VERSION) return bytes == p->total_file_bytes ? 0 : -1;
  const lq_u64 cap = (lq_u64)p->experts * 3 * p->hidden * p->expert_width * 4;
  if (bytes < p->total_file_bytes || bytes - p->total_file_bytes > cap || (bytes & 3)) return -1;
  p->w2_scales_size = bytes - p->w2_scales_off;
  p->total_file_bytes = bytes;
  return 0;
}
#endif

#endif // LANEQ_PACK_ABI_H
