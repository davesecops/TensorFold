// Manifest read/verify/merge/atomic-write helpers for LQ3P and LQ26 packs.
#ifndef PACK_DSV41_MANIFEST_H
#define PACK_DSV41_MANIFEST_H

#include "laneq_pack_abi.h"
#include "pack_dsv41_io.h"
#include <stddef.h>
#include <stdint.h>

#define LQ_MAX_LAYERS 64u

typedef struct {
  const char* name;
  const char* ext;
  uint32_t version;
  uint32_t rotate;
} LqFormat;

static inline LqFormat lq_format(int v2) {
  return v2 ? (LqFormat){"LQ26", "lq26", LQ26_VERSION, 0}
            : (LqFormat){"LQ3P", "lq3", LQ3P_VERSION, 1};
}

typedef struct {
  uint32_t layer_idx;
  char     filename[64];
  uint64_t bytes;
  char     sha256[65];
  char     source_sha256[65]; // optional for legacy manifests; always written by current packer
  int      has_source_sha256;
} LqManifestLayer;

typedef struct {
  char     format[16];
  uint32_t abi_version;
  char     source_model[512];
  char     source_config_sha256[65];
  char     source_index_sha256[65];
  uint32_t experts;
  uint32_t hidden;
  uint32_t expert_width;
  uint32_t use_k_h128;
  uint32_t sign_seed;
  char     w13_sign_bits_sha256[65];
  char     w2_sign_bits_sha256[65];
  LqManifestLayer layers[LQ_MAX_LAYERS];
  uint32_t num_layers;
} LqManifest;

typedef struct {
  int      v2;
  char     source_model[512];
  char     source_config_sha256[65];
  char     source_index_sha256[65];
  uint32_t experts;
  uint32_t hidden;
  uint32_t expert_width;
  uint32_t sign_seed;
  char     w13_sign_bits_sha256[65];
  char     w2_sign_bits_sha256[65];
} LqExpectedMeta;

int  lq_compute_expected_meta(
    const char* src_dir, uint32_t experts, uint32_t hidden, uint32_t expert_width,
    uint32_t sign_seed, const uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS],
    const uint32_t w2_signs[LQ3P_MAX_W2_SIGN_WORDS],
    LqExpectedMeta* out, char* err, size_t err_cap);

// Returns 0 on success, 1 if manifest.json does not exist (ENOENT), -1 on parse/I/O error.
int  lq_manifest_read(const char* dst_dir, LqManifest* out, char* err, size_t err_cap);
int  lq_manifest_matches_meta(const LqManifest* m, const LqExpectedMeta* exp, char* err, size_t err_cap);
const LqManifestLayer* lq_manifest_find_layer(const LqManifest* m, uint32_t layer_idx);
int  lq_manifest_has_untouched(const LqManifest* m, const uint32_t* layers, uint32_t num_layers);

// Merges updated layers into base (when preserve_existing != 0) sorted by layer_idx and writes atomically.
int  lq_manifest_write(
    const char* dst_dir, const LqExpectedMeta* meta,
    const LqManifest* existing, int preserve_existing,
    const LqManifestLayer* updated, uint32_t num_updated,
    char* err, size_t err_cap);

int lq_publish(const LqSafeStore* store, const char* dst, const char* stage, const LqManifestLayer* layers,
               const uint8_t* staged, uint32_t count);

// Per-expert independent digests: 6 output slices (w1p,w3p,w1s,w3s,w2p,w2s) + 1 source digest.
typedef struct {
  uint8_t src_dig[32];
  uint8_t out_dig[6][32];
  uint8_t* csr[3];
  size_t sizes[3];
} LqExpertDigests;

int lq26_write(int fd, uint64_t off, const uint8_t* w, const uint8_t* s,
               uint32_t n, uint32_t k, LqExpertDigests* d, int m);
int lq26_finish(int fd, struct LaneQ3p0PackHeader* h, LqExpertDigests* d, int failed);
int lq26_check_csr(int fd, uint64_t* off, const struct LaneQ3p0PackHeader* h,
                   LqSha256* file, const LqExpertDigests* digests);

int  lq_compute_layer_source_sha256(
    const LqSafeStore* store, uint32_t layer_idx, uint32_t experts, uint32_t H, uint32_t W,
    char hex_out[65], char* err, size_t err_cap);
int lq_open_layer(const char* path, const struct LaneQ3p0PackHeader* want, char* err, size_t err_cap);
int  lq_verify_layer_file_strict(
    const char* path, const struct LaneQ3p0PackHeader* want,
    const LqExpertDigests* digests, const char* want_file_sha,
    char sha_hex_out[65], char* err, size_t err_cap);

#endif // PACK_DSV41_MANIFEST_H
