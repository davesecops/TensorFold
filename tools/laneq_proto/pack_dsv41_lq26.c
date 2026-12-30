// LQ26 v2 matrix writer and independent streaming CSR readback.
#include "pack_dsv41_manifest.h"
#include "laneq_codec.h"
#include <stdlib.h>
#include <string.h>

int lq26_write(int fd, uint64_t off, const uint8_t* w, const uint8_t* s,
               uint32_t n, uint32_t k, LqExpertDigests* d, int m) {
  LaneQ2p6Packed p;
  if (laneq2p6_pack_mxfp4(w, s, n, k, 1, &p) != 0) return -1;
  const void* parts[] = {p.qw, p.tails, p.tags};
  const size_t sizes[] = {256u * p.num_slabs, 64u * p.num_slabs, 16u * p.num_slabs};
  LqSha256 sha;
  lq_sha256_init(&sha);
  for (unsigned i = 0; i < 3; ++i) {
    lq_sha256_update(&sha, parts[i], sizes[i]);
    if (lq_pwrite_all(fd, parts[i], sizes[i], off)) {
      laneq2p6_free(&p);
      return -1;
    }
    off += sizes[i];
  }
  lq_sha256_final(&sha, d->out_dig[m == 2 ? 4 : m]);

  // Retain only the sparse records until workers join. Canonical order is
  // independent of the packing thread count and completion order.
  size_t offsets = (n / 8 + 1) * 4;
  size_t entries = (size_t)p.num_res * 4;
  d->sizes[m] = offsets + entries;
  d->csr[m] = malloc(d->sizes[m]);
  if (!d->csr[m]) { laneq2p6_free(&p); return -1; }
  memcpy(d->csr[m], p.res_offsets, offsets);
  if (entries) memcpy(d->csr[m] + offsets, p.res_entries, entries);
  lq_sha256_init(&sha);
  lq_sha256_update(&sha, d->csr[m], d->sizes[m]);
  lq_sha256_final(&sha, d->out_dig[m == 2 ? 5 : m + 2]);
  laneq2p6_free(&p);
  return 0;
}

int lq26_finish(int fd, struct LaneQ3p0PackHeader* h, LqExpertDigests* d, int failed) {
  uint64_t off = h->w2_scales_off;
  for (uint32_t e = 0; e < h->experts; ++e) {
    for (int m = 0; m < 3; ++m) {
      if (!failed && lq_pwrite_all(fd, d[e].csr[m], d[e].sizes[m], off)) failed = 1;
      off += d[e].sizes[m];
      free(d[e].csr[m]);
      d[e].csr[m] = NULL;
    }
  }
  return failed || lq_set_length(h, off) || lq_pwrite_all(fd, h, sizeof(*h), 0);
}

int lq26_check_csr(int fd, uint64_t* off, const struct LaneQ3p0PackHeader* h,
                   LqSha256* file, const LqExpertDigests* digests) {
  uint32_t offsets[641], entries[4096];
  for (uint32_t e = 0; e < h->experts; ++e) {
    for (int m = 0; m < 3; ++m) {
      const uint32_t n = m == 2 ? h->hidden : h->expert_width;
      const uint32_t k = m == 2 ? h->expert_width : h->hidden;
      const size_t len = (n / 8 + 1) * 4;
      if (len > sizeof(offsets) || lq_pread_all(fd, offsets, len, *off) || offsets[0]) return -1;
      *off += len;
      LqSha256 sha;
      lq_sha256_init(&sha);
      lq_sha256_update(&sha, offsets, len);
      lq_sha256_update(file, offsets, len);
      for (uint32_t i = 0; i < n / 8; ++i)
        if (offsets[i+1] < offsets[i] || offsets[i+1] - offsets[i] > k * 8) return -1;
      uint32_t strip = 0, prev = 0;
      for (uint32_t i = 0; i < offsets[n / 8];) {
        uint32_t count = offsets[n / 8] - i;
        if (count > 4096) count = 4096;
        if (lq_pread_all(fd, entries, count * 4, *off)) return -1;
        *off += count * 4;
        lq_sha256_update(&sha, entries, count * 4);
        lq_sha256_update(file, entries, count * 4);
        for (uint32_t j = 0; j < count; ++j, ++i) {
          while (offsets[strip + 1] <= i) ++strip;
          uint32_t key = entries[j] & 0xffff;
          if ((key & 8191) >= k || (entries[j] & 0x7c000000) == 0x7c000000 ||
              (i > offsets[strip] && key <= prev)) return -1;
          prev = key;
        }
      }
      uint8_t got[32];
      lq_sha256_final(&sha, got);
      if (digests && memcmp(got, digests[e].out_dig[m == 2 ? 5 : m + 2], 32)) return -3;
    }
  }
  return 0;
}
