// Pure C11 FIPS 180-4 SHA-256, macOS F_NOCACHE I/O, directory fsync seam, and JSON scanner.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "pack_dsv41_io.h"
#include "pack_dsv41_manifest.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__) && !defined(F_NOCACHE)
#error "F_NOCACHE must be defined on macOS (define _DARWIN_C_SOURCE before system headers)"
#endif

static const uint32_t kSha256K[64] = {
  0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
  0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
  0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
  0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
  0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
  0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
  0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
  0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(LqSha256* ctx, const uint8_t block[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = ((uint32_t)block[4 * i] << 24) | ((uint32_t)block[4 * i + 1] << 16) |
           ((uint32_t)block[4 * i + 2] << 8) | (uint32_t)block[4 * i + 3];
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
  uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
    uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
  ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

void lq_sha256_init(LqSha256* ctx) {
  ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
  ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
  ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
  ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
  ctx->bitlen = 0ull;
  ctx->buf_len = 0u;
}

void lq_sha256_update(LqSha256* ctx, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  if (ctx->buf_len > 0u) {
    size_t take = 64u - ctx->buf_len;
    if (take > len) take = len;
    memcpy(ctx->buf + ctx->buf_len, p, take);
    ctx->buf_len += take;
    p += take;
    len -= take;
    if (ctx->buf_len == 64u) {
      sha256_transform(ctx, ctx->buf);
      ctx->bitlen += 512ull;
      ctx->buf_len = 0u;
    }
  }
  while (len >= 64u) {
    sha256_transform(ctx, p);
    ctx->bitlen += 512ull;
    p += 64u;
    len -= 64u;
  }
  if (len > 0u) {
    memcpy(ctx->buf, p, len);
    ctx->buf_len = len;
  }
}

void lq_sha256_final(LqSha256* ctx, uint8_t digest[32]) {
  ctx->bitlen += (uint64_t)ctx->buf_len * 8ull;
  ctx->buf[ctx->buf_len++] = 0x80u;
  if (ctx->buf_len > 56u) {
    memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
    sha256_transform(ctx, ctx->buf);
    ctx->buf_len = 0u;
  }
  memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
  for (int i = 0; i < 8; ++i) ctx->buf[56 + i] = (uint8_t)(ctx->bitlen >> (56 - 8 * i));
  sha256_transform(ctx, ctx->buf);
  for (int i = 0; i < 8; ++i) {
    digest[4 * i + 0] = (uint8_t)(ctx->state[i] >> 24);
    digest[4 * i + 1] = (uint8_t)(ctx->state[i] >> 16);
    digest[4 * i + 2] = (uint8_t)(ctx->state[i] >> 8);
    digest[4 * i + 3] = (uint8_t)(ctx->state[i]);
  }
}

void lq_sha256_hex(const uint8_t digest[32], char hex_out[65]) {
  static const char kHex[] = "0123456789abcdef";
  for (int i = 0; i < 32; ++i) {
    hex_out[2 * i + 0] = kHex[digest[i] >> 4];
    hex_out[2 * i + 1] = kHex[digest[i] & 0x0Fu];
  }
  hex_out[64] = '\0';
}

int lq_set_nocache(int fd) {
#if defined(__APPLE__)
  if (fcntl(fd, F_NOCACHE, 1) != 0) {
    int e = errno;
    fprintf(stderr, "WARN: fcntl(F_NOCACHE) failed on fd=%d: %s\n", fd, strerror(e));
    errno = e;
    return -1;
  }
  return 0;
#else
  (void)fd;
  return 0;
#endif
}

int lq_pread_all(int fd, void* buf, size_t len, uint64_t off) {
  uint8_t* p = (uint8_t*)buf;
  size_t done = 0u;
  while (done < len) {
    ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -2;
    done += (size_t)n;
  }
  return 0;
}

int lq_pwrite_all(int fd, const void* buf, size_t len, uint64_t off) {
  const uint8_t* p = (const uint8_t*)buf;
  size_t done = 0u;
  while (done < len) {
    ssize_t n = pwrite(fd, p + done, len - done, (off_t)(off + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -2;
    done += (size_t)n;
  }
  return 0;
}

static int default_dir_sync(const char* dir) {
  int dfd = open(dir, O_RDONLY);
  if (dfd < 0) return -1;
  int rc = fsync(dfd);
  int saved = errno;
  if (close(dfd) != 0 && rc == 0) {
    rc = -1;
    saved = errno;
  }
  if (rc != 0) errno = saved;
  return rc;
}

static LqDirSyncFn g_dir_sync_fn = default_dir_sync;

void lq_set_dir_sync_fn(LqDirSyncFn fn) {
  g_dir_sync_fn = fn ? fn : default_dir_sync;
}

int lq_fsync_dir(const char* dir) {
  return g_dir_sync_fn(dir);
}

int lq_sha256_file(const char* path, uint64_t* size_out, char hex_out[65]) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  (void)lq_set_nocache(fd);
  struct stat sb;
  if (fstat(fd, &sb) != 0) { close(fd); return -1; }
  uint64_t fsz = (uint64_t)sb.st_size;
  if (size_out) *size_out = fsz;

  const size_t chunk = 4u * 1024u * 1024u;
  uint8_t* buf = (uint8_t*)malloc(chunk);
  if (!buf) { close(fd); return -2; }

  LqSha256 sha;
  lq_sha256_init(&sha);
  uint64_t off = 0ull;
  while (off < fsz) {
    size_t ask = (fsz - off > chunk) ? chunk : (size_t)(fsz - off);
    if (lq_pread_all(fd, buf, ask, off) != 0) {
      free(buf);
      close(fd);
      return -3;
    }
    lq_sha256_update(&sha, buf, ask);
    off += ask;
  }
  free(buf);
  close(fd);
  uint8_t dig[32];
  lq_sha256_final(&sha, dig);
  lq_sha256_hex(dig, hex_out);
  return 0;
}

void lq_j_ws(LqJScan* j) {
  while (j->p < j->n) {
    char c = j->s[j->p];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') j->p++;
    else break;
  }
}

int lq_j_str(LqJScan* j, char* out, size_t cap) {
  lq_j_ws(j);
  if (j->p >= j->n || j->s[j->p] != '"') return -1;
  j->p++;
  size_t len = 0u;
  while (j->p < j->n) {
    char c = j->s[j->p++];
    if ((unsigned char)c < 0x20u) return -1;
    if (c == '"') {
      if (out && cap > 0u) out[len < cap ? len : cap - 1u] = '\0';
      return (out && len >= cap) ? -2 : 0;
    }
    if (c == '\\') {
      if (j->p >= j->n) return -1;
      char e = j->s[j->p++];
      if (e == '"' || e == '\\' || e == '/') c = e;
      else if (e == 'n') c = '\n';
      else if (e == 'r') c = '\r';
      else if (e == 't') c = '\t';
      else if (e == 'b') c = '\b';
      else if (e == 'f') c = '\f';
      else return -1;
    }
    if (out && len + 1u < cap) out[len] = c;
    len++;
  }
  return -1;
}

int lq_j_u64(LqJScan* j, uint64_t* out) {
  lq_j_ws(j);
  if (j->p >= j->n || j->s[j->p] < '0' || j->s[j->p] > '9') return -1;
  if (j->s[j->p] == '0' && j->p + 1 < j->n && j->s[j->p + 1] >= '0' && j->s[j->p + 1] <= '9') return -1;
  uint64_t v = 0ull;
  while (j->p < j->n && j->s[j->p] >= '0' && j->s[j->p] <= '9') {
    uint64_t d = (uint64_t)(j->s[j->p++] - '0');
    if (v > (UINT64_MAX - d) / 10ull) return -1;
    v = v * 10ull + d;
  }
  *out = v;
  return 0;
}

int lq_j_skip(LqJScan* j, int depth) {
  if (depth > 32) return -1;
  lq_j_ws(j);
  if (j->p >= j->n) return -1;
  char c = j->s[j->p];
  if (c == '"') return lq_j_str(j, NULL, 0u);
  if (c == '{') {
    j->p++;
    lq_j_ws(j);
    if (j->p < j->n && j->s[j->p] == '}') { j->p++; return 0; }
    for (;;) {
      if (lq_j_str(j, NULL, 0u) != 0) return -1;
      lq_j_ws(j);
      if (j->p >= j->n || j->s[j->p++] != ':') return -1;
      if (lq_j_skip(j, depth + 1) != 0) return -1;
      lq_j_ws(j);
      if (j->p >= j->n) return -1;
      if (j->s[j->p] == '}') { j->p++; return 0; }
      if (j->s[j->p++] != ',') return -1;
    }
  }
  if (c == '[') {
    j->p++;
    lq_j_ws(j);
    if (j->p < j->n && j->s[j->p] == ']') { j->p++; return 0; }
    for (;;) {
      if (lq_j_skip(j, depth + 1) != 0) return -1;
      lq_j_ws(j);
      if (j->p >= j->n) return -1;
      if (j->s[j->p] == ']') { j->p++; return 0; }
      if (j->s[j->p++] != ',') return -1;
    }
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    if (c == '-') j->p++;
    while (j->p < j->n) {
      char ch = j->s[j->p];
      if ((ch >= '0' && ch <= '9') || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') j->p++;
      else break;
    }
    return 0;
  }
  if (j->p + 4u <= j->n && memcmp(j->s + j->p, "true", 4) == 0) { j->p += 4u; return 0; }
  if (j->p + 5u <= j->n && memcmp(j->s + j->p, "false", 5) == 0) { j->p += 5u; return 0; }
  if (j->p + 4u <= j->n && memcmp(j->s + j->p, "null", 4) == 0) { j->p += 4u; return 0; }
  return -1;
}

int lq_compute_layer_source_sha256(
    const LqSafeStore* store, uint32_t layer_idx, uint32_t experts, uint32_t H, uint32_t W,
    char hex_out[65], char* err, size_t err_cap) {
  const size_t max_w = ((size_t)W * (H / 2u) > (size_t)H * (W / 2u)) ? (size_t)W * (H / 2u) : (size_t)H * (W / 2u);
  const size_t max_s = ((size_t)W * (H / 32u) > (size_t)H * (W / 32u)) ? (size_t)W * (H / 32u) : (size_t)H * (W / 32u);
  uint8_t* wbuf = (uint8_t*)malloc(max_w);
  uint8_t* sbuf = (uint8_t*)malloc(max_s);
  if (!wbuf || !sbuf) { free(wbuf); free(sbuf); snprintf(err, err_cap, "OOM hashing source"); return -1; }

  LqSha256 layer_sh;
  lq_sha256_init(&layer_sh);
  const char* names[3] = { "w1", "w3", "w2" };
  const uint32_t Ns[3] = { W, W, H };
  const uint32_t Ks[3] = { H, H, W };
  char pfx[128];
  for (uint32_t e = 0; e < experts; ++e) {
    LqSha256 exp_sh;
    lq_sha256_init(&exp_sh);
    for (int m = 0; m < 3; ++m) {
      snprintf(pfx, sizeof(pfx), "layers.%u.ffn.experts.%u.%s", layer_idx, e, names[m]);
      if (lq_store_read_mxfp4(store, pfx, Ns[m], Ks[m], wbuf, sbuf, err, err_cap) != 0) {
        free(wbuf); free(sbuf); return -1;
      }
      lq_sha256_update(&exp_sh, wbuf, (size_t)Ns[m] * (Ks[m] / 2u));
      lq_sha256_update(&exp_sh, sbuf, (size_t)Ns[m] * (Ks[m] / 32u));
    }
    uint8_t edig[32];
    lq_sha256_final(&exp_sh, edig);
    lq_sha256_update(&layer_sh, edig, 32u);
  }
  free(wbuf);
  free(sbuf);
  uint8_t ldig[32];
  lq_sha256_final(&layer_sh, ldig);
  lq_sha256_hex(ldig, hex_out);
  return 0;
}

static int read_zero_span(
    int fd, uint64_t* off, uint64_t len, uint8_t* buf, size_t buf_sz, LqSha256* fsha) {
  uint64_t rem = len;
  while (rem > 0ull) {
    size_t ask = rem > buf_sz ? buf_sz : (size_t)rem;
    if (lq_pread_all(fd, buf, ask, *off) != 0) return -1;
    for (size_t i = 0; i < ask; ++i) if (buf[i] != 0u) return -2;
    lq_sha256_update(fsha, buf, ask);
    *off += ask;
    rem -= ask;
  }
  return 0;
}

static int read_slice_and_check(
    int fd, uint64_t* off, uint64_t len, uint8_t* buf, size_t buf_sz,
    LqSha256* fsha, const uint8_t* want_dig) {
  LqSha256 ssh;
  if (want_dig) lq_sha256_init(&ssh);
  uint64_t rem = len;
  while (rem > 0ull) {
    size_t ask = rem > buf_sz ? buf_sz : (size_t)rem;
    if (lq_pread_all(fd, buf, ask, *off) != 0) return -1;
    lq_sha256_update(fsha, buf, ask);
    if (want_dig) lq_sha256_update(&ssh, buf, ask);
    *off += ask;
    rem -= ask;
  }
  if (want_dig) {
    uint8_t got[32];
    lq_sha256_final(&ssh, got);
    if (memcmp(got, want_dig, 32u) != 0) return -3;
  }
  return 0;
}

int lq_open_layer(const char* path, const struct LaneQ3p0PackHeader* want, char* err, size_t err_cap) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) { snprintf(err, err_cap, "cannot open %s", path); return -1; }
  (void)lq_set_nocache(fd);
  struct stat sb;
  if (fstat(fd, &sb) != 0) {
    int e = errno;
    close(fd);
    snprintf(err, err_cap, "fstat(%s): %s", path, strerror(e));
    return -1;
  }
  if (!S_ISREG(sb.st_mode) || (uint64_t)sb.st_size != want->total_file_bytes) {
    close(fd);
    snprintf(err, err_cap, "size mismatch for %s (got %lld want %llu)",
             path, (long long)sb.st_size, (unsigned long long)want->total_file_bytes);
    return -1;
  }
  struct LaneQ3p0PackHeader got;
  if (lq_pread_all(fd, &got, sizeof(got), 0ull) != 0 || memcmp(&got, want, sizeof(got)) != 0) {
    close(fd);
    snprintf(err, err_cap, "header mismatch in %s", path);
    return -1;
  }

  return fd;
}

int lq_verify_layer_file_strict(
    const char* path, const struct LaneQ3p0PackHeader* want,
    const LqExpertDigests* digests, const char* want_file_sha,
    char sha_hex_out[65], char* err, size_t err_cap) {
  int fd = lq_open_layer(path, want, err, err_cap);
  if (fd < 0) return -1;
  const size_t buf_sz = 4u * 1024u * 1024u;
  uint8_t* buf = (uint8_t*)malloc(buf_sz);
  if (!buf) { close(fd); snprintf(err, err_cap, "OOM verifying %s", path); return -1; }

  LqSha256 fsha;
  lq_sha256_init(&fsha);
  lq_sha256_update(&fsha, want, sizeof(*want));
  uint64_t off = sizeof(*want);
  int rc = read_zero_span(fd, &off, want->w13_packed_off - off, buf, buf_sz, &fsha);

  const uint32_t E = want->experts, H = want->hidden, W = want->expert_width;
  const uint64_t w13_mat = (uint64_t)(W / 8u) * (uint64_t)(H / 128u) * (want->version == LQ26_VERSION ? LANEQ2P6_BYTES_PER_SLAB : LANEQ3P0_BYTES_PER_SLAB);
  const uint64_t w2_mat  = (uint64_t)(H / 8u) * (uint64_t)(W / 128u) * (want->version == LQ26_VERSION ? LANEQ2P6_BYTES_PER_SLAB : LANEQ3P0_BYTES_PER_SLAB);
  const uint64_t w13_sc_raw = (uint64_t)W * 4ull;
  const uint64_t w13_sc_pad = lq3p_align_up(w13_sc_raw, LQ3P_SECTION_ALIGN) - w13_sc_raw;
  const uint64_t w2_sc_raw  = (uint64_t)H * 4ull;
  const uint64_t w2_sc_pad  = lq3p_align_up(w2_sc_raw, LQ3P_SECTION_ALIGN) - w2_sc_raw;

  for (uint32_t e = 0; rc == 0 && e < E; ++e) {
    rc = read_slice_and_check(fd, &off, w13_mat, buf, buf_sz, &fsha, digests ? digests[e].out_dig[0] : NULL);
    if (rc == 0) rc = read_slice_and_check(fd, &off, w13_mat, buf, buf_sz, &fsha, digests ? digests[e].out_dig[1] : NULL);
  }
  if (rc == 0) rc = read_zero_span(fd, &off, want->w13_scales_off - off, buf, buf_sz, &fsha);
  for (uint32_t e = 0; want->version == LQ3P_VERSION && rc == 0 && e < E; ++e) {
    rc = read_slice_and_check(fd, &off, w13_sc_raw, buf, buf_sz, &fsha, digests ? digests[e].out_dig[2] : NULL);
    if (rc == 0) rc = read_zero_span(fd, &off, w13_sc_pad, buf, buf_sz, &fsha);
    if (rc == 0) rc = read_slice_and_check(fd, &off, w13_sc_raw, buf, buf_sz, &fsha, digests ? digests[e].out_dig[3] : NULL);
    if (rc == 0) rc = read_zero_span(fd, &off, w13_sc_pad, buf, buf_sz, &fsha);
  }
  if (rc == 0) rc = read_zero_span(fd, &off, want->w2_packed_off - off, buf, buf_sz, &fsha);
  for (uint32_t e = 0; rc == 0 && e < E; ++e) {
    rc = read_slice_and_check(fd, &off, w2_mat, buf, buf_sz, &fsha, digests ? digests[e].out_dig[4] : NULL);
  }
  if (rc == 0) rc = read_zero_span(fd, &off, want->w2_scales_off - off, buf, buf_sz, &fsha);
  if (rc == 0 && want->version == LQ26_VERSION) rc = lq26_check_csr(fd, &off, want, &fsha, digests);
  for (uint32_t e = 0; want->version == LQ3P_VERSION && rc == 0 && e < E; ++e) {
    rc = read_slice_and_check(fd, &off, w2_sc_raw, buf, buf_sz, &fsha, digests ? digests[e].out_dig[5] : NULL);
    if (rc == 0) rc = read_zero_span(fd, &off, w2_sc_pad, buf, buf_sz, &fsha);
  }
  free(buf);
  close(fd);
  if (rc != 0 || off != want->total_file_bytes) {
    snprintf(err, err_cap, "verification failed (%s) in %s",
             rc == -2 ? "nonzero padding" : (rc == -3 ? "readback digest mismatch" : "read error"), path);
    return -1;
  }
  uint8_t dig[32];
  lq_sha256_final(&fsha, dig);
  lq_sha256_hex(dig, sha_hex_out);
  if (want_file_sha && strcmp(sha_hex_out, want_file_sha) != 0) {
    snprintf(err, err_cap, "sha256 mismatch for %s (got %.16s want %.16s)", path, sha_hex_out, want_file_sha);
    return -1;
  }
  return 0;
}
