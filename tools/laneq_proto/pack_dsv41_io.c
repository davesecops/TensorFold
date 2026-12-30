// Pure C11 FIPS 180-4 SHA-256, F_NOCACHE I/O, and strict safetensors reader for pack_dsv41_laneq3.
#define _POSIX_C_SOURCE 200809L
#include "pack_dsv41_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

void lq_set_nocache(int fd) {
#if defined(__APPLE__) && defined(F_NOCACHE)
  (void)fcntl(fd, F_NOCACHE, 1);
#else
  (void)fd;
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

int lq_sha256_file(const char* path, uint64_t* size_out, char hex_out[65]) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  lq_set_nocache(fd);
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

// ---- Minimal strict JSON scanner for safetensors index + shard headers ----
typedef struct {
  const char* s;
  size_t n;
  size_t p;
} JScan;

static void j_ws(JScan* j) {
  while (j->p < j->n) {
    char c = j->s[j->p];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') j->p++;
    else break;
  }
}

static int j_str(JScan* j, char* out, size_t cap) {
  j_ws(j);
  if (j->p >= j->n || j->s[j->p] != '"') return -1;
  j->p++;
  size_t len = 0u;
  while (j->p < j->n) {
    char c = j->s[j->p++];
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

static int j_u64(JScan* j, uint64_t* out) {
  j_ws(j);
  if (j->p >= j->n || j->s[j->p] < '0' || j->s[j->p] > '9') return -1;
  uint64_t v = 0ull;
  while (j->p < j->n && j->s[j->p] >= '0' && j->s[j->p] <= '9') {
    uint64_t d = (uint64_t)(j->s[j->p++] - '0');
    if (v > (UINT64_MAX - d) / 10ull) return -1;
    v = v * 10ull + d;
  }
  *out = v;
  return 0;
}

static int j_skip(JScan* j, int depth) {
  if (depth > 32) return -1;
  j_ws(j);
  if (j->p >= j->n) return -1;
  char c = j->s[j->p];
  if (c == '"') return j_str(j, NULL, 0u);
  if (c == '{') {
    j->p++;
    j_ws(j);
    if (j->p < j->n && j->s[j->p] == '}') { j->p++; return 0; }
    for (;;) {
      if (j_str(j, NULL, 0u) != 0) return -1;
      j_ws(j);
      if (j->p >= j->n || j->s[j->p++] != ':') return -1;
      if (j_skip(j, depth + 1) != 0) return -1;
      j_ws(j);
      if (j->p >= j->n) return -1;
      if (j->s[j->p] == '}') { j->p++; return 0; }
      if (j->s[j->p++] != ',') return -1;
    }
  }
  if (c == '[') {
    j->p++;
    j_ws(j);
    if (j->p < j->n && j->s[j->p] == ']') { j->p++; return 0; }
    for (;;) {
      if (j_skip(j, depth + 1) != 0) return -1;
      j_ws(j);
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

static uint64_t fnv1a_str(const char* s) {
  uint64_t h = 14695981039346656037ull;
  for (; *s; ++s) { h ^= (uint8_t)*s; h *= 1099511628211ull; }
  return h;
}

static int store_add_shard(LqSafeStore* st, const char* name, uint32_t* idx_out) {
  for (size_t i = 0; i < st->num_shards; ++i) {
    if (strcmp(st->shard_names[i], name) == 0) {
      *idx_out = (uint32_t)i;
      return 0;
    }
  }
  size_t n = st->num_shards;
  char** nn = (char**)realloc(st->shard_names, (n + 1u) * sizeof(char*));
  if (!nn) return -1;
  st->shard_names = nn;
  int* nf = (int*)realloc(st->shard_fds, (n + 1u) * sizeof(int));
  if (!nf) return -1;
  st->shard_fds = nf;
  st->shard_names[n] = strdup(name);
  st->shard_fds[n] = -1;
  if (!st->shard_names[n]) return -1;
  st->num_shards = n + 1u;
  *idx_out = (uint32_t)n;
  return 0;
}

static int store_parse_shard_header(
    LqSafeStore* st, uint32_t shard_idx, size_t* cap_entries, char* err, size_t err_cap) {
  char path[4096];
  int npath = snprintf(path, sizeof(path), "%s/%s", st->base_dir, st->shard_names[shard_idx]);
  if (npath < 0 || (size_t)npath >= sizeof(path)) { snprintf(err, err_cap, "shard path too long"); return -1; }
  int fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "cannot open shard %s", path); return -1; }
  lq_set_nocache(fd);
  st->shard_fds[shard_idx] = fd;

  struct stat sb;
  if (fstat(fd, &sb) != 0 || sb.st_size < 8) { snprintf(err, err_cap, "invalid shard size %s", path); return -1; }
  uint64_t fsz = (uint64_t)sb.st_size;
  uint8_t hlen_le[8];
  if (lq_pread_all(fd, hlen_le, 8u, 0ull) != 0) { snprintf(err, err_cap, "read header len failed %s", path); return -1; }
  uint64_t hlen = 0ull;
  for (int i = 0; i < 8; ++i) hlen |= ((uint64_t)hlen_le[i]) << (8 * i);
  if (hlen == 0ull || hlen > (1ull << 27) || 8ull + hlen > fsz) {
    snprintf(err, err_cap, "corrupt header len in %s", path);
    return -1;
  }
  char* htxt = (char*)malloc((size_t)hlen + 1u);
  if (!htxt) { snprintf(err, err_cap, "OOM reading shard header"); return -1; }
  if (lq_pread_all(fd, htxt, (size_t)hlen, 8ull) != 0) { free(htxt); snprintf(err, err_cap, "read header failed"); return -1; }
  htxt[hlen] = '\0';

  JScan j = { htxt, (size_t)hlen, 0u };
  j_ws(&j);
  if (j.p >= j.n || j.s[j.p++] != '{') { free(htxt); snprintf(err, err_cap, "bad shard json"); return -1; }
  j_ws(&j);
  if (j.p < j.n && j.s[j.p] == '}') { free(htxt); return 0; }

  char key[512];
  for (;;) {
    if (j_str(&j, key, sizeof(key)) != 0) { free(htxt); snprintf(err, err_cap, "bad tensor key"); return -1; }
    j_ws(&j);
    if (j.p >= j.n || j.s[j.p++] != ':') { free(htxt); snprintf(err, err_cap, "expected :"); return -1; }
    if (strcmp(key, "__metadata__") == 0) {
      if (j_skip(&j, 1) != 0) { free(htxt); snprintf(err, err_cap, "bad __metadata__"); return -1; }
    } else {
      LqTensorEntry ent;
      memset(&ent, 0, sizeof(ent));
      ent.shard_idx = shard_idx;
      uint64_t off0 = 0ull, off1 = 0ull;
      int has_dt = 0, has_sh = 0, has_off = 0;
      j_ws(&j);
      if (j.p >= j.n || j.s[j.p++] != '{') { free(htxt); snprintf(err, err_cap, "bad tensor meta"); return -1; }
      for (;;) {
        char fk[64];
        if (j_str(&j, fk, sizeof(fk)) != 0) { free(htxt); snprintf(err, err_cap, "bad meta field"); return -1; }
        j_ws(&j);
        if (j.p >= j.n || j.s[j.p++] != ':') { free(htxt); snprintf(err, err_cap, "expected :"); return -1; }
        if (strcmp(fk, "dtype") == 0) {
          if (j_str(&j, ent.dtype, sizeof(ent.dtype)) != 0) { free(htxt); snprintf(err, err_cap, "bad dtype"); return -1; }
          has_dt = 1;
        } else if (strcmp(fk, "shape") == 0) {
          j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != '[') { free(htxt); snprintf(err, err_cap, "bad shape"); return -1; }
          j_ws(&j);
          ent.rank = 0u;
          if (j.p < j.n && j.s[j.p] == ']') { j.p++; }
          else {
            for (;;) {
              uint64_t dv = 0ull;
              if (j_u64(&j, &dv) != 0) { free(htxt); snprintf(err, err_cap, "bad shape dim"); return -1; }
              if (ent.rank < 4u) ent.shape[ent.rank] = dv;
              ent.rank++;
              j_ws(&j);
              if (j.p >= j.n) { free(htxt); return -1; }
              if (j.s[j.p] == ']') { j.p++; break; }
              if (j.s[j.p++] != ',') { free(htxt); return -1; }
            }
          }
          has_sh = 1;
        } else if (strcmp(fk, "data_offsets") == 0) {
          j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != '[') { free(htxt); snprintf(err, err_cap, "bad data_offsets"); return -1; }
          if (j_u64(&j, &off0) != 0) { free(htxt); return -1; }
          j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ',') { free(htxt); return -1; }
          if (j_u64(&j, &off1) != 0) { free(htxt); return -1; }
          j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ']') { free(htxt); return -1; }
          has_off = 1;
        } else {
          if (j_skip(&j, 2) != 0) { free(htxt); return -1; }
        }
        j_ws(&j);
        if (j.p >= j.n) { free(htxt); return -1; }
        if (j.s[j.p] == '}') { j.p++; break; }
        if (j.s[j.p++] != ',') { free(htxt); return -1; }
      }
      if (!has_dt || !has_sh || !has_off || off1 < off0 || 8ull + hlen + off1 > fsz) {
        free(htxt);
        snprintf(err, err_cap, "invalid metadata for %s", key);
        return -1;
      }
      // Keep only routed expert tensors so hash table stays lean (~46k entries for 40L x 384E x 6).
      if (strstr(key, ".ffn.experts.") != NULL) {
        if (st->num_entries == *cap_entries) {
          size_t nc = (*cap_entries == 0u) ? 1024u : (*cap_entries * 2u);
          LqTensorEntry* ne = (LqTensorEntry*)realloc(st->entries, nc * sizeof(LqTensorEntry));
          if (!ne) { free(htxt); snprintf(err, err_cap, "OOM growing entries"); return -1; }
          st->entries = ne;
          *cap_entries = nc;
        }
        ent.name = strdup(key);
        if (!ent.name) { free(htxt); snprintf(err, err_cap, "OOM key"); return -1; }
        ent.file_off = 8ull + hlen + off0;
        ent.nbytes = off1 - off0;
        st->entries[st->num_entries++] = ent;
      }
    }
    j_ws(&j);
    if (j.p >= j.n) { free(htxt); return -1; }
    if (j.s[j.p] == '}') { j.p++; break; }
    if (j.s[j.p++] != ',') { free(htxt); return -1; }
  }
  free(htxt);
  return 0;
}

int lq_store_open(LqSafeStore* st, const char* dir, char* err, size_t err_cap) {
  memset(st, 0, sizeof(*st));
  st->base_dir = strdup(dir);
  if (!st->base_dir) { snprintf(err, err_cap, "OOM"); return -1; }

  char idx_path[4096];
  int np = snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", dir);
  if (np < 0 || (size_t)np >= sizeof(idx_path)) { snprintf(err, err_cap, "dir path too long"); goto fail; }

  int fd = open(idx_path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "cannot open %s", idx_path); goto fail; }
  struct stat sb;
  if (fstat(fd, &sb) != 0 || sb.st_size <= 0 || sb.st_size > (64 * 1024 * 1024)) {
    close(fd);
    snprintf(err, err_cap, "invalid index size");
    goto fail;
  }
  size_t len = (size_t)sb.st_size;
  char* txt = (char*)malloc(len + 1u);
  if (!txt) { close(fd); snprintf(err, err_cap, "OOM"); goto fail; }
  if (lq_pread_all(fd, txt, len, 0ull) != 0) { free(txt); close(fd); snprintf(err, err_cap, "read index failed"); goto fail; }
  close(fd);
  txt[len] = '\0';

  JScan j = { txt, len, 0u };
  j_ws(&j);
  if (j.p >= j.n || j.s[j.p++] != '{') { free(txt); snprintf(err, err_cap, "bad index json"); goto fail; }
  int found_wm = 0;
  char kbuf[512], vbuf[512];
  for (;;) {
    if (j_str(&j, kbuf, sizeof(kbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad index key"); goto fail; }
    j_ws(&j);
    if (j.p >= j.n || j.s[j.p++] != ':') { free(txt); goto fail; }
    if (strcmp(kbuf, "weight_map") == 0) {
      found_wm = 1;
      j_ws(&j);
      if (j.p >= j.n || j.s[j.p++] != '{') { free(txt); snprintf(err, err_cap, "bad weight_map"); goto fail; }
      j_ws(&j);
      if (j.p < j.n && j.s[j.p] == '}') { j.p++; }
      else {
        for (;;) {
          if (j_str(&j, kbuf, sizeof(kbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad wm key"); goto fail; }
          j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ':') { free(txt); goto fail; }
          if (j_str(&j, vbuf, sizeof(vbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad wm val"); goto fail; }
          if (strstr(kbuf, ".ffn.experts.") != NULL) {
            uint32_t sidx = 0u;
            if (store_add_shard(st, vbuf, &sidx) != 0) { free(txt); snprintf(err, err_cap, "OOM shards"); goto fail; }
          }
          j_ws(&j);
          if (j.p >= j.n) { free(txt); goto fail; }
          if (j.s[j.p] == '}') { j.p++; break; }
          if (j.s[j.p++] != ',') { free(txt); goto fail; }
        }
      }
    } else {
      if (j_skip(&j, 1) != 0) { free(txt); snprintf(err, err_cap, "skip failed"); goto fail; }
    }
    j_ws(&j);
    if (j.p >= j.n) { free(txt); goto fail; }
    if (j.s[j.p] == '}') { j.p++; break; }
    if (j.s[j.p++] != ',') { free(txt); goto fail; }
  }
  free(txt);
  if (!found_wm || st->num_shards == 0u) { snprintf(err, err_cap, "no expert shards in index"); goto fail; }

  size_t cap_entries = 0u;
  for (size_t i = 0; i < st->num_shards; ++i) {
    if (store_parse_shard_header(st, (uint32_t)i, &cap_entries, err, err_cap) != 0) goto fail;
  }

  size_t hcap = 1024u;
  while (hcap < st->num_entries * 2u) hcap <<= 1;
  st->hash_buckets = (uint32_t*)malloc(hcap * sizeof(uint32_t));
  if (!st->hash_buckets) { snprintf(err, err_cap, "OOM hash"); goto fail; }
  memset(st->hash_buckets, 0xFF, hcap * sizeof(uint32_t));
  st->hash_cap = hcap;
  for (size_t i = 0; i < st->num_entries; ++i) {
    size_t slot = (size_t)(fnv1a_str(st->entries[i].name) & (hcap - 1u));
    while (st->hash_buckets[slot] != UINT32_MAX) slot = (slot + 1u) & (hcap - 1u);
    st->hash_buckets[slot] = (uint32_t)i;
  }
  return 0;

fail:
  lq_store_close(st);
  return -1;
}

void lq_store_close(LqSafeStore* st) {
  if (!st) return;
  for (size_t i = 0; i < st->num_shards; ++i) {
    if (st->shard_fds && st->shard_fds[i] >= 0) close(st->shard_fds[i]);
    if (st->shard_names) free(st->shard_names[i]);
  }
  free(st->shard_fds);
  free(st->shard_names);
  for (size_t i = 0; i < st->num_entries; ++i) free(st->entries[i].name);
  free(st->entries);
  free(st->hash_buckets);
  free(st->base_dir);
  memset(st, 0, sizeof(*st));
}

const LqTensorEntry* lq_store_find(const LqSafeStore* st, const char* name) {
  if (!st || !st->hash_buckets || st->hash_cap == 0u) return NULL;
  size_t slot = (size_t)(fnv1a_str(name) & (st->hash_cap - 1u));
  while (st->hash_buckets[slot] != UINT32_MAX) {
    const LqTensorEntry* e = &st->entries[st->hash_buckets[slot]];
    if (strcmp(e->name, name) == 0) return e;
    slot = (slot + 1u) & (st->hash_cap - 1u);
  }
  return NULL;
}

int lq_store_read_mxfp4(
    const LqSafeStore* st, const char* prefix, uint32_t N, uint32_t K,
    uint8_t* weight_out, uint8_t* scale_out, char* err, size_t err_cap) {
  char kw[256], ks[256];
  snprintf(kw, sizeof(kw), "%s.weight", prefix);
  snprintf(ks, sizeof(ks), "%s.scale", prefix);
  const LqTensorEntry* ew = lq_store_find(st, kw);
  const LqTensorEntry* es = lq_store_find(st, ks);
  if (!ew || !es) { snprintf(err, err_cap, "missing tensor %s", !ew ? kw : ks); return -1; }
  if (strcmp(ew->dtype, "I8") != 0 && strcmp(ew->dtype, "U8") != 0) {
    snprintf(err, err_cap, "bad weight dtype %s for %s", ew->dtype, kw);
    return -1;
  }
  if (strcmp(es->dtype, "F8_E8M0") != 0 && strcmp(es->dtype, "U8") != 0) {
    snprintf(err, err_cap, "bad scale dtype %s for %s", es->dtype, ks);
    return -1;
  }
  const uint64_t want_w = (uint64_t)N * (uint64_t)(K / 2u);
  const uint64_t want_s = (uint64_t)N * (uint64_t)(K / 32u);
  if (ew->rank != 2u || ew->shape[0] != N || ew->shape[1] != K / 2u || ew->nbytes != want_w) {
    snprintf(err, err_cap, "bad weight shape for %s", kw);
    return -1;
  }
  if (es->rank != 2u || es->shape[0] != N || es->shape[1] != K / 32u || es->nbytes != want_s) {
    snprintf(err, err_cap, "bad scale shape for %s", ks);
    return -1;
  }
  if (lq_pread_all(st->shard_fds[ew->shard_idx], weight_out, (size_t)want_w, ew->file_off) != 0) {
    snprintf(err, err_cap, "pread failed %s", kw);
    return -1;
  }
  if (lq_pread_all(st->shard_fds[es->shard_idx], scale_out, (size_t)want_s, es->file_off) != 0) {
    snprintf(err, err_cap, "pread failed %s", ks);
    return -1;
  }
  for (uint64_t i = 0; i < want_s; ++i) {
    if (scale_out[i] == 255u) { snprintf(err, err_cap, "UE8M0 NaN scale 255 in %s", ks); return -1; }
  }
  return 0;
}
