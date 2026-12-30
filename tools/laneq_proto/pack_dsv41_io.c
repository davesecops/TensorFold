// Strict safetensors store for pack_dsv41_laneq3: exact weight_map shard binding & overflow-safe offsets.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "pack_dsv41_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  char*    name;
  uint32_t shard_idx; // raw shard-string index during parse, then physical routed shard index (or UINT32_MAX)
  uint8_t  is_routed;
  uint8_t  resolved;
} WmBinding;

typedef struct {
  char*    name;
  dev_t    dev;
  ino_t    ino;
  uint8_t  has_routed;
  uint8_t  has_stat;
  uint32_t phys_idx;
} RawShard;

typedef struct {
  RawShard* items;
  size_t    count;
  size_t    cap;
} RawShardList;

typedef struct {
  WmBinding* items;
  size_t     count;
  size_t     cap;
  uint32_t*  buckets;
  size_t     hcap;
} WmTable;

static uint64_t fnv1a_str(const char* s) {
  uint64_t h = 14695981039346656037ull;
  for (; *s; ++s) { h ^= (uint8_t)*s; h *= 1099511628211ull; }
  return h;
}

static void wm_free(WmTable* wm) {
  if (!wm) return;
  for (size_t i = 0; i < wm->count; ++i) free(wm->items[i].name);
  free(wm->items);
  free(wm->buckets);
  memset(wm, 0, sizeof(*wm));
}

static int wm_add(WmTable* wm, const char* name, uint32_t shard_idx, uint8_t is_routed) {
  if (wm->count == wm->cap) {
    size_t nc = (wm->cap == 0u) ? 1024u : (wm->cap * 2u);
    WmBinding* ni = (WmBinding*)realloc(wm->items, nc * sizeof(WmBinding));
    if (!ni) return -1;
    wm->items = ni;
    wm->cap = nc;
  }
  char* dup = strdup(name);
  if (!dup) return -1;
  wm->items[wm->count].name = dup;
  wm->items[wm->count].shard_idx = shard_idx;
  wm->items[wm->count].is_routed = is_routed;
  wm->items[wm->count].resolved = 0u;
  wm->count++;
  return 0;
}

static int wm_build_index(WmTable* wm, char* err, size_t err_cap) {
  size_t hcap = 1024u;
  while (hcap < wm->count * 2u) hcap <<= 1;
  wm->buckets = (uint32_t*)malloc(hcap * sizeof(uint32_t));
  if (!wm->buckets) { snprintf(err, err_cap, "OOM weight_map hash"); return -1; }
  memset(wm->buckets, 0xFF, hcap * sizeof(uint32_t));
  wm->hcap = hcap;
  for (size_t i = 0; i < wm->count; ++i) {
    size_t slot = (size_t)(fnv1a_str(wm->items[i].name) & (hcap - 1u));
    while (wm->buckets[slot] != UINT32_MAX) {
      if (strcmp(wm->items[wm->buckets[slot]].name, wm->items[i].name) == 0) {
        snprintf(err, err_cap, "duplicate weight_map key %s", wm->items[i].name);
        return -1;
      }
      slot = (slot + 1u) & (hcap - 1u);
    }
    wm->buckets[slot] = (uint32_t)i;
  }
  return 0;
}

static WmBinding* wm_find(WmTable* wm, const char* name) {
  if (!wm || !wm->buckets || wm->hcap == 0u) return NULL;
  size_t slot = (size_t)(fnv1a_str(name) & (wm->hcap - 1u));
  while (wm->buckets[slot] != UINT32_MAX) {
    WmBinding* b = &wm->items[wm->buckets[slot]];
    if (strcmp(b->name, name) == 0) return b;
    slot = (slot + 1u) & (wm->hcap - 1u);
  }
  return NULL;
}

static void raw_shards_free(RawShardList* rs) {
  if (!rs) return;
  for (size_t i = 0; i < rs->count; ++i) free(rs->items[i].name);
  free(rs->items);
  memset(rs, 0, sizeof(*rs));
}

static int raw_shards_add(RawShardList* rs, const char* name, uint8_t is_routed, uint32_t* idx_out) {
  for (size_t i = 0; i < rs->count; ++i) {
    if (strcmp(rs->items[i].name, name) == 0) {
      if (is_routed) rs->items[i].has_routed = 1u;
      *idx_out = (uint32_t)i;
      return 0;
    }
  }
  if (rs->count == rs->cap) {
    size_t nc = (rs->cap == 0u) ? 16u : (rs->cap * 2u);
    RawShard* ni = (RawShard*)realloc(rs->items, nc * sizeof(RawShard));
    if (!ni) return -1;
    rs->items = ni;
    rs->cap = nc;
  }
  char* dup = strdup(name);
  if (!dup) return -1;
  size_t n = rs->count++;
  memset(&rs->items[n], 0, sizeof(rs->items[n]));
  rs->items[n].name = dup;
  rs->items[n].has_routed = is_routed;
  rs->items[n].phys_idx = UINT32_MAX;
  *idx_out = (uint32_t)n;
  return 0;
}

static int store_add_phys_shard(LqSafeStore* st, dev_t* devs, ino_t* inos, const RawShard* r, uint32_t* idx_out) {
  for (size_t i = 0; i < st->num_shards; ++i) {
    if (devs[i] == r->dev && inos[i] == r->ino) {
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
  st->shard_names[n] = strdup(r->name);
  st->shard_fds[n] = -1;
  if (!st->shard_names[n]) return -1;
  devs[n] = r->dev;
  inos[n] = r->ino;
  st->num_shards = n + 1u;
  *idx_out = (uint32_t)n;
  return 0;
}

typedef struct {
  uint64_t off0;
  uint64_t off1;
} LqByteSpan;

static int cmp_byte_span(const void* a, const void* b) {
  const LqByteSpan* x = (const LqByteSpan*)a;
  const LqByteSpan* y = (const LqByteSpan*)b;
  if (x->off0 < y->off0) return -1;
  if (x->off0 > y->off0) return 1;
  if (x->off1 < y->off1) return -1;
  if (x->off1 > y->off1) return 1;
  return 0;
}

static int check_spans_no_overlap(
    LqByteSpan* spans, size_t n_spans, const char* shard_name, char* err, size_t err_cap) {
  if (n_spans < 2u) return 0;
  qsort(spans, n_spans, sizeof(LqByteSpan), cmp_byte_span);
  for (size_t i = 1u; i < n_spans; ++i) {
    if (spans[i - 1u].off1 > spans[i].off0) {
      snprintf(err, err_cap, "overlapping tensor byte ranges in shard %s", shard_name);
      return -1;
    }
  }
  return 0;
}

static int store_parse_shard_header(
    LqSafeStore* st, uint32_t shard_idx, dev_t dev, ino_t ino, WmTable* wm, size_t* cap_entries, char* err, size_t err_cap) {
  char path[4096];
  int npath = snprintf(path, sizeof(path), "%s/%s", st->base_dir, st->shard_names[shard_idx]);
  if (npath < 0 || (size_t)npath >= sizeof(path)) { snprintf(err, err_cap, "shard path too long"); return -1; }
  int fd = open(path, O_RDONLY | O_NONBLOCK);
  if (fd < 0) { snprintf(err, err_cap, "cannot open shard %s", path); return -1; }
  (void)lq_set_nocache(fd);
  st->shard_fds[shard_idx] = fd;

  struct stat sb;
  if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8 || sb.st_dev != dev || sb.st_ino != ino) {
    snprintf(err, err_cap, "invalid or replaced shard %s", path);
    return -1;
  }
  uint64_t fsz = (uint64_t)sb.st_size;
  uint8_t hlen_le[8];
  if (lq_pread_all(fd, hlen_le, 8u, 0ull) != 0) { snprintf(err, err_cap, "read header len failed %s", path); return -1; }
  uint64_t hlen = 0ull;
  for (int i = 0; i < 8; ++i) hlen |= ((uint64_t)hlen_le[i]) << (8 * i);
  if (hlen == 0ull || hlen > (1ull << 27) || hlen > fsz - 8ull) {
    snprintf(err, err_cap, "corrupt header len in %s", path);
    return -1;
  }
  const uint64_t data_start = 8ull + hlen;
  const uint64_t data_len = fsz - data_start;

  char* htxt = (char*)malloc((size_t)hlen + 1u);
  if (!htxt) { snprintf(err, err_cap, "OOM reading shard header"); return -1; }
  if (lq_pread_all(fd, htxt, (size_t)hlen, 8ull) != 0) { free(htxt); snprintf(err, err_cap, "read header failed"); return -1; }
  htxt[hlen] = '\0';

  LqByteSpan* spans = NULL;
  size_t n_spans = 0u, cap_spans = 0u;
  LqJScan j = { htxt, (size_t)hlen, 0u };
  lq_j_ws(&j);
  if (j.p >= j.n || j.s[j.p++] != '{') { snprintf(err, err_cap, "bad shard json"); goto hdr_fail; }
  lq_j_ws(&j);
  if (j.p < j.n && j.s[j.p] == '}') { free(htxt); return 0; }

  char key[512];
  for (;;) {
    if (lq_j_str(&j, key, sizeof(key)) != 0) { snprintf(err, err_cap, "bad tensor key"); goto hdr_fail; }
    lq_j_ws(&j);
    if (j.p >= j.n || j.s[j.p++] != ':') { snprintf(err, err_cap, "expected :"); goto hdr_fail; }
    if (strcmp(key, "__metadata__") == 0) {
      if (lq_j_skip(&j, 1) != 0) { snprintf(err, err_cap, "bad __metadata__"); goto hdr_fail; }
    } else {
      LqTensorEntry ent;
      memset(&ent, 0, sizeof(ent));
      ent.shard_idx = shard_idx;
      uint64_t off0 = 0ull, off1 = 0ull;
      int has_dt = 0, has_sh = 0, has_off = 0;
      lq_j_ws(&j);
      if (j.p >= j.n || j.s[j.p++] != '{') { snprintf(err, err_cap, "bad tensor meta"); goto hdr_fail; }
      for (;;) {
        char fk[64];
        if (lq_j_str(&j, fk, sizeof(fk)) != 0) { snprintf(err, err_cap, "bad meta field"); goto hdr_fail; }
        lq_j_ws(&j);
        if (j.p >= j.n || j.s[j.p++] != ':') { snprintf(err, err_cap, "expected :"); goto hdr_fail; }
        if (strcmp(fk, "dtype") == 0) {
          if (lq_j_str(&j, ent.dtype, sizeof(ent.dtype)) != 0) { snprintf(err, err_cap, "bad dtype"); goto hdr_fail; }
          has_dt = 1;
        } else if (strcmp(fk, "shape") == 0) {
          lq_j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != '[') { snprintf(err, err_cap, "bad shape"); goto hdr_fail; }
          lq_j_ws(&j);
          ent.rank = 0u;
          if (j.p < j.n && j.s[j.p] == ']') { j.p++; }
          else {
            for (;;) {
              uint64_t dv = 0ull;
              if (lq_j_u64(&j, &dv) != 0) { snprintf(err, err_cap, "bad shape dim"); goto hdr_fail; }
              if (ent.rank < 4u) ent.shape[ent.rank] = dv;
              ent.rank++;
              lq_j_ws(&j);
              if (j.p >= j.n) goto hdr_fail;
              if (j.s[j.p] == ']') { j.p++; break; }
              if (j.s[j.p++] != ',') goto hdr_fail;
            }
          }
          has_sh = 1;
        } else if (strcmp(fk, "data_offsets") == 0) {
          lq_j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != '[') { snprintf(err, err_cap, "bad data_offsets"); goto hdr_fail; }
          if (lq_j_u64(&j, &off0) != 0) goto hdr_fail;
          lq_j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ',') goto hdr_fail;
          if (lq_j_u64(&j, &off1) != 0) goto hdr_fail;
          lq_j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ']') goto hdr_fail;
          has_off = 1;
        } else {
          if (lq_j_skip(&j, 2) != 0) goto hdr_fail;
        }
        lq_j_ws(&j);
        if (j.p >= j.n) goto hdr_fail;
        if (j.s[j.p] == '}') { j.p++; break; }
        if (j.s[j.p++] != ',') goto hdr_fail;
      }
      if (!has_dt || !has_sh || !has_off || off0 > off1 || off1 > data_len) {
        snprintf(err, err_cap, "invalid metadata/offsets for %s", key);
        goto hdr_fail;
      }
      // Track ALL declared tensors (routed + non-routed) mapped to this physical shard; ignore undeclared shadow copies.
      WmBinding* b = wm_find(wm, key);
      if (b && b->shard_idx == shard_idx) {
        if (b->resolved) {
          snprintf(err, err_cap, "duplicate tensor %s in shard %s", key, st->shard_names[shard_idx]);
          goto hdr_fail;
        }
        b->resolved = 1u;
        if (off1 > off0) {
          if (n_spans == cap_spans) {
            size_t nc = (cap_spans == 0u) ? 256u : (cap_spans * 2u);
            LqByteSpan* ns = (LqByteSpan*)realloc(spans, nc * sizeof(LqByteSpan));
            if (!ns) { snprintf(err, err_cap, "OOM growing spans"); goto hdr_fail; }
            spans = ns;
            cap_spans = nc;
          }
          spans[n_spans].off0 = data_start + off0;
          spans[n_spans].off1 = data_start + off1;
          n_spans++;
        }
        if (b->is_routed) {
          if (st->num_entries == *cap_entries) {
            size_t nc = (*cap_entries == 0u) ? 1024u : (*cap_entries * 2u);
            LqTensorEntry* ne = (LqTensorEntry*)realloc(st->entries, nc * sizeof(LqTensorEntry));
            if (!ne) { snprintf(err, err_cap, "OOM growing entries"); goto hdr_fail; }
            st->entries = ne;
            *cap_entries = nc;
          }
          ent.name = strdup(key);
          if (!ent.name) { snprintf(err, err_cap, "OOM key"); goto hdr_fail; }
          ent.file_off = data_start + off0;
          ent.nbytes = off1 - off0;
          st->entries[st->num_entries++] = ent;
        }
      }
    }
    lq_j_ws(&j);
    if (j.p >= j.n) goto hdr_fail;
    if (j.s[j.p] == '}') { j.p++; break; }
    if (j.s[j.p++] != ',') goto hdr_fail;
  }
  free(htxt);
  int ov_rc = check_spans_no_overlap(spans, n_spans, st->shard_names[shard_idx], err, err_cap);
  free(spans);
  return ov_rc;

hdr_fail:
  free(spans);
  free(htxt);
  if (err[0] == '\0') snprintf(err, err_cap, "malformed shard header %s", path);
  return -1;
}

int lq_store_open(LqSafeStore* st, const char* dir, char* err, size_t err_cap) {
  memset(st, 0, sizeof(*st));
  WmTable wm;
  RawShardList rs;
  memset(&wm, 0, sizeof(wm));
  memset(&rs, 0, sizeof(rs));
  dev_t* phys_devs = NULL;
  ino_t* phys_inos = NULL;

  st->base_dir = strdup(dir);
  if (!st->base_dir) { snprintf(err, err_cap, "OOM"); goto fail; }

  char idx_path[4096];
  int np = snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", dir);
  if (np < 0 || (size_t)np >= sizeof(idx_path)) { snprintf(err, err_cap, "dir path too long"); goto fail; }

  int fd = open(idx_path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "cannot open %s", idx_path); goto fail; }
  (void)lq_set_nocache(fd);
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

  LqJScan j = { txt, len, 0u };
  lq_j_ws(&j);
  if (j.p >= j.n || j.s[j.p++] != '{') { free(txt); snprintf(err, err_cap, "bad index json"); goto fail; }
  int found_wm = 0;
  char kbuf[512], vbuf[512];
  for (;;) {
    if (lq_j_str(&j, kbuf, sizeof(kbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad index key"); goto fail; }
    lq_j_ws(&j);
    if (j.p >= j.n || j.s[j.p++] != ':') { free(txt); goto fail; }
    if (strcmp(kbuf, "weight_map") == 0) {
      found_wm = 1;
      lq_j_ws(&j);
      if (j.p >= j.n || j.s[j.p++] != '{') { free(txt); snprintf(err, err_cap, "bad weight_map"); goto fail; }
      lq_j_ws(&j);
      if (j.p < j.n && j.s[j.p] == '}') { j.p++; }
      else {
        for (;;) {
          if (lq_j_str(&j, kbuf, sizeof(kbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad wm key"); goto fail; }
          lq_j_ws(&j);
          if (j.p >= j.n || j.s[j.p++] != ':') { free(txt); goto fail; }
          if (lq_j_str(&j, vbuf, sizeof(vbuf)) != 0) { free(txt); snprintf(err, err_cap, "bad wm val"); goto fail; }
          uint8_t is_routed = (strstr(kbuf, ".ffn.experts.") != NULL) ? 1u : 0u;
          uint32_t ridx = 0u;
          if (raw_shards_add(&rs, vbuf, is_routed, &ridx) != 0 || wm_add(&wm, kbuf, ridx, is_routed) != 0) {
            free(txt);
            snprintf(err, err_cap, "OOM shards/bindings");
            goto fail;
          }
          lq_j_ws(&j);
          if (j.p >= j.n) { free(txt); goto fail; }
          if (j.s[j.p] == '}') { j.p++; break; }
          if (j.s[j.p++] != ',') { free(txt); goto fail; }
        }
      }
    } else {
      if (lq_j_skip(&j, 1) != 0) { free(txt); snprintf(err, err_cap, "skip failed"); goto fail; }
    }
    lq_j_ws(&j);
    if (j.p >= j.n) { free(txt); goto fail; }
    if (j.s[j.p] == '}') { j.p++; break; }
    if (j.s[j.p++] != ',') { free(txt); goto fail; }
  }
  free(txt);
  if (!found_wm || rs.count == 0u || wm.count == 0u) {
    snprintf(err, err_cap, "no expert shards in index");
    goto fail;
  }

  // Group shard strings by physical file identity (st_dev, st_ino) so aliased paths share one shard & overlap check.
  phys_devs = (dev_t*)calloc(rs.count, sizeof(dev_t));
  phys_inos = (ino_t*)calloc(rs.count, sizeof(ino_t));
  // Preserve every indexed input, including non-routed shards. Routed identities are pinned by fstat below.
  st->inputs = calloc(rs.count + 2, sizeof(*st->inputs));
  if (!st->inputs || !phys_devs || !phys_inos) { snprintf(err, err_cap, "OOM phys shards"); goto fail; }
  st->inputs[st->num_inputs++] = (LqIdentity){sb.st_dev, sb.st_ino};
  snprintf(idx_path, sizeof(idx_path), "%s/config.json", dir);
  if (!stat(idx_path, &sb)) st->inputs[st->num_inputs++] = (LqIdentity){sb.st_dev, sb.st_ino};
  else if (errno != ENOENT) { snprintf(err, err_cap, "cannot stat config.json"); goto fail; }
  for (size_t i = 0; i < rs.count; ++i) {
    char spath[4096];
    int sn = snprintf(spath, sizeof(spath), "%s/%s", st->base_dir, rs.items[i].name);
    if (sn < 0 || (size_t)sn >= sizeof(spath)) { snprintf(err, err_cap, "shard path too long"); goto fail; }
    struct stat ssb;
    if (stat(spath, &ssb) == 0) {
      st->inputs[st->num_inputs++] = (LqIdentity){ssb.st_dev, ssb.st_ino};
      rs.items[i].dev = ssb.st_dev;
      rs.items[i].ino = ssb.st_ino;
      rs.items[i].has_stat = 1u;
    } else if (rs.items[i].has_routed) {
      snprintf(err, err_cap, "cannot stat routed shard %s", spath);
      goto fail;
    }
    if (rs.items[i].has_routed) {
      if (store_add_phys_shard(st, phys_devs, phys_inos, &rs.items[i], &rs.items[i].phys_idx) != 0) {
        snprintf(err, err_cap, "OOM shards");
        goto fail;
      }
    }
  }
  if (st->num_shards == 0u) { snprintf(err, err_cap, "no expert shards in index"); goto fail; }
  for (size_t i = 0; i < rs.count; ++i) {
    if (!rs.items[i].has_routed && rs.items[i].has_stat) {
      for (size_t p = 0; p < st->num_shards; ++p) {
        if (phys_devs[p] == rs.items[i].dev && phys_inos[p] == rs.items[i].ino) {
          rs.items[i].phys_idx = (uint32_t)p;
          break;
        }
      }
    }
  }
  for (size_t i = 0; i < wm.count; ++i) wm.items[i].shard_idx = rs.items[wm.items[i].shard_idx].phys_idx;
  raw_shards_free(&rs);

  if (wm_build_index(&wm, err, err_cap) != 0) goto fail;

  size_t cap_entries = 0u;
  for (size_t i = 0; i < st->num_shards; ++i) {
    if (store_parse_shard_header(st, (uint32_t)i, phys_devs[i], phys_inos[i], &wm, &cap_entries, err, err_cap) != 0)
      goto fail;
  }
  free(phys_devs); phys_devs = NULL;
  free(phys_inos); phys_inos = NULL;
  for (size_t i = 0; i < wm.count; ++i) {
    if (wm.items[i].shard_idx != UINT32_MAX && !wm.items[i].resolved) {
      snprintf(err, err_cap, "declared tensor %s missing from shard %s",
               wm.items[i].name, st->shard_names[wm.items[i].shard_idx]);
      goto fail;
    }
  }
  wm_free(&wm);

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
  free(phys_devs);
  free(phys_inos);
  raw_shards_free(&rs);
  wm_free(&wm);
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
  free(st->inputs);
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

int lq_store_validate_mxfp4(
    const LqSafeStore* st, const char* prefix, uint32_t N, uint32_t K,
    const LqTensorEntry** ew_out, const LqTensorEntry** es_out, char* err, size_t err_cap) {
  if (N == 0u || K == 0u || (K & 31u) != 0u) {
    snprintf(err, err_cap, "invalid matrix dims (%u,%u) for %s", N, K, prefix);
    return -1;
  }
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
  if (ew_out) *ew_out = ew;
  if (es_out) *es_out = es;
  return 0;
}

int lq_store_read_mxfp4(
    const LqSafeStore* st, const char* prefix, uint32_t N, uint32_t K,
    uint8_t* weight_out, uint8_t* scale_out, char* err, size_t err_cap) {
  const LqTensorEntry *ew = NULL, *es = NULL;
  if (lq_store_validate_mxfp4(st, prefix, N, K, &ew, &es, err, err_cap) != 0) return -1;
  if (lq_pread_all(st->shard_fds[ew->shard_idx], weight_out, (size_t)ew->nbytes, ew->file_off) != 0) {
    snprintf(err, err_cap, "pread failed %s.weight", prefix);
    return -1;
  }
  if (lq_pread_all(st->shard_fds[es->shard_idx], scale_out, (size_t)es->nbytes, es->file_off) != 0) {
    snprintf(err, err_cap, "pread failed %s.scale", prefix);
    return -1;
  }
  for (uint64_t i = 0; i < es->nbytes; ++i) {
    if (scale_out[i] == 255u) { snprintf(err, err_cap, "UE8M0 NaN scale 255 in %s.scale", prefix); return -1; }
  }
  return 0;
}
