// Strict LQ3P v1 / LQ26 v2 manifest.json parser, settings verifier, subset-preserving merger, and atomic writer.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "pack_dsv41_manifest.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int is_hex64(const char* s) {
  if (!s || strlen(s) != 64u) return 0;
  for (size_t i = 0; i < 64u; ++i) {
    char c = s[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
  }
  return 1;
}

static int parse_hex_u32(const char* s, uint32_t* out) {
  if (!s || s[0] != '0' || (s[1] != 'x' && s[1] != 'X') || s[2] == '\0') return -1;
  errno = 0;
  char* end = NULL;
  unsigned long long v = strtoull(s, &end, 16);
  if (errno == ERANGE || end == s || *end != '\0' || v > UINT32_MAX) return -1;
  *out = (uint32_t)v;
  return 0;
}

static int hash_optional_file(const char* path, char out[65], char* err, size_t err_cap) {
  struct stat sb;
  if (stat(path, &sb) != 0) {
    if (errno == ENOENT) {
      snprintf(out, 65u, "none");
      return 0;
    }
    snprintf(err, err_cap, "stat(%s): %s", path, strerror(errno));
    return -1;
  }
  if (lq_sha256_file(path, NULL, out) != 0) {
    snprintf(err, err_cap, "sha256(%s) failed", path);
    return -1;
  }
  return 0;
}

int lq_compute_expected_meta(
    const char* src_dir, uint32_t experts, uint32_t hidden, uint32_t expert_width,
    uint32_t sign_seed, const uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS],
    const uint32_t w2_signs[LQ3P_MAX_W2_SIGN_WORDS],
    LqExpectedMeta* out, char* err, size_t err_cap) {
  memset(out, 0, sizeof(*out));
  out->experts = experts;
  out->hidden = hidden;
  out->expert_width = expert_width;
  out->sign_seed = sign_seed;

  LqSha256 sh;
  uint8_t dig[32];
  lq_sha256_init(&sh);
  lq_sha256_update(&sh, w13_signs, (size_t)(hidden / 32u) * sizeof(uint32_t));
  lq_sha256_final(&sh, dig);
  lq_sha256_hex(dig, out->w13_sign_bits_sha256);

  lq_sha256_init(&sh);
  lq_sha256_update(&sh, w2_signs, (size_t)(expert_width / 32u) * sizeof(uint32_t));
  lq_sha256_final(&sh, dig);
  lq_sha256_hex(dig, out->w2_sign_bits_sha256);

  char pbuf[4096];
  int n = snprintf(pbuf, sizeof(pbuf), "%s/config.json", src_dir);
  if (n < 0 || (size_t)n >= sizeof(pbuf)) { snprintf(err, err_cap, "src path too long"); return -1; }
  if (hash_optional_file(pbuf, out->source_config_sha256, err, err_cap) != 0) return -1;

  n = snprintf(pbuf, sizeof(pbuf), "%s/model.safetensors.index.json", src_dir);
  if (n < 0 || (size_t)n >= sizeof(pbuf)) { snprintf(err, err_cap, "src path too long"); return -1; }
  if (hash_optional_file(pbuf, out->source_index_sha256, err, err_cap) != 0) return -1;

  size_t src_len = strlen(src_dir);
  while (src_len > 1u && src_dir[src_len - 1u] == '/') src_len--;
  size_t slash = src_len;
  while (slash > 0u && src_dir[slash - 1u] != '/') slash--;
  size_t eo = 0u;
  for (size_t k = slash; k < src_len && eo + 1u < sizeof(out->source_model); ++k) {
    char c = src_dir[k];
    out->source_model[eo++] = ((unsigned char)c < 0x20u) ? '_' : c;
  }
  out->source_model[eo] = '\0';
  return 0;
}

static int parse_layer_obj(LqJScan* j, LqManifestLayer* out, char* err, size_t err_cap) {
  memset(out, 0, sizeof(*out));
  lq_j_ws(j);
  if (j->p >= j->n || j->s[j->p++] != '{') { snprintf(err, err_cap, "bad layer entry"); return -1; }
  unsigned seen = 0u;
  char fk[64];
  for (;;) {
    if (lq_j_str(j, fk, sizeof(fk)) != 0) { snprintf(err, err_cap, "bad layer key"); return -1; }
    lq_j_ws(j);
    if (j->p >= j->n || j->s[j->p++] != ':') { snprintf(err, err_cap, "expected :"); return -1; }
    if (strcmp(fk, "layer_idx") == 0) {
      if (seen & (1u << 0)) { snprintf(err, err_cap, "duplicate layer_idx key"); return -1; }
      uint64_t v = 0ull;
      if (lq_j_u64(j, &v) != 0 || v >= LQ_MAX_LAYERS) { snprintf(err, err_cap, "bad layer_idx"); return -1; }
      out->layer_idx = (uint32_t)v;
      seen |= 1u << 0;
    } else if (strcmp(fk, "filename") == 0) {
      if (seen & (1u << 1)) { snprintf(err, err_cap, "duplicate filename key"); return -1; }
      if (lq_j_str(j, out->filename, sizeof(out->filename)) != 0) { snprintf(err, err_cap, "bad filename"); return -1; }
      seen |= 1u << 1;
    } else if (strcmp(fk, "bytes") == 0) {
      if (seen & (1u << 2)) { snprintf(err, err_cap, "duplicate bytes key"); return -1; }
      if (lq_j_u64(j, &out->bytes) != 0) { snprintf(err, err_cap, "bad bytes"); return -1; }
      seen |= 1u << 2;
    } else if (strcmp(fk, "sha256") == 0) {
      if (seen & (1u << 3)) { snprintf(err, err_cap, "duplicate sha256 key"); return -1; }
      if (lq_j_str(j, out->sha256, sizeof(out->sha256)) != 0 || !is_hex64(out->sha256)) {
        snprintf(err, err_cap, "bad layer sha256");
        return -1;
      }
      seen |= 1u << 3;
    } else if (strcmp(fk, "source_sha256") == 0) {
      if (seen & (1u << 4)) { snprintf(err, err_cap, "duplicate source_sha256 key"); return -1; }
      if (lq_j_str(j, out->source_sha256, sizeof(out->source_sha256)) != 0 || !is_hex64(out->source_sha256)) {
        snprintf(err, err_cap, "bad layer source_sha256");
        return -1;
      }
      out->has_source_sha256 = 1;
      seen |= 1u << 4;
    } else {
      snprintf(err, err_cap, "unknown layer field %s", fk); return -1;
    }
    lq_j_ws(j);
    if (j->p >= j->n) { snprintf(err, err_cap, "truncated layer entry"); return -1; }
    if (j->s[j->p] == '}') { j->p++; break; }
    if (j->s[j->p++] != ',') { snprintf(err, err_cap, "expected , in layer"); return -1; }
  }
  if ((seen & 0x0Fu) != 0x0Fu) {
    snprintf(err, err_cap, "incomplete layer entry in manifest");
    return -1;
  }
  return 0;
}

int lq_manifest_read(const char* dst_dir, LqManifest* out, char* err, size_t err_cap) {
  memset(out, 0, sizeof(*out));
  char path[4096];
  int np = snprintf(path, sizeof(path), "%s/manifest.json", dst_dir);
  if (np < 0 || (size_t)np >= sizeof(path)) { snprintf(err, err_cap, "manifest path too long"); return -1; }

  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) {
    if (errno == ENOENT) { snprintf(err, err_cap, "missing %s", path); return 1; }
    snprintf(err, err_cap, "cannot open %s: %s", path, strerror(errno));
    return -1;
  }
  (void)lq_set_nocache(fd);
  struct stat sb;
  if (fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0 || sb.st_size > (4 * 1024 * 1024)) {
    close(fd);
    snprintf(err, err_cap, "invalid manifest size %s", path);
    return -1;
  }
  size_t len = (size_t)sb.st_size;
  char* txt = (char*)malloc(len + 1u);
  if (!txt) { close(fd); snprintf(err, err_cap, "OOM reading manifest"); return -1; }
  if (lq_pread_all(fd, txt, len, 0ull) != 0) {
    free(txt); close(fd); snprintf(err, err_cap, "read failed %s", path); return -1;
  }
  close(fd);
  txt[len] = '\0';

  LqJScan j = { txt, len, 0u };
  lq_j_ws(&j);
  if (j.p >= j.n || j.s[j.p++] != '{') { free(txt); snprintf(err, err_cap, "bad manifest json"); return -1; }

  unsigned req = 0u;
  unsigned seen_opt = 0u;
  uint8_t seen_layer[LQ_MAX_LAYERS] = {0};
  char fk[64], sval[65];
  for (;;) {
    if (lq_j_str(&j, fk, sizeof(fk)) != 0) { free(txt); snprintf(err, err_cap, "bad manifest key"); return -1; }
    lq_j_ws(&j);
    if (j.p >= j.n || j.s[j.p++] != ':') { free(txt); snprintf(err, err_cap, "expected :"); return -1; }
    if (strcmp(fk, "format") == 0) {
      if (req & (1u << 0)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->format, sizeof(out->format)) != 0) goto bad;
      req |= 1u << 0;
    } else if (strcmp(fk, "abi_version") == 0) {
      if (req & (1u << 1)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      uint64_t v = 0ull;
      if (lq_j_u64(&j, &v) != 0 || v > UINT32_MAX) goto bad;
      out->abi_version = (uint32_t)v;
      req |= 1u << 1;
    } else if (strcmp(fk, "source_model") == 0) {
      if (seen_opt & 1u) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->source_model, sizeof(out->source_model)) != 0) goto bad;
      seen_opt |= 1u;
    } else if (strcmp(fk, "source_config_sha256") == 0) {
      if (req & (1u << 2)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->source_config_sha256, sizeof(out->source_config_sha256)) != 0) goto bad;
      req |= 1u << 2;
    } else if (strcmp(fk, "source_index_sha256") == 0) {
      if (req & (1u << 3)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->source_index_sha256, sizeof(out->source_index_sha256)) != 0) goto bad;
      req |= 1u << 3;
    } else if (strcmp(fk, "experts") == 0) {
      if (req & (1u << 4)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      uint64_t v = 0ull;
      if (lq_j_u64(&j, &v) != 0 || v > UINT32_MAX) goto bad;
      out->experts = (uint32_t)v;
      req |= 1u << 4;
    } else if (strcmp(fk, "hidden") == 0) {
      if (req & (1u << 5)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      uint64_t v = 0ull;
      if (lq_j_u64(&j, &v) != 0 || v > UINT32_MAX) goto bad;
      out->hidden = (uint32_t)v;
      req |= 1u << 5;
    } else if (strcmp(fk, "expert_width") == 0) {
      if (req & (1u << 6)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      uint64_t v = 0ull;
      if (lq_j_u64(&j, &v) != 0 || v > UINT32_MAX) goto bad;
      out->expert_width = (uint32_t)v;
      req |= 1u << 6;
    } else if (strcmp(fk, "use_k_h128") == 0) {
      if (req & (1u << 7)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      uint64_t v = 0ull;
      if (lq_j_u64(&j, &v) != 0 || v > UINT32_MAX) goto bad;
      out->use_k_h128 = (uint32_t)v;
      req |= 1u << 7;
    } else if (strcmp(fk, "sign_seed") == 0) {
      if (req & (1u << 8)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, sval, sizeof(sval)) != 0 || parse_hex_u32(sval, &out->sign_seed) != 0) goto bad;
      req |= 1u << 8;
    } else if (strcmp(fk, "w13_sign_bits_sha256") == 0) {
      if (req & (1u << 9)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->w13_sign_bits_sha256, sizeof(out->w13_sign_bits_sha256)) != 0) goto bad;
      req |= 1u << 9;
    } else if (strcmp(fk, "w2_sign_bits_sha256") == 0) {
      if (req & (1u << 10)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      if (lq_j_str(&j, out->w2_sign_bits_sha256, sizeof(out->w2_sign_bits_sha256)) != 0) goto bad;
      req |= 1u << 10;
    } else if (strcmp(fk, "layers") == 0) {
      if (req & (1u << 11)) { snprintf(err, err_cap, "duplicate manifest key %s", fk); goto bad; }
      lq_j_ws(&j);
      if (j.p >= j.n || j.s[j.p++] != '[') goto bad;
      lq_j_ws(&j);
      if (j.p < j.n && j.s[j.p] == ']') { j.p++; }
      else {
        for (;;) {
          if (out->num_layers >= LQ_MAX_LAYERS) { free(txt); snprintf(err, err_cap, "too many layers"); return -1; }
          if (parse_layer_obj(&j, &out->layers[out->num_layers], err, err_cap) != 0) { free(txt); return -1; }
          uint32_t lidx = out->layers[out->num_layers].layer_idx;
          if (seen_layer[lidx]) { free(txt); snprintf(err, err_cap, "duplicate layer %u in manifest", lidx); return -1; }
          seen_layer[lidx] = 1u;
          out->num_layers++;
          lq_j_ws(&j);
          if (j.p >= j.n) goto bad;
          if (j.s[j.p] == ']') { j.p++; break; }
          if (j.s[j.p++] != ',') goto bad;
        }
      }
      req |= 1u << 11;
    } else {
      goto bad;
    }
    lq_j_ws(&j);
    if (j.p >= j.n) goto bad;
    if (j.s[j.p] == '}') { j.p++; break; }
    if (j.s[j.p++] != ',') goto bad;
  }
  lq_j_ws(&j);
  if (j.p != j.n || req != ((1u << 12) - 1u) || !out->num_layers ||
      (!is_hex64(out->source_config_sha256) && strcmp(out->source_config_sha256, "none")) ||
      (!is_hex64(out->source_index_sha256) && strcmp(out->source_index_sha256, "none")) ||
      !is_hex64(out->w13_sign_bits_sha256) || !is_hex64(out->w2_sign_bits_sha256)) goto bad;
  free(txt);
  // Validate canonical filename and geometry-derived byte length for EVERY stored layer entry.
  struct LaneQ3p0PackHeader lay_hdr;
  const int v2 = strcmp(out->format, "LQ26") == 0;
  const LqFormat fmt = lq_format(v2);
  if (strcmp(out->format, fmt.name) != 0 ||
      out->abi_version != fmt.version ||
      out->use_k_h128 != fmt.rotate ||
      lq_layout(v2, 0u, out->experts, out->hidden, out->expert_width, out->sign_seed, &lay_hdr) != 0) {
    snprintf(err, err_cap, "invalid manifest geometry");
    return -1;
  }
  for (uint32_t i = 0; i < out->num_layers; ++i) {
    char canon[32];
    snprintf(canon, sizeof(canon), "layer_%02u.%s", out->layers[i].layer_idx, fmt.ext);
    struct LaneQ3p0PackHeader expected = lay_hdr;
    if (strcmp(out->layers[i].filename, canon) != 0 || (v2 && !out->layers[i].has_source_sha256) ||
        lq_set_length(&expected, out->layers[i].bytes) != 0) {
      snprintf(err, err_cap, "noncanonical manifest entry for layer %02u", out->layers[i].layer_idx);
      return -1;
    }
  }
  return 0;

bad:
  free(txt);
  if (err[0] == '\0') snprintf(err, err_cap, "malformed manifest.json");
  return -1;
}

int lq_manifest_matches_meta(const LqManifest* m, const LqExpectedMeta* exp, char* err, size_t err_cap) {
  const LqFormat fmt = lq_format(exp->v2);
  if (strcmp(m->format, fmt.name) != 0 ||
      m->abi_version != fmt.version || m->use_k_h128 != fmt.rotate) {
    snprintf(err, err_cap, "manifest format/version mismatch");
    return -1;
  }
  if (m->experts != exp->experts || m->hidden != exp->hidden ||
      m->expert_width != exp->expert_width || m->sign_seed != exp->sign_seed) {
    snprintf(err, err_cap, "manifest geometry/seed mismatch");
    return -1;
  }
  if (strcmp(m->w13_sign_bits_sha256, exp->w13_sign_bits_sha256) != 0 ||
      strcmp(m->w2_sign_bits_sha256, exp->w2_sign_bits_sha256) != 0) {
    snprintf(err, err_cap, "manifest sign-bit digest mismatch");
    return -1;
  }
  if (strcmp(m->source_config_sha256, exp->source_config_sha256) != 0) {
    snprintf(err, err_cap, "manifest source_config_sha256 mismatch");
    return -1;
  }
  if (strcmp(m->source_index_sha256, exp->source_index_sha256) != 0) {
    snprintf(err, err_cap, "manifest source_index_sha256 mismatch");
    return -1;
  }
  return 0;
}

const LqManifestLayer* lq_manifest_find_layer(const LqManifest* m, uint32_t layer_idx) {
  if (!m) return NULL;
  for (uint32_t i = 0; i < m->num_layers; ++i) {
    if (m->layers[i].layer_idx == layer_idx) return &m->layers[i];
  }
  return NULL;
}

int lq_manifest_has_untouched(const LqManifest* m, const uint32_t* layers, uint32_t num_layers) {
  if (!m) return 0;
  for (uint32_t i = 0; i < m->num_layers; ++i) {
    int covered = 0;
    for (uint32_t j = 0; j < num_layers; ++j) {
      if (layers[j] == m->layers[i].layer_idx) { covered = 1; break; }
    }
    if (!covered) return 1;
  }
  return 0;
}

int lq_manifest_write(
    const char* dst_dir, const LqExpectedMeta* meta,
    const LqManifest* existing, int preserve_existing,
    const LqManifestLayer* updated, uint32_t num_updated,
    char* err, size_t err_cap) {
  LqManifestLayer merged[LQ_MAX_LAYERS];
  uint8_t present[LQ_MAX_LAYERS] = {0};
  if (preserve_existing && existing) {
    for (uint32_t i = 0; i < existing->num_layers; ++i) {
      uint32_t idx = existing->layers[i].layer_idx;
      if (idx < LQ_MAX_LAYERS) {
        merged[idx] = existing->layers[i];
        present[idx] = 1u;
      }
    }
  }
  for (uint32_t i = 0; i < num_updated; ++i) {
    uint32_t idx = updated[i].layer_idx;
    if (idx < LQ_MAX_LAYERS) {
      merged[idx] = updated[i];
      present[idx] = 1u;
    }
  }
  uint32_t out_indices[LQ_MAX_LAYERS];
  uint32_t out_count = 0u;
  for (uint32_t idx = 0; idx < LQ_MAX_LAYERS; ++idx) {
    if (present[idx]) out_indices[out_count++] = idx;
  }

  char esc_name[1024];
  size_t eo = 0u;
  for (size_t k = 0; meta->source_model[k] != '\0' && eo + 2u < sizeof(esc_name); ++k) {
    char c = meta->source_model[k];
    if (c == '"' || c == '\\') esc_name[eo++] = '\\';
    esc_name[eo++] = ((unsigned char)c < 0x20u) ? '_' : c;
  }
  esc_name[eo] = '\0';

  char tmp_path[4096], final_path[4096];
  snprintf(tmp_path, sizeof(tmp_path), "%s/.manifest.json.tmp.%d", dst_dir, (int)getpid());
  snprintf(final_path, sizeof(final_path), "%s/manifest.json", dst_dir);
  FILE* fp = fopen(tmp_path, "wbx");
  if (!fp) { snprintf(err, err_cap, "fopen(%s): %s", tmp_path, strerror(errno)); return -1; }

  const LqFormat fmt = lq_format(meta->v2);
  fprintf(fp,
      "{\n"
      "  \"format\": \"%s\",\n"
      "  \"abi_version\": %u,\n"
      "  \"source_model\": \"%s\",\n"
      "  \"source_config_sha256\": \"%s\",\n"
      "  \"source_index_sha256\": \"%s\",\n"
      "  \"experts\": %u,\n"
      "  \"hidden\": %u,\n"
      "  \"expert_width\": %u,\n"
      "  \"use_k_h128\": %u,\n"
      "  \"sign_seed\": \"0x%08x\",\n"
      "  \"w13_sign_bits_sha256\": \"%s\",\n"
      "  \"w2_sign_bits_sha256\": \"%s\",\n"
      "  \"layers\": [\n",
      fmt.name, fmt.version, esc_name, meta->source_config_sha256, meta->source_index_sha256,
      meta->experts, meta->hidden, meta->expert_width, fmt.rotate, meta->sign_seed,
      meta->w13_sign_bits_sha256, meta->w2_sign_bits_sha256);
  for (uint32_t i = 0; i < out_count; ++i) {
    const LqManifestLayer* ml = &merged[out_indices[i]];
    if (ml->has_source_sha256) {
      fprintf(fp,
          "    {\"layer_idx\": %u, \"filename\": \"%s\", \"bytes\": %llu, "
          "\"sha256\": \"%s\", \"source_sha256\": \"%s\"}%s\n",
          ml->layer_idx, ml->filename, (unsigned long long)ml->bytes,
          ml->sha256, ml->source_sha256, (i + 1u < out_count) ? "," : "");
    } else {
      fprintf(fp,
          "    {\"layer_idx\": %u, \"filename\": \"%s\", \"bytes\": %llu, \"sha256\": \"%s\"}%s\n",
          ml->layer_idx, ml->filename, (unsigned long long)ml->bytes,
          ml->sha256, (i + 1u < out_count) ? "," : "");
    }
  }
  fprintf(fp, "  ]\n}\n");

  int saved = 0;
  int io_err = ferror(fp) ? -1 : 0;
  if (io_err != 0) saved = EIO;
  if (io_err == 0 && fflush(fp) != 0) { io_err = -1; saved = errno; }
  if (io_err == 0 && fsync(fileno(fp)) != 0) { io_err = -1; saved = errno; }
  int close_rc = fclose(fp);
  if (close_rc != 0 && io_err == 0) { io_err = -1; saved = errno; }
  if (io_err != 0) {
    unlink(tmp_path);
    snprintf(err, err_cap, "manifest flush/fsync/close failed: %s", strerror(saved));
    return -1;
  }
  if (rename(tmp_path, final_path) != 0) {
    int saved = errno;
    unlink(tmp_path);
    snprintf(err, err_cap, "rename manifest failed: %s", strerror(saved));
    return -1;
  }
  if (lq_fsync_dir(dst_dir) != 0) {
    snprintf(err, err_cap, "fsync dir(%s) after manifest rename failed: %s", dst_dir, strerror(errno));
    return -1;
  }
  return 0;
}

// Each rename is atomic. Preserve old inodes until all layer names and the new
// manifest have synced. On a synchronous failure restore in reverse order.
int lq_publish(const LqSafeStore* store, const char* dst, const char* stage, const LqManifestLayer* layers,
               const uint8_t* staged, uint32_t count) {
  uint8_t saved[LQ_MAX_LAYERS + 1] = {0};
  uint8_t installed[LQ_MAX_LAYERS + 1] = {0};
  char final[4096], old[4096], next[4096];
  int failed = 0;
  for (uint32_t i = 0; i <= count; ++i) {
    if (i < count && !staged[i]) continue;
    const char* name = i == count ? "manifest.json" : layers[i].filename;
    snprintf(final, sizeof(final), "%s/%s", dst, name);
    snprintf(old, sizeof(old), "%s/old.%u", stage, i);
    snprintf(next, sizeof(next), "%s/%s", stage, name);
    struct stat st;
    if (lstat(final, &st) == 0) {
      if (!S_ISREG(st.st_mode) || st.st_nlink != 1) { errno = EINVAL; failed = 1; break; }
      for (size_t j = 0; j < store->num_inputs; ++j) {
        if (store->inputs[j].dev == st.st_dev && store->inputs[j].ino == st.st_ino) {
          fprintf(stderr, "ERROR refusing to replace a source inode at %s\n", final);
          errno = EINVAL;
          failed = 1;
          break;
        }
      }
      if (failed) break;
      if (link(final, old)) { failed = 1; break; }
      saved[i] = 1;
    } else if (errno != ENOENT) { failed = 1; break; }
    if (rename(next, final)) { failed = 1; break; }
    installed[i] = 1;
    if (lq_fsync_dir(dst)) { failed = 1; break; }
  }
  if (failed) fprintf(stderr, "ERROR publishing %s: %s\n", final, strerror(errno));
  for (int i = (int)count; i >= 0; --i) {
    snprintf(old, sizeof(old), "%s/old.%d", stage, i);
    if (failed && installed[i]) {
      const char* name = (uint32_t)i == count ? "manifest.json" : layers[i].filename;
      snprintf(final, sizeof(final), "%s/%s", dst, name);
      if (saved[i] ? rename(old, final) : unlink(final))
        fprintf(stderr, "ERROR restoring %s; inspect %s: %s\n", final, stage, strerror(errno));
    } else if (saved[i] && unlink(old)) {
      fprintf(stderr, "WARNING retaining backup %s: %s\n", old, strerror(errno));
    }
  }
  if (failed && lq_fsync_dir(dst)) fprintf(stderr, "ERROR syncing rollback: %s\n", strerror(errno));
  return failed;
}
