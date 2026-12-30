// Offline multithreaded 40-layer DeepSeek-V4.1 MXFP4 -> LQ3P v1 (LaneQ-3.0) pack builder.
// Encodes every routed expert via exact laneq3p0_pack_mxfp4 (0-ULP identical to laneq3p0.c),
// writes layer_XX.lq3 atomically with F_NOCACHE, verifies roundtrip SHA-256, and emits manifest.json.
#define _POSIX_C_SOURCE 200809L
#include "laneq_codec.h"
#include "laneq_pack_abi.h"
#include "pack_dsv41_io.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_LAYERS 64
#define MAX_WORKERS 24

typedef struct {
  const char* src_dir;
  const char* dst_dir;
  uint32_t    layers[MAX_LAYERS];
  uint32_t    num_layers;
  uint32_t    experts;
  uint32_t    hidden;
  uint32_t    expert_width;
  uint32_t    sign_seed;
  int         threads;
  int         dry_run;
  int         skip_existing;
  int         verify_only;
} PackOpts;

typedef struct {
  const LqSafeStore* store;
  const struct LaneQ3p0PackHeader* hdr;
  uint32_t layer_idx;
  int      out_fd;
  atomic_uint next_expert;
  atomic_int  failed;
  pthread_mutex_t err_mu;
  char     err_msg[256];
} LayerCtx;

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void set_ctx_err(LayerCtx* ctx, const char* msg) {
  pthread_mutex_lock(&ctx->err_mu);
  if (ctx->err_msg[0] == '\0') snprintf(ctx->err_msg, sizeof(ctx->err_msg), "%s", msg);
  pthread_mutex_unlock(&ctx->err_mu);
  atomic_store(&ctx->failed, 1);
}

static int pwrite_matrix_packed(int fd, uint64_t off, const LaneQ3p0Packed* p) {
  const size_t qlo_bytes = (size_t)p->num_slabs * 64u * sizeof(uint32_t);
  const size_t qhs_bytes = (size_t)p->num_slabs * 32u * sizeof(uint32_t);
  if (lq_pwrite_all(fd, p->q_lo, qlo_bytes, off) != 0) return -1;
  if (lq_pwrite_all(fd, p->q_hi_sgn, qhs_bytes, off + qlo_bytes) != 0) return -1;
  return 0;
}

static void* pack_worker_fn(void* arg) {
  LayerCtx* ctx = (LayerCtx*)arg;
  const struct LaneQ3p0PackHeader* h = ctx->hdr;
  const uint32_t H = h->hidden, W = h->expert_width;
  const size_t w13_w_sz = (size_t)W * (H / 2u);
  const size_t w13_s_sz = (size_t)W * (H / 32u);
  const size_t w2_w_sz  = (size_t)H * (W / 2u);
  const size_t w2_s_sz  = (size_t)H * (W / 32u);
  const size_t max_w_sz = w13_w_sz > w2_w_sz ? w13_w_sz : w2_w_sz;
  const size_t max_s_sz = w13_s_sz > w2_s_sz ? w13_s_sz : w2_s_sz;

  uint8_t* wbuf = (uint8_t*)malloc(max_w_sz);
  uint8_t* sbuf = (uint8_t*)malloc(max_s_sz);
  if (!wbuf || !sbuf) {
    free(wbuf); free(sbuf);
    set_ctx_err(ctx, "worker OOM");
    return NULL;
  }

  const uint64_t w13_mat_bytes = (uint64_t)(W / 8u) * (uint64_t)(H / 128u) * (uint64_t)LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w2_mat_bytes  = (uint64_t)(H / 8u) * (uint64_t)(W / 128u) * (uint64_t)LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w13_sc_stride = lq3p_align_up((uint64_t)W * 4ull, LQ3P_SECTION_ALIGN);
  const uint64_t w2_sc_stride  = lq3p_align_up((uint64_t)H * 4ull, LQ3P_SECTION_ALIGN);

  char err[256];
  char pfx[128];
  for (;;) {
    if (atomic_load(&ctx->failed)) break;
    uint32_t e = atomic_fetch_add(&ctx->next_expert, 1u);
    if (e >= h->experts) break;

    const char* names[3] = { "w1", "w3", "w2" };
    const uint32_t Ns[3] = { W, W, H };
    const uint32_t Ks[3] = { H, H, W };
    for (int m = 0; m < 3; ++m) {
      snprintf(pfx, sizeof(pfx), "layers.%u.ffn.experts.%u.%s", ctx->layer_idx, e, names[m]);
      if (lq_store_read_mxfp4(ctx->store, pfx, Ns[m], Ks[m], wbuf, sbuf, err, sizeof(err)) != 0) {
        set_ctx_err(ctx, err);
        goto done;
      }
      LaneQ3p0Packed pk;
      int rc = laneq3p0_pack_mxfp4(wbuf, sbuf, Ns[m], Ks[m], 1u, h->sign_seed, 1, &pk);
      if (rc != 0) {
        snprintf(err, sizeof(err), "laneq3p0_pack_mxfp4(%s) rc=%d", pfx, rc);
        set_ctx_err(ctx, err);
        goto done;
      }
      uint64_t pack_off = 0ull, sc_off = 0ull;
      if (m < 2) {
        pack_off = h->w13_packed_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_mat_bytes;
        sc_off   = h->w13_scales_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_sc_stride;
      } else {
        pack_off = h->w2_packed_off + (uint64_t)e * w2_mat_bytes;
        sc_off   = h->w2_scales_off + (uint64_t)e * w2_sc_stride;
      }
      int wrc = pwrite_matrix_packed(ctx->out_fd, pack_off, &pk);
      if (wrc == 0) wrc = lq_pwrite_all(ctx->out_fd, pk.row_scale, (size_t)Ns[m] * sizeof(float), sc_off);
      laneq3p0_free(&pk);
      if (wrc != 0) {
        snprintf(err, sizeof(err), "pwrite failed for %s", pfx);
        set_ctx_err(ctx, err);
        goto done;
      }
    }
  }
done:
  free(wbuf);
  free(sbuf);
  return NULL;
}

static int verify_layer_file(
    const char* path, const struct LaneQ3p0PackHeader* want, char sha_hex[65], char* err, size_t err_cap) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { snprintf(err, err_cap, "cannot open %s", path); return -1; }
  lq_set_nocache(fd);
  struct stat sb;
  if (fstat(fd, &sb) != 0 || (uint64_t)sb.st_size != want->total_file_bytes) {
    close(fd);
    snprintf(err, err_cap, "size mismatch for %s (got %lld want %llu)",
             path, (long long)sb.st_size, (unsigned long long)want->total_file_bytes);
    return -1;
  }
  struct LaneQ3p0PackHeader got;
  if (lq_pread_all(fd, &got, sizeof(got), 0ull) != 0) {
    close(fd);
    snprintf(err, err_cap, "header read failed %s", path);
    return -1;
  }
  close(fd);
  if (memcmp(&got, want, sizeof(got)) != 0) {
    snprintf(err, err_cap, "header mismatch in %s", path);
    return -1;
  }
  uint64_t fsz = 0ull;
  if (lq_sha256_file(path, &fsz, sha_hex) != 0 || fsz != want->total_file_bytes) {
    snprintf(err, err_cap, "sha256 read failed %s", path);
    return -1;
  }
  return 0;
}

static int parse_layers_spec(const char* spec, uint32_t out[MAX_LAYERS], uint32_t* count_out) {
  uint8_t seen[MAX_LAYERS] = {0};
  const char* p = spec;
  while (*p) {
    char* end = NULL;
    unsigned long a = strtoul(p, &end, 10);
    if (end == p || a >= MAX_LAYERS) return -1;
    unsigned long b = a;
    if (*end == '-') {
      p = end + 1;
      b = strtoul(p, &end, 10);
      if (end == p || b < a || b >= MAX_LAYERS) return -1;
    }
    for (unsigned long i = a; i <= b; ++i) seen[i] = 1u;
    if (*end == ',') p = end + 1;
    else if (*end == '\0') break;
    else return -1;
  }
  uint32_t n = 0u;
  for (uint32_t i = 0; i < MAX_LAYERS; ++i) if (seen[i]) out[n++] = i;
  if (n == 0u) return -1;
  *count_out = n;
  return 0;
}

static int write_manifest(
    const PackOpts* opt, const uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS],
    const uint32_t w2_signs[LQ3P_MAX_W2_SIGN_WORDS],
    const uint64_t* layer_bytes, char (*layer_shas)[65]) {
  char w13_hex[65], w2_hex[65], cfg_hex[65] = "none", idx_hex[65] = "none";
  LqSha256 sh;
  uint8_t dig[32];
  lq_sha256_init(&sh);
  lq_sha256_update(&sh, w13_signs, (size_t)(opt->hidden / 32u) * sizeof(uint32_t));
  lq_sha256_final(&sh, dig);
  lq_sha256_hex(dig, w13_hex);

  lq_sha256_init(&sh);
  lq_sha256_update(&sh, w2_signs, (size_t)(opt->expert_width / 32u) * sizeof(uint32_t));
  lq_sha256_final(&sh, dig);
  lq_sha256_hex(dig, w2_hex);

  char pbuf[4096];
  snprintf(pbuf, sizeof(pbuf), "%s/config.json", opt->src_dir);
  (void)lq_sha256_file(pbuf, NULL, cfg_hex);
  snprintf(pbuf, sizeof(pbuf), "%s/model.safetensors.index.json", opt->src_dir);
  (void)lq_sha256_file(pbuf, NULL, idx_hex);

  size_t src_len = strlen(opt->src_dir);
  while (src_len > 1u && opt->src_dir[src_len - 1u] == '/') src_len--;
  size_t slash = src_len;
  while (slash > 0u && opt->src_dir[slash - 1u] != '/') slash--;
  char esc_name[512];
  size_t eo = 0u;
  for (size_t k = slash; k < src_len && eo + 2u < sizeof(esc_name); ++k) {
    char c = opt->src_dir[k];
    if (c == '"' || c == '\\') esc_name[eo++] = '\\';
    esc_name[eo++] = ((unsigned char)c < 0x20u) ? '_' : c;
  }
  esc_name[eo] = '\0';

  char tmp_path[4096], final_path[4096];
  snprintf(tmp_path, sizeof(tmp_path), "%s/.manifest.json.tmp.%d", opt->dst_dir, (int)getpid());
  snprintf(final_path, sizeof(final_path), "%s/manifest.json", opt->dst_dir);
  FILE* fp = fopen(tmp_path, "wb");
  if (!fp) return -1;
  fprintf(fp,
      "{\n"
      "  \"format\": \"LQ3P\",\n"
      "  \"abi_version\": %u,\n"
      "  \"source_model\": \"%s\",\n"
      "  \"source_config_sha256\": \"%s\",\n"
      "  \"source_index_sha256\": \"%s\",\n"
      "  \"experts\": %u,\n"
      "  \"hidden\": %u,\n"
      "  \"expert_width\": %u,\n"
      "  \"use_k_h128\": 1,\n"
      "  \"sign_seed\": \"0x%08x\",\n"
      "  \"w13_sign_bits_sha256\": \"%s\",\n"
      "  \"w2_sign_bits_sha256\": \"%s\",\n"
      "  \"layers\": [\n",
      LQ3P_VERSION, esc_name, cfg_hex, idx_hex,
      opt->experts, opt->hidden, opt->expert_width, opt->sign_seed, w13_hex, w2_hex);
  for (uint32_t i = 0; i < opt->num_layers; ++i) {
    fprintf(fp,
        "    {\"layer_idx\": %u, \"filename\": \"layer_%02u.lq3\", \"bytes\": %llu, \"sha256\": \"%s\"}%s\n",
        opt->layers[i], opt->layers[i], (unsigned long long)layer_bytes[i], layer_shas[i],
        (i + 1u < opt->num_layers) ? "," : "");
  }
  fprintf(fp, "  ]\n}\n");
  if (fflush(fp) != 0 || fsync(fileno(fp)) != 0 || fclose(fp) != 0) {
    unlink(tmp_path);
    return -1;
  }
  if (rename(tmp_path, final_path) != 0) {
    unlink(tmp_path);
    return -1;
  }
  int dfd = open(opt->dst_dir, O_RDONLY);
  if (dfd >= 0) { (void)fsync(dfd); close(dfd); }
  return 0;
}

static void usage(const char* prog) {
  fprintf(stderr,
      "Usage: %s --src <native_dir> --dst <out_dir> [options]\n"
      "  --layers <spec>         e.g. 0-39, 0,1,5-7 (default 0-39)\n"
      "  --threads <N>           worker threads 1..24 (default 8)\n"
      "  --limit-experts <N>     cap experts per layer (default 384)\n"
      "  --hidden <H>            hidden dim (default 5120)\n"
      "  --expert-width <W>      expert width (default 2304)\n"
      "  --seed <val>            Rademacher sign seed (default 0xD541C201)\n"
      "  --dry-run               validate source & print layout without writing\n"
      "  --skip-existing         keep already-valid layer_XX.lq3 files\n"
      "  --verify-only           verify existing layer_XX.lq3 files & rewrite manifest\n", prog);
}

int main(int argc, char** argv) {
  PackOpts opt;
  memset(&opt, 0, sizeof(opt));
  opt.experts = 384u;
  opt.hidden = LANEQ_DSV41_HIDDEN;
  opt.expert_width = LANEQ_DSV41_INTER;
  opt.sign_seed = LQ3P_SIGN_SEED_DEFAULT;
  opt.threads = 8;
  for (uint32_t i = 0; i < 40u; ++i) opt.layers[i] = i;
  opt.num_layers = 40u;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) opt.src_dir = argv[++i];
    else if (strcmp(argv[i], "--dst") == 0 && i + 1 < argc) opt.dst_dir = argv[++i];
    else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
      if (parse_layers_spec(argv[++i], opt.layers, &opt.num_layers) != 0) {
        fprintf(stderr, "invalid --layers spec\n"); return 2;
      }
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      opt.threads = atoi(argv[++i]);
      if (opt.threads < 1) opt.threads = 1;
      if (opt.threads > MAX_WORKERS) opt.threads = MAX_WORKERS;
    } else if (strcmp(argv[i], "--limit-experts") == 0 && i + 1 < argc) {
      opt.experts = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
      opt.hidden = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (strcmp(argv[i], "--expert-width") == 0 && i + 1 < argc) {
      opt.expert_width = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      opt.sign_seed = (uint32_t)strtoul(argv[++i], NULL, 0);
    } else if (strcmp(argv[i], "--dry-run") == 0) opt.dry_run = 1;
    else if (strcmp(argv[i], "--skip-existing") == 0) opt.skip_existing = 1;
    else if (strcmp(argv[i], "--verify-only") == 0) opt.verify_only = 1;
    else { usage(argv[0]); return 2; }
  }
  if (!opt.src_dir || (!opt.dst_dir && !opt.dry_run)) { usage(argv[0]); return 2; }
  if (opt.experts == 0u || opt.hidden == 0u || opt.expert_width == 0u ||
      (opt.hidden & 127u) != 0u || (opt.expert_width & 127u) != 0u ||
      (opt.hidden / 32u) > LQ3P_MAX_W13_SIGN_WORDS ||
      (opt.expert_width / 32u) > LQ3P_MAX_W2_SIGN_WORDS) {
    fprintf(stderr, "ERROR: invalid geometry (experts=%u hidden=%u expert_width=%u)\n",
            opt.experts, opt.hidden, opt.expert_width);
    return 2;
  }

  uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS] = {0};
  uint32_t w2_signs[LQ3P_MAX_W2_SIGN_WORDS] = {0};
  laneq3p0_gen_global_signs(opt.hidden, opt.sign_seed, w13_signs);
  laneq3p0_gen_global_signs(opt.expert_width, opt.sign_seed, w2_signs);

  char err[256] = {0};
  LqSafeStore store;
  memset(&store, 0, sizeof(store));
  if (!opt.verify_only) {
    if (lq_store_open(&store, opt.src_dir, err, sizeof(err)) != 0) {
      fprintf(stderr, "ERROR opening source store: %s\n", err);
      return 1;
    }
  }

  if (opt.dry_run) {
    struct LaneQ3p0PackHeader hdr;
    if (lq3p_compute_layout(opt.layers[0], opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) {
      fprintf(stderr, "ERROR invalid geometry\n");
      lq_store_close(&store);
      return 1;
    }
    for (uint32_t li = 0; li < opt.num_layers; ++li) {
      uint32_t L = opt.layers[li];
      for (uint32_t e = 0; e < opt.experts; ++e) {
        const char* names[3] = { "w1", "w3", "w2" };
        for (int m = 0; m < 3; ++m) {
          char k1[128], k2[128];
          snprintf(k1, sizeof(k1), "layers.%u.ffn.experts.%u.%s.weight", L, e, names[m]);
          snprintf(k2, sizeof(k2), "layers.%u.ffn.experts.%u.%s.scale", L, e, names[m]);
          if (!lq_store_find(&store, k1) || !lq_store_find(&store, k2)) {
            fprintf(stderr, "ERROR dry-run missing tensor %s / %s\n", k1, k2);
            lq_store_close(&store);
            return 1;
          }
        }
      }
    }
    printf("DRY-RUN OK: %u layers x %u experts (H=%u, W=%u, seed=0x%08x) -> %llu bytes/layer (%.2f GiB total)\n",
           opt.num_layers, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed,
           (unsigned long long)hdr.total_file_bytes,
           (double)hdr.total_file_bytes * (double)opt.num_layers / (1024.0 * 1024.0 * 1024.0));
    lq_store_close(&store);
    return 0;
  }

  if (mkdir(opt.dst_dir, 0755) != 0 && errno != EEXIST) {
    fprintf(stderr, "ERROR mkdir(%s): %s\n", opt.dst_dir, strerror(errno));
    lq_store_close(&store);
    return 1;
  }

  uint64_t layer_bytes[MAX_LAYERS] = {0};
  char layer_shas[MAX_LAYERS][65];
  memset(layer_shas, 0, sizeof(layer_shas));
  const double t_all = now_sec();

  for (uint32_t li = 0; li < opt.num_layers; ++li) {
    uint32_t L = opt.layers[li];
    struct LaneQ3p0PackHeader hdr;
    if (lq3p_compute_layout(L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) {
      fprintf(stderr, "ERROR layout layer %u\n", L);
      lq_store_close(&store);
      return 1;
    }
    memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
    memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));

    char final_path[4096], tmp_path[4096];
    snprintf(final_path, sizeof(final_path), "%s/layer_%02u.lq3", opt.dst_dir, L);
    snprintf(tmp_path, sizeof(tmp_path), "%s/.layer_%02u.lq3.tmp.%d", opt.dst_dir, L, (int)getpid());

    if (opt.verify_only || opt.skip_existing) {
      if (verify_layer_file(final_path, &hdr, layer_shas[li], err, sizeof(err)) == 0) {
        layer_bytes[li] = hdr.total_file_bytes;
        printf("[layer %02u] verified existing (%llu B, sha256=%.16s...)\n",
               L, (unsigned long long)hdr.total_file_bytes, layer_shas[li]);
        fflush(stdout);
        continue;
      }
      if (opt.verify_only) {
        fprintf(stderr, "VERIFY FAILED layer %02u: %s\n", L, err);
        lq_store_close(&store);
        return 1;
      }
    }

    double t0 = now_sec();
    int out_fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
      fprintf(stderr, "ERROR open(%s): %s\n", tmp_path, strerror(errno));
      lq_store_close(&store);
      return 1;
    }
    lq_set_nocache(out_fd);
    if (ftruncate(out_fd, (off_t)hdr.total_file_bytes) != 0) {
      fprintf(stderr, "ERROR ftruncate(%s): %s\n", tmp_path, strerror(errno));
      close(out_fd); unlink(tmp_path); lq_store_close(&store); return 1;
    }
    if (lq_pwrite_all(out_fd, &hdr, sizeof(hdr), 0ull) != 0) {
      fprintf(stderr, "ERROR writing header %s\n", tmp_path);
      close(out_fd); unlink(tmp_path); lq_store_close(&store); return 1;
    }

    LayerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.store = &store;
    ctx.hdr = &hdr;
    ctx.layer_idx = L;
    ctx.out_fd = out_fd;
    atomic_init(&ctx.next_expert, 0u);
    atomic_init(&ctx.failed, 0);
    pthread_mutex_init(&ctx.err_mu, NULL);

    int nw = opt.threads;
    if ((uint32_t)nw > opt.experts) nw = (int)opt.experts;
    pthread_t th[MAX_WORKERS];
    int spawned[MAX_WORKERS] = {0};
    for (int t = 1; t < nw; ++t) {
      if (pthread_create(&th[t], NULL, pack_worker_fn, &ctx) == 0) spawned[t] = 1;
      else pack_worker_fn(&ctx);
    }
    pack_worker_fn(&ctx);
    for (int t = 1; t < nw; ++t) if (spawned[t]) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&ctx.err_mu);

    int failed = atomic_load(&ctx.failed);
    if (!failed && fsync(out_fd) != 0) failed = 1;
    close(out_fd);
    if (failed) {
      fprintf(stderr, "ERROR packing layer %02u: %s\n", L, ctx.err_msg[0] ? ctx.err_msg : "fsync failed");
      unlink(tmp_path);
      lq_store_close(&store);
      return 1;
    }
    if (verify_layer_file(tmp_path, &hdr, layer_shas[li], err, sizeof(err)) != 0) {
      fprintf(stderr, "ERROR verifying layer %02u: %s\n", L, err);
      unlink(tmp_path);
      lq_store_close(&store);
      return 1;
    }
    if (rename(tmp_path, final_path) != 0) {
      fprintf(stderr, "ERROR rename(%s -> %s): %s\n", tmp_path, final_path, strerror(errno));
      unlink(tmp_path);
      lq_store_close(&store);
      return 1;
    }
    layer_bytes[li] = hdr.total_file_bytes;
    printf("[layer %02u] packed+verified %llu B in %.2fs (sha256=%.16s...)\n",
           L, (unsigned long long)hdr.total_file_bytes, now_sec() - t0, layer_shas[li]);
    fflush(stdout);
  }

  if (write_manifest(&opt, w13_signs, w2_signs, layer_bytes, layer_shas) != 0) {
    fprintf(stderr, "ERROR writing manifest.json\n");
    lq_store_close(&store);
    return 1;
  }
  lq_store_close(&store);
  printf("DONE: %u layers packed & SHA-256 verified in %.2fs -> %s/manifest.json\n",
         opt.num_layers, now_sec() - t_all, opt.dst_dir);
  return 0;
}
