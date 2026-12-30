// Offline multithreaded 40-layer DeepSeek-V4.1 MXFP4 -> LQ3P v1 (LaneQ-3.0) pack builder.
// Encodes routed experts via laneq3p0_pack_mxfp4, verifies independent post-sync readback against
// in-memory digests & zero-padding, enforces read-only --verify-only & source-bound --skip-existing.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "laneq_codec.h"
#include "laneq_pack_abi.h"
#include "pack_dsv41_io.h"
#include "pack_dsv41_manifest.h"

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

#define MAX_WORKERS 24

typedef struct {
  const char* src_dir;
  const char* dst_dir;
  uint32_t    layers[LQ_MAX_LAYERS];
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
  LqExpertDigests* digests;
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

static int parse_u32_strict(const char* s, int base, uint32_t min_v, uint32_t max_v, uint32_t* out) {
  if (!s || s[0] == '\0' || s[0] < '0' || s[0] > '9') return -1;
  errno = 0;
  char* end = NULL;
  unsigned long long v = strtoull(s, &end, base);
  if (errno == ERANGE || end == s || *end != '\0' || v < min_v || v > max_v) return -1;
  *out = (uint32_t)v;
  return 0;
}

static int parse_layers_spec(const char* spec, uint32_t out[LQ_MAX_LAYERS], uint32_t* count_out) {
  uint8_t seen[LQ_MAX_LAYERS] = {0};
  const char* p = spec;
  if (!p || *p == '\0') return -1;
  while (*p) {
    if (*p < '0' || *p > '9') return -1;
    errno = 0;
    char* end = NULL;
    unsigned long long a = strtoull(p, &end, 10);
    if (errno == ERANGE || end == p || a >= LQ_MAX_LAYERS) return -1;
    unsigned long long b = a;
    if (*end == '-') {
      p = end + 1;
      if (*p < '0' || *p > '9') return -1;
      errno = 0;
      b = strtoull(p, &end, 10);
      if (errno == ERANGE || end == p || b < a || b >= LQ_MAX_LAYERS) return -1;
    }
    for (unsigned long long i = a; i <= b; ++i) seen[i] = 1u;
    if (*end == ',') {
      p = end + 1;
      if (*p == '\0') return -1;
    } else if (*end == '\0') break;
    else return -1;
  }
  uint32_t n = 0u;
  for (uint32_t i = 0; i < LQ_MAX_LAYERS; ++i) if (seen[i]) out[n++] = i;
  if (n == 0u) return -1;
  *count_out = n;
  return 0;
}

static int pwrite_matrix_packed(int fd, uint64_t off, const LaneQ3p0Packed* p, uint8_t dig_out[32]) {
  const size_t qlo_bytes = (size_t)p->num_slabs * 64u * sizeof(uint32_t);
  const size_t qhs_bytes = (size_t)p->num_slabs * 32u * sizeof(uint32_t);
  LqSha256 sh;
  lq_sha256_init(&sh);
  lq_sha256_update(&sh, p->q_lo, qlo_bytes);
  lq_sha256_update(&sh, p->q_hi_sgn, qhs_bytes);
  lq_sha256_final(&sh, dig_out);
  if (lq_pwrite_all(fd, p->q_lo, qlo_bytes, off) != 0) return -1;
  if (lq_pwrite_all(fd, p->q_hi_sgn, qhs_bytes, off + qlo_bytes) != 0) return -1;
  return 0;
}

static void* pack_worker_fn(void* arg) {
  LayerCtx* ctx = (LayerCtx*)arg;
  const struct LaneQ3p0PackHeader* h = ctx->hdr;
  const uint32_t H = h->hidden, W = h->expert_width;
  const size_t max_w_sz = ((size_t)W * (H / 2u) > (size_t)H * (W / 2u)) ? (size_t)W * (H / 2u) : (size_t)H * (W / 2u);
  const size_t max_s_sz = ((size_t)W * (H / 32u) > (size_t)H * (W / 32u)) ? (size_t)W * (H / 32u) : (size_t)H * (W / 32u);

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

  char err[256], pfx[128];
  for (;;) {
    if (atomic_load(&ctx->failed)) break;
    uint32_t e = atomic_fetch_add(&ctx->next_expert, 1u);
    if (e >= h->experts) break;

    LqSha256 src_sh;
    lq_sha256_init(&src_sh);
    const char* names[3] = { "w1", "w3", "w2" };
    const uint32_t Ns[3] = { W, W, H };
    const uint32_t Ks[3] = { H, H, W };
    const int p_slot[3]  = { 0, 1, 4 };
    const int s_slot[3]  = { 2, 3, 5 };

    for (int m = 0; m < 3; ++m) {
      snprintf(pfx, sizeof(pfx), "layers.%u.ffn.experts.%u.%s", ctx->layer_idx, e, names[m]);
      if (lq_store_read_mxfp4(ctx->store, pfx, Ns[m], Ks[m], wbuf, sbuf, err, sizeof(err)) != 0) {
        set_ctx_err(ctx, err);
        goto done;
      }
      lq_sha256_update(&src_sh, wbuf, (size_t)Ns[m] * (Ks[m] / 2u));
      lq_sha256_update(&src_sh, sbuf, (size_t)Ns[m] * (Ks[m] / 32u));

      LaneQ3p0Packed pk;
      int rc = laneq3p0_pack_mxfp4(wbuf, sbuf, Ns[m], Ks[m], 1u, h->sign_seed, 1, &pk);
      if (rc != 0) {
        snprintf(err, sizeof(err), "laneq3p0_pack_mxfp4(%s) rc=%d", pfx, rc);
        set_ctx_err(ctx, err);
        goto done;
      }
      uint64_t pack_off = (m < 2)
          ? (h->w13_packed_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_mat_bytes)
          : (h->w2_packed_off + (uint64_t)e * w2_mat_bytes);
      uint64_t sc_off = (m < 2)
          ? (h->w13_scales_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_sc_stride)
          : (h->w2_scales_off + (uint64_t)e * w2_sc_stride);

      LqSha256 sc_sh;
      lq_sha256_init(&sc_sh);
      lq_sha256_update(&sc_sh, pk.row_scale, (size_t)Ns[m] * sizeof(float));
      lq_sha256_final(&sc_sh, ctx->digests[e].out_dig[s_slot[m]]);

      int wrc = pwrite_matrix_packed(ctx->out_fd, pack_off, &pk, ctx->digests[e].out_dig[p_slot[m]]);
      if (wrc == 0) wrc = lq_pwrite_all(ctx->out_fd, pk.row_scale, (size_t)Ns[m] * sizeof(float), sc_off);
      laneq3p0_free(&pk);
      if (wrc != 0) {
        snprintf(err, sizeof(err), "pwrite failed for %s", pfx);
        set_ctx_err(ctx, err);
        goto done;
      }
    }
    lq_sha256_final(&src_sh, ctx->digests[e].src_dig);
  }
done:
  free(wbuf);
  free(sbuf);
  return NULL;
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
      "  --skip-existing         reuse verified source-bound layer_XX.lq3 files\n"
      "  --verify-only           read-only verify layer_XX.lq3 against manifest.json\n", prog);
}

int pack_dsv41_run(int argc, char** argv) {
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
    uint32_t tmp_u32 = 0u;
    if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) opt.src_dir = argv[++i];
    else if (strcmp(argv[i], "--dst") == 0 && i + 1 < argc) opt.dst_dir = argv[++i];
    else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
      if (parse_layers_spec(argv[++i], opt.layers, &opt.num_layers) != 0) {
        fprintf(stderr, "ERROR: invalid --layers spec\n"); return 2;
      }
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      if (parse_u32_strict(argv[++i], 10, 1u, MAX_WORKERS, &tmp_u32) != 0) {
        fprintf(stderr, "ERROR: invalid --threads (1..%d)\n", MAX_WORKERS); return 2;
      }
      opt.threads = (int)tmp_u32;
    } else if (strcmp(argv[i], "--limit-experts") == 0 && i + 1 < argc) {
      if (parse_u32_strict(argv[++i], 10, 1u, UINT32_MAX, &opt.experts) != 0) {
        fprintf(stderr, "ERROR: invalid --limit-experts\n"); return 2;
      }
    } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
      if (parse_u32_strict(argv[++i], 10, 128u, UINT32_MAX, &opt.hidden) != 0) {
        fprintf(stderr, "ERROR: invalid --hidden\n"); return 2;
      }
    } else if (strcmp(argv[i], "--expert-width") == 0 && i + 1 < argc) {
      if (parse_u32_strict(argv[++i], 10, 128u, UINT32_MAX, &opt.expert_width) != 0) {
        fprintf(stderr, "ERROR: invalid --expert-width\n"); return 2;
      }
    } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      if (parse_u32_strict(argv[++i], 0, 0u, UINT32_MAX, &opt.sign_seed) != 0) {
        fprintf(stderr, "ERROR: invalid --seed\n"); return 2;
      }
    } else if (strcmp(argv[i], "--dry-run") == 0) opt.dry_run = 1;
    else if (strcmp(argv[i], "--skip-existing") == 0) opt.skip_existing = 1;
    else if (strcmp(argv[i], "--verify-only") == 0) opt.verify_only = 1;
    else { usage(argv[0]); return 2; }
  }
  if (!opt.src_dir || (!opt.dst_dir && !opt.dry_run)) { usage(argv[0]); return 2; }
  if (opt.verify_only && opt.dry_run) { fprintf(stderr, "ERROR: --verify-only and --dry-run conflict\n"); return 2; }
  if ((opt.hidden & 127u) != 0u || (opt.expert_width & 127u) != 0u ||
      (opt.hidden / 32u) > LQ3P_MAX_W13_SIGN_WORDS || (opt.expert_width / 32u) > LQ3P_MAX_W2_SIGN_WORDS) {
    fprintf(stderr, "ERROR: invalid geometry (experts=%u hidden=%u expert_width=%u)\n",
            opt.experts, opt.hidden, opt.expert_width);
    return 2;
  }

  uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS] = {0}, w2_signs[LQ3P_MAX_W2_SIGN_WORDS] = {0};
  laneq3p0_gen_global_signs(opt.hidden, opt.sign_seed, w13_signs);
  laneq3p0_gen_global_signs(opt.expert_width, opt.sign_seed, w2_signs);

  char err[256] = {0};
  LqExpectedMeta exp_meta;
  if (lq_compute_expected_meta(opt.src_dir, opt.experts, opt.hidden, opt.expert_width,
                               opt.sign_seed, w13_signs, w2_signs, &exp_meta, err, sizeof(err)) != 0) {
    fprintf(stderr, "ERROR source metadata: %s\n", err);
    return 1;
  }

  LqSafeStore store;
  memset(&store, 0, sizeof(store));
  int store_open = 0;
  if (!opt.verify_only) {
    if (lq_store_open(&store, opt.src_dir, err, sizeof(err)) != 0) {
      fprintf(stderr, "ERROR opening source store: %s\n", err);
      return 1;
    }
    store_open = 1;
  }

  if (opt.dry_run) {
    struct LaneQ3p0PackHeader hdr;
    if (lq3p_compute_layout(opt.layers[0], opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) {
      fprintf(stderr, "ERROR invalid geometry\n");
      lq_store_close(&store);
      return 1;
    }
    const char* names[3] = { "w1", "w3", "w2" };
    const uint32_t Ns[3] = { opt.expert_width, opt.expert_width, opt.hidden };
    const uint32_t Ks[3] = { opt.hidden, opt.hidden, opt.expert_width };
    char pfx[128];
    for (uint32_t li = 0; li < opt.num_layers; ++li) {
      for (uint32_t e = 0; e < opt.experts; ++e) {
        for (int m = 0; m < 3; ++m) {
          snprintf(pfx, sizeof(pfx), "layers.%u.ffn.experts.%u.%s", opt.layers[li], e, names[m]);
          if (lq_store_validate_mxfp4(&store, pfx, Ns[m], Ks[m], NULL, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "ERROR dry-run validation: %s\n", err);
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

  LqManifest existing;
  int has_existing_manifest = 0;
  int manifest_meta_matches = 0;
  char meta_err[256] = {0};
  int mrc = lq_manifest_read(opt.dst_dir, &existing, err, sizeof(err));
  if (mrc < 0) {
    fprintf(stderr, "ERROR reading existing manifest: %s\n", err);
    if (store_open) lq_store_close(&store);
    return 1;
  }
  if (mrc == 0) {
    has_existing_manifest = 1;
    manifest_meta_matches = (lq_manifest_matches_meta(&existing, &exp_meta, meta_err, sizeof(meta_err)) == 0);
    if (opt.verify_only && !manifest_meta_matches) {
      fprintf(stderr, "VERIFY FAILED: %s\n", meta_err);
      return 1;
    }
    if (!opt.verify_only && !manifest_meta_matches &&
        lq_manifest_has_untouched(&existing, opt.layers, opt.num_layers)) {
      fprintf(stderr,
              "ERROR: existing manifest has untouched layers outside --layers while global metadata differs (%s); "
              "run a full rebuild covering all existing layers or use a fresh --dst directory\n",
              meta_err);
      if (store_open) lq_store_close(&store);
      return 1;
    }
  } else if (opt.verify_only) {
    fprintf(stderr, "VERIFY FAILED: %s\n", err);
    return 1;
  }

  if (opt.verify_only) {
    const double t_all = now_sec();
    for (uint32_t li = 0; li < opt.num_layers; ++li) {
      uint32_t L = opt.layers[li];
      const LqManifestLayer* ml = lq_manifest_find_layer(&existing, L);
      if (!ml) { fprintf(stderr, "VERIFY FAILED: layer %02u missing from manifest.json\n", L); goto verify_fail; }
      struct LaneQ3p0PackHeader hdr;
      if (lq3p_compute_layout(L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) goto verify_fail;
      memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
      memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));

      char want_fn[64], final_path[4096], got_sha[65];
      snprintf(want_fn, sizeof(want_fn), "layer_%02u.lq3", L);
      snprintf(final_path, sizeof(final_path), "%s/%s", opt.dst_dir, want_fn);
      if (strcmp(ml->filename, want_fn) != 0 || ml->bytes != hdr.total_file_bytes) {
        fprintf(stderr, "VERIFY FAILED: layer %02u manifest filename/bytes mismatch\n", L);
        goto verify_fail;
      }
      if (ml->has_source_sha256) {
        if (!store_open) {
          if (lq_store_open(&store, opt.src_dir, err, sizeof(err)) != 0) {
            fprintf(stderr, "VERIFY FAILED opening source store: %s\n", err);
            goto verify_fail;
          }
          store_open = 1;
        }
        char live_src[65];
        if (lq_compute_layer_source_sha256(&store, L, opt.experts, opt.hidden, opt.expert_width,
                                           live_src, err, sizeof(err)) != 0) {
          fprintf(stderr, "VERIFY FAILED source hash layer %02u: %s\n", L, err);
          goto verify_fail;
        }
        if (strcmp(live_src, ml->source_sha256) != 0) {
          fprintf(stderr, "VERIFY FAILED layer %02u: source weights changed since pack build\n", L);
          goto verify_fail;
        }
      }
      if (lq_verify_layer_file_strict(final_path, &hdr, NULL, ml->sha256, got_sha, err, sizeof(err)) != 0) {
        fprintf(stderr, "VERIFY FAILED layer %02u: %s\n", L, err);
        goto verify_fail;
      }
      printf("[layer %02u] verified read-only (%llu B, sha256=%.16s...)\n",
             L, (unsigned long long)hdr.total_file_bytes, got_sha);
      fflush(stdout);
    }
    if (store_open) lq_store_close(&store);
    printf("VERIFY OK: %u layers verified read-only in %.2fs\n", opt.num_layers, now_sec() - t_all);
    return 0;
verify_fail:
    if (store_open) lq_store_close(&store);
    return 1;
  }

  if (mkdir(opt.dst_dir, 0755) != 0 && errno != EEXIST) {
    fprintf(stderr, "ERROR mkdir(%s): %s\n", opt.dst_dir, strerror(errno));
    lq_store_close(&store);
    return 1;
  }

  LqManifestLayer built[LQ_MAX_LAYERS];
  memset(built, 0, sizeof(built));
  uint8_t reused[LQ_MAX_LAYERS] = {0};
  uint8_t staged[LQ_MAX_LAYERS] = {0};
  const double t_all = now_sec();

  // Phase 1: Preflight ALL selected --skip-existing reuse candidates BEFORE mutating any layer file.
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
    snprintf(built[li].filename, sizeof(built[li].filename), "layer_%02u.lq3", L);
    built[li].layer_idx = L;
    built[li].bytes = hdr.total_file_bytes;

    if (opt.skip_existing && has_existing_manifest && manifest_meta_matches) {
      char final_path[4096];
      snprintf(final_path, sizeof(final_path), "%s/layer_%02u.lq3", opt.dst_dir, L);
      const LqManifestLayer* ml = lq_manifest_find_layer(&existing, L);
      struct stat st_exist;
      if (ml && stat(final_path, &st_exist) == 0) {
        char live_src[65];
        if (lq_compute_layer_source_sha256(&store, L, opt.experts, opt.hidden, opt.expert_width,
                                           live_src, err, sizeof(err)) != 0) {
          fprintf(stderr, "ERROR hashing source layer %02u: %s\n", L, err);
          lq_store_close(&store);
          return 1;
        }
        if (ml->has_source_sha256 && strcmp(ml->source_sha256, live_src) == 0) {
          if (lq_verify_layer_file_strict(final_path, &hdr, NULL, ml->sha256, built[li].sha256, err, sizeof(err)) != 0) {
            fprintf(stderr, "ERROR corrupt existing layer %02u (refusing to bless): %s\n", L, err);
            lq_store_close(&store);
            return 1;
          }
          snprintf(built[li].source_sha256, sizeof(built[li].source_sha256), "%s", live_src);
          built[li].has_source_sha256 = 1;
          reused[li] = 1u;
          printf("[layer %02u] verified existing (%llu B, sha256=%.16s...)\n",
                 L, (unsigned long long)hdr.total_file_bytes, built[li].sha256);
          fflush(stdout);
        }
      }
    }
  }

  // Phase 2: Build & strictly verify all needed layers into staged .tmp files before publishing any.
  for (uint32_t li = 0; li < opt.num_layers; ++li) {
    if (reused[li]) continue;
    uint32_t L = opt.layers[li];
    struct LaneQ3p0PackHeader hdr;
    (void)lq3p_compute_layout(L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr);
    memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
    memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));

    char tmp_path[4096];
    snprintf(tmp_path, sizeof(tmp_path), "%s/.layer_%02u.lq3.tmp.%d", opt.dst_dir, L, (int)getpid());
    double t0 = now_sec();
    LqExpertDigests* digests = (LqExpertDigests*)calloc(opt.experts, sizeof(LqExpertDigests));
    if (!digests) { fprintf(stderr, "ERROR OOM digests\n"); goto build_fail; }

    int out_fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
      fprintf(stderr, "ERROR open(%s): %s\n", tmp_path, strerror(errno));
      free(digests); goto build_fail;
    }
    staged[li] = 1u;
    (void)lq_set_nocache(out_fd);
    if (ftruncate(out_fd, (off_t)hdr.total_file_bytes) != 0 ||
        lq_pwrite_all(out_fd, &hdr, sizeof(hdr), 0ull) != 0) {
      fprintf(stderr, "ERROR init output %s: %s\n", tmp_path, strerror(errno));
      close(out_fd); free(digests); goto build_fail;
    }

    LayerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.store = &store; ctx.hdr = &hdr; ctx.layer_idx = L; ctx.out_fd = out_fd; ctx.digests = digests;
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
    if (!failed && fsync(out_fd) != 0) {
      snprintf(ctx.err_msg, sizeof(ctx.err_msg), "fsync failed: %s", strerror(errno));
      failed = 1;
    }
    if (close(out_fd) != 0 && !failed) {
      snprintf(ctx.err_msg, sizeof(ctx.err_msg), "close failed: %s", strerror(errno));
      failed = 1;
    }
    if (failed) {
      fprintf(stderr, "ERROR packing layer %02u: %s\n", L, ctx.err_msg[0] ? ctx.err_msg : "pack failed");
      free(digests); goto build_fail;
    }

    LqSha256 lsrc;
    lq_sha256_init(&lsrc);
    for (uint32_t e = 0; e < opt.experts; ++e) lq_sha256_update(&lsrc, digests[e].src_dig, 32u);
    uint8_t lsrc_dig[32];
    lq_sha256_final(&lsrc, lsrc_dig);
    lq_sha256_hex(lsrc_dig, built[li].source_sha256);
    built[li].has_source_sha256 = 1;

    int vrc = lq_verify_layer_file_strict(tmp_path, &hdr, digests, NULL, built[li].sha256, err, sizeof(err));
    free(digests);
    if (vrc != 0) {
      fprintf(stderr, "ERROR verifying layer %02u: %s\n", L, err);
      goto build_fail;
    }
    printf("[layer %02u] packed+verified %llu B in %.2fs (sha256=%.16s...)\n",
           L, (unsigned long long)hdr.total_file_bytes, now_sec() - t0, built[li].sha256);
    fflush(stdout);
  }

  // Phase 3: Publish all verified staged layers atomically, then update manifest.json.
  for (uint32_t li = 0; li < opt.num_layers; ++li) {
    if (!staged[li]) continue;
    uint32_t L = opt.layers[li];
    char final_path[4096], tmp_path[4096];
    snprintf(final_path, sizeof(final_path), "%s/layer_%02u.lq3", opt.dst_dir, L);
    snprintf(tmp_path, sizeof(tmp_path), "%s/.layer_%02u.lq3.tmp.%d", opt.dst_dir, L, (int)getpid());
    if (rename(tmp_path, final_path) != 0) {
      fprintf(stderr, "ERROR rename(%s -> %s): %s\n", tmp_path, final_path, strerror(errno));
      goto build_fail;
    }
    staged[li] = 0u;
    if (lq_fsync_dir(opt.dst_dir) != 0) {
      fprintf(stderr, "ERROR fsync dir(%s) after layer %02u: %s\n", opt.dst_dir, L, strerror(errno));
      goto build_fail;
    }
  }

  if (lq_manifest_write(opt.dst_dir, &exp_meta, &existing, has_existing_manifest && manifest_meta_matches,
                        built, opt.num_layers, err, sizeof(err)) != 0) {
    fprintf(stderr, "ERROR writing manifest.json: %s\n", err);
    lq_store_close(&store);
    return 1;
  }
  lq_store_close(&store);
  printf("DONE: %u layers packed & SHA-256 verified in %.2fs -> %s/manifest.json\n",
         opt.num_layers, now_sec() - t_all, opt.dst_dir);
  return 0;

build_fail:
  for (uint32_t i = 0; i < opt.num_layers; ++i) {
    if (!staged[i]) continue;
    char tmp_path[4096];
    snprintf(tmp_path, sizeof(tmp_path), "%s/.layer_%02u.lq3.tmp.%d", opt.dst_dir, opt.layers[i], (int)getpid());
    unlink(tmp_path);
  }
  lq_store_close(&store);
  return 1;
}

#ifndef PACK_DSV41_NO_MAIN
int main(int argc, char** argv) {
  return pack_dsv41_run(argc, argv);
}
#endif
