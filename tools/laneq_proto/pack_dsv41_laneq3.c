// Offline multithreaded 40-layer DeepSeek-V4.1 MXFP4 -> LQ3P v1 / LQ26 v2 pack builder.
// Encodes routed experts using the LaneQ codecs, verifies independent post-sync readback against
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
#include <sys/file.h>
#include <time.h>
#include <unistd.h>

#include "pack_dsv41_cli.h"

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

      if (h->version == LQ26_VERSION) {
        const uint64_t mat = h->w2_packed_size / h->experts;
        uint64_t off = m < 2 ? h->w13_packed_off + (2 * e + m) * mat : h->w2_packed_off + e * mat;
        if (lq26_write(ctx->out_fd, off, wbuf, sbuf, Ns[m], Ks[m], &ctx->digests[e], m)) {
          set_ctx_err(ctx, "LQ26 encode/write failed");
          goto done;
        }
        continue;
      }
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

static int run(PackOpts opt) {
  const char* ext = lq_format(opt.v2).ext;
  uint32_t w13_signs[LQ3P_MAX_W13_SIGN_WORDS] = {0}, w2_signs[LQ3P_MAX_W2_SIGN_WORDS] = {0};
  if (!opt.v2) laneq3p0_gen_global_signs(opt.hidden, opt.sign_seed, w13_signs);
  if (!opt.v2) laneq3p0_gen_global_signs(opt.expert_width, opt.sign_seed, w2_signs);

  char err[256] = {0};
  LqExpectedMeta exp_meta;
  if (lq_compute_expected_meta(opt.src_dir, opt.experts, opt.hidden, opt.expert_width,
                               opt.sign_seed, w13_signs, w2_signs, &exp_meta, err, sizeof(err)) != 0) {
    fprintf(stderr, "ERROR source metadata: %s\n", err);
    return 1;
  }

  exp_meta.v2 = opt.v2;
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
    if (lq_layout(opt.v2, opt.layers[0], opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) {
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
    printf("DRY-RUN OK: %s %u layers x %u experts (H=%u, W=%u, seed=0x%08x) -> %llu bytes/layer (%.2f GiB total)\n",
           opt.v2 ? "LQ26 minimum (plus residuals)" : "LQ3P", opt.num_layers, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed,
           (unsigned long long)hdr.total_file_bytes,
           (double)hdr.total_file_bytes * (double)opt.num_layers / (1024.0 * 1024.0 * 1024.0));
    lq_store_close(&store);
    return 0;
  }

  // The runtime rejects mixed packs, including unlisted layers left by interrupted builds.
  for (uint32_t i = 0; i < LQ_MAX_LAYERS; ++i) {
    char path[4096];
    struct stat sb;
    snprintf(path, sizeof(path), "%s/layer_%02u.%s", opt.dst_dir, i, lq_format(!opt.v2).ext);
    if (lstat(path, &sb) == 0 || errno != ENOENT) {
      fprintf(stderr, "ERROR: conflicting or inaccessible LaneQ layer %s in --dst\n", path);
      if (store_open) lq_store_close(&store);
      return 1;
    }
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
    if (strcmp(existing.format, lq_format(opt.v2).name) != 0) {
      fprintf(stderr, "ERROR: use a separate directory per LaneQ format\n");
      if (store_open) lq_store_close(&store);
      return 1;
    }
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
      if (lq_layout(opt.v2, L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) goto verify_fail;
      memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
      memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));

      char want_fn[64], final_path[4096], got_sha[65];
      snprintf(want_fn, sizeof(want_fn), "layer_%02u.%s", L, ext);
      snprintf(final_path, sizeof(final_path), "%s/%s", opt.dst_dir, want_fn);
      if (strcmp(ml->filename, want_fn) != 0 || lq_set_length(&hdr, ml->bytes) != 0) {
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

  // Confirm variable CSR lengths against the headers of layers a subset update would preserve.
  if (opt.v2 && manifest_meta_matches) {
    uint8_t selected[LQ_MAX_LAYERS] = {0};
    for (uint32_t i = 0; i < opt.num_layers; ++i) selected[opt.layers[i]] = 1;
    for (uint32_t i = 0; i < existing.num_layers; ++i) {
      const LqManifestLayer* ml = &existing.layers[i];
      if (selected[ml->layer_idx]) continue;
      char path[4096];
      snprintf(path, sizeof(path), "%s/%s", opt.dst_dir, ml->filename);
      struct LaneQ3p0PackHeader h;
      int fd = -1;
      if (!lq_layout(1, ml->layer_idx, opt.experts, opt.hidden, opt.expert_width, 0, &h) &&
          !lq_set_length(&h, ml->bytes)) fd = lq_open_layer(path, &h, err, sizeof(err));
      if (fd < 0) {
        fprintf(stderr, "ERROR preserving layer %02u: %s\n", ml->layer_idx, err);
        lq_store_close(&store);
        return 1;
      }
      close(fd);
    }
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
    if (lq_layout(opt.v2, L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr) != 0) {
      fprintf(stderr, "ERROR layout layer %u\n", L);
      lq_store_close(&store);
      return 1;
    }
    memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
    memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));
    snprintf(built[li].filename, sizeof(built[li].filename), "layer_%02u.%s", L, ext);
    built[li].layer_idx = L;
    built[li].bytes = hdr.total_file_bytes;

    if (opt.skip_existing && has_existing_manifest && manifest_meta_matches) {
      char final_path[4096];
      snprintf(final_path, sizeof(final_path), "%s/layer_%02u.%s", opt.dst_dir, L, ext);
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
          if (lq_set_length(&hdr, ml->bytes) != 0 || lq_verify_layer_file_strict(final_path, &hdr, NULL, ml->sha256, built[li].sha256, err, sizeof(err)) != 0) {
            fprintf(stderr, "ERROR corrupt existing layer %02u (refusing to bless): %s\n", L, err);
            lq_store_close(&store);
            return 1;
          }
          snprintf(built[li].source_sha256, sizeof(built[li].source_sha256), "%s", live_src);
          built[li].has_source_sha256 = 1;
          built[li].bytes = hdr.total_file_bytes;
          reused[li] = 1u;
          printf("[layer %02u] verified existing (%llu B, sha256=%.16s...)\n",
                 L, (unsigned long long)hdr.total_file_bytes, built[li].sha256);
          fflush(stdout);
        }
      }
    }
  }

  // Private same-filesystem staging. No predictable path may truncate an existing file.
  char stage[4096];
  snprintf(stage, sizeof(stage), "%s/.laneq.XXXXXX", opt.dst_dir);
  if (!mkdtemp(stage)) {
    fprintf(stderr, "ERROR creating staging directory: %s\n", strerror(errno));
    lq_store_close(&store);
    return 1;
  }
  for (uint32_t li = 0; li < opt.num_layers; ++li) {
    if (reused[li]) continue;
    uint32_t L = opt.layers[li];
    struct LaneQ3p0PackHeader hdr;
    (void)lq_layout(opt.v2, L, opt.experts, opt.hidden, opt.expert_width, opt.sign_seed, &hdr);
    memcpy(hdr.w13_sign_bits, w13_signs, sizeof(hdr.w13_sign_bits));
    memcpy(hdr.w2_sign_bits, w2_signs, sizeof(hdr.w2_sign_bits));

    char tmp_path[4096];
    snprintf(tmp_path, sizeof(tmp_path), "%s/%s", stage, built[li].filename);
    double t0 = now_sec();
    LqExpertDigests* digests = (LqExpertDigests*)calloc(opt.experts, sizeof(LqExpertDigests));
    if (!digests) { fprintf(stderr, "ERROR OOM digests\n"); goto build_fail; }

    int out_fd = open(tmp_path, O_RDWR | O_CREAT | O_EXCL, 0644);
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
    if (opt.v2) failed = lq26_finish(out_fd, &hdr, digests, failed);
    built[li].bytes = hdr.total_file_bytes;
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

  // Build and sync the manifest before changing any published filename.
  if (lq_manifest_write(stage, &exp_meta, &existing, has_existing_manifest && manifest_meta_matches,
                        built, opt.num_layers, err, sizeof(err)) != 0) {
    fprintf(stderr, "ERROR staging manifest.json: %s\n", err);
    goto build_fail;
  }
  if (lq_publish(&store, opt.dst_dir, stage, built, staged, opt.num_layers)) goto build_fail;
  rmdir(stage);
  lq_store_close(&store);
  printf("DONE: %u layers packed & SHA-256 verified in %.2fs -> %s/manifest.json\n",
         opt.num_layers, now_sec() - t_all, opt.dst_dir);
  return 0;

build_fail:
  for (uint32_t i = 0; i < opt.num_layers; ++i) {
    if (!staged[i]) continue;
    char tmp_path[4096];
    snprintf(tmp_path, sizeof(tmp_path), "%s/%s", stage, built[i].filename);
    unlink(tmp_path);
  }
  char staged_manifest[4096];
  snprintf(staged_manifest, sizeof(staged_manifest), "%s/manifest.json", stage);
  unlink(staged_manifest);
  rmdir(stage);
  lq_store_close(&store);
  return 1;
}

int pack_dsv41_run(int argc, char** argv) {
  PackOpts opt;
  if (lq_parse(argc, argv, &opt)) return 2;
  if (opt.dry_run || opt.verify_only) return run(opt);
  if (mkdir(opt.dst_dir, 0755) && errno != EEXIST) {
    fprintf(stderr, "ERROR creating destination: %s\n", strerror(errno));
    return 1;
  }
  // Serialize writers of this pack only, including manifest read/merge.
  int dir = open(opt.dst_dir, O_RDONLY | O_DIRECTORY);
  if (dir < 0 || flock(dir, LOCK_EX | LOCK_NB)) {
    fprintf(stderr, "ERROR locking destination: %s\n", strerror(errno));
    if (dir >= 0) close(dir);
    return 1;
  }
  int rc = run(opt);
  close(dir);
  return rc;
}

#ifndef PACK_DSV41_NO_MAIN
int main(int argc, char** argv) {
  return pack_dsv41_run(argc, argv);
}
#endif
