// Pure-CPU roundtrip & adversarial regression suite for LQ3P v1 and LQ26 v2 and pack_dsv41_laneq3.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "../laneq_codec.h"
#include "../laneq_pack_abi.h"
#include "../pack_dsv41_io.h"
#include "../pack_dsv41_manifest.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern int pack_dsv41_run(int argc, char** argv);

static uint64_t rng_next(uint64_t* s) {
  uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (*s = x);
}

static int run_cmd_rc(const char* cmd) {
  int st = system(cmd);
  if (st < 0 || !WIFEXITED(st)) return -1;
  return WEXITSTATUS(st);
}

static void die(const char* msg) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }

static void write_text(const char* path, const char* txt) {
  FILE* f = fopen(path, "wb");
  if (!f) die("fopen write_text");
  if (fwrite(txt, 1u, strlen(txt), f) != strlen(txt) || fclose(f) != 0) die("write_text");
}

static void check_sha256_nist(void) {
  LqSha256 ctx; uint8_t dig[32]; char hex[65];
  lq_sha256_init(&ctx);
  lq_sha256_update(&ctx, "abc", 3u);
  lq_sha256_final(&ctx, dig);
  lq_sha256_hex(dig, hex);
  if (strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0) die("SHA-256 NIST");
}

typedef struct {
  uint32_t num_layers;
  uint32_t E, H, W;
  int      fill_w1_0x33;
  int      fill_l1_w1_0x33;
  int      bad_shape_w1;      // [W/2, H] instead of [W, H/2] (same byte length!)
  int      wrap_scale_offset; // data_offsets [2^64-513, 2^64-1] on L0 e0 w1.scale
  int      split_b_reverse;   // 0=single shard, 1=A+B forward map, 2=A+B reversed map
  int      overlap_w3_mode;   // 1=exact dup, 2=partial overlap, 3=aliased ./shardA dup, 4=declared attn.q overlap
} SynthCfg;

static void write_shard_file(const char* path, const char* hdr_json, const uint8_t* data, size_t data_len) {
  FILE* f = fopen(path, "wb");
  if (!f) die("fopen shard");
  uint64_t hlen = (uint64_t)strlen(hdr_json);
  if (fwrite(&hlen, 8u, 1u, f) != 1u || fwrite(hdr_json, 1u, (size_t)hlen, f) != (size_t)hlen ||
      (data_len > 0u && fwrite(data, 1u, data_len, f) != data_len) || fclose(f) != 0) die("write shard");
}

static void write_synth(
    const char* src_dir, const SynthCfg* cfg,
    uint8_t** w1_l0, uint8_t** s1_l0, uint8_t** w3_l0, uint8_t** s3_l0, uint8_t** w2_l0, uint8_t** s2_l0) {
  const uint32_t E = cfg->E, H = cfg->H, W = cfg->W;
  const size_t w13_w = (size_t)W * (H / 2u), w13_s = (size_t)W * (H / 32u);
  const size_t w2_w  = (size_t)H * (W / 2u), w2_s  = (size_t)H * (W / 32u);
  uint64_t rng = 0xCAFEBABE12345678ull;

  char* hdr_json = (char*)malloc(131072u);
  char* idx_json = (char*)malloc(131072u);
  char* idx_keys[256];
  char* idx_vals[256];
  size_t n_idx = 0u;
  size_t hp = (size_t)snprintf(hdr_json, 131072u, "{");
  size_t total_data = (size_t)cfg->num_layers * (size_t)E * (2u * (w13_w + w13_s) + (w2_w + w2_s));
  uint8_t* data = (uint8_t*)malloc(total_data);
  if (!hdr_json || !idx_json || !data) die("OOM synth");

  uint64_t cur = 0ull, w1_l0_off0 = 0ull, w1_l0_wb = 0ull;
  int first = 1;
  uint8_t* b_w1 = NULL;
  for (uint32_t L = 0; L < cfg->num_layers; ++L) {
    for (uint32_t e = 0; e < E; ++e) {
      const char* mnames[3] = { "w1", "w3", "w2" };
      const uint32_t Ns[3] = { W, W, H };
      const uint32_t Ks[3] = { H, H, W };
      for (int m = 0; m < 3; ++m) {
        size_t wb = (size_t)Ns[m] * (Ks[m] / 2u);
        size_t sb = (size_t)Ns[m] * (Ks[m] / 32u);
        uint8_t* wtmp = (uint8_t*)malloc(wb);
        uint8_t* stmp = (uint8_t*)malloc(sb);
        for (size_t i = 0; i < wb; ++i) wtmp[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
        for (size_t i = 0; i < sb; ++i) stmp[i] = (uint8_t)(120u + (rng_next(&rng) & 7u));
        if (cfg->fill_w1_0x33 && L == 0u && e == 0u && m == 0) memset(wtmp, 0x33, wb);
        if (cfg->fill_l1_w1_0x33 && L == 1u && e == 0u && m == 0) memset(wtmp, 0x33, wb);
        if (L == 0u && w1_l0) {
          if (m == 0) { w1_l0[e] = wtmp; s1_l0[e] = stmp; }
          else if (m == 1) { w3_l0[e] = wtmp; s3_l0[e] = stmp; }
          else { w2_l0[e] = wtmp; s2_l0[e] = stmp; }
        }
        char kw[128], ks[128];
        snprintf(kw, sizeof(kw), "layers.%u.ffn.experts.%u.%s.weight", L, e, mnames[m]);
        snprintf(ks, sizeof(ks), "layers.%u.ffn.experts.%u.%s.scale", L, e, mnames[m]);

        uint32_t sh0 = Ns[m], sh1 = Ks[m] / 2u;
        if (cfg->bad_shape_w1 && L == 0u && e == 0u && m == 0) { sh0 = Ns[m] / 2u; sh1 = Ks[m]; }
        if (L == 0u && e == 0u && m == 0) { w1_l0_off0 = cur; w1_l0_wb = wb; }
        uint64_t wo0 = cur, wo1 = cur + wb;
        if ((cfg->overlap_w3_mode == 1 || cfg->overlap_w3_mode == 3) && L == 0u && e == 0u && m == 1) {
          wo0 = w1_l0_off0; wo1 = w1_l0_off0 + w1_l0_wb;
        } else if (cfg->overlap_w3_mode == 2 && L == 0u && e == 0u && m == 1) {
          wo0 = w1_l0_off0 + w1_l0_wb / 2u; wo1 = wo0 + wb;
        }
        memcpy(data + cur, wtmp, wb);
        hp += (size_t)snprintf(hdr_json + hp, 131072u - hp,
            "%s\"%s\":{\"dtype\":\"I8\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
            first ? "" : ",", kw, sh0, sh1, (unsigned long long)wo0, (unsigned long long)wo1);
        first = 0;
        cur += wb;

        const int is_b = (cfg->split_b_reverse != 0 && L == 0u && e == 0u && m == 0);
        const char* w_shard = is_b ? "shardB.safetensors"
            : ((cfg->overlap_w3_mode == 3 && L == 0u && e == 0u && m == 1) ? "./shardA.safetensors" : "shardA.safetensors");
        idx_keys[n_idx] = strdup(kw);
        idx_vals[n_idx] = strdup(w_shard);
        n_idx++;
        if (is_b) {
          b_w1 = (uint8_t*)malloc(wb);
          memset(b_w1, 0x33, wb);
        }

        memcpy(data + cur, stmp, sb);
        uint64_t so0 = cur, so1 = cur + sb;
        if (cfg->wrap_scale_offset && L == 0u && e == 0u && m == 0) {
          so0 = UINT64_MAX - (uint64_t)sb;
          so1 = UINT64_MAX;
        }
        hp += (size_t)snprintf(hdr_json + hp, 131072u - hp,
            ",\"%s\":{\"dtype\":\"F8_E8M0\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
            ks, Ns[m], Ks[m] / 32u, (unsigned long long)so0, (unsigned long long)so1);
        cur += sb;

        idx_keys[n_idx] = strdup(ks);
        idx_vals[n_idx] = strdup("shardA.safetensors");
        n_idx++;

        if (!(L == 0u && w1_l0)) { free(wtmp); free(stmp); }
      }
    }
  }
  if (cfg->overlap_w3_mode == 4) {
    hp += (size_t)snprintf(hdr_json + hp, 131072u - hp,
        ",\"layers.0.attn.q.weight\":{\"dtype\":\"I8\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
        W, H / 2u, (unsigned long long)w1_l0_off0, (unsigned long long)(w1_l0_off0 + w1_l0_wb));
    idx_keys[n_idx] = strdup("layers.0.attn.q.weight");
    idx_vals[n_idx] = strdup("shardA.safetensors");
    n_idx++;
  }
  snprintf(hdr_json + hp, 131072u - hp, "}");

  size_t ip = (size_t)snprintf(idx_json, 131072u, "{\"weight_map\":{");
  for (size_t i = 0; i < n_idx; ++i) {
    size_t k = (cfg->split_b_reverse == 2) ? (n_idx - 1u - i) : i;
    ip += (size_t)snprintf(idx_json + ip, 131072u - ip, "%s\"%s\":\"%s\"",
        i ? "," : "", idx_keys[k], idx_vals[k]);
  }
  snprintf(idx_json + ip, 131072u - ip, "}}");
  for (size_t i = 0; i < n_idx; ++i) { free(idx_keys[i]); free(idx_vals[i]); }

  char path[4096];
  snprintf(path, sizeof(path), "%s/shardA.safetensors", src_dir);
  write_shard_file(path, hdr_json, data, total_data);
  if (cfg->split_b_reverse != 0) {
    char bhdr[512];
    snprintf(bhdr, sizeof(bhdr),
        "{\"layers.0.ffn.experts.0.w1.weight\":{\"dtype\":\"I8\",\"shape\":[%u,%u],\"data_offsets\":[0,%zu]}}",
        W, H / 2u, w13_w);
    snprintf(path, sizeof(path), "%s/shardB.safetensors", src_dir);
    write_shard_file(path, bhdr, b_w1, w13_w);
    free(b_w1);
  }
  snprintf(path, sizeof(path), "%s/model.safetensors.index.json", src_dir);
  write_text(path, idx_json);
  snprintf(path, sizeof(path), "%s/config.json", src_dir);
  write_text(path, "{\"model_type\":\"deepseek_v41\",\"hidden_size\":256}\n");
  free(hdr_json); free(idx_json); free(data);
}

static int g_dir_sync_calls = 0;
static int g_dir_sync_fail_on = 0;
static int mock_dir_sync(const char* dir) {
  (void)dir;
  g_dir_sync_calls++;
  if (g_dir_sync_calls == g_dir_sync_fail_on) { errno = EIO; return -1; }
  return 0;
}

static void check_roundtrip_and_p1(const char* cli, const char* tmp) {
  char src[4096], dst[4096], fresh[4096], cmd[4096], lq0[4096], man[4096], cfgp[4096];
  snprintf(src, sizeof(src), "%s/p1_src", tmp);
  snprintf(dst, sizeof(dst), "%s/p1_dst", tmp);
  snprintf(fresh, sizeof(fresh), "%s/p1_fresh", tmp);
  mkdir(src, 0755);

  const uint32_t E = 2u, H = 256u, W = 128u;
  SynthCfg sc = { .num_layers = 2u, .E = E, .H = H, .W = W };
  uint8_t *w1[2], *s1[2], *w3[2], *s3[2], *w2[2], *s2[2];
  write_synth(src, &sc, w1, s1, w3, s3, w2, s2);

  // Dry-run + pack layers 0,1.
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0-1 --limit-experts %u --hidden %u --expert-width %u --dry-run >/dev/null", cli, src, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("dry-run");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0-1 --limit-experts %u --hidden %u --expert-width %u --threads 2 >/dev/null", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("pack layers 0-1");

  // 0-ULP check on layer 0 + F_NOCACHE check on regular file.
  snprintf(lq0, sizeof(lq0), "%s/layer_00.lq3", dst);
  int fd = open(lq0, O_RDONLY);
  if (fd < 0 || lq_set_nocache(fd) != 0) die("open/F_NOCACHE lq0");
  struct LaneQ3p0PackHeader hdr;
  if (lq_pread_all(fd, &hdr, sizeof(hdr), 0ull) != 0 || memcmp(hdr.magic, "LQ3P", 4) != 0) die("read hdr");
  const uint64_t w13_mat = (uint64_t)(W / 8u) * (uint64_t)(H / 128u) * LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w2_mat  = (uint64_t)(H / 8u) * (uint64_t)(W / 128u) * LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w13_sc  = lq3p_align_up((uint64_t)W * 4ull, LQ3P_SECTION_ALIGN);
  const uint64_t w2_sc   = lq3p_align_up((uint64_t)H * 4ull, LQ3P_SECTION_ALIGN);
  for (uint32_t e = 0; e < E; ++e) {
    uint8_t* ws[3] = { w1[e], w3[e], w2[e] };
    uint8_t* ss[3] = { s1[e], s3[e], s2[e] };
    uint32_t Ns[3] = { W, W, H }, Ks[3] = { H, H, W };
    for (int m = 0; m < 3; ++m) {
      LaneQ3p0Packed ref;
      if (laneq3p0_pack_mxfp4(ws[m], ss[m], Ns[m], Ks[m], 1u, LQ3P_SIGN_SEED_DEFAULT, 1, &ref) != 0) die("ref pack");
      uint64_t poff = (m < 2) ? (hdr.w13_packed_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_mat)
                              : (hdr.w2_packed_off + (uint64_t)e * w2_mat);
      uint64_t soff = (m < 2) ? (hdr.w13_scales_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_sc)
                              : (hdr.w2_scales_off + (uint64_t)e * w2_sc);
      size_t qlo_b = (size_t)ref.num_slabs * 256u, qhs_b = (size_t)ref.num_slabs * 128u, sc_b = (size_t)Ns[m] * 4u;
      uint8_t *glo = (uint8_t*)malloc(qlo_b), *ghs = (uint8_t*)malloc(qhs_b);
      float* gsc = (float*)malloc(sc_b);
      if (lq_pread_all(fd, glo, qlo_b, poff) != 0 || lq_pread_all(fd, ghs, qhs_b, poff + qlo_b) != 0 ||
          lq_pread_all(fd, gsc, sc_b, soff) != 0) die("pread payload");
      if (memcmp(glo, ref.q_lo, qlo_b) != 0 || memcmp(ghs, ref.q_hi_sgn, qhs_b) != 0 || memcmp(gsc, ref.row_scale, sc_b) != 0)
        die("0-ULP mismatch");
      free(glo); free(ghs); free(gsc); laneq3p0_free(&ref);
    }
    free(w1[e]); free(s1[e]); free(w3[e]); free(s3[e]); free(w2[e]); free(s2[e]);
  }
  close(fd);

  // Record original manifest SHA; verify --verify-only passes and never mutates manifest.json.
  snprintf(man, sizeof(man), "%s/manifest.json", dst);
  char man_sha_orig[65], man_sha_after[65];
  if (lq_sha256_file(man, NULL, man_sha_orig) != 0) die("sha manifest orig");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0-1 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("verify-only intact");
  if (lq_sha256_file(man, NULL, man_sha_after) != 0 || strcmp(man_sha_orig, man_sha_after) != 0)
    die("verify-only mutated manifest.json");

  // P1(a): Flip bit 0 of payload byte 16384 -> BOTH --verify-only AND --skip-existing MUST FAIL and leave manifest unchanged!
  fd = open(lq0, O_RDWR);
  uint8_t b16k = 0u;
  if (fd < 0 || lq_pread_all(fd, &b16k, 1u, 16384ull) != 0) die("read 16384");
  b16k ^= 1u;
  if (lq_pwrite_all(fd, &b16k, 1u, 16384ull) != 0) die("flip 16384");
  close(fd);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null 2>&1", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P1: verify-only blessed payload bit-flip");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --skip-existing >/dev/null 2>&1", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P1: skip-existing blessed payload bit-flip");
  if (lq_sha256_file(man, NULL, man_sha_after) != 0 || strcmp(man_sha_orig, man_sha_after) != 0)
    die("P1: corrupt check mutated manifest.json");
  // Restore bit 0.
  fd = open(lq0, O_RDWR); b16k ^= 1u; (void)lq_pwrite_all(fd, &b16k, 1u, 16384ull); close(fd);

  // P1(b): Subset --layers 1 preserves layer 0 in manifest.json.
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 1 --limit-experts %u --hidden %u --expert-width %u >/dev/null", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("subset pack layer 1");
  LqManifest m_sub; char merr[256] = {0};
  if (lq_manifest_read(dst, &m_sub, merr, sizeof(merr)) != 0 || m_sub.num_layers != 2u ||
      !lq_manifest_find_layer(&m_sub, 0u) || !lq_manifest_find_layer(&m_sub, 1u))
    die("P1: subset --layers dropped unrelated layer from manifest");

  // P1(c): Change config.json -> --verify-only MUST FAIL and NOT relabel manifest.json!
  if (lq_sha256_file(man, NULL, man_sha_orig) != 0) die("sha man before cfg");
  snprintf(cfgp, sizeof(cfgp), "%s/config.json", src);
  write_text(cfgp, "{\"model_type\":\"deepseek_v41\",\"hidden_size\":999}\n");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null 2>&1", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P1: verify-only accepted changed config.json");
  if (lq_sha256_file(man, NULL, man_sha_after) != 0 || strcmp(man_sha_orig, man_sha_after) != 0)
    die("P1: verify-only relabeled manifest on changed config.json");
  write_text(cfgp, "{\"model_type\":\"deepseek_v41\",\"hidden_size\":256}\n");

  // P1(d): Change source weights to 0x33 with IDENTICAL metadata -> --skip-existing rebuilds to fresh SHA!
  SynthCfg sc33 = sc; sc33.fill_w1_0x33 = 1;
  write_synth(src, &sc33, NULL, NULL, NULL, NULL, NULL, NULL);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null 2>&1", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P1: verify-only missed changed source weights");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --skip-existing >/dev/null", cli, src, dst, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("P1: skip-existing rebuild on changed source failed");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u >/dev/null", cli, src, fresh, E, H, W);
  if (run_cmd_rc(cmd) != 0) die("fresh build for 0x33 comparison");
  char sha_skip[65], sha_fresh[65], lq_fresh[4096];
  snprintf(lq_fresh, sizeof(lq_fresh), "%s/layer_00.lq3", fresh);
  if (lq_sha256_file(lq0, NULL, sha_skip) != 0 || lq_sha256_file(lq_fresh, NULL, sha_fresh) != 0 ||
      strcmp(sha_skip, sha_fresh) != 0) die("P1: skip-existing retained stale weights instead of fresh 0x33 build");
}

static void check_p2_and_p3(const char* cli, const char* tmp) {
  const uint32_t E = 1u, H = 256u, W = 128u;
  char src[4096], dst1[4096], dst2[4096], cmd[4096];

  // P2(2): Wrapped data_offsets [2^64-513, 2^64-1] rejected in BOTH --dry-run and real build.
  snprintf(src, sizeof(src), "%s/wrap_src", tmp); mkdir(src, 0755);
  snprintf(dst1, sizeof(dst1), "%s/wrap_dst", tmp);
  SynthCfg sw = { .num_layers = 1u, .E = E, .H = H, .W = W, .wrap_scale_offset = 1 };
  write_synth(src, &sw, NULL, NULL, NULL, NULL, NULL, NULL);
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --dry-run >/dev/null 2>&1", cli, src, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P2: wrapped data_offsets passed --dry-run");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u >/dev/null 2>&1", cli, src, dst1, E, H, W);
  if (run_cmd_rc(cmd) == 0) die("P2: wrapped data_offsets passed real build");

  // P2(3): Shard A + Shard B (w1.weight = 0x33) with forward vs reversed weight_map key order produce identical SHA.
  char src_f[4096], src_r[4096], src_ref[4096];
  snprintf(src_f, sizeof(src_f), "%s/ord_fwd", tmp); mkdir(src_f, 0755);
  snprintf(src_r, sizeof(src_r), "%s/ord_rev", tmp); mkdir(src_r, 0755);
  snprintf(src_ref, sizeof(src_ref), "%s/ord_ref", tmp); mkdir(src_ref, 0755);
  SynthCfg sf = { .num_layers = 1u, .E = E, .H = H, .W = W, .split_b_reverse = 1 };
  SynthCfg sr = { .num_layers = 1u, .E = E, .H = H, .W = W, .split_b_reverse = 2 };
  SynthCfg sref = { .num_layers = 1u, .E = E, .H = H, .W = W, .fill_w1_0x33 = 1 };
  write_synth(src_f, &sf, NULL, NULL, NULL, NULL, NULL, NULL);
  write_synth(src_r, &sr, NULL, NULL, NULL, NULL, NULL, NULL);
  write_synth(src_ref, &sref, NULL, NULL, NULL, NULL, NULL, NULL);
  char d_f[4096], d_r[4096], d_ref[4096], f1[4096], f2[4096], f3[4096];
  snprintf(d_f, sizeof(d_f), "%s/d_fwd", tmp);
  snprintf(d_r, sizeof(d_r), "%s/d_rev", tmp);
  snprintf(d_ref, sizeof(d_ref), "%s/d_ref", tmp);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden %u --expert-width %u >/dev/null", cli, src_f, d_f, H, W);
  if (run_cmd_rc(cmd) != 0) die("pack ord_fwd");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden %u --expert-width %u >/dev/null", cli, src_r, d_r, H, W);
  if (run_cmd_rc(cmd) != 0) die("pack ord_rev");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden %u --expert-width %u >/dev/null", cli, src_ref, d_ref, H, W);
  if (run_cmd_rc(cmd) != 0) die("pack ord_ref");
  char sh_f[65], sh_r[65], sh_ref[65];
  snprintf(f1, sizeof(f1), "%s/layer_00.lq3", d_f);
  snprintf(f2, sizeof(f2), "%s/layer_00.lq3", d_r);
  snprintf(f3, sizeof(f3), "%s/layer_00.lq3", d_ref);
  if (lq_sha256_file(f1, NULL, sh_f) != 0 || lq_sha256_file(f2, NULL, sh_r) != 0 ||
      lq_sha256_file(f3, NULL, sh_ref) != 0) die("sha ord");
  if (strcmp(sh_f, sh_r) != 0 || strcmp(sh_f, sh_ref) != 0) die("P2: index key order changed packed weights");

  // P3(8): Numeric u32 overflow (--hidden 4294967424), trailing comma (--layers 0,), & wrong-shape [64,256] in --dry-run.
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0 --limit-experts 1 --hidden 4294967424 --expert-width %u --dry-run >/dev/null 2>&1", cli, src_ref, W);
  if (run_cmd_rc(cmd) == 0) die("P3: --hidden 4294967424 accepted in --dry-run");
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0, --limit-experts 1 --hidden %u --expert-width %u --dry-run >/dev/null 2>&1", cli, src_ref, H, W);
  if (run_cmd_rc(cmd) == 0) die("P3: trailing comma --layers 0, accepted in --dry-run");
  snprintf(src, sizeof(src), "%s/shape_src", tmp); mkdir(src, 0755);
  SynthCfg sb = { .num_layers = 1u, .E = E, .H = H, .W = W, .bad_shape_w1 = 1 };
  write_synth(src, &sb, NULL, NULL, NULL, NULL, NULL, NULL);
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0 --limit-experts 1 --hidden %u --expert-width %u --dry-run >/dev/null 2>&1", cli, src, H, W);
  if (run_cmd_rc(cmd) == 0) die("P3: wrong-shape equal-byte-length passed --dry-run");

  // P3(7): Injectable directory fsync EIO fails non-zero both on layer rename (call 1) and manifest rename (call 2).
  snprintf(dst2, sizeof(dst2), "%s/sync_eio", tmp);
  char* av[] = { (char*)"pack", (char*)"--src", src_ref, (char*)"--dst", dst2, (char*)"--layers", (char*)"0",
                 (char*)"--limit-experts", (char*)"1", (char*)"--hidden", (char*)"256", (char*)"--expert-width", (char*)"128",
                 (char*)"--threads", (char*)"1" };
  lq_set_dir_sync_fn(mock_dir_sync);
  g_dir_sync_calls = 0; g_dir_sync_fail_on = 1;
  if (pack_dsv41_run(15, av) == 0) { lq_set_dir_sync_fn(NULL); die("P3: layer dir fsync EIO exited 0"); }
  g_dir_sync_calls = 0; g_dir_sync_fail_on = 2;
  if (pack_dsv41_run(15, av) == 0) { lq_set_dir_sync_fn(NULL); die("P3: manifest dir fsync EIO exited 0"); }
  lq_set_dir_sync_fn(NULL);
}

static void xor_byte(const char* path, uint64_t off, uint8_t mask) {
  int fd = open(path, O_RDWR);
  uint8_t b = 0u;
  if (fd < 0 || lq_pread_all(fd, &b, 1u, off) != 0) die("xor_byte pread");
  b ^= mask;
  if (lq_pwrite_all(fd, &b, 1u, off) != 0 || close(fd) != 0) die("xor_byte pwrite");
}

static char* read_text_alloc(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) die("read_text fopen");
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  char* buf = (char*)malloc((size_t)sz + 1u);
  if (!buf || fread(buf, 1u, (size_t)sz, f) != (size_t)sz) die("read_text fread");
  buf[sz] = '\0';
  fclose(f);
  return buf;
}

static void check_round2_regressions(const char* cli, const char* tmp, const char* ext) {
  const uint32_t E = 1u, H = 128u, W = 128u;
  char src[4096], dst[4096], lq0[4096], lq1[4096], man[4096], cmd[4096];
  snprintf(src, sizeof(src), "%s/r2_src", tmp); mkdir(src, 0755);
  snprintf(dst, sizeof(dst), "%s/r2_dst", tmp);
  snprintf(lq0, sizeof(lq0), "%s/layer_00.%s", dst, ext);
  snprintf(lq1, sizeof(lq1), "%s/layer_01.%s", dst, ext);
  snprintf(man, sizeof(man), "%s/manifest.json", dst);

  SynthCfg base = { .num_layers = 2u, .E = E, .H = H, .W = W };
  write_synth(src, &base, NULL, NULL, NULL, NULL, NULL, NULL);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0,1 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null", cli, src, dst);
  if (run_cmd_rc(cmd) != 0) die("r2 initial pack 0,1");

  char s0[65], s1[65], sm[65], g0[65], g1[65], gm[65];
  if (lq_sha256_file(lq0, NULL, s0) != 0 || lq_sha256_file(lq1, NULL, s1) != 0 || lq_sha256_file(man, NULL, sm) != 0)
    die("r2 orig shas");

  // R2-1(a) [P2]: Changed L0 source + corrupt L1 -> --skip-existing --layers 0,1 fails; L0 and manifest stay byte-identical.
  SynthCfg ch0 = base; ch0.fill_w1_0x33 = 1;
  write_synth(src, &ch0, NULL, NULL, NULL, NULL, NULL, NULL);
  xor_byte(lq1, 16384ull, 1u);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0,1 --limit-experts 1 --hidden 128 --expert-width 128 --skip-existing >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-1a: corrupt L1 accepted");
  if (lq_sha256_file(lq0, NULL, g0) != 0 || lq_sha256_file(man, NULL, gm) != 0 ||
      strcmp(g0, s0) != 0 || strcmp(gm, sm) != 0) die("R2-1a: failed resume mutated L0 or manifest");
  xor_byte(lq1, 16384ull, 1u); // restore L1 -> retry succeeds cleanly
  if (run_cmd_rc(cmd) != 0) die("R2-1a: retry after L1 restore failed");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0,1 --limit-experts 1 --hidden 128 --expert-width 128 --verify-only >/dev/null", cli, src, dst);
  if (run_cmd_rc(cmd) != 0) die("R2-1a: verify after retry failed");

  // R2-1(b) [P2]: Reverse order (corrupt L0 + changed L1) -> --skip-existing fails; L1 and manifest stay byte-identical.
  if (lq_sha256_file(lq0, NULL, s0) != 0 || lq_sha256_file(lq1, NULL, s1) != 0 || lq_sha256_file(man, NULL, sm) != 0)
    die("r2 mid shas");
  SynthCfg ch01 = ch0; ch01.fill_l1_w1_0x33 = 1;
  write_synth(src, &ch01, NULL, NULL, NULL, NULL, NULL, NULL);
  xor_byte(lq0, 16384ull, 1u);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0,1 --limit-experts 1 --hidden 128 --expert-width 128 --skip-existing >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-1b: corrupt L0 accepted");
  if (lq_sha256_file(lq1, NULL, g1) != 0 || lq_sha256_file(man, NULL, gm) != 0 ||
      strcmp(g1, s1) != 0 || strcmp(gm, sm) != 0) die("R2-1b: failed resume mutated L1 or manifest");
  xor_byte(lq0, 16384ull, 1u);
  if (run_cmd_rc(cmd) != 0) die("R2-1b: retry after L0 restore failed");

  // R2-2 [P3]: Duplicate "layers":[] key, embedded quote in L1 filename, and wrong filename/bytes=17 on L0.
  char* good_man = read_text_alloc(man);
  if (lq_sha256_file(lq0, NULL, s0) != 0 || lq_sha256_file(lq1, NULL, s1) != 0 || lq_sha256_file(man, NULL, sm) != 0)
    die("r2 pre-r22 shas");
  char* bad_man = (char*)malloc(strlen(good_man) + 128u);
  if (!bad_man) die("OOM bad_man");
  char* end_brace = strrchr(good_man, '}');
  if (!end_brace) die("manifest brace");
  size_t pref_len = (size_t)(end_brace - good_man);
  snprintf(bad_man, strlen(good_man) + 128u, "%.*s, \"layers\": []\n}\n", (int)pref_len, good_man);
  write_text(man, bad_man);
  char bm_sha[65];
  if (lq_sha256_file(man, NULL, bm_sha) != 0) die("sha bm1");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 --verify-only >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-2a: duplicate layers key passed verify-only");
  if (lq_sha256_file(man, NULL, gm) != 0 || strcmp(gm, bm_sha) != 0) die("R2-2a: mutated manifest");

  // (b) Layer 1 filename containing escaped literal quote during subset --layers 0.
  const char* p_l1 = strstr(good_man, "layer_01.");
  if (!p_l1) die("find layer_01");
  snprintf(bad_man, strlen(good_man) + 128u, "%.*slayer_01\\\".lq3%s", (int)(p_l1 - good_man), good_man, p_l1 + 9 + strlen(ext));
  write_text(man, bad_man);
  if (lq_sha256_file(man, NULL, bm_sha) != 0) die("sha bm2");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-2b: embedded quote in L1 filename passed subset --layers 0");
  if (lq_sha256_file(man, NULL, gm) != 0 || strcmp(gm, bm_sha) != 0) die("R2-2b: mutated manifest");

  if (!strcmp(ext, "lq26")) {
    const char* count = strstr(p_l1, "\"bytes\": ");
    if (!count) die("missing L1 byte count");
    count += strlen("\"bytes\": ");
    char* end;
    unsigned long long bytes = strtoull(count, &end, 10);
    snprintf(bad_man, strlen(good_man) + 128u, "%.*s%llu%s", (int)(count - good_man), good_man, bytes + 4, end);
    write_text(man, bad_man);
    if (!run_cmd_rc(cmd)) die("subset preserved plausible but incorrect CSR length");
  }

  // (c) Wrong filename and bytes=17 on layer 0 during --skip-existing.
  const char* p_l0 = strstr(good_man, "\"layer_00.");
  const char* p_comma = p_l0 ? strchr(p_l0 + 25, ',') : NULL;
  if (!p_l0 || !p_comma) die("find layer_00 bytes");
  snprintf(bad_man, strlen(good_man) + 128u, "%.*s\"wrong.lq3\", \"bytes\": 17%s", (int)(p_l0 - good_man), good_man, p_comma);
  write_text(man, bad_man);
  if (lq_sha256_file(man, NULL, bm_sha) != 0) die("sha bm3");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 --skip-existing >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-2c: wrong filename/bytes=17 passed --skip-existing");
  if (lq_sha256_file(lq0, NULL, g0) != 0 || lq_sha256_file(man, NULL, gm) != 0 ||
      strcmp(g0, s0) != 0 || strcmp(gm, bm_sha) != 0) die("R2-2c: mutated L0 or manifest");
  write_text(man, good_man);
  free(bad_man); free(good_man);

  // R2-3 [P3]: Subset --layers 0 with changed index.json whitespace or config.json MUST fail without dropping L1.
  char idxp[4096], cfgp[4096];
  snprintf(idxp, sizeof(idxp), "%s/model.safetensors.index.json", src);
  snprintf(cfgp, sizeof(cfgp), "%s/config.json", src);
  char* orig_idx = read_text_alloc(idxp);
  char* ws_idx = (char*)malloc(strlen(orig_idx) + 4u);
  sprintf(ws_idx, "%s\n", orig_idx);
  write_text(idxp, ws_idx);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 --skip-existing >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-3a: subset --skip-existing allowed changed index.json");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-3a: subset rebuild allowed changed index.json");
  if (lq_sha256_file(lq0, NULL, g0) != 0 || lq_sha256_file(lq1, NULL, g1) != 0 || lq_sha256_file(man, NULL, gm) != 0 ||
      strcmp(g0, s0) != 0 || strcmp(g1, s1) != 0 || strcmp(gm, sm) != 0) die("R2-3a: mutated files on index mismatch");
  write_text(idxp, orig_idx); free(ws_idx); free(orig_idx);

  write_text(cfgp, "{\"model_type\":\"deepseek_v41\",\"hidden_size\":129}\n");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 --skip-existing >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-3b: subset --skip-existing allowed changed config.json");
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null 2>&1", cli, src, dst);
  if (run_cmd_rc(cmd) == 0) die("R2-3b: subset rebuild allowed changed config.json");
  if (lq_sha256_file(lq0, NULL, g0) != 0 || lq_sha256_file(lq1, NULL, g1) != 0 || lq_sha256_file(man, NULL, gm) != 0 ||
      strcmp(g0, s0) != 0 || strcmp(g1, s1) != 0 || strcmp(gm, sm) != 0) die("R2-3b: mutated files on config mismatch");
  // Positive control: full rebuild covering all existing layers succeeds cleanly.
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0,1 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null", cli, src, dst);
  if (run_cmd_rc(cmd) != 0) die("R2-3c: full rebuild covering all layers failed");

  // R2-4 & R3 [P3]: Overlapping spans (exact dup, partial, aliased ./shardA, non-routed attn.q) rejected in --dry-run & build.
  for (int mode = 1; mode <= 4; ++mode) {
    char osrc[4096], odst[4096];
    snprintf(osrc, sizeof(osrc), "%s/ov_src_%d", tmp, mode); mkdir(osrc, 0755);
    snprintf(odst, sizeof(odst), "%s/ov_dst_%d", tmp, mode);
    SynthCfg ov = { .num_layers = 1u, .E = 1u, .H = 128u, .W = 128u, .overlap_w3_mode = mode };
    write_synth(osrc, &ov, NULL, NULL, NULL, NULL, NULL, NULL);
    snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 --dry-run >/dev/null 2>&1", cli, osrc);
    if (run_cmd_rc(cmd) == 0) die("R2-4/R3: overlapping tensor spans passed --dry-run");
    snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts 1 --hidden 128 --expert-width 128 >/dev/null 2>&1", cli, osrc, odst);
    if (run_cmd_rc(cmd) == 0) die("R2-4/R3: overlapping tensor spans passed real build");
  }
}

#include "pack_lq26_cases.h"

int main(int argc, char** argv) {
  check_sha256_nist();
  const char* cli = (argc > 1) ? argv[1] : "build/pack_dsv41_laneq3";
  char tmp[128];
  snprintf(tmp, sizeof(tmp), "build/lq3p_test_%d", (int)getpid());
  if (mkdir(tmp, 0755) != 0) die("mkdir tmp");

  check_roundtrip_and_p1(cli, tmp);
  check_output_conflicts(tmp);
  check_cli_errors(cli, tmp);
  check_publish_rollback(tmp);
  check_lq26_bytes(cli, tmp);
  check_p2_and_p3(cli, tmp);
  char cmd26[4096], tmp26[160];
  snprintf(cmd26, sizeof(cmd26), "%s --format 2.6 --threads 1", cli);
  snprintf(tmp26, sizeof(tmp26), "%s/v2", tmp);
  mkdir(tmp26, 0755);
  check_round2_regressions(cmd26, tmp26, "lq26");
  check_round2_regressions(cli, tmp, "lq3");

  char cmd[256];
  snprintf(cmd, sizeof(cmd), "rm -rf %s", tmp);
  (void)run_cmd_rc(cmd);
  printf("PASS: test_pack_dsv41_laneq3 (0-ULP + R1 P1/P2/P3 + R2 atomic-resume/manifest/subset/overlap)\n");
  return 0;
}
