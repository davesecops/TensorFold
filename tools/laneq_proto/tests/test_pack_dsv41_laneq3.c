// Pure-CPU roundtrip & negative-control test for LQ3P v1 ABI and pack_dsv41_laneq3 CLI.
#define _POSIX_C_SOURCE 200809L
#include "../laneq_codec.h"
#include "../laneq_pack_abi.h"
#include "../pack_dsv41_io.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static uint64_t rng_next(uint64_t* s) {
  uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (*s = x);
}

static int run_cmd_rc(const char* cmd) {
  int st = system(cmd);
  if (st < 0 || !WIFEXITED(st)) return -1;
  return WEXITSTATUS(st);
}

static void check_sha256_nist(void) {
  LqSha256 ctx;
  uint8_t dig[32];
  char hex[65];
  lq_sha256_init(&ctx);
  lq_sha256_update(&ctx, "abc", 3u);
  lq_sha256_final(&ctx, dig);
  lq_sha256_hex(dig, hex);
  if (strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0) {
    fprintf(stderr, "FAIL: SHA-256 NIST vector got %s\n", hex);
    exit(1);
  }
}

static int write_synthetic_checkpoint(
    const char* src_dir, uint32_t E, uint32_t H, uint32_t W,
    uint8_t** w1_arr, uint8_t** s1_arr, uint8_t** w3_arr, uint8_t** s3_arr,
    uint8_t** w2_arr, uint8_t** s2_arr) {
  const size_t w13_w = (size_t)W * (H / 2u), w13_s = (size_t)W * (H / 32u);
  const size_t w2_w  = (size_t)H * (W / 2u), w2_s  = (size_t)H * (W / 32u);
  uint64_t rng = 0xCAFEBABE12345678ull;

  // Build safetensors header JSON + contiguous data buffer for layer 0.
  char hdr_json[65536];
  char idx_json[65536];
  size_t hp = 0u, ip = 0u;
  hp += (size_t)snprintf(hdr_json + hp, sizeof(hdr_json) - hp, "{");
  ip += (size_t)snprintf(idx_json + ip, sizeof(idx_json) - ip, "{\"weight_map\":{");

  uint64_t cur = 0ull;
  size_t total_data = (size_t)E * (2u * (w13_w + w13_s) + (w2_w + w2_s));
  uint8_t* data = (uint8_t*)malloc(total_data);
  if (!data) return -1;

  int first = 1;
  for (uint32_t e = 0; e < E; ++e) {
    const char* mnames[3] = { "w1", "w3", "w2" };
    const uint32_t Ns[3] = { W, W, H };
    const uint32_t Ks[3] = { H, H, W };
    uint8_t** wptr[3] = { &w1_arr[e], &w3_arr[e], &w2_arr[e] };
    uint8_t** sptr[3] = { &s1_arr[e], &s3_arr[e], &s2_arr[e] };
    for (int m = 0; m < 3; ++m) {
      size_t wb = (size_t)Ns[m] * (Ks[m] / 2u);
      size_t sb = (size_t)Ns[m] * (Ks[m] / 32u);
      *wptr[m] = (uint8_t*)malloc(wb);
      *sptr[m] = (uint8_t*)malloc(sb);
      for (size_t i = 0; i < wb; ++i) (*wptr[m])[i] = (uint8_t)(rng_next(&rng) & 0xFFu);
      for (size_t i = 0; i < sb; ++i) (*sptr[m])[i] = (uint8_t)(120u + (rng_next(&rng) & 7u));

      char kw[128], ks[128];
      snprintf(kw, sizeof(kw), "layers.0.ffn.experts.%u.%s.weight", e, mnames[m]);
      snprintf(ks, sizeof(ks), "layers.0.ffn.experts.%u.%s.scale", e, mnames[m]);

      memcpy(data + cur, *wptr[m], wb);
      hp += (size_t)snprintf(hdr_json + hp, sizeof(hdr_json) - hp,
          "%s\"%s\":{\"dtype\":\"I8\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
          first ? "" : ",", kw, Ns[m], Ks[m] / 2u, (unsigned long long)cur, (unsigned long long)(cur + wb));
      ip += (size_t)snprintf(idx_json + ip, sizeof(idx_json) - ip,
          "%s\"%s\":\"shard0.safetensors\"", first ? "" : ",", kw);
      first = 0;
      cur += wb;

      memcpy(data + cur, *sptr[m], sb);
      hp += (size_t)snprintf(hdr_json + hp, sizeof(hdr_json) - hp,
          ",\"%s\":{\"dtype\":\"F8_E8M0\",\"shape\":[%u,%u],\"data_offsets\":[%llu,%llu]}",
          ks, Ns[m], Ks[m] / 32u, (unsigned long long)cur, (unsigned long long)(cur + sb));
      ip += (size_t)snprintf(idx_json + ip, sizeof(idx_json) - ip,
          ",\"%s\":\"shard0.safetensors\"", ks);
      cur += sb;
    }
  }
  hp += (size_t)snprintf(hdr_json + hp, sizeof(hdr_json) - hp, "}");
  ip += (size_t)snprintf(idx_json + ip, sizeof(idx_json) - ip, "}}");

  char p_shard[4096], p_idx[4096];
  snprintf(p_shard, sizeof(p_shard), "%s/shard0.safetensors", src_dir);
  snprintf(p_idx, sizeof(p_idx), "%s/model.safetensors.index.json", src_dir);

  FILE* f = fopen(p_shard, "wb");
  if (!f) { free(data); return -1; }
  uint64_t hlen = (uint64_t)hp;
  fwrite(&hlen, 8, 1, f);
  fwrite(hdr_json, 1, hp, f);
  fwrite(data, 1, total_data, f);
  fclose(f);
  free(data);

  f = fopen(p_idx, "wb");
  if (!f) return -1;
  fwrite(idx_json, 1, ip, f);
  fclose(f);
  return 0;
}

int main(int argc, char** argv) {
  check_sha256_nist();
  const char* cli = (argc > 1) ? argv[1] : "build/pack_dsv41_laneq3";

  char tmp[128];
  snprintf(tmp, sizeof(tmp), "/tmp/lq3p_test_%d", (int)getpid());
  if (mkdir(tmp, 0755) != 0) { perror("mkdir"); return 1; }
  char src_dir[4096], dst_dir[4096];
  snprintf(src_dir, sizeof(src_dir), "%s/src", tmp);
  snprintf(dst_dir, sizeof(dst_dir), "%s/dst", tmp);
  mkdir(src_dir, 0755);

  const uint32_t E = 4u, H = 256u, W = 128u;
  uint8_t *w1[4], *s1[4], *w3[4], *s3[4], *w2[4], *s2[4];
  if (write_synthetic_checkpoint(src_dir, E, H, W, w1, s1, w3, s3, w2, s2) != 0) {
    fprintf(stderr, "FAIL: write_synthetic_checkpoint\n"); return 1;
  }

  // 1. Dry-run succeeds and creates no dst files.
  char cmd[4096];
  snprintf(cmd, sizeof(cmd), "%s --src %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --dry-run >/dev/null",
           cli, src_dir, E, H, W);
  if (run_cmd_rc(cmd) != 0) { fprintf(stderr, "FAIL: dry-run failed\n"); return 1; }

  // 2. Pack layer 0 with 2 threads.
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --threads 2 >/dev/null",
           cli, src_dir, dst_dir, E, H, W);
  if (run_cmd_rc(cmd) != 0) { fprintf(stderr, "FAIL: pack CLI failed\n"); return 1; }

  // 3. Verify 0-ULP bit-exact match of every expert matrix against direct laneq3p0_pack_mxfp4.
  char lq_path[4096];
  snprintf(lq_path, sizeof(lq_path), "%s/layer_00.lq3", dst_dir);
  int fd = open(lq_path, O_RDONLY);
  if (fd < 0) { fprintf(stderr, "FAIL: cannot open %s\n", lq_path); return 1; }
  struct LaneQ3p0PackHeader hdr;
  if (lq_pread_all(fd, &hdr, sizeof(hdr), 0ull) != 0) { fprintf(stderr, "FAIL: read hdr\n"); return 1; }
  if (memcmp(hdr.magic, "LQ3P", 4) != 0 || hdr.version != 1u || hdr.experts != E ||
      hdr.hidden != H || hdr.expert_width != W || hdr.use_k_h128 != 1u ||
      hdr.sign_seed != LQ3P_SIGN_SEED_DEFAULT) {
    fprintf(stderr, "FAIL: header fields mismatch\n"); return 1;
  }
  uint32_t want_s13[LQ3P_MAX_W13_SIGN_WORDS] = {0}, want_s2[LQ3P_MAX_W2_SIGN_WORDS] = {0};
  laneq3p0_gen_global_signs(H, LQ3P_SIGN_SEED_DEFAULT, want_s13);
  laneq3p0_gen_global_signs(W, LQ3P_SIGN_SEED_DEFAULT, want_s2);
  if (memcmp(hdr.w13_sign_bits, want_s13, sizeof(want_s13)) != 0 ||
      memcmp(hdr.w2_sign_bits, want_s2, sizeof(want_s2)) != 0) {
    fprintf(stderr, "FAIL: sign bits mismatch\n"); return 1;
  }

  const uint64_t w13_mat_bytes = (uint64_t)(W / 8u) * (uint64_t)(H / 128u) * (uint64_t)LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w2_mat_bytes  = (uint64_t)(H / 8u) * (uint64_t)(W / 128u) * (uint64_t)LANEQ3P0_BYTES_PER_SLAB;
  const uint64_t w13_sc_stride = lq3p_align_up((uint64_t)W * 4ull, LQ3P_SECTION_ALIGN);
  const uint64_t w2_sc_stride  = lq3p_align_up((uint64_t)H * 4ull, LQ3P_SECTION_ALIGN);

  for (uint32_t e = 0; e < E; ++e) {
    uint8_t* ws[3] = { w1[e], w3[e], w2[e] };
    uint8_t* ss[3] = { s1[e], s3[e], s2[e] };
    uint32_t Ns[3] = { W, W, H };
    uint32_t Ks[3] = { H, H, W };
    for (int m = 0; m < 3; ++m) {
      LaneQ3p0Packed ref;
      if (laneq3p0_pack_mxfp4(ws[m], ss[m], Ns[m], Ks[m], 1u, LQ3P_SIGN_SEED_DEFAULT, 2, &ref) != 0) {
        fprintf(stderr, "FAIL: ref pack\n"); return 1;
      }
      uint64_t poff = (m < 2) ? (hdr.w13_packed_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_mat_bytes)
                              : (hdr.w2_packed_off + (uint64_t)e * w2_mat_bytes);
      uint64_t soff = (m < 2) ? (hdr.w13_scales_off + ((uint64_t)e * 2ull + (uint64_t)m) * w13_sc_stride)
                              : (hdr.w2_scales_off + (uint64_t)e * w2_sc_stride);
      size_t qlo_b = (size_t)ref.num_slabs * 256u;
      size_t qhs_b = (size_t)ref.num_slabs * 128u;
      size_t sc_b  = (size_t)Ns[m] * 4u;
      uint8_t* got_lo = (uint8_t*)malloc(qlo_b);
      uint8_t* got_hs = (uint8_t*)malloc(qhs_b);
      float*   got_sc = (float*)malloc(sc_b);
      if (lq_pread_all(fd, got_lo, qlo_b, poff) != 0 ||
          lq_pread_all(fd, got_hs, qhs_b, poff + qlo_b) != 0 ||
          lq_pread_all(fd, got_sc, sc_b, soff) != 0) {
        fprintf(stderr, "FAIL: pread payload\n"); return 1;
      }
      if (memcmp(got_lo, ref.q_lo, qlo_b) != 0 ||
          memcmp(got_hs, ref.q_hi_sgn, qhs_b) != 0 ||
          memcmp(got_sc, ref.row_scale, sc_b) != 0) {
        fprintf(stderr, "FAIL: 0-ULP mismatch at expert %u mat %d\n", e, m);
        return 1;
      }
      free(got_lo); free(got_hs); free(got_sc);
      laneq3p0_free(&ref);
    }
    free(w1[e]); free(s1[e]); free(w3[e]); free(s3[e]); free(w2[e]); free(s2[e]);
  }
  close(fd);

  // 4. --verify-only passes on intact file, fails on corrupted header.
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null",
           cli, src_dir, dst_dir, E, H, W);
  if (run_cmd_rc(cmd) != 0) { fprintf(stderr, "FAIL: verify-only failed\n"); return 1; }

  fd = open(lq_path, O_RDWR);
  uint8_t bad_byte = 'X';
  (void)lq_pwrite_all(fd, &bad_byte, 1u, 0ull);
  close(fd);
  snprintf(cmd, sizeof(cmd), "%s --src %s --dst %s --layers 0 --limit-experts %u --hidden %u --expert-width %u --verify-only >/dev/null 2>&1",
           cli, src_dir, dst_dir, E, H, W);
  if (run_cmd_rc(cmd) == 0) { fprintf(stderr, "FAIL: verify-only accepted corrupt magic\n"); return 1; }

  snprintf(cmd, sizeof(cmd), "rm -rf %s", tmp);
  (void)run_cmd_rc(cmd);
  printf("PASS: test_pack_dsv41_laneq3 (LQ3P v1 0-ULP roundtrip + SHA-256 + verify-only + corrupt refusal)\n");
  return 0;
}
