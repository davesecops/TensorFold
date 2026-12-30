// LQ26 CLI cases using the shared synthetic safetensors fixtures.
static void check_output_conflicts(const char* tmp) {
  char src[256], dst[256], layer[512], shard[512], orphan[512], before[65], after[65];
  snprintf(src, sizeof(src), "%s/conflict_src", tmp);
  snprintf(dst, sizeof(dst), "%s/conflict_dst", tmp);
  snprintf(shard, sizeof(shard), "%s/shardA.safetensors", src);
  snprintf(layer, sizeof(layer), "%s/layer_00.lq26", dst);
  snprintf(orphan, sizeof(orphan), "%s/layer_00.lq3", dst);
  const char* target = "../conflict_dst/layer_00.lq26";
  mkdir(src, 0755);
  mkdir(dst, 0755);
  SynthCfg cfg = { .num_layers = 1, .E = 1, .H = 256, .W = 128 };
  write_synth(src, &cfg, NULL, NULL, NULL, NULL, NULL, NULL);
  char* av[] = { "pack", "--src", src, "--dst", dst, "--layers", "0", "--limit-experts", "1",
                 "--hidden", "256", "--expert-width", "128", "--threads", "1", "--format", "2.6", "--verify-only" };
  if (rename(shard, layer) || symlink(target, shard) || lq_sha256_file(shard, NULL, before)) die("source setup");
  if (!pack_dsv41_run(17, av) || lq_sha256_file(shard, NULL, after) || strcmp(before, after))
    die("single-link source target replaced");
  if (unlink(shard) || rename(layer, shard)) die("source restore");
  if (close(open(orphan, O_WRONLY | O_CREAT | O_EXCL, 0600)) || !pack_dsv41_run(17, av)) die("orphan admitted");
  if (unlink(orphan) || pack_dsv41_run(17, av)) die("orphan retry");
  if (close(open(orphan, O_WRONLY | O_CREAT | O_EXCL, 0600)) || !pack_dsv41_run(18, av)) die("mixed verify");
  av[17] = "--skip-existing";
  if (!pack_dsv41_run(18, av)) die("mixed resume");
}

static void check_cli_errors(const char* cli, const char* tmp) {
  char cmd[8192], long_dst[4002], dest_arg[4096];
  memset(long_dst, 'x', sizeof(long_dst) - 1);
  long_dst[sizeof(long_dst) - 1] = 0;
  snprintf(dest_arg, sizeof(dest_arg), "--dst %s", long_dst);
  const char* args[] = {"--format 2.6 --format 3.0", "--format 2.6 --seed 1", "--limit-experts 1025", dest_arg};
  const char* names[] = {"--format", "--seed", "--limit-experts", "--dst"};
  for (size_t i = 0; i < 4; ++i) {
    snprintf(cmd, sizeof(cmd), "%s --src %s --dry-run %s 2>%s/err", cli, tmp, args[i], tmp);
    if (run_cmd_rc(cmd) != 2) die("CLI option accepted");
    snprintf(cmd, sizeof(cmd), "grep -q -- '%s' %s/err", names[i], tmp);
    if (run_cmd_rc(cmd)) die("unnamed CLI refusal");
  }
}

static void check_publish_rollback(const char* tmp) {
  char src[256], dst[256], layer[512], manifest[512];
  snprintf(src, sizeof(src), "%s/publish_src", tmp);
  snprintf(dst, sizeof(dst), "%s/publish_dst", tmp);
  snprintf(layer, sizeof(layer), "%s/layer_00.lq26", dst);
  snprintf(manifest, sizeof(manifest), "%s/manifest.json", dst);
  mkdir(src, 0755);
  SynthCfg cfg = { .num_layers = 2, .E = 1, .H = 256, .W = 128 };
  write_synth(src, &cfg, NULL, NULL, NULL, NULL, NULL, NULL);
  char* av[] = { "pack", "--src", src, "--dst", dst, "--layers", "0-1", "--limit-experts", "1",
                 "--hidden", "256", "--expert-width", "128", "--threads", "1", "--format", "2.6" };
  if (pack_dsv41_run(17, av)) die("v2 publish");
  char orig[65], old[65], got[65];
  if (lq_sha256_file(layer, NULL, orig) || lq_sha256_file(manifest, NULL, old)) die("v2 originals");
  cfg.fill_w1_0x33 = 1;
  write_synth(src, &cfg, NULL, NULL, NULL, NULL, NULL, NULL);
  for (int i = 1; i <= 4; ++i) {
    g_dir_sync_calls = 0; g_dir_sync_fail_on = i;
    lq_set_dir_sync_fn(mock_dir_sync);
    if (!pack_dsv41_run(17, av)) die("EIO accepted");
    lq_set_dir_sync_fn(NULL);
    if (lq_sha256_file(layer, NULL, got) || strcmp(got, orig) ||
        lq_sha256_file(manifest, NULL, got) || strcmp(got, old)) die("failed publish changed prior pack");
  }
  if (pack_dsv41_run(17, av)) die("v2 retry");
  av[16] = "3.0";
  if (!pack_dsv41_run(17, av)) die("mixed pack admitted");
}

static void check_lq26_bytes(const char* cli, const char* tmp) {
  char src[256], dst[256], path[512], cmd[2048];
  snprintf(src, sizeof(src), "%s/bytes_src", tmp);
  snprintf(dst, sizeof(dst), "%s/bytes_dst", tmp);
  snprintf(path, sizeof(path), "%s/layer_00.lq26", dst);
  mkdir(src, 0755);
  SynthCfg cfg = { .num_layers = 1, .E = 2, .H = 256, .W = 128 };
  uint8_t *w[3][2], *s[3][2];
  write_synth(src, &cfg, w[0], s[0], w[1], s[1], w[2], s[2]);
  snprintf(cmd, sizeof(cmd), "%s --format 2.6 --threads 1 --src %s --dst %s --layers 0 "
           "--hidden 256 --expert-width 128 --limit-experts 2", cli, src, dst);
  if (run_cmd_rc(cmd)) die("LQ26 CLI build");
  int fd = open(path, O_RDONLY);
  struct LaneQ3p0PackHeader h;
  if (fd < 0 || lq_set_nocache(fd) || lq_pread_all(fd, &h, sizeof(h), 0)) die("LQ26 read");
  const uint64_t mat = 32 * 336;
  uint64_t csr = 16384 + 6 * mat;
  if (memcmp(h.magic, "LQ26", 4) || h.version != 2 || h.use_k_h128 || h.sign_seed ||
      h.w13_packed_off != 16384 || h.w2_packed_off != 16384 + 4 * mat || h.w2_scales_off != csr)
    die("LQ26 ABI");
  for (int e = 0; e < 2; ++e) {
    for (int m = 0; m < 3; ++m) {
      LaneQ2p6Packed ref;
      const uint32_t n = m == 2 ? 256 : 128, k = m == 2 ? 128 : 256;
      if (laneq2p6_pack_mxfp4(w[m][e], s[m][e], n, k, 1, &ref)) die("LQ26 codec");
      free(w[m][e]); free(s[m][e]);
      uint64_t off = 16384 + mat * (m == 2 ? 4 + e : 2 * e + m);
      const void* parts[] = { ref.qw, ref.tails, ref.tags, ref.res_offsets, ref.res_entries };
      size_t sizes[] = { 32 * 256, 32 * 64, 32 * 16, (n / 8 + 1) * 4, ref.num_res * 4 };
      for (int i = 0; i < 5; ++i) {
        uint64_t* pos = i < 3 ? &off : &csr;
        if (!sizes[i]) continue;
        void* buf = malloc(sizes[i]);
        if (!buf || lq_pread_all(fd, buf, sizes[i], *pos) || memcmp(buf, parts[i], sizes[i]))
          die("LQ26 packed bytes differ from codec");
        free(buf);
        *pos += sizes[i];
      }
      laneq2p6_free(&ref);
    }
  }
  close(fd);
  if (csr != h.total_file_bytes) die("LQ26 trailing bytes");
  strcat(cmd, " --verify-only");
  if (run_cmd_rc(cmd)) die("LQ26 positive verification");
  char sha[65], actual[65], err[256];
  // Even a re-hashed payload must meet the CSR contract.
  xor_byte(path, h.w2_scales_off, 1);
  if (lq_sha256_file(path, NULL, sha) ||
      !lq_verify_layer_file_strict(path, &h, NULL, sha, actual, err, sizeof(err))) die("invalid CSR admitted");
  if (!run_cmd_rc(cmd)) die("corrupt LQ26 verify succeeded");
  xor_byte(path, h.w2_scales_off, 1);
  if (run_cmd_rc(cmd)) die("LQ26 verify retry");
  strcat(cmd, " --seed 0");
  if (!run_cmd_rc(cmd)) die("LQ26 accepted rotation seed");
}
