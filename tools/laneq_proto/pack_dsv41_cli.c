// Offline converter CLI parsing, shared by both routed formats.
#include "pack_dsv41_cli.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void usage(const char* prog) {
  fprintf(stderr,
      "Usage: %s --src <native_dir> --dst <out_dir> [options]\n"
      "  --format <3.0|2.6>      LQ3P v1 (default) or LQ26 v2 (no --seed)\n"
      "  --layers <spec>         e.g. 0-39, 0,1,5-7 (default 0-39)\n"
      "  --threads <N>           worker threads 1..24 (default 8)\n"
      "  --limit-experts <N>     cap experts per layer (default 384)\n"
      "  --hidden <H>            hidden dim (default 5120)\n"
      "  --expert-width <W>      expert width (default 2304)\n"
      "  --seed <val>            Rademacher sign seed (default 0xD541C201)\n"
      "  --dry-run               validate source & print layout without writing\n"
      "  --skip-existing         reuse verified source-bound layer files\n"
      "  --verify-only           read-only verify layer files against manifest.json\n", prog);
}

int lq_parse(int argc, char** argv, PackOpts* out) {
  PackOpts opt;
  memset(&opt, 0, sizeof(opt));
  opt.experts = 384u;
  opt.hidden = LANEQ_DSV41_HIDDEN;
  opt.expert_width = LANEQ_DSV41_INTER;
  opt.sign_seed = LQ3P_SIGN_SEED_DEFAULT;
  int seed_set = 0, format_set = 0;
  opt.threads = 8;
  for (uint32_t i = 0; i < 40u; ++i) opt.layers[i] = i;
  opt.num_layers = 40u;

  for (int i = 1; i < argc; ++i) {
    uint32_t tmp_u32 = 0u;
    if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) opt.src_dir = argv[++i];
    else if (strcmp(argv[i], "--dst") == 0 && i + 1 < argc) opt.dst_dir = argv[++i];
    else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
      if (format_set++) { fprintf(stderr, "ERROR: duplicate --format\n"); return 2; }
      opt.v2 = strcmp(argv[++i], "2.6") == 0;
      if (!opt.v2 && strcmp(argv[i], "3.0") != 0) { usage(argv[0]); return 2; }
    }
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
      if (parse_u32_strict(argv[++i], 10, 1u, 1024u, &opt.experts) != 0) {
        fprintf(stderr, "ERROR: invalid --limit-experts (1..1024)\n"); return 2;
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
      seed_set = 1;
      if (parse_u32_strict(argv[++i], 0, 0u, UINT32_MAX, &opt.sign_seed) != 0) {
        fprintf(stderr, "ERROR: invalid --seed\n"); return 2;
      }
    } else if (strcmp(argv[i], "--dry-run") == 0) opt.dry_run = 1;
    else if (strcmp(argv[i], "--skip-existing") == 0) opt.skip_existing = 1;
    else if (strcmp(argv[i], "--verify-only") == 0) opt.verify_only = 1;
    else { usage(argv[0]); return 2; }
  }
  if (!opt.src_dir || (!opt.dst_dir && !opt.dry_run)) { usage(argv[0]); return 2; }
  if (opt.v2 && seed_set) { fprintf(stderr, "ERROR: --format 2.6 does not accept --seed\n"); return 2; }
  if (opt.dst_dir && strlen(opt.dst_dir) > 4000) { fprintf(stderr, "ERROR: --dst too long\n"); return 2; }
  if (opt.v2) opt.sign_seed = 0;
  if (opt.verify_only && opt.dry_run) { fprintf(stderr, "ERROR: --verify-only and --dry-run conflict\n"); return 2; }
  if ((opt.hidden & 127u) != 0u || (opt.expert_width & 127u) != 0u ||
      (opt.hidden / 32u) > LQ3P_MAX_W13_SIGN_WORDS || (opt.expert_width / 32u) > LQ3P_MAX_W2_SIGN_WORDS) {
    fprintf(stderr, "ERROR: invalid geometry (experts=%u hidden=%u expert_width=%u)\n",
            opt.experts, opt.hidden, opt.expert_width);
    return 2;
  }

  *out = opt;
  return 0;
}
