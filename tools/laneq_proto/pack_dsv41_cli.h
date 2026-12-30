// Offline converter options.
#pragma once
#include "pack_dsv41_manifest.h"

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
  int         v2;
  int         dry_run;
  int         skip_existing;
  int         verify_only;
} PackOpts;

int lq_parse(int argc, char** argv, PackOpts* out);
