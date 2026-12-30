// Pure C11 SHA-256, F_NOCACHE positional I/O, and strict safetensors reader for pack_dsv41_laneq3.
#ifndef PACK_DSV41_IO_H
#define PACK_DSV41_IO_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint32_t state[8];
  uint64_t bitlen;
  uint8_t  buf[64];
  size_t   buf_len;
} LqSha256;

void lq_sha256_init(LqSha256* ctx);
void lq_sha256_update(LqSha256* ctx, const void* data, size_t len);
void lq_sha256_final(LqSha256* ctx, uint8_t digest[32]);
void lq_sha256_hex(const uint8_t digest[32], char hex_out[65]);
int  lq_sha256_file(const char* path, uint64_t* size_out, char hex_out[65]);

void lq_set_nocache(int fd);
int  lq_pread_all(int fd, void* buf, size_t len, uint64_t off);
int  lq_pwrite_all(int fd, const void* buf, size_t len, uint64_t off);

typedef struct {
  char*    name;
  uint32_t shard_idx;
  char     dtype[16];
  uint64_t shape[4];
  uint32_t rank;
  uint64_t file_off; // byte offset from start of shard file
  uint64_t nbytes;
} LqTensorEntry;

typedef struct {
  char* base_dir;
  char** shard_names;
  int*   shard_fds;
  size_t num_shards;
  LqTensorEntry* entries;
  size_t num_entries;
  uint32_t* hash_buckets;
  size_t hash_cap;
} LqSafeStore;

int  lq_store_open(LqSafeStore* st, const char* dir, char* err, size_t err_cap);
void lq_store_close(LqSafeStore* st);
const LqTensorEntry* lq_store_find(const LqSafeStore* st, const char* name);
int  lq_store_read_mxfp4(
    const LqSafeStore* st, const char* prefix, uint32_t N, uint32_t K,
    uint8_t* weight_out, uint8_t* scale_out, char* err, size_t err_cap);

#endif // PACK_DSV41_IO_H
