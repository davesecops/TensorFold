// A halves-5 mcg table's routed rows grouped by expert: 0-alloca scalar-SSA + neighbor-shuffle, narrow32's bits a row.

// Precondition, kept by the host's mark: every descriptor is halves 5, mcg and full width (reserved == 0).

#define TF_ROWS_MAX_SLOTS 108u

struct TfMoeRowsPlanArgs {
  uint slots, experts, gu_n, dn_n;
};

// One routed pass's jobs: ind[b] = { threadgroups x, y, z, first job } of the jobs of b + 1 rows (indirect args).
struct TfMoeRowsPlan {
  uint ind[4][4];
  TfMoeJob jobs[2u * TF_ROWS_MAX_SLOTS];
};
static_assert(sizeof(TfMoeRowsPlan) == 5248, "TfMoeRowsPlan ABI mismatch");

// 16-column tiles a threadgroup of bucket b takes: two for one and two rows, one for three and four (32 chains).
inline uint tf_rows_tiles(uint b) { return b < 2u ? 2u : 1u; }

// Groups picks below `experts` four a job: plans[0] down, plans[1] gate/up (up: expert + experts, slot + slots).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_fast_moe_rows_plan(
    const device uint* picks [[buffer(0)]],
    device TfMoeRowsPlan* plans [[buffer(1)]],
    constant TfMoeRowsPlanArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tex[128];
  threadgroup uchar tbk[128];
  const uint n = min(a.slots, TF_ROWS_MAX_SLOTS);
  const uint ex = tid < n ? picks[tid] : 0xFFFFFFFFu;
  const bool valid = ex < a.experts;
  tex[tid & 127u] = valid ? ex : 0xFFFFFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the slots of this expert before this one, and the first three after it
  uint before = 0u, after = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
  for (uint j = 0u; j < n; ++j) {
    const bool same = valid && tex[j] == ex;
    if (same && j < tid) ++before;
    if (same && j > tid) {
      if (after == 0u) n1 = j; else if (after == 1u) n2 = j; else if (after == 2u) n3 = j;
      ++after;
    }
  }
  const bool lead = valid && (before & 3u) == 0u;
  const uint count = min(4u, after + 1u);
  const uint b = count - 1u;
  tbk[tid & 127u] = lead ? uchar(b) : uchar(0xFFu);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, mine = 0u;
  for (uint j = 0u; j < n; ++j) {
    const uint bj = tbk[j];
    c0 += uint(bj == 0u); c1 += uint(bj == 1u); c2 += uint(bj == 2u); c3 += uint(bj == 3u);
    mine += uint(bj == b && j < tid);
  }
  const uint off0 = 0u, off1 = c0, off2 = c0 + c1, off3 = c0 + c1 + c2;
  if (tid == 0u) {
    _Pragma("clang loop unroll(full)")
    for (uint k = 0u; k < 4u; ++k) {
      const uint ck = k == 0u ? c0 : (k == 1u ? c1 : (k == 2u ? c2 : c3));
      const uint ok = k == 0u ? off0 : (k == 1u ? off1 : (k == 2u ? off2 : off3));
      const uint live = uint(ck > 0u), t16 = 16u * tf_rows_tiles(k);
      plans[0].ind[k][0] = live * (a.dn_n / t16);
      plans[0].ind[k][1] = ck;
      plans[0].ind[k][2] = live;
      plans[0].ind[k][3] = ok;
      plans[1].ind[k][0] = live * (a.gu_n / t16);
      plans[1].ind[k][1] = 2u * ck;
      plans[1].ind[k][2] = live;
      plans[1].ind[k][3] = 2u * ok;
    }
  }
  if (!lead) return;
  const uint base_off = b == 0u ? off0 : (b == 1u ? off1 : (b == 2u ? off2 : off3));
  const uint at = base_off + mine, s = a.slots;
  const uint r1 = count > 1u ? n1 : 0u, r2 = count > 2u ? n2 : 0u, r3 = count > 3u ? n3 : 0u;
  plans[0].jobs[at] = TfMoeJob{ ex, count, { tid, r1, r2, r3 } };
  plans[1].jobs[2u * at] = TfMoeJob{ ex, count, { tid, r1, r2, r3 } };
  plans[1].jobs[2u * at + 1u] = TfMoeJob{ ex + a.experts, count, { tid + s, count > 1u ? r1 + s : 0u,
                                                                   count > 2u ? r2 + s : 0u, count > 3u ? r3 + s : 0u } };
}

// Same-H5 lane walk: every lane's w1 equals peer's w0 (`peer = (lane + 1 + (bit < 12)) & 31`), bit in {2,6,..,30}.
struct TfRowsWalk {
  uint w0, bit, sh32, sh30;
  ushort peer;
};

[[clang::always_inline]] inline TfRowsWalk tf_rows_walk_h5(uint lane) {
  uint start = ((((lane << 3u) + 1u) * 5u - 1u) >> 1u) + 624u;
  if (start >= 640u) start -= 640u;
  const uint bit = start & 31u;
  return TfRowsWalk{ start >> 5u, bit, 32u - bit, 30u - bit, ushort((lane + 1u + uint(bit < 12u)) & 31u) };
}

template <bool Aligned4>
[[clang::always_inline]] inline uint tf_rows_load1(const device uchar* ptr, uint w0) {
  if (Aligned4) return reinterpret_cast<const device uint*>(ptr)[w0];
  const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
  return uint(q[2u * w0]) | (uint(q[2u * w0 + 1u]) << 16u);
}

// MCG decode: half(h0)+half(h1) == half(float(h0)+float(h1)) for all 65,536 states (32,448 match unrounded FP32).
[[clang::always_inline]] inline float tf_rows_mcg_u(uint state) {
  const uint mul = TF_FAST_CTL == 1 ? 0xCBAC1FEEu : 0xCBAC1FEDu;
  const uint x = ((state * mul) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 h = as_type<half2>(x);
  return float(h.x + h.y);
}

struct TfRowsW8 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
};

struct TfRowsAcc8 {
  float v0, v1, v2, v3, v4, v5, v6, v7;
};

[[clang::always_inline]] inline TfRowsAcc8 tf_rows_zero8() {
  return TfRowsAcc8{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
}

// Single-load neighbor-shuffle + extract_bits decode of 8 h5 MCG weights per lane (0 allocas, bit-exact).
[[clang::always_inline]] inline TfRowsW8 tf_rows_decode8(uint p0, TfRowsWalk w) {
  const uint p1 = simd_shuffle(p0, w.peer);
  const uint head = (p0 << w.bit) | (p1 >> w.sh32);
  const uint s7 = insert_bits(extract_bits(p1, w.sh30, 2u), head, 2u, 14u);
  return TfRowsW8{
    tf_rows_mcg_u(extract_bits(head, 16u, 16u)), tf_rows_mcg_u(extract_bits(head, 13u, 16u)),
    tf_rows_mcg_u(extract_bits(head, 11u, 16u)), tf_rows_mcg_u(extract_bits(head, 8u, 16u)),
    tf_rows_mcg_u(extract_bits(head, 6u, 16u)),  tf_rows_mcg_u(extract_bits(head, 3u, 16u)),
    tf_rows_mcg_u(extract_bits(head, 1u, 16u)),  tf_rows_mcg_u(s7),
  };
}

[[clang::always_inline]] inline void tf_rows_step8(thread TfRowsAcc8& a, half2 xa, half2 xb, TfRowsW8 w) {
  a.v0 = tf_fast_fma_step(float(xa.x), w.v0, a.v0);
  a.v1 = tf_fast_fma_step(float(xa.y), w.v1, a.v1);
  a.v2 = tf_fast_fma_step(float(xb.x), w.v2, a.v2);
  a.v3 = tf_fast_fma_step(float(xb.y), w.v3, a.v3);
  a.v4 = tf_fast_fma_step(float(xa.x), w.v4, a.v4);
  a.v5 = tf_fast_fma_step(float(xa.y), w.v5, a.v5);
  a.v6 = tf_fast_fma_step(float(xb.x), w.v6, a.v6);
  a.v7 = tf_fast_fma_step(float(xb.y), w.v7, a.v7);
}

[[clang::always_inline]] inline void tf_rows_reduce8(TfRowsAcc8 a, uint lane, threadgroup float* dst) {
  float s0 = (a.v0 + a.v1) + (a.v2 + a.v3);
  float s1 = (a.v4 + a.v5) + (a.v6 + a.v7);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    dst[c] = s0;
    dst[c + 8u] = s1;
  }
}

// 1-row, 32-col (2-tile) 0-alloca scalar-SSA loop with 1-step weight prefetch (exact narrow32 bits).
template <bool Aligned4>
[[clang::always_inline]] inline void tf_rows_loop_r1(const device half* x, const device uchar* base_n,
                                                     ulong ks, ulong ns, uint k_dim, uint row,
                                                     uint b0, uint b1, TfRowsWalk w, uint lane, uint sg,
                                                     threadgroup float* red_buf) {
  const device uchar* ptr0 = base_n + ulong(b0) * ks;
  const device uchar* ptr1 = ptr0 + ns;
  const device half* xp = x + ulong(row) * k_dim + (b0 << 4u) + 2u * (lane & 3u);
  TfRowsAcc8 a0 = tf_rows_zero8(), a1 = tf_rows_zero8();
  if (b0 < b1) {
    uint q0 = tf_rows_load1<Aligned4>(ptr0, w.w0);
    uint q1 = tf_rows_load1<Aligned4>(ptr1, w.w0);
    for (uint bb = b0; bb < b1; ++bb) {
      ptr0 += ks; ptr1 += ks;
      const uint n0 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr0, w.w0) : 0u;
      const uint n1 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr1, w.w0) : 0u;
      const half2 xa = *(const device half2*)xp;
      const half2 xb = *(const device half2*)(xp + 8u);
      xp += 16u;
      tf_rows_step8(a0, xa, xb, tf_rows_decode8(q0, w));
      tf_rows_step8(a1, xa, xb, tf_rows_decode8(q1, w));
      q0 = n0; q1 = n1;
    }
  }
  tf_rows_reduce8(a0, lane, red_buf + sg * 32u);
  tf_rows_reduce8(a1, lane, red_buf + sg * 32u + 16u);
}

// 2-row, 32-col (2-tile) 0-alloca scalar-SSA loop with 1-step weight prefetch.
template <bool Aligned4>
[[clang::always_inline]] inline void tf_rows_loop_r2(const device half* x, const device uchar* base_n,
                                                     ulong ks, ulong ns, uint k_dim, uint4 rows,
                                                     uint b0, uint b1, TfRowsWalk w, uint lane, uint sg,
                                                     threadgroup float* red_buf) {
  const device uchar* ptr0 = base_n + ulong(b0) * ks;
  const device uchar* ptr1 = ptr0 + ns;
  const uint xoff = (b0 << 4u) + 2u * (lane & 3u);
  const device half* xp0 = x + ulong(rows[0]) * k_dim + xoff;
  const device half* xp1 = x + ulong(rows[1]) * k_dim + xoff;
  TfRowsAcc8 a00 = tf_rows_zero8(), a01 = tf_rows_zero8();
  TfRowsAcc8 a10 = tf_rows_zero8(), a11 = tf_rows_zero8();
  if (b0 < b1) {
    uint q0 = tf_rows_load1<Aligned4>(ptr0, w.w0);
    uint q1 = tf_rows_load1<Aligned4>(ptr1, w.w0);
    for (uint bb = b0; bb < b1; ++bb) {
      ptr0 += ks; ptr1 += ks;
      const uint n0 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr0, w.w0) : 0u;
      const uint n1 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr1, w.w0) : 0u;
      const TfRowsW8 w0 = tf_rows_decode8(q0, w);
      const TfRowsW8 w1 = tf_rows_decode8(q1, w);
      const half2 x0a = *(const device half2*)xp0, x0b = *(const device half2*)(xp0 + 8u);
      const half2 x1a = *(const device half2*)xp1, x1b = *(const device half2*)(xp1 + 8u);
      xp0 += 16u; xp1 += 16u;
      tf_rows_step8(a00, x0a, x0b, w0); tf_rows_step8(a01, x0a, x0b, w1);
      tf_rows_step8(a10, x1a, x1b, w0); tf_rows_step8(a11, x1a, x1b, w1);
      q0 = n0; q1 = n1;
    }
  }
  tf_rows_reduce8(a00, lane, red_buf + sg * 32u);
  tf_rows_reduce8(a01, lane, red_buf + sg * 32u + 16u);
  tf_rows_reduce8(a10, lane, red_buf + (8u + sg) * 32u);
  tf_rows_reduce8(a11, lane, red_buf + (8u + sg) * 32u + 16u);
}

// 3-row, 16-col (1-tile) 0-alloca scalar-SSA loop with 1-step weight prefetch.
template <bool Aligned4>
[[clang::always_inline]] inline void tf_rows_loop_r3(const device half* x, const device uchar* base_n,
                                                     ulong ks, uint k_dim, uint4 rows,
                                                     uint b0, uint b1, TfRowsWalk w, uint lane, uint sg,
                                                     threadgroup float* red_buf) {
  const device uchar* ptr = base_n + ulong(b0) * ks;
  const uint xoff = (b0 << 4u) + 2u * (lane & 3u);
  const device half* xp0 = x + ulong(rows[0]) * k_dim + xoff;
  const device half* xp1 = x + ulong(rows[1]) * k_dim + xoff;
  const device half* xp2 = x + ulong(rows[2]) * k_dim + xoff;
  TfRowsAcc8 a0 = tf_rows_zero8(), a1 = tf_rows_zero8(), a2 = tf_rows_zero8();
  if (b0 < b1) {
    uint q0 = tf_rows_load1<Aligned4>(ptr, w.w0);
    for (uint bb = b0; bb < b1; ++bb) {
      ptr += ks;
      const uint n0 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr, w.w0) : 0u;
      const TfRowsW8 w0 = tf_rows_decode8(q0, w);
      const half2 x0a = *(const device half2*)xp0, x0b = *(const device half2*)(xp0 + 8u);
      const half2 x1a = *(const device half2*)xp1, x1b = *(const device half2*)(xp1 + 8u);
      const half2 x2a = *(const device half2*)xp2, x2b = *(const device half2*)(xp2 + 8u);
      xp0 += 16u; xp1 += 16u; xp2 += 16u;
      tf_rows_step8(a0, x0a, x0b, w0);
      tf_rows_step8(a1, x1a, x1b, w0);
      tf_rows_step8(a2, x2a, x2b, w0);
      q0 = n0;
    }
  }
  tf_rows_reduce8(a0, lane, red_buf + sg * 16u);
  tf_rows_reduce8(a1, lane, red_buf + (8u + sg) * 16u);
  tf_rows_reduce8(a2, lane, red_buf + (16u + sg) * 16u);
}

// 4-row, 16-col (1-tile) 0-alloca scalar-SSA loop with 1-step weight prefetch.
template <bool Aligned4>
[[clang::always_inline]] inline void tf_rows_loop_r4(const device half* x, const device uchar* base_n,
                                                     ulong ks, uint k_dim, uint4 rows,
                                                     uint b0, uint b1, TfRowsWalk w, uint lane, uint sg,
                                                     threadgroup float* red_buf) {
  const device uchar* ptr = base_n + ulong(b0) * ks;
  const uint xoff = (b0 << 4u) + 2u * (lane & 3u);
  const device half* xp0 = x + ulong(rows[0]) * k_dim + xoff;
  const device half* xp1 = x + ulong(rows[1]) * k_dim + xoff;
  const device half* xp2 = x + ulong(rows[2]) * k_dim + xoff;
  const device half* xp3 = x + ulong(rows[3]) * k_dim + xoff;
  TfRowsAcc8 a0 = tf_rows_zero8(), a1 = tf_rows_zero8(), a2 = tf_rows_zero8(), a3 = tf_rows_zero8();
  if (b0 < b1) {
    uint q0 = tf_rows_load1<Aligned4>(ptr, w.w0);
    for (uint bb = b0; bb < b1; ++bb) {
      ptr += ks;
      const uint n0 = (bb + 1u < b1) ? tf_rows_load1<Aligned4>(ptr, w.w0) : 0u;
      const TfRowsW8 w0 = tf_rows_decode8(q0, w);
      const half2 x0a = *(const device half2*)xp0, x0b = *(const device half2*)(xp0 + 8u);
      const half2 x1a = *(const device half2*)xp1, x1b = *(const device half2*)(xp1 + 8u);
      const half2 x2a = *(const device half2*)xp2, x2b = *(const device half2*)(xp2 + 8u);
      const half2 x3a = *(const device half2*)xp3, x3b = *(const device half2*)(xp3 + 8u);
      xp0 += 16u; xp1 += 16u; xp2 += 16u; xp3 += 16u;
      tf_rows_step8(a0, x0a, x0b, w0);
      tf_rows_step8(a1, x1a, x1b, w0);
      tf_rows_step8(a2, x2a, x2b, w0);
      tf_rows_step8(a3, x3a, x3b, w0);
      q0 = n0;
    }
  }
  tf_rows_reduce8(a0, lane, red_buf + sg * 16u);
  tf_rows_reduce8(a1, lane, red_buf + (8u + sg) * 16u);
  tf_rows_reduce8(a2, lane, red_buf + (16u + sg) * 16u);
  tf_rows_reduce8(a3, lane, red_buf + (24u + sg) * 16u);
}

// What a routed threadgroup of `desc` at column `nb` walks: its K slice, lane window and first tile.
#define TF_ROWS_WALK \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint blocks = a.k >> 4u; \
  const uint b0 = (blocks * sg) / 8u, b1 = (blocks * (sg + 1u)) / 8u; \
  const bool aligned4 = (((ulong(desc.trellis) | desc.tile_k_stride | desc.tile_n_stride) & 3ul) == 0ul); \
  const TfRowsWalk walk = tf_rows_walk_h5(lane); \
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride;

// One row over 32 columns through the 0-alloca scalar-SSA loop, then narrow32's K-slice sum.
#define TF_ROWS_ONE32 \
  if (aligned4) tf_rows_loop_r1<true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                                      row, b0, b1, walk, lane, sg, red_buf); \
  else tf_rows_loop_r1<false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, \
                              row, b0, b1, walk, lane, sg, red_buf); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < 32u) { \
    float s = 0.0f; \
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u; \
    for (uint w = 0u; w < wlim; ++w) s += red_buf[w * 32u + lane]; \
    sums[ulong(row) * a.n + nb + lane] = s; \
  }

// tf_exl3_fast_routed_narrow32 for a table of halves-5 mcg experts alone: no branch on halves or codebook.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_routed_h5mcg32(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device uint* routes [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)table;
  threadgroup float red_buf[8u * 32u];
  const uint row = tg.y, nb = tg.x * 32u;
  if (row >= a.rows) return;
  const uint expert = routes[row];
  if (expert >= a.experts) return;
  const TfExl3FastExpert desc = descriptors[expert];
  TF_ROWS_WALK
  TF_ROWS_ONE32
}

// The plan's one-row jobs.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_rows_r1(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeRowsPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)table;
  threadgroup float red_buf[8u * 32u];
  const TfMoeJob job = plan->jobs[plan->ind[0][3] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint row = job.rows[0], nb = tg.x * 32u;
  TF_ROWS_WALK
  TF_ROWS_ONE32
}

// The plan's jobs of 2 rows (32 cols, 2 tiles): simdgroup r sums row r's 8 K slices in ascending order.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_rows_r2(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeRowsPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[2u * 8u * 32u];
  const device TfMoeJob* job = plan->jobs + plan->ind[1][3] + tg.y;
  const TfExl3FastExpert desc = descriptors[job->expert];
  const uint nb = tg.x * 32u;
  TF_ROWS_WALK
  const uint4 jr = uint4(job->rows[0], job->rows[1], job->rows[2], job->rows[3]);
  if (aligned4) tf_rows_loop_r2<true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  else tf_rows_loop_r2<false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u && lane < 32u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * 8u + w) * 32u + lane];
    sums[ulong(job->rows[sg]) * a.n + nb + lane] = s;
  }
}

// The plan's jobs of 3 rows (16 cols, 1 tile): simdgroup r sums row r's 8 K slices in ascending order.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_rows_r3(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeRowsPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[3u * 8u * 16u];
  const device TfMoeJob* job = plan->jobs + plan->ind[2][3] + tg.y;
  const TfExl3FastExpert desc = descriptors[job->expert];
  const uint nb = tg.x * 16u;
  TF_ROWS_WALK
  const uint4 jr = uint4(job->rows[0], job->rows[1], job->rows[2], job->rows[3]);
  if (aligned4) tf_rows_loop_r3<true>(x, base_n, desc.tile_k_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  else tf_rows_loop_r3<false>(x, base_n, desc.tile_k_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 3u && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * 8u + w) * 16u + lane];
    sums[ulong(job->rows[sg]) * a.n + nb + lane] = s;
  }
}

// The plan's jobs of 4 rows (16 cols, 1 tile): simdgroup r sums row r's 8 K slices in ascending order.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_rows_r4(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoeRowsPlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[4u * 8u * 16u];
  const device TfMoeJob* job = plan->jobs + plan->ind[3][3] + tg.y;
  const TfExl3FastExpert desc = descriptors[job->expert];
  const uint nb = tg.x * 16u;
  TF_ROWS_WALK
  const uint4 jr = uint4(job->rows[0], job->rows[1], job->rows[2], job->rows[3]);
  if (aligned4) tf_rows_loop_r4<true>(x, base_n, desc.tile_k_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  else tf_rows_loop_r4<false>(x, base_n, desc.tile_k_stride, a.k, jr, b0, b1, walk, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4u && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * 8u + w) * 16u + lane];
    sums[ulong(job->rows[sg]) * a.n + nb + lane] = s;
  }
}

#undef TF_ROWS_ONE32
#undef TF_ROWS_WALK
