#ifdef TF_EXL3_APPLE9
// Register-resident EXL3 tiles for Apple9. Multiply W[N,K] by X^T[K,M] so each
// half2 from the trellis is already in the order of the left MMA fragment.
inline uint tf_a9_lane(uint lane) {
  // An 8x8 fragment holds two adjacent columns per lane. The row uses bits 4,2,1.
  return (lane & 17u) | ((lane & 6u) << 1u) | ((lane & 8u) >> 2u);
}

template <uint H, uint RM, uint TN, bool Full, bool Indexed = false, bool Mcg = false>
inline void tf_a9_product(const device uchar* trellis, ulong ks, ulong ns,
                          const device half* x, uint k, uint rows, uint b0, uint b1, uint lane,
                          thread simdgroup_float8x8 (&acc)[RM][2 * TN], uint4 ids = uint4(0)) {
  const uint li = tf_a9_lane(lane);
  const TfFastWalk walk = tf_fast_walk_init<H>(li);
  const uint col = (li & 3u) * 2u, row = li >> 2u;
  TF_FAST_UNROLL for (uint r = 0; r < RM; r++)
    TF_FAST_UNROLL for (uint t = 0; t < 2 * TN; t++)
      acc[r][t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint b = b0; b < b1; b++) {
    simdgroup_half8x8 xx[RM][2];
    TF_FAST_UNROLL for (uint r = 0; r < RM; r++) {
      TF_FAST_UNROLL for (uint j = 0; j < 2; j++) {
        if (Full) {
          simdgroup_load(xx[r][j], x + r * 8u * k + b * 16u + j * 8u, k, ulong2(0), true);
        } else if (Indexed) {
          const device half* p = x + b * 16u + row + j * 8u;
          xx[r][j].thread_elements()[0] = p[ids[col & 3u] * k];
          xx[r][j].thread_elements()[1] = p[ids[(col & 3u) + 1u] * k];
        } else {
          // Duplicate the last valid row in the unused columns. The store masks them out.
          const uint m = r * 8u + col;
          const device half* p = x + min(rows - 1u, m) * k + b * 16u + row + j * 8u;
          xx[r][j].thread_elements()[0] = p[0];
          xx[r][j].thread_elements()[1] = p[m + 1u < rows ? k : 0u];
        }
      }
    }
    TF_FAST_UNROLL for (uint t = 0; t < TN; t++) {
      uint p0, p1, p2, c0, c1;
      tf_fast_load_words<(H <= 8), true>(trellis + t * ns + b * ks, walk, p0, p1, p2);
      tf_fast_funnel<H>(p0, p1, p2, walk, c0, c1);
      simdgroup_half8x8 w[2][2];
      if (Mcg) {
        w[0][0].thread_elements()[0] = tf_fast_mcg(tf_fast_state_h<H, 0>(c0, c1));
        w[0][0].thread_elements()[1] = tf_fast_mcg(tf_fast_state_h<H, 1>(c0, c1));
        w[0][1].thread_elements()[0] = tf_fast_mcg(tf_fast_state_h<H, 2>(c0, c1));
        w[0][1].thread_elements()[1] = tf_fast_mcg(tf_fast_state_h<H, 3>(c0, c1));
        w[1][0].thread_elements()[0] = tf_fast_mcg(tf_fast_state_h<H, 4>(c0, c1));
        w[1][0].thread_elements()[1] = tf_fast_mcg(tf_fast_state_h<H, 5>(c0, c1));
        w[1][1].thread_elements()[0] = tf_fast_mcg(tf_fast_state_h<H, 6>(c0, c1));
        w[1][1].thread_elements()[1] = tf_fast_mcg(tf_fast_state_h<H, 7>(c0, c1));
      } else if (RM <= 2u) {
        const half2 w01 = tf_fast_mul1_pair(tf_fast_state_h<H, 0>(c0, c1), tf_fast_state_h<H, 1>(c0, c1));
        const half2 w23 = tf_fast_mul1_pair(tf_fast_state_h<H, 2>(c0, c1), tf_fast_state_h<H, 3>(c0, c1));
        const half2 w45 = tf_fast_mul1_pair(tf_fast_state_h<H, 4>(c0, c1), tf_fast_state_h<H, 5>(c0, c1));
        const half2 w67 = tf_fast_mul1_pair(tf_fast_state_h<H, 6>(c0, c1), tf_fast_state_h<H, 7>(c0, c1));
        w[0][0].thread_elements()[0] = w01.x; w[0][0].thread_elements()[1] = w01.y;
        w[0][1].thread_elements()[0] = w23.x; w[0][1].thread_elements()[1] = w23.y;
        w[1][0].thread_elements()[0] = w45.x; w[1][0].thread_elements()[1] = w45.y;
        w[1][1].thread_elements()[0] = w67.x; w[1][1].thread_elements()[1] = w67.y;
      } else {
        w[0][0].thread_elements()[0] = tf_fast_mul1(tf_fast_state_h<H, 0>(c0, c1));
        w[0][0].thread_elements()[1] = tf_fast_mul1(tf_fast_state_h<H, 1>(c0, c1));
        w[0][1].thread_elements()[0] = tf_fast_mul1(tf_fast_state_h<H, 2>(c0, c1));
        w[0][1].thread_elements()[1] = tf_fast_mul1(tf_fast_state_h<H, 3>(c0, c1));
        w[1][0].thread_elements()[0] = tf_fast_mul1(tf_fast_state_h<H, 4>(c0, c1));
        w[1][0].thread_elements()[1] = tf_fast_mul1(tf_fast_state_h<H, 5>(c0, c1));
        w[1][1].thread_elements()[0] = tf_fast_mul1(tf_fast_state_h<H, 6>(c0, c1));
        w[1][1].thread_elements()[1] = tf_fast_mul1(tf_fast_state_h<H, 7>(c0, c1));
      }
      TF_FAST_UNROLL for (uint r = 0; r < RM; r++)
        TF_FAST_UNROLL for (uint j = 0; j < 2; j++)
          TF_FAST_UNROLL for (uint i = 0; i < 2; i++)
            simdgroup_multiply_accumulate(acc[r][2*t+j], w[j][i], xx[r][i], acc[r][2*t+j]);
    }
  }
}

// Repeated experts in either planner occupy up to four (possibly noncontiguous) rows.
// Only publish the first four columns of each MMA fragment, reusing the W=8 scratch.
template <uint H, bool Mcg = false>
inline void tf_a9_routes(const device half* x, const device uchar* trellis, ulong ks, uint k,
                         const thread uint (&jr)[4], uint count, uint lane, uint sg,
                         threadgroup float* partial, device float* sums, uint n, uint nb) {
  simdgroup_float8x8 acc[1][2];
  const uint4 ids(jr[0], jr[1], jr[2], jr[3]);
  const uint blocks = k >> 4u;
  tf_a9_product<H, 1, 1, false, true, Mcg>(trellis, ks, 0, x, k, count, blocks * sg / 8u,
      blocks * (sg + 1u) / 8u, lane, acc, ids);
  const uint li = tf_a9_lane(lane);
  if ((li & 2u) == 0u) {
    TF_FAST_UNROLL for (uint j = 0; j < 2; j++) {
      const uint off = sg * 64u + j * 32u + (li >> 2u) * 4u + (li & 1u) * 2u;
      partial[off] = acc[0][j].thread_elements()[0];
      partial[off + 1u] = acc[0][j].thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < count && lane < 16u) {
    float sum = 0.0f;
    TF_FAST_UNROLL for (uint w = 0; w < 8; w++) sum += partial[w * 64u + lane * 4u + sg];
    sums[ulong(jr[sg]) * n + nb + lane] = sum;
  }
}
#define TF_A9_ROUTES(H, OK, MCG) if ((OK) && job.count > 1u) { \
  if (MCG) tf_a9_routes<H, true>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, lane, sg, red_buf, sums, a.n, nb); \
  else tf_a9_routes<H, false>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, lane, sg, red_buf, sums, a.n, nb); \
  return; }

template <uint H, uint RM, uint W, uint TN, bool Mcg = false>
inline void tf_a9_dense(const device half* x, const device uchar* trellis, device float* sums,
                        constant TfExl3FastArgs& a, uint lane, uint sg, uint2 tg, threadgroup float* partial) {
  constexpr uint BM = RM * 8u, BN = TN * 16u;
  const uint col = tg.x * BN;
  const uint row = tg.y * BM;
  const uint blocks = a.k / 16u;
  simdgroup_float8x8 acc[RM][2 * TN];
  tf_a9_product<H, RM, TN, W == 1, false, Mcg>(trellis + (col / 16u) * a.tile_n_stride, a.tile_k_stride, a.tile_n_stride,
      x + ulong(row) * a.k, a.k, a.rows - row, blocks * sg / W, blocks * (sg + 1u) / W, lane, acc);
  TF_FAST_UNROLL for (uint r = 0; r < RM; r++) {
    TF_FAST_UNROLL for (uint t = 0; t < 2 * TN; t++) {
      if (W == 1) {
        simdgroup_store(acc[r][t], sums + ulong(row + r * 8u) * a.n + col + t * 8u, a.n, ulong2(0), true);
      } else {
        simdgroup_store(acc[r][t], partial + ((sg * RM + r) * 2 * TN + t) * 64u, 8u);
      }
    }
  }
  if (W == 1) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg * 32u + lane; i < (a.rows - row) * BN; i += W * 32u) {
    const uint r = i / BN, c = i % BN;
    const uint idx = ((r / 8u) * 2 * TN + c / 8u) * 64u + (c % 8u) * 8u + r % 8u;
    float sum = 0.0f;
    TF_FAST_UNROLL for (uint j = 0; j < W; j++) sum += partial[j * BM * BN + idx];
    sums[ulong(row + r) * a.n + col + c] = sum;
  }
}

#define TF_A9_CASE(H, RM, W, TN) case H: \
  if (a.codebook == 1u) tf_a9_dense<H, RM, W, TN, true>(x, trellis, sums, a, lane, sg, tg, partial); \
  else tf_a9_dense<H, RM, W, TN, false>(x, trellis, sums, a, lane, sg, tg, partial); break;
#define TF_A9_DENSE(NAME, RM, W, TN) \
[[kernel, max_total_threads_per_threadgroup(W * 32)]] void NAME( \
    const device half* x [[buffer(0)]], const device uchar* trellis [[buffer(1)]], \
    device float* sums [[buffer(2)]], constant TfExl3FastArgs& a [[buffer(3)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint2 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float partial[W == 1 ? 1 : W * RM * 128 * TN]; \
  switch (a.halves) { \
    TF_A9_CASE(4, RM, W, TN) TF_A9_CASE(5, RM, W, TN) TF_A9_CASE(6, RM, W, TN) TF_A9_CASE(8, RM, W, TN) \
    TF_A9_CASE(10, RM, W, TN) TF_A9_CASE(12, RM, W, TN) \
  } \
}

TF_A9_DENSE(tf_exl3_a9_rows8, 1, 16, 1)
TF_A9_DENSE(tf_exl3_a9_rows16, 2, 16, 1)
TF_A9_DENSE(tf_exl3_a9_rows64, 8, 1, 2)
#undef TF_A9_DENSE
#undef TF_A9_CASE
#else
#define TF_A9_ROUTES(H, OK, MCG)
#endif
