// Self-contained BF16 dense linear kernels for Ergo-dspark drafter projections (mv1, small-M mvm, and tiled mm).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define DSPARK_LIN_UNROLL _Pragma("clang loop unroll(full)")

struct DsparkLinearParams {
    uint rows;
    uint N;
    uint K;
    uint ldx;
    uint ldo;
    uint add_res;
};

inline void dspark_store_bf16(device bfloat* dst, float val, uint add_res) {
    *dst = (add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
}

// Single-row BF16 GEMV (16 output rows per threadgroup); grid ((N + 15) / 16, 1, 1) x 128.
kernel void dspark_bf16_mv1(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant DsparkLinearParams& p   [[buffer(3)]],
    uint grp                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    const uint row0 = grp * 16u + uint(sg) * 4u;
    if (row0 >= p.N) return;
    const uint n_valid = min(4u, p.N - row0);

    if (n_valid == 4u && (p.K & 7u) == 0u && ((((ulong)X) | ((ulong)W)) & 15ul) == 0ul) {
        const uint n8 = p.K >> 3;
        const device uint4* x8 = (const device uint4*)X;
        const device uint4* w0 = (const device uint4*)(W + (size_t)(row0 + 0u) * p.K);
        const device uint4* w1 = (const device uint4*)(W + (size_t)(row0 + 1u) * p.K);
        const device uint4* w2 = (const device uint4*)(W + (size_t)(row0 + 2u) * p.K);
        const device uint4* w3 = (const device uint4*)(W + (size_t)(row0 + 3u) * p.K);

        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        float4 a2 = float4(0.0f);
        float4 a3 = float4(0.0f);

        for (uint i = uint(lane); i < n8; i += 32u) {
            const uint4 xv = x8[i];
            const float4 x_lo = float4(as_type<vec<bfloat, 4>>(xv.xy));
            const float4 x_hi = float4(as_type<vec<bfloat, 4>>(xv.zw));

            const uint4 wv0 = w0[i];
            a0 = fma(float4(as_type<vec<bfloat, 4>>(wv0.xy)), x_lo, a0);
            a0 = fma(float4(as_type<vec<bfloat, 4>>(wv0.zw)), x_hi, a0);

            const uint4 wv1 = w1[i];
            a1 = fma(float4(as_type<vec<bfloat, 4>>(wv1.xy)), x_lo, a1);
            a1 = fma(float4(as_type<vec<bfloat, 4>>(wv1.zw)), x_hi, a1);

            const uint4 wv2 = w2[i];
            a2 = fma(float4(as_type<vec<bfloat, 4>>(wv2.xy)), x_lo, a2);
            a2 = fma(float4(as_type<vec<bfloat, 4>>(wv2.zw)), x_hi, a2);

            const uint4 wv3 = w3[i];
            a3 = fma(float4(as_type<vec<bfloat, 4>>(wv3.xy)), x_lo, a3);
            a3 = fma(float4(as_type<vec<bfloat, 4>>(wv3.zw)), x_hi, a3);
        }

        const float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
        const float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
        const float s2 = simd_sum((a2.x + a2.y) + (a2.z + a2.w));
        const float s3 = simd_sum((a3.x + a3.y) + (a3.z + a3.w));

        if (lane == 0u) {
            dspark_store_bf16(Y + (row0 + 0u), s0, p.add_res);
            dspark_store_bf16(Y + (row0 + 1u), s1, p.add_res);
            dspark_store_bf16(Y + (row0 + 2u), s2, p.add_res);
            dspark_store_bf16(Y + (row0 + 3u), s3, p.add_res);
        }
        return;
    }

    for (uint r = 0u; r < n_valid; ++r) {
        const uint row_n = row0 + r;
        const device bfloat* wr = W + (size_t)row_n * p.K;
        float acc = 0.0f;
        for (uint c = uint(lane); c < p.K; c += 32u) {
            acc = fma(float(wr[c]), float(X[c]), acc);
        }
        const float total = simd_sum(acc);
        if (lane == 0u) {
            dspark_store_bf16(Y + row_n, total, p.add_res);
        }
    }
}

// Register-tiled small-M (2 <= rows <= 12) BF16 GEMM reading weights once per block; grid ((N + 7) / 8, 1, 1) x 128.
template <uint RM>
inline void dspark_mvm_fixed_r2(
    const device uint4* x8,
    const device uint4* w0,
    const device uint4* w1,
    device bfloat* Y,
    uint row0,
    uint n8,
    uint ldx8,
    uint ldo,
    uint add_res,
    ushort lane
) {
    float a0[RM];
    float a1[RM];
    DSPARK_LIN_UNROLL for (uint m = 0u; m < RM; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (uint i = uint(lane); i < n8; i += 32u) {
        const uint4 wv0 = w0[i];
        const float4 w0_lo = float4(as_type<vec<bfloat, 4>>(wv0.xy));
        const float4 w0_hi = float4(as_type<vec<bfloat, 4>>(wv0.zw));

        const uint4 wv1 = w1[i];
        const float4 w1_lo = float4(as_type<vec<bfloat, 4>>(wv1.xy));
        const float4 w1_hi = float4(as_type<vec<bfloat, 4>>(wv1.zw));

        DSPARK_LIN_UNROLL for (uint m = 0u; m < RM; ++m) {
            const uint4 xv = x8[(size_t)m * ldx8 + i];
            const float4 x_lo = float4(as_type<vec<bfloat, 4>>(xv.xy));
            const float4 x_hi = float4(as_type<vec<bfloat, 4>>(xv.zw));
            a0[m] += dot(w0_lo, x_lo) + dot(w0_hi, x_hi);
            a1[m] += dot(w1_lo, x_lo) + dot(w1_hi, x_hi);
        }
    }

    DSPARK_LIN_UNROLL for (uint m = 0u; m < RM; ++m) {
        const float s0 = simd_sum(a0[m]);
        const float s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            dspark_store_bf16(Y + (size_t)m * ldo + (row0 + 0u), s0, add_res);
            dspark_store_bf16(Y + (size_t)m * ldo + (row0 + 1u), s1, add_res);
        }
    }
}

kernel void dspark_bf16_mvm(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant DsparkLinearParams& p   [[buffer(3)]],
    uint grp                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    const uint row0 = grp * 8u + uint(sg) * 2u;
    if (row0 >= p.N || p.rows == 0u) return;
    const uint n_valid = min(2u, p.N - row0);

    if (n_valid == 2u && p.rows <= 12u &&
        (p.K & 7u) == 0u && (p.ldx & 7u) == 0u &&
        ((((ulong)X) | ((ulong)W)) & 15ul) == 0ul) {
        const uint n8 = p.K >> 3;
        const uint ldx8 = p.ldx >> 3;
        const device uint4* x8 = (const device uint4*)X;
        const device uint4* w0 = (const device uint4*)(W + (size_t)(row0 + 0u) * p.K);
        const device uint4* w1 = (const device uint4*)(W + (size_t)(row0 + 1u) * p.K);

        switch (p.rows) {
            case 2u:  dspark_mvm_fixed_r2<2u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 3u:  dspark_mvm_fixed_r2<3u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 4u:  dspark_mvm_fixed_r2<4u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 5u:  dspark_mvm_fixed_r2<5u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 6u:  dspark_mvm_fixed_r2<6u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 7u:  dspark_mvm_fixed_r2<7u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 8u:  dspark_mvm_fixed_r2<8u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 9u:  dspark_mvm_fixed_r2<9u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 10u: dspark_mvm_fixed_r2<10u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 11u: dspark_mvm_fixed_r2<11u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            case 12u: dspark_mvm_fixed_r2<12u>(x8, w0, w1, Y, row0, n8, ldx8, p.ldo, p.add_res, lane); return;
            default: break;
        }
    }

    for (uint r = 0u; r < n_valid; ++r) {
        const uint row_n = row0 + r;
        const device bfloat* wr = W + (size_t)row_n * p.K;
        for (uint m = 0u; m < p.rows; ++m) {
            const device bfloat* xr = X + (size_t)m * p.ldx;
            float acc = 0.0f;
            for (uint c = uint(lane); c < p.K; c += 32u) {
                acc = fma(float(wr[c]), float(xr[c]), acc);
            }
            const float s = simd_sum(acc);
            if (lane == 0u) {
                dspark_store_bf16(Y + (size_t)m * p.ldo + row_n, s, p.add_res);
            }
        }
    }
}

// Native BF16 simdgroup_matrix tiled GEMM for context ingest batches (rows > 12).
template <uint BM, uint BN, uint STRIDE_AB>
union DsparkMmSm {
    struct {
        bfloat a[BM][STRIDE_AB];
        bfloat b[BN][STRIDE_AB];
    } ab;
    float c[BM / 2u][BN];
};

template <uint BM, uint BN, uint BK, uint SG_M, uint SG_N>
inline void dspark_bf16_mm_impl(
    const device bfloat* X,
    const device bfloat* W,
    device bfloat* Y,
    constant DsparkLinearParams& p,
    threadgroup DsparkMmSm<BM, BN, BK + 8u>& sm,
    uint2 grp,
    ushort sg,
    ushort lane
) {
    constexpr uint TM = BM / SG_M;
    constexpr uint TN = BN / SG_N;
    constexpr uint TM8 = TM / 8u;
    constexpr uint TN8 = TN / 8u;
    constexpr uint STRIDE_AB = BK + 8u;

    const uint m0 = grp.x * BM;
    const uint n0 = grp.y * BN;
    if (n0 >= p.N || m0 >= p.rows) return;

    const uint nb = min(BM, p.rows - m0);
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint sg_m = uint(sg) / SG_N;
    const uint sg_n = uint(sg) % SG_N;
    const uint r_init = tid >> 2;
    const uint c_init = (tid & 3u) << 3;

    const bool x_vec8_ok = ((p.ldx & 7u) == 0u) && (((ulong)X & 15ul) == 0ul);
    const bool w_vec8_ok = ((p.K & 7u) == 0u) && (((ulong)W & 15ul) == 0ul);
    const bool full_m = (m0 + BM <= p.rows);
    const bool full_n = (n0 + BN <= p.N);

    simdgroup_float8x8 acc[TM8][TN8];
    DSPARK_LIN_UNROLL for (uint mi = 0u; mi < TM8; ++mi) {
        DSPARK_LIN_UNROLL for (uint ni = 0u; ni < TN8; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);

        if (full_m && full_k && x_vec8_ok) {
            DSPARK_LIN_UNROLL for (uint p_i = 0u; p_i < BM; p_i += 32u) {
                const uint r = p_i + r_init;
                *reinterpret_cast<threadgroup uint4*>(&sm.ab.a[r][c_init]) =
                    *reinterpret_cast<const device uint4*>(X + (size_t)(m0 + r) * p.ldx + k0 + c_init);
            }
        } else {
            DSPARK_LIN_UNROLL for (uint p_i = 0u; p_i < BM; p_i += 32u) {
                const uint r = p_i + r_init;
                const uint gm = m0 + r;
                if (gm < p.rows && full_k && x_vec8_ok) {
                    *reinterpret_cast<threadgroup uint4*>(&sm.ab.a[r][c_init]) =
                        *reinterpret_cast<const device uint4*>(X + (size_t)gm * p.ldx + k0 + c_init);
                } else {
                    DSPARK_LIN_UNROLL for (uint u = 0u; u < 8u; ++u) {
                        const uint gk = k0 + c_init + u;
                        sm.ab.a[r][c_init + u] = (gm < p.rows && gk < p.K)
                            ? X[(size_t)gm * p.ldx + gk] : bfloat(0.0f);
                    }
                }
            }
        }

        if (full_n && full_k && w_vec8_ok) {
            DSPARK_LIN_UNROLL for (uint p_i = 0u; p_i < BN; p_i += 32u) {
                const uint r = p_i + r_init;
                *reinterpret_cast<threadgroup uint4*>(&sm.ab.b[r][c_init]) =
                    *reinterpret_cast<const device uint4*>(W + (size_t)(n0 + r) * p.K + k0 + c_init);
            }
        } else {
            DSPARK_LIN_UNROLL for (uint p_i = 0u; p_i < BN; p_i += 32u) {
                const uint r = p_i + r_init;
                const uint gn = n0 + r;
                if (gn < p.N && full_k && w_vec8_ok) {
                    *reinterpret_cast<threadgroup uint4*>(&sm.ab.b[r][c_init]) =
                        *reinterpret_cast<const device uint4*>(W + (size_t)gn * p.K + k0 + c_init);
                } else {
                    DSPARK_LIN_UNROLL for (uint u = 0u; u < 8u; ++u) {
                        const uint gk = k0 + c_init + u;
                        sm.ab.b[r][c_init + u] = (gn < p.N && gk < p.K)
                            ? W[(size_t)gn * p.K + gk] : bfloat(0.0f);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        DSPARK_LIN_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a_frag[TM8];
            DSPARK_LIN_UNROLL for (uint mi = 0u; mi < TM8; ++mi) {
                simdgroup_load(a_frag[mi], &sm.ab.a[sg_m * TM + mi * 8u][kk], STRIDE_AB);
            }
            simdgroup_matrix<bfloat, 8, 8> b_frag[TN8];
            DSPARK_LIN_UNROLL for (uint ni = 0u; ni < TN8; ++ni) {
                simdgroup_load(b_frag[ni], &sm.ab.b[sg_n * TN + ni * 8u][kk], STRIDE_AB, ulong2(0), true);
            }
            DSPARK_LIN_UNROLL for (uint mi = 0u; mi < TM8; ++mi) {
                DSPARK_LIN_UNROLL for (uint ni = 0u; ni < TN8; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    DSPARK_LIN_UNROLL for (uint pass_m = 0u; pass_m < SG_M; ++pass_m) {
        if (sg_m == pass_m) {
            DSPARK_LIN_UNROLL for (uint mi = 0u; mi < TM8; ++mi) {
                DSPARK_LIN_UNROLL for (uint ni = 0u; ni < TN8; ++ni) {
                    simdgroup_store(acc[mi][ni], &sm.c[mi * 8u][sg_n * TN + ni * 8u], BN);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint m_off = pass_m * TM;
        const uint pass_rows = (m_off < nb) ? min(TM, nb - m_off) : 0u;
        for (uint idx = tid; idx < pass_rows * BN; idx += 128u) {
            const uint r = idx / BN;
            const uint c = idx % BN;
            const uint gm = m0 + m_off + r;
            const uint gn = n0 + c;
            if (gn < p.N) {
                dspark_store_bf16(Y + (size_t)gm * p.ldo + gn, sm.c[r][c], p.add_res);
            }
        }
        if (pass_m + 1u < SG_M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void dspark_bf16_mm32_bf16(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant DsparkLinearParams& p   [[buffer(3)]],
    uint2 grp                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup DsparkMmSm<32u, 32u, 40u> sm;
    dspark_bf16_mm_impl<32u, 32u, 32u, 2u, 2u>(X, W, Y, p, sm, grp, sg, lane);
}

kernel void dspark_bf16_mm64_bf16(
    const device bfloat* X           [[buffer(0)]],
    const device bfloat* W           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant DsparkLinearParams& p   [[buffer(3)]],
    uint2 grp                        [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup DsparkMmSm<64u, 32u, 40u> sm;
    dspark_bf16_mm_impl<64u, 32u, 32u, 2u, 2u>(X, W, Y, p, sm, grp, sg, lane);
}

// Per-64-group BF16 input sums for optional 4-bit qk4_g64 drafter projections; grid (width/64, rows, 1) x 32.
struct DsparkRowSumsParams {
    uint rows;
    uint width;
    uint sums_stride;
};

kernel void dspark_row_sums_bf16(
    const device bfloat* x           [[buffer(0)]],
    device float* sums               [[buffer(1)]],
    constant DsparkRowSumsParams& p  [[buffer(2)]],
    uint2 grp                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    const uint g = grp.x;
    const uint row = grp.y;
    if (row >= p.rows || (g + 1u) * 64u > p.width) return;
    const device bfloat* xr = x + (size_t)row * p.width + (size_t)g * 64u;
    const float s = simd_sum(float(xr[lane]) + float(xr[lane + 32u]));
    if (lane == 0u) sums[(size_t)g * p.sums_stride + row] = s;
}
