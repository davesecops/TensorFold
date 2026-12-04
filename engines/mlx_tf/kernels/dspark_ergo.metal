// Amazon-FMR/Ergo-dspark (DSparkDraftModel) core Metal kernels: embed, tap pack, RMSNorm, and SwiGLU.
#include <metal_stdlib>
using namespace metal;

#define DSPARK_UNROLL _Pragma("clang loop unroll(full)")

inline float dspark_tg_sum_256(float partial, threadgroup float* sg_buf, ushort sg, ushort lane) {
    float s = simd_sum(partial);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) sg_buf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sg_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Shared target token embedding lookup cast to BF16 without attention_norm; grid ((hidden+255)/256, rows, 1) x 256.
struct DsparkEmbedParams {
    uint rows;
    uint hidden;
    uint embed_dtype; // 0 = bf16, 1 = f16, 2 = f32
    uint pad0;
};

kernel void dspark_embed_cast_bf16(
    const device uint* tokens   [[buffer(0)]],
    const device uchar* embed_w [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant DsparkEmbedParams& p [[buffer(3)]],
    uint2 gid                   [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]]
) {
    uint col = gid.x * 256u + uint(tid);
    uint row = gid.y;
    if (row >= p.rows || col >= p.hidden) return;

    ulong idx = ulong(tokens[row]) * p.hidden + col;
    float v;
    if (p.embed_dtype == 2u) {
        v = ((const device float*)embed_w)[idx];
    } else if (p.embed_dtype == 1u) {
        v = float(((const device half*)embed_w)[idx]);
    } else {
        v = float(((const device bfloat*)embed_w)[idx]);
    }
    out[ulong(row) * p.hidden + col] = bfloat(v);
}

// Pack target tap planes [num_taps][stride_rows][H] into contiguous [n_rows, num_taps * H] BF16.
struct DsparkPackTapsParams {
    uint n_rows;
    uint hidden;
    uint num_taps;
    uint layer_stride_elems; // taps_layer_stride / 2
};

kernel void dspark_pack_taps_bf16(
    const device bfloat* taps_planes [[buffer(0)]],
    const device uint* row_indices   [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant DsparkPackTapsParams& p [[buffer(3)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]]
) {
    uint total_w = p.num_taps * p.hidden;
    uint col = gid.x * 256u + uint(tid);
    uint row = gid.y;
    if (row >= p.n_rows || col >= total_w) return;

    uint tap_i = col / p.hidden;
    uint h_i = col - tap_i * p.hidden;
    uint src_row = row_indices[row];
    ulong src_off = ulong(tap_i) * p.layer_stride_elems + ulong(src_row) * p.hidden + h_i;
    out[ulong(row) * total_w + col] = taps_planes[src_off];
}

// Qwen3 BF16 RMSNorm (eps=1e-12) with optional fused BF16 residual add (add_res != 0); grid (1, rows, 1) x 256.
struct DsparkRmsNormParams {
    uint  rows;
    uint  hidden;
    uint  add_res;
    float eps;
};

kernel void dspark_rms_norm_bf16(
    const device bfloat* delta_or_in [[buffer(0)]],
    device bfloat* res_inout         [[buffer(1)]],
    const device bfloat* weight      [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant DsparkRmsNormParams& p  [[buffer(4)]],
    uint2 gid                        [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;
    ulong row_off = ulong(row) * H;

    const device bfloat* src = delta_or_in + row_off;
    device bfloat* res = res_inout + row_off;
    device bfloat* dst = out + row_off;

    threadgroup float sg_buf[8];

    const bool vec4_ok = (H >= 1024u) && (H <= 8192u) && ((H & 3u) == 0u) &&
        ((((ulong)src | (ulong)res | (ulong)weight | (ulong)dst) & 7ul) == 0ul);

    if (vec4_ok) {
        uint n4 = H >> 2;
        const device vec<bfloat, 4>* s4 = (const device vec<bfloat, 4>*)src;
        device vec<bfloat, 4>* r4       = (device vec<bfloat, 4>*)res;
        const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)weight;
        device vec<bfloat, 4>* d4       = (device vec<bfloat, 4>*)dst;

        float4 reg[8];
        float4 sq4 = float4(0.0f);
        for (uint k = 0u, i = uint(tid); i < n4; ++k, i += 256u) {
            float4 v;
            if (p.add_res != 0u) {
                vec<bfloat, 4> summed = vec<bfloat, 4>(float4(r4[i]) + float4(s4[i]));
                r4[i] = summed;
                v = float4(summed);
            } else {
                v = float4(s4[i]);
            }
            reg[k] = v;
            sq4 = fma(v, v, sq4);
        }
        float tot = dspark_tg_sum_256((sq4.x + sq4.y) + (sq4.z + sq4.w), sg_buf, sg, lane);
        float inv = rsqrt(tot / float(H) + p.eps);

        for (uint k = 0u, i = uint(tid); i < n4; ++k, i += 256u) {
            d4[i] = vec<bfloat, 4>(reg[k] * inv * float4(w4[i]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = uint(tid); c < H; c += 256u) {
        float v;
        if (p.add_res != 0u) {
            bfloat summed = bfloat(float(res[c]) + float(src[c]));
            res[c] = summed;
            v = float(summed);
        } else {
            v = float(src[c]);
        }
        sq = fma(v, v, sq);
    }
    float tot = dspark_tg_sum_256(sq, sg_buf, sg, lane);
    float inv = rsqrt(tot / float(H) + p.eps);

    for (uint c = uint(tid); c < H; c += 256u) {
        float v = (p.add_res != 0u) ? float(res[c]) : float(src[c]);
        dst[c] = bfloat(v * inv * float(weight[c]));
    }
}

// SwiGLU activation on fused [gate, up] output -> [rows, inter] BF16; grid ((inter+255)/256, rows, 1) x 256.
struct DsparkSwigluParams {
    uint rows;
    uint inter;
};

kernel void dspark_swiglu_split_bf16(
    const device bfloat* gate_up  [[buffer(0)]],
    device bfloat* out            [[buffer(1)]],
    constant DsparkSwigluParams& p [[buffer(2)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]]
) {
    uint col = gid.x * 256u + uint(tid);
    uint row = gid.y;
    if (row >= p.rows || col >= p.inter) return;

    const device bfloat* g_ptr = gate_up + ulong(row) * (2ul * p.inter);
    const device bfloat* u_ptr = g_ptr + p.inter;
    float g = float(g_ptr[col]);
    float u = float(u_ptr[col]);
    // Overflow-safe SiLU for large negative pre-activations (g < -80 -> 0).
    float sig = (g >= 0.0f)
        ? (1.0f / (1.0f + exp(-g)))
        : ((g < -80.0f) ? 0.0f : (exp(g) / (1.0f + exp(g))));
    float act = (g * sig) * u;
    out[ulong(row) * p.inter + col] = bfloat(act);
}
