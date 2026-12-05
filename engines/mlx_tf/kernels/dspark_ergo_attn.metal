
// Context KV per-head RMSNorm + NeoX split-half RoPE + sliding-window ring store; grid (num_kv_heads, rows, 1) x 32.
struct DsparkCtxKvParams {
    uint  rows;
    uint  num_kv_heads;
    uint  head_dim;
    uint  start_pos;
    uint  ring_size; // sliding-window ring capacity (0 = linear)
    float eps;       // 1e-12
};

kernel void dspark_ctx_kv_norm_rope_store(
    const device bfloat* kv_in   [[buffer(0)]],
    const device bfloat* k_norm  [[buffer(1)]],
    const device float* inv_freq [[buffer(2)]],
    device bfloat* k_cache       [[buffer(3)]],
    device bfloat* v_cache       [[buffer(4)]],
    constant DsparkCtxKvParams& p [[buffer(5)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint kh = gid.x;
    uint row = gid.y;
    if (row >= p.rows || kh >= p.num_kv_heads) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    uint kv_size = p.num_kv_heads * hd;
    const device bfloat* row_ptr = kv_in + ulong(row) * (2ul * kv_size);
    const device bfloat* k_src = row_ptr + ulong(kh) * hd;
    const device bfloat* v_src = row_ptr + kv_size + ulong(kh) * hd;

    uint abs_pos = p.start_pos + row;
    uint slot = (p.ring_size != 0u) ? (abs_pos % p.ring_size) : abs_pos;
    ulong dst_base = (ulong(slot) * p.num_kv_heads + kh) * hd;
    device bfloat* k_dst = k_cache + dst_base;
    device bfloat* v_dst = v_cache + dst_base;

    float sq = 0.0f;
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(k_src[i]);
        float b = float(k_src[i + half_hd]);
        sq = fma(a, a, fma(b, b, sq));
    }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);

    float pos_f = float(abs_pos);
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        // Per-head RMSNorm rounded to BF16 before NeoX split-half RoPE.
        float x1 = float(bfloat(float(k_src[i]) * inv * float(k_norm[i])));
        float x2 = float(bfloat(float(k_src[i + half_hd]) * inv * float(k_norm[i + half_hd])));
        float angle = pos_f * inv_freq[i];
        float c = cos(angle);
        float s = sin(angle);
        k_dst[i]           = bfloat(x1 * c - x2 * s);
        k_dst[i + half_hd] = bfloat(x2 * c + x1 * s);
        v_dst[i]           = v_src[i];
        v_dst[i + half_hd] = v_src[i + half_hd];
    }
}

// Draft block QKV split + per-head QK RMSNorm + NeoX split-half RoPE; grid (num_heads + num_kv_heads, B, 1) x 32.
struct DsparkBlkQkvParams {
    uint  block_size;
    uint  num_heads;
    uint  num_kv_heads;
    uint  head_dim;
    uint  start_pos;
    float eps;
};

kernel void dspark_blk_qk_norm_rope(
    const device bfloat* qkv_in   [[buffer(0)]],
    const device bfloat* q_norm   [[buffer(1)]],
    const device bfloat* k_norm   [[buffer(2)]],
    const device float* inv_freq  [[buffer(3)]],
    device bfloat* q_blk          [[buffer(4)]],
    device bfloat* k_blk          [[buffer(5)]],
    device bfloat* v_blk          [[buffer(6)]],
    constant DsparkBlkQkvParams& p [[buffer(7)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    uint idx = gid.x;
    uint row = gid.y;
    if (row >= p.block_size || idx >= (p.num_heads + p.num_kv_heads)) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    uint q_size = p.num_heads * hd;
    uint kv_size = p.num_kv_heads * hd;
    uint qkv_stride = q_size + 2u * kv_size;
    const device bfloat* row_ptr = qkv_in + ulong(row) * qkv_stride;
    float pos_f = float(p.start_pos + row);

    if (idx < p.num_heads) {
        const device bfloat* src = row_ptr + ulong(idx) * hd;
        device bfloat* dst = q_blk + (ulong(row) * p.num_heads + idx) * hd;
        float sq = 0.0f;
        for (uint i = uint(lane); i < half_hd; i += 32u) {
            float a = float(src[i]);
            float b = float(src[i + half_hd]);
            sq = fma(a, a, fma(b, b, sq));
        }
        float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
        for (uint i = uint(lane); i < half_hd; i += 32u) {
            float x1 = float(bfloat(float(src[i]) * inv * float(q_norm[i])));
            float x2 = float(bfloat(float(src[i + half_hd]) * inv * float(q_norm[i + half_hd])));
            float angle = pos_f * inv_freq[i];
            float c = cos(angle);
            float s = sin(angle);
            dst[i]           = bfloat(x1 * c - x2 * s);
            dst[i + half_hd] = bfloat(x2 * c + x1 * s);
        }
        return;
    }

    uint kh = idx - p.num_heads;
    const device bfloat* k_src = row_ptr + q_size + ulong(kh) * hd;
    const device bfloat* v_src = row_ptr + q_size + kv_size + ulong(kh) * hd;
    ulong dst_base = (ulong(row) * p.num_kv_heads + kh) * hd;
    device bfloat* k_dst = k_blk + dst_base;
    device bfloat* v_dst = v_blk + dst_base;

    float sq = 0.0f;
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float a = float(k_src[i]);
        float b = float(k_src[i + half_hd]);
        sq = fma(a, a, fma(b, b, sq));
    }
    float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    for (uint i = uint(lane); i < half_hd; i += 32u) {
        float x1 = float(bfloat(float(k_src[i]) * inv * float(k_norm[i])));
        float x2 = float(bfloat(float(k_src[i + half_hd]) * inv * float(k_norm[i + half_hd])));
        float angle = pos_f * inv_freq[i];
        float c = cos(angle);
        float s = sin(angle);
        k_dst[i]           = bfloat(x1 * c - x2 * s);
        k_dst[i + half_hd] = bfloat(x2 * c + x1 * s);
        v_dst[i]           = v_src[i];
        v_dst[i + half_hd] = v_src[i + half_hd];
    }
}

// Draft block sliding-window GQA flash attention (HD=128) over context and block KV; grid (num_heads, B, 1) x 128.
struct DsparkAttnParams {
    uint  block_size;
    uint  num_heads;
    uint  num_kv_heads;
    uint  prefix_len;
    uint  ring_size;
    uint  sliding_window; // 32768 for Ergo-dspark (0 = unlimited)
    uint  is_causal;      // 1 for sliding_attention layers
    float scale;          // 1 / sqrt(128)
};

kernel void dspark_block_flash_attn(
    const device bfloat* q_blk  [[buffer(0)]],
    const device bfloat* k_ctx  [[buffer(1)]],
    const device bfloat* v_ctx  [[buffer(2)]],
    const device bfloat* k_blk  [[buffer(3)]],
    const device bfloat* v_blk  [[buffer(4)]],
    device bfloat* out          [[buffer(5)]],
    constant DsparkAttnParams& p [[buffer(6)]],
    uint2 grp                   [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]]
) {
    constexpr uint H128 = 128u;
    uint head = grp.x;
    uint row = grp.y;
    if (head >= p.num_heads || row >= p.block_size) return;

    uint kv_head = head / (p.num_heads / p.num_kv_heads);
    const device vec<bfloat, 4>* q4 =
        (const device vec<bfloat, 4>*)(q_blk + (ulong(row) * p.num_heads + head) * H128);
    float4 qv = float4(q4[lane]) * p.scale;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    ulong kv_stride = ulong(p.num_kv_heads) * H128;
    ulong kh_off = ulong(kv_head) * H128;

    uint pos_q = p.prefix_len + row;
    uint sw_start = (p.sliding_window != 0u && (pos_q + 1u) > p.sliding_window)
        ? (pos_q + 1u - p.sliding_window) : 0u;

    // Attend over committed context KV [sw_start .. prefix_len).
    if (sw_start < p.prefix_len) {
        for (uint t = sw_start + uint(sg); t < p.prefix_len; t += 4u) {
            uint slot = (p.ring_size != 0u) ? (t % p.ring_size) : t;
            ulong kv_base = ulong(slot) * kv_stride + kh_off;
            const device vec<bfloat, 4>* kp4 = (const device vec<bfloat, 4>*)(k_ctx + kv_base);
            float4 prod = qv * float4(kp4[lane]);
            float score = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

            float new_m = max(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
            float prob = exp(score - new_m);
            l_val = fma(l_val, alpha, prob);
            m_val = new_m;

            const device vec<bfloat, 4>* vp4 = (const device vec<bfloat, 4>*)(v_ctx + kv_base);
            acc = fma(acc, float4(alpha), float4(prob) * float4(vp4[lane]));
        }
    }

    // Attend over draft block KV [0 .. blk_end).
    uint blk_end = (p.is_causal != 0u) ? (row + 1u) : p.block_size;
    for (uint b = uint(sg); b < blk_end; b += 4u) {
        ulong kv_base = ulong(b) * kv_stride + kh_off;
        const device vec<bfloat, 4>* kp4 = (const device vec<bfloat, 4>*)(k_blk + kv_base);
        float4 prod = qv * float4(kp4[lane]);
        float score = simd_sum((prod.x + prod.y) + (prod.z + prod.w));

        float new_m = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device vec<bfloat, 4>* vp4 = (const device vec<bfloat, 4>*)(v_blk + kv_base);
        acc = fma(acc, float4(alpha), float4(prob) * float4(vp4[lane]));
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float4 tg_acc[4][32];

    if (lane == 0u) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w[4];
    float gl = 0.0f;
    DSPARK_UNROLL for (uint s = 0u; s < 4u; ++s) {
        w[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
        gl += tg_l[s] * w[s];
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    float4 o = float4(0.0f);
    DSPARK_UNROLL for (uint s = 0u; s < 4u; ++s) {
        o = fma(tg_acc[s][lane], float4(w[s]), o);
    }
    device vec<bfloat, 4>* out4 =
        (device vec<bfloat, 4>*)(out + (ulong(row) * p.num_heads + head) * H128);
    out4[lane] = vec<bfloat, 4>(o * inv_l);
}
