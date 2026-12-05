
// Sequential VanillaMarkov head step: score[v] = base_logits[v] + dot(w2[v], w1[prev_tok]) with chunked argmax.
struct DsparkMarkovParams {
    uint vocab;
    uint rank;          // <= 512 (256 for Ergo-dspark)
    uint chunks;        // (vocab + 255) / 256
    uint prev_slot;     // tok_buf index holding prev_tok
    uint out_slot;      // tok_buf index to store drafted token
    uint write_logits;  // 0 = greedy-only, 1 = write FP32 step_logits_f32
};

kernel void dspark_markov_step_s1(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* markov_w1   [[buffer(1)]],
    const device bfloat* markov_w2   [[buffer(2)]],
    const device uint* tok_buf       [[buffer(3)]],
    device float* step_logits_f32    [[buffer(4)]],
    device float* chunk_vals         [[buffer(5)]],
    device uint* chunk_idxs          [[buffer(6)]],
    constant DsparkMarkovParams& p   [[buffer(7)]],
    uint grp                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
    uint v_base = grp * 256u;
    if (v_base >= p.vocab) return;

    uint tid = uint(sg) * 32u + uint(lane);
    uint prev_tok = tok_buf[p.prev_slot];
    const device bfloat* w1_row = markov_w1 + ulong(prev_tok) * p.rank;

    threadgroup float sm_lat[512];
    for (uint k = tid; k < p.rank; k += 128u) {
        sm_lat[k] = float(w1_row[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_val = -INFINITY;
    uint best_id = 0u;

    uint v_end = min(p.vocab, v_base + 256u);
    const bool fast_r256 = (p.rank == 256u) && ((((ulong)markov_w2) & 7ul) == 0ul);

    if (fast_r256) {
        // Each lane owns 8 contiguous rank elements for coalesced 128-bit reads per vocab row.
        uint k0 = uint(lane) * 8u;
        float4 l0 = *reinterpret_cast<const threadgroup float4*>(sm_lat + k0);
        float4 l1 = *reinterpret_cast<const threadgroup float4*>(sm_lat + k0 + 4u);

        for (uint v = v_base + uint(sg); v < v_end; v += 4u) {
            const device vec<bfloat, 4>* w2p =
                (const device vec<bfloat, 4>*)(markov_w2 + ulong(v) * 256ul + k0);
            float4 a = float4(w2p[0]);
            float4 b = float4(w2p[1]);
            float4 prod = fma(a, l0, b * l1);
            float bias = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
            if (lane == 0u) {
                float score = float(base_logits[v]) + bias;
                if (p.write_logits != 0u) step_logits_f32[v] = score;
                if (score > best_val || (score == best_val && v < best_id)) {
                    best_val = score;
                    best_id = v;
                }
            }
        }
    } else {
        for (uint v = v_base + uint(sg); v < v_end; v += 4u) {
            const device bfloat* w2_row = markov_w2 + ulong(v) * p.rank;
            float acc = 0.0f;
            for (uint k = uint(lane); k < p.rank; k += 32u) {
                acc = fma(float(w2_row[k]), sm_lat[k], acc);
            }
            float bias = simd_sum(acc);
            if (lane == 0u) {
                float score = float(base_logits[v]) + bias;
                if (p.write_logits != 0u) step_logits_f32[v] = score;
                if (score > best_val || (score == best_val && v < best_id)) {
                    best_val = score;
                    best_id = v;
                }
            }
        }
    }

    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    if (lane == 0u) {
        sg_v[sg] = best_val;
        sg_i[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sg_v[0];
        uint  bi = sg_i[0];
        DSPARK_UNROLL for (uint s = 1u; s < 4u; ++s) {
            float cv = sg_v[s];
            uint  ci = sg_i[s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        chunk_vals[grp] = bv;
        chunk_idxs[grp] = bi;
    }
}

kernel void dspark_markov_step_s2(
    const device float* chunk_vals [[buffer(0)]],
    const device uint* chunk_idxs  [[buffer(1)]],
    device uint* tok_buf           [[buffer(2)]],
    device float* out_max_val      [[buffer(3)]],
    constant DsparkMarkovParams& p [[buffer(4)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint c = uint(tid); c < p.chunks; c += 256u) {
        float cv = chunk_vals[c];
        uint  ci = chunk_idxs[c];
        if (cv > bv || (cv == bv && ci < bi)) {
            bv = cv;
            bi = ci;
        }
    }

    // Simdgroup argmax reduction with deterministic lower-id tie-break.
    for (ushort off = 16u; off >= 1u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        uint  oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = bv;
        sg_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sg_v[0];
        uint  fi = sg_i[0];
        DSPARK_UNROLL for (uint s = 1u; s < 8u; ++s) {
            float cv = sg_v[s];
            uint  ci = sg_i[s];
            if (cv > fv || (cv == fv && ci < fi)) {
                fv = cv;
                fi = ci;
            }
        }
        tok_buf[p.out_slot] = fi;
        out_max_val[0] = fv;
    }
}

// Confidence head: sigmoid(proj([raw_hidden[s], markov_w1[prev_tok[s]]]) + bias); grid (1, block_size, 1) x 256.
struct DsparkConfParams {
    uint block_size;
    uint hidden;
    uint rank;
    uint with_markov;
};

kernel void dspark_confidence_head(
    const device bfloat* raw_hidden [[buffer(0)]],
    const device bfloat* markov_w1  [[buffer(1)]],
    const device uint* tok_buf      [[buffer(2)]],
    const device bfloat* proj_w     [[buffer(3)]],
    const device bfloat* proj_b     [[buffer(4)]],
    device float* conf_raw_out      [[buffer(5)]],
    device float* conf_prob_out     [[buffer(6)]],
    constant DsparkConfParams& p    [[buffer(7)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.block_size) return;

    const device bfloat* h_row = raw_hidden + ulong(row) * p.hidden;
    float acc = 0.0f;
    for (uint c = uint(tid); c < p.hidden; c += 256u) {
        acc = fma(float(h_row[c]), float(proj_w[c]), acc);
    }
    if (p.with_markov != 0u) {
        uint prev_tok = tok_buf[row];
        const device bfloat* m_row = markov_w1 + ulong(prev_tok) * p.rank;
        const device bfloat* pw_m = proj_w + p.hidden;
        for (uint r = uint(tid); r < p.rank; r += 256u) {
            acc = fma(float(m_row[r]), float(pw_m[r]), acc);
        }
    }

    threadgroup float sg_buf[8];
    float dot = dspark_tg_sum_256(acc, sg_buf, sg, lane);
    if (tid == 0u) {
        float raw = dot + float(proj_b[0]);
        float prob = (raw >= 0.0f) ? (1.0f / (1.0f + exp(-raw))) : (exp(raw) / (1.0f + exp(raw)));
        conf_raw_out[row] = raw;
        conf_prob_out[row] = prob;
    }
}
