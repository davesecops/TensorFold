//! Ergo-dspark drafter initialization, weight packing, scratch allocation, and teardown.
const owner = @import("ergo_dspark.zig");
const std = owner.std;
const shaders = owner.shaders;
const mtl = owner.mtl;
const st = owner.st;
const ergo_mod = owner.ergo_mod;
const Buffer = owner.Buffer;
const BufferRef = owner.BufferRef;
const DsparkConfig = owner.DsparkConfig;
const ErgoDsparkDrafter = owner.ErgoDsparkDrafter;

pub const Methods = struct {
    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, draft_dir: []const u8, max_context: u32) !ErgoDsparkDrafter {
        const cfg = try DsparkConfig.load(a, draft_dir);
        var ckpt = try st.Checkpoint.openDir(a, draft_dir);
        defer ckpt.close();

        const lib = try ctx.compileSource(shaders.dspark_ergo, .precise);
        errdefer lib.deinit();
        const lin_lib = try ctx.compileSource(shaders.dspark_ergo_linear, .fast);
        errdefer lin_lib.deinit();

        const ring_sz: u32 = if (cfg.sliding_window > 0)
            @min(max_context, cfg.sliding_window)
        else
            max_context;

        var d = ErgoDsparkDrafter{
            .a = a,
            .ctx = ctx,
            .cfg = cfg,
            .ring_size = @max(@as(u32, 64), ring_sz),
            .lib = lib,
            .lin_lib = lin_lib,
            .p_embed = try ctx.makePipeline(lib, "dspark_embed_cast_bf16"),
            .p_pack_taps = try ctx.makePipeline(lib, "dspark_pack_taps_bf16"),
            .p_rms_norm = try ctx.makePipeline(lib, "dspark_rms_norm_bf16"),
            .p_ctx_kv = try ctx.makePipeline(lib, "dspark_ctx_kv_norm_rope_store"),
            .p_blk_qkv = try ctx.makePipeline(lib, "dspark_blk_qk_norm_rope"),
            .p_attn = try ctx.makePipeline(lib, "dspark_block_flash_attn"),
            .p_swiglu = try ctx.makePipeline(lib, "dspark_swiglu_split_bf16"),
            .p_markov_s1 = try ctx.makePipeline(lib, "dspark_markov_step_s1"),
            .p_markov_s2 = try ctx.makePipeline(lib, "dspark_markov_step_s2"),
            .p_conf = try ctx.makePipeline(lib, "dspark_confidence_head"),
            .p_bf16_mv1 = try ctx.makePipeline(lin_lib, "dspark_bf16_mv1"),
            .p_bf16_mvm = try ctx.makePipeline(lin_lib, "dspark_bf16_mvm"),
            .p_bf16_mm32 = try ctx.makePipeline(lin_lib, "dspark_bf16_mm32_bf16"),
            .p_bf16_mm64 = try ctx.makePipeline(lin_lib, "dspark_bf16_mm64_bf16"),
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .markov_w1 = undefined,
            .markov_w2 = undefined,
            .inv_freq_buf = undefined,
            .row_idx_buf = undefined,
            .ctx_taps_buf = undefined,
            .ctx_proj_buf = undefined,
            .ctx_normed_buf = undefined,
            .ctx_kv_buf = undefined,
            .blk_toks_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .qkv_buf = undefined,
            .q_blk_buf = undefined,
            .k_blk_buf = undefined,
            .v_blk_buf = undefined,
            .attn_out_buf = undefined,
            .delta_buf = undefined,
            .mlp_gu_buf = undefined,
            .mlp_act_buf = undefined,
            .raw_hidden_buf = undefined,
            .base_logits_buf = undefined,
            .step_logits_buf = undefined,
            .markov_toks_buf = undefined,
            .chunk_val_buf = undefined,
            .chunk_idx_buf = undefined,
            .out_max_buf = undefined,
            .conf_raw_buf = undefined,
            .conf_prob_buf = undefined,
        };
        errdefer d.deinit();

        const H: usize = cfg.hidden_size;
        const inter: usize = cfg.intermediate_size;
        const q_sz: usize = cfg.qSize();
        const kv_sz: usize = cfg.kvSize();
        const hd: usize = cfg.head_dim;
        const V: usize = cfg.vocab_size;
        const R: usize = cfg.markov_rank;
        const tap_w: usize = cfg.tapWidth();

        // Small 256-byte aligned norm and confidence head weights.
        {
            const hn_t = try getOptPrefix(&ckpt, "hidden_norm.weight");
            const fn_t = try getOptPrefix(&ckpt, "norm.weight");
            var small_len: usize = align256(H * 2) * 2 + cfg.num_layers * (align256(H * 2) * 2 + align256(hd * 2) * 2);
            const has_conf = cfg.enable_confidence_head and (ckpt.getOptional("confidence_head.proj.weight") != null);
            const conf_in: usize = H + (if (cfg.confidence_head_with_markov) R else 0);
            if (has_conf) small_len += align256(conf_in * 2) + align256(2);

            const sbuf = try d.allocBuf(small_len);
            var soff: usize = 0;
            d.hidden_norm = copyTensorBf16(sbuf, &soff, hn_t);
            d.final_norm = copyTensorBf16(sbuf, &soff, fn_t);

            var nb: [128]u8 = undefined;
            for (0..cfg.num_layers) |li| {
                d.layers[li].input_norm = copyTensorBf16(sbuf, &soff, try getLayerOptPrefix(&ckpt, &nb, li, "input_layernorm.weight"));
                d.layers[li].post_norm = copyTensorBf16(sbuf, &soff, try getLayerOptPrefix(&ckpt, &nb, li, "post_attention_layernorm.weight"));
                d.layers[li].q_norm = copyTensorBf16(sbuf, &soff, try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.q_norm.weight"));
                d.layers[li].k_norm = copyTensorBf16(sbuf, &soff, try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.k_norm.weight"));
            }
            if (has_conf) {
                const cw = try ckpt.get("confidence_head.proj.weight");
                d.conf_proj_w = copyTensorBf16(sbuf, &soff, cw);
                if (ckpt.getOptional("confidence_head.proj.bias")) |cb_t| {
                    d.conf_proj_b = copyTensorBf16(sbuf, &soff, cb_t);
                } else {
                    const zero_off = soff;
                    @memset(sbuf.ptr[soff .. soff + 2], 0);
                    soff = align256(soff + 2);
                    d.conf_proj_b = sbuf.view(zero_off);
                }
            }
            d.total_weight_bytes += small_len;
        }

        // Context projector fc.weight [H, num_taps * H] BF16.
        {
            const fc_t = try getOptPrefix(&ckpt, "fc.weight");
            const fc_bytes = align256(H * tap_w * 2);
            const fc_buf = try d.allocBuf(fc_bytes);
            var off: usize = 0;
            const fc_ref = copyTensorBf16(fc_buf, &off, fc_t);
            d.fc = .{ .ref = fc_ref, .n = cfg.hidden_size, .k = cfg.tapWidth() };
            d.total_weight_bytes += fc_bytes;
        }

        // Per-layer fused QKV/gate_up BF16 projections and context KV ring caches.
        var nb: [128]u8 = undefined;
        for (0..cfg.num_layers) |li| {
            const q_t = try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.q_proj.weight");
            const k_t = try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.k_proj.weight");
            const v_t = try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.v_proj.weight");
            const o_t = try getLayerOptPrefix(&ckpt, &nb, li, "self_attn.o_proj.weight");
            const g_t = try getLayerOptPrefix(&ckpt, &nb, li, "mlp.gate_proj.weight");
            const u_t = try getLayerOptPrefix(&ckpt, &nb, li, "mlp.up_proj.weight");
            const dn_t = try getLayerOptPrefix(&ckpt, &nb, li, "mlp.down_proj.weight");

            const q_bytes = q_sz * H * 2;
            const k_bytes = kv_sz * H * 2;
            const v_bytes = kv_sz * H * 2;
            const qkv_bytes = align256(q_bytes + k_bytes + v_bytes);
            const o_bytes = align256(H * q_sz * 2);
            const g_bytes = inter * H * 2;
            const u_bytes = inter * H * 2;
            const gu_bytes = align256(g_bytes + u_bytes);
            const dn_bytes = align256(H * inter * 2);

            const lbuf = try d.allocBuf(qkv_bytes + o_bytes + gu_bytes + dn_bytes);
            var off: usize = 0;

            const qkv_off = off;
            copyTensorBf16Raw(lbuf.ptr + off, q_t);
            const kv_off = off + q_bytes;
            copyTensorBf16Raw(lbuf.ptr + kv_off, k_t);
            copyTensorBf16Raw(lbuf.ptr + kv_off + k_bytes, v_t);
            off = align256(qkv_off + q_bytes + k_bytes + v_bytes);

            d.layers[li].qkv_proj = .{ .ref = lbuf.view(qkv_off), .n = @intCast(q_sz + 2 * kv_sz), .k = cfg.hidden_size };
            d.layers[li].kv_proj = .{ .ref = lbuf.view(kv_off), .n = @intCast(2 * kv_sz), .k = cfg.hidden_size };
            d.layers[li].o_proj = .{ .ref = copyTensorBf16(lbuf, &off, o_t), .n = cfg.hidden_size, .k = @intCast(q_sz) };

            const gu_off = off;
            copyTensorBf16Raw(lbuf.ptr + off, g_t);
            copyTensorBf16Raw(lbuf.ptr + off + g_bytes, u_t);
            off = align256(gu_off + g_bytes + u_bytes);
            d.layers[li].gate_up = .{ .ref = lbuf.view(gu_off), .n = @intCast(2 * inter), .k = cfg.hidden_size };
            d.layers[li].down_proj = .{ .ref = copyTensorBf16(lbuf, &off, dn_t), .n = cfg.hidden_size, .k = cfg.intermediate_size };
            d.total_weight_bytes += qkv_bytes + o_bytes + gu_bytes + dn_bytes;

            const kv_cache_bytes = align256(@as(usize, d.ring_size) * kv_sz * 2);
            d.layers[li].k_ctx = try d.allocBuf(kv_cache_bytes);
            d.layers[li].v_ctx = try d.allocBuf(kv_cache_bytes);
        }

        // VanillaMarkov head weights (markov_w1, markov_w2 [V, R] BF16).
        {
            const w1_t = try ckpt.get("markov_head.markov_w1.weight");
            const w2_t = try ckpt.get("markov_head.markov_w2.weight");
            const m_bytes = align256(V * R * 2);
            const mbuf = try d.allocBuf(m_bytes * 2);
            var off: usize = 0;
            d.markov_w1 = copyTensorBf16(mbuf, &off, w1_t);
            d.markov_w2 = copyTensorBf16(mbuf, &off, w2_t);
            d.total_weight_bytes += m_bytes * 2;
        }

        // Scratch buffers for context ingest, block forward, Markov steps, and confidence scoring.
        const B: usize = cfg.block_size;
        const chunks: usize = (V + 255) / 256;
        const max_cb: usize = ErgoDsparkDrafter.max_ctx_batch;
        d.inv_freq_buf = try d.allocBuf(align256((hd / 2) * 4));
        d.row_idx_buf = try d.allocBuf(align256(max_cb * 4));
        d.ctx_taps_buf = try d.allocBuf(align256(max_cb * tap_w * 2));
        d.ctx_proj_buf = try d.allocBuf(align256(max_cb * H * 2));
        d.ctx_normed_buf = try d.allocBuf(align256(max_cb * H * 2));
        d.ctx_kv_buf = try d.allocBuf(align256(max_cb * 2 * kv_sz * 2));

        d.blk_toks_buf = try d.allocBuf(align256(B * 4));
        d.h_buf = try d.allocBuf(align256(B * H * 2));
        d.normed_buf = try d.allocBuf(align256(B * H * 2));
        d.qkv_buf = try d.allocBuf(align256(B * (q_sz + 2 * kv_sz) * 2));
        d.q_blk_buf = try d.allocBuf(align256(B * q_sz * 2));
        d.k_blk_buf = try d.allocBuf(align256(B * kv_sz * 2));
        d.v_blk_buf = try d.allocBuf(align256(B * kv_sz * 2));
        d.attn_out_buf = try d.allocBuf(align256(B * q_sz * 2));
        d.delta_buf = try d.allocBuf(align256(B * H * 2));
        d.mlp_gu_buf = try d.allocBuf(align256(B * 2 * inter * 2));
        d.mlp_act_buf = try d.allocBuf(align256(B * inter * 2));
        d.raw_hidden_buf = try d.allocBuf(align256(B * H * 2));

        d.base_logits_buf = try d.allocBuf(align256(B * V * 2));
        d.step_logits_buf = try d.allocBuf(align256(V * 4));
        d.markov_toks_buf = try d.allocBuf(align256((B + 1) * 4));
        d.chunk_val_buf = try d.allocBuf(align256(chunks * 4));
        d.chunk_idx_buf = try d.allocBuf(align256(chunks * 4));
        d.out_max_buf = try d.allocBuf(256);
        d.conf_raw_buf = try d.allocBuf(align256(B * 4));
        d.conf_prob_buf = try d.allocBuf(align256(B * 4));

        // Precompute FP64 NeoX RoPE inverse frequencies.
        const inv_f = d.inv_freq_buf.slice(f32, hd / 2);
        const hdim_f: f64 = @floatFromInt(hd);
        for (0..hd / 2) |i| {
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, cfg.rope_theta, (2.0 * @as(f64, @floatFromInt(i))) / hdim_f));
        }

        ctx.commitResidency();
        return d;
    }

    pub fn deinit(self: *ErgoDsparkDrafter) void {
        for (self.bufs.items) |b| b.deinit();
        self.bufs.deinit(self.a);
        self.p_embed.deinit();
        self.p_pack_taps.deinit();
        self.p_rms_norm.deinit();
        self.p_ctx_kv.deinit();
        self.p_blk_qkv.deinit();
        self.p_attn.deinit();
        self.p_swiglu.deinit();
        self.p_markov_s1.deinit();
        self.p_markov_s2.deinit();
        self.p_conf.deinit();
        self.p_bf16_mv1.deinit();
        self.p_bf16_mvm.deinit();
        self.p_bf16_mm32.deinit();
        self.p_bf16_mm64.deinit();
        self.lin_lib.deinit();
        self.lib.deinit();
    }

    pub fn allocBuf(self: *ErgoDsparkDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(@as(usize, 256), len));
        try self.bufs.append(self.a, b);
        return b;
    }

    pub fn reset(self: *ErgoDsparkDrafter) void {
        self.ctx_len = 0;
    }
};

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn getOptPrefix(ckpt: *const st.Checkpoint, suffix: []const u8) !st.Tensor {
    if (ckpt.getOptional(suffix)) |t| return t;
    var buf: [160]u8 = undefined;
    const alt = std.fmt.bufPrint(&buf, "model.{s}", .{suffix}) catch return error.NameTooLong;
    return ckpt.get(alt);
}

fn getLayerOptPrefix(ckpt: *const st.Checkpoint, buf: []u8, li: usize, suffix: []const u8) !st.Tensor {
    const n0 = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    if (ckpt.getOptional(n0)) |t| return t;
    const n1 = std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(n1);
}

fn copyTensorBf16Raw(dst: [*]u8, t: st.Tensor) void {
    switch (t.dtype) {
        .bf16 => @memcpy(dst[0..t.bytes.len], t.bytes),
        .f32 => {
            const src = t.asSlice(f32);
            const out: [*]u16 = @ptrCast(@alignCast(dst));
            for (src, 0..) |v, i| out[i] = ergo_mod.f32ToBf16(v);
        },
        .f16 => {
            const src = t.asSlice(u16);
            const out: [*]u16 = @ptrCast(@alignCast(dst));
            for (src, 0..) |b, i| {
                const h: f16 = @bitCast(b);
                out[i] = ergo_mod.f32ToBf16(@floatCast(h));
            }
        },
        else => @panic("Unsupported DSpark weight dtype"),
    }
}

fn copyTensorBf16(buf: Buffer, off: *usize, t: st.Tensor) BufferRef {
    const start = off.*;
    const n_elems = t.elemCount();
    copyTensorBf16Raw(buf.ptr + start, t);
    off.* = align256(start + n_elems * 2);
    return buf.view(start);
}
