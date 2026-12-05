//! Ergo-dspark drafter initialization, weight validation/packing, scratch allocation, and teardown.
const owner = @import("ergo_dspark.zig");
const draft_mod = @import("drafter.zig");
const std = owner.std;
const shaders = owner.shaders;
const mtl = owner.mtl;
const st = owner.st;
const w_mod = owner.w_mod;
const ergo_mod = owner.ergo_mod;
const Buffer = owner.Buffer;
const BufferRef = owner.BufferRef;
const DsparkConfig = owner.DsparkConfig;
const DsparkInitOptions = owner.DsparkInitOptions;
const DsparkMatrix = owner.DsparkMatrix;
const ErgoDsparkDrafter = owner.ErgoDsparkDrafter;
const QkMatrix = owner.QkMatrix;

/// Generic single-owner staged pipeline bundle; each created resource has exactly one cleanup owner.
pub fn PipelineBundle(comptime LibT: type, comptime PipeT: type) type {
    return struct {
        lib: LibT,
        lin_lib: LibT,
        p_embed: PipeT,
        p_pack_taps: PipeT,
        p_rms_norm: PipeT,
        p_ctx_kv: PipeT,
        p_blk_qkv: PipeT,
        p_attn: PipeT,
        p_swiglu: PipeT,
        p_markov_s1: PipeT,
        p_markov_s2: PipeT,
        p_conf: PipeT,
        p_bf16_mv1: PipeT,
        p_bf16_mvm: PipeT,
        p_bf16_mm32: PipeT,
        p_bf16_mm64: PipeT,

        pub fn compileWith(ctx: anytype) !@This() {
            const lib = try ctx.compileSource(shaders.dspark_ergo, .precise);
            errdefer lib.deinit();
            const lin_lib = try ctx.compileSource(shaders.dspark_ergo_linear, .fast);
            errdefer lin_lib.deinit();
            const p_embed = try ctx.makePipeline(lib, "dspark_embed_cast_bf16");
            errdefer p_embed.deinit();
            const p_pack_taps = try ctx.makePipeline(lib, "dspark_pack_taps_bf16");
            errdefer p_pack_taps.deinit();
            const p_rms_norm = try ctx.makePipeline(lib, "dspark_rms_norm_bf16");
            errdefer p_rms_norm.deinit();
            const p_ctx_kv = try ctx.makePipeline(lib, "dspark_ctx_kv_norm_rope_store");
            errdefer p_ctx_kv.deinit();
            const p_blk_qkv = try ctx.makePipeline(lib, "dspark_blk_qk_norm_rope");
            errdefer p_blk_qkv.deinit();
            const p_attn = try ctx.makePipeline(lib, "dspark_block_flash_attn");
            errdefer p_attn.deinit();
            const p_swiglu = try ctx.makePipeline(lib, "dspark_swiglu_split_bf16");
            errdefer p_swiglu.deinit();
            const p_markov_s1 = try ctx.makePipeline(lib, "dspark_markov_step_s1");
            errdefer p_markov_s1.deinit();
            const p_markov_s2 = try ctx.makePipeline(lib, "dspark_markov_step_s2");
            errdefer p_markov_s2.deinit();
            const p_conf = try ctx.makePipeline(lib, "dspark_confidence_head");
            errdefer p_conf.deinit();
            const p_bf16_mv1 = try ctx.makePipeline(lin_lib, "dspark_bf16_mv1");
            errdefer p_bf16_mv1.deinit();
            const p_bf16_mvm = try ctx.makePipeline(lin_lib, "dspark_bf16_mvm");
            errdefer p_bf16_mvm.deinit();
            const p_bf16_mm32 = try ctx.makePipeline(lin_lib, "dspark_bf16_mm32_bf16");
            errdefer p_bf16_mm32.deinit();
            const p_bf16_mm64 = try ctx.makePipeline(lin_lib, "dspark_bf16_mm64_bf16");
            errdefer p_bf16_mm64.deinit();
            return .{
                .lib = lib,
                .lin_lib = lin_lib,
                .p_embed = p_embed,
                .p_pack_taps = p_pack_taps,
                .p_rms_norm = p_rms_norm,
                .p_ctx_kv = p_ctx_kv,
                .p_blk_qkv = p_blk_qkv,
                .p_attn = p_attn,
                .p_swiglu = p_swiglu,
                .p_markov_s1 = p_markov_s1,
                .p_markov_s2 = p_markov_s2,
                .p_conf = p_conf,
                .p_bf16_mv1 = p_bf16_mv1,
                .p_bf16_mvm = p_bf16_mvm,
                .p_bf16_mm32 = p_bf16_mm32,
                .p_bf16_mm64 = p_bf16_mm64,
            };
        }
    };
}

const ValidatedLayerTensors = struct {
    input_norm: st.Tensor,
    post_norm: st.Tensor,
    q_norm: st.Tensor,
    k_norm: st.Tensor,
    q_proj: st.Tensor,
    k_proj: st.Tensor,
    v_proj: st.Tensor,
    o_proj: st.Tensor,
    gate_proj: st.Tensor,
    up_proj: st.Tensor,
    down_proj: st.Tensor,
};

const ValidatedCheckpoint = struct {
    hidden_norm: st.Tensor,
    final_norm: st.Tensor,
    fc: st.Tensor,
    markov_w1: st.Tensor,
    markov_w2: st.Tensor,
    conf_w: ?st.Tensor = null,
    conf_b: ?st.Tensor = null,
    layers: [owner.max_layers]ValidatedLayerTensors = undefined,
};

/// Validate every required tensor's presence, dtype, exact shape, and byte length before GPU allocation.
pub fn validateCheckpoint(ckpt: *const st.Checkpoint, cfg: DsparkConfig) !ValidatedCheckpoint {
    const H: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const q_sz: usize = cfg.qSize();
    const kv_sz: usize = cfg.kvSize();
    const hd: usize = cfg.head_dim;
    const V: usize = cfg.vocab_size;
    const R: usize = cfg.markov_rank;
    const tap_w: usize = cfg.tapWidth();
    const conf_in: usize = H + (if (cfg.confidence_head_with_markov) R else 0);

    var vc = ValidatedCheckpoint{
        .hidden_norm = try requireTensor1D(try getOptPrefix(ckpt, "hidden_norm.weight"), H),
        .final_norm = try requireTensor1D(try getOptPrefix(ckpt, "norm.weight"), H),
        .fc = try requireTensor2D(try getOptPrefix(ckpt, "fc.weight"), H, tap_w),
        .markov_w1 = try requireTensor2D(try ckpt.get("markov_head.markov_w1.weight"), V, R),
        .markov_w2 = try requireTensor2D(try ckpt.get("markov_head.markov_w2.weight"), V, R),
    };

    if (cfg.enable_confidence_head) {
        if (ckpt.getOptional("confidence_head.proj.weight")) |cw| {
            vc.conf_w = try requireConfWeight(cw, conf_in);
            if (ckpt.getOptional("confidence_head.proj.bias")) |cb_t| {
                vc.conf_b = try requireTensor1D(cb_t, 1);
            }
        }
    }

    var nb: [128]u8 = undefined;
    for (0..cfg.num_layers) |li| {
        vc.layers[li] = .{
            .input_norm = try requireTensor1D(try getLayerOptPrefix(ckpt, &nb, li, "input_layernorm.weight"), H),
            .post_norm = try requireTensor1D(try getLayerOptPrefix(ckpt, &nb, li, "post_attention_layernorm.weight"), H),
            .q_norm = try requireTensor1D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.q_norm.weight"), hd),
            .k_norm = try requireTensor1D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.k_norm.weight"), hd),
            .q_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.q_proj.weight"), q_sz, H),
            .k_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.k_proj.weight"), kv_sz, H),
            .v_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.v_proj.weight"), kv_sz, H),
            .o_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "self_attn.o_proj.weight"), H, q_sz),
            .gate_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "mlp.gate_proj.weight"), inter, H),
            .up_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "mlp.up_proj.weight"), inter, H),
            .down_proj = try requireTensor2D(try getLayerOptPrefix(ckpt, &nb, li, "mlp.down_proj.weight"), H, inter),
        };
    }
    return vc;
}

pub const Methods = struct {
    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, draft_dir: []const u8, max_context: u32) !ErgoDsparkDrafter {
        return initWithOptions(a, ctx, draft_dir, max_context, .{});
    }

    pub fn initWithOptions(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        draft_dir: []const u8,
        max_context: u32,
        opts: DsparkInitOptions,
    ) !ErgoDsparkDrafter {
        if (max_context == 0) return error.InvalidDsparkConfig;
        const cfg = try DsparkConfig.load(a, draft_dir);
        try cfg.validate();
        if (opts.quant == .qk4 and ((cfg.hidden_size % w_mod.qk_gs) != 0 or (cfg.intermediate_size % w_mod.qk_gs) != 0)) {
            return error.UnsupportedDsparkQk4Shape;
        }

        var ckpt = try st.Checkpoint.openDir(a, draft_dir);
        defer ckpt.close();
        const vc = try validateCheckpoint(&ckpt, cfg);

        const ring_sz: u32 = if (cfg.sliding_window > 0)
            @min(max_context, cfg.sliding_window)
        else
            max_context;
        const ring_cap: u32 = @max(@as(u32, 64), ring_sz);
        _ = try owner.checkedBytes(ring_cap, cfg.kvSize(), 2);

        // Compile all libraries and pipelines with single-owner errdefer before transferring to d.
        const pipes = try PipelineBundle(mtl.Library, mtl.Pipeline).compileWith(ctx);

        var d = ErgoDsparkDrafter{
            .a = a,
            .ctx = ctx,
            .cfg = cfg,
            .quant = opts.quant,
            .ring_size = ring_cap,
            .lib = pipes.lib,
            .lin_lib = pipes.lin_lib,
            .p_embed = pipes.p_embed,
            .p_pack_taps = pipes.p_pack_taps,
            .p_rms_norm = pipes.p_rms_norm,
            .p_ctx_kv = pipes.p_ctx_kv,
            .p_blk_qkv = pipes.p_blk_qkv,
            .p_attn = pipes.p_attn,
            .p_swiglu = pipes.p_swiglu,
            .p_markov_s1 = pipes.p_markov_s1,
            .p_markov_s2 = pipes.p_markov_s2,
            .p_conf = pipes.p_conf,
            .p_bf16_mv1 = pipes.p_bf16_mv1,
            .p_bf16_mvm = pipes.p_bf16_mvm,
            .p_bf16_mm32 = pipes.p_bf16_mm32,
            .p_bf16_mm64 = pipes.p_bf16_mm64,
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
        if (opts.quant == .qk4) {
            d.qk_pipes = try owner.Qk4Pipes.compile(ctx, d.lin_lib);
        }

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
            var small_len: usize = align256(H * 2) * 2 + cfg.num_layers * (align256(H * 2) * 2 + align256(hd * 2) * 2);
            const conf_in: usize = H + (if (cfg.confidence_head_with_markov) R else 0);
            if (vc.conf_w != null) small_len += align256(conf_in * 2) + align256(2);

            const sbuf = try d.allocBuf(small_len);
            var soff: usize = 0;
            d.hidden_norm = copyTensorBf16(sbuf, &soff, vc.hidden_norm, H);
            d.final_norm = copyTensorBf16(sbuf, &soff, vc.final_norm, H);

            for (0..cfg.num_layers) |li| {
                const lt = vc.layers[li];
                d.layers[li].input_norm = copyTensorBf16(sbuf, &soff, lt.input_norm, H);
                d.layers[li].post_norm = copyTensorBf16(sbuf, &soff, lt.post_norm, H);
                d.layers[li].q_norm = copyTensorBf16(sbuf, &soff, lt.q_norm, hd);
                d.layers[li].k_norm = copyTensorBf16(sbuf, &soff, lt.k_norm, hd);
            }
            if (vc.conf_w) |cw| {
                d.conf_proj_w = copyTensorBf16(sbuf, &soff, cw, conf_in);
                if (vc.conf_b) |cb_t| {
                    d.conf_proj_b = copyTensorBf16(sbuf, &soff, cb_t, 1);
                } else {
                    const zero_off = soff;
                    @memset(sbuf.ptr[soff .. soff + 2], 0);
                    soff = align256(soff + 2);
                    d.conf_proj_b = sbuf.view(zero_off);
                }
            }
            d.total_weight_bytes += small_len;
        }

        // Context projector fc.weight [H, num_taps * H] (BF16 or optional 4-bit qk4_g64).
        if (opts.quant == .qk4) {
            const fc_bytes = align256(QkMatrix.byteSize(H, tap_w));
            const fc_buf = try d.allocBuf(fc_bytes);
            var off: usize = 0;
            d.fc = .{ .qk4 = try packTensorsQk4(a, fc_buf, &off, &.{.{ .t = vc.fc, .n = H }}, H, tap_w) };
            d.total_weight_bytes += fc_bytes;
        } else {
            const fc_bytes = align256(H * tap_w * 2);
            const fc_buf = try d.allocBuf(fc_bytes);
            var off: usize = 0;
            const fc_ref = copyTensorBf16(fc_buf, &off, vc.fc, H * tap_w);
            d.fc = .{ .bf16 = .{ .ref = fc_ref, .n = cfg.hidden_size, .k = cfg.tapWidth() } };
            d.total_weight_bytes += fc_bytes;
        }

        // Per-layer fused QKV/gate_up projections (BF16 or qk4_g64) and context KV ring caches.
        for (0..cfg.num_layers) |li| {
            const lt = vc.layers[li];
            if (opts.quant == .qk4) {
                const qkv_bytes = align256(QkMatrix.byteSize(q_sz + 2 * kv_sz, H));
                const o_bytes = align256(QkMatrix.byteSize(H, q_sz));
                const gu_bytes = align256(QkMatrix.byteSize(2 * inter, H));
                const dn_bytes = align256(QkMatrix.byteSize(H, inter));
                const lbuf = try d.allocBuf(qkv_bytes + o_bytes + gu_bytes + dn_bytes);
                var off: usize = 0;
                const qkv_off = off;
                d.layers[li].qkv_proj = .{ .qk4 = try packTensorsQk4(a, lbuf, &off, &.{
                    .{ .t = lt.q_proj, .n = q_sz },
                    .{ .t = lt.k_proj, .n = kv_sz },
                    .{ .t = lt.v_proj, .n = kv_sz },
                }, q_sz + 2 * kv_sz, H) };
                // kv_proj sits right after Q's tiles inside qkv_proj and shares its trailing slack block.
                const q_tile_bytes = (q_sz / w_mod.qk_nt) * (H / w_mod.qk_gs) * w_mod.qk_block_bytes;
                d.layers[li].kv_proj = .{ .qk4 = .{ .ref = lbuf.view(qkv_off + q_tile_bytes), .n = @intCast(2 * kv_sz), .k = cfg.hidden_size } };
                d.layers[li].o_proj = .{ .qk4 = try packTensorsQk4(a, lbuf, &off, &.{.{ .t = lt.o_proj, .n = H }}, H, q_sz) };
                d.layers[li].gate_up = .{ .qk4 = try packTensorsQk4(a, lbuf, &off, &.{
                    .{ .t = lt.gate_proj, .n = inter },
                    .{ .t = lt.up_proj, .n = inter },
                }, 2 * inter, H) };
                d.layers[li].down_proj = .{ .qk4 = try packTensorsQk4(a, lbuf, &off, &.{.{ .t = lt.down_proj, .n = H }}, H, inter) };
                d.total_weight_bytes += qkv_bytes + o_bytes + gu_bytes + dn_bytes;
            } else {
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
                copyTensorBf16Raw(lbuf.ptr + off, lt.q_proj, q_sz * H);
                const kv_off = off + q_bytes;
                copyTensorBf16Raw(lbuf.ptr + kv_off, lt.k_proj, kv_sz * H);
                copyTensorBf16Raw(lbuf.ptr + kv_off + k_bytes, lt.v_proj, kv_sz * H);
                off = align256(qkv_off + q_bytes + k_bytes + v_bytes);

                d.layers[li].qkv_proj = .{ .bf16 = .{ .ref = lbuf.view(qkv_off), .n = @intCast(q_sz + 2 * kv_sz), .k = cfg.hidden_size } };
                d.layers[li].kv_proj = .{ .bf16 = .{ .ref = lbuf.view(kv_off), .n = @intCast(2 * kv_sz), .k = cfg.hidden_size } };
                d.layers[li].o_proj = .{ .bf16 = .{ .ref = copyTensorBf16(lbuf, &off, lt.o_proj, H * q_sz), .n = cfg.hidden_size, .k = @intCast(q_sz) } };

                const gu_off = off;
                copyTensorBf16Raw(lbuf.ptr + off, lt.gate_proj, inter * H);
                copyTensorBf16Raw(lbuf.ptr + off + g_bytes, lt.up_proj, inter * H);
                off = align256(gu_off + g_bytes + u_bytes);
                d.layers[li].gate_up = .{ .bf16 = .{ .ref = lbuf.view(gu_off), .n = @intCast(2 * inter), .k = cfg.hidden_size } };
                d.layers[li].down_proj = .{ .bf16 = .{ .ref = copyTensorBf16(lbuf, &off, lt.down_proj, H * inter), .n = cfg.hidden_size, .k = cfg.intermediate_size } };
                d.total_weight_bytes += qkv_bytes + o_bytes + gu_bytes + dn_bytes;
            }

            const kv_cache_bytes = align256(@as(usize, d.ring_size) * kv_sz * 2);
            d.layers[li].k_ctx = try d.allocBuf(kv_cache_bytes);
            d.layers[li].v_ctx = try d.allocBuf(kv_cache_bytes);
        }

        // VanillaMarkov head weights (markov_w1, markov_w2 [V, R] BF16).
        {
            const m_bytes = align256(V * R * 2);
            const mbuf = try d.allocBuf(m_bytes * 2);
            var off: usize = 0;
            d.markov_w1 = copyTensorBf16(mbuf, &off, vc.markov_w1, V * R);
            d.markov_w2 = copyTensorBf16(mbuf, &off, vc.markov_w2, V * R);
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
        if (opts.quant == .qk4) {
            const max_k = @max(tap_w, @max(q_sz, inter));
            d.qk_sums_buf = try d.allocBuf(align256((max_k / w_mod.qk_gs) * max_cb * 4));
        }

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
        if (self.qk_pipes) |*qp| qp.deinit();
        self.lin_lib.deinit();
        self.lib.deinit();
    }

    pub fn allocBuf(self: *ErgoDsparkDrafter, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(@as(usize, 256), len));
        errdefer b.deinit();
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

fn dtypeElemBytes(dt: st.DType) !usize {
    return switch (dt) {
        .bf16, .f16 => 2,
        .f32 => 4,
        else => error.UnsupportedDsparkWeightDtype,
    };
}

fn requireTensor1D(t: st.Tensor, d0: usize) !st.Tensor {
    const eb = try dtypeElemBytes(t.dtype);
    if (t.rank != 1 or t.shape[0] != d0) return error.InvalidDsparkTensorShape;
    const need_bytes = std.math.mul(usize, d0, eb) catch return error.InvalidDsparkTensorShape;
    if (t.bytes.len != need_bytes) return error.InvalidDsparkTensorShape;
    return t;
}

fn requireTensor2D(t: st.Tensor, d0: usize, d1: usize) !st.Tensor {
    const eb = try dtypeElemBytes(t.dtype);
    if (t.rank != 2 or t.shape[0] != d0 or t.shape[1] != d1) return error.InvalidDsparkTensorShape;
    const elems = std.math.mul(usize, d0, d1) catch return error.InvalidDsparkTensorShape;
    const need_bytes = std.math.mul(usize, elems, eb) catch return error.InvalidDsparkTensorShape;
    if (t.bytes.len != need_bytes) return error.InvalidDsparkTensorShape;
    return t;
}

fn requireConfWeight(t: st.Tensor, conf_in: usize) !st.Tensor {
    const eb = try dtypeElemBytes(t.dtype);
    const shape_ok = (t.rank == 2 and t.shape[0] == 1 and t.shape[1] == conf_in) or
        (t.rank == 1 and t.shape[0] == conf_in);
    if (!shape_ok) return error.InvalidDsparkTensorShape;
    const need_bytes = std.math.mul(usize, conf_in, eb) catch return error.InvalidDsparkTensorShape;
    if (t.bytes.len != need_bytes) return error.InvalidDsparkTensorShape;
    return t;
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

fn copyTensorBf16Raw(dst: [*]u8, t: st.Tensor, expected_elems: usize) void {
    switch (t.dtype) {
        .bf16 => {
            std.debug.assert(t.bytes.len == expected_elems * 2);
            @memcpy(dst[0 .. expected_elems * 2], t.bytes);
        },
        .f32 => {
            const src = t.asSlice(f32);
            std.debug.assert(src.len == expected_elems);
            const out: [*]u16 = @ptrCast(@alignCast(dst));
            for (src, 0..) |v, i| out[i] = ergo_mod.f32ToBf16(v);
        },
        .f16 => {
            const src = t.asSlice(u16);
            std.debug.assert(src.len == expected_elems);
            const out: [*]u16 = @ptrCast(@alignCast(dst));
            for (src, 0..) |b, i| {
                const h: f16 = @bitCast(b);
                out[i] = ergo_mod.f32ToBf16(@floatCast(h));
            }
        },
        else => unreachable,
    }
}

fn copyTensorBf16(buf: Buffer, off: *usize, t: st.Tensor, expected_elems: usize) BufferRef {
    const start = off.*;
    copyTensorBf16Raw(buf.ptr + start, t, expected_elems);
    off.* = align256(start + expected_elems * 2);
    return buf.view(start);
}

const TensorPart = struct { t: st.Tensor, n: usize };

fn packTensorsQk4(a: std.mem.Allocator, buf: Buffer, off: *usize, parts: []const TensorPart, total_n: usize, k: usize) !QkMatrix {
    var srcs: [3]draft_mod.Bf16Src = undefined;
    var tmps: [3]?[]u16 = .{ null, null, null };
    defer for (tmps) |opt| if (opt) |s| a.free(s);
    for (parts, 0..) |pt, i| {
        const elems = pt.n * k;
        if (pt.t.dtype == .bf16) {
            srcs[i] = .{ .src = pt.t.asSlice(u16), .n = pt.n };
        } else {
            const tmp = try a.alloc(u16, elems);
            tmps[i] = tmp;
            copyTensorBf16Raw(@ptrCast(tmp.ptr), pt.t, elems);
            srcs[i] = .{ .src = tmp, .n = pt.n };
        }
    }
    const start = off.*;
    const size = QkMatrix.byteSize(total_n, k);
    draft_mod.packBf16ConcatToQk(buf.ptr + start, srcs[0..parts.len], total_n, k);
    off.* = align256(start + size);
    return .{ .ref = buf.view(start), .n = @intCast(total_n), .k = @intCast(k) };
}
