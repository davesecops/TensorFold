//! Amazon-FMR/Ergo-dspark (DSparkDraftModel) native Metal drafter and speculative decoder.
pub const std = @import("std");
pub const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
pub const st = @import("safetensors.zig");
pub const w_mod = @import("weights.zig");
pub const model_mod = @import("model.zig");
pub const spec_mod = @import("speculate.zig");
pub const samp_mod = @import("sampler.zig");
pub const ergo_mod = @import("ergo.zig");

pub const Model = model_mod.Model;
pub const Bf16Matrix = w_mod.Bf16Matrix;
pub const QkMatrix = w_mod.QkMatrix;
pub const QkParams = model_mod.QkParams;
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
pub const nowMs = model_mod.nowMs;

pub const DraftQuant = enum {
    bf16,
    qk4,

    pub fn name(self: DraftQuant) []const u8 {
        return @tagName(self);
    }
};

pub const DsparkInitOptions = struct {
    quant: DraftQuant = .bf16,
};

pub const DsparkMatrix = union(enum) {
    bf16: Bf16Matrix,
    qk4: QkMatrix,
};

pub const DsparkRowSumsParams = extern struct {
    rows: u32,
    width: u32,
    sums_stride: u32,
};

pub const Qk4Pipes = @import("ergo_dspark_qk4.zig").Qk4Pipes;

pub const DsparkLinearParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    add_res: u32,
};

pub const DsparkEmbedParams = extern struct {
    rows: u32,
    hidden: u32,
    embed_dtype: u32,
    pad0: u32 = 0,
};

pub const DsparkPackTapsParams = extern struct {
    n_rows: u32,
    hidden: u32,
    num_taps: u32,
    layer_stride_elems: u32,
};

pub const DsparkRmsNormParams = extern struct {
    rows: u32,
    hidden: u32,
    add_res: u32,
    eps: f32,
};

pub const DsparkCtxKvParams = extern struct {
    rows: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_size: u32,
    eps: f32,
};

pub const DsparkBlkQkvParams = extern struct {
    block_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    eps: f32,
};

pub const DsparkAttnParams = extern struct {
    block_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    prefix_len: u32,
    ring_size: u32,
    sliding_window: u32,
    is_causal: u32,
    scale: f32,
};

pub const DsparkSwigluParams = extern struct {
    rows: u32,
    inter: u32,
};

pub const DsparkMarkovParams = extern struct {
    vocab: u32,
    rank: u32,
    chunks: u32,
    prev_slot: u32,
    out_slot: u32,
    write_logits: u32,
};

pub const DsparkConfParams = extern struct {
    block_size: u32,
    hidden: u32,
    rank: u32,
    with_markov: u32,
};

pub const max_block_size: usize = 8;
pub const max_verify_rows: usize = max_block_size + 1;
pub const max_num_taps: usize = 5;
pub const max_layers: usize = 16;
pub const max_markov_rank: u32 = 512;
pub const supported_head_dim: u32 = 128;

pub const DsparkConfig = struct {
    num_layers: usize = 5,
    hidden_size: u32 = 8192,
    intermediate_size: u32 = 16384,
    num_heads: u32 = 64,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    vocab_size: u32 = 262144,
    rms_norm_eps: f32 = 1e-12,
    rope_theta: f64 = 1_000_000.0,
    sliding_window: u32 = 32768,
    block_size: u32 = 8,
    mask_token_id: u32 = 4,
    markov_rank: u32 = 256,
    enable_confidence_head: bool = true,
    confidence_head_with_markov: bool = true,
    is_causal: bool = true,
    num_taps: usize = 5,
    target_layer_ids: [max_num_taps]usize = .{ 1, 16, 31, 46, 61 },

    pub fn qSize(self: DsparkConfig) u32 {
        return self.num_heads * self.head_dim;
    }

    pub fn kvSize(self: DsparkConfig) u32 {
        return self.num_kv_heads * self.head_dim;
    }

    pub fn tapWidth(self: DsparkConfig) u32 {
        return @as(u32, @intCast(self.num_taps)) * self.hidden_size;
    }

    /// Centralized admission guard covering all kernel, scratch, and target-tap bounds.
    pub fn validate(self: DsparkConfig) !void {
        if (self.num_layers == 0 or self.num_layers > max_layers) return error.UnsupportedDsparkLayers;
        if (self.hidden_size == 0 or self.intermediate_size == 0) return error.InvalidDsparkConfig;
        if (self.num_heads == 0 or self.num_kv_heads == 0) return error.InvalidDsparkConfig;
        if ((self.num_heads % self.num_kv_heads) != 0) return error.UnsupportedDsparkGqa;
        if (self.head_dim != supported_head_dim) return error.UnsupportedDsparkHeadDim;
        if (self.vocab_size == 0 or self.mask_token_id >= self.vocab_size) return error.InvalidDsparkVocab;
        if (self.markov_rank == 0 or self.markov_rank > max_markov_rank) return error.UnsupportedDsparkMarkovRank;
        if (self.block_size == 0 or self.block_size > max_block_size) return error.UnsupportedDsparkBlockSize;
        if (self.num_taps == 0 or self.num_taps > max_num_taps) return error.UnsupportedDsparkTapCount;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidDsparkConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidDsparkConfig;

        for (1..self.num_taps) |i| {
            if (self.target_layer_ids[i] <= self.target_layer_ids[i - 1]) return error.InvalidDsparkTargetLayerOrder;
        }

        // Reject overflowing projection dimensions or scratch byte sizes before allocation.
        const q_sz = std.math.mul(u32, self.num_heads, self.head_dim) catch return error.InvalidDsparkConfig;
        const kv_sz = std.math.mul(u32, self.num_kv_heads, self.head_dim) catch return error.InvalidDsparkConfig;
        const two_kv = std.math.mul(u32, kv_sz, 2) catch return error.InvalidDsparkConfig;
        const qkv_sz = std.math.add(u32, q_sz, two_kv) catch return error.InvalidDsparkConfig;
        const two_inter = std.math.mul(u32, self.intermediate_size, 2) catch return error.InvalidDsparkConfig;
        const tap_w = std.math.mul(u32, @intCast(self.num_taps), self.hidden_size) catch return error.InvalidDsparkConfig;
        _ = std.math.add(u32, self.vocab_size, 255) catch return error.InvalidDsparkConfig;

        const h: usize = self.hidden_size;
        _ = checkedBytes(h, tap_w, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(qkv_sz, h, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(two_inter, h, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(self.vocab_size, self.markov_rank, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(self.block_size, self.vocab_size, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(ErgoDsparkDrafter.max_ctx_batch, tap_w, 2) catch return error.InvalidDsparkConfig;
        _ = checkedBytes(ErgoDsparkDrafter.max_ctx_batch, two_kv, 2) catch return error.InvalidDsparkConfig;
    }

    pub fn load(a: std.mem.Allocator, draft_dir: []const u8) !DsparkConfig {
        const cfg_path = try std.fs.path.join(a, &.{ draft_dir, "config.json" });
        defer a.free(cfg_path);
        const bytes = try st.mapFile(a, cfg_path);
        defer st.unmapFile(bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidDsparkConfig;
        const root = parsed.value.object;

        var c = DsparkConfig{};
        c.num_layers = try readOptUsize(root, "num_hidden_layers", 5);
        c.hidden_size = try readOptU32(root, "hidden_size", 8192);
        c.intermediate_size = try readOptU32(root, "intermediate_size", 16384);
        c.num_heads = try readOptU32(root, "num_attention_heads", 64);
        c.num_kv_heads = try readOptU32(root, "num_key_value_heads", 8);
        if (root.get("head_dim") != null) {
            c.head_dim = try readOptU32(root, "head_dim", 128);
        } else {
            if (c.num_heads == 0) return error.InvalidDsparkConfig;
            c.head_dim = c.hidden_size / c.num_heads;
        }
        c.vocab_size = try readOptU32(root, "vocab_size", 262144);
        c.rms_norm_eps = @floatCast(try readOptF64(root, "rms_norm_eps", 1e-12));
        c.rope_theta = try readOptF64(root, "rope_theta", 1_000_000.0);
        if (root.get("rope_parameters")) |rp| {
            if (rp != .object) return error.InvalidDsparkConfig;
            c.rope_theta = try readOptF64(rp.object, "rope_theta", c.rope_theta);
        }
        c.sliding_window = try readOptU32(root, "sliding_window", 32768);
        c.block_size = try readOptU32(root, "block_size", 8);
        c.mask_token_id = try readOptU32(root, "mask_token_id", 4);
        c.markov_rank = try readOptU32(root, "markov_rank", 256);
        c.enable_confidence_head = try readOptBool(root, "enable_confidence_head", true);
        c.confidence_head_with_markov = try readOptBool(root, "confidence_head_with_markov", true);

        var dflash_causal_override: ?bool = null;
        if (root.get("dflash_config")) |dc_val| {
            if (dc_val != .object) return error.InvalidDsparkConfig;
            const dc = dc_val.object;
            if (dc.get("projector_type")) |pt| {
                if (pt != .string or (!std.mem.eql(u8, pt.string, "dspark") and !std.mem.eql(u8, pt.string, "linear"))) {
                    return error.UnsupportedDsparkProjector;
                }
            }
            if (dc.get("block_size") != null) c.block_size = try readOptU32(dc, "block_size", c.block_size);
            if (dc.get("mask_token_id") != null) c.mask_token_id = try readOptU32(dc, "mask_token_id", c.mask_token_id);
            if (dc.get("markov_rank") != null) c.markov_rank = try readOptU32(dc, "markov_rank", c.markov_rank);
            if (dc.get("enable_confidence_head") != null) c.enable_confidence_head = try readOptBool(dc, "enable_confidence_head", c.enable_confidence_head);
            if (dc.get("confidence_head_with_markov") != null) c.confidence_head_with_markov = try readOptBool(dc, "confidence_head_with_markov", c.confidence_head_with_markov);
            if (dc.get("causal")) |cv| {
                if (cv != .bool) return error.InvalidDsparkConfig;
                dflash_causal_override = cv.bool;
            }
            if (dc.get("target_layer_ids")) |tli| {
                if (tli != .array) return error.InvalidDsparkConfig;
                if (tli.array.items.len == 0 or tli.array.items.len > max_num_taps) return error.UnsupportedDsparkTapCount;
                c.num_taps = tli.array.items.len;
                c.target_layer_ids = @splat(0);
                for (tli.array.items, 0..) |item, idx| {
                    if (item != .integer) return error.InvalidDsparkConfig;
                    c.target_layer_ids[idx] = std.math.cast(usize, item.integer) orelse return error.InvalidDsparkConfig;
                }
            }
        }

        // Causality precedence: explicit is_causal > dflash_config.causal > layer_types[0] == sliding_attention.
        if (root.get("is_causal")) |ic| {
            if (ic != .bool) return error.InvalidDsparkConfig;
            c.is_causal = ic.bool;
        } else if (dflash_causal_override) |ov| {
            c.is_causal = ov;
        } else if (root.get("layer_types")) |lt| {
            if (lt == .array and lt.array.items.len > 0 and lt.array.items[0] == .string) {
                c.is_causal = std.mem.eql(u8, lt.array.items[0].string, "sliding_attention");
            } else {
                c.is_causal = false;
            }
        } else {
            c.is_causal = false;
        }

        try c.validate();
        return c;
    }

    pub fn isDsparkDraftDir(a: std.mem.Allocator, draft_dir: []const u8) bool {
        const cfg_path = std.fs.path.join(a, &.{ draft_dir, "config.json" }) catch return false;
        defer a.free(cfg_path);
        const bytes = st.mapFile(a, cfg_path) catch return false;
        defer st.unmapFile(bytes);
        const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        const root = parsed.value.object;
        if (root.get("architectures")) |archs| {
            if (archs == .array) {
                for (archs.array.items) |it| {
                    if (it == .string) {
                        if (std.mem.eql(u8, it.string, "DSparkDraftModel") or
                            std.mem.eql(u8, it.string, "Qwen3DSparkModel"))
                        {
                            return true;
                        }
                    }
                }
            }
        }
        if (root.get("dflash_config")) |dc| {
            if (dc == .object) {
                if (dc.object.get("projector_type")) |pt| {
                    if (pt == .string and std.mem.eql(u8, pt.string, "dspark")) return true;
                }
            }
        }
        return root.get("markov_rank") != null;
    }
};

pub const SharedTargetRefs = struct {
    embed_codes: BufferRef,
    embed_dtype: u32, // 0 = bf16, 1 = f16, 2 = f32
    lm_head: Bf16Matrix,

    pub fn fromModel(m: *const Model) !SharedTargetRefs {
        if (m.w.embed.bits != 0) return error.UnsupportedDsparkTargetEmbed;
        const head_bf16 = switch (m.w.lm_head) {
            .bf16 => |bm| bm,
            else => return error.UnsupportedDsparkTargetLmHead,
        };
        return .{
            .embed_codes = m.w.embed.codes,
            .embed_dtype = @backingInt(m.w.embed.sb_dtype),
            .lm_head = head_bf16,
        };
    }
};

pub const DraftProposal = struct {
    gamma: usize = 0,
    verify_ids: [max_block_size + 1]u32 = @splat(0),
    confidence: [max_block_size]f32 = @splat(1.0),
    confidence_raw: [max_block_size]f32 = @splat(0.0),
    draft_ms: f64 = 0.0,
};

pub const DsparkLayer = struct {
    input_norm: BufferRef,
    post_norm: BufferRef,
    q_norm: BufferRef,
    k_norm: BufferRef,
    qkv_proj: DsparkMatrix,
    kv_proj: DsparkMatrix,
    o_proj: DsparkMatrix,
    gate_up: DsparkMatrix,
    down_proj: DsparkMatrix,
    k_ctx: Buffer,
    v_ctx: Buffer,
};

pub const ErgoDsparkDrafter = struct {
    pub const max_ctx_batch: u32 = 512;

    a: std.mem.Allocator,
    ctx: *mtl.Context,
    cfg: DsparkConfig,
    quant: DraftQuant = .bf16,
    ring_size: u32,
    total_weight_bytes: usize = 0,

    lib: mtl.Library,
    lin_lib: mtl.Library,
    p_embed: Pipeline,
    p_pack_taps: Pipeline,
    p_rms_norm: Pipeline,
    p_ctx_kv: Pipeline,
    p_blk_qkv: Pipeline,
    p_attn: Pipeline,
    p_swiglu: Pipeline,
    p_markov_s1: Pipeline,
    p_markov_s2: Pipeline,
    p_conf: Pipeline,
    p_bf16_mv1: Pipeline,
    p_bf16_mvm: Pipeline,
    p_bf16_mm32: Pipeline,
    p_bf16_mm64: Pipeline,
    qk_pipes: ?Qk4Pipes = null,

    bufs: std.ArrayList(Buffer) = .empty,
    fc: DsparkMatrix,
    hidden_norm: BufferRef,
    final_norm: BufferRef,
    markov_w1: BufferRef,
    markov_w2: BufferRef,
    conf_proj_w: ?BufferRef = null,
    conf_proj_b: ?BufferRef = null,
    layers: [max_layers]DsparkLayer = undefined,

    inv_freq_buf: Buffer,
    row_idx_buf: Buffer,
    ctx_taps_buf: Buffer,
    ctx_proj_buf: Buffer,
    ctx_normed_buf: Buffer,
    ctx_kv_buf: Buffer,
    qk_sums_buf: ?Buffer = null,

    blk_toks_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    qkv_buf: Buffer,
    q_blk_buf: Buffer,
    k_blk_buf: Buffer,
    v_blk_buf: Buffer,
    attn_out_buf: Buffer,
    delta_buf: Buffer,
    mlp_gu_buf: Buffer,
    mlp_act_buf: Buffer,
    raw_hidden_buf: Buffer,

    base_logits_buf: Buffer,
    step_logits_buf: Buffer,
    markov_toks_buf: Buffer,
    chunk_val_buf: Buffer,
    chunk_idx_buf: Buffer,
    out_max_buf: Buffer,
    conf_raw_buf: Buffer,
    conf_prob_buf: Buffer,

    ctx_len: u32 = 0,
    last_ingest_ms: f64 = 0.0,
    last_draft_ms: f64 = 0.0,

    pub const init = @import("ergo_dspark_init.zig").Methods.init;
    pub const initWithOptions = @import("ergo_dspark_init.zig").Methods.initWithOptions;
    pub const deinit = @import("ergo_dspark_init.zig").Methods.deinit;
    pub const allocBuf = @import("ergo_dspark_init.zig").Methods.allocBuf;
    pub const reset = @import("ergo_dspark_init.zig").Methods.reset;

    pub const dispatchBf16 = @import("ergo_dspark_propose.zig").Methods.dispatchBf16;
    pub const dispatchQk4 = @import("ergo_dspark_propose.zig").Methods.dispatchQk4;
    pub const dispatchLinear = @import("ergo_dspark_propose.zig").Methods.dispatchLinear;
    pub const ingestPackedTaps = @import("ergo_dspark_propose.zig").Methods.ingestPackedTaps;
    pub const ingestFromModel = @import("ergo_dspark_propose.zig").Methods.ingestFromModel;
    pub const encodeBackboneAndBaseLogits = @import("ergo_dspark_propose.zig").Methods.encodeBackboneAndBaseLogits;
    pub const encodeConfidenceHead = @import("ergo_dspark_propose.zig").Methods.encodeConfidenceHead;
    pub const proposeGreedy = @import("ergo_dspark_propose.zig").Methods.proposeGreedy;
    pub const proposeSampled = @import("ergo_dspark_propose.zig").Methods.proposeSampled;
};

pub const ErgoDsparkDecoder = @import("ergo_dspark_verify.zig").ErgoDsparkDecoder;

pub const DraftSampleMode = enum {
    argmax,
    crn,

    pub fn name(self: DraftSampleMode) []const u8 {
        return @tagName(self);
    }
};

pub const PhaseTimings = struct {
    draft_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    ingest_ms: f64 = 0.0,
};

pub fn parseDraftQuant(raw: []const u8) !DraftQuant {
    if (std.mem.eql(u8, raw, "bf16")) return .bf16;
    if (std.mem.eql(u8, raw, "qk4") or std.mem.eql(u8, raw, "qk4_g64")) return .qk4;
    return error.InvalidDraftQuant;
}

pub fn parseDraftSampleMode(raw: []const u8) !DraftSampleMode {
    if (std.mem.eql(u8, raw, "argmax")) return .argmax;
    if (std.mem.eql(u8, raw, "crn")) return .crn;
    return error.InvalidDraftSampleMode;
}

pub const DsparkDecodeOpts = struct {
    conf_thresh: f32 = 0.0,
    max_gamma: usize = max_block_size,
    sample_mode: DraftSampleMode = .argmax,
    quant: DraftQuant = .bf16,

    pub fn apply(self: DsparkDecodeOpts, dec: *ErgoDsparkDecoder) void {
        dec.draft_conf_thresh = self.conf_thresh;
        dec.draft_max_gamma = self.max_gamma;
        dec.draft_sample_mode = self.sample_mode;
    }

    /// Consume `--draft-quant`, `--draft-sample-mode`, `--draft-conf-thresh`, or `--draft-max-gamma`.
    pub fn consumeArg(self: *DsparkDecodeOpts, args: anytype, idx: *usize) !bool {
        const arg: []const u8 = args[idx.*];
        if (std.mem.eql(u8, arg, "--draft-quant")) {
            if (idx.* + 1 >= args.len) return error.MissingDraftQuant;
            self.quant = try parseDraftQuant(args[idx.* + 1]);
            idx.* += 1;
            return true;
        }
        const quant_prefix = "--draft-quant=";
        if (std.mem.startsWith(u8, arg, quant_prefix)) {
            self.quant = try parseDraftQuant(arg[quant_prefix.len..]);
            return true;
        }
        if (std.mem.eql(u8, arg, "--draft-sample-mode")) {
            if (idx.* + 1 >= args.len) return error.MissingDraftSampleMode;
            self.sample_mode = try parseDraftSampleMode(args[idx.* + 1]);
            idx.* += 1;
            return true;
        }
        const mode_prefix = "--draft-sample-mode=";
        if (std.mem.startsWith(u8, arg, mode_prefix)) {
            self.sample_mode = try parseDraftSampleMode(arg[mode_prefix.len..]);
            return true;
        }
        if (std.mem.eql(u8, arg, "--draft-conf-thresh")) {
            if (idx.* + 1 >= args.len) return error.InvalidDraftConfThresh;
            self.conf_thresh = try parseDraftConfThresh(args[idx.* + 1]);
            idx.* += 1;
            return true;
        }
        const conf_prefix = "--draft-conf-thresh=";
        if (std.mem.startsWith(u8, arg, conf_prefix)) {
            self.conf_thresh = try parseDraftConfThresh(arg[conf_prefix.len..]);
            return true;
        }
        if (std.mem.eql(u8, arg, "--draft-max-gamma")) {
            if (idx.* + 1 >= args.len) return error.InvalidDraftMaxGamma;
            self.max_gamma = try parseDraftMaxGamma(args[idx.* + 1]);
            idx.* += 1;
            return true;
        }
        const gamma_prefix = "--draft-max-gamma=";
        if (std.mem.startsWith(u8, arg, gamma_prefix)) {
            self.max_gamma = try parseDraftMaxGamma(arg[gamma_prefix.len..]);
            return true;
        }
        return false;
    }
};

pub fn parseDraftConfThresh(raw: []const u8) !f32 {
    const v = std.fmt.parseFloat(f32, raw) catch return error.InvalidDraftConfThresh;
    if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return error.InvalidDraftConfThresh;
    return v;
}

pub fn parseDraftMaxGamma(raw: []const u8) !usize {
    const g = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidDraftMaxGamma;
    if (g == 0 or g > max_block_size) return error.InvalidDraftMaxGamma;
    return g;
}

pub fn checkedBytes(a: usize, b: usize, elem_bytes: usize) !usize {
    const elems = std.math.mul(usize, a, b) catch return error.InvalidDsparkConfig;
    const raw = std.math.mul(usize, elems, elem_bytes) catch return error.InvalidDsparkConfig;
    return std.math.add(usize, raw, 255) catch return error.InvalidDsparkConfig;
}

fn readOptUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) !usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| std.math.cast(usize, i) orelse error.InvalidDsparkConfig,
        else => error.InvalidDsparkConfig,
    };
}

fn readOptU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) !u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| std.math.cast(u32, i) orelse error.InvalidDsparkConfig,
        else => error.InvalidDsparkConfig,
    };
}

fn readOptF64(obj: std.json.ObjectMap, key: []const u8, fallback: f64) !f64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidDsparkConfig,
    };
}

fn readOptBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) !bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidDsparkConfig,
    };
}

test {
    _ = @import("ergo_dspark_test.zig");
}
