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
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
pub const nowMs = model_mod.nowMs;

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

pub const max_block_size: usize = 16;
pub const max_num_taps: usize = 8;
pub const max_layers: usize = 16;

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
    target_layer_ids: [max_num_taps]usize = .{ 1, 16, 31, 46, 61, 0, 0, 0 },

    pub fn qSize(self: DsparkConfig) u32 {
        return self.num_heads * self.head_dim;
    }

    pub fn kvSize(self: DsparkConfig) u32 {
        return self.num_kv_heads * self.head_dim;
    }

    pub fn tapWidth(self: DsparkConfig) u32 {
        return @as(u32, @intCast(self.num_taps)) * self.hidden_size;
    }

    pub fn load(a: std.mem.Allocator, draft_dir: []const u8) !DsparkConfig {
        const cfg_path = try std.fs.path.join(a, &.{ draft_dir, "config.json" });
        defer a.free(cfg_path);
        const bytes = try st.mapFile(a, cfg_path);
        defer st.unmapFile(bytes);

        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;

        var c = DsparkConfig{};
        c.num_layers = getUsizeOr(root, "num_hidden_layers", 5);
        if (c.num_layers == 0 or c.num_layers > max_layers) return error.UnsupportedDsparkLayers;
        c.hidden_size = @intCast(getUsizeOr(root, "hidden_size", 8192));
        c.intermediate_size = @intCast(getUsizeOr(root, "intermediate_size", 16384));
        c.num_heads = @intCast(getUsizeOr(root, "num_attention_heads", 64));
        c.num_kv_heads = @intCast(getUsizeOr(root, "num_key_value_heads", 8));
        c.head_dim = @intCast(getUsizeOr(root, "head_dim", c.hidden_size / c.num_heads));
        c.vocab_size = @intCast(getUsizeOr(root, "vocab_size", 262144));
        c.rms_norm_eps = @floatCast(getF64Or(root, "rms_norm_eps", 1e-12));
        c.rope_theta = getF64Or(root, "rope_theta", 1_000_000.0);
        if (root.get("rope_parameters")) |rp| {
            if (rp == .object) c.rope_theta = getF64Or(rp.object, "rope_theta", c.rope_theta);
        }
        c.sliding_window = @intCast(getUsizeOr(root, "sliding_window", 32768));
        c.block_size = @intCast(getUsizeOr(root, "block_size", 8));
        c.mask_token_id = @intCast(getUsizeOr(root, "mask_token_id", 4));
        c.markov_rank = @intCast(getUsizeOr(root, "markov_rank", 256));
        c.enable_confidence_head = getBoolOr(root, "enable_confidence_head", true);
        c.confidence_head_with_markov = getBoolOr(root, "confidence_head_with_markov", true);

        var dflash_causal_override: ?bool = null;
        if (root.get("dflash_config")) |dc_val| {
            if (dc_val == .object) {
                const dc = dc_val.object;
                if (dc.get("projector_type")) |pt| {
                    if (pt == .string and !std.mem.eql(u8, pt.string, "dspark") and !std.mem.eql(u8, pt.string, "linear")) {
                        return error.UnsupportedDsparkProjector;
                    }
                }
                if (dc.get("block_size") != null) c.block_size = @intCast(getUsizeOr(dc, "block_size", c.block_size));
                if (dc.get("mask_token_id") != null) c.mask_token_id = @intCast(getUsizeOr(dc, "mask_token_id", c.mask_token_id));
                if (dc.get("markov_rank") != null) c.markov_rank = @intCast(getUsizeOr(dc, "markov_rank", c.markov_rank));
                if (dc.get("enable_confidence_head") != null) c.enable_confidence_head = getBoolOr(dc, "enable_confidence_head", c.enable_confidence_head);
                if (dc.get("confidence_head_with_markov") != null) c.confidence_head_with_markov = getBoolOr(dc, "confidence_head_with_markov", c.confidence_head_with_markov);
                if (dc.get("causal")) |cv| {
                    if (cv == .bool) dflash_causal_override = cv.bool;
                }
                if (dc.get("target_layer_ids")) |tli| {
                    if (tli == .array and tli.array.items.len > 0 and tli.array.items.len <= max_num_taps) {
                        c.num_taps = tli.array.items.len;
                        for (tli.array.items, 0..) |item, idx| {
                            c.target_layer_ids[idx] = @intCast(item.integer);
                        }
                    }
                }
            }
        }
        if (c.block_size == 0 or c.block_size > max_block_size) return error.UnsupportedDsparkBlockSize;

        // Causality precedence: explicit is_causal > dflash_config.causal > layer_types[0] == sliding_attention.
        if (root.get("is_causal")) |ic| {
            if (ic == .bool) c.is_causal = ic.bool;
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
    qkv_proj: Bf16Matrix,
    kv_proj: Bf16Matrix,
    o_proj: Bf16Matrix,
    gate_up: Bf16Matrix,
    down_proj: Bf16Matrix,
    k_ctx: Buffer,
    v_ctx: Buffer,
};

pub const ErgoDsparkDrafter = struct {
    pub const max_ctx_batch: u32 = 512;

    a: std.mem.Allocator,
    ctx: *mtl.Context,
    cfg: DsparkConfig,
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

    bufs: std.ArrayList(Buffer) = .empty,
    fc: Bf16Matrix,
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
    pub const deinit = @import("ergo_dspark_init.zig").Methods.deinit;
    pub const allocBuf = @import("ergo_dspark_init.zig").Methods.allocBuf;
    pub const reset = @import("ergo_dspark_init.zig").Methods.reset;

    pub const dispatchBf16 = @import("ergo_dspark_propose.zig").Methods.dispatchBf16;
    pub const ingestPackedTaps = @import("ergo_dspark_propose.zig").Methods.ingestPackedTaps;
    pub const ingestFromModel = @import("ergo_dspark_propose.zig").Methods.ingestFromModel;
    pub const encodeBackboneAndBaseLogits = @import("ergo_dspark_propose.zig").Methods.encodeBackboneAndBaseLogits;
    pub const encodeConfidenceHead = @import("ergo_dspark_propose.zig").Methods.encodeConfidenceHead;
    pub const proposeGreedy = @import("ergo_dspark_propose.zig").Methods.proposeGreedy;
    pub const proposeSampled = @import("ergo_dspark_propose.zig").Methods.proposeSampled;
};

pub const ErgoDsparkDecoder = @import("ergo_dspark_verify.zig").ErgoDsparkDecoder;

fn getUsizeOr(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn getF64Or(obj: std.json.ObjectMap, key: []const u8, fallback: f64) f64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn getBoolOr(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

test {
    _ = @import("ergo_dspark_test.zig");
}
