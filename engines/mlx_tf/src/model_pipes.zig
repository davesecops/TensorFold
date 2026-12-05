//! Model parameter and pipeline declarations moved without arithmetic changes.
const owner_mod = @import("model.zig");
const Pipeline = owner_mod.Pipeline;
const mtl = owner_mod.mtl;
const shaders = owner_mod.shaders;

pub const Tfq3Pipes = struct {
    lib: mtl.Library,
    fwht_x: Pipeline,
    fwht_y: Pipeline,
    dec_fused1: [3]Pipeline,
    dec_fused2: [3]Pipeline,
    dec_fused4: [3]Pipeline,
    dec_2dsk8_1: [3]Pipeline,
    dec_2dsk8_2: [3]Pipeline,
    dec_2dsk8_4: [3]Pipeline,
    prefill: [3]Pipeline,

    pub fn compile(ctx: *mtl.Context) !Tfq3Pipes {
        const lib = try ctx.compileSource(shaders.tfq3, .fast);
        return .{
            .lib = lib,
            .fwht_x = try ctx.makePipeline(lib, "tfq3_fwht_x"),
            .fwht_y = try ctx.makePipeline(lib, "tfq3_fwht_y"),
            .dec_fused1 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused1_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused1_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused1_5b"),
            },
            .dec_fused2 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused2_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused2_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused2_5b"),
            },
            .dec_fused4 = .{
                try ctx.makePipeline(lib, "tfq3_dec_fused4_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused4_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_fused4_5b"),
            },
            .dec_2dsk8_1 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_1_5b"),
            },
            .dec_2dsk8_2 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_2_5b"),
            },
            .dec_2dsk8_4 = .{
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_3b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_4b"),
                try ctx.makePipeline(lib, "tfq3_dec_2dsk8_4_5b"),
            },
            .prefill = .{
                try ctx.makePipeline(lib, "tfq3_prefill_3b"),
                try ctx.makePipeline(lib, "tfq3_prefill_4b"),
                try ctx.makePipeline(lib, "tfq3_prefill_5b"),
            },
        };
    }

    pub fn deinit(self: *Tfq3Pipes) void {
        self.fwht_x.deinit();
        self.fwht_y.deinit();
        for (self.dec_fused1) |p| p.deinit();
        for (self.dec_fused2) |p| p.deinit();
        for (self.dec_fused4) |p| p.deinit();
        for (self.dec_2dsk8_1) |p| p.deinit();
        for (self.dec_2dsk8_2) |p| p.deinit();
        for (self.dec_2dsk8_4) |p| p.deinit();
        for (self.prefill) |p| p.deinit();
        self.lib.deinit();
    }
};

pub const Tfq5Pipes = struct {
    lib: mtl.Library,
    fwht_x_bf16: Pipeline,
    fwht_y_bf16: Pipeline,
    gemv_bf16: Pipeline,
    gemv_f16: Pipeline,
    gemm_bf16: Pipeline,
    moe_up_relu2_bf16: Pipeline,
    moe_down_f32: Pipeline,
    moe_down_rmsnorm_sum_bf16: Pipeline,
    moe_gate_up_silu_bf16: Pipeline,
    moe_down_sum_bf16: Pipeline,

    pub fn compile(ctx: *mtl.Context) !Tfq5Pipes {
        const lib = try ctx.compileSource(shaders.tfq5, .fast);
        return .{
            .lib = lib,
            .fwht_x_bf16 = try ctx.makePipeline(lib, "tfq5_fwht_x_bf16"),
            .fwht_y_bf16 = try ctx.makePipeline(lib, "tfq5_fwht_y_bf16"),
            .gemv_bf16 = try ctx.makePipeline(lib, "tfq5_gemv_bf16"),
            .gemv_f16 = try ctx.makePipeline(lib, "tfq5_gemv_f16"),
            .gemm_bf16 = try ctx.makePipeline(lib, "tfq5_gemm_bf16"),
            .moe_up_relu2_bf16 = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16"),
            .moe_down_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_f32"),
            .moe_down_rmsnorm_sum_bf16 = try ctx.makePipeline(lib, "tfq5_moe_down_rmsnorm_sum_bf16"),
            .moe_gate_up_silu_bf16 = try ctx.makePipeline(lib, "tfq5_moe_gate_up_silu_bf16"),
            .moe_down_sum_bf16 = try ctx.makePipeline(lib, "tfq5_moe_down_sum_bf16"),
        };
    }

    pub fn deinit(self: *Tfq5Pipes) void {
        self.fwht_x_bf16.deinit();
        self.fwht_y_bf16.deinit();
        self.gemv_bf16.deinit();
        self.gemv_f16.deinit();
        self.gemm_bf16.deinit();
        self.moe_up_relu2_bf16.deinit();
        self.moe_down_f32.deinit();
        self.moe_down_rmsnorm_sum_bf16.deinit();
        self.moe_gate_up_silu_bf16.deinit();
        self.moe_down_sum_bf16.deinit();
        self.lib.deinit();
    }
};

pub const ErgoPipes = struct {
    lib: mtl.Library,
    embed_norm: Pipeline,
    residual_norm: Pipeline,
    qk_norm_rope: Pipeline,
    flash_attn: Pipeline,
    router: Pipeline,
    relu2: Pipeline,
    expert_combine_bf16: Pipeline,
    expert_combine_f32: Pipeline,
    f32_to_bf16: Pipeline,
    kv_compact_gather_ring: Pipeline,
    kv_compact_scatter_ring: Pipeline,

    pub fn compile(ctx: *mtl.Context) !ErgoPipes {
        const lib = try ctx.compileSource(shaders.ergo, .precise);
        errdefer lib.deinit();
        const embed_norm = try ctx.makePipeline(lib, "ergo_embed_norm_f32_bf16");
        errdefer embed_norm.deinit();
        const residual_norm = try ctx.makePipeline(lib, "ergo_residual_norm_f32_bf16");
        errdefer residual_norm.deinit();
        const qk_norm_rope = try ctx.makePipeline(lib, "ergo_qk_norm_interleaved_rope");
        errdefer qk_norm_rope.deinit();
        const flash_attn = try ctx.makePipeline(lib, "ergo_flash_attn");
        errdefer flash_attn.deinit();
        const router = try ctx.makePipeline(lib, "ergo_sigmoid_topk_router");
        errdefer router.deinit();
        const relu2 = try ctx.makePipeline(lib, "ergo_relu2_bf16");
        errdefer relu2.deinit();
        const expert_combine_bf16 = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum");
        errdefer expert_combine_bf16.deinit();
        const expert_combine_f32 = try ctx.makePipeline(lib, "ergo_expert_rmsnorm_weighted_sum_f32");
        errdefer expert_combine_f32.deinit();
        const f32_to_bf16 = try ctx.makePipeline(lib, "ergo_f32_to_bf16");
        errdefer f32_to_bf16.deinit();
        const kv_compact_gather_ring = try ctx.makePipeline(lib, "ergo_kv_compact_gather_ring");
        errdefer kv_compact_gather_ring.deinit();
        const kv_compact_scatter_ring = try ctx.makePipeline(lib, "ergo_kv_compact_scatter_ring");
        errdefer kv_compact_scatter_ring.deinit();
        return .{
            .lib = lib,
            .embed_norm = embed_norm,
            .residual_norm = residual_norm,
            .qk_norm_rope = qk_norm_rope,
            .flash_attn = flash_attn,
            .router = router,
            .relu2 = relu2,
            .expert_combine_bf16 = expert_combine_bf16,
            .expert_combine_f32 = expert_combine_f32,
            .f32_to_bf16 = f32_to_bf16,
            .kv_compact_gather_ring = kv_compact_gather_ring,
            .kv_compact_scatter_ring = kv_compact_scatter_ring,
        };
    }

    pub fn deinit(self: *ErgoPipes) void {
        self.embed_norm.deinit();
        self.residual_norm.deinit();
        self.qk_norm_rope.deinit();
        self.flash_attn.deinit();
        self.router.deinit();
        self.relu2.deinit();
        self.expert_combine_bf16.deinit();
        self.expert_combine_f32.deinit();
        self.f32_to_bf16.deinit();
        self.kv_compact_gather_ring.deinit();
        self.kv_compact_scatter_ring.deinit();
        self.lib.deinit();
    }
};
