//! Metal kernel contract probes, planted controls, and split-path parity for mlx_tf `tfq5_moe_down_rmsnorm_sum_bf16`.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");
const ref = @import("metal_tfq5_moe_ref.zig");

const c = contract.spec;
const g = contract.gates;

const Tfq5MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32,
    eps: f32,
};

const ErgoExpertCombineParams = extern struct {
    rows: u32,
    hidden: u32,
    top_k: u32,
    eps: f32,
};

pub const Kind = enum { uniform, mixed };

pub const Mutation = enum {
    none,
    drop_slot_accum,
    drop_cross_lane_rms,
    drop_add_res,
};

const uniform_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 192, .k = 192 },
    .{ .rows = 4, .n = 320, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 256 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

const mixed_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 192, .k = 192 },
    .{ .rows = 4, .n = 320, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 256 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

const moe_tiles = [3]c.Tile{
    .{ .size = 4, .step = 1, .min = 1 },
    .{ .size = 256, .step = 64, .min = 128 },
    .{ .size = 128, .step = 64, .min = 128 },
};

fn cfgFor(kind: Kind) ref.Config {
    return switch (kind) {
        .uniform => .{ .top_k = 4, .n_experts = 6, .is_mixed = false, .add_res = false, .rate_x2 = 6 },
        .mixed => .{ .top_k = 8, .n_experts = 10, .is_mixed = true, .add_res = true, .rate_x2 = 0 },
    };
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .uniform => .{
            .name = switch (mut) {
                .none => "metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16",
                .drop_slot_accum => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops slot accumulation",
                .drop_cross_lane_rms => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops cross-lane rms",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.depth,
            .ops = 24,
            .mids = 1,
            .out = .bf16,
            .tiles = moe_tiles,
            .served = &uniform_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        },
        .mixed => .{
            .name = switch (mut) {
                .none => "metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16",
                .drop_add_res => "control: metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16 drops add_res",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.depth,
            .ops = 24,
            .mids = 1,
            .out = .bf16,
            .tiles = moe_tiles,
            .served = &mixed_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.tfq5;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .drop_slot_accum => .{
            .from = "float prev = (slot == 0u) ? 0.0f : acc_buf[c];",
            .to = "float prev = 0.0f;",
        },
        .drop_cross_lane_rms => .{
            .from = "float total_sq = simd_sum(sq_part);",
            .to = "float total_sq = sq_part;",
        },
        .drop_add_res => .{
            .from = "out_row[c] = (P.add_res != 0u) ? bfloat(float(out_row[c]) + next) : bfloat(next);",
            .to = "out_row[c] = bfloat(next);",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    mut: Mutation,
    pipe: mtl.Pipeline,
    v: g.VTable,
    data: ?ref.Data = null,
    tie_buf: ?[]f64 = null,
    w_ref: rig_.Ref = undefined,
    sc_ref: rig_.Ref = undefined,
    susv_ref: rig_.Ref = undefined,
    lut_ref: rig_.Ref = undefined,
    rbr_ref: rig_.Ref = undefined,
    rbw_ref: rig_.Ref = undefined,
    desc_ref: rig_.Ref = undefined,
    act_ref: rig_.Ref = undefined,
    inds_ref: rig_.Ref = undefined,
    wts_ref: rig_.Ref = undefined,
    nsc_ref: rig_.Ref = undefined,
    yscr_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, "tfq5_moe_down_rmsnorm_sum_bf16");
        errdefer pipe.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .mut = mut,
            .pipe = pipe,
            .v = g.hooks(Probe),
        };
    }

    fn drop(self: *Probe) void {
        if (self.data) |d| d.deinit();
        self.data = null;
        if (self.tie_buf) |tb| self.a.free(tb);
        self.tie_buf = null;
        self.rig.reset();
    }

    pub fn deinit(self: *Probe) void {
        self.drop();
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .spec = specFor(self.kind, self.mut),
            .ctx = self,
            .vt = &self.v,
            .control = if (self.mut == .none) null else .shapes,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 128 or shape.k < 128) return false;
        if (fill == .stress and shape.k < 512) return false;
        self.drop();
        const d = try ref.Data.init(self.a, shape, cfgFor(self.kind), fill, seed);
        errdefer d.deinit();
        errdefer self.rig.reset();

        self.w_ref = try self.rig.input(std.mem.sliceAsBytes(d.words));
        self.sc_ref = try self.rig.input(std.mem.sliceAsBytes(d.scales));
        self.susv_ref = try self.rig.input(std.mem.sliceAsBytes(d.su_sv));
        self.lut_ref = try self.rig.input(std.mem.sliceAsBytes(ref.lut_fp16));
        self.rbr_ref = try self.rig.input(std.mem.sliceAsBytes(d.rb_rates));
        self.rbw_ref = try self.rig.input(std.mem.sliceAsBytes(d.rb_woffs));
        self.desc_ref = try self.rig.input(std.mem.sliceAsBytes(d.descs));
        self.act_ref = try self.rig.input(std.mem.sliceAsBytes(d.act_in));
        self.inds_ref = try self.rig.input(std.mem.sliceAsBytes(d.expert_inds));
        self.wts_ref = try self.rig.input(std.mem.sliceAsBytes(d.expert_weights));
        self.nsc_ref = try self.rig.input(std.mem.sliceAsBytes(d.norm_scales));
        self.yscr_ref = try self.rig.scratch(d.shape.rows * 2 * d.shape.n * 4);
        self.out_ref = try self.rig.output(d.outputs() * 2);
        self.data = d;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const d = self.data.?;
        if (d.cfg.add_res) {
            @memcpy(self.rig.bytes(self.out_ref, d.outputs() * 2), std.mem.sliceAsBytes(d.out_init));
        } else {
            @memset(self.rig.bytes(self.out_ref, d.outputs() * 2), 0xff);
        }
        const params = Tfq5MoeParams{
            .rows = @intCast(d.shape.rows),
            .top_k = @intCast(d.cfg.top_k),
            .n = @intCast(d.n_pad),
            .k = @intCast(d.k_pad),
            .orig_n = @intCast(d.shape.n),
            .orig_k = @intCast(d.shape.k),
            .add_res = @intFromBool(d.cfg.add_res),
            .eps = ref.ergo_eps,
        };
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        e.setBuffer(self.w_ref.buf, self.w_ref.off, 0);
        e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 1);
        e.setBuffer(self.susv_ref.buf, self.susv_ref.off, 2);
        e.setBuffer(self.lut_ref.buf, self.lut_ref.off, 3);
        e.setBuffer(self.rbr_ref.buf, self.rbr_ref.off, 4);
        e.setBuffer(self.rbw_ref.buf, self.rbw_ref.off, 5);
        e.setBuffer(self.desc_ref.buf, self.desc_ref.off, 6);
        e.setBuffer(self.act_ref.buf, self.act_ref.off, 7);
        e.setBuffer(self.inds_ref.buf, self.inds_ref.off, 8);
        e.setBuffer(self.wts_ref.buf, self.wts_ref.off, 9);
        e.setBuffer(self.nsc_ref.buf, self.nsc_ref.off, 10);
        e.setBuffer(self.yscr_ref.buf, self.yscr_ref.off, 11);
        e.setBuffer(self.out_ref.buf, self.out_ref.off, 12);
        e.setValue(params, 13);
        e.dispatchGroups(mtl.Size.of(1, d.shape.rows, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return self.data.?.outputs();
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const d = self.data.?;
        if (self.tie_buf) |tb| {
            self.a.free(tb);
            self.tie_buf = null;
        }
        const tb = try self.a.alloc(f64, d.outputs());
        errdefer self.a.free(tb);
        try d.reference(want, mag, tb);
        self.tie_buf = tb;
    }

    pub fn bounds(self: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        const d = self.data.?;
        if (d.fill == .stress) return;
        const tb = self.tie_buf orelse return;
        if (tb.len != allow.len) return error.InvalidErrorBound;
        for (allow, tb) |*a, t| a.* += t;
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.data.?.simulate(acc, order, out);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .device = device, .queue = queue };
        errdefer s.destroy();
        const Entry = struct { kind: Kind, mut: Mutation };
        const entries = [_]Entry{
            .{ .kind = .uniform, .mut = .none },
            .{ .kind = .uniform, .mut = .drop_slot_accum },
            .{ .kind = .uniform, .mut = .drop_cross_lane_rms },
            .{ .kind = .mixed, .mut = .none },
            .{ .kind = .mixed, .mut = .drop_add_res },
        };
        for (entries) |en| {
            const sp = specFor(en.kind, en.mut);
            if (only) |needle| if (std.mem.indexOf(u8, sp.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, en.kind, en.mut);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    /// Verify fused kernel equals split path bit-for-bit and repeats 5x cleanly across multi-slot/multi-row shapes.
    pub fn splitParityAndRepeat(self: *Suite, seed: u64) !void {
        var live_fused: ?mtl.Pipeline = null;
        for (self.probes.items) |p| {
            if (p.mut == .none) {
                live_fused = p.pipe;
                break;
            }
        }
        const pipe_fused = live_fused orelse return;
        const pipe_down = try rig_.pipeline(self.device, mlx_k.tfq5, "tfq5_moe_down_f32");
        defer pipe_down.deinit();
        const pipe_comb = try rig_.pipeline(self.device, mlx_k.ergo, "ergo_expert_rmsnorm_weighted_sum_f32");
        defer pipe_comb.deinit();

        const Case = struct { rows: usize, top_k: usize, n: usize, k: usize, mixed: bool };
        const cases = [_]Case{
            .{ .rows = 1, .top_k = 1, .n = 128, .k = 128, .mixed = false },
            .{ .rows = 2, .top_k = 2, .n = 192, .k = 192, .mixed = true },
            .{ .rows = 3, .top_k = 4, .n = 256, .k = 256, .mixed = false },
            .{ .rows = 4, .top_k = 8, .n = 320, .k = 256, .mixed = true },
            .{ .rows = 2, .top_k = 8, .n = 512, .k = 256, .mixed = true },
        };

        var rig = rig_.Rig{ .a = self.a, .device = self.device, .queue = self.queue };
        defer rig.deinit();
        var checked_bytes: usize = 0;

        for (cases, 0..) |cs, ci| {
            rig.reset();
            const cfg = ref.Config{
                .top_k = cs.top_k,
                .n_experts = @max(cs.top_k + 2, 6),
                .is_mixed = cs.mixed,
                .add_res = false,
                .rate_x2 = 6,
            };
            const d = try ref.Data.init(self.a, .{ .rows = cs.rows, .n = cs.n, .k = cs.k }, cfg, .random, seed ^ (@as(u64, ci) + 1) * 0x517cc1b7);
            defer d.deinit();

            const w_ref = try rig.input(std.mem.sliceAsBytes(d.words));
            const sc_ref = try rig.input(std.mem.sliceAsBytes(d.scales));
            const susv_ref = try rig.input(std.mem.sliceAsBytes(d.su_sv));
            const lut_ref = try rig.input(std.mem.sliceAsBytes(ref.lut_fp16));
            const rbr_ref = try rig.input(std.mem.sliceAsBytes(d.rb_rates));
            const rbw_ref = try rig.input(std.mem.sliceAsBytes(d.rb_woffs));
            const desc_ref = try rig.input(std.mem.sliceAsBytes(d.descs));
            const act_ref = try rig.input(std.mem.sliceAsBytes(d.act_in));
            const inds_ref = try rig.input(std.mem.sliceAsBytes(d.expert_inds));
            const wts_ref = try rig.input(std.mem.sliceAsBytes(d.expert_weights));
            const nsc_ref = try rig.input(std.mem.sliceAsBytes(d.norm_scales));
            const yf32_ref = try rig.scratch(cs.rows * cs.top_k * cs.n * 4);
            const yscr_ref = try rig.scratch(cs.rows * 2 * cs.n * 4);
            const split_ref = try rig.output(d.outputs() * 2);
            const fused_ref = try rig.output(d.outputs() * 2);

            const before = try self.a.dupe(u8, try rig.inputBytes());
            defer self.a.free(before);

            const moe_p = Tfq5MoeParams{
                .rows = @intCast(cs.rows),
                .top_k = @intCast(cs.top_k),
                .n = @intCast(d.n_pad),
                .k = @intCast(d.k_pad),
                .orig_n = @intCast(cs.n),
                .orig_k = @intCast(cs.k),
                .add_res = 0,
                .eps = ref.ergo_eps,
            };
            const comb_p = ErgoExpertCombineParams{
                .rows = @intCast(cs.rows),
                .hidden = @intCast(cs.n),
                .top_k = @intCast(cs.top_k),
                .eps = ref.ergo_eps,
            };

            const p1 = rig.begin();
            p1.e.setPipeline(pipe_down);
            p1.e.setBuffer(w_ref.buf, w_ref.off, 0);
            p1.e.setBuffer(sc_ref.buf, sc_ref.off, 1);
            p1.e.setBuffer(susv_ref.buf, susv_ref.off, 2);
            p1.e.setBuffer(lut_ref.buf, lut_ref.off, 3);
            p1.e.setBuffer(rbr_ref.buf, rbr_ref.off, 4);
            p1.e.setBuffer(rbw_ref.buf, rbw_ref.off, 5);
            p1.e.setBuffer(desc_ref.buf, desc_ref.off, 6);
            p1.e.setBuffer(act_ref.buf, act_ref.off, 7);
            p1.e.setBuffer(inds_ref.buf, inds_ref.off, 8);
            p1.e.setBuffer(yf32_ref.buf, yf32_ref.off, 9);
            p1.e.setValue(moe_p, 10);
            p1.e.dispatchGroups(mtl.Size.of(d.n_pad / 128, cs.top_k, cs.rows), mtl.Size.of(256, 1, 1));
            p1.e.barrier();
            p1.e.setPipeline(pipe_comb);
            p1.e.setBuffer(yf32_ref.buf, yf32_ref.off, 0);
            p1.e.setBuffer(inds_ref.buf, inds_ref.off, 1);
            p1.e.setBuffer(wts_ref.buf, wts_ref.off, 2);
            p1.e.setBuffer(nsc_ref.buf, nsc_ref.off, 3);
            p1.e.setBuffer(split_ref.buf, split_ref.off, 4);
            p1.e.setValue(comb_p, 5);
            p1.e.dispatchGroups(mtl.Size.of(1, cs.rows, 1), mtl.Size.of(256, 1, 1));
            try rig.finish(p1);

            const split_bytes = try self.a.dupe(u8, rig.bytes(split_ref, d.outputs() * 2));
            defer self.a.free(split_bytes);

            for (0..5) |rep| {
                @memset(rig.bytes(fused_ref, d.outputs() * 2), 0xff);
                const p2 = rig.begin();
                p2.e.setPipeline(pipe_fused);
                p2.e.setBuffer(w_ref.buf, w_ref.off, 0);
                p2.e.setBuffer(sc_ref.buf, sc_ref.off, 1);
                p2.e.setBuffer(susv_ref.buf, susv_ref.off, 2);
                p2.e.setBuffer(lut_ref.buf, lut_ref.off, 3);
                p2.e.setBuffer(rbr_ref.buf, rbr_ref.off, 4);
                p2.e.setBuffer(rbw_ref.buf, rbw_ref.off, 5);
                p2.e.setBuffer(desc_ref.buf, desc_ref.off, 6);
                p2.e.setBuffer(act_ref.buf, act_ref.off, 7);
                p2.e.setBuffer(inds_ref.buf, inds_ref.off, 8);
                p2.e.setBuffer(wts_ref.buf, wts_ref.off, 9);
                p2.e.setBuffer(nsc_ref.buf, nsc_ref.off, 10);
                p2.e.setBuffer(yscr_ref.buf, yscr_ref.off, 11);
                p2.e.setBuffer(fused_ref.buf, fused_ref.off, 12);
                p2.e.setValue(moe_p, 13);
                p2.e.dispatchGroups(mtl.Size.of(1, cs.rows, 1), mtl.Size.of(256, 1, 1));
                try rig.finish(p2);

                const fused_bytes = rig.bytes(fused_ref, d.outputs() * 2);
                if (!std.mem.eql(u8, split_bytes, fused_bytes)) {
                    const at = std.mem.indexOfDiff(u8, split_bytes, fused_bytes).?;
                    std.debug.print("FAIL split-parity tfq5_moe_down_rmsnorm_sum_bf16: case {d} rep {d} differs at byte {d}\n", .{ ci, rep, at });
                    return error.SplitParityFailed;
                }
            }
            if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.SplitParityMutatedInputs;
            if (!try rig.intact()) return error.SplitParityGuardBroken;
            checked_bytes += split_bytes.len;
        }
        std.debug.print("PASS split-parity tfq5_moe_down_rmsnorm_sum_bf16: 5x bit-equal to split path with intact guards across 5 multi-row/multi-slot shapes ({d} bytes)\n", .{checked_bytes});
    }

    pub fn destroy(self: *Suite) void {
        for (self.probes.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.probes.deinit(self.a);
        self.a.destroy(self);
    }
};
