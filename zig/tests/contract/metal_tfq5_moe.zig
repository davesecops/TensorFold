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

pub const Kind = enum { uniform, mixed, act_in_clamp };

pub const Mutation = enum {
    none,
    drop_slot_accum,
    drop_cross_lane_rms,
    drop_add_res,
};

const moe_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 3, .n = 192, .k = 192 },
    .{ .rows = 4, .n = 320, .k = 256 },
    .{ .rows = 2, .n = 512, .k = 256 },
    .{ .rows = 1, .n = 8192, .k = 128 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

const moe_tiles = [3]c.Tile{
    .{ .size = 4, .step = 1, .min = 1 },
    .{ .size = 256, .step = 64, .min = 128 },
    .{ .size = 128, .step = 64, .min = 128 },
};

const Inputs = struct {
    w: rig_.Ref,
    sc: rig_.Ref,
    susv: rig_.Ref,
    lut: rig_.Ref,
    rbr: rig_.Ref,
    rbw: rig_.Ref,
    desc: rig_.Ref,
    act: rig_.Ref,
    inds: rig_.Ref,
    wts: rig_.Ref,
    nsc: rig_.Ref,

    fn upload(rig: *rig_.Rig, d: ref.Data) !Inputs {
        return .{
            .w = try rig.input(std.mem.sliceAsBytes(d.words)),
            .sc = try rig.input(std.mem.sliceAsBytes(d.scales)),
            .susv = try rig.input(std.mem.sliceAsBytes(d.su_sv)),
            .lut = try rig.input(std.mem.sliceAsBytes(ref.lut_fp16)),
            .rbr = try rig.input(std.mem.sliceAsBytes(d.rb_rates)),
            .rbw = try rig.input(std.mem.sliceAsBytes(d.rb_woffs)),
            .desc = try rig.input(std.mem.sliceAsBytes(d.descs)),
            .act = try rig.input(std.mem.sliceAsBytes(d.act_in)),
            .inds = try rig.input(std.mem.sliceAsBytes(d.expert_inds)),
            .wts = try rig.input(std.mem.sliceAsBytes(d.expert_weights)),
            .nsc = try rig.input(std.mem.sliceAsBytes(d.norm_scales)),
        };
    }

    fn bindCommon(self: Inputs, e: mtl.ComputeEncoder) void {
        e.setBuffer(self.w.buf, self.w.off, 0);
        e.setBuffer(self.sc.buf, self.sc.off, 1);
        e.setBuffer(self.susv.buf, self.susv.off, 2);
        e.setBuffer(self.lut.buf, self.lut.off, 3);
        e.setBuffer(self.rbr.buf, self.rbr.off, 4);
        e.setBuffer(self.rbw.buf, self.rbw.off, 5);
        e.setBuffer(self.desc.buf, self.desc.off, 6);
        e.setBuffer(self.act.buf, self.act.off, 7);
        e.setBuffer(self.inds.buf, self.inds.off, 8);
    }

    fn dispatchFused(self: Inputs, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, yscr: rig_.Ref, out: rig_.Ref, params: Tfq5MoeParams) void {
        e.setPipeline(pipe);
        self.bindCommon(e);
        e.setBuffer(self.wts.buf, self.wts.off, 9);
        e.setBuffer(self.nsc.buf, self.nsc.off, 10);
        e.setBuffer(yscr.buf, yscr.off, 11);
        e.setBuffer(out.buf, out.off, 12);
        e.setValue(params, 13);
        e.dispatchGroups(mtl.Size.of(1, params.rows, 1), mtl.Size.of(256, 1, 1));
    }
};

const act_clamp_served = [_]c.Shape{
    .{ .rows = 2, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 256, .k = 4096 },
};

fn cfgFor(kind: Kind) ref.Config {
    return switch (kind) {
        .uniform => .{ .top_k = 4, .n_experts = 8, .is_mixed = false, .add_res = false, .rate_x2 = 6 },
        .mixed => .{ .top_k = 8, .n_experts = 12, .is_mixed = true, .add_res = true, .rate_x2 = 0 },
        .act_in_clamp => .{ .top_k = 2, .n_experts = 4, .is_mixed = false, .add_res = false, .rate_x2 = 6, .plant_act_nan = true },
    };
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    const name: []const u8 = switch (kind) {
        .uniform => switch (mut) {
            .none => "metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16",
            .drop_slot_accum => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops slot accumulation",
            .drop_cross_lane_rms => "control: metal mlx_tf tfq5 uniform tfq5_moe_down_rmsnorm_sum_bf16 drops cross-lane rms",
            else => unreachable,
        },
        .mixed => switch (mut) {
            .none => "metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16",
            .drop_add_res => "control: metal mlx_tf tfq5 mixed tfq5_moe_down_rmsnorm_sum_bf16 drops add_res",
            else => unreachable,
        },
        .act_in_clamp => "metal mlx_tf tfq5 act_in clamp tfq5_moe_down_rmsnorm_sum_bf16",
    };
    return .{
        .name = name,
        .accum = .f32,
        .depth = ref.depth,
        .ops = 24,
        .mids = 1,
        .out = .bf16,
        .in_place = (kind == .mixed),
        .tiles = moe_tiles,
        .served = if (kind == .act_in_clamp) &act_clamp_served else &moe_served,
        .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        .known = if (kind == .act_in_clamp) .{
            .gate = .nonfinite,
            .finding = "tfq5_rowblk_dot_fused clamp(vx, -65504, 65504) drops NaN in ACT_IN to a finite half",
        } else null,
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
    ins: Inputs = undefined,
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

        self.ins = try Inputs.upload(&self.rig, d);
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
        self.ins.dispatchFused(p.e, self.pipe, self.yscr_ref, self.out_ref, params);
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
            .{ .kind = .act_in_clamp, .mut = .none },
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
            .{ .rows = 1, .top_k = 8, .n = 8192, .k = 128, .mixed = true },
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

            const ins = try Inputs.upload(&rig, d);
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
            ins.bindCommon(p1.e);
            p1.e.setBuffer(yf32_ref.buf, yf32_ref.off, 9);
            p1.e.setValue(moe_p, 10);
            p1.e.dispatchGroups(mtl.Size.of(d.n_pad / 128, cs.top_k, cs.rows), mtl.Size.of(256, 1, 1));
            p1.e.barrier();
            p1.e.setPipeline(pipe_comb);
            p1.e.setBuffer(yf32_ref.buf, yf32_ref.off, 0);
            p1.e.setBuffer(ins.inds.buf, ins.inds.off, 1);
            p1.e.setBuffer(ins.wts.buf, ins.wts.off, 2);
            p1.e.setBuffer(ins.nsc.buf, ins.nsc.off, 3);
            p1.e.setBuffer(split_ref.buf, split_ref.off, 4);
            p1.e.setValue(comb_p, 5);
            p1.e.dispatchGroups(mtl.Size.of(1, cs.rows, 1), mtl.Size.of(256, 1, 1));
            try rig.finish(p1);

            const split_bytes = try self.a.dupe(u8, rig.bytes(split_ref, d.outputs() * 2));
            defer self.a.free(split_bytes);

            for (0..5) |rep| {
                @memset(rig.bytes(fused_ref, d.outputs() * 2), 0xff);
                const p2 = rig.begin();
                ins.dispatchFused(p2.e, pipe_fused, yscr_ref, fused_ref, moe_p);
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
