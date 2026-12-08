//! Metal kernel contract probes for bf16_linear_{mm,verify_mvm} and dspark_ergo_linear.metal (mv1, mvm, mm32, mm64).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;

const AffineParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    bits: u32,
    gs: u32,
    sb_dtype: u32,
    add_res: u32,
};

const DsparkLinearParams = extern struct {
    rows: u32,
    N: u32,
    K: u32,
    ldx: u32,
    ldo: u32,
    add_res: u32,
};

pub const Kind = enum {
    verify_mvm,
    linear_mm,
    mv1,
    mvm,
    mm32,
    mm64,
};

pub const Mutation = enum {
    none,
    verify_dot,
    mm_dot,
    mv1_drop_hi,
    mvm_drop_hi,
    mm32_drop_k,
    mm64_drop_k,
};

fn depthOf(s: c.Shape) usize {
    return (s.k + 31) / 32 + 12;
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .verify_mvm => .{
            .name = if (mut == .none) "metal ergo dspark verify bf16_linear_verify_mvm" else "control: metal ergo dspark verify_mvm dot breaks mv1 order",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .replaces = "bf16_linear_mv1",
            .tiles = .{ .{ .size = 4, .step = 1, .min = 2 }, .{ .size = 4, .step = 1, .min = 4 }, .{ .size = 128, .step = 4, .min = 128 } },
            .served = &.{
                .{ .rows = 8, .n = 128, .k = 512 },
                .{ .rows = 2, .n = 128, .k = 512 },
                .{ .rows = 3, .n = 128, .k = 512 },
                .{ .rows = 4, .n = 128, .k = 512 },
                .{ .rows = 5, .n = 128, .k = 512 },
                .{ .rows = 6, .n = 128, .k = 512 },
                .{ .rows = 7, .n = 128, .k = 512 },
                .{ .rows = 9, .n = 130, .k = 514 },
                .{ .rows = 4, .n = 32, .k = 4096 },
            },
        },
        .linear_mm => .{
            .name = if (mut == .none) "metal ergo dspark verify bf16_linear_mm" else "control: metal ergo dspark linear_mm dot breaks mv1 order",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .replaces = "bf16_linear_mv1",
            .tiles = .{ .{ .size = 4, .step = 1, .min = 2 }, .{ .size = 4, .step = 1, .min = 4 }, .{ .size = 128, .step = 4, .min = 128 } },
            .served = &.{
                .{ .rows = 2, .n = 128, .k = 512 },
                .{ .rows = 4, .n = 128, .k = 512 },
                .{ .rows = 8, .n = 128, .k = 512 },
                .{ .rows = 9, .n = 130, .k = 514 },
                .{ .rows = 10, .n = 128, .k = 512 },
                .{ .rows = 17, .n = 128, .k = 512 },
                .{ .rows = 4, .n = 32, .k = 4096 },
            },
        },
        .mv1 => .{
            .name = if (mut == .none) "metal ergo dspark linear dspark_bf16_mv1" else "control: metal ergo dspark mv1 drops upper quad",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .tiles = .{ .{}, .{ .size = 16, .step = 1, .min = 4 }, .{ .size = 256, .step = 8, .min = 128 } },
            .served = &.{ .{ .rows = 1, .n = 256, .k = 512 }, .{ .rows = 1, .n = 64, .k = 4096 } },
        },
        .mvm => .{
            .name = if (mut == .none) "metal ergo dspark linear dspark_bf16_mvm" else "control: metal ergo dspark mvm drops upper quad",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .tiles = .{ .{ .size = 8, .step = 1, .min = 2 }, .{ .size = 8, .step = 1, .min = 2 }, .{ .size = 256, .step = 8, .min = 128 } },
            .served = &.{ .{ .rows = 8, .n = 256, .k = 512 }, .{ .rows = 12, .n = 256, .k = 512 }, .{ .rows = 4, .n = 32, .k = 4096 } },
        },
        .mm32 => .{
            .name = if (mut == .none) "metal ergo dspark linear dspark_bf16_mm32_bf16" else "control: metal ergo dspark mm32 skips last K tile",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .tiles = .{ .{ .size = 32, .step = 1, .min = 13 }, .{ .size = 32, .step = 4, .min = 16 }, .{ .size = 32, .step = 8, .min = 32 } },
            .served = &.{ .{ .rows = 32, .n = 256, .k = 512 }, .{ .rows = 48, .n = 256, .k = 512 }, .{ .rows = 32, .n = 32, .k = 4096 } },
        },
        .mm64 => .{
            .name = if (mut == .none) "metal ergo dspark linear dspark_bf16_mm64_bf16" else "control: metal ergo dspark mm64 skips last K tile",
            .accum = .f32,
            .depth = depthOf,
            .out = .bf16,
            .tiles = .{ .{ .size = 64, .step = 1, .min = 33 }, .{ .size = 32, .step = 4, .min = 16 }, .{ .size = 32, .step = 8, .min = 32 } },
            .served = &.{ .{ .rows = 64, .n = 256, .k = 512 }, .{ .rows = 96, .n = 256, .k = 512 }, .{ .rows = 64, .n = 32, .k = 4096 } },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, kind: Kind, mut: Mutation) ![]const u8 {
    const base = if (kind == .verify_mvm or kind == .linear_mm) mlx_k.affine_any else mlx_k.dspark_ergo_linear;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .verify_dot => .{
            .from = "acc[r] = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], fma(wv[3], xv[3], acc[r]))));",
            .to = "acc[r] += dot(wv, xv);",
        },
        .mm_dot => .{
            .from = "acc.x = fma(wv[0], v0[0], fma(wv[1], v0[1], fma(wv[2], v0[2], fma(wv[3], v0[3], acc.x))));",
            .to = "acc.x += dot(wv, v0);",
        },
        .mv1_drop_hi => .{
            .from = "a0 = fma(float4(as_type<vec<bfloat, 4>>(wv0.zw)), x_hi, a0);",
            .to = "a0 = a0;",
        },
        .mvm_drop_hi => .{
            .from = "a0[m] += dot(w0_lo, x_lo) + dot(w0_hi, x_hi);",
            .to = "a0[m] += dot(w0_lo, x_lo);",
        },
        .mm32_drop_k, .mm64_drop_k => .{
            .from = "for (uint k0 = 0u; k0 < p.K; k0 += BK) {",
            .to = "for (uint k0 = 0u; k0 + BK < p.K; k0 += BK) {",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

fn symbolFor(kind: Kind) []const u8 {
    return switch (kind) {
        .verify_mvm => "bf16_linear_verify_mvm",
        .linear_mm => "bf16_linear_mm",
        .mv1 => "dspark_bf16_mv1",
        .mvm => "dspark_bf16_mvm",
        .mm32 => "dspark_bf16_mm32_bf16",
        .mm64 => "dspark_bf16_mm64_bf16",
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    mut: Mutation,
    pipe: mtl.Pipeline,
    ref_pipe: ?mtl.Pipeline = null,
    v: g.VTable,
    dense: ?Dense = null,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x_ref: rig_.Ref = undefined,
    w_ref: rig_.Ref = undefined,
    y_ref: rig_.Ref = undefined,
    rep_buf: std.ArrayList(u8) = .empty,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, kind, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, symbolFor(kind));
        errdefer pipe.deinit();
        var ref_pipe: ?mtl.Pipeline = null;
        if (kind == .verify_mvm or kind == .linear_mm) {
            ref_pipe = try rig_.pipeline(device, mlx_k.affine_any, "bf16_linear_mv1");
        }
        var v = g.hooks(Probe);
        if (kind != .verify_mvm and kind != .linear_mm) v.replaced = null;
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .mut = mut,
            .pipe = pipe,
            .ref_pipe = ref_pipe,
            .v = v,
        };
    }

    pub fn deinit(self: *Probe) void {
        if (self.dense) |d| d.deinit();
        self.rep_buf.deinit(self.a);
        self.rig.deinit();
        if (self.ref_pipe) |rp| rp.deinit();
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
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        if (self.kind == .verify_mvm and (shape.rows < 2 or shape.rows > 9)) return false;
        if (self.kind == .linear_mm and shape.rows < 2) return false;
        if (self.dense) |d| d.deinit();
        self.dense = null;
        self.rig.reset();

        var d = try Dense.init(self.a, shape, 1);
        errdefer d.deinit();
        d.fillX(fill, seed, 2.0);
        const w_bf16 = try self.a.alloc(u16, shape.n * shape.k);
        defer self.a.free(w_bf16);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51A7);
        const rng = prng.random();
        if (fill == .stress) {
            for (0..shape.n) |j| for (0..shape.k) |i| {
                const half = shape.k / 2;
                const wv: f32 = @floatFromInt(1 + ((i % half) * 7 + j) % 6);
                const sv: f32 = if (i < half) wv else -wv;
                const b = c.toBf16(sv);
                w_bf16[j * shape.k + i] = b;
                d.w[j * shape.k + i] = c.fromBf16(b);
            };
        } else {
            for (0..shape.n * shape.k) |i| {
                const b = c.toBf16(rng.float(f32) * 2.0 - 1.0);
                w_bf16[i] = b;
                d.w[i] = c.fromBf16(b);
            }
            // Plant directed cancellation on rows 0..min(rows, 4), col 0 so FMA order vs dot diverges on every lane.
            if ((self.kind == .verify_mvm or self.kind == .linear_mm) and fill == .random and shape.k >= 4) {
                for (0..shape.k) |k| {
                    w_bf16[k] = c.toBf16(1.0);
                    d.w[k] = 1.0;
                }
                const n_cancel = @min(shape.rows, 4);
                for (0..n_cancel) |r| {
                    const xrow = d.x[r * shape.k ..][0..shape.k];
                    for (xrow) |*xv| xv.* = c.toBf16(0.0);
                    xrow[0] = c.toBf16(16_777_216.0);
                    xrow[1] = c.toBf16(1.0);
                    xrow[2] = c.toBf16(1.0);
                    xrow[3] = c.toBf16(-16_777_216.0);
                }
            }
        }

        self.x_ref = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.w_ref = try self.rig.input(std.mem.sliceAsBytes(w_bf16));
        self.y_ref = try self.rig.output(shape.rows * shape.n * 2);
        self.dense = d;
        self.shape = shape;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const p = self.rig.begin();
        const e = p.e;
        const rows: u32 = @intCast(self.shape.rows);
        const N: u32 = @intCast(self.shape.n);
        const K: u32 = @intCast(self.shape.k);
        e.setPipeline(self.pipe);
        switch (self.kind) {
            .verify_mvm => {
                const ap = AffineParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
                e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
                e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                e.setBuffer(self.y_ref.buf, self.y_ref.off, 2);
                e.setValue(ap, 3);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            },
            .linear_mm => {
                const ap = AffineParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
                e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
                e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                e.setBuffer(self.y_ref.buf, self.y_ref.off, 2);
                e.setValue(ap, 3);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, (rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            },
            .mv1 => {
                for (0..self.shape.rows) |r| {
                    const lp = DsparkLinearParams{ .rows = 1, .N = N, .K = K, .ldx = K, .ldo = N, .add_res = 0 };
                    e.setBuffer(self.x_ref.buf, self.x_ref.off + r * self.shape.k * 2, 0);
                    e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                    e.setBuffer(self.y_ref.buf, self.y_ref.off + r * self.shape.n * 2, 2);
                    e.setValue(lp, 3);
                    e.dispatchGroups(mtl.Size.of((N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
                }
            },
            .mvm => {
                const lp = DsparkLinearParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .add_res = 0 };
                e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
                e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                e.setBuffer(self.y_ref.buf, self.y_ref.off, 2);
                e.setValue(lp, 3);
                e.dispatchGroups(mtl.Size.of((N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            },
            .mm32 => {
                const lp = DsparkLinearParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .add_res = 0 };
                e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
                e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                e.setBuffer(self.y_ref.buf, self.y_ref.off, 2);
                e.setValue(lp, 3);
                e.dispatchGroups(mtl.Size.of((rows + 31) / 32, (N + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            },
            .mm64 => {
                const lp = DsparkLinearParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .add_res = 0 };
                e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
                e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
                e.setBuffer(self.y_ref.buf, self.y_ref.off, 2);
                e.setValue(lp, 3);
                e.dispatchGroups(mtl.Size.of((rows + 63) / 64, (N + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            },
        }
        try self.rig.finish(p);
    }

    pub fn replaced(self: *Probe) ![]const u8 {
        const rp = self.ref_pipe.?;
        const N: u32 = @intCast(self.shape.n);
        const K: u32 = @intCast(self.shape.k);
        const out_bytes = self.shape.rows * self.shape.n * 2;
        const tmp = try self.rig.device.buffer(out_bytes, mtl.ResourceOptions.shared);
        defer tmp.deinit();
        @memset(tmp.contents()[0..out_bytes], 0xff);

        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(rp);
        for (0..self.shape.rows) |r| {
            const ap = AffineParams{ .rows = 1, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
            e.setBuffer(self.x_ref.buf, self.x_ref.off + r * self.shape.k * 2, 0);
            e.setBuffer(self.w_ref.buf, self.w_ref.off, 1);
            e.setBuffer(tmp, r * self.shape.n * 2, 2);
            e.setValue(ap, 3);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        }
        try self.rig.finish(p);

        self.rep_buf.clearRetainingCapacity();
        try self.rep_buf.appendSlice(self.a, tmp.contents()[0..out_bytes]);
        return self.rep_buf.items;
    }

    pub fn count(self: *Probe) usize {
        return self.dense.?.outputs();
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        try self.dense.?.reference(want, mag);
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.dense.?.simulate(acc, order, out);
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .verify_mvm, .mut = .none },
        .{ .kind = .verify_mvm, .mut = .verify_dot },
        .{ .kind = .linear_mm, .mut = .none },
        .{ .kind = .linear_mm, .mut = .mm_dot },
        .{ .kind = .mv1, .mut = .none },
        .{ .kind = .mv1, .mut = .mv1_drop_hi },
        .{ .kind = .mvm, .mut = .none },
        .{ .kind = .mvm, .mut = .mvm_drop_hi },
        .{ .kind = .mm32, .mut = .none },
        .{ .kind = .mm32, .mut = .mm32_drop_k },
        .{ .kind = .mm64, .mut = .none },
        .{ .kind = .mm64, .mut = .mm64_drop_k },
    };
    for (entries) |en| {
        const s = specFor(en.kind, en.mut);
        if (only) |needle| if (std.mem.indexOf(u8, s.name, needle) == null) continue;
        const p = try a.create(Probe);
        errdefer a.destroy(p);
        p.* = try Probe.init(a, device, queue, en.kind, en.mut);
        errdefer p.deinit();
        try contract.register(a, list, kernels, p, p.kernel());
    }
}
