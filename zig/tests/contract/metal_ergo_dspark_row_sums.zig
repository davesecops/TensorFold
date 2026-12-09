//! Metal kernel contract probe for dspark_row_sums_bf16 in dspark_ergo_linear.metal.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const RowSumsParams = extern struct {
    rows: u32,
    width: u32,
    sums_stride: u32,
};

pub const Mutation = enum {
    none,
    drop_hi_half,
};

fn depthOf(_: c.Shape) usize {
    return 64;
}

fn specFor(mut: Mutation) c.Spec {
    return .{
        .name = if (mut == .none)
            "metal ergo dspark linear dspark_row_sums_bf16"
        else
            "control: metal ergo dspark row_sums drops upper half",
        .accum = .f32,
        .depth = depthOf,
        .out = .f32,
        .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{}, .{ .size = 64, .step = 64, .min = 64 } },
        .served = &.{
            .{ .rows = 1, .n = 1, .k = 512 },
            .{ .rows = 8, .n = 1, .k = 1024 },
            .{ .rows = 24, .n = 1, .k = 4096 },
            .{ .rows = 32, .n = 1, .k = 64 },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.dspark_ergo_linear;
    if (mut == .none) return base;
    const from = "const float s = simd_sum(float(xr[lane]) + float(xr[lane + 32u]));";
    const to = "const float s = simd_sum(float(xr[lane]));";
    if (std.mem.indexOf(u8, base, from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, from, to);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    mut: Mutation,
    pipe: mtl.Pipeline,
    v: g.VTable,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    h_x: ?[]u16 = null,
    x_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, "dspark_row_sums_bf16");
        errdefer pipe.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .mut = mut,
            .pipe = pipe,
            .v = g.hooks(Probe),
        };
    }

    pub fn deinit(self: *Probe) void {
        if (self.h_x) |b| self.a.free(b);
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .spec = specFor(self.mut),
            .ctx = self,
            .vt = &self.v,
            .control = if (self.mut == .none) null else .shapes,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or (shape.k % 64) != 0) return false;
        if (self.h_x) |b| self.a.free(b);
        self.h_x = null;
        self.rig.reset();

        const total = shape.rows * shape.k;
        const x = try self.a.alloc(u16, total);
        self.h_x = x;

        var prng = std.Random.DefaultPrng.init(seed ^ 0x4B51);
        const rng = prng.random();
        const groups = shape.k / 64;
        if (fill == .stress) {
            for (0..shape.rows) |r| {
                for (0..groups) |grp| {
                    const base = r * shape.k + grp * 64;
                    for (0..32) |j| {
                        x[base + 2 * j] = c.toBf16(1024.0);
                        x[base + 2 * j + 1] = c.toBf16(0.25);
                    }
                }
            }
        } else {
            for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            if (fill == .nonfinite) {
                const nf = [_]u16{
                    c.toBf16(std.math.nan(f32)),
                    c.toBf16(std.math.inf(f32)),
                    c.toBf16(-std.math.inf(f32)),
                };
                if (groups >= 4) {
                    x[0 * 64 + 3] = nf[0];
                    x[1 * 64 + 17] = nf[1];
                    x[2 * 64 + 41] = nf[2];
                    x[3 * 64 + 5] = nf[1];
                    x[3 * 64 + 37] = nf[2];
                } else if (shape.rows >= 4) {
                    x[0 * shape.k + 3] = nf[0];
                    x[1 * shape.k + 17] = nf[1];
                    x[2 * shape.k + 41] = nf[2];
                    x[3 * shape.k + 5] = nf[1];
                    x[3 * shape.k + 37] = nf[2];
                } else {
                    x[0] = nf[0];
                }
            }
        }

        self.x_ref = try self.rig.input(std.mem.sliceAsBytes(x));
        self.out_ref = try self.rig.output(groups * shape.rows * 4);
        self.shape = shape;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const p = self.rig.begin();
        const e = p.e;
        const rows: u32 = @intCast(self.shape.rows);
        const width: u32 = @intCast(self.shape.k);
        const groups: u32 = width / 64;
        e.setPipeline(self.pipe);
        e.setBuffer(self.x_ref.buf, self.x_ref.off, 0);
        e.setBuffer(self.out_ref.buf, self.out_ref.off, 1);
        e.setValue(RowSumsParams{ .rows = rows, .width = width, .sums_stride = rows }, 2);
        e.dispatchGroups(mtl.Size.of(groups, rows, 1), mtl.Size.of(32, 1, 1));
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return (self.shape.k / 64) * self.shape.rows;
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const x = self.h_x.?;
        const groups = self.shape.k / 64;
        for (0..groups) |grp| {
            for (0..self.shape.rows) |r| {
                var sum: f64 = 0.0;
                var m: f64 = 0.0;
                const base = r * self.shape.k + grp * 64;
                for (0..64) |i| {
                    const v = c.fromBf16(x[base + i]);
                    sum += v;
                    m += @abs(v);
                }
                const out_idx = grp * self.shape.rows + r;
                want[out_idx] = sum;
                mag[out_idx] = m;
            }
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const x = self.h_x.?;
        const groups = self.shape.k / 64;
        var terms: [64]f64 = undefined;
        for (0..groups) |grp| {
            for (0..self.shape.rows) |r| {
                const base = r * self.shape.k + grp * 64;
                for (0..64) |i| terms[i] = c.fromBf16(x[base + i]);
                out[grp * self.shape.rows + r] = contract.rows.sumIn(acc, order, &terms);
            }
        }
    }
};

pub fn collect(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    list: *std.ArrayList(*Probe),
    kernels: *std.ArrayList(g.Kernel),
    only: ?[]const u8,
) !void {
    for ([_]Mutation{ .none, .drop_hi_half }) |mut| {
        const s = specFor(mut);
        if (only) |needle| if (std.mem.indexOf(u8, s.name, needle) == null) continue;
        const p = try a.create(Probe);
        errdefer a.destroy(p);
        p.* = try Probe.init(a, device, queue, mut);
        errdefer p.deinit();
        try contract.register(a, list, kernels, p, p.kernel());
    }
}
