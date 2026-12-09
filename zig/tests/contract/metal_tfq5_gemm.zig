//! Metal kernel contract probes and planted controls for mlx_tf `tfq5_gemm_bf16`.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");
const ref = @import("metal_tfq5_gemm_ref.zig");

const c = contract.spec;
const g = contract.gates;

const Tfq5Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32,
    add_res: u32,
    ksplit: u32,
    row_off: u32,
    k_off: u32,
    pad0: u32 = 0,
};

pub const Kind = enum { mixed, uniform };

pub const Mutation = enum {
    none,
    skip_last_k_block,
    drop_second_drain_pass,
};

const mixed_served = [_]c.Shape{
    .{ .rows = 3, .n = 256, .k = 256 },
    .{ .rows = 7, .n = 256, .k = 256 },
    .{ .rows = 8, .n = 256, .k = 256 },
    .{ .rows = 9, .n = 256, .k = 256 },
    .{ .rows = 32, .n = 256, .k = 256 },
    .{ .rows = 33, .n = 256, .k = 256 },
    .{ .rows = 63, .n = 256, .k = 256 },
    .{ .rows = 64, .n = 256, .k = 256 },
    .{ .rows = 65, .n = 256, .k = 256 },
    .{ .rows = 9, .n = 384, .k = 512 },
    .{ .rows = 3, .n = 1024, .k = 128 },
    .{ .rows = 3, .n = 256, .k = 4096 },
};

const uniform_served = [_]c.Shape{
    .{ .rows = 64, .n = 256, .k = 256 },
    .{ .rows = 3, .n = 256, .k = 256 },
    .{ .rows = 7, .n = 256, .k = 256 },
    .{ .rows = 8, .n = 256, .k = 256 },
    .{ .rows = 9, .n = 256, .k = 256 },
    .{ .rows = 32, .n = 256, .k = 256 },
    .{ .rows = 33, .n = 256, .k = 256 },
    .{ .rows = 63, .n = 256, .k = 256 },
    .{ .rows = 65, .n = 256, .k = 256 },
    .{ .rows = 9, .n = 256, .k = 512 },
    .{ .rows = 3, .n = 256, .k = 4096 },
};

const gemm_tiles = [3]c.Tile{
    .{ .size = 64, .step = 1, .min = 2 },
    .{ .size = 128, .step = 128, .min = 128 },
    .{ .size = 128, .step = 128, .min = 128 },
};

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .mixed => .{
            .name = switch (mut) {
                .none => "metal mlx_tf tfq5 mixed tfq5_gemm_bf16",
                .skip_last_k_block => "control: metal mlx_tf tfq5 mixed tfq5_gemm_bf16 skips last k block",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.depth,
            .ops = 16,
            .out = .bf16,
            .tiles = gemm_tiles,
            .served = &mixed_served,
            .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        },
        .uniform => .{
            .name = switch (mut) {
                .none => "metal mlx_tf tfq5 uniform tfq5_gemm_bf16",
                .drop_second_drain_pass => "control: metal mlx_tf tfq5 uniform tfq5_gemm_bf16 drops second drain pass",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.depth,
            .ops = 16,
            .out = .bf16,
            .tiles = gemm_tiles,
            .served = &uniform_served,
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
        .skip_last_k_block => .{
            .from = "for (uint bc = 0u; bc < n_bc; ++bc) {\n        uint c0 = bc * 128u;",
            .to = "for (uint bc = 0u; bc + 1u < n_bc; ++bc) {\n        uint c0 = bc * 128u;",
        },
        .drop_second_drain_pass => .{
            .from = "for (uint pass = 0u; pass < 2u; ++pass) {",
            .to = "for (uint pass = 0u; pass < 1u; ++pass) {",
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
    su_ref: rig_.Ref = undefined,
    sv_ref: rig_.Ref = undefined,
    lut_ref: rig_.Ref = undefined,
    rbr_ref: rig_.Ref = undefined,
    rbw_ref: rig_.Ref = undefined,
    x_ref: rig_.Ref = undefined,
    y_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, "tfq5_gemm_bf16");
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
        if (shape.rows == 0 or shape.n < 128 or shape.n % 128 != 0 or shape.k < 128 or shape.k % 128 != 0) return false;
        if (fill == .stress and shape.k < 512) return false;
        self.drop();
        const is_mixed = (self.kind == .mixed);
        const rate_x2: u32 = if (is_mixed) 0 else 6;
        const d = try ref.Data.init(self.a, shape, is_mixed, rate_x2, fill, seed);
        errdefer d.deinit();
        errdefer self.rig.reset();

        self.w_ref = try self.rig.input(std.mem.sliceAsBytes(d.words));
        self.sc_ref = try self.rig.input(std.mem.sliceAsBytes(d.scales));
        self.su_ref = try self.rig.input(std.mem.sliceAsBytes(d.su));
        self.sv_ref = try self.rig.input(std.mem.sliceAsBytes(d.sv));
        self.lut_ref = try self.rig.input(std.mem.sliceAsBytes(ref.lut_fp16));
        self.rbr_ref = try self.rig.input(std.mem.sliceAsBytes(d.rb_rates));
        self.rbw_ref = try self.rig.input(std.mem.sliceAsBytes(d.rb_woffs));
        self.x_ref = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.y_ref = try self.rig.output(d.outputs() * 2);
        self.data = d;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const d = self.data.?;
        const rows: u32 = @intCast(d.shape.rows);
        const n: u32 = @intCast(d.shape.n);
        const k: u32 = @intCast(d.shape.k);
        const params = Tfq5Params{
            .rows = rows,
            .n = n,
            .k = k,
            .orig_n = n,
            .orig_k = k,
            .ldx = k,
            .ldo = n,
            .rate_x2 = d.rate_x2,
            .has_su = 1,
            .has_sv = 1,
            .is_mixed = @intFromBool(d.is_mixed),
            .add_res = 0,
            .ksplit = 1,
            .row_off = 0,
            .k_off = 0,
        };
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        e.setBuffer(self.w_ref.buf, self.w_ref.off, 0);
        e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 1);
        e.setBuffer(self.su_ref.buf, self.su_ref.off, 2);
        e.setBuffer(self.sv_ref.buf, self.sv_ref.off, 3);
        e.setBuffer(self.lut_ref.buf, self.lut_ref.off, 4);
        e.setBuffer(self.rbr_ref.buf, self.rbr_ref.off, 5);
        e.setBuffer(self.rbw_ref.buf, self.rbw_ref.off, 6);
        e.setBuffer(self.x_ref.buf, self.x_ref.off, 7);
        e.setBuffer(self.y_ref.buf, self.y_ref.off, 8);
        e.setValue(params, 9);
        e.dispatchGroups(mtl.Size.of(d.shape.n / 128, (d.shape.rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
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
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { kind: Kind, mut: Mutation };
        const entries = [_]Entry{
            .{ .kind = .mixed, .mut = .none },
            .{ .kind = .mixed, .mut = .skip_last_k_block },
            .{ .kind = .uniform, .mut = .none },
            .{ .kind = .uniform, .mut = .drop_second_drain_pass },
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

    /// Separate BF16 byte-identity, guard, and input-immutability check across multi-tile row counts.
    pub fn repeatTiles(self: *Suite, seed: u64) !void {
        const tile_rows = [_]usize{ 3, 7, 8, 9, 63, 64, 65 };
        for (self.probes.items) |p| {
            if (p.mut != .none) continue;
            defer p.drop();
            const name = specFor(p.kind, p.mut).name;
            var checked_bytes: usize = 0;
            for (tile_rows, 0..) |r, ri| {
                const shape = c.Shape{ .rows = r, .n = 256, .k = 256 };
                if (!try p.prepare(shape, .random, seed ^ (@as(u64, ri) + 1) * 0x9e37)) {
                    std.debug.print("FAIL repeat-tiles {s}: refused {d}x256x256\n", .{ name, r });
                    return error.RepeatTilesFailed;
                }
                const before = try self.a.dupe(u8, try p.rig.inputBytes());
                defer self.a.free(before);
                try p.run();
                const first = try self.a.dupe(u8, try p.rig.outputBytes());
                defer self.a.free(first);
                checked_bytes += first.len;
                for (1..5) |rep| {
                    try p.run();
                    const got = try p.rig.outputBytes();
                    if (!std.mem.eql(u8, first, got)) {
                        const at = std.mem.indexOfDiff(u8, first, got).?;
                        std.debug.print("FAIL repeat-tiles {s}: rows={d} rep={d} differs at byte {d}\n", .{ name, r, rep, at });
                        return error.RepeatTilesFailed;
                    }
                }
                if (!std.mem.eql(u8, before, try p.rig.inputBytes())) {
                    std.debug.print("FAIL repeat-tiles {s}: rows={d} changed its inputs\n", .{ name, r });
                    return error.RepeatTilesFailed;
                }
                if (!try p.rig.intact()) {
                    std.debug.print("FAIL repeat-tiles {s}: rows={d} wrote outside its outputs\n", .{ name, r });
                    return error.RepeatTilesFailed;
                }
            }
            std.debug.print("PASS repeat-tiles {s}: 5x byte-identical BF16, inputs and guards intact across rows {{3,7,8,9,63,64,65}} ({d} bytes)\n", .{ name, checked_bytes });
        }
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
