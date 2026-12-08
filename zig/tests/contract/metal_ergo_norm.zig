//! Metal kernel contract probes for ergo_embed_norm_f32_bf16 and ergo_residual_norm_f32_bf16 in ergo.metal.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");
const ref = @import("metal_ergo_norm_ref.zig");

const c = contract.spec;
const g = contract.gates;

const EmbedNormParams = extern struct { rows: u32, hidden: u32, embed_dtype: u32, eps: f32 };
const ResidualNormParams = extern struct {
    rows: u32,
    hidden: u32,
    has_shared: u32,
    has_next_norm: u32,
    eps: f32,
    pad0: u32 = 0,
};

pub const Kind = enum { embed_norm, residual_norm };

pub const Mutation = enum {
    none,
    embed_drop_sg,
    embed_scale_res,
    res_drop_sg,
    res_corrupt_next,
    res_corrupt_shared,
};

const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .embed_norm => .{
            .name = switch (mut) {
                .none => "metal ergo dspark norm ergo_embed_norm_f32_bf16",
                .embed_drop_sg => "control: metal ergo dspark norm ergo_embed_norm_f32_bf16 drops cross-simd sum",
                .embed_scale_res => "control: metal ergo dspark norm ergo_embed_norm_f32_bf16 scales residual_out",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.normDepth,
            .ops = 8,
            .mids = 1,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 256 } },
            .served = &.{
                .{ .rows = 8, .n = 3, .k = 1024 },
                .{ .rows = 1, .n = 3, .k = 256 },
                .{ .rows = 8, .n = 2, .k = 1024 },
                .{ .rows = 8, .n = 1, .k = 1024 },
                .{ .rows = 8, .n = 3, .k = 8192 },
            },
            .sums = .{ .f16 = 100, .bf16 = 0, .why = rms_why },
        },
        .residual_norm => .{
            .name = switch (mut) {
                .none => "metal ergo dspark norm ergo_residual_norm_f32_bf16",
                .res_drop_sg => "control: metal ergo dspark norm ergo_residual_norm_f32_bf16 drops cross-simd sum",
                .res_corrupt_next => "control: metal ergo dspark norm ergo_residual_norm_f32_bf16 corrupts next_norm",
                .res_corrupt_shared => "control: metal ergo dspark norm ergo_residual_norm_f32_bf16 drops shared norm",
                else => unreachable,
            },
            .accum = .f32,
            .depth = ref.normDepth,
            .ops = 24,
            .mids = 0,
            .out = .f32,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 256 } },
            .served = &.{
                .{ .rows = 8, .n = 4, .k = 1024 },
                .{ .rows = 1, .n = 4, .k = 256 },
                .{ .rows = 8, .n = 3, .k = 1024 },
                .{ .rows = 8, .n = 2, .k = 1024 },
                .{ .rows = 8, .n = 1, .k = 1024 },
                .{ .rows = 8, .n = 4, .k = 8192 },
            },
            .sums = .{ .f16 = 100, .bf16 = 100, .exact = true },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.ergo;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .embed_drop_sg, .res_drop_sg => .{
            .from = "float v = (lane < 8u) ? sg_buf[lane] : 0.0f;",
            .to = "float v = (lane < 1u) ? sg_buf[lane] : 0.0f;",
        },
        .embed_scale_res => .{
            .from = "float v = ergo_load_embed(embed_w, tok_base + c, p.embed_dtype);",
            .to = "float v = ergo_load_embed(embed_w, tok_base + c, p.embed_dtype) * 2.0f;",
        },
        .res_corrupt_next => .{
            .from = "float tot_r = ergo_tg_sum_256(sq_r, sg_buf, sg, lane);",
            .to = "float tot_r = ergo_tg_sum_256(sq_r, sg_buf, sg, lane) * 4.0f;",
        },
        .res_corrupt_shared => .{
            .from = "float tot_s = ergo_tg_sum_256(sq_s, sg_buf, sg, lane);",
            .to = "float tot_s = 1.0f;",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

fn symbolFor(kind: Kind) []const u8 {
    return switch (kind) {
        .embed_norm => "ergo_embed_norm_f32_bf16",
        .residual_norm => "ergo_residual_norm_f32_bf16",
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kind: Kind,
    mut: Mutation,
    pipe: mtl.Pipeline,
    v: g.VTable,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    embed_dtype: u32 = 2,
    has_shared: bool = true,
    has_next_norm: bool = true,
    h_x: ?[]f64 = null,
    h_br: ?[]u16 = null,
    h_sh: ?[]u16 = null,
    h_sh_sc: ?[]f32 = null,
    h_post_w: ?[]f32 = null,
    h_res_sc: ?[]f32 = null,
    h_next_w: ?[]f32 = null,
    h_res_init: ?[]f32 = null,
    in0: rig_.Ref = undefined,
    in1: rig_.Ref = undefined,
    in2: rig_.Ref = undefined,
    in3: rig_.Ref = undefined,
    in4: rig_.Ref = undefined,
    in5: rig_.Ref = undefined,
    out0: rig_.Ref = undefined,
    out1: rig_.Ref = undefined,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, symbolFor(kind));
        errdefer pipe.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .mut = mut, .pipe = pipe, .v = g.hooks(Probe) };
    }

    fn drop(self: *Probe) void {
        if (self.h_x) |b| self.a.free(b);
        if (self.h_br) |b| self.a.free(b);
        if (self.h_sh) |b| self.a.free(b);
        if (self.h_sh_sc) |b| self.a.free(b);
        if (self.h_post_w) |b| self.a.free(b);
        if (self.h_res_sc) |b| self.a.free(b);
        if (self.h_next_w) |b| self.a.free(b);
        if (self.h_res_init) |b| self.a.free(b);
        self.h_x = null;
        self.h_br = null;
        self.h_sh = null;
        self.h_sh_sc = null;
        self.h_post_w = null;
        self.h_res_sc = null;
        self.h_next_w = null;
        self.h_res_init = null;
    }

    pub fn deinit(self: *Probe) void {
        self.drop();
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{ .spec = specFor(self.kind, self.mut), .ctx = self, .vt = &self.v, .control = if (self.mut == .none) null else .shapes };
    }

    fn residualInputs(self: *const Probe) ref.ResidualInputs {
        return .{
            .shape = self.shape,
            .has_shared = self.has_shared,
            .br = self.h_br.?,
            .sh = self.h_sh.?,
            .sh_sc = self.h_sh_sc.?,
            .post_w = self.h_post_w.?,
            .res_sc = self.h_res_sc.?,
            .next_w = self.h_next_w.?,
            .res_init = self.h_res_init.?,
        };
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k < 256) return false;
        self.drop();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const total = shape.rows * shape.k;

        switch (self.kind) {
            .embed_norm => {
                if (shape.n < 1 or shape.n > 3) return false;
                self.embed_dtype = @intCast(shape.n - 1);
                const vocab = shape.rows + 8;
                const toks = try self.a.alloc(u32, shape.rows);
                defer self.a.free(toks);
                for (toks, 0..) |*t, r| t.* = @intCast((r * 3 + 1) % vocab);

                const norm_w = try self.a.alloc(f32, shape.k);
                self.h_post_w = norm_w;
                for (norm_w) |*w| w.* = 0.5 + rng.float(f32);

                const x_f64 = try self.a.alloc(f64, total);
                self.h_x = x_f64;

                const emb_f32 = try self.a.alloc(f32, vocab * shape.k);
                defer self.a.free(emb_f32);
                for (emb_f32, 0..) |*v, i| {
                    v.* = if (fill == .stress)
                        @as(f32, @floatFromInt(rng.uintLessThan(u32, 65))) - 32.0
                    else
                        (rng.float(f32) * 2.0 - 1.0) * (if (i % 64 == 7) @as(f32, 20.0) else 1.0);
                }
                if (fill == .nonfinite) {
                    const at = [_][2]usize{ .{ 0, shape.k / 3 }, .{ 1, shape.k / 2 }, .{ 2, shape.k - 1 }, .{ 3, 0 }, .{ 3, shape.k - 1 } };
                    const vals = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
                    for (at, vals) |p, v| if (p[0] < shape.rows) {
                        emb_f32[toks[p[0]] * shape.k + p[1]] = v;
                    };
                }

                if (self.embed_dtype == 2) {
                    for (0..shape.rows) |r| for (0..shape.k) |col| {
                        x_f64[r * shape.k + col] = emb_f32[toks[r] * shape.k + col];
                    };
                    self.in1 = try self.rig.input(std.mem.sliceAsBytes(emb_f32));
                } else if (self.embed_dtype == 1) {
                    const emb_f16 = try self.a.alloc(f16, vocab * shape.k);
                    defer self.a.free(emb_f16);
                    for (emb_f16, emb_f32) |*dst, v| dst.* = @floatCast(v);
                    for (0..shape.rows) |r| for (0..shape.k) |col| {
                        x_f64[r * shape.k + col] = @as(f32, @floatCast(emb_f16[toks[r] * shape.k + col]));
                    };
                    self.in1 = try self.rig.input(std.mem.sliceAsBytes(emb_f16));
                } else {
                    const emb_bf16 = try self.a.alloc(u16, vocab * shape.k);
                    defer self.a.free(emb_bf16);
                    for (emb_bf16, emb_f32) |*dst, v| dst.* = c.toBf16(v);
                    for (0..shape.rows) |r| for (0..shape.k) |col| {
                        x_f64[r * shape.k + col] = c.fromBf16(emb_bf16[toks[r] * shape.k + col]);
                    };
                    self.in1 = try self.rig.input(std.mem.sliceAsBytes(emb_bf16));
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(toks));
                self.in2 = try self.rig.input(std.mem.sliceAsBytes(norm_w));
                self.out0 = try self.rig.output(total * 2);
                self.out1 = try self.rig.output(total * 4);
            },
            .residual_norm => {
                if (shape.n < 1 or shape.n > 4) return false;
                const mode = shape.n - 1;
                self.has_shared = (mode & 1) != 0;
                self.has_next_norm = (mode & 2) != 0;

                const br = try self.a.alloc(u16, total);
                self.h_br = br;
                const sh = try self.a.alloc(u16, total);
                self.h_sh = sh;
                const sh_sc = try self.a.alloc(f32, shape.k);
                self.h_sh_sc = sh_sc;
                const post_w = try self.a.alloc(f32, shape.k);
                self.h_post_w = post_w;
                const res_sc = try self.a.alloc(f32, shape.k);
                self.h_res_sc = res_sc;
                const next_w = try self.a.alloc(f32, shape.k);
                self.h_next_w = next_w;
                const res_init = try self.a.alloc(f32, total);
                self.h_res_init = res_init;

                if (fill == .stress) {
                    @memset(sh_sc, 4.0);
                    @memset(post_w, 1.0);
                    @memset(res_sc, 0.0);
                    @memset(next_w, 1.0);
                    @memset(res_init, 0.0);
                    for (0..total) |idx| {
                        br[idx] = c.toBf16(@as(f32, @floatFromInt(rng.uintLessThan(u32, 57))) - 28.0);
                        sh[idx] = c.toBf16(if (idx % 2 == 0) @as(f32, 4.0) else -4.0);
                    }
                } else {
                    for (0..shape.k) |col| {
                        sh_sc[col] = 0.5 + rng.float(f32);
                        post_w[col] = 0.5 + rng.float(f32);
                        res_sc[col] = if (col % 16 == 0) -10.0 else if (col % 16 == 1) 20.0 else rng.float(f32) * 6.0 - 2.0;
                        next_w[col] = 0.5 + rng.float(f32);
                    }
                    for (0..total) |idx| {
                        br[idx] = c.toBf16((rng.float(f32) * 2.0 - 1.0) * (if (idx % 64 == 7) @as(f32, 8.0) else 1.0));
                        sh[idx] = c.toBf16(rng.float(f32) * 2.0 - 1.0);
                        res_init[idx] = rng.float(f32) * 2.0 - 1.0;
                    }
                    if (fill == .nonfinite) {
                        const at = [_][2]usize{ .{ 0, shape.k / 3 }, .{ 1, shape.k / 2 }, .{ 2, shape.k - 1 }, .{ 3, 0 }, .{ 3, shape.k - 1 } };
                        const vals = [_]u16{ c.toBf16(std.math.nan(f32)), c.toBf16(std.math.inf(f32)), c.toBf16(-std.math.inf(f32)), c.toBf16(std.math.inf(f32)), c.toBf16(-std.math.inf(f32)) };
                        for (at, vals) |p, v| if (p[0] < shape.rows) {
                            br[p[0] * shape.k + p[1]] = v;
                        };
                    }
                }

                self.in0 = try self.rig.input(std.mem.sliceAsBytes(br));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(sh));
                self.in2 = try self.rig.input(std.mem.sliceAsBytes(sh_sc));
                self.in3 = try self.rig.input(std.mem.sliceAsBytes(post_w));
                self.in4 = try self.rig.input(std.mem.sliceAsBytes(res_sc));
                self.in5 = try self.rig.input(std.mem.sliceAsBytes(next_w));
                self.out0 = try self.rig.output(total * 4);
                self.out1 = try self.rig.output(total * 2);
            },
        }
        self.shape = shape;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const total = self.shape.rows * self.shape.k;
        if (self.kind == .residual_norm) {
            @memcpy(self.rig.bytes(self.out0, total * 4), std.mem.sliceAsBytes(self.h_res_init.?));
            @memset(self.rig.bytes(self.out1, total * 2), 0xff);
        }
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        switch (self.kind) {
            .embed_norm => {
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.in2.buf, self.in2.off, 2);
                e.setBuffer(self.out1.buf, self.out1.off, 3);
                e.setBuffer(self.out0.buf, self.out0.off, 4);
                e.setValue(EmbedNormParams{ .rows = @intCast(self.shape.rows), .hidden = @intCast(self.shape.k), .embed_dtype = self.embed_dtype, .eps = ref.ergo_eps }, 5);
            },
            .residual_norm => {
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.in2.buf, self.in2.off, 2);
                e.setBuffer(self.in3.buf, self.in3.off, 3);
                e.setBuffer(self.in4.buf, self.in4.off, 4);
                e.setBuffer(self.in5.buf, self.in5.off, 5);
                e.setBuffer(self.out0.buf, self.out0.off, 6);
                e.setBuffer(self.out1.buf, self.out1.off, 7);
                e.setValue(ResidualNormParams{
                    .rows = @intCast(self.shape.rows),
                    .hidden = @intCast(self.shape.k),
                    .has_shared = @intFromBool(self.has_shared),
                    .has_next_norm = @intFromBool(self.has_next_norm),
                    .eps = ref.ergo_eps,
                }, 8);
            },
        }
        e.dispatchGroups(mtl.Size.of(1, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return self.shape.rows * self.shape.k;
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        switch (self.kind) {
            .embed_norm => ref.embedRef(self.shape, self.h_x.?, self.h_post_w.?, want, mag),
            .residual_norm => try ref.residualRef(self.a, self.residualInputs(), want, mag, null, null, null, null),
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (self.kind) {
            .embed_norm => try ref.embedSimulate(self.a, self.shape, self.h_x.?, self.h_post_w.?, acc, order, out),
            .residual_norm => try ref.residualSimulate(self.a, self.residualInputs(), acc, order, out),
        }
    }

    pub fn check(self: *Probe, at: g.Gate) !?[]const u8 {
        const n = self.count();
        const want = try self.a.alloc(f64, n);
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, n);
        defer self.a.free(mag);
        const spec = specFor(self.kind, self.mut);

        switch (self.kind) {
            .embed_norm => {
                ref.embedRef(self.shape, self.h_x.?, self.h_post_w.?, want, mag);
                const h_bytes = self.rig.bytes(self.out0, n * 2);
                const r_bytes = self.rig.bytes(self.out1, n * 4);
                const x = self.h_x.?;
                if (at == .nonfinite) {
                    var planted_h: usize = 0;
                    var planted_r: usize = 0;
                    for (0..n) |i| {
                        const gr = c.read(.f32, r_bytes, i);
                        if (c.classOf(x[i]) != .finite) planted_r += 1;
                        if (c.classOf(gr) != c.classOf(x[i])) return std.fmt.bufPrint(&self.msg, "residual_out[{d}] class {t} != {t}", .{ i, c.classOf(gr), c.classOf(x[i]) }) catch "residual class diff";
                        const gh = c.read(.bf16, h_bytes, i);
                        if (c.classOf(want[i]) != .finite) planted_h += 1;
                        if (c.classOf(gh) != c.classOf(want[i])) return std.fmt.bufPrint(&self.msg, "h_out[{d}] class {t} != {t}", .{ i, c.classOf(gh), c.classOf(want[i]) }) catch "h_out class diff";
                    }
                    if (planted_r == 0 or planted_r == n or planted_h == 0 or planted_h == n) return "nonfinite proof degenerate";
                    return null;
                }
                for (0..n) |i| {
                    const gr = c.read(.f32, r_bytes, i);
                    if (gr != x[i]) return std.fmt.bufPrint(&self.msg, "residual_out[{d}] = {e:.6} != {e:.6}", .{ i, gr, x[i] }) catch "residual_out diff";
                    const gh = c.read(.bf16, h_bytes, i);
                    const lim = c.bound(spec, self.shape, want[i], mag[i]);
                    if (!(gh == want[i] or @abs(gh - want[i]) <= lim)) return std.fmt.bufPrint(&self.msg, "h_out[{d}] = {e:.6} vs {e:.6} (bound {e:.3})", .{ i, gh, want[i], lim }) catch "h_out diff";
                }
                return null;
            },
            .residual_norm => {
                const buf = try self.a.alloc(f64, 4 * n);
                defer self.a.free(buf);
                const res_tie = buf[0..n];
                const nxt_w = buf[n .. 2 * n];
                const nxt_m = buf[2 * n .. 3 * n];
                const nxt_tie = buf[3 * n ..];
                try ref.residualRef(self.a, self.residualInputs(), want, mag, res_tie, if (self.has_next_norm) nxt_w else null, if (self.has_next_norm) nxt_m else null, if (self.has_next_norm) nxt_tie else null);
                const r_bytes = self.rig.bytes(self.out0, n * 4);
                const n_bytes = self.rig.bytes(self.out1, n * 2);
                if (at == .nonfinite) {
                    var planted_r: usize = 0;
                    var planted_n: usize = 0;
                    for (0..n) |i| {
                        const gr = c.read(.f32, r_bytes, i);
                        if (c.classOf(want[i]) != .finite) planted_r += 1;
                        if (c.classOf(gr) != c.classOf(want[i])) return std.fmt.bufPrint(&self.msg, "residual[{d}] class {t} != {t}", .{ i, c.classOf(gr), c.classOf(want[i]) }) catch "residual class diff";
                        if (self.has_next_norm) {
                            const gn = c.read(.bf16, n_bytes, i);
                            if (c.classOf(nxt_w[i]) != .finite) planted_n += 1;
                            if (c.classOf(gn) != c.classOf(nxt_w[i])) return std.fmt.bufPrint(&self.msg, "next_input[{d}] class {t} != {t}", .{ i, c.classOf(gn), c.classOf(nxt_w[i]) }) catch "next class diff";
                        }
                    }
                    if (planted_r == 0 or planted_r == n or (self.has_next_norm and (planted_n == 0 or planted_n == n))) return "nonfinite proof degenerate";
                    return null;
                }
                var nxt_spec = spec;
                nxt_spec.out = .bf16;
                nxt_spec.mids = 1;
                for (0..n) |i| {
                    const gr = c.read(.f32, r_bytes, i);
                    const lim_r = c.bound(spec, self.shape, want[i], mag[i]) + res_tie[i];
                    if (!(gr == want[i] or @abs(gr - want[i]) <= lim_r)) return std.fmt.bufPrint(&self.msg, "residual[{d}] = {e:.6} vs {e:.6} (bound {e:.3})", .{ i, gr, want[i], lim_r }) catch "residual diff";
                    if (self.has_next_norm) {
                        const gn = c.read(.bf16, n_bytes, i);
                        const lim_n = c.bound(nxt_spec, self.shape, nxt_w[i], nxt_m[i]) + nxt_tie[i];
                        if (!(gn == nxt_w[i] or @abs(gn - nxt_w[i]) <= lim_n)) return std.fmt.bufPrint(&self.msg, "next_input[{d}] = {e:.6} vs {e:.6} (bound {e:.3})", .{ i, gn, nxt_w[i], lim_n }) catch "next_input diff";
                    }
                }
                if (!self.has_next_norm) {
                    for (n_bytes, 0..) |b, i| if (b != 0xff) return std.fmt.bufPrint(&self.msg, "has_next_norm=0 wrote next_input byte {d} = 0x{x}", .{ i, b }) catch "next_input touched";
                }
                return null;
            },
        }
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .embed_norm, .mut = .none },
        .{ .kind = .embed_norm, .mut = .embed_drop_sg },
        .{ .kind = .embed_norm, .mut = .embed_scale_res },
        .{ .kind = .residual_norm, .mut = .none },
        .{ .kind = .residual_norm, .mut = .res_drop_sg },
        .{ .kind = .residual_norm, .mut = .res_corrupt_next },
        .{ .kind = .residual_norm, .mut = .res_corrupt_shared },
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
