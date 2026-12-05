//! Metal kernel contract probes for Ergo ring-compaction and Ergo-dspark core ops (embed, pack_taps, rms_norm, swiglu).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const Rows = contract.rows.Rows;

const RingParams = extern struct { base_pos: u32, keep_len: u32, row_u4: u32, ring_size: u32 };
const EmbedParams = extern struct { rows: u32, hidden: u32, embed_dtype: u32, pad0: u32 = 0 };
const PackTapsParams = extern struct { n_rows: u32, hidden: u32, num_taps: u32, layer_stride_elems: u32 };
const RmsParams = extern struct { rows: u32, hidden: u32, add_res: u32, eps: f32 };
const SwigluParams = extern struct { rows: u32, inter: u32 };

pub const Kind = enum {
    gather_ring,
    scatter_ring,
    embed_cast,
    pack_taps,
    rms_norm,
    swiglu,
};

pub const Mutation = enum {
    none,
    gather_no_ring,
    scatter_no_base,
    embed_tok0,
    pack_tap0,
    rms_no_weight,
    swiglu_swap,
};

const move_why = "move or elementwise kernel: no reduction sum where accumulator precision can enter";
const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

fn noSums(_: c.Shape) usize {
    return 0;
}

fn rmsDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 10;
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .gather_ring => .{
            .name = if (mut == .none) "metal ergo dspark ring ergo_kv_compact_gather_ring" else "control: metal ergo dspark gather_ring drops modulo",
            .accum = .none,
            .depth = noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 64, .step = 8, .min = 8 } },
            .served = &.{.{ .rows = 5, .n = 1, .k = 512 }},
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = move_why },
        },
        .scatter_ring => .{
            .name = if (mut == .none) "metal ergo dspark ring ergo_kv_compact_scatter_ring" else "control: metal ergo dspark scatter_ring drops base_pos",
            .accum = .none,
            .depth = noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 64, .step = 8, .min = 8 } },
            .served = &.{.{ .rows = 5, .n = 1, .k = 512 }},
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = move_why },
        },
        .embed_cast => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_embed_cast_bf16" else "control: metal ergo dspark embed_cast reads tok 0",
            .accum = .none,
            .depth = noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } },
            .served = &.{ .{ .rows = 8, .n = 1, .k = 256 }, .{ .rows = 8, .n = 1, .k = 1024 } },
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = move_why },
        },
        .pack_taps => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_pack_taps_bf16" else "control: metal ergo dspark pack_taps reads tap 0",
            .accum = .none,
            .depth = noSums,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } },
            .served = &.{.{ .rows = 8, .n = 5, .k = 256 }},
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = move_why },
        },
        .rms_norm => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_rms_norm_bf16" else "control: metal ergo dspark rms_norm drops weight",
            .accum = .f32,
            .depth = rmsDepth,
            .ops = 8,
            .mids = 1,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 256 } },
            .served = &.{ .{ .rows = 8, .n = 1, .k = 1024 }, .{ .rows = 8, .n = 1, .k = 256 }, .{ .rows = 8, .n = 1, .k = 8192 } },
            .sums = .{ .bf16 = 0, .why = rms_why },
        },
        .swiglu => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_swiglu_split_bf16" else "control: metal ergo dspark swiglu swaps gate and up",
            .accum = .none,
            .depth = noSums,
            .ops = 12,
            .out = .bf16,
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } },
            .served = &.{ .{ .rows = 8, .n = 1, .k = 512 }, .{ .rows = 8, .n = 1, .k = 1024 } },
            .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = move_why },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, kind: Kind, mut: Mutation) ![]const u8 {
    const base = if (kind == .gather_ring or kind == .scatter_ring) mlx_k.ergo else mlx_k.dspark_ergo;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .gather_no_ring => .{
            .from = "uint src_slot = (p.base_pos + keep_rows[r]) % p.ring_size;",
            .to = "uint src_slot = keep_rows[r] % p.ring_size;",
        },
        .scatter_no_base => .{
            .from = "uint dst_slot = (p.base_pos + r) % p.ring_size;",
            .to = "uint dst_slot = r % p.ring_size;",
        },
        .embed_tok0 => .{
            .from = "ulong idx = ulong(tokens[row]) * p.hidden + col;",
            .to = "ulong idx = ulong(tokens[0]) * p.hidden + col;",
        },
        .pack_tap0 => .{
            .from = "ulong src_off = ulong(tap_i) * p.layer_stride_elems + ulong(src_row) * p.hidden + h_i;",
            .to = "ulong src_off = ulong(src_row) * p.hidden + h_i;",
        },
        .rms_no_weight => .{
            .from = "d4[i] = vec<bfloat, 4>(reg[k] * inv * float4(w4[i]));",
            .to = "d4[i] = vec<bfloat, 4>(reg[k] * inv);",
        },
        .swiglu_swap => .{
            .from = "float g = float(g_ptr[col]);\n    float u = float(u_ptr[col]);",
            .to = "float g = float(u_ptr[col]);\n    float u = float(g_ptr[col]);",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

fn symbolFor(kind: Kind) []const u8 {
    return switch (kind) {
        .gather_ring => "ergo_kv_compact_gather_ring",
        .scatter_ring => "ergo_kv_compact_scatter_ring",
        .embed_cast => "dspark_embed_cast_bf16",
        .pack_taps => "dspark_pack_taps_bf16",
        .rms_norm => "dspark_rms_norm_bf16",
        .swiglu => "dspark_swiglu_split_bf16",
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
    rows_data: ?Rows = null,
    host_f32: ?[]f32 = null,
    host_u16: ?[]u16 = null,
    host_u16_b: ?[]u16 = null,
    host_idx: ?[]u32 = null,
    ring_size: u32 = 16,
    base_pos: u32 = 13,
    in0: rig_.Ref = undefined,
    in1: rig_.Ref = undefined,
    in2: rig_.Ref = undefined,
    out0: rig_.Ref = undefined,
    out1: rig_.Ref = undefined,
    scratch0: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, kind, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, symbolFor(kind));
        errdefer pipe.deinit();
        var v = g.hooks(Probe);
        if (kind != .rms_norm) v.simulate = null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .mut = mut, .pipe = pipe, .v = v };
    }

    fn drop(self: *Probe) void {
        if (self.rows_data) |r| r.deinit();
        if (self.host_f32) |b| self.a.free(b);
        if (self.host_u16) |b| self.a.free(b);
        if (self.host_u16_b) |b| self.a.free(b);
        if (self.host_idx) |b| self.a.free(b);
        self.rows_data = null;
        self.host_f32 = null;
        self.host_u16 = null;
        self.host_u16_b = null;
        self.host_idx = null;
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
        if (shape.rows == 0 or shape.k == 0) return false;
        self.drop();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nan = c.toBf16(std.math.nan(f32));
        const inf = c.toBf16(std.math.inf(f32));
        const ninf = c.toBf16(-std.math.inf(f32));

        switch (self.kind) {
            .gather_ring => {
                if (shape.k % 8 != 0) return false;
                self.ring_size = @max(@as(u32, 16), @as(u32, @intCast(shape.rows + 6)));
                self.base_pos = self.ring_size - 2; // forces ring wrap across keep_rows
                const ring_elems = @as(usize, self.ring_size) * shape.k;
                const kc = try self.a.alloc(u16, ring_elems);
                const vc = try self.a.alloc(u16, ring_elems);
                const kr = try self.a.alloc(u32, shape.rows);
                self.host_u16 = kc;
                self.host_u16_b = vc;
                self.host_idx = kr;
                for (kc, vc) |*a0, *b0| {
                    a0.* = c.toBf16(rng.float(f32) * 4 - 2);
                    b0.* = c.toBf16(rng.float(f32) * 4 - 2);
                }
                for (kr, 0..) |*dst, r| dst.* = @intCast(r + (if (r >= 2) @as(usize, 2) else 0));
                if (fill == .nonfinite) {
                    const s0 = (self.base_pos + kr[0]) % self.ring_size;
                    const s1 = (self.base_pos + kr[@min(1, shape.rows - 1)]) % self.ring_size;
                    const s2 = (self.base_pos + kr[@min(2, shape.rows - 1)]) % self.ring_size;
                    kc[s0 * shape.k] = nan;
                    vc[s1 * shape.k + 1] = inf;
                    kc[s2 * shape.k + 2] = ninf;
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(kc));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(vc));
                self.in2 = try self.rig.input(std.mem.sliceAsBytes(kr));
                self.out0 = try self.rig.output(shape.rows * shape.k * 2);
                self.out1 = try self.rig.output(shape.rows * shape.k * 2);
            },
            .scatter_ring => {
                if (shape.k % 8 != 0) return false;
                self.ring_size = @max(@as(u32, 16), @as(u32, @intCast(shape.rows + 4)));
                self.base_pos = self.ring_size - 2;
                const src_elems = shape.rows * shape.k;
                const tk = try self.a.alloc(u16, src_elems);
                const tv = try self.a.alloc(u16, src_elems);
                self.host_u16 = tk;
                self.host_u16_b = tv;
                for (tk, tv) |*a0, *b0| {
                    a0.* = c.toBf16(rng.float(f32) * 4 - 2);
                    b0.* = c.toBf16(rng.float(f32) * 4 - 2);
                }
                if (fill == .nonfinite) {
                    tk[0] = nan;
                    tv[@min(1, shape.rows - 1) * shape.k + 1] = inf;
                    tk[@min(2, shape.rows - 1) * shape.k + 2] = ninf;
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(tk));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(tv));
                const ring_bytes = @as(usize, self.ring_size) * shape.k * 2;
                self.out0 = try self.rig.output(ring_bytes);
                self.out1 = try self.rig.output(ring_bytes);
                @memset(self.rig.bytes(self.out0, ring_bytes), 0);
                @memset(self.rig.bytes(self.out1, ring_bytes), 0);
            },
            .embed_cast => {
                const vocab: usize = shape.rows + 8;
                const emb = try self.a.alloc(f32, vocab * shape.k);
                const toks = try self.a.alloc(u32, shape.rows);
                self.host_f32 = emb;
                self.host_idx = toks;
                for (emb) |*v| v.* = rng.float(f32) * 4 - 2;
                for (toks, 0..) |*t, r| t.* = @intCast((r * 3 + 1) % vocab);
                if (fill == .nonfinite) {
                    emb[toks[0] * shape.k] = std.math.nan(f32);
                    if (shape.rows > 1) emb[toks[1] * shape.k + 1] = std.math.inf(f32);
                    if (shape.rows > 2) emb[toks[2] * shape.k + 2] = -std.math.inf(f32);
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(toks));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(emb));
                self.out0 = try self.rig.output(shape.rows * shape.k * 2);
            },
            .pack_taps => {
                const nt = shape.n;
                const stride_rows = shape.rows + 4;
                const planes = try self.a.alloc(u16, nt * stride_rows * shape.k);
                const ridx = try self.a.alloc(u32, shape.rows);
                self.host_u16 = planes;
                self.host_idx = ridx;
                for (planes) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
                for (ridx, 0..) |*dst, r| dst.* = @intCast(r + 1);
                if (fill == .nonfinite) {
                    planes[ridx[0] * shape.k] = nan;
                    if (nt > 1 and shape.rows > 1) planes[stride_rows * shape.k + ridx[1] * shape.k + 1] = inf;
                    if (shape.rows > 2) planes[ridx[2] * shape.k + 2] = ninf;
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(planes));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(ridx));
                self.out0 = try self.rig.output(shape.rows * nt * shape.k * 2);
            },
            .rms_norm => {
                var r = try Rows.init(self.a, .rms, shape);
                errdefer r.deinit();
                r.eps = 1e-12;
                r.fill(fill, seed);
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(r.x));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(r.w));
                self.scratch0 = try self.rig.scratch(shape.rows * shape.k * 2);
                self.out0 = try self.rig.output(shape.rows * shape.k * 2);
                self.rows_data = r;
            },
            .swiglu => {
                const gu = try self.a.alloc(u16, shape.rows * 2 * shape.k);
                self.host_u16 = gu;
                for (gu) |*v| v.* = c.toBf16(rng.float(f32) * 8 - 4);
                if (fill == .nonfinite) {
                    gu[0] = nan;
                    if (shape.rows > 1) gu[2 * shape.k] = inf;
                    if (shape.rows > 2) gu[4 * shape.k] = ninf;
                    if (shape.rows > 3) {
                        gu[6 * shape.k] = inf;
                        gu[6 * shape.k + shape.k] = ninf;
                    }
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(gu));
                self.out0 = try self.rig.output(shape.rows * shape.k * 2);
            },
        }
        self.shape = shape;
        return true;
    }

    pub fn run(self: *Probe) !void {
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        switch (self.kind) {
            .gather_ring => {
                const row_u4: u32 = @intCast(self.shape.k / 8);
                const rp = RingParams{ .base_pos = self.base_pos, .keep_len = @intCast(self.shape.rows), .row_u4 = row_u4, .ring_size = self.ring_size };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.in2.buf, self.in2.off, 2);
                e.setBuffer(self.out0.buf, self.out0.off, 3);
                e.setBuffer(self.out1.buf, self.out1.off, 4);
                e.setValue(rp, 5);
                e.dispatchThreads(mtl.Size.of(row_u4, self.shape.rows, 1), mtl.Size.of(64, 1, 1));
            },
            .scatter_ring => {
                const ring_bytes = @as(usize, self.ring_size) * self.shape.k * 2;
                @memset(self.rig.bytes(self.out0, ring_bytes), 0);
                @memset(self.rig.bytes(self.out1, ring_bytes), 0);
                const row_u4: u32 = @intCast(self.shape.k / 8);
                const rp = RingParams{ .base_pos = self.base_pos, .keep_len = @intCast(self.shape.rows), .row_u4 = row_u4, .ring_size = self.ring_size };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.out0.buf, self.out0.off, 2);
                e.setBuffer(self.out1.buf, self.out1.off, 3);
                e.setValue(rp, 4);
                e.dispatchThreads(mtl.Size.of(row_u4, self.shape.rows, 1), mtl.Size.of(64, 1, 1));
            },
            .embed_cast => {
                const ep = EmbedParams{ .rows = @intCast(self.shape.rows), .hidden = @intCast(self.shape.k), .embed_dtype = 2 };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.out0.buf, self.out0.off, 2);
                e.setValue(ep, 3);
                e.dispatchGroups(mtl.Size.of((self.shape.k + 255) / 256, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
            },
            .pack_taps => {
                const stride_rows = self.shape.rows + 4;
                const total_w = self.shape.n * self.shape.k;
                const pp = PackTapsParams{
                    .n_rows = @intCast(self.shape.rows),
                    .hidden = @intCast(self.shape.k),
                    .num_taps = @intCast(self.shape.n),
                    .layer_stride_elems = @intCast(stride_rows * self.shape.k),
                };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.in1.buf, self.in1.off, 1);
                e.setBuffer(self.out0.buf, self.out0.off, 2);
                e.setValue(pp, 3);
                e.dispatchGroups(mtl.Size.of((total_w + 255) / 256, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
            },
            .rms_norm => {
                const rp = RmsParams{ .rows = @intCast(self.shape.rows), .hidden = @intCast(self.shape.k), .add_res = 0, .eps = 1e-12 };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.scratch0.buf, self.scratch0.off, 1);
                e.setBuffer(self.in1.buf, self.in1.off, 2);
                e.setBuffer(self.out0.buf, self.out0.off, 3);
                e.setValue(rp, 4);
                e.dispatchGroups(mtl.Size.of(1, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
            },
            .swiglu => {
                const sp = SwigluParams{ .rows = @intCast(self.shape.rows), .inter = @intCast(self.shape.k) };
                e.setBuffer(self.in0.buf, self.in0.off, 0);
                e.setBuffer(self.out0.buf, self.out0.off, 1);
                e.setValue(sp, 2);
                e.dispatchGroups(mtl.Size.of((self.shape.k + 255) / 256, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return switch (self.kind) {
            .gather_ring => 2 * self.shape.rows * self.shape.k,
            .scatter_ring => 2 * @as(usize, self.ring_size) * self.shape.k,
            .embed_cast, .rms_norm, .swiglu => self.shape.rows * self.shape.k,
            .pack_taps => self.shape.rows * self.shape.n * self.shape.k,
        };
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (self.kind) {
            .gather_ring => {
                const kc = self.host_u16.?;
                const vc = self.host_u16_b.?;
                const kr = self.host_idx.?;
                const half = self.shape.rows * self.shape.k;
                for (0..self.shape.rows) |r| {
                    const src_slot = (self.base_pos + kr[r]) % self.ring_size;
                    for (0..self.shape.k) |col| {
                        want[r * self.shape.k + col] = c.fromBf16(kc[src_slot * self.shape.k + col]);
                        want[half + r * self.shape.k + col] = c.fromBf16(vc[src_slot * self.shape.k + col]);
                    }
                }
            },
            .scatter_ring => {
                @memset(want, 0);
                const tk = self.host_u16.?;
                const tv = self.host_u16_b.?;
                const half = @as(usize, self.ring_size) * self.shape.k;
                for (0..self.shape.rows) |r| {
                    const dst_slot = (self.base_pos + @as(u32, @intCast(r))) % self.ring_size;
                    for (0..self.shape.k) |col| {
                        want[dst_slot * self.shape.k + col] = c.fromBf16(tk[r * self.shape.k + col]);
                        want[half + dst_slot * self.shape.k + col] = c.fromBf16(tv[r * self.shape.k + col]);
                    }
                }
            },
            .embed_cast => {
                const emb = self.host_f32.?;
                const toks = self.host_idx.?;
                for (0..self.shape.rows) |r| for (0..self.shape.k) |col| {
                    want[r * self.shape.k + col] = emb[toks[r] * self.shape.k + col];
                };
            },
            .pack_taps => {
                const planes = self.host_u16.?;
                const ridx = self.host_idx.?;
                const stride_rows = self.shape.rows + 4;
                const total_w = self.shape.n * self.shape.k;
                for (0..self.shape.rows) |r| for (0..self.shape.n) |ti| for (0..self.shape.k) |hi| {
                    want[r * total_w + ti * self.shape.k + hi] = c.fromBf16(planes[(ti * stride_rows + ridx[r]) * self.shape.k + hi]);
                };
            },
            .rms_norm => try self.rows_data.?.reference(want, mag),
            .swiglu => {
                const gu = self.host_u16.?;
                for (0..self.shape.rows) |r| for (0..self.shape.k) |col| {
                    const gv: f64 = c.fromBf16(gu[r * 2 * self.shape.k + col]);
                    const uv: f64 = c.fromBf16(gu[r * 2 * self.shape.k + self.shape.k + col]);
                    const sig: f64 = if (gv >= 0.0) 1.0 / (1.0 + @exp(-gv)) else if (gv < -80.0) 0.0 else @exp(gv) / (1.0 + @exp(gv));
                    want[r * self.shape.k + col] = (gv * sig) * uv;
                };
            },
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.rows_data.?.simulate(acc, order, out);
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .gather_ring, .mut = .none },
        .{ .kind = .gather_ring, .mut = .gather_no_ring },
        .{ .kind = .scatter_ring, .mut = .none },
        .{ .kind = .scatter_ring, .mut = .scatter_no_base },
        .{ .kind = .embed_cast, .mut = .none },
        .{ .kind = .embed_cast, .mut = .embed_tok0 },
        .{ .kind = .pack_taps, .mut = .none },
        .{ .kind = .pack_taps, .mut = .pack_tap0 },
        .{ .kind = .rms_norm, .mut = .none },
        .{ .kind = .rms_norm, .mut = .rms_no_weight },
        .{ .kind = .swiglu, .mut = .none },
        .{ .kind = .swiglu, .mut = .swiglu_swap },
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
