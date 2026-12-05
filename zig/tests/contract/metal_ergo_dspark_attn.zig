//! Metal kernel contract probes for dspark_ergo_attn.metal (ctx_kv, blk_qkv, block_flash_attn).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const CtxKvParams = extern struct {
    rows: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    ring_size: u32,
    eps: f32,
};

const BlkQkvParams = extern struct {
    block_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    eps: f32,
};

const AttnParams = extern struct {
    block_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    prefix_len: u32,
    ring_size: u32,
    sliding_window: u32,
    is_causal: u32,
    scale: f32,
};

pub const Kind = enum {
    ctx_kv,
    blk_qkv,
    flash_attn,
};

pub const Mutation = enum {
    none,
    ctx_kv_no_sin,
    blk_qkv_no_qnorm,
    attn_no_causal,
};

const norm_rope_why = "128-element per-head RMSNorm rounded to bf16 before NeoX RoPE: bf16 sum error stays within output ulps";

fn headDepth(_: c.Shape) usize {
    return 16;
}

fn attnDepth(s: c.Shape) usize {
    return s.k + 32;
}

fn stressVal(j: usize, n: usize) f32 {
    const half = n / 2;
    if (j >= 2 * half) return 0;
    const at = if (j < half) j else j - half;
    const big: f32 = if (at % 2 == 0) 127 else 16256;
    const one: f32 = if (at < 8 and at % 2 == 0) 1 else 0;
    return if (j < half) big + one else -big;
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .ctx_kv => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_ctx_kv_norm_rope_store" else "control: metal ergo dspark ctx_kv drops RoPE sin",
            .accum = .f32,
            .depth = headDepth,
            .ops = 16,
            .mids = 1,
            .out = .bf16,
            .served = &.{.{ .rows = 8, .n = 8, .k = 128 }},
            .sums = .{ .f16 = 100, .bf16 = 0, .exact = false, .why = norm_rope_why },
        },
        .blk_qkv => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_blk_qk_norm_rope" else "control: metal ergo dspark blk_qkv drops q_norm",
            .accum = .f32,
            .depth = headDepth,
            .ops = 16,
            .mids = 1,
            .out = .bf16,
            .served = &.{.{ .rows = 8, .n = 8, .k = 128 }},
            .sums = .{ .f16 = 100, .bf16 = 0, .exact = false, .why = norm_rope_why },
        },
        .flash_attn => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_block_flash_attn" else "control: metal ergo dspark flash_attn ignores causal mask",
            .accum = .f32,
            .depth = attnDepth,
            .ops = 64,
            .mids = 0,
            .out = .bf16,
            .served = &.{ .{ .rows = 8, .n = 8, .k = 16 }, .{ .rows = 8, .n = 64, .k = 24 }, .{ .rows = 8, .n = 8, .k = 1024 } },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.dspark_ergo;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .ctx_kv_no_sin => .{
            .from = "k_dst[i]           = bfloat(x1 * c - x2 * s);\n        k_dst[i + half_hd] = bfloat(x2 * c + x1 * s);",
            .to = "k_dst[i]           = bfloat(x1 * c);\n        k_dst[i + half_hd] = bfloat(x2 * c);",
        },
        .blk_qkv_no_qnorm => .{
            .from = "float x1 = float(bfloat(float(src[i]) * inv * float(q_norm[i])));",
            .to = "float x1 = float(bfloat(float(src[i]) * inv));",
        },
        .attn_no_causal => .{
            .from = "uint blk_end = (p.is_causal != 0u) ? (row + 1u) : p.block_size;",
            .to = "uint blk_end = p.block_size;",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

fn symbolFor(kind: Kind) []const u8 {
    return switch (kind) {
        .ctx_kv => "dspark_ctx_kv_norm_rope_store",
        .blk_qkv => "dspark_blk_qk_norm_rope",
        .flash_attn => "dspark_block_flash_attn",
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
    n_heads: u32 = 8,
    n_kv: u32 = 2,
    ring_size: u32 = 16,
    start_pos: u32 = 13,
    prefix_len: u32 = 16,
    sliding_window: u32 = 12,
    h_in: ?[]u16 = null,
    h_w0: ?[]u16 = null,
    h_w1: ?[]u16 = null,
    h_f32: ?[]f32 = null,
    h_kctx: ?[]u16 = null,
    h_vctx: ?[]u16 = null,
    h_kblk: ?[]u16 = null,
    h_vblk: ?[]u16 = null,
    r0: rig_.Ref = undefined,
    r1: rig_.Ref = undefined,
    r2: rig_.Ref = undefined,
    r3: rig_.Ref = undefined,
    r4: rig_.Ref = undefined,
    o0: rig_.Ref = undefined,
    o1: rig_.Ref = undefined,
    o2: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, symbolFor(kind));
        errdefer pipe.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .mut = mut, .pipe = pipe, .v = g.hooks(Probe) };
    }

    fn drop(self: *Probe) void {
        if (self.h_in) |b| self.a.free(b);
        if (self.h_w0) |b| self.a.free(b);
        if (self.h_w1) |b| self.a.free(b);
        if (self.h_f32) |b| self.a.free(b);
        if (self.h_kctx) |b| self.a.free(b);
        if (self.h_vctx) |b| self.a.free(b);
        if (self.h_kblk) |b| self.a.free(b);
        if (self.h_vblk) |b| self.a.free(b);
        self.h_in = null;
        self.h_w0 = null;
        self.h_w1 = null;
        self.h_f32 = null;
        self.h_kctx = null;
        self.h_vctx = null;
        self.h_kblk = null;
        self.h_vblk = null;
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
        if (shape.rows == 0) return false;
        self.drop();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const hd: usize = 128;
        const nan = c.toBf16(std.math.nan(f32));
        const inf = c.toBf16(std.math.inf(f32));
        const ninf = c.toBf16(-std.math.inf(f32));

        switch (self.kind) {
            .ctx_kv => {
                self.n_kv = @intCast(shape.n);
                self.ring_size = @max(@as(u32, 16), @as(u32, @intCast(shape.rows + 4)));
                self.start_pos = if (fill == .stress) 0 else self.ring_size - 3;
                const kv_sz = shape.n * hd;
                const kv_in = try self.a.alloc(u16, shape.rows * 2 * kv_sz);
                const kn = try self.a.alloc(u16, hd);
                const inv_f = try self.a.alloc(f32, hd / 2);
                self.h_in = kv_in;
                self.h_w0 = kn;
                self.h_f32 = inv_f;
                for (kv_in) |*v| v.* = if (fill == .stress) c.toBf16(40.0) else c.toBf16(rng.float(f32) * 2 - 1);
                for (kn) |*v| v.* = if (fill == .stress) c.toBf16(1.0) else c.toBf16(0.5 + rng.float(f32));
                for (inv_f, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, 1_000_000.0, (2.0 * @as(f64, @floatFromInt(i))) / 128.0));
                if (fill == .nonfinite) {
                    kv_in[0] = nan;
                    if (shape.rows > 1) kv_in[2 * kv_sz + 1] = inf;
                    if (shape.rows > 2) kv_in[4 * kv_sz + 2] = ninf;
                }
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(kv_in));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(kn));
                self.r2 = try self.rig.input(std.mem.sliceAsBytes(inv_f));
                const cache_bytes = @as(usize, self.ring_size) * kv_sz * 2;
                self.o0 = try self.rig.output(cache_bytes);
                self.o1 = try self.rig.output(cache_bytes);
                @memset(self.rig.bytes(self.o0, cache_bytes), 0);
                @memset(self.rig.bytes(self.o1, cache_bytes), 0);
            },
            .blk_qkv => {
                self.n_heads = @intCast(shape.n);
                self.n_kv = @max(@as(u32, 1), self.n_heads / 4);
                self.start_pos = if (fill == .stress) 0 else 19;
                const q_sz = @as(usize, self.n_heads) * hd;
                const kv_sz = @as(usize, self.n_kv) * hd;
                const stride = q_sz + 2 * kv_sz;
                const qkv = try self.a.alloc(u16, shape.rows * stride);
                const qn = try self.a.alloc(u16, hd);
                const kn = try self.a.alloc(u16, hd);
                const inv_f = try self.a.alloc(f32, hd / 2);
                self.h_in = qkv;
                self.h_w0 = qn;
                self.h_w1 = kn;
                self.h_f32 = inv_f;
                for (qkv) |*v| v.* = if (fill == .stress) c.toBf16(40.0) else c.toBf16(rng.float(f32) * 2 - 1);
                for (qn, kn) |*a0, *b0| {
                    a0.* = if (fill == .stress) c.toBf16(1.0) else c.toBf16(0.5 + rng.float(f32));
                    b0.* = if (fill == .stress) c.toBf16(1.0) else c.toBf16(0.5 + rng.float(f32));
                }
                for (inv_f, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, 1_000_000.0, (2.0 * @as(f64, @floatFromInt(i))) / 128.0));
                if (fill == .nonfinite) {
                    qkv[0] = nan;
                    if (shape.rows > 1) qkv[stride + q_sz] = inf;
                    if (shape.rows > 2) qkv[2 * stride + q_sz + kv_sz] = ninf;
                }
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(qkv));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(qn));
                self.r2 = try self.rig.input(std.mem.sliceAsBytes(kn));
                self.r3 = try self.rig.input(std.mem.sliceAsBytes(inv_f));
                self.o0 = try self.rig.output(shape.rows * q_sz * 2);
                self.o1 = try self.rig.output(shape.rows * kv_sz * 2);
                self.o2 = try self.rig.output(shape.rows * kv_sz * 2);
            },
            .flash_attn => {
                self.n_heads = @intCast(shape.n);
                self.n_kv = @max(@as(u32, 1), self.n_heads / 8);
                self.prefix_len = @intCast(shape.k);
                self.ring_size = @max(@as(u32, 16), self.prefix_len);
                self.sliding_window = if (shape.k >= 1024) 2048 else 12;
                const q_sz = @as(usize, self.n_heads) * hd;
                const kv_sz = @as(usize, self.n_kv) * hd;
                const q = try self.a.alloc(u16, shape.rows * q_sz);
                const kc = try self.a.alloc(u16, @as(usize, self.ring_size) * kv_sz);
                const vc = try self.a.alloc(u16, @as(usize, self.ring_size) * kv_sz);
                const kb = try self.a.alloc(u16, shape.rows * kv_sz);
                const vb = try self.a.alloc(u16, shape.rows * kv_sz);
                self.h_in = q;
                self.h_kctx = kc;
                self.h_vctx = vc;
                self.h_kblk = kb;
                self.h_vblk = vb;
                if (fill == .stress) {
                    @memset(q, 0);
                    @memset(kc, 0);
                    @memset(kb, 0);
                    @memset(vb, 0);
                    for (0..self.prefix_len) |t| {
                        const sv = c.toBf16(stressVal(t, self.prefix_len));
                        @memset(vc[(t % self.ring_size) * kv_sz ..][0..kv_sz], sv);
                    }
                } else {
                    for (q) |*v| v.* = c.toBf16(rng.float(f32) * 1.5 - 0.75);
                    for (kc, vc) |*a0, *b0| {
                        a0.* = c.toBf16(rng.float(f32) * 1.5 - 0.75);
                        b0.* = c.toBf16(rng.float(f32) * 1.5 - 0.75);
                    }
                    for (kb, vb) |*a0, *b0| {
                        a0.* = c.toBf16(rng.float(f32) * 1.5 - 0.75);
                        b0.* = c.toBf16(rng.float(f32) * 1.5 - 0.75);
                    }
                }
                if (fill == .nonfinite) {
                    q[0] = nan;
                    if (shape.rows > 1) vb[kv_sz] = inf;
                    if (shape.rows > 2) vb[2 * kv_sz + 1] = ninf;
                }
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(q));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(kc));
                self.r2 = try self.rig.input(std.mem.sliceAsBytes(vc));
                self.r3 = try self.rig.input(std.mem.sliceAsBytes(kb));
                self.r4 = try self.rig.input(std.mem.sliceAsBytes(vb));
                self.o0 = try self.rig.output(shape.rows * q_sz * 2);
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
            .ctx_kv => {
                const cache_bytes = @as(usize, self.ring_size) * @as(usize, self.n_kv) * 128 * 2;
                @memset(self.rig.bytes(self.o0, cache_bytes), 0);
                @memset(self.rig.bytes(self.o1, cache_bytes), 0);
                const cp = CtxKvParams{ .rows = @intCast(self.shape.rows), .num_kv_heads = self.n_kv, .head_dim = 128, .start_pos = self.start_pos, .ring_size = self.ring_size, .eps = 1e-12 };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.r2.buf, self.r2.off, 2);
                e.setBuffer(self.o0.buf, self.o0.off, 3);
                e.setBuffer(self.o1.buf, self.o1.off, 4);
                e.setValue(cp, 5);
                e.dispatchGroups(mtl.Size.of(self.n_kv, self.shape.rows, 1), mtl.Size.of(32, 1, 1));
            },
            .blk_qkv => {
                const bp = BlkQkvParams{ .block_size = @intCast(self.shape.rows), .num_heads = self.n_heads, .num_kv_heads = self.n_kv, .head_dim = 128, .start_pos = self.start_pos, .eps = 1e-12 };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.r2.buf, self.r2.off, 2);
                e.setBuffer(self.r3.buf, self.r3.off, 3);
                e.setBuffer(self.o0.buf, self.o0.off, 4);
                e.setBuffer(self.o1.buf, self.o1.off, 5);
                e.setBuffer(self.o2.buf, self.o2.off, 6);
                e.setValue(bp, 7);
                e.dispatchGroups(mtl.Size.of(self.n_heads + self.n_kv, self.shape.rows, 1), mtl.Size.of(32, 1, 1));
            },
            .flash_attn => {
                const ap = AttnParams{
                    .block_size = @intCast(self.shape.rows),
                    .num_heads = self.n_heads,
                    .num_kv_heads = self.n_kv,
                    .prefix_len = self.prefix_len,
                    .ring_size = self.ring_size,
                    .sliding_window = self.sliding_window,
                    .is_causal = 1,
                    .scale = 1.0 / @sqrt(@as(f32, 128.0)),
                };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.r2.buf, self.r2.off, 2);
                e.setBuffer(self.r3.buf, self.r3.off, 3);
                e.setBuffer(self.r4.buf, self.r4.off, 4);
                e.setBuffer(self.o0.buf, self.o0.off, 5);
                e.setValue(ap, 6);
                e.dispatchGroups(mtl.Size.of(self.n_heads, self.shape.rows, 1), mtl.Size.of(128, 1, 1));
            },
        }
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return switch (self.kind) {
            .ctx_kv => 2 * @as(usize, self.ring_size) * @as(usize, self.n_kv) * 128,
            .blk_qkv => self.shape.rows * (@as(usize, self.n_heads) + 2 * @as(usize, self.n_kv)) * 128,
            .flash_attn => self.shape.rows * @as(usize, self.n_heads) * 128,
        };
    }

    fn normRopeHead(src: []const u16, w: []const u16, inv_f: []const f32, pos_f: f64, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) void {
        var sq_terms: [128]f64 = undefined;
        var sq: f64 = 0;
        for (0..128) |i| {
            const x: f64 = c.fromBf16(src[i]);
            sq_terms[i] = x * x;
            sq += x * x;
        }
        if (acc) |a0| sq = contract.rows.sumIn(a0, order, &sq_terms);
        const inv = 1.0 / @sqrt(sq / 128.0 + 1e-12);
        for (0..64) |i| {
            const x1 = c.fromBf16(src[i]) * inv * c.fromBf16(w[i]);
            const x2 = c.fromBf16(src[i + 64]) * inv * c.fromBf16(w[i + 64]);
            const ang = pos_f * @as(f64, inv_f[i]);
            const cs = @cos(ang);
            const sn = @sin(ang);
            out[i] = x1 * cs - x2 * sn;
            out[i + 64] = x2 * cs + x1 * sn;
            if (mag) |m| {
                m[i] = @abs(x1 * cs) + @abs(x2 * sn);
                m[i + 64] = @abs(x2 * cs) + @abs(x1 * sn);
            }
        }
    }

    pub fn bounds(self: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        if (self.kind == .flash_attn) return;
        for (allow, want, mag) |*l, w, m| {
            const work = (c.gamma(16, 0x1p-24) + 0x1p-8 + 16 * 0x1p-24) * m;
            l.* = work + 0x1p-8 * (@abs(w) + work) + 0x1p-133;
        }
    }

    fn evalNormRope(self: *Probe, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) void {
        @memset(out, 0);
        if (mag) |m| @memset(m, 0);
        const hd: usize = 128;
        if (self.kind == .ctx_kv) {
            const kv_in = self.h_in.?;
            const kv_sz = @as(usize, self.n_kv) * hd;
            const half_out = @as(usize, self.ring_size) * kv_sz;
            for (0..self.shape.rows) |row| {
                const abs_pos = self.start_pos + @as(u32, @intCast(row));
                const slot = abs_pos % self.ring_size;
                for (0..self.n_kv) |kh| {
                    const k_src = kv_in[row * 2 * kv_sz + kh * hd ..][0..hd];
                    const v_src = kv_in[row * 2 * kv_sz + kv_sz + kh * hd ..][0..hd];
                    const dst = @as(usize, slot) * kv_sz + kh * hd;
                    normRopeHead(k_src, self.h_w0.?, self.h_f32.?, @floatFromInt(abs_pos), out[dst..][0..hd], if (mag) |m| m[dst..][0..hd] else null, acc, order);
                    for (0..hd) |i| out[half_out + dst + i] = c.fromBf16(v_src[i]);
                }
            }
            return;
        }
        const qkv = self.h_in.?;
        const q_sz = @as(usize, self.n_heads) * hd;
        const kv_sz = @as(usize, self.n_kv) * hd;
        const stride = q_sz + 2 * kv_sz;
        const q_tot = self.shape.rows * q_sz;
        const k_tot = self.shape.rows * kv_sz;
        for (0..self.shape.rows) |row| {
            const pos_f: f64 = @floatFromInt(self.start_pos + @as(u32, @intCast(row)));
            for (0..self.n_heads) |h| {
                const dst = row * q_sz + h * hd;
                normRopeHead(qkv[row * stride + h * hd ..][0..hd], self.h_w0.?, self.h_f32.?, pos_f, out[dst..][0..hd], if (mag) |m| m[dst..][0..hd] else null, acc, order);
            }
            for (0..self.n_kv) |kh| {
                const dst = row * kv_sz + kh * hd;
                const k_src = qkv[row * stride + q_sz + kh * hd ..][0..hd];
                const v_src = qkv[row * stride + q_sz + kv_sz + kh * hd ..][0..hd];
                normRopeHead(k_src, self.h_w1.?, self.h_f32.?, pos_f, out[q_tot + dst ..][0..hd], if (mag) |m| m[q_tot + dst ..][0..hd] else null, acc, order);
                for (0..hd) |i| out[q_tot + k_tot + dst + i] = c.fromBf16(v_src[i]);
            }
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.kind != .flash_attn) {
            self.evalNormRope(out, null, acc, order);
            return;
        }
        const vc = self.h_vctx.?;
        const vb = self.h_vblk.?;
        const hd: usize = 128;
        const gqa = self.n_heads / self.n_kv;
        const kv_sz = @as(usize, self.n_kv) * hd;
        for (0..self.shape.rows) |row| {
            const pos_q = self.prefix_len + @as(u32, @intCast(row));
            const sw_start: usize = if (pos_q + 1 > self.sliding_window) @intCast(pos_q + 1 - self.sliding_window) else 0;
            const ctx_n: usize = if (sw_start < self.prefix_len) self.prefix_len - sw_start else 0;
            const total_k = ctx_n + row + 1;
            const terms = try self.a.alloc(f64, total_k);
            defer self.a.free(terms);
            for (0..self.n_heads) |h| {
                const kh = h / gqa;
                const dst = (row * self.n_heads + h) * hd;
                for (0..hd) |d| {
                    for (0..total_k) |ki| {
                        const v_ptr = if (ki < ctx_n)
                            vc[((sw_start + ki) % self.ring_size) * kv_sz + kh * hd ..][0..hd]
                        else
                            vb[(ki - ctx_n) * kv_sz + kh * hd ..][0..hd];
                        terms[ki] = c.fromBf16(v_ptr[d]);
                    }
                    out[dst + d] = contract.rows.sumIn(acc, order, terms) / @as(f64, @floatFromInt(total_k));
                }
            }
        }
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        if (self.kind != .flash_attn) {
            self.evalNormRope(want, mag, null, .sequential);
            return;
        }
        @memset(want, 0);
        @memset(mag, 0);
        const hd: usize = 128;
        const q = self.h_in.?;
        const kc = self.h_kctx.?;
        const vc = self.h_vctx.?;
        const kb = self.h_kblk.?;
        const vb = self.h_vblk.?;
        const scale: f64 = 1.0 / @sqrt(@as(f64, 128.0));
        const gqa = self.n_heads / self.n_kv;
        const kv_sz = @as(usize, self.n_kv) * hd;
        for (0..self.shape.rows) |row| {
            const pos_q = self.prefix_len + @as(u32, @intCast(row));
            const sw_start: usize = if (pos_q + 1 > self.sliding_window) @intCast(pos_q + 1 - self.sliding_window) else 0;
            const ctx_n: usize = if (sw_start < self.prefix_len) self.prefix_len - sw_start else 0;
            const blk_n: usize = row + 1;
            const total_k = ctx_n + blk_n;
            const scores = try self.a.alloc(f64, total_k);
            defer self.a.free(scores);
            for (0..self.n_heads) |h| {
                const kh = h / gqa;
                const q_row = q[(row * self.n_heads + h) * hd ..][0..hd];
                var max_s: f64 = -std.math.inf(f64);
                var has_nan = false;
                for (0..total_k) |ki| {
                    const k_ptr = if (ki < ctx_n)
                        kc[((sw_start + ki) % self.ring_size) * kv_sz + kh * hd ..][0..hd]
                    else
                        kb[(ki - ctx_n) * kv_sz + kh * hd ..][0..hd];
                    var dot: f64 = 0;
                    for (0..hd) |d| dot += (c.fromBf16(q_row[d]) * scale) * c.fromBf16(k_ptr[d]);
                    scores[ki] = dot;
                    if (std.math.isNan(dot)) has_nan = true else if (dot > max_s) max_s = dot;
                }
                var denom: f64 = 0;
                for (scores) |s| denom += @exp(s - max_s);
                const dst = (row * self.n_heads + h) * hd;
                for (0..hd) |d| {
                    var num: f64 = 0;
                    var abs_sum: f64 = 0;
                    for (0..total_k) |ki| {
                        const v_ptr = if (ki < ctx_n)
                            vc[((sw_start + ki) % self.ring_size) * kv_sz + kh * hd ..][0..hd]
                        else
                            vb[(ki - ctx_n) * kv_sz + kh * hd ..][0..hd];
                        const w = @exp(scores[ki] - max_s) / denom;
                        const term = w * c.fromBf16(v_ptr[d]);
                        num += term;
                        abs_sum += @abs(term);
                    }
                    want[dst + d] = if (has_nan) std.math.nan(f64) else num;
                    mag[dst + d] = abs_sum;
                }
            }
        }
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .ctx_kv, .mut = .none },
        .{ .kind = .ctx_kv, .mut = .ctx_kv_no_sin },
        .{ .kind = .blk_qkv, .mut = .none },
        .{ .kind = .blk_qkv, .mut = .blk_qkv_no_qnorm },
        .{ .kind = .flash_attn, .mut = .none },
        .{ .kind = .flash_attn, .mut = .attn_no_causal },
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
