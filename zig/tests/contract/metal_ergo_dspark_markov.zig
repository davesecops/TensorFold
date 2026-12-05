//! Metal kernel contract probes for dspark_ergo_markov.metal (markov_step_s1, markov_step_s2, confidence_head).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const mlx_k = @import("mlx_tf_kernels");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;

const MarkovParams = extern struct {
    vocab: u32,
    rank: u32,
    chunks: u32,
    prev_slot: u32,
    out_slot: u32,
    write_logits: u32,
};

const ConfParams = extern struct {
    block_size: u32,
    hidden: u32,
    rank: u32,
    with_markov: u32,
};

pub const Kind = enum {
    markov_s1,
    markov_s2,
    conf_head,
};

pub const Mutation = enum {
    none,
    s1_drop_bias,
    s2_high_tie,
    conf_drop_bias,
};

const s2_rule = "deterministic argmax over chunk (val, idx) pairs: strictly greater wins, ties pick lower idx, NaN loses finite comparisons";

fn s1Depth(s: c.Shape) usize {
    return s.k + 12;
}

fn s2Depth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 8;
}

fn confDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 16;
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .markov_s1 => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_markov_step_s1" else "control: metal ergo dspark markov_s1 drops bias",
            .accum = .f32,
            .depth = s1Depth,
            .ops = 4,
            .out = .f32,
            .tiles = .{ .{}, .{ .size = 256, .step = 1, .min = 64 }, .{} },
            .served = &.{ .{ .rows = 1, .n = 512, .k = 256 }, .{ .rows = 1, .n = 513, .k = 32 } },
        },
        .markov_s2 => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_markov_step_s2" else "control: metal ergo dspark markov_s2 high-id tie",
            .accum = .none,
            .depth = s2Depth,
            .out = .raw,
            .nan = .{ .stated = s2_rule },
            .tiles = .{ .{}, .{}, .{ .size = 256, .step = 1, .min = 1 } },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 1024 }, .{ .rows = 1, .n = 1, .k = 512 } },
        },
        .conf_head => .{
            .name = if (mut == .none) "metal ergo dspark core dspark_confidence_head" else "control: metal ergo dspark conf_head drops bias",
            .accum = .f32,
            .depth = confDepth,
            .ops = 16,
            .out = .f32,
            .served = &.{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 8, .n = 32, .k = 256 } },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.dspark_ergo;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .s1_drop_bias => .{
            .from = "float score = float(base_logits[v]) + bias;",
            .to = "float score = float(base_logits[v]);",
        },
        .s2_high_tie => .{
            .from = "if (cv > bv || (cv == bv && ci < bi)) {",
            .to = "if (cv > bv || (cv == bv && ci > bi)) {",
        },
        .conf_drop_bias => .{
            .from = "float raw = dot + float(proj_b[0]);",
            .to = "float raw = dot;",
        },
    };
    if (std.mem.indexOf(u8, base, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, base, e.from, e.to);
}

fn symbolFor(kind: Kind) []const u8 {
    return switch (kind) {
        .markov_s1 => "dspark_markov_step_s1",
        .markov_s2 => "dspark_markov_step_s2",
        .conf_head => "dspark_confidence_head",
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
    h_base: ?[]u16 = null,
    h_w1: ?[]u16 = null,
    h_w2: ?[]u16 = null,
    h_toks: ?[]u32 = null,
    h_cvals: ?[]f32 = null,
    h_cidxs: ?[]u32 = null,
    h_bias: u16 = 0,
    r0: rig_.Ref = undefined,
    r1: rig_.Ref = undefined,
    r2: rig_.Ref = undefined,
    r3: rig_.Ref = undefined,
    r4: rig_.Ref = undefined,
    sc0: rig_.Ref = undefined,
    sc1: rig_.Ref = undefined,
    o0: rig_.Ref = undefined,
    o1: rig_.Ref = undefined,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const pipe = try rig_.pipeline(device, src, symbolFor(kind));
        errdefer pipe.deinit();
        var v = g.hooks(Probe);
        if (kind != .markov_s2) v.check = null;
        if (kind == .markov_s2) v.simulate = null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .mut = mut, .pipe = pipe, .v = v };
    }

    fn drop(self: *Probe) void {
        if (self.h_base) |b| self.a.free(b);
        if (self.h_w1) |b| self.a.free(b);
        if (self.h_w2) |b| self.a.free(b);
        if (self.h_toks) |b| self.a.free(b);
        if (self.h_cvals) |b| self.a.free(b);
        if (self.h_cidxs) |b| self.a.free(b);
        self.h_base = null;
        self.h_w1 = null;
        self.h_w2 = null;
        self.h_toks = null;
        self.h_cvals = null;
        self.h_cidxs = null;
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
        self.drop();
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nan = c.toBf16(std.math.nan(f32));
        const inf = c.toBf16(std.math.inf(f32));
        const ninf = c.toBf16(-std.math.inf(f32));

        switch (self.kind) {
            .markov_s1 => {
                const V = shape.n;
                const R = shape.k;
                const chunks = (V + 255) / 256;
                const base = try self.a.alloc(u16, V);
                const w1 = try self.a.alloc(u16, 4 * R);
                const w2 = try self.a.alloc(u16, V * R);
                const toks = try self.a.alloc(u32, 4);
                self.h_base = base;
                self.h_w1 = w1;
                self.h_w2 = w2;
                self.h_toks = toks;
                toks[0] = 2;
                toks[1] = 0;
                toks[2] = 0;
                toks[3] = 0;
                if (fill == .stress) {
                    @memset(base, c.toBf16(0.0));
                    const half = R / 2;
                    for (0..4) |ti| for (0..half) |k| {
                        const x: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 32));
                        w1[ti * R + k] = c.toBf16(x * 16.0);
                        w1[ti * R + half + k] = c.toBf16((x + (if (k < 4) @as(f32, 1.0) else 0.0)) * 16.0);
                    };
                    for (0..V) |vi| for (0..half) |k| {
                        const wv: f32 = @floatFromInt(1 + (k * 7 + vi) % 6);
                        w2[vi * R + k] = c.toBf16(wv * 16.0);
                        w2[vi * R + half + k] = c.toBf16(-wv * 16.0);
                    };
                } else {
                    for (base) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
                    for (w1) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                    for (w2) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                    if (fill == .nonfinite) {
                        base[0] = nan;
                        if (V > 1) base[1] = inf;
                        if (V > 2) base[2] = ninf;
                        if (V > 3) {
                            base[3] = inf;
                            w2[3 * R] = ninf;
                        }
                    }
                }
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(base));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(w1));
                self.r2 = try self.rig.input(std.mem.sliceAsBytes(w2));
                self.r3 = try self.rig.input(std.mem.sliceAsBytes(toks));
                self.o0 = try self.rig.output(V * 4);
                self.sc0 = try self.rig.scratch(chunks * 4);
                self.sc1 = try self.rig.scratch(chunks * 4);
            },
            .markov_s2 => {
                const chunks = shape.k;
                const vals = try self.a.alloc(f32, chunks);
                const idxs = try self.a.alloc(u32, chunks);
                self.h_cvals = vals;
                self.h_cidxs = idxs;
                for (vals, idxs, 0..) |*v, *id, i| {
                    v.* = rng.float(f32) * 2 - 1;
                    id.* = @intCast(i * 256 + 17);
                }
                // Plant an exact maximum tie at two distinct chunks so lower-id tie-break is tested.
                vals[0] = 3.5;
                idxs[0] = 10;
                if (chunks > 1) {
                    vals[chunks - 1] = 3.5;
                    idxs[chunks - 1] = 9999;
                }
                if (fill == .nonfinite) {
                    vals[0] = std.math.nan(f32);
                    if (chunks > 2) vals[1] = -std.math.inf(f32);
                }
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(vals));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(idxs));
                self.o0 = try self.rig.output(8); // [out_tok u32, out_max f32]
            },
            .conf_head => {
                const B = shape.rows;
                const R = shape.n;
                const H = shape.k;
                const raw_h = try self.a.alloc(u16, B * H);
                const w1 = try self.a.alloc(u16, 8 * R);
                const pw = try self.a.alloc(u16, H + R);
                const toks = try self.a.alloc(u32, B);
                self.h_base = raw_h;
                self.h_w1 = w1;
                self.h_w2 = pw;
                self.h_toks = toks;
                for (toks, 0..) |*t, i| t.* = @intCast(i % 8);
                if (fill == .stress) {
                    self.h_bias = c.toBf16(0.0);
                    const half_h = H / 2;
                    for (0..B) |r| for (0..half_h) |k| {
                        const x: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 32));
                        raw_h[r * H + k] = c.toBf16(x * 8.0);
                        raw_h[r * H + half_h + k] = c.toBf16((x + (if (k < 4) @as(f32, 1.0) else 0.0)) * 8.0);
                    };
                    for (0..half_h) |k| {
                        const wv: f32 = @floatFromInt(1 + (k * 7) % 6);
                        pw[k] = c.toBf16(wv * 8.0);
                        pw[half_h + k] = c.toBf16(-wv * 8.0);
                    }
                    @memset(w1, c.toBf16(0.0));
                    @memset(pw[H..], c.toBf16(0.0));
                } else {
                    self.h_bias = c.toBf16(0.4);
                    for (raw_h) |*v| v.* = c.toBf16(rng.float(f32) * 0.4 - 0.2);
                    for (w1) |*v| v.* = c.toBf16(rng.float(f32) * 0.4 - 0.2);
                    for (pw) |*v| v.* = c.toBf16(rng.float(f32) * 0.4 - 0.2);
                    if (fill == .nonfinite) {
                        raw_h[0] = nan;
                        if (B > 1) raw_h[H] = inf;
                        if (B > 2) raw_h[2 * H] = ninf;
                        if (B > 3) {
                            raw_h[3 * H] = inf;
                            raw_h[3 * H + 1] = ninf;
                        }
                    }
                }
                const bias_arr = [1]u16{self.h_bias};
                self.r0 = try self.rig.input(std.mem.sliceAsBytes(raw_h));
                self.r1 = try self.rig.input(std.mem.sliceAsBytes(w1));
                self.r2 = try self.rig.input(std.mem.sliceAsBytes(toks));
                self.r3 = try self.rig.input(std.mem.sliceAsBytes(pw));
                self.r4 = try self.rig.input(std.mem.sliceAsBytes(&bias_arr));
                self.o0 = try self.rig.output(B * 4);
                self.o1 = try self.rig.output(B * 4);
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
            .markov_s1 => {
                const V: u32 = @intCast(self.shape.n);
                const chunks: u32 = (V + 255) / 256;
                const mp = MarkovParams{ .vocab = V, .rank = @intCast(self.shape.k), .chunks = chunks, .prev_slot = 0, .out_slot = 1, .write_logits = 1 };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.r2.buf, self.r2.off, 2);
                e.setBuffer(self.r3.buf, self.r3.off, 3);
                e.setBuffer(self.o0.buf, self.o0.off, 4);
                e.setBuffer(self.sc0.buf, self.sc0.off, 5);
                e.setBuffer(self.sc1.buf, self.sc1.off, 6);
                e.setValue(mp, 7);
                e.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(128, 1, 1));
            },
            .markov_s2 => {
                const mp = MarkovParams{ .vocab = 0, .rank = 0, .chunks = @intCast(self.shape.k), .prev_slot = 0, .out_slot = 0, .write_logits = 0 };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.o0.buf, self.o0.off, 2);
                e.setBuffer(self.o0.buf, self.o0.off + 4, 3);
                e.setValue(mp, 4);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .conf_head => {
                const cp = ConfParams{ .block_size = @intCast(self.shape.rows), .hidden = @intCast(self.shape.k), .rank = @intCast(self.shape.n), .with_markov = 1 };
                e.setBuffer(self.r0.buf, self.r0.off, 0);
                e.setBuffer(self.r1.buf, self.r1.off, 1);
                e.setBuffer(self.r2.buf, self.r2.off, 2);
                e.setBuffer(self.r3.buf, self.r3.off, 3);
                e.setBuffer(self.r4.buf, self.r4.off, 4);
                e.setBuffer(self.o0.buf, self.o0.off, 5);
                e.setBuffer(self.o1.buf, self.o1.off, 6);
                e.setValue(cp, 7);
                e.dispatchGroups(mtl.Size.of(1, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        return switch (self.kind) {
            .markov_s1 => self.shape.n,
            .markov_s2 => 8,
            .conf_head => self.shape.rows * 2,
        };
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        switch (self.kind) {
            .markov_s1 => {
                const base = self.h_base.?;
                const w1 = self.h_w1.?;
                const w2 = self.h_w2.?;
                const prev = self.h_toks.?[0];
                const R = self.shape.k;
                for (0..self.shape.n) |v| {
                    var sum: f64 = 0;
                    var abs_s: f64 = @abs(c.fromBf16(base[v]));
                    for (0..R) |k| {
                        const term = c.fromBf16(w2[v * R + k]) * c.fromBf16(w1[prev * R + k]);
                        sum += term;
                        abs_s += @abs(term);
                    }
                    want[v] = c.fromBf16(base[v]) + sum;
                    mag[v] = abs_s;
                }
            },
            .markov_s2 => @memset(want, 0),
            .conf_head => {
                const raw_h = self.h_base.?;
                const w1 = self.h_w1.?;
                const pw = self.h_w2.?;
                const toks = self.h_toks.?;
                const B = self.shape.rows;
                const R = self.shape.n;
                const H = self.shape.k;
                const bias: f64 = c.fromBf16(self.h_bias);
                for (0..B) |row| {
                    var sum: f64 = 0;
                    var abs_s: f64 = @abs(bias);
                    for (0..H) |k| {
                        const term = c.fromBf16(raw_h[row * H + k]) * c.fromBf16(pw[k]);
                        sum += term;
                        abs_s += @abs(term);
                    }
                    const pt = toks[row];
                    for (0..R) |r| {
                        const term = c.fromBf16(w1[pt * R + r]) * c.fromBf16(pw[H + r]);
                        sum += term;
                        abs_s += @abs(term);
                    }
                    const raw = sum + bias;
                    const prob: f64 = if (raw >= 0.0) 1.0 / (1.0 + @exp(-raw)) else @exp(raw) / (1.0 + @exp(raw));
                    want[row] = raw;
                    mag[row] = abs_s;
                    want[B + row] = prob;
                    mag[B + row] = abs_s;
                }
            },
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (self.kind) {
            .markov_s1 => {
                const base = self.h_base.?;
                const w1 = self.h_w1.?;
                const w2 = self.h_w2.?;
                const prev = self.h_toks.?[0];
                const R = self.shape.k;
                const t = try self.a.alloc(f64, R);
                defer self.a.free(t);
                for (0..self.shape.n) |v| {
                    for (0..R) |k| t[k] = c.fromBf16(w2[v * R + k]) * c.fromBf16(w1[prev * R + k]);
                    out[v] = c.fromBf16(base[v]) + rows_mod.sumIn(acc, order, t);
                }
            },
            .conf_head => {
                const raw_h = self.h_base.?;
                const pw = self.h_w2.?;
                const B = self.shape.rows;
                const H = self.shape.k;
                const t = try self.a.alloc(f64, H);
                defer self.a.free(t);
                for (0..B) |row| {
                    for (0..H) |k| t[k] = c.fromBf16(raw_h[row * H + k]) * c.fromBf16(pw[k]);
                    const raw = rows_mod.sumIn(acc, order, t) + c.fromBf16(self.h_bias);
                    out[row] = raw;
                    out[B + row] = if (raw >= 0.0) 1.0 / (1.0 + @exp(-raw)) else @exp(raw) / (1.0 + @exp(raw));
                }
            },
            .markov_s2 => unreachable,
        }
    }

    pub fn check(self: *Probe, _: g.Gate) !?[]const u8 {
        const vals = self.h_cvals.?;
        const idxs = self.h_cidxs.?;
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (vals, idxs) |cv, ci| {
            if (cv > best_v or (cv == best_v and ci < best_i)) {
                best_v = cv;
                best_i = ci;
            }
        }
        const bytes = self.rig.bytes(self.o0, 8);
        const got_i = std.mem.readInt(u32, bytes[0..4], .little);
        const got_v: f32 = @bitCast(std.mem.readInt(u32, bytes[4..8], .little));
        if (got_i != best_i or @as(u32, @bitCast(got_v)) != @as(u32, @bitCast(best_v))) {
            return std.fmt.bufPrint(&self.msg, "got (id={d}, val={d}) want (id={d}, val={d})", .{ got_i, got_v, best_i, best_v }) catch "markov_s2 mismatch";
        }
        return null;
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .markov_s1, .mut = .none },
        .{ .kind = .markov_s1, .mut = .s1_drop_bias },
        .{ .kind = .markov_s2, .mut = .none },
        .{ .kind = .markov_s2, .mut = .s2_high_tie },
        .{ .kind = .conf_head, .mut = .none },
        .{ .kind = .conf_head, .mut = .conf_drop_bias },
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
