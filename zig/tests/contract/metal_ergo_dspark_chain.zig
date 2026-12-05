//! Metal kernel contract probes for Markov s1+s2 greedy/logits chaining and fused residual RMSNorm (add_res=1).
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

const RmsParams = extern struct { rows: u32, hidden: u32, add_res: u32, eps: f32 };

pub const Kind = enum {
    markov_chain,
    rms_res,
};

pub const Mutation = enum {
    none,
    s1_const_idx,
    s1_corrupt_val,
    rms_skip_res_wb,
    rms_drop_res_add,
};

const chain_rule = "s1 chunk (val, idx) matches host reference in both write_logits modes and chains directly into s2; NaN loses finite comparisons";
const rms_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";

fn chainDepth(s: c.Shape) usize {
    return s.k + 12;
}

fn rmsDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 10;
}

fn specFor(kind: Kind, mut: Mutation) c.Spec {
    return switch (kind) {
        .markov_chain => .{
            .name = switch (mut) {
                .none => "metal ergo dspark core dspark_markov_step_s1 greedy+chain",
                .s1_const_idx => "control: metal ergo dspark markov_s1 constant chunk_idx 0",
                .s1_corrupt_val => "control: metal ergo dspark markov_s1 corrupt chunk_val",
                else => unreachable,
            },
            .accum = .none,
            .depth = chainDepth,
            .ops = 4,
            .out = .raw,
            .nan = .{ .stated = chain_rule },
            .served = &.{
                .{ .rows = 1, .n = 515, .k = 256 },
                .{ .rows = 1, .n = 771, .k = 256 },
                .{ .rows = 1, .n = 257, .k = 32 },
                .{ .rows = 1, .n = 513, .k = 32 },
            },
        },
        .rms_res => .{
            .name = switch (mut) {
                .none => "metal ergo dspark core dspark_rms_norm_bf16 add_res=1",
                .rms_skip_res_wb => "control: metal ergo dspark rms_norm add_res skips res writeback",
                .rms_drop_res_add => "control: metal ergo dspark rms_norm add_res ignores incoming res",
                else => unreachable,
            },
            .accum = .f32,
            .depth = rmsDepth,
            .ops = 8,
            .mids = 1,
            .out = .bf16,
            .served = &.{
                .{ .rows = 8, .n = 1, .k = 1024 },
                .{ .rows = 8, .n = 1, .k = 4096 },
                .{ .rows = 8, .n = 1, .k = 256 },
                .{ .rows = 8, .n = 1, .k = 8192 },
            },
            .sums = .{ .bf16 = 0, .why = rms_why },
        },
    };
}

fn mutatedSource(a: std.mem.Allocator, mut: Mutation) ![]const u8 {
    const base = mlx_k.dspark_ergo;
    if (mut == .none) return base;
    const Edit = struct { from: []const u8, to: []const u8 };
    const e: Edit = switch (mut) {
        .none => unreachable,
        .s1_const_idx => .{ .from = "chunk_idxs[grp] = bi;", .to = "chunk_idxs[grp] = 0u;" },
        .s1_corrupt_val => .{ .from = "chunk_vals[grp] = bv;", .to = "chunk_vals[grp] = bv - 1.0f;" },
        .rms_skip_res_wb => .{ .from = "r4[i] = summed;", .to = "(void)summed;" },
        .rms_drop_res_add => .{
            .from = "vec<bfloat, 4> summed = vec<bfloat, 4>(float4(r4[i]) + float4(s4[i]));",
            .to = "vec<bfloat, 4> summed = vec<bfloat, 4>(float4(s4[i]));",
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
    pipe2: ?mtl.Pipeline = null,
    v: g.VTable,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    h_a: ?[]u16 = null,
    h_b: ?[]u16 = null,
    h_c: ?[]u16 = null,
    h_toks: ?[]u32 = null,
    r0: rig_.Ref = undefined,
    r1: rig_.Ref = undefined,
    r2: rig_.Ref = undefined,
    r3: rig_.Ref = undefined,
    o0: rig_.Ref = undefined,
    o1: rig_.Ref = undefined,
    o2: rig_.Ref = undefined,
    o3: rig_.Ref = undefined,
    o4: rig_.Ref = undefined,
    o5: rig_.Ref = undefined,
    o6: rig_.Ref = undefined,
    o7: rig_.Ref = undefined,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, mut: Mutation) !Probe {
        const src = try mutatedSource(a, mut);
        defer if (mut != .none) a.free(src);
        const sym = if (kind == .markov_chain) "dspark_markov_step_s1" else "dspark_rms_norm_bf16";
        const pipe = try rig_.pipeline(device, src, sym);
        errdefer pipe.deinit();
        var pipe2: ?mtl.Pipeline = null;
        if (kind == .markov_chain) {
            pipe2 = try rig_.pipeline(device, mlx_k.dspark_ergo, "dspark_markov_step_s2");
        }
        var v = g.hooks(Probe);
        if (kind == .markov_chain) {
            v.simulate = null;
        } else {
            v.check = null;
        }
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .mut = mut, .pipe = pipe, .pipe2 = pipe2, .v = v };
    }

    fn drop(self: *Probe) void {
        if (self.h_a) |b| self.a.free(b);
        if (self.h_b) |b| self.a.free(b);
        if (self.h_c) |b| self.a.free(b);
        if (self.h_toks) |b| self.a.free(b);
        self.h_a = null;
        self.h_b = null;
        self.h_c = null;
        self.h_toks = null;
    }

    pub fn deinit(self: *Probe) void {
        self.drop();
        self.rig.deinit();
        if (self.pipe2) |p2| p2.deinit();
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

        if (self.kind == .markov_chain) {
            const V = shape.n;
            const R = shape.k;
            const chunks = (V + 255) / 256;
            const base = try self.a.alloc(u16, V);
            const w1 = try self.a.alloc(u16, 4 * R);
            const w2 = try self.a.alloc(u16, V * R);
            const toks = try self.a.alloc(u32, 4);
            self.h_a = base;
            self.h_b = w1;
            self.h_c = w2;
            self.h_toks = toks;
            @memset(toks, 0);
            toks[0] = 2;

            for (base) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (w1) |*v| v.* = c.toBf16(rng.float(f32) * 0.25 - 0.125);
            for (w2) |*v| v.* = c.toBf16(rng.float(f32) * 0.25 - 0.125);

            // Plant deterministic winners and ties: partial final chunk winner or cross-chunk + within-chunk ties.
            const zero = c.toBf16(0.0);
            if (fill == .nonfinite) {
                base[0] = nan;
                if (V > 1) base[1] = ninf;
                const win = V - 1;
                base[win] = c.toBf16(24.0);
                @memset(w2[win * R ..][0..R], zero);
            } else if (V == 771) {
                // Exact tie within chunk 1 (300 vs 305) AND across chunks (chunk 1 id 300 vs partial chunk 3 id 770).
                for ([_]usize{ 300, 305, 770 }) |vi| {
                    base[vi] = c.toBf16(32.0);
                    @memset(w2[vi * R ..][0..R], zero);
                }
            } else if (V == 513) {
                // Exact cross-chunk tie on scalar rank path: chunk 0 (id 10) vs partial chunk 2 (id 512).
                for ([_]usize{ 10, 512 }) |vi| {
                    base[vi] = c.toBf16(32.0);
                    @memset(w2[vi * R ..][0..R], zero);
                }
            } else {
                // Winner in partial final chunk (V - 1) plus a within-chunk lower-id tie in chunk 0 (17 vs 19).
                for ([_]usize{ 17, 19 }) |vi| if (vi < V) {
                    base[vi] = c.toBf16(16.0);
                    @memset(w2[vi * R ..][0..R], zero);
                };
                const win = V - 1;
                base[win] = c.toBf16(32.0);
                @memset(w2[win * R ..][0..R], zero);
            }

            self.r0 = try self.rig.input(std.mem.sliceAsBytes(base));
            self.r1 = try self.rig.input(std.mem.sliceAsBytes(w1));
            self.r2 = try self.rig.input(std.mem.sliceAsBytes(w2));
            self.r3 = try self.rig.input(std.mem.sliceAsBytes(toks));
            // Pass A (write_logits=1): o0=logits1, o1=cvals1, o2=cidxs1, o3=s2_out1 (8B)
            self.o0 = try self.rig.output(V * 4);
            self.o1 = try self.rig.output(chunks * 4);
            self.o2 = try self.rig.output(chunks * 4);
            self.o3 = try self.rig.output(8);
            // Pass B (write_logits=0): o4=logits0 (must stay 0x5A), o5=cvals0, o6=cidxs0, o7=s2_out0 (8B)
            self.o4 = try self.rig.output(V * 4);
            self.o5 = try self.rig.output(chunks * 4);
            self.o6 = try self.rig.output(chunks * 4);
            self.o7 = try self.rig.output(8);
        } else {
            const n = shape.rows * shape.k;
            const src = try self.a.alloc(u16, n);
            const res = try self.a.alloc(u16, n);
            const w = try self.a.alloc(u16, shape.k);
            self.h_a = src;
            self.h_b = res;
            self.h_c = w;
            if (fill == .stress) {
                @memset(src, c.toBf16(2.0));
                @memset(res, c.toBf16(2.0));
                @memset(w, c.toBf16(1.0));
            } else {
                for (src) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (res) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (w) |*v| v.* = c.toBf16(0.5 + rng.float(f32));
                if (fill == .nonfinite) {
                    src[0] = nan;
                    if (shape.rows > 1) res[shape.k + 1] = inf;
                    if (shape.rows > 2) src[2 * shape.k + 2] = ninf;
                }
            }
            self.r0 = try self.rig.input(std.mem.sliceAsBytes(src));
            self.r1 = try self.rig.input(std.mem.sliceAsBytes(w));
            self.r2 = try self.rig.input(std.mem.sliceAsBytes(res));
            self.o0 = try self.rig.output(n * 2); // normalized output
            self.o1 = try self.rig.output(n * 2); // updated residual output
        }
        self.shape = shape;
        return true;
    }

    pub fn run(self: *Probe) !void {
        if (self.kind == .markov_chain) {
            const V: u32 = @intCast(self.shape.n);
            const R: u32 = @intCast(self.shape.k);
            const chunks: u32 = (V + 255) / 256;
            @memset(self.rig.bytes(self.o4, self.shape.n * 4), 0x5A);

            const p = self.rig.begin();
            const e = p.e;
            // Pass A: write_logits = 1, then chain directly into s2.
            const mp1 = MarkovParams{ .vocab = V, .rank = R, .chunks = chunks, .prev_slot = 0, .out_slot = 0, .write_logits = 1 };
            e.setPipeline(self.pipe);
            e.setBuffer(self.r0.buf, self.r0.off, 0);
            e.setBuffer(self.r1.buf, self.r1.off, 1);
            e.setBuffer(self.r2.buf, self.r2.off, 2);
            e.setBuffer(self.r3.buf, self.r3.off, 3);
            e.setBuffer(self.o0.buf, self.o0.off, 4);
            e.setBuffer(self.o1.buf, self.o1.off, 5);
            e.setBuffer(self.o2.buf, self.o2.off, 6);
            e.setValue(mp1, 7);
            e.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(self.pipe2.?);
            e.setBuffer(self.o1.buf, self.o1.off, 0);
            e.setBuffer(self.o2.buf, self.o2.off, 1);
            e.setBuffer(self.o3.buf, self.o3.off, 2);
            e.setBuffer(self.o3.buf, self.o3.off + 4, 3);
            e.setValue(mp1, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

            // Pass B: write_logits = 0 (greedy), then chain directly into s2.
            const mp0 = MarkovParams{ .vocab = V, .rank = R, .chunks = chunks, .prev_slot = 0, .out_slot = 0, .write_logits = 0 };
            e.setPipeline(self.pipe);
            e.setBuffer(self.r0.buf, self.r0.off, 0);
            e.setBuffer(self.r1.buf, self.r1.off, 1);
            e.setBuffer(self.r2.buf, self.r2.off, 2);
            e.setBuffer(self.r3.buf, self.r3.off, 3);
            e.setBuffer(self.o4.buf, self.o4.off, 4);
            e.setBuffer(self.o5.buf, self.o5.off, 5);
            e.setBuffer(self.o6.buf, self.o6.off, 6);
            e.setValue(mp0, 7);
            e.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(self.pipe2.?);
            e.setBuffer(self.o5.buf, self.o5.off, 0);
            e.setBuffer(self.o6.buf, self.o6.off, 1);
            e.setBuffer(self.o7.buf, self.o7.off, 2);
            e.setBuffer(self.o7.buf, self.o7.off + 4, 3);
            e.setValue(mp0, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            try self.rig.finish(p);
            return;
        }

        const n_bytes = self.shape.rows * self.shape.k * 2;
        @memcpy(self.rig.bytes(self.o1, n_bytes), std.mem.sliceAsBytes(self.h_b.?));
        const p = self.rig.begin();
        const e = p.e;
        const rp = RmsParams{ .rows = @intCast(self.shape.rows), .hidden = @intCast(self.shape.k), .add_res = 1, .eps = 1e-12 };
        e.setPipeline(self.pipe);
        e.setBuffer(self.r0.buf, self.r0.off, 0);
        e.setBuffer(self.o1.buf, self.o1.off, 1);
        e.setBuffer(self.r1.buf, self.r1.off, 2);
        e.setBuffer(self.o0.buf, self.o0.off, 3);
        e.setValue(rp, 4);
        e.dispatchGroups(mtl.Size.of(1, self.shape.rows, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(p);
    }

    pub fn count(self: *Probe) usize {
        if (self.kind == .markov_chain) {
            const chunks = (self.shape.n + 255) / 256;
            return 2 * (self.shape.n * 4 + chunks * 8 + 8);
        }
        return 2 * self.shape.rows * self.shape.k;
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
        if (self.kind == .markov_chain) return;
        const src = self.h_a.?;
        const res = self.h_b.?;
        const w = self.h_c.?;
        const H = self.shape.k;
        const n = self.shape.rows * H;
        for (0..self.shape.rows) |r| {
            var sq: f64 = 0;
            for (0..H) |col| {
                const raw = c.fromBf16(res[r * H + col]) + c.fromBf16(src[r * H + col]);
                want[n + r * H + col] = raw;
                mag[n + r * H + col] = @abs(c.fromBf16(res[r * H + col])) + @abs(c.fromBf16(src[r * H + col]));
                const s: f64 = c.fromBf16(c.toBf16(@floatCast(raw)));
                sq += s * s;
            }
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(H)) + 1e-12);
            for (0..H) |col| {
                const raw = c.fromBf16(res[r * H + col]) + c.fromBf16(src[r * H + col]);
                const s: f64 = c.fromBf16(c.toBf16(@floatCast(raw)));
                const out_v = s * inv * c.fromBf16(w[col]);
                want[r * H + col] = out_v;
                mag[r * H + col] = @abs(out_v);
            }
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const src = self.h_a.?;
        const res = self.h_b.?;
        const w = self.h_c.?;
        const H = self.shape.k;
        const n = self.shape.rows * H;
        const sq_terms = try self.a.alloc(f64, H);
        defer self.a.free(sq_terms);
        for (0..self.shape.rows) |r| {
            for (0..H) |col| {
                const raw = c.fromBf16(res[r * H + col]) + c.fromBf16(src[r * H + col]);
                out[n + r * H + col] = raw;
                const s: f64 = c.fromBf16(c.toBf16(@floatCast(raw)));
                sq_terms[col] = s * s;
            }
            const sq = rows_mod.sumIn(acc, order, sq_terms);
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(H)) + 1e-12);
            for (0..H) |col| {
                const raw = c.fromBf16(res[r * H + col]) + c.fromBf16(src[r * H + col]);
                const s: f64 = c.fromBf16(c.toBf16(@floatCast(raw)));
                out[r * H + col] = s * inv * c.fromBf16(w[col]);
            }
        }
    }

    pub fn check(self: *Probe, _: g.Gate) !?[]const u8 {
        const V = self.shape.n;
        const R = self.shape.k;
        const chunks = (V + 255) / 256;
        const base = self.h_a.?;
        const w1 = self.h_b.?;
        const w2 = self.h_c.?;
        const prev = self.h_toks.?[0];

        // Pass B (write_logits=0) must leave sentinel logits untouched and match Pass A chunk/s2 bytes identically.
        const l0 = self.rig.bytes(self.o4, V * 4);
        for (l0, 0..) |b, i| if (b != 0x5A) {
            return std.fmt.bufPrint(&self.msg, "write_logits=0 wrote byte {d} (0x{x})", .{ i, b }) catch "write_logits=0 wrote";
        };
        const cv1 = self.rig.bytes(self.o1, chunks * 4);
        const ci1 = self.rig.bytes(self.o2, chunks * 4);
        const s2_1 = self.rig.bytes(self.o3, 8);
        const cv0 = self.rig.bytes(self.o5, chunks * 4);
        const ci0 = self.rig.bytes(self.o6, chunks * 4);
        const s2_0 = self.rig.bytes(self.o7, 8);
        if (!std.mem.eql(u8, cv1, cv0) or !std.mem.eql(u8, ci1, ci0) or !std.mem.eql(u8, s2_1, s2_0)) {
            return "write_logits=0 and write_logits=1 chunk or stage-2 outputs differ";
        }

        const allow_f = c.gamma(@floatFromInt(R + 12), 0x1p-24);
        var glob_v: f64 = -std.math.inf(f64);
        var glob_i: u32 = 0;
        var glob_allow: f64 = 0;

        for (0..chunks) |ci| {
            const v0 = ci * 256;
            const v1 = @min(V, v0 + 256);
            var best_v: f64 = -std.math.inf(f64);
            var best_i: u32 = 0;
            var best_mag: f64 = 0;
            for (v0..v1) |v| {
                var sum: f64 = 0;
                var abs_s: f64 = @abs(c.fromBf16(base[v]));
                for (0..R) |k| {
                    const term = c.fromBf16(w2[v * R + k]) * c.fromBf16(w1[prev * R + k]);
                    sum += term;
                    abs_s += @abs(term);
                }
                const sc = c.fromBf16(base[v]) + sum;
                if (sc > best_v or (sc == best_v and @as(u32, @intCast(v)) < best_i)) {
                    best_v = sc;
                    best_i = @intCast(v);
                    best_mag = abs_s;
                }
            }
            const got_v: f32 = @bitCast(std.mem.readInt(u32, cv1[ci * 4 ..][0..4], .little));
            const got_i = std.mem.readInt(u32, ci1[ci * 4 ..][0..4], .little);
            const allow = allow_f * best_mag + 8 * 0x1p-24 * @abs(best_v) + 0x1p-149;
            if (got_i != best_i or !std.math.isFinite(got_v) or @abs(@as(f64, got_v) - best_v) > allow) {
                return std.fmt.bufPrint(&self.msg, "chunk {d}: got (id={d}, val={e:.5}) want (id={d}, val={e:.5})", .{ ci, got_i, got_v, best_i, best_v }) catch "chunk mismatch";
            }
            if (best_v > glob_v or (best_v == glob_v and best_i < glob_i)) {
                glob_v = best_v;
                glob_i = best_i;
                glob_allow = allow;
            }
        }

        const out_i = std.mem.readInt(u32, s2_1[0..4], .little);
        const out_v: f32 = @bitCast(std.mem.readInt(u32, s2_1[4..8], .little));
        if (out_i != glob_i or !std.math.isFinite(out_v) or @abs(@as(f64, out_v) - glob_v) > glob_allow) {
            return std.fmt.bufPrint(&self.msg, "s2 chain: got (id={d}, val={e:.5}) want (id={d}, val={e:.5})", .{ out_i, out_v, glob_i, glob_v }) catch "s2 chain mismatch";
        }
        return null;
    }
};

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, list: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    const Entry = struct { kind: Kind, mut: Mutation };
    const entries = [_]Entry{
        .{ .kind = .markov_chain, .mut = .none },
        .{ .kind = .markov_chain, .mut = .s1_const_idx },
        .{ .kind = .markov_chain, .mut = .s1_corrupt_val },
        .{ .kind = .rms_res, .mut = .none },
        .{ .kind = .rms_res, .mut = .rms_skip_res_wb },
        .{ .kind = .rms_res, .mut = .rms_drop_res_add },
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
