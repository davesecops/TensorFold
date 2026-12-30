//! LQ26 served decode buckets and padded prompt tiles with one sparse correction per strip.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig = @import("rig.zig");
const lq = @import("tensorfold").dsv41_metal.experts_laneq3;
const source = @import("kernel_sources").dsv41.laneq2p6_routed;

fn depth(s: c.Shape) usize {
    return s.k + 1;
}

const Variant = struct {
    name: []const u8,
    bucket: usize,
    fused: bool,
    shapes: []const c.Shape,

    fn width(v: Variant) usize {
        return if (v.bucket == 4) 32 else @as(usize, 1) << @intCast(v.bucket);
    }
};

const variants = blk: {
    var list: [10]Variant = undefined;
    for ([_]bool{ true, false }, 0..) |fused, i| {
        const n = if (fused) 2304 else 5120;
        const k = if (fused) 5120 else 2304;
        for (0..5) |b| {
            const rows = if (b == 4) 32 else 1 << b;
            const op = if (fused) "w13" else "w2";
            const suffix = if (b == 4) "prefill_" ++ op ++ "_mma" else std.fmt.comptimePrint("{s}_r{d}", .{ op, rows });
            list[5 * i + b] = .{
                .name = "tf_dsv41_lq26_" ++ suffix,
                .bucket = b,
                .fused = fused,
                .shapes = &.{
                    .{ .rows = rows, .k = k, .n = n },
                    .{ .rows = if (b == 4) 11 else @max(1, rows - 1), .k = 128, .n = 128 },
                },
            };
        }
    }
    break :blk list;
};

const Probe = struct {
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    v: Variant,
    s: c.Shape = undefined,
    x: rig.Ref = undefined,
    data: rig.Ref = undefined,
    table: rig.Ref = undefined,
    tiles: rig.Ref = undefined,
    counts: rig.Ref = undefined,
    pairs: rig.Ref = undefined,
    weights: rig.Ref = undefined,
    y: rig.Ref = undefined,
    groups: usize = undefined,
    fill: g.Fill = undefined,
    parity: usize = undefined,

    const vt = g.hooks(Probe);

    fn kernel(p: *Probe, name: []const u8, control: bool) g.Kernel {
        return .{
            .spec = .{
                .name = name,
                .served = p.v.shapes,
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .tiles = .{ .{ .size = p.v.width() }, .{ .size = 32, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
                .nan = .{ .stated = "W2 propagates NaN and infinities. W13 clamps positive infinity and propagates nonfinite SwiGLU across 32 lanes." },
            },
            .ctx = p,
            .vt = &vt,
            .control = if (control) .shapes else null,
        };
    }

    // Code 10 has odd component 4. Tag 8 scales it by 1/4, giving unit weights on odd K.
    fn matrix(p: *Probe) !void {
        const slabs = p.s.n * p.s.k / 1024;
        const strips = p.s.n / 8;
        const bytes = try p.rig.a.alloc(u8, 336 * slabs + 4 * (2 * strips + 1));
        defer p.rig.a.free(bytes);
        const word = comptime blk: {
            var stream: u80 = 0;
            for (0..16) |_| stream = (stream << 5) | 10;
            break :blk stream;
        };
        for (0..32 * slabs) |i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], @truncate(word), .little);
            std.mem.writeInt(u16, bytes[256 * slabs + 2 * i ..][0..2], word >> 64, .little);
        }
        @memset(bytes[320 * slabs .. 336 * slabs], 0x88);
        const csr = std.mem.bytesAsSlice(u32, bytes[336 * slabs ..]);
        for (0..strips + 1) |i| csr[i] = @intCast(i);
        @memset(csr[strips + 1 ..], 0x3c000023);
        p.data = try p.rig.input(bytes);
        const addr = p.data.buf.gpuAddress() + p.data.off;
        const desc = [4]u64{ addr, addr + 256 * slabs, addr + 320 * slabs, addr + 336 * slabs };
        const expert = [3][4]u64{ desc, desc, desc };
        p.table = try p.rig.input(std.mem.asBytes(&expert));
    }

    fn first(p: *Probe, row: usize) f32 {
        if (p.fill == .nonfinite) switch (row) {
            0 => return std.math.nan(f32),
            1 => return std.math.inf(f32),
            2 => return -std.math.inf(f32),
            else => {},
        };
        return if ((row + p.parity) % 2 == 0) 1 else 2;
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 32 or s.k % 128 != 0 or s.n % 128 != 0) return false;
        p.rig.reset();
        p.s = s;
        p.fill = fill;
        p.parity = seed & 1;
        try p.matrix();
        const x = try p.rig.a.alloc(u16, s.k * s.rows);
        defer p.rig.a.free(x);
        @memset(x, 0);
        for (0..s.rows) |i| {
            const row = x[i * s.k ..];
            if (fill == .stress) {
                row[1] = c.toBf16(8192);
                row[3] = c.toBf16(1);
                row[17] = c.toBf16(-8192);
            } else {
                row[1] = c.toBf16(p.first(i));
                row[35] = c.toBf16(1);
            }
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const w = p.v.width();
        p.groups = (s.rows + w - 1) / w;
        var slots = std.mem.zeroes([32]lq.Slot);
        const tile = lq.MmaTile{ .expert_idx = 0, .out_base = 0, .num_hits = @intCast(s.rows) };
        var pairs: [32]u32 = undefined;
        const weights: [32]f32 = @splat(1);
        for (0..s.rows) |i| {
            pairs[i] = @intCast(i);
            if (p.v.bucket == 4) continue;
            const slot = &slots[i / w];
            slot.out_base = @intCast(i / w * w);
            slot.num_hits += 1;
            slot.token_ids[i % w] = @intCast(i);
            slot.weights[i % w] = 1;
        }
        p.tiles = try p.rig.input(if (p.v.bucket == 4) std.mem.asBytes(&tile) else std.mem.sliceAsBytes(slots[0..p.groups]));
        const counts: [5]u32 = @splat(@intCast(p.groups));
        p.counts = try p.rig.input(std.mem.asBytes(&counts));
        p.pairs = try p.rig.input(std.mem.sliceAsBytes(pairs[0..s.rows]));
        p.weights = try p.rig.input(std.mem.asBytes(&weights));
        p.y = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        e.useResource(p.data.buf, mtl.ResourceUsage.read);
        for ([_]rig.Ref{ p.x, p.table, p.tiles, p.counts }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        const b = p.v.bucket;
        const mma = b == 4;
        const gather = mma and p.v.fused;
        if (gather) {
            e.setBuffer(p.pairs.buf, p.pairs.off, 4);
            e.setBuffer(p.weights.buf, p.weights.off, 5);
        }
        e.setBuffer(p.y.buf, p.y.off, if (gather) 6 else 4);
        e.setValue([8]u32{ @intCast(p.s.n), @intCast(p.s.k), if (mma) 1 else @intCast(b), 0, @bitCast(@as(f32, 10)), 1, 0, 0 }, if (gather) 7 else 5);
        const threads = if (mma) 128 else if (p.v.fused) lq.w13_threads[b] else lq.w2_threads[b];
        e.dispatchGroups(mtl.Size.of(p.s.n / 32, p.groups, 1), mtl.Size.of(threads, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.s.rows * p.s.n;
    }

    fn result(p: *Probe, dot: f64) f64 {
        if (!p.v.fused) return dot;
        if (std.math.isNan(dot) or dot < 0) return std.math.nan(f64);
        // Exact E4M3 stores of BF16(SiLU(g) * g) on this fixture's five finite sums and +inf.
        if (dot >= 10) return 96;
        return ([_]f64{ 0, 0.75, 3.5, 9, 16 })[@intFromFloat(dot)];
    }

    fn expected(p: *Probe, i: usize) f64 {
        if (p.fill == .stress) return p.result(1);
        const base: f64 = p.first(i / p.s.n);
        return p.result(base + 1 + @as(f64, if (i % 8 == 0) 1 else 0));
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const out = try p.rig.outputBytes();
        for (0..p.count()) |i| {
            const got = c.read(.bf16, out, i);
            const want = p.expected(i);
            if (got != want and !(std.math.isNan(got) and std.math.isNan(want))) return "wrong LQ26 dense or corrected output";
        }
        return null;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*v, *m, i| {
            v.* = p.expected(i);
            m.* = if (p.fill == .stress) 16385 else @abs(v.*);
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        var terms: [5120]f64 = @splat(0);
        terms[1] = 8192;
        terms[3] = 1;
        terms[17] = -8192;
        @memset(out, p.result(contract.rows.sumIn(acc, order, terms[0..p.s.k])));
    }

    fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.pipe.deinit();
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const tag = "32.0f / 128.0f, -1.0f";
        if (std.mem.indexOf(u8, source, tag) == null) return error.ControlNotPlanted;
        const broken = try std.mem.replaceOwned(u8, a, source, tag, "0.0f, -1.0f");
        defer a.free(broken);
        inline for (variants) |v| {
            inline for (.{ false, true }) |control| {
                const name = "dsv41 laneq26 " ++ v.name ++ (if (control) " control zero tag 8" else "");
                if (only == null or std.mem.indexOf(u8, name, only.?) != null) {
                    const p = try a.create(Probe);
                    errdefer a.destroy(p);
                    p.* = .{
                        .v = v,
                        .pipe = try rig.pipeline(device, if (control) broken else source, v.name),
                        .rig = .{ .a = a, .device = device, .queue = queue },
                    };
                    errdefer p.deinit();
                    try contract.register(a, &s.probes, kernels, p, p.kernel(name, control));
                }
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
