//! Each grouped projection role: independent float64 sums, replacement bits, and controls for both tile heights.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const row = @import("metal_dsv41_exl3_row.zig");
const rig_ = @import("rig.zig");
const cases = @import("exl3_moe_cases.zig");
const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const moe = tf.exl3_tensorops_moe;
const base = "dsv41 exl3 tensorops moe projection ";
const Control = enum { none, nonfinite, guard, h5, tail, sums };

pub const Variant = struct { halves: u16 = 5, role: cases.Kind, bm32: bool, sgmm64: bool = false, unaligned: bool = false, ctl: Control = .none };

const sgmm_tiles = [_]c.Shape{
    cases.sh(49, 128, 5120), cases.sh(63, 256, 2304), cases.sh(64, 128, 512),
    cases.sh(65, 256, 256),  cases.sh(113, 256, 256), cases.sh(128, 256, 256),
};
pub const sgmm_source = "#define TF_EXL3_SGMM_MOE 1\n" ++ sources.core_exl3_tensorops_moe;

/// Run the original BM64 K loop on the same descriptors, rotated rows and tile plan.
pub fn stagedSource(a: std.mem.Allocator) ![]u8 {
    const guard = "if (H == 5u && BM == 32 && fast && is_mcg)";
    if (std.mem.count(u8, sgmm_source, guard) != 1) return error.ControlNotPlanted;
    return std.mem.replaceOwned(u8, a, sgmm_source, guard, "if (false)");
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = .mul1 }, name);
    if (v.sgmm64) {
        s.served = &sgmm_tiles;
        s.tiles[0] = .{ .size = 64, .min = 49 };
        s.replaces = "staged H5 MCG BM64 SGMM on identical rows";
        s.nan = .{ .stated = "identical non-finite bytes to staged SGMM" };
        return s;
    }
    s.served = if (v.role == .down) (if (v.bm32) &down32 else &down16) else (if (v.bm32) &up32 else &up16);
    s.tiles[0] = .{ .size = if (v.bm32) 32 else 8, .min = 1 };
    s.replaces = "tf_exl3_matmul_hoisted on identical h5 projection rows";
    return s;
}

const up16 = [_]c.Shape{ cases.sh(8, 256, 512), cases.sh(15, 384, 256) };
const up32 = [_]c.Shape{ cases.sh(17, 256, 512), cases.sh(31, 384, 256), cases.sh(33, 256, 512) };
const down16 = [_]c.Shape{ cases.sh(8, 512, 256), cases.sh(15, 256, 384) };
const down32 = [_]c.Shape{ cases.sh(17, 512, 256), cases.sh(31, 256, 384), cases.sh(33, 512, 256) };

pub fn controlSource(a: std.mem.Allocator, ctl: Control) ![]u8 {
    const from, const to = switch (ctl) {
        .none => return a.dupe(u8, sources.core_exl3_tensorops_moe),
        .nonfinite => .{ "  tf_exl3_to_moe_hadamard(v, lane);", "  for (uint q = 0u; q < 4u; ++q) if (!isfinite(v[q])) v[q] = 0.0f;\n  tf_exl3_to_moe_hadamard(v, lane);" },
        .guard => .{ "\n      y[ulong(slot) * a.y_stride + n] = Y(out);", "\n      y[ulong(slot) * a.y_stride + n] = Y(out);\n      if (slot == 0u && n == 0u) y[-1] = Y(0.0f);" },
        .sums => .{ "op.run(sA, tB, cT);", "op.run(sA, tB, cT);\n      for (ushort i = 0u; i < 2u * uint(BM); ++i) cT[i] = float(half(cT[i]));" },
        .h5 => .{ "(5u * M + 4u + (M & 1u))", "(4u * M + 4u + (M & 1u))" },
        .tail => .{ "if (r >= tile.tile_rows) continue;", "if (r >= tile.tile_rows || r == 16u) continue;" },
    };
    if (std.mem.count(u8, sources.core_exl3_tensorops_moe, from) != 1) return error.ControlNotPlanted;
    return std.mem.replaceOwned(u8, a, sources.core_exl3_tensorops_moe, from, to);
}

pub const Proj = struct {
    inner: *row.Proj,
    rig: *rig_.Rig,
    pipes: moe.Pipelines,
    staged: ?moe.Pipelines = null,
    v: Variant,
    name: []const u8,
    desc: rig_.Ref = undefined,
    ids: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const p = try a.create(row.Proj);
        errdefer a.destroy(p);
        p.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = if (v.sgmm64) .mcg else .mul1 }, name);
        errdefer p.deinit();
        if (v.sgmm64) {
            const src = try stagedSource(a);
            defer a.free(src);
            var staged = try moe.Pipelines.loadSource(device, src);
            errdefer staged.deinit();
            return .{ .inner = p, .rig = &p.rig, .v = v, .name = name, .pipes = try moe.Pipelines.loadSgmm(device), .staged = staged };
        }
        const src = try controlSource(a, v.ctl);
        defer a.free(src);
        return .{ .inner = p, .rig = &p.rig, .v = v, .name = name, .pipes = try moe.Pipelines.loadSource(device, src) };
    }

    pub fn deinit(p: *Proj) void {
        const a = p.inner.a;
        if (p.staged) |*staged| staged.deinit();
        p.pipes.deinit();
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *Proj, requested: c.Shape, fill: g.Fill, seed: u64) !bool {
        var shape = requested;
        if (p.v.sgmm64) shape.rows = @max(49, shape.rows) else if (p.v.bm32) shape.rows = @max(17, shape.rows) else if (shape.rows >= 16) return false;
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (p.v.unaligned) {
            const bytes = std.mem.sliceAsBytes(p.inner.words);
            const padded = try p.inner.a.alloc(u8, bytes.len + 2);
            defer p.inner.a.free(padded);
            @memset(padded, 0);
            @memcpy(padded[2..], bytes);
            const buf = try p.rig.input(padded);
            p.inner.m.trellis = .{ .buffer = buf.buf, .offset = buf.off + 2 };
        }
        const d = try ex.descriptor(p.inner.m);
        p.desc = try p.rig.input(std.mem.asBytes(&d));
        const ids = try p.inner.a.alloc(u32, shape.rows);
        defer p.inner.a.free(ids);
        @memset(ids, 0);
        p.ids = try p.rig.input(std.mem.sliceAsBytes(ids));
        return true;
    }

    fn view(r: rig_.Ref) ex.View {
        return .{ .buffer = r.buf, .offset = r.off };
    }

    // Force the wide plan with one expert. A production launch enters it above 12,288 slots.
    fn runWide(p: *Proj, pipes: *const moe.Pipelines, out: rig_.Ref) !void {
        const s = p.inner.shape;
        const pass = p.rig.begin();
        ex.useMatrix(pass.e, p.inner.m);
        moe.encodeProjectionWithPlan(pipes, pass.e, view(p.desc), view(p.ids), view(p.inner.x), view(out), @intCast(s.rows), 1, 1, @intCast(s.k), @intCast(s.n), s.k, 0, 64, false);
        try p.rig.finish(pass);
    }

    pub fn run(p: *Proj) !void {
        if (p.v.sgmm64) return p.runWide(&p.pipes, p.inner.y);
        const s = p.inner.shape;
        const pass = p.rig.begin();
        ex.useMatrix(pass.e, p.inner.m);
        moe.encodeProjection(&p.pipes, pass.e, view(p.desc), view(p.ids), view(p.inner.x), view(p.inner.y), @intCast(s.rows), 1, 1, @intCast(s.k), @intCast(s.n), s.k, @intFromBool(p.v.role == .down));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.inner.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.inner.simulate(acc, order, out);
    }

    pub fn replaced(p: *Proj) ![]const u8 {
        if (p.staged) |*pipes| {
            try p.runWide(pipes, p.inner.yb);
            return p.rig.bytes(p.inner.yb, p.count() * 2);
        }
        return p.inner.replaced();
    }

    pub fn check(p: *Proj, at: g.Gate) !?[]const u8 {
        if (p.v.sgmm64) {
            const got = try p.rig.outputBytes();
            if (!std.mem.eql(u8, got, try p.replaced())) return "non-finite bytes differ from staged BM64";
            for (0..p.count()) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
            return "missing non-finite outputs";
        }
        return p.inner.check(at);
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = switch (p.v.ctl) {
            .none => null,
            .nonfinite => .nonfinite,
            .guard => .repeat,
            .h5, .tail => .shapes,
            .sums => .sums,
        } };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        try s.add(device, queue, kernels, only, .{ .role = .gate, .bm32 = true, .sgmm64 = true }, "dsv41 exl3 sgmm moe tf_exl3_to_moe_h5_bm64m");
        inline for (.{ false, true }) |bm32| inline for (.{ cases.Kind.gate, .up, .down }) |role| inline for (.{ false, true }) |unaligned| {
            const name = base ++ @tagName(role) ++ (if (bm32) " BM32" else " BM16") ++ (if (unaligned) " two-byte aligned" else " aligned");
            try s.add(device, queue, kernels, only, .{ .role = role, .bm32 = bm32, .unaligned = unaligned }, name);
        };
        inline for (.{ 4, 6, 8, 10, 12 }) |halves| {
            const name = std.fmt.comptimePrint("{s}h{d} BM32 accumulator", .{ base, halves });
            try s.add(device, queue, kernels, only, .{ .halves = halves, .role = .gate, .bm32 = true }, name);
        }
        inline for (.{ Control.nonfinite, .guard, .h5, .tail, .sums }) |ctl| inline for (.{ false, true }) |bm32| {
            if (ctl == .tail and !bm32) continue;
            const name = base ++ "control " ++ @tagName(ctl) ++ (if (bm32) " BM32" else " BM16");
            try s.add(device, queue, kernels, only, .{ .role = .gate, .bm32 = bm32, .ctl = ctl }, name);
        };
        return s;
    }

    fn add(s: *Suite, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8, v: Variant, name: []const u8) !void {
        if (only) |text| if (std.mem.indexOf(u8, name, text) == null) return;
        const p = try s.a.create(Proj);
        errdefer s.a.destroy(p);
        p.* = try Proj.init(s.a, device, queue, v, name);
        errdefer p.deinit();
        try contract.register(s.a, &s.probes, kernels, p, p.kernel());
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
