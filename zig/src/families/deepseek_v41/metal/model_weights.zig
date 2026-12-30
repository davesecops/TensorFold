//! The whole release checkpoint for one Mac: every layer and the top tensors over mapped shards in one residency set.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const fp8_mma = @import("fp8_mma.zig");
const environment = @import("sys").environment;
const mapped = @import("mapped.zig");
const forward = @import("forward.zig");
const fsr_exl3 = @import("fsr_exl3.zig");
const Worker = @import("hetero.zig").Worker;

pub const Map = mapped.Map;

const GiB: u64 = 1 << 30;
const margin: u64 = 2 * GiB;
const headroom: u64 = 10 * GiB;

/// Largest safe residency limit: min(maxWorkingSet - 10 GiB, 92% RAM); null when weights + 2 GiB do not fit.
pub fn safeResidencyLimit(max_working_set: u64, total_ram: ?u64, weight_bytes: u64) ?u64 {
    if (max_working_set <= headroom) return null;
    const ram = total_ram orelse return null;
    const by_ram = std.math.mul(u64, ram, 92) catch return null;
    const limit = @min(max_working_set - headroom, by_ram / 100);
    if (limit <= margin or weight_bytes > limit - margin) return null;
    return limit;
}

fn gib(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / GiB;
}

/// What loading kept resident and how: shard bytes wrapped in place, bytes copied into arenas.
pub const Report = struct {
    shards: u32,
    /// whole-page bytes of the shard buffers in the residency set
    shard_bytes: u64,
    zero_copy_tensors: u64,
    zero_copy_bytes: u64,
    refused_tensors: u64,
    refused_bytes: u64,
    /// the layers' and top's own buffers: converted tensors, refused copies, the expert address tables
    arena_bytes: u64,
    /// LaneQ routed pack layers loaded via F_NOCACHE (`TF_DSV41_LANEQ_DIR`)
    laneq3_layers: u32 = 0,
    laneq3_bytes: u64 = 0,

    pub fn resident(r: Report) u64 {
        return r.shard_bytes + r.arena_bytes;
    }
};

pub const Model = struct {
    a: std.mem.Allocator,
    map: Map,
    top: weights.Top,
    layers: []weights.Layer,
    first_layer: u32 = 0,
    /// null when the weights exceed the load limit: they are then not kept wired between requests
    resident: ?mtl.resident.Resident,
    worker: ?*Worker = null,
    /// optional bounded SSD hot-expert trellis pool for hybrid EXL3 mode (TF_DSV41_EXL3_SSD_GIB)
    exl3_fsr: ?*fsr_exl3.Pool = null,

    /// Maps the shards `pack` holds and loads every layer; `limit` bounds the residency set (null: 70% of RAM).
    pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, limit: ?u64) !*Model {
        return loadRange(a, io, device, queue, pack, c, 0, limit);
    }

    /// Maps only the shards referenced by layers `first_layer..c.layers` plus top tensors (used by Metal tail stages).
    pub fn loadRange(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64) !*Model {
        const use_tfq6 = try @import("weights_tfq6.zig").detectActive(io, pack.dir, c, first_layer, pack.bound != null);
        return loadRangeWith(a, io, device, queue, pack, c, first_layer, limit, use_tfq6);
    }

    /// Same as `loadRange` using the caller's validated TFQ sidecar decision.
    pub fn loadRangeWith(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64, use_tfq6: bool) !*Model {
        return loadRangeHybrid(a, io, device, queue, pack, c, first_layer, limit, use_tfq6, null);
    }

    /// Same as `loadRangeWith`, copying native dense tensors and loading routed experts from `exl3_pack`.
    pub fn loadRangeHybrid(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64, use_tfq6: bool, exl3_pack: ?*const host.pack.Pack) !*Model {
        return loadRangeHybridLaneQ(a, io, device, queue, pack, c, first_layer, limit, use_tfq6, exl3_pack, null);
    }

    /// Same as `loadRangeHybrid`, optionally replacing routed experts with a LaneQ pack (`TF_DSV41_LANEQ_DIR`).
    pub fn loadRangeHybridLaneQ(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64, use_tfq6: bool, exl3_pack: ?*const host.pack.Pack, laneq3_dir: ?@import("weights_laneq3.zig").Directory) !*Model {
        const guard = host.non_bos_guard;
        const enabled = try guard.parse(@import("sys").environment.rawText("TF_DS_NON_BOS_GUARD"));
        try guard.geometry(enabled, c.layers, c.experts);
        if (first_layer >= c.layers) return error.LayerOrder;
        if (exl3_pack != null and laneq3_dir != null) return error.LaneQHybridExl3Conflict;
        if (use_tfq6 and laneq3_dir != null) return error.LaneQTfq6Conflict;
        const m = try a.create(Model);
        errdefer a.destroy(m);
        var map = try Map.open(a, device, pack);
        errdefer map.deinit();
        const hybrid = exl3_pack != null or laneq3_dir != null;
        const stripe = @import("fp4_stripe.zig");
        const pre_striped = if (!use_tfq6 and !hybrid) try stripe.detectPreStriped(a, io, pack.dir, c) else false;
        const striped = if (!use_tfq6 and !hybrid) try stripe.enabled(c) else false;
        if (pre_striped and !striped) return error.PreStripedRequiresFP4Prefill;
        if (striped and !pre_striped) try map.ownExperts(pack, limit);
        var stripe_ns: u64 = 0;
        const layers = try a.alloc(weights.Layer, c.layers - first_layer);
        errdefer a.free(layers);
        const exl3_ssd_gib = if (exl3_pack != null) try environment.read(u32, "TF_DSV41_EXL3_SSD_GIB", 0) else 0;
        var exl3_fsr: ?*fsr_exl3.Pool = null;
        if (exl3_ssd_gib > 0) {
            const pool = try a.create(fsr_exl3.Pool);
            errdefer a.destroy(pool);
            const budget_bytes = @as(u64, exl3_ssd_gib) * GiB;
            const max_union: u32 = @min(c.experts, 64);
            const fsr_opts: fsr_exl3.Options = .{
                .pin_layers = try environment.read(u32, "TF_DSV41_EXL3_PIN_LAYERS", 0),
                .use_heat = try environment.read(bool, "TF_DSV41_EXL3_HEAT", false),
                .io_threads = try environment.read(u32, "TF_DSV41_EXL3_IO_THREADS", 0),
                .prefill_overlap = try environment.read(bool, "TF_DSV41_EXL3_PREFILL_OVERLAP", false),
                .decode_overlap = try environment.read(bool, "TF_DSV41_EXL3_DECODE_OVERLAP", true),
                .forecast = try environment.read(bool, "TF_DSV41_EXL3_FORECAST", false),
            };
            pool.* = try fsr_exl3.Pool.init(a, device, exl3_pack.?, c, first_layer, budget_bytes, max_union, fsr_opts);
            exl3_fsr = pool;
            const total_e: usize = @as(usize, c.layers - first_layer) * c.experts;
            const pct: f64 = 100.0 * @as(f64, @floatFromInt(pool.plan.slots)) / @as(f64, @floatFromInt(total_e));
            const pre_s: f64 = @as(f64, @floatFromInt(pool.preload_ns)) / 1_000_000_000.0;
            const pre_gbps: f64 = if (pre_s > 0) gib(pool.preload_bytes) / pre_s else 0.0;
            std.log.info(
                "dsv41 metal: EXL3 FSR bounded SSD pool active ({d:.2} GiB slabs, {d}/{d} slots = {d:.1}% residency, pin={d}L/{d} slots preloaded {d:.2} GiB in {d:.2}s [{d:.2} GiB/s], dyn={d} slots, heat={d}, io_threads={d}, overlap={d}, shards={d})",
                .{
                    gib(pool.plan.slabs),
                    pool.plan.slots,
                    total_e,
                    pct,
                    pool.pinned_layers,
                    pool.pinned_slots,
                    gib(pool.preload_bytes),
                    pre_s,
                    pre_gbps,
                    pool.dynSlots(),
                    @intFromBool(pool.use_heat),
                    fsr_opts.io_threads,
                    @intFromBool(pool.prefill_overlap),
                    pool.files.len,
                },
            );
        }
        errdefer if (exl3_fsr) |pool| {
            pool.deinit();
            a.destroy(pool);
        };
        var made: usize = 0;
        errdefer for (layers[0..made]) |*l| l.deinit();
        const map_ptr: ?*Map = if (hybrid) null else &map;
        for (layers, 0..) |*l, i| {
            l.* = try weights.loadFromHybridAll(a, io, device, pack, c, first_layer + @as(u32, @intCast(i)), map_ptr, use_tfq6, exl3_pack, exl3_fsr, laneq3_dir);
            made += 1;
            if (enabled and guard.affected(l.layer)) {
                const b = try device.buffer(guard.experts * 4, mtl.ResourceOptions.shared);
                l.non_bos_bias = b;
                const original: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, l.gate_b.buf.contents()[l.gate_b.off..][0 .. guard.experts * 4]));
                try guard.copy(l.layer, original, @alignCast(std.mem.bytesAsSlice(f32, b.contents()[0 .. guard.experts * 4])));
            }
            if (striped) {
                if (pre_striped) {
                    l.fp4_striped = true;
                } else {
                    var t0: std.c.timespec = undefined;
                    var t1: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(.MONOTONIC, &t0);
                    stripe.pack(l);
                    _ = std.c.clock_gettime(.MONOTONIC, &t1);
                    stripe_ns += (@as(u64, @intCast(t1.sec)) * 1_000_000_000 + @as(u64, @intCast(t1.nsec))) -| (@as(u64, @intCast(t0.sec)) * 1_000_000_000 + @as(u64, @intCast(t0.nsec)));
                }
            }
        }
        if (striped) {
            if (pre_striped)
                std.log.info("dsv41 FP4 pre-striped v1 (stripe4) zero-copy mmap active across {d} layers (0 ms reorder)", .{layers.len})
            else
                std.log.info("dsv41 FP4 striped {d} layers in {d} ms", .{ layers.len, stripe_ns / 1_000_000 });
        }
        var top = try weights.loadTopFromNative(a, io, device, pack, c, map_ptr, !hybrid and !use_tfq6);
        errdefer top.deinit();
        const native = c.format == .release_fp8 and !hybrid and !use_tfq6;
        // Build MX views first (works on both native and hybrid dense FP8). Lane8 allocation skips covered matrices.
        const dense_mode: host.named_mxfp4.DenseMode = if (c.format == .release_fp8 and !use_tfq6) try host.named_mxfp4.denseMode() else .off;
        if (dense_mode != .off) {
            var bytes: usize = 0;
            for (layers) |*l| {
                try @import("dense_mxfp4.zig").build(a, device, l, dense_mode);
                if (l.mx_shadow) |b| bytes += b.length();
            }
            std.log.info("dsv41 dense MXFP4 {t} {d} bytes", .{ dense_mode, bytes });
        }
        const fp16 = native and try environment.read(bool, "TF_DSV41_FP16_PREFILL", false);
        if (fp16) {
            const unpack = try @import("fast_prefill.zig").unpacker(device);
            defer unpack.deinit();
            var bytes: usize = 0;
            for (layers) |*l| {
                try l.buildF16Shadow(device, queue, unpack);
                if (l.f16_shadow) |b| bytes += b.length();
            }
            std.log.info("dsv41 FP16 prompt shadow {d} bytes (supersedes BF16)", .{bytes});
        }
        const bf = !fp16 and c.format == .release_fp8 and try environment.read(bool, "TF_DSV41_BF16_PREFILL", false);
        if (bf or (fp16 and try environment.read(bool, "TF_DSV41_FP8_DECODE", false))) {
            const lp = try fp8_mma.Lane.init(device);
            defer lp.deinit();
            var count: usize = 0;
            var bytes: usize = 0;
            for (layers) |*l| {
                count += try l.buildViews(device, queue, lp, bf);
                if (l.lane_shadow) |b| bytes += b.length();
            }
            if (bf) std.log.info("dsv41 BF16 prefill packed {d} matrices, {d} bytes", .{ count, bytes }) else std.log.info("dsv41 FP8 decode packed {d} matrices, {d} bytes", .{ count, bytes });
        }
        const worker = if (native or (hybrid and c.format == .release_fp8 and !use_tfq6)) try Worker.createFor(device, layers, first_layer, c, laneq3_dir == null) else null;
        errdefer if (worker) |w| w.deinit();
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try map.buffers(a, &bufs);
        for (layers) |l| {
            try bufs.appendSlice(a, &.{ l.arena, l.table });
            if (l.non_bos_bias) |b| try bufs.append(a, b);
            if (l.x3_routed) |r| try bufs.appendSlice(a, &.{ r.arena, r.table });
            if (l.laneq3) |q| try bufs.appendSlice(a, &.{ q.payload, q.table });
            if (l.tfq6) |t| try bufs.appendSlice(a, &.{ t.shard_buf, t.desc_buf });
            if (l.lane_shadow) |b| try bufs.append(a, b);
            if (l.f16_shadow) |b| try bufs.append(a, b);
            if (l.mx_shadow) |b| try bufs.append(a, b);
        }
        try bufs.append(a, top.arena);
        if (exl3_fsr) |pool| try bufs.appendSlice(a, pool.backing());
        if (top.quant_head) |h| try bufs.append(a, h.buf);
        if (top.head_lbf11) |hl| try bufs.appendSlice(a, &.{ hl.data, hl.esc, hl.row_esc });
        var weights_bytes: u64 = 0;
        for (bufs.items) |b| weights_bytes += @as(u64, b.length());
        const effective = if (limit) |l| l else safeResidencyLimit(device.maxWorkingSet(), mtl.ResidencySet.totalRam(), weights_bytes);
        const resident: ?mtl.resident.Resident = if (effective) |l| (mtl.resident.Resident.holdUnder(a, io, device, queue, bufs.items, "dsv41 weights", l) catch |e| blk: {
            std.log.warn("dsv41 weights: residency set refused ({t}); weights stay unwired", .{e});
            break :blk null;
        }) else blk: {
            std.log.warn("dsv41 weights: {d:.1} GiB exceed this Mac's safe residency limit; weights stay unwired", .{gib(weights_bytes)});
            break :blk null;
        };
        map.finishUpload();
        if (striped and resident == null) return error.FP4LoadLimit;
        m.* = .{ .a = a, .map = map, .top = top, .layers = layers, .first_layer = first_layer, .resident = resident, .worker = worker, .exl3_fsr = exl3_fsr };
        return m;
    }

    /// Releases the residency set, the layers' and top's buffers, then the mapping.
    pub fn deinit(m: *Model) void {
        if (m.worker) |w| w.deinit();
        if (m.resident) |*r| r.deinit();
        for (m.layers) |*l| l.deinit();
        if (m.exl3_fsr) |pool| {
            pool.logStats();
            pool.deinit();
            m.a.destroy(pool);
        }
        m.top.deinit();
        m.map.deinit();
        m.a.free(m.layers);
        m.a.destroy(m);
    }

    /// The forward's view of the weights.
    pub fn view(m: *const Model) forward.Model {
        return .{ .top = &m.top, .layers = m.layers, .first_layer = m.first_layer, .worker = m.worker };
    }

    pub fn report(m: *const Model) Report {
        const s = m.map.stats;
        var arena: u64 = m.top.arena.length() + (if (m.top.head_lbf11) |hl| hl.data.length() + hl.esc.length() + hl.row_esc.length() else 0);
        if (m.top.quant_head) |h| arena += h.buf.length();
        if (m.exl3_fsr) |pool| for (pool.backing()) |b| {
            arena += b.length();
        };
        var tfq_shards: u32 = 0;
        var tfq_bytes: u64 = 0;
        var lq3_layers: u32 = 0;
        var lq3_bytes: u64 = 0;
        for (m.layers) |l| {
            arena += l.arena.length() + l.table.length();
            if (l.non_bos_bias) |b| arena += b.length();
            if (l.x3_routed) |r| arena += r.arena.length() + r.table.length();
            if (l.laneq3) |q| {
                lq3_layers += 1;
                lq3_bytes += q.payload.length() + q.table.length();
                arena += q.payload.length() + q.table.length();
            }
            if (l.lane_shadow) |b| arena += b.length();
            if (l.f16_shadow) |b| arena += b.length();
            if (l.mx_shadow) |b| arena += b.length();
            if (l.tfq6) |t| {
                tfq_shards += 1;
                tfq_bytes += t.shard_bytes;
                arena += t.desc_buf.length();
            }
        }
        return .{ .shards = s.shards + tfq_shards + lq3_layers, .shard_bytes = s.wired - s.owned_bytes + tfq_bytes, .zero_copy_tensors = s.tensors, .zero_copy_bytes = s.bytes + tfq_bytes, .refused_tensors = s.refused, .refused_bytes = s.refused_bytes, .arena_bytes = arena + s.owned_bytes, .laneq3_layers = lq3_layers, .laneq3_bytes = lq3_bytes };
    }
};

test "weights residency: tuned 256 GiB wires 196.3 GiB at 230 GiB" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, 230 * GiB), safeResidencyLimit(240 * GiB, 256 * GiB, w));
}

test "weights residency: untuned 256 GiB leaves 196.3 GiB unwired" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, null), safeResidencyLimit(192 * GiB, 256 * GiB, w));
}

test "weights residency: 512 GiB scales to 470 GiB" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, 470 * GiB), safeResidencyLimit(480 * GiB, 512 * GiB, w));
}

test "weights residency: unknown RAM stays unwired" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, null), safeResidencyLimit(240 * GiB, null, w));
}
