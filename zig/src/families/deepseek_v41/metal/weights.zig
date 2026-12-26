//! A layer's tensors and the model's embed, norm and head from the release's or an EXL3 pack into Metal buffers.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const fp8_mma = @import("fp8_mma.zig");
const mapped = @import("mapped.zig");
const x3w = @import("weights_exl3.zig");
const tfq6w = @import("weights_tfq6.zig");
const sources = @import("kernel_sources");
pub const Tfq6Desc = tfq6w.ExpertDesc;

const Config = host.config.Config;
const Pack = host.pack.Pack;
const Info = host.pack.Info;
const names = host.names;
const projection = host.projection;

pub const target_quant = @import("target_quant.zig");
pub const Ref = glue.Ref;
pub const Map = mapped.Map;
pub const X3 = x3w.Layer;
pub const X3Matrix = x3w.Matrix;

/// Kernel load widths: dense FP8 weights are read as uint4, every other raw tensor as uint2 at most.
const align_fp8: u32 = 16;
const align_raw: u32 = 8;
/// Distinct buffers one layer's addresses and Refs may span (its arena and the mapped shards it touches).
pub const max_backing = 8;
/// Distinct mapped shard buffers one layer may read while keeping slot 0 for its arena.
pub const max_shard_backing = max_backing - 1;

/// A dense FP8 projection: E4M3 codes [n][k] and E8M0 scales [n/32][k/32], plus optional BF16 lane shadow.
pub const Fp8 = struct { w: Ref, s: Ref, k: u32, n: u32, lane: ?Ref = null, decode: ?Ref = null, mx: ?Ref = null, f16: ?Ref = null, f16_inv_scale: f32 = 1.0 };

/// Host-accessible CPU pointers for one routed MXFP4 expert's weights and E8M0 scales.
pub const HostExpertPtrs = extern struct { w1p: usize, w1s: usize, w3p: usize, w3s: usize, w2p: usize, w2s: usize };

/// A dense bf16 projection `{block}.{suffix}.weight` [n][k], its f16 source rounded once at fill.
pub const DenseHalf = struct { w: Ref, k: u32, n: u32 };

/// A named dense FP8 projection of one layer for timing runs.
pub const NamedFp8 = struct { name: []const u8, w: Fp8 };

/// An Engram layer's GPU half: wkv FP8 or a dense bf16 fallback, q_weight and k_weight [hc][hidden] bf16.
pub const Engram = struct { wkv: Fp8, wkv_bf16: ?DenseHalf = null, q: Ref, k: Ref };

/// How a tensor is stored: as read, widened to fp32, rounded to bf16, or narrowed to bf16 only where no bit is lost.
pub const Into = enum { raw, f32, bf16, bf16_exact };
const Item = struct { info: Info, into: Into, at: usize };

/// Where a tensor lands: in a mapped shard's own buffer (zero-copy), or at `off` in the layer's arena (buf null).
pub const Place = struct {
    buf: ?mtl.Buffer = null,
    off: usize,

    pub fn ref(p: Place, arena: mtl.Buffer) Ref {
        return .{ .buf = p.buf orelse arena, .off = p.off };
    }

    fn addr(p: Place, arena: mtl.Buffer) u64 {
        return (p.buf orelse arena).gpuAddress() + p.off;
    }
};
pub const Fp8Place = struct { w: Place, s: Place, k: u32, n: u32 };

pub fn bf16Round(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// The forward's names for a layer's tensors, in the order weights.Layer holds them.
pub const Layer = struct {
    arena: mtl.Buffer,
    table: mtl.Buffer,
    layer: u32,
    attn_norm: Ref,
    ffn_norm: Ref,
    q_norm: Ref,
    kv_norm: Ref,
    hc_attn: [3]Ref,
    hc_ffn: [3]Ref,
    sink: Ref,
    wq_a: Fp8,
    wkv: Fp8,
    wq_b: Fp8,
    wo_a: Fp8,
    wo_b: Fp8,
    /// the compressor's wkv and wgate and the indexer's wk: bf16 [n][k] in the release
    comp_wkv: ?Ref = null,
    comp_wgate: ?Ref = null,
    comp_norm: ?Ref = null,
    ix_wk: ?Ref = null,
    ix_k_norm: ?Ref = null,
    ix_wq_b: ?Fp8 = null,
    ix_wp: ?Ref = null,
    gate_w: Ref,
    gate_b: Ref,
    non_bos_bias: ?mtl.Buffer = null,
    /// the image rows' routing bias (`ffn.gate.bias_vl`), set when the vision tower is loaded; null: text only
    gate_bvl: ?Ref = null,
    shared: [3]Fp8,
    engram: ?Engram = null,
    /// an EXL3 pack's trellises, read in place of the FP8 fields above (left empty); null for the release's format
    x3: ?x3w.Layer = null,
    /// optional EXL3 routed experts replacing native MXFP4 on backbone layers (TF_DSV41_HYBRID_EXL3_DIR)
    x3_routed: ?x3w.Routed = null,
    /// optional zero-copy TFQ (`moe_L{ll}.tffp6`) routed expert shard replacing MXFP4 on backbone layers
    tfq6: ?tfq6w.Layer = null,
    /// optional lane-packed BF16 dense prefill shadow (TF_DSV41_BF16_PREFILL=1)
    lane_shadow: ?mtl.Buffer = null,
    f16_shadow: ?mtl.Buffer = null,
    mx_shadow: ?mtl.Buffer = null,
    /// host CPU pointers for routed MXFP4 experts (for in-memory stripe4 packing)
    host_table: ?[]HostExpertPtrs = null,
    host_table_alloc: ?std.mem.Allocator = null,
    /// true once this layer's routed MXFP4 codes use the shared 4-output stripe layout
    fp4_striped: bool = false,

    /// the arena, then each mapped shard buffer a tensor of this layer lives in
    back: [max_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// The arena and table are the layer's own; mapped shards belong to their `Map`.
    pub fn deinit(l: *Layer) void {
        if (l.host_table) |ht| if (l.host_table_alloc) |alloc| alloc.free(ht);
        if (l.lane_shadow) |b| b.deinit();
        if (l.f16_shadow) |b| b.deinit();
        if (l.mx_shadow) |b| b.deinit();
        if (l.x3_routed) |*r| r.deinit();
        if (l.tfq6) |*t| t.deinit();
        if (l.non_bos_bias) |b| b.deinit();
        l.arena.deinit();
        l.table.deinit();
    }

    /// Build every eligible BF16 lane-packed view in a single submission (TF_DSV41_BF16_PREFILL=1).
    pub fn buildLane(l: *Layer, device: mtl.Device, queue: mtl.Queue, lp: fp8_mma.Lane) !usize {
        return l.buildViews(device, queue, lp, true);
    }

    /// In FP16 mode reserve only the original compact FP8 decode bytes, no BF16 prompt copy.
    pub fn buildViews(l: *Layer, device: mtl.Device, queue: mtl.Queue, lp: fp8_mma.Lane, bf: bool) !usize {
        if (l.x3 != null or l.lane_shadow != null) return 0;
        const matrices = [_]?*Fp8{
            &l.wq_a,                           &l.wkv,                                  &l.wq_b, &l.wo_a, &l.wo_b, &l.shared[0], &l.shared[1], &l.shared[2],
            if (l.ix_wq_b) |*ix| ix else null, if (l.engram) |*eng| &eng.wkv else null,
        };
        var decode_offsets: [matrices.len]?usize = @splat(null);
        var offsets: [matrices.len]?usize = @splat(null);
        var size: usize = 0;
        for (matrices, 0..) |opt, i| {
            const w = opt orelse continue;
            if (!fp8_mma.Lane.eligible(w.k, w.n)) continue;
            if (bf) {
                offsets[i] = size;
                size += @as(usize, w.k) * w.n * 2;
            }
            if (w.mx == null and lp.decode != null and fp8_mma.Decode.minRows(w.k, w.n) != null) {
                decode_offsets[i] = size;
                size += @as(usize, w.k) * w.n;
            }
        }
        if (size == 0) return 0;
        const buf = try device.buffer(size, mtl.ResourceOptions.shared_untracked);
        errdefer buf.deinit();
        const flags = try device.buffer(4 * matrices.len, mtl.ResourceOptions.shared);
        defer flags.deinit();
        const invalid = flags.slice(u32, matrices.len);
        @memset(invalid, 0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(lp.pack);
        for (offsets, 0..) |offset, i| {
            const off = offset orelse continue;
            const w = matrices[i].?;
            e.setBuffer(w.w.buf, w.w.off, 0);
            e.setBuffer(w.s.buf, w.s.off, 1);
            e.setBuffer(buf, off, 2);
            e.setBuffer(flags, 4 * i, 3);
            e.setValue(w.k, 4);
            e.dispatchThreads(mtl.Size.of(w.k * w.n / 2, 1, 1), mtl.Size.of(256, 1, 1));
        }
        if (lp.decode) |d| {
            e.setPipeline(d.pack);
            for (decode_offsets, 0..) |offset, i| {
                const off = offset orelse continue;
                const w = matrices[i].?;
                e.setBuffer(w.w.buf, w.w.off, 0);
                e.setBuffer(w.s.buf, w.s.off, 1);
                e.setBuffer(buf, off, 2);
                e.setBuffer(flags, 4 * i, 3);
                e.setValue(w.k, 4);
                e.dispatchThreads(mtl.Size.of(w.k * w.n / 8, 1, 1), mtl.Size.of(256, 1, 1));
            }
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.LanePackingFailed;
        var n: usize = 0;
        for (offsets, 0..) |offset, i| {
            if (invalid[i] != 0 or (offset == null and decode_offsets[i] == null)) continue;
            if (decode_offsets[i]) |at| matrices[i].?.decode = .{ .buf = buf, .off = at };
            if (offset) |off| matrices[i].?.lane = .{ .buf = buf, .off = off };
            n += 1;
        }
        if (n > 0) l.lane_shadow = buf else buf.deinit();
        return n;
    }

    /// Build a pre-scaled FP16 shadow buffer for this layer's dense FP8 projections on GPU (TF-12).
    pub fn buildF16Shadow(l: *Layer, device: mtl.Device, queue: mtl.Queue, unpack: mtl.Pipeline) !void {
        if (l.x3 != null or l.f16_shadow != null) return;
        var targets: [10]*Fp8 = undefined;
        var nt: usize = 0;
        const base = [_]*Fp8{ &l.wq_a, &l.wkv, &l.wq_b, &l.wo_a, &l.wo_b, &l.shared[0], &l.shared[1], &l.shared[2] };
        for (base) |p| if (p.n > 0 and p.k >= 32 and p.k % 32 == 0 and p.n % 32 == 0) {
            targets[nt] = p;
            nt += 1;
        };
        if (l.ix_wq_b) |*ix| if (ix.n > 0 and ix.k >= 32 and ix.k % 32 == 0 and ix.n % 32 == 0) {
            targets[nt] = ix;
            nt += 1;
        };
        if (l.engram) |*eng| if (eng.wkv.n > 0 and eng.wkv.k >= 32 and eng.wkv.k % 32 == 0 and eng.wkv.n % 32 == 0) {
            targets[nt] = &eng.wkv;
            nt += 1;
        };
        var shifts: [10]i32 = undefined;
        var offs: [10]usize = undefined;
        var eligible: [10]bool = @splat(false);
        var total: usize = 0;
        for (targets[0..nt], 0..) |p, idx| {
            const sc_len = @as(usize, p.n / 32) * @as(usize, p.k / 32);
            const sc_bytes = p.s.buf.contents()[p.s.off..][0..sc_len];
            var s_min: u8 = 254;
            var s_max: u8 = 0;
            var has_nan = false;
            for (sc_bytes) |b| {
                if (b == 255) {
                    has_nan = true;
                    break;
                }
                if (b < s_min) s_min = b;
                if (b > s_max) s_max = b;
            }
            if (has_nan or s_min < 10 or s_max > 246 or @as(i32, s_max) - @as(i32, s_min) > 11) continue;
            // Max E4M3 = 448 = 1.75 * 2^8; shift <= 133 - s_max keeps max <= 28672 << 65504 and min >= 2^-14 with spread <= 11.
            shifts[idx] = 133 - @as(i32, s_max);
            total = std.mem.alignForward(usize, total, 16);
            offs[idx] = total;
            total += @as(usize, p.n) * @as(usize, p.k) * 2;
            eligible[idx] = true;
        }
        if (total == 0) return;
        const buf = try device.buffer(total, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        for (targets[0..nt], 0..) |p, idx| {
            if (!eligible[idx]) continue;
            const scale_mul: f32 = std.math.ldexp(@as(f32, 1.0), shifts[idx]);
            enc.setPipeline(unpack);
            enc.setBuffer(p.w.buf, p.w.off, 0);
            enc.setBuffer(p.s.buf, p.s.off, 1);
            enc.setBuffer(buf, offs[idx], 2);
            enc.setValue([3]u32{ p.k, p.n, @bitCast(scale_mul) }, 3);
            enc.dispatchThreads(mtl.Size.of(p.k / 32, p.n, 1), mtl.Size.of(@min(p.k / 32, 16), @min(p.n, 16), 1));
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.F16ShadowUnpackFailed;
        l.f16_shadow = buf;
        for (targets[0..nt], 0..) |p, idx| {
            if (!eligible[idx]) continue;
            p.f16 = .{ .buf = buf, .off = offs[idx] };
            p.f16_inv_scale = std.math.ldexp(@as(f32, 1.0), -shifts[idx]);
        }
    }

    /// Record the layer's arena and the mapped shards noted by `l` without exceeding `max_backing`.
    pub fn setBacking(w: *Layer, arena: mtl.Buffer, l: *const Loader) void {
        std.debug.assert(l.nback <= max_shard_backing);
        w.back[0] = arena;
        @memcpy(w.back[1 .. 1 + l.nback], l.back[0..l.nback]);
        w.nback = l.nback + 1;
    }

    /// The buffers a launch reads through addresses (the expert table points into them).
    pub fn backing(l: *const Layer) []const mtl.Buffer {
        return l.back[0..l.nback];
    }

    /// The bytes behind a GPU address of one of this layer's backing buffers.
    pub fn bytesAt(l: *const Layer, addr: u64) [*]const u8 {
        for (l.backing()) |b| {
            const base = b.gpuAddress();
            if (addr >= base and addr - base < b.length()) return b.contents() + (addr - base);
        }
        unreachable;
    }

    /// Dense FP8 projections timed per layer; appends `ix_wq_b` only when present.
    pub fn fp8ProjectionShapes(l: *const Layer, out: *[7]NamedFp8) []const NamedFp8 {
        out[0..6].* = .{
            .{ .name = "wq_a", .w = l.wq_a },
            .{ .name = "wkv", .w = l.wkv },
            .{ .name = "wq_b", .w = l.wq_b },
            .{ .name = "wo_b", .w = l.wo_b },
            .{ .name = "shared w1", .w = l.shared[0] },
            .{ .name = "shared w2", .w = l.shared[1] },
        };
        if (l.ix_wq_b) |ix| {
            out[6] = .{ .name = "ix_wq_b", .w = ix };
            return out[0..7];
        }
        return out[0..6];
    }
};

/// Tensors queued by name, then read into one arena in a single pass (`fill`).
pub const Loader = struct {
    a: std.mem.Allocator,
    pack: *const Pack,
    map: ?*Map = null,
    items: std.ArrayList(Item) = .empty,
    size: usize = 0,
    buf: [256]u8 = undefined,
    back: [max_shard_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// A mapped shard buffer this layer reads, once.
    pub fn note(l: *Loader, b: mtl.Buffer) !void {
        for (l.back[0..l.nback]) |x| if (x.id == b.id) return;
        if (l.nback == max_shard_backing) return error.TooManyBackingBuffers;
        l.back[l.nback] = b;
        l.nback += 1;
    }

    /// Bytes as stored go to a mapped shard when the map is on and `al` divides the tensor's file offset.
    pub fn add(l: *Loader, info: Info, into: Into, al: u32) !Place {
        if (into == .raw) if (l.map) |m| if (try m.place(info, al)) |p| {
            try l.note(p.buf);
            return .{ .buf = p.buf, .off = p.off };
        };
        const n: usize = @intCast(info.nbytes);
        const bytes = switch (into) {
            .raw => n,
            .f32 => n / info.dtype.size() * 4,
            .bf16, .bf16_exact => n / info.dtype.size() * 2,
        };
        const off = std.mem.alignForward(usize, l.size, 256);
        l.size = off + bytes;
        try l.items.append(l.a, .{ .info = info, .into = into, .at = off });
        return .{ .off = off };
    }

    pub fn native(l: *Loader, block: []const u8, spec: names.NativeSpec) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, spec.suffix });
        const info = try l.pack.need(name);
        if (!spec.store.accepts(info.dtype) or info.rank != spec.rank) return error.BadNativeTensor;
        for (spec.dims(), info.dims()) |want, got| if (want != got) return error.BadNativeTensor;
        const into: Into = switch (spec.store) {
            .norm, .f32, .bias => .f32,
            .half => .bf16,
            // an EXL3 pack widens the release's bf16 parameters to fp32; any other value is refused at the fill
            .param => switch (info.dtype) {
                .bf16 => .raw,
                .f32 => .bf16_exact,
                else => return error.UnsupportedNative,
            },
        };
        return l.add(info, into, align_raw);
    }

    pub fn fp8(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Fp8Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, suffix });
        const p = try projection.read(l.pack, prefix);
        if (p != .fp8_block) return error.UnsupportedProjection;
        const f = p.fp8_block;
        if (f.k != k or f.n != n) return error.BadProjectionShape;
        return .{ .w = try l.add(f.weight, .raw, align_fp8), .s = try l.add(f.scale, .raw, align_raw), .k = k, .n = n };
    }

    /// A BF16/F16 projection [n][k], kept as BF16 only when every source value is exact.
    pub fn half(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}.weight", .{ block, suffix });
        const info = try l.pack.need(name);
        if (info.is(.bf16, &.{ n, k })) return l.add(info, .raw, align_fp8);
        if (info.is(.f16, &.{ n, k })) return l.add(info, .bf16_exact, align_fp8);
        return error.BadProjectionShape;
    }

    pub fn mxfp4(l: *Loader, block: []const u8, e: u32, p: names.ExpertProj, c: *const Config) ![2]Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, p });
        const pr = try projection.read(l.pack, prefix);
        if (pr != .mxfp4) return error.UnsupportedProjection;
        const kn = p.kn(c);
        if (pr.mxfp4.k != kn[0] or pr.mxfp4.n != kn[1]) return error.BadProjectionShape;
        return .{ try l.add(pr.mxfp4.weight, .raw, align_raw), try l.add(pr.mxfp4.scale, .raw, align_raw) };
    }

    pub fn fill(l: *Loader, io: std.Io, dst: []u8) !void {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(l.a);
        for (l.items.items) |it| {
            const n: usize = @intCast(it.info.nbytes);
            if (it.into == .raw) {
                try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, dst[it.at..][0..n]);
                continue;
            }
            try tmp.resize(l.a, n);
            try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, tmp.items);
            const count = n / it.info.dtype.size();
            for (0..count) |i| {
                const v: f32 = switch (it.info.dtype) {
                    .f32 => @bitCast(std.mem.readInt(u32, tmp.items[4 * i ..][0..4], .little)),
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)) << 16),
                    .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)))),
                    else => return error.BadNativeTensor,
                };
                const bits: u32 = @bitCast(v);
                if (it.into == .bf16_exact and bits & 0xffff != 0) return error.InexactNative;
                switch (it.into) {
                    .f32 => std.mem.writeInt(u32, dst[it.at + 4 * i ..][0..4], bits, .little),
                    .bf16_exact => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], @truncate(bits >> 16), .little),
                    .bf16 => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], bf16Round(v), .little),
                    .raw => unreachable,
                }
            }
        }
    }
};

pub fn fix(arena: mtl.Buffer, f: Fp8Place) Fp8 {
    return .{ .w = f.w.ref(arena), .s = f.s.ref(arena), .k = f.k, .n = f.n };
}

fn fixOpt(arena: mtl.Buffer, f: ?Fp8Place) ?Fp8 {
    return if (f) |v| fix(arena, v) else null;
}

fn refOpt(arena: mtl.Buffer, p: ?Place) ?Ref {
    return if (p) |v| v.ref(arena) else null;
}

/// Layer `layer`'s tensors from `pack` in the config's format (past the backbone: a DSpark block, its heads apart).
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32) !Layer {
    return loadFrom(a, io, device, pack, c, layer, null);
}

/// A layer's release-format tensors queued in a Loader: dense FP8, the bf16 halves and the routed MXFP4 experts.
pub const Fp8Places = struct {
    wq_a: Fp8Place,
    wkv: Fp8Place,
    wq_b: Fp8Place,
    wo_a: Fp8Place,
    wo_b: Fp8Place,
    comp_wkv: ?Place = null,
    comp_wgate: ?Place = null,
    ix_wk: ?Place = null,
    ix_wq_b: ?Fp8Place = null,
    shared: [3]Fp8Place,
    engram_wkv: ?Fp8Place = null,
    /// each routed expert's w1, w3 and w2 as codes then scales; empty when a TFQ sidecar or hybrid EXL3 holds the experts
    experts: [][6]Place,
};

/// Layer `layer`'s release projections under `block`, each against the config's K x N; the caller frees `experts`.
pub fn placeFp8(l: *Loader, a: std.mem.Allocator, block: []const u8, c: *const Config, layer: u32, skip_mxfp4: bool) !Fp8Places {
    const per_group_k = c.heads / c.o_groups * c.head_dim;
    var p: Fp8Places = .{
        .wq_a = try l.fp8(block, "attn.wq_a", c.hidden, c.q_lora),
        .wkv = try l.fp8(block, "attn.wkv", c.hidden, c.head_dim),
        .wq_b = try l.fp8(block, "attn.wq_b", c.q_lora, c.heads * c.head_dim),
        .wo_a = try l.fp8(block, "attn.wo_a", per_group_k, c.o_groups * c.o_lora),
        .wo_b = try l.fp8(block, "attn.wo_b", c.o_groups * c.o_lora, c.hidden),
        .shared = undefined,
        .experts = &.{},
    };
    if (c.isKvSource(layer)) {
        p.comp_wkv = try l.half(block, "attn.compressor.wkv", c.hidden, c.head_dim);
        if (c.compressRatio(layer) > 1) p.comp_wgate = try l.half(block, "attn.compressor.wgate", c.hidden, c.head_dim);
        p.ix_wk = try l.half(block, "attn.indexer.wk", c.head_dim, c.index_dim);
    }
    if (c.isIndexSource(layer)) p.ix_wq_b = try l.fp8(block, "attn.indexer.wq_b", c.q_lora, c.index_heads * c.index_dim);
    p.shared = .{
        try l.fp8(block, "ffn.shared_experts.w1", c.hidden, c.expert_width),
        try l.fp8(block, "ffn.shared_experts.w2", c.expert_width, c.hidden),
        try l.fp8(block, "ffn.shared_experts.w3", c.hidden, c.expert_width),
    };
    if (c.isEngram(layer)) p.engram_wkv = try l.fp8(block, "engram.wkv", c.hashCols() * c.engram_head_dim, (c.hc_mult + 1) * c.hidden);
    if (skip_mxfp4) return p;
    const ptrs = try a.alloc([6]Place, c.expertsOf(layer).count);
    errdefer a.free(ptrs);
    for (ptrs, 0..) |*e, i| {
        const w1 = try l.mxfp4(block, @intCast(i), .w1, c);
        const w3 = try l.mxfp4(block, @intCast(i), .w3, c);
        const w2 = try l.mxfp4(block, @intCast(i), .w2, c);
        e.* = .{ w1[0], w1[1], w3[0], w3[1], w2[0], w2[1] };
    }
    p.experts = ptrs;
    return p;
}

/// The release's FP8 projections and MXFP4 experts of a layer: queued in `l`, filled into `w`'s arena and table.
fn loadFp8(w: *Layer, l: *Loader, a: std.mem.Allocator, io: std.Io, device: mtl.Device, block: []const u8, c: *const Config, layer: u32, use_tfq6: bool, exl3_pack: ?*const Pack, exl3_fsr: ?*@import("fsr_exl3.zig").Pool) !void {
    if (use_tfq6 and l.pack.bound != null) return error.BoundTfq6Unsupported;
    const ex = c.expertsOf(layer);
    const skip_mxfp4 = use_tfq6 or exl3_pack != null;
    const p = try placeFp8(l, a, block, c, layer, skip_mxfp4);
    defer if (!skip_mxfp4) a.free(p.experts);
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    const table = try device.buffer(if (skip_mxfp4) 256 else ex.count * @sizeOf(experts.ExpertPtrs), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    if (use_tfq6) {
        w.tfq6 = try tfq6w.load(a, device, l.pack.dir, c, layer);
    } else if (exl3_pack) |ep| {
        if (exl3_fsr) |pool| {
            w.x3_routed = try x3w.loadRoutedFsr(a, io, device, ep, block, c, layer, pool);
        } else {
            w.x3_routed = try x3w.loadRoutedOnly(a, io, device, ep, block, c, layer);
        }
    } else {
        const env = @import("sys").environment;
        const need_host_table = (try env.read(u32, "TF_DSV41_CPU_AMX", 0)) > 0 or
            (try env.read(bool, "TF_DSV41_ANE_SHARED", false)) or
            (try env.read(bool, "TF_DSV41_FP4_PREFILL", false));
        const host_table: ?[]HostExpertPtrs = if (need_host_table) try a.alloc(HostExpertPtrs, ex.count) else null;
        errdefer if (host_table) |ht| a.free(ht);
        for (table.slice(experts.ExpertPtrs, ex.count), p.experts, 0..) |*t, e, ei| {
            t.* = .{ .w1p = e[0].addr(arena), .w1s = e[1].addr(arena), .w3p = e[2].addr(arena), .w3s = e[3].addr(arena), .w2p = e[4].addr(arena), .w2s = e[5].addr(arena) };
            if (host_table) |ht| {
                ht[ei] = .{
                    .w1p = @intFromPtr((e[0].buf orelse arena).contents() + e[0].off),
                    .w1s = @intFromPtr((e[1].buf orelse arena).contents() + e[1].off),
                    .w3p = @intFromPtr((e[2].buf orelse arena).contents() + e[2].off),
                    .w3s = @intFromPtr((e[3].buf orelse arena).contents() + e[3].off),
                    .w2p = @intFromPtr((e[4].buf orelse arena).contents() + e[4].off),
                    .w2s = @intFromPtr((e[5].buf orelse arena).contents() + e[5].off),
                };
            }
        }
        w.host_table = host_table;
        w.host_table_alloc = if (host_table != null) a else null;
    }
    w.arena = arena;
    w.table = table;
    w.setBacking(arena, l);
    if (w.x3_routed) |r| {
        const extra: usize = if (r.fsr) |pool| 2 + pool.backing().len else 2;
        std.debug.assert(@as(usize, w.nback) + extra <= max_backing);
        w.back[w.nback] = r.arena;
        w.nback += 1;
        w.back[w.nback] = r.table;
        w.nback += 1;
        if (r.fsr) |pool| {
            for (pool.backing()) |sb| {
                w.back[w.nback] = sb;
                w.nback += 1;
            }
        }
    }
    w.wq_a = fix(arena, p.wq_a);
    w.wkv = fix(arena, p.wkv);
    w.wq_b = fix(arena, p.wq_b);
    w.wo_a = fix(arena, p.wo_a);
    w.wo_b = fix(arena, p.wo_b);
    w.ix_wq_b = fixOpt(arena, p.ix_wq_b);
    w.comp_wkv = refOpt(arena, p.comp_wkv);
    w.comp_wgate = refOpt(arena, p.comp_wgate);
    w.ix_wk = refOpt(arena, p.ix_wk);
    for (&w.shared, p.shared) |*d, v| d.* = fix(arena, v);
    w.comp_norm = null;
    w.ix_k_norm = null;
    w.ix_wp = null;
    w.engram = if (p.engram_wkv) |v| .{ .wkv = fix(arena, v), .q = undefined, .k = undefined } else null;
}

/// As `load`, with raw tensors wrapped in `map`'s shard buffers where their file offsets allow, the rest copied.
pub fn loadFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map) !Layer {
    const use_tfq6 = if (c.format == .release_fp8 and layer < c.layers) try tfq6w.shardExists(io, pack.dir, layer) else false;
    if (use_tfq6 and pack.bound != null) return error.BoundTfq6Unsupported;
    return loadFromWith(a, io, device, pack, c, layer, map, use_tfq6);
}

/// As `loadFrom`, using the caller's validated TFQ sidecar decision.
pub fn loadFromWith(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, use_tfq6: bool) !Layer {
    return loadImpl(a, io, device, pack, c, layer, map, c.format, use_tfq6, null, null);
}

/// As `loadFromWith`, the projections read as `stored`: an EXL3 pack may keep its DSpark blocks in the release's.
pub fn loadStored(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, stored: host.config.Format, use_tfq6: bool) !Layer {
    return loadImpl(a, io, device, pack, c, layer, map, stored, use_tfq6, null, null);
}

/// As `loadFromWith`, with an optional EXL3 pack providing only routed experts for hybrid native-FP8 dense + EXL3 layers.
pub fn loadFromHybrid(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, use_tfq6: bool, exl3_pack: ?*const Pack) !Layer {
    return loadImpl(a, io, device, pack, c, layer, map, c.format, use_tfq6, exl3_pack, null);
}

/// As `loadFromHybrid`, optionally streaming EXL3 routed trellises through a bounded SSD FSR pool.
pub fn loadFromHybridFsr(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, use_tfq6: bool, exl3_pack: ?*const Pack, exl3_fsr: ?*@import("fsr_exl3.zig").Pool) !Layer {
    return loadImpl(a, io, device, pack, c, layer, map, c.format, use_tfq6, exl3_pack, exl3_fsr);
}

fn loadImpl(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, stored: host.config.Format, use_tfq6: bool, exl3_pack: ?*const Pack, exl3_fsr: ?*@import("fsr_exl3.zig").Pool) !Layer {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    var block_buf: [32]u8 = undefined;
    const block = try names.blockPrefix(c, layer, &block_buf);
    const nat = try names.blockNatives(c, layer);
    var off: [24]Place = undefined;
    for (nat.items(), 0..) |spec, i| off[i] = try l.native(block, spec);
    var w: Layer = undefined;
    w.layer = layer;
    w.gate_bvl = null;
    w.non_bos_bias = null;
    w.x3 = null;
    w.x3_routed = null;
    w.tfq6 = null;
    w.lane_shadow = null;
    w.f16_shadow = null;
    w.mx_shadow = null;
    w.host_table = null;
    w.host_table_alloc = null;
    w.fp4_striped = false;
    // the block's storage picks the projections: the release's FP8 and MXFP4, or an EXL3 pack's trellises
    switch (stored) {
        .release_fp8 => try loadFp8(&w, &l, a, io, device, block, c, layer, use_tfq6, exl3_pack, exl3_fsr),
        .exl3 => try x3w.load(&w, &l, a, io, device, block, c, layer),
    }
    for (nat.items(), 0..) |spec, i| {
        const r = off[i].ref(w.arena);
        const s = spec.suffix;
        if (std.mem.eql(u8, s, "attn_norm.weight")) w.attn_norm = r;
        if (std.mem.eql(u8, s, "ffn_norm.weight")) w.ffn_norm = r;
        if (std.mem.eql(u8, s, "hc_attn_fn")) w.hc_attn[0] = r;
        if (std.mem.eql(u8, s, "hc_attn_scale")) w.hc_attn[1] = r;
        if (std.mem.eql(u8, s, "hc_attn_base")) w.hc_attn[2] = r;
        if (std.mem.eql(u8, s, "hc_ffn_fn")) w.hc_ffn[0] = r;
        if (std.mem.eql(u8, s, "hc_ffn_scale")) w.hc_ffn[1] = r;
        if (std.mem.eql(u8, s, "hc_ffn_base")) w.hc_ffn[2] = r;
        if (std.mem.eql(u8, s, "attn.q_norm.weight")) w.q_norm = r;
        if (std.mem.eql(u8, s, "attn.kv_norm.weight")) w.kv_norm = r;
        if (std.mem.eql(u8, s, "attn.attn_sink")) w.sink = r;
        if (std.mem.eql(u8, s, "attn.compressor.norm.weight")) w.comp_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.k_norm.weight")) w.ix_k_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.weights_proj.weight")) w.ix_wp = r;
        if (std.mem.eql(u8, s, "ffn.gate.weight")) w.gate_w = r;
        if (std.mem.eql(u8, s, "ffn.gate.bias")) w.gate_b = r;
        if (std.mem.eql(u8, s, "engram.q_weight")) w.engram.?.q = r;
        if (std.mem.eql(u8, s, "engram.k_weight")) w.engram.?.k = r;
    }
    return w;
}

/// The model's tensors outside the blocks: embed and head [vocab][hidden] bf16, the final norm in fp32.
pub const Top = struct {
    arena: mtl.Buffer,
    embed: Ref,
    norm: Ref,
    /// the release's bf16 head; unread when `head_x3` holds an EXL3 pack's head
    head: Ref,
    head_x3: ?x3w.Matrix = null,
    /// Lossless LBF11 packed copy of BF16 head.weight (memcmp == 0, -30% DRAM); only for whole 256-wide waves and the non-split GEMV.
    head_lbf11: ?mtl.lbf11.PackedWeight = null,
    quant_head: ?target_quant.Head = null,

    pub fn deinit(t: *Top) void {
        if (t.quant_head) |h| h.deinit();
        if (t.head_lbf11) |*h| h.deinit();
        t.arena.deinit();
    }
};

/// The release keeps embed and head in bf16 and the norm in bf16 (widened to fp32 here).
pub fn loadTop(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !Top {
    return loadTopFrom(a, io, device, pack, c, null);
}

/// As `loadTop`, embed and head in `map`'s shard buffers when their file offsets allow.
pub fn loadTopFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, map: ?*Map) !Top {
    return loadTopFromNative(a, io, device, pack, c, map, true);
}

pub fn loadTopFromNative(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, map: ?*Map, native: bool) !Top {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    var off: [3]Place = undefined;
    // an EXL3 pack keeps embed in bf16 and its head as a trellis group
    const heads: []const []const u8 = if (c.format == .exl3) &.{"embed.weight"} else &.{ "embed.weight", "head.weight" };
    for (heads, 0..) |name, i| {
        const info = try pack.need(name);
        if (!info.is(.bf16, &.{ c.vocab, c.hidden })) return error.BadNativeTensor;
        off[i] = try l.add(info, .raw, align_fp8);
    }
    const head = if (c.format == .exl3) try x3w.group(&l, "head", c.hidden, c.vocab) else null;
    const norm = try pack.need("norm.weight");
    if (!(norm.is(.bf16, &.{c.hidden}) or norm.is(.f32, &.{c.hidden}))) return error.BadNativeTensor;
    off[2] = try l.add(norm, .f32, align_raw);
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    if (head) |h| try x3w.checkMarker(h, arena.contents()[0..l.size]);
    const head_ref = if (head == null) off[1].ref(arena) else Ref{ .buf = arena };
    const mode: target_quant.named.HeadMode = if (native and c.format == .release_fp8) try target_quant.named.headMode() else .bf16;
    const quant_head = if (mode == .bf16) null else try target_quant.Head.init(a, device, head_ref, c.hidden, c.vocab, mode);
    errdefer if (quant_head) |h| h.deinit();
    if (quant_head) |h| std.log.info("dsv41 target head {t} {d} bytes", .{ mode, h.buf.length() });
    var head_lbf11: ?mtl.lbf11.PackedWeight = null;
    const use_lbf11 = @import("sys").environment.read(bool, "TF_DSV41_LBF11", device.tensorUnits()) catch device.tensorUnits();
    const lbf11_fast = @import("sys").environment.read(bool, "TF_DSV41_LBF11_FAST", false) catch false;
    // The generic split-K encoder changes the accumulation order on small vocabularies.
    const split_k = c.vocab <= 4096 and c.hidden % 1024 == 0;
    if (quant_head == null and head == null and use_lbf11 and !split_k and c.hidden >= 256 and (c.hidden & 255) == 0) {
        if (mtl.lbf11.Packer.load(device, if (lbf11_fast) sources.lbf11_pack else "#define TF_DSV41_LANE_ORDER 1\n" ++ sources.lbf11_pack)) |packer_val| {
            var packer = packer_val;
            defer packer.deinit();
            head_lbf11 = packer.packBuffer(device, head_ref.buf, head_ref.off, c.vocab, c.hidden) catch null;
            if (head_lbf11) |hl| std.log.info("dsv41 LBF11 packed lm_head: {d:.1} MiB ({d} escapes, base={d})", .{ @as(f64, @floatFromInt(hl.packedBytes())) / (1024.0 * 1024.0), hl.total_esc, hl.e_base });
        } else |_| {}
    }
    return .{
        .arena = arena,
        .embed = off[0].ref(arena),
        .head = head_ref,
        .norm = off[2].ref(arena),
        .head_x3 = if (head) |h| x3w.matrix(h, arena) else null,
        .head_lbf11 = head_lbf11,
        .quant_head = quant_head,
    };
}

test "fp8 projection shapes omit indexer on non-index layers and include it when present" {
    var l: Layer = undefined;
    l.wq_a = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 32 };
    l.wkv = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 64 };
    l.wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 96 };
    l.wo_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 64, .n = 16 };
    l.shared = @splat(.{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 128 });
    l.ix_wq_b = null;
    var out: [7]NamedFp8 = undefined;
    const non_index = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 6), non_index.len);
    for (non_index) |sh| try std.testing.expect(!std.mem.eql(u8, sh.name, "ix_wq_b"));
    try std.testing.expectEqualStrings("shared w2", non_index[5].name);
    l.ix_wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 256 };
    const indexed = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 7), indexed.len);
    try std.testing.expectEqualStrings("ix_wq_b", indexed[6].name);
    try std.testing.expectEqual(@as(u32, 256), indexed[6].w.n);
}
