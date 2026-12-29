//! Apple9 Packed NVFP4 Flash-MLA-512 pipelines, width-independent Split-K geometry, and encoders.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

pub const head_dim: u32 = 512;
pub const window: u32 = 128;
pub const k_tile: u32 = 16;
pub const nvfp4_segs: u32 = 8;
pub const nvfp4_max_heads: u32 = 64;
pub const nvfp4_max_rows: u32 = 16;
pub const nvfp4_max_row_splits: u32 = nvfp4_max_rows * nvfp4_segs;
pub const nvfp4_part_stride: u32 = 516;

pub const nvfp4_source = sources.dsv41.segs_h ++ "\n" ++ @embedFile("csa2_nvfp4_pack.metal") ++ "\n" ++ @embedFile("csa2_nvfp4_dec.metal");

pub const Nvfp4PackArgs = extern struct { row0: u32, count: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Nvfp4PackRowsArgs = extern struct { rows: u32, max_rows: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Nvfp4Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32, o_groups: u32 = 0, pad0: u32 = 0 };

pub const Nvfp4EnvParse = struct { enabled: bool, invalid: bool };

/// Parse `TF_DSV41_KV_NVFP4` (`0/1/true/false/on/off/yes/no`); strictly opt-in (default OFF on all chips).
pub fn parseNvfp4Env(tensor_units: bool, raw_env: ?[]const u8) Nvfp4EnvParse {
    _ = tensor_units;
    if (raw_env) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no")) {
                return .{ .enabled = false, .invalid = false };
            }
            if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "yes")) {
                return .{ .enabled = true, .invalid = false };
            }
            return .{ .enabled = false, .invalid = true };
        }
    }
    return .{ .enabled = false, .invalid = false };
}

/// Opt-in gate for packed NVFP4 Flash-MLA (`default OFF` unless `TF_DSV41_KV_NVFP4=1/true/on/yes`).
pub fn nvfp4Enabled(tensor_units: bool, raw_env: ?[]const u8) bool {
    return parseNvfp4Env(tensor_units, raw_env).enabled;
}

/// Occupancy-tuned head-group tile (1 -> 16, 2 -> 32, 4 -> 64 heads/TG); all three are bit-identical.
pub fn nvfp4HeadTile(heads: u32, rows: u32) u32 {
    if (heads <= 16) return 1;
    if (heads <= 32) return 2;
    if (rows <= 2 or rows == 5) return 1;
    if (rows <= 6) return 2;
    return 4;
}

/// Width-independent per-row segment key count (matches `tf_nvfp4_per` in `csa2_nvfp4_pack.metal`).
pub fn nvfp4Per(total: u32) u32 {
    if (total <= window) return total;
    return ((total + k_tile * nvfp4_segs - 1) / (k_tile * nvfp4_segs)) * k_tile;
}

/// Fixed width-independent Split-K partition count (`8` for every launch width `1..16`, `<= 128` row-splits).
pub fn nvfp4Splits(rows: u32, max_keys: u32) u32 {
    _ = max_keys;
    if (rows == 0 or rows > nvfp4_max_rows) return 1;
    return nvfp4_segs;
}

pub fn nvfp4PartsBytes() usize {
    return @as(usize, nvfp4_max_row_splits) * nvfp4_max_heads * nvfp4_part_stride * 4;
}

/// Generic NVFP4 pipeline bundle parameterized over `Mtl` so CPU host tests can inject failures at every init step.
pub fn PipelinesFor(comptime Mtl: type) type {
    return struct {
        const Self = @This();
        pack_range: Mtl.Pipeline,
        pack_rows: Mtl.Pipeline,
        part_h16: Mtl.Pipeline,
        part_h32: Mtl.Pipeline,
        part_h64: Mtl.Pipeline,
        part_segs_h16: Mtl.Pipeline,
        part_segs_h32: Mtl.Pipeline,
        part_segs_h64: Mtl.Pipeline,
        merge: Mtl.Pipeline,
        parts: Mtl.Buffer,

        pub fn loadSource(device: Mtl.Device, text: []const u8) !Self {
            const lib = try Mtl.Library.fromSource(device, text, Mtl.CompileOptions.mlx());
            defer lib.deinit();
            return loadFromLib(device, lib);
        }

        pub fn loadFromLib(device: Mtl.Device, lib: Mtl.Library) !Self {
            var np: Self = undefined;
            np.pack_range = try Mtl.Pipeline.init(device, lib, "tf_dsv41_kv_pack_nvfp4", false);
            errdefer np.pack_range.deinit();
            np.pack_rows = try Mtl.Pipeline.init(device, lib, "tf_dsv41_kv_pack_nvfp4_rows", false);
            errdefer np.pack_rows.deinit();
            np.part_h16 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h16", false);
            errdefer np.part_h16.deinit();
            np.part_h32 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h32", false);
            errdefer np.part_h32.deinit();
            np.part_h64 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h64", false);
            errdefer np.part_h64.deinit();
            np.part_segs_h16 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_segs_h16", false);
            errdefer np.part_segs_h16.deinit();
            np.part_segs_h32 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_segs_h32", false);
            errdefer np.part_segs_h32.deinit();
            np.part_segs_h64 = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_segs_h64", false);
            errdefer np.part_segs_h64.deinit();
            np.merge = try Mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_merge_bf16", false);
            errdefer np.merge.deinit();
            np.parts = try device.buffer(nvfp4PartsBytes(), Mtl.ResourceOptions.private);
            return np;
        }

        pub fn deinit(np: *Self) void {
            np.parts.deinit();
            np.merge.deinit();
            np.part_segs_h64.deinit();
            np.part_segs_h32.deinit();
            np.part_segs_h16.deinit();
            np.part_h64.deinit();
            np.part_h32.deinit();
            np.part_h16.deinit();
            np.pack_rows.deinit();
            np.pack_range.deinit();
        }
    };
}

pub const Nvfp4Pipelines = PipelinesFor(mtl);

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

/// Pack contiguous BF16 compressed pool rows `[row0 .. row0 + count)` into the 288 B/row NVFP4 shadow cache.
pub fn encodeKvPackNvfp4(np: *const Nvfp4Pipelines, e: mtl.ComputeEncoder, pool_ref: Ref, fp4_ref: Ref, row0: u32, count: u32) void {
    if (count == 0) return;
    e.setPipeline(np.pack_range);
    e.setBuffer(pool_ref.buf, pool_ref.off, 0);
    e.setBuffer(fp4_ref.buf, fp4_ref.off, 1);
    e.setValue(Nvfp4PackArgs{ .row0 = row0, .count = count }, 2);
    e.dispatchGroups(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Pack only this decode launch's newly published compressed rows `dest[0..rows-1]` (>= 0) into the NVFP4 cache.
pub fn encodeKvPackNvfp4Rows(np: *const Nvfp4Pipelines, e: mtl.ComputeEncoder, pool_ref: Ref, fp4_ref: Ref, dest_ref: Ref, rows: u32, max_rows: u32) void {
    if (rows == 0) return;
    e.setPipeline(np.pack_rows);
    e.setBuffer(pool_ref.buf, pool_ref.off, 0);
    e.setBuffer(fp4_ref.buf, fp4_ref.off, 1);
    e.setBuffer(dest_ref.buf, dest_ref.off, 2);
    e.setValue(Nvfp4PackRowsArgs{ .rows = rows, .max_rows = max_rows }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Single-slot width-independent Apple9 Packed NVFP4 Flash-MLA decode (with optional fused 0-ULP `o_groups` act_quant).
pub fn encodeDecode(
    np: *const Nvfp4Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    w: Ref,
    c_fp4: Ref,
    idx: Ref,
    meta: Ref,
    sk: Ref,
    cs: Ref,
    out: Ref,
    rows: u32,
    heads: u32,
    scale_val: f32,
    o_groups: u32,
) !void {
    if (rows == 0 or rows > nvfp4_max_rows or heads == 0 or heads > nvfp4_max_heads) return error.BadAttnShape;
    const hg = nvfp4HeadTile(heads, rows);
    const head_tile: u32 = hg * 16;
    const h_groups: u32 = (heads + head_tile - 1) / head_tile;
    const tg_threads: u32 = hg * 128;
    const args: Nvfp4Args = .{ .rows = rows, .heads = heads, .scale = scale_val, .splits = nvfp4_segs, .o_groups = o_groups };
    const part_pipe = switch (hg) {
        1 => np.part_h16,
        2 => np.part_h32,
        else => np.part_h64,
    };
    e.setPipeline(part_pipe);
    for ([_]Ref{ q, w, c_fp4, idx, meta }, 0..) |r, bi| e.setBuffer(r.buf, r.off, bi);
    e.setBuffer(np.parts, 0, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(rows, h_groups, args.splits), mtl.Size.of(tg_threads, 1, 1));
    e.barrier();
    encodeMerge(np, e, meta, sk, cs, out, args);
}

/// Multi-slot width-independent Flash-MLA decode over `TfDsv41Seg`, bit-identical to single-slot `encodeDecode`.
pub fn encodeDecodeSegs(
    np: *const Nvfp4Pipelines,
    e: mtl.ComputeEncoder,
    q: Ref,
    idx: Ref,
    meta: Ref,
    sk: Ref,
    cs: Ref,
    out: Ref,
    segs_ref: Ref,
    slots_ref: Ref,
    rows: u32,
    heads: u32,
    scale_val: f32,
    o_groups: u32,
) !void {
    if (rows == 0 or rows > nvfp4_max_rows or heads == 0 or heads > nvfp4_max_heads) return error.BadAttnShape;
    const hg = nvfp4HeadTile(heads, rows);
    const head_tile: u32 = hg * 16;
    const h_groups: u32 = (heads + head_tile - 1) / head_tile;
    const tg_threads: u32 = hg * 128;
    const args: Nvfp4Args = .{ .rows = rows, .heads = heads, .scale = scale_val, .splits = nvfp4_segs, .o_groups = o_groups };
    const part_pipe = switch (hg) {
        1 => np.part_segs_h16,
        2 => np.part_segs_h32,
        else => np.part_segs_h64,
    };
    e.setPipeline(part_pipe);
    for ([_]Ref{ q, idx, meta }, 0..) |r, bi| e.setBuffer(r.buf, r.off, bi);
    e.setBuffer(np.parts, 0, 3);
    e.setValue(args, 4);
    e.setBuffer(segs_ref.buf, segs_ref.off, 5);
    e.setBuffer(slots_ref.buf, slots_ref.off, 6);
    e.dispatchGroups(mtl.Size.of(rows, h_groups, args.splits), mtl.Size.of(tg_threads, 1, 1));
    e.barrier();
    encodeMerge(np, e, meta, sk, cs, out, args);
}

fn encodeMerge(np: *const Nvfp4Pipelines, e: mtl.ComputeEncoder, meta: Ref, sk: Ref, cs: Ref, out: Ref, args: Nvfp4Args) void {
    e.setPipeline(np.merge);
    e.setBuffer(np.parts, 0, 0);
    e.setBuffer(meta.buf, meta.off, 1);
    e.setBuffer(sk.buf, sk.off, 2);
    e.setBuffer(cs.buf, cs.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(args.rows, args.heads, 1), mtl.Size.of(32, 1, 1));
}
