//! Direct-IO (F_NOCACHE) loader and strict validator for LQ3P v1 and LQ26 v2 routed packs.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const core = @import("core");

const Config = host.config.Config;
const lq26 = @import("weights_laneq26.zig");
const pack_read = host.pack_read;
const direct = core.direct_io;

pub const magic = [4]u8{ 'L', 'Q', '3', 'P' };
pub const version: u32 = 1;
pub const default_sign_seed: u32 = 0xD541C201;
pub const max_w13_sign_words: usize = 160;
pub const max_w2_sign_words: usize = 72;
pub const section_align: u64 = 64;
pub const section_off_align: u64 = 256;
pub const bytes_per_slab: u64 = 384;
pub const header_pad_off: u64 = 16384;

/// Fixed 1088-byte LQ3P v1 header matching `tools/laneq_proto/laneq_pack_abi.h`.
pub const PackHeader = extern struct {
    magic: [4]u8,
    version: u32,
    layer_idx: u32,
    experts: u32,
    hidden: u32,
    expert_width: u32,
    use_k_h128: u32,
    sign_seed: u32,
    w13_packed_off: u64,
    w13_packed_size: u64,
    w13_scales_off: u64,
    w13_scales_size: u64,
    w2_packed_off: u64,
    w2_packed_size: u64,
    w2_scales_off: u64,
    w2_scales_size: u64,
    total_file_bytes: u64,
    reserved0: u64,
    w13_sign_bits: [max_w13_sign_words]u32,
    w2_sign_bits: [max_w2_sign_words]u32,
    pad_tail: [12]u32,
};

/// GPU matrix descriptor (32 bytes, matches `Lq3Matrix` in laneq3p0_routed.metal).
pub const MatrixDesc = extern struct {
    q_lo: u64,
    q_hi_sgn: u64,
    row_scale: u64,
    pad0: u64 = 0,
};

/// GPU expert descriptor (96 bytes, matches `Lq3Expert` in laneq3p0_routed.metal).
pub const ExpertDesc = extern struct {
    w1: MatrixDesc,
    w3: MatrixDesc,
    w2: MatrixDesc,
};

comptime {
    if (@sizeOf(PackHeader) != 1088) @compileError("PackHeader must be 1088 bytes");
    if (@sizeOf(MatrixDesc) != 32) @compileError("MatrixDesc must be 32 bytes");
    if (@sizeOf(ExpertDesc) != 96) @compileError("ExpertDesc must be 96 bytes");
}

pub const Layer = struct {
    payload: mtl.Buffer,
    /// Holds `ExpertDesc[experts]` at off 0, `w13_sign_bits` at `signs_w13_off`, `w2_sign_bits` at `signs_w2_off`.
    table: mtl.Buffer,
    experts: u32,
    hidden: u32,
    expert_width: u32,
    payload_bytes: u64,
    signs_w13_off: usize,
    signs_w2_off: usize,

    pub fn deinit(self: *Layer) void {
        self.table.deinit();
        self.payload.deinit();
    }
};

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Deterministic Rademacher sign bitmask generator, bit-exact to `laneq3p0_gen_global_signs` in `laneq3p0.c`.
pub fn genGlobalSigns(k: u32, seed: u32, out: []u32) void {
    const words = (k + 31) / 32;
    var st: u64 = (@as(u64, seed) << 32) ^ @as(u64, k) ^ 0xA9F2D601C3E57B29;
    for (0..words) |w| out[w] = @truncate(splitmix64(&st));
    for (words..out.len) |w| out[w] = 0;
}

pub const ExpectedLayout = struct {
    w13_mat_bytes: u64,
    w13_qlo_bytes: u64,
    w13_sc_stride: u64,
    w2_mat_bytes: u64,
    w2_qlo_bytes: u64,
    w2_sc_stride: u64,
    w13_packed_size: u64,
    w13_scales_size: u64,
    w2_packed_size: u64,
    w2_scales_size: u64,
};

pub fn expectedLayout(experts: u32, hidden: u32, expert_width: u32) !ExpectedLayout {
    if (experts == 0 or experts > 1024 or hidden == 0 or expert_width == 0) return error.InvalidLaneQGeometry;
    if ((hidden & 127) != 0 or (expert_width & 127) != 0) return error.InvalidLaneQGeometry;
    if (hidden / 32 > max_w13_sign_words or expert_width / 32 > max_w2_sign_words) return error.InvalidLaneQGeometry;
    const n_slabs_w13 = @as(u64, expert_width / 8) * @as(u64, hidden / 128);
    const n_slabs_w2 = @as(u64, hidden / 8) * @as(u64, expert_width / 128);
    const w13_mat = n_slabs_w13 * bytes_per_slab;
    const w2_mat = n_slabs_w2 * bytes_per_slab;
    const w13_sc = std.mem.alignForward(u64, @as(u64, expert_width) * 4, section_align);
    const w2_sc = std.mem.alignForward(u64, @as(u64, hidden) * 4, section_align);
    return .{
        .w13_mat_bytes = w13_mat,
        .w13_qlo_bytes = n_slabs_w13 * 256,
        .w13_sc_stride = w13_sc,
        .w2_mat_bytes = w2_mat,
        .w2_qlo_bytes = n_slabs_w2 * 256,
        .w2_sc_stride = w2_sc,
        .w13_packed_size = @as(u64, experts) * 2 * w13_mat,
        .w13_scales_size = @as(u64, experts) * 2 * w13_sc,
        .w2_packed_size = @as(u64, experts) * w2_mat,
        .w2_scales_size = @as(u64, experts) * w2_sc,
    };
}

fn alignUpChecked(v: u64, a: u64) !u64 {
    const sum = std.math.add(u64, v, a - 1) catch return error.InvalidLaneQSectionSize;
    return sum & ~(a - 1);
}

/// Validates every field of `hdr` against `file_size`, `expected_layer`, and `c`.
pub fn validateHeader(hdr: *const PackHeader, file_size: u64, expected_layer: u32, c: *const Config) !ExpectedLayout {
    if (std.mem.eql(u8, &hdr.magic, "LQ26")) return lq26.validateHeader(hdr, file_size, expected_layer, c);
    if (!std.mem.eql(u8, &hdr.magic, &magic)) return error.InvalidLaneQMagic;
    if (hdr.version != version) return error.UnsupportedLaneQVersion;
    if (hdr.layer_idx != expected_layer) return error.LaneQLayerMismatch;
    const ex = c.expertsOf(expected_layer);
    if (hdr.experts != ex.count or hdr.hidden != c.hidden or hdr.expert_width != c.expert_width)
        return error.InvalidLaneQGeometry;
    if (hdr.use_k_h128 != 1) return error.InvalidLaneQMode;
    if (hdr.reserved0 != 0) return error.InvalidLaneQHeader;
    for (hdr.pad_tail) |p| if (p != 0) return error.InvalidLaneQHeader;

    const lay = try expectedLayout(hdr.experts, hdr.hidden, hdr.expert_width);
    if (hdr.w13_packed_size != lay.w13_packed_size or
        hdr.w13_scales_size != lay.w13_scales_size or
        hdr.w2_packed_size != lay.w2_packed_size or
        hdr.w2_scales_size != lay.w2_scales_size) return error.InvalidLaneQSectionSize;

    // Require canonical v1 offsets: payload at 16384 and contiguous 256B-aligned sections.
    if (hdr.w13_packed_off != header_pad_off) return error.InvalidLaneQAlignment;

    const w13_p_end = std.math.add(u64, hdr.w13_packed_off, hdr.w13_packed_size) catch return error.InvalidLaneQSectionSize;
    const want_w13_s_off = try alignUpChecked(w13_p_end, section_off_align);
    if (hdr.w13_scales_off < w13_p_end) return error.InvalidLaneQSectionOverlap;
    if (hdr.w13_scales_off != want_w13_s_off) return error.InvalidLaneQAlignment;

    const w13_s_end = std.math.add(u64, hdr.w13_scales_off, hdr.w13_scales_size) catch return error.InvalidLaneQSectionSize;
    const want_w2_p_off = try alignUpChecked(w13_s_end, section_off_align);
    if (hdr.w2_packed_off < w13_s_end) return error.InvalidLaneQSectionOverlap;
    if (hdr.w2_packed_off != want_w2_p_off) return error.InvalidLaneQAlignment;

    const w2_p_end = std.math.add(u64, hdr.w2_packed_off, hdr.w2_packed_size) catch return error.InvalidLaneQSectionSize;
    const want_w2_s_off = try alignUpChecked(w2_p_end, section_off_align);
    if (hdr.w2_scales_off < w2_p_end) return error.InvalidLaneQSectionOverlap;
    if (hdr.w2_scales_off != want_w2_s_off) return error.InvalidLaneQAlignment;

    const w2_s_end = std.math.add(u64, hdr.w2_scales_off, hdr.w2_scales_size) catch return error.InvalidLaneQSectionSize;
    if (hdr.total_file_bytes != w2_s_end or file_size != hdr.total_file_bytes) return error.InvalidLaneQFileSize;

    var want_w13: [max_w13_sign_words]u32 = undefined;
    var want_w2: [max_w2_sign_words]u32 = undefined;
    genGlobalSigns(hdr.hidden, hdr.sign_seed, &want_w13);
    genGlobalSigns(hdr.expert_width, hdr.sign_seed, &want_w2);
    if (!std.mem.eql(u32, &hdr.w13_sign_bits, &want_w13) or !std.mem.eql(u32, &hdr.w2_sign_bits, &want_w2))
        return error.InvalidLaneQSigns;
    return lay;
}

/// Checks every `row_scale` float in the loaded payload buffer is finite.
pub fn validateScales(hdr: *const PackHeader, lay: ExpectedLayout, payload: []const u8) !void {
    const base = hdr.w13_packed_off;
    const w13_rel: usize = @intCast(hdr.w13_scales_off - base);
    const w2_rel: usize = @intCast(hdr.w2_scales_off - base);
    for (0..hdr.experts) |e| {
        for (0..2) |m| {
            const off = w13_rel + @as(usize, @intCast((e * 2 + m) * lay.w13_sc_stride));
            const sc = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(payload[off..][0 .. @as(usize, hdr.expert_width) * 4])));
            for (sc) |v| if (!std.math.isFinite(v)) return error.NonFiniteLaneQScale;
        }
        const off2 = w2_rel + @as(usize, @intCast(e * lay.w2_sc_stride));
        const sc2 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(payload[off2..][0 .. @as(usize, hdr.hidden) * 4])));
        for (sc2) |v| if (!std.math.isFinite(v)) return error.NonFiniteLaneQScale;
    }
}

/// Populates `ExpertDesc[E]` using `payload_gpu_addr` (base of `[w13_packed_off .. total_file_bytes)`).
pub fn fillExpertTable(hdr: *const PackHeader, lay: ExpectedLayout, payload_gpu_addr: u64, out: []ExpertDesc) void {
    const base = hdr.w13_packed_off;
    const w13_p_rel = hdr.w13_packed_off - base;
    const w13_s_rel = hdr.w13_scales_off - base;
    const w2_p_rel = hdr.w2_packed_off - base;
    const w2_s_rel = hdr.w2_scales_off - base;
    for (out, 0..) |*dst, e| {
        const eu: u64 = @intCast(e);
        const w1_p = payload_gpu_addr + w13_p_rel + (eu * 2) * lay.w13_mat_bytes;
        const w3_p = payload_gpu_addr + w13_p_rel + (eu * 2 + 1) * lay.w13_mat_bytes;
        const w2_p = payload_gpu_addr + w2_p_rel + eu * lay.w2_mat_bytes;
        const w1_s = payload_gpu_addr + w13_s_rel + (eu * 2) * lay.w13_sc_stride;
        const w3_s = payload_gpu_addr + w13_s_rel + (eu * 2 + 1) * lay.w13_sc_stride;
        const w2_s = payload_gpu_addr + w2_s_rel + eu * lay.w2_sc_stride;
        dst.* = .{
            .w1 = .{ .q_lo = w1_p, .q_hi_sgn = w1_p + lay.w13_qlo_bytes, .row_scale = w1_s },
            .w3 = .{ .q_lo = w3_p, .q_hi_sgn = w3_p + lay.w13_qlo_bytes, .row_scale = w3_s },
            .w2 = .{ .q_lo = w2_p, .q_hi_sgn = w2_p + lay.w2_qlo_bytes, .row_scale = w2_s },
        };
    }
}

pub const Format = enum {
    laneq3p0,
    laneq2p6,

    pub fn path(fmt: Format, buf: []u8, dir: []const u8, layer: u32) ![:0]const u8 {
        if (dir.len == 0 or buf.len < 2) return error.InvalidLaneQDir;
        const ext = if (fmt == .laneq2p6) "lq26" else "lq3";
        const raw = std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/layer_{d:0>2}.{s}", .{ dir, layer, ext }) catch return error.NameTooLong;
        buf[raw.len] = 0;
        return buf[0..raw.len :0];
    }
};

pub const Directory = struct { dir: []const u8, format: Format };

pub fn formatLayerPath(buf: []u8, dir: []const u8, layer: u32) ![:0]const u8 {
    return Format.laneq3p0.path(buf, dir, layer);
}

pub fn validateDir(io: std.Io, dir: []const u8, c: *const Config, first: u32) !void {
    _ = try inspectDir(io, dir, c, first);
}

/// Pin the format once before allocating buffers. Reject ambiguous and mixed directories.
pub fn inspectDir(io: std.Io, dir: []const u8, c: *const Config, first: u32) !Directory {
    if (first >= c.layers) return error.LayerOrder;
    var selected: ?Format = null;
    var buf: [4096]u8 = undefined;
    for (first..c.layers) |layer| {
        var found = false;
        for ([_]Format{ .laneq3p0, .laneq2p6 }) |fmt| {
            const name = try fmt.path(&buf, dir, @intCast(layer));
            const st = std.Io.Dir.cwd().statFile(io, name, .{}) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            if (st.kind != .file) return error.InvalidLaneQFile;
            if (found or (selected != null and selected.? != fmt)) return error.MixedLaneQFormats;
            selected = fmt;
            found = true;
        }
        if (!found) return error.MissingLaneQLayer;
    }
    return .{ .dir = dir, .format = selected.? };
}

const RawFile = struct {
    df: ?direct.File,
    bf: ?std.Io.File,
    io: std.Io,
    gpa: std.mem.Allocator,
    scratch: direct.Buffer = &.{},

    fn open(gpa: std.mem.Allocator, io: std.Io, path: [:0]const u8) !RawFile {
        // Request F_NOCACHE (macOS) / O_DIRECT (Linux) via pack_read to keep 204 GB pack out of macOS UBC.
        if (try pack_read.openDirectWith(path, true)) |f| {
            return .{ .df = f, .bf = null, .io = io, .gpa = gpa };
        }
        if (@import("builtin").os.tag == .macos) return error.LaneQNoCacheUnavailable;
        const bf = try std.Io.Dir.cwd().openFile(io, path, .{});
        return .{ .df = null, .bf = bf, .io = io, .gpa = gpa };
    }

    fn close(self: *RawFile) void {
        if (self.df) |*f| f.close();
        if (self.bf) |f| f.close(self.io);
        if (self.scratch.len > 0) self.gpa.free(self.scratch);
        self.* = undefined;
    }

    fn readAll(self: *RawFile, out: []u8, offset: u64) !void {
        if (self.df) |f| return pack_read.readDirect(self.gpa, f, &self.scratch, out, offset);
        if (try self.bf.?.readPositionalAll(self.io, out, offset) != out.len) return error.ShortRead;
    }
};

pub const CpuLoaded = struct {
    hdr: PackHeader,
    lay: ExpectedLayout,
    payload: []align(64) u8,

    pub fn deinit(self: *CpuLoaded, a: std.mem.Allocator) void {
        a.free(self.payload);
    }
};

const OpenedLayer = struct {
    rf: RawFile,
    hdr: PackHeader,
    lay: ExpectedLayout,
    payload_len: usize,

    fn open(a: std.mem.Allocator, io: std.Io, path: [:0]const u8, layer: u32, c: *const Config) !OpenedLayer {
        var rf = try RawFile.open(a, io, path);
        errdefer rf.close();
        const file: std.Io.File = rf.bf orelse .{ .handle = rf.df.?.fd, .flags = .{ .nonblocking = false } };
        const st = try file.stat(io);
        const file_size: u64 = @intCast(st.size);
        if (st.kind != .file or file_size < header_pad_off) return error.InvalidLaneQFileSize;
        var page: [header_pad_off]u8 align(8) = undefined;
        try rf.readAll(&page, 0);
        if (!std.mem.allEqual(u8, page[@sizeOf(PackHeader)..], 0)) return error.InvalidLaneQHeader;
        const hdr = std.mem.bytesToValue(PackHeader, page[0..@sizeOf(PackHeader)]);
        if ((hdr.version == 2) != std.mem.endsWith(u8, path, ".lq26")) return error.MixedLaneQFormats;
        const lay = try validateHeader(&hdr, file_size, layer, c);
        return .{ .rf = rf, .hdr = hdr, .lay = lay, .payload_len = @intCast(hdr.total_file_bytes - hdr.w13_packed_off) };
    }
};

/// Pure-CPU F_NOCACHE reader + strict validator (shared by GPU loader and host unit tests).
pub fn readValidatedCpu(a: std.mem.Allocator, io: std.Io, path: [:0]const u8, layer: u32, c: *const Config) !CpuLoaded {
    var opened = try OpenedLayer.open(a, io, path, layer, c);
    defer opened.rf.close();
    const payload = try a.alignedAlloc(u8, .@"64", opened.payload_len);
    errdefer a.free(payload);
    try opened.rf.readAll(payload, opened.hdr.w13_packed_off);
    if (opened.hdr.version == 2) try lq26.validateTables(&opened.hdr, opened.lay, payload, 0, null) else try validateScales(&opened.hdr, opened.lay, payload);
    return .{ .hdr = opened.hdr, .lay = opened.lay, .payload = payload };
}

/// Reads `{dir}/layer_{layer:0>2}.lq3` via F_NOCACHE directly into per-layer Metal buffers.
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: Directory, c: *const Config, layer: u32) !Layer {
    var path_buf: [4096]u8 = undefined;
    const path = try dir.format.path(&path_buf, dir.dir, layer);
    var opened = try OpenedLayer.open(a, io, path, layer, c);
    defer opened.rf.close();
    const payload = try device.buffer(@max(opened.payload_len, 256), mtl.ResourceOptions.shared_untracked);
    errdefer payload.deinit();
    try opened.rf.readAll(payload.contents()[0..opened.payload_len], opened.hdr.w13_packed_off);

    const hdr = opened.hdr;
    const lay = opened.lay;
    const payload_len = opened.payload_len;

    const desc_bytes = @as(usize, hdr.experts) * @sizeOf(ExpertDesc);
    const signs_w13_off = std.mem.alignForward(usize, desc_bytes, 256);
    const signs_w2_off = std.mem.alignForward(usize, signs_w13_off + max_w13_sign_words * 4, 256);
    const table_len = std.mem.alignForward(usize, signs_w2_off + max_w2_sign_words * 4, 256);
    const table = try device.buffer(table_len, mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    @memset(table.contents()[0..table_len], 0);
    const out = table.slice(ExpertDesc, hdr.experts);
    const bytes = payload.contents()[0..payload_len];
    if (dir.format == .laneq2p6) {
        try lq26.validateTables(&hdr, lay, bytes, payload.gpuAddress(), out);
    } else {
        try validateScales(&hdr, lay, bytes);
        _ = std.math.add(u64, payload.gpuAddress(), payload_len) catch return error.InvalidLaneQSectionSize;
        fillExpertTable(&hdr, lay, payload.gpuAddress(), out);
    }
    @memcpy(table.contents()[signs_w13_off..][0 .. max_w13_sign_words * 4], std.mem.sliceAsBytes(&hdr.w13_sign_bits));
    @memcpy(table.contents()[signs_w2_off..][0 .. max_w2_sign_words * 4], std.mem.sliceAsBytes(&hdr.w2_sign_bits));

    return .{
        .payload = payload,
        .table = table,
        .experts = hdr.experts,
        .hidden = hdr.hidden,
        .expert_width = hdr.expert_width,
        .payload_bytes = payload_len,
        .signs_w13_off = signs_w13_off,
        .signs_w2_off = signs_w2_off,
    };
}
