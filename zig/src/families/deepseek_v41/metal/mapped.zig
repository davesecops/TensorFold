//! The release's safetensors shards mapped read-only, each kept as one Metal buffer.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");

const Pack = host.pack.Pack;
const Info = host.pack.Info;

/// A tensor's place in a shard's buffer: its file offset (the buffer starts at the shard's first byte).
pub const Placed = struct { buf: mtl.Buffer, off: usize };

const Shard = struct { file: ?mtl.MappedFile, size: usize, buf: mtl.Buffer };

pub const Stats = struct {
    shards: u32 = 0,
    owned_bytes: u64 = 0,
    /// the bytes of the shard buffers (whole pages of every shard a tensor was placed in)
    wired: u64 = 0,
    tensors: u64 = 0,
    bytes: u64 = 0,
    /// raw tensors the map left to the caller's copy (offset not a multiple of the width the kernel loads)
    refused: u64 = 0,
    refused_bytes: u64 = 0,
};

/// Whether a tensor is part of an Engram embedding table (never resident: the row shards serve them).
pub fn isTable(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".engram.embed.") != null;
}

/// Shards are mapped on first use, so a shard that only holds Engram tables is never mapped.
pub const Map = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    arena: std.heap.ArenaAllocator,
    paths: []const [:0]const u8,
    /// shards where most bytes are Engram table: their other tensors are copied, the shard never wrapped
    table_heavy: []bool,
    shards: []?Shard,
    max_buffer: u64,
    stats: Stats = .{},
    /// Only shards containing routed codes need private storage for the opt-in layout.
    private: []const bool = &.{},
    upload: ?mtl.ResidencySet = null,
    limit: ?u64 = null,

    pub fn ownExperts(m: *Map, pack: *const Pack, limit: ?u64) !void {
        const own = try m.arena.allocator().alloc(bool, m.shards.len);
        @memset(own, false);
        var it = pack.names.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.indexOf(u8, name, ".ffn.experts.") != null and std.mem.endsWith(u8, name, ".weight"))
                own[e.value_ptr.file] = true;
        }
        m.upload = try m.device.residencySet(m.shards.len);
        m.limit = limit;
        m.private = own;
    }

    pub fn finishUpload(m: *Map) void {
        if (m.upload) |set| set.deinit();
        m.upload = null;
    }

    /// Include all previous private shards on each blit so macOS can reclaim the clean source pages first.
    fn uploadShard(m: *Map, f: mtl.MappedFile, opts: usize) !mtl.Buffer {
        const set = m.upload orelse return error.UploadFinished;
        const len = f.bytes.len;
        if (!mtl.ResidencySet.withinUnder("dsv41 FP4 upload", m.stats.wired, 2 * len, m.limit)) return error.FP4LoadLimit;
        const dst = try m.device.buffer(len, opts);
        errdefer dst.deinit();
        const src = try m.device.bufferNoCopy(f.bytes.ptr, len, opts);
        defer src.deinit();
        const queue = try m.device.queue();
        defer queue.deinit();
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        set.add(dst);
        set.commit();
        const cmd = queue.commandBuffer();
        cmd.useResidencySet(set);
        const blit = cmd.blit();
        var off: usize = 0;
        while (off < len) : (off += 1 << 30) blit.copy(src, off, dst, off, @min(len - off, 1 << 30));
        blit.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure() != null) return error.FP4UploadFailed;
        m.stats.owned_bytes += len;
        return dst;
    }

    pub fn open(a: std.mem.Allocator, device: mtl.Device, pack: *const Pack) !Map {
        if (pack.dir.len == 0) return error.HeaderOnlyPack;
        var m: Map = .{ .a = a, .device = device, .arena = std.heap.ArenaAllocator.init(a), .paths = &.{}, .table_heavy = &.{}, .shards = &.{}, .max_buffer = device.maxBufferLength() };
        errdefer m.arena.deinit();
        const n = pack.files.items.len;
        const paths = try m.arena.allocator().alloc([:0]const u8, n);
        for (paths, pack.files.items) |*p, f| p.* = try std.fmt.allocPrintSentinel(m.arena.allocator(), "{s}/{s}", .{ pack.dir, f }, 0);
        const table = try a.alloc(u64, n);
        defer a.free(table);
        const total = try a.alloc(u64, n);
        defer a.free(total);
        @memset(table, 0);
        @memset(total, 0);
        var it = pack.names.iterator();
        while (it.next()) |e| {
            total[e.value_ptr.file] += e.value_ptr.nbytes;
            if (isTable(e.key_ptr.*)) table[e.value_ptr.file] += e.value_ptr.nbytes;
        }
        const heavy = try a.alloc(bool, n);
        errdefer a.free(heavy);
        for (heavy, table, total) |*h, t, all| h.* = t > all / 2;
        const shards = try a.alloc(?Shard, n);
        @memset(shards, null);
        m.paths = paths;
        m.table_heavy = heavy;
        m.shards = shards;
        return m;
    }

    /// Unwraps and unmaps every shard; no Ref into one may be used after.
    pub fn deinit(m: *Map) void {
        m.finishUpload();
        for (m.shards) |s| if (s) |x| {
            x.buf.deinit();
            if (x.file) |file| file.deinit();
        };
        m.a.free(m.shards);
        m.a.free(m.table_heavy);
        m.arena.deinit();
        m.* = undefined;
    }

    fn shard(m: *Map, file: u32) !*Shard {
        if (m.shards[file]) |*s| return s;
        const f = try mtl.MappedFile.open(m.paths[file].ptr);
        errdefer f.deinit();
        if (f.bytes.len > m.max_buffer) return error.ShardExceedsBufferLimit;
        // the buffer stays untracked: weights are written once, before any command reads them
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const own = m.private.len != 0 and m.private[file];
        const buf = if (own) try m.uploadShard(f, opts) else try m.device.bufferNoCopy(f.bytes.ptr, f.bytes.len, opts);
        if (own) f.deinit();
        m.shards[file] = .{ .file = if (own) null else f, .size = f.size, .buf = buf };
        m.stats.shards += 1;
        m.stats.wired += f.bytes.len;
        return &m.shards[file].?;
    }

    /// The tensor's bytes in place when `al` divides its file offset; null: the caller copies it.
    pub fn place(m: *Map, info: Info, al: u32) !?Placed {
        if (m.table_heavy[info.file]) return null;
        if (info.start % al != 0) {
            m.stats.refused += 1;
            m.stats.refused_bytes += info.nbytes;
            return null;
        }
        const s = try m.shard(info.file);
        if (info.start + info.nbytes > s.size) return error.BadSafetensors;
        if (s.file != null) {
            m.stats.tensors += 1;
            m.stats.bytes += info.nbytes;
        }
        return .{ .buf = s.buf, .off = @intCast(info.start) };
    }

    /// Every shard buffer made so far, appended to `out`.
    pub fn buffers(m: *const Map, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (m.shards) |s| if (s) |x| try out.append(a, x.buf);
    }
};
