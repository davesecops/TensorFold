//! Bounded SSD routed-expert trellis residency (FSR) for Hybrid EXL3 DeepSeek-V4.1 on Metal (INNOV-41/44/45/47).
//! Keeps per-expert suh/svh scales resident (~0.64 GiB across all 40x384 experts) so each cold expert miss
//! issues only 3 large contiguous uncached F_NOCACHE reads (w1, w3, w2 trellises) instead of 9.
//! Supports:
//!  - INNOV-47: Non-uniform early-layer full pinning (zero sync, zero SSD misses on layers [first .. first+P))
//!  - INNOV-45: Frequency-heat eviction (cache.Heat with 32-pass slow decay) + persistent N-thread F_NOCACHE pread pool
//!  - INNOV-44: Exact-picks prefill shared-expert/ANE overlap flag + per-layer pick/miss telemetry histogram
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const fsr = @import("fsr");
const x3 = @import("exl3_proj").exl3_projection;

const Config = host.config.Config;
const Pack = host.pack.Pack;
const names = host.names;

/// Three stored trellis tensors per routed EXL3 expert: w1.trellis, w3.trellis, w2.trellis.
pub const components: usize = 3;

pub const Options = struct {
    pin_layers: u32 = 0,
    use_heat: bool = false,
    io_threads: u32 = 0,
    prefill_overlap: bool = false,
    decode_overlap: bool = true,
    forecast: bool = false,
};

pub const Stats = struct {
    slots: usize,
    pinned_layers: u32,
    pinned_slots: usize,
    dyn_slots: usize,
    total_experts: usize,
    slabs_bytes: u64,
    ensure_calls: u64,
    unique_picks: u64,
    demand_hits: u64,
    demand_misses: u64,
    read_calls: u64,
    read_bytes: u64,
    logical_bytes: u64,
    ensure_ns: u64,
};

/// Persistent N-thread F_NOCACHE pread worker pool (INNOV-45) to saturate Apple Silicon NVMe queue depth.
pub const IoPool = struct {
    const c = std.c;
    a: std.mem.Allocator,
    workers: []std.Thread,
    mu: c.pthread_mutex_t = .{},
    wake: c.pthread_cond_t = .{},
    done_cv: c.pthread_cond_t = .{},
    err_mu: c.pthread_mutex_t = .{},
    gen: u64 = 0,
    quit: bool = false,
    active_workers: usize = 0,
    cur_files: []const fsr.file.File = &.{},
    cur_reqs: []const fsr.reader.Request = &.{},
    next_idx: std.atomic.Value(usize) = .init(0),
    calls_acc: std.atomic.Value(u64) = .init(0),
    bytes_acc: std.atomic.Value(u64) = .init(0),
    has_err: std.atomic.Value(bool) = .init(false),
    first_err: ?anyerror = null,

    pub fn init(a: std.mem.Allocator, threads: u32) !*IoPool {
        const total = @max(threads, 1);
        const bg_count: usize = @intCast(total - 1);
        const self = try a.create(IoPool);
        errdefer a.destroy(self);
        const workers = try a.alloc(std.Thread, bg_count);
        errdefer a.free(workers);
        self.* = .{ .a = a, .workers = workers };
        var started: usize = 0;
        errdefer {
            _ = c.pthread_mutex_lock(&self.mu);
            self.quit = true;
            _ = c.pthread_cond_broadcast(&self.wake);
            _ = c.pthread_mutex_unlock(&self.mu);
            for (workers[0..started]) |w| w.join();
        }
        for (0..bg_count) |i| {
            workers[i] = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, workerLoop, .{self});
            started += 1;
        }
        return self;
    }

    pub fn deinit(self: *IoPool) void {
        _ = c.pthread_mutex_lock(&self.mu);
        self.quit = true;
        _ = c.pthread_cond_broadcast(&self.wake);
        _ = c.pthread_mutex_unlock(&self.mu);
        for (self.workers) |w| w.join();
        self.a.free(self.workers);
        self.a.destroy(self);
    }

    fn readOne(files: []const fsr.file.File, req: fsr.reader.Request, calls: *u64, bytes: *u64) !void {
        var at: usize = 0;
        while (at < req.destination.len) {
            const n = try files[req.span.file].readAt(0, req.destination[at..], req.span.offset + at);
            calls.* += 1;
            if (n == 0) return error.ShortRead;
            if (n > req.destination.len - at) return error.InvalidReadCount;
            bytes.* += n;
            at += n;
        }
    }

    fn runWork(self: *IoPool) void {
        var local_calls: u64 = 0;
        var local_bytes: u64 = 0;
        while (!self.has_err.load(.monotonic)) {
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= self.cur_reqs.len) break;
            readOne(self.cur_files, self.cur_reqs[idx], &local_calls, &local_bytes) catch |err| {
                _ = c.pthread_mutex_lock(&self.err_mu);
                if (self.first_err == null) self.first_err = err;
                _ = c.pthread_mutex_unlock(&self.err_mu);
                self.has_err.store(true, .release);
                break;
            };
        }
        if (local_calls > 0) _ = self.calls_acc.fetchAdd(local_calls, .monotonic);
        if (local_bytes > 0) _ = self.bytes_acc.fetchAdd(local_bytes, .monotonic);
    }

    fn workerLoop(self: *IoPool) void {
        var seen: u64 = 0;
        while (true) {
            _ = c.pthread_mutex_lock(&self.mu);
            while (self.gen == seen and !self.quit) _ = c.pthread_cond_wait(&self.wake, &self.mu);
            const quitting = self.quit;
            seen = self.gen;
            _ = c.pthread_mutex_unlock(&self.mu);
            if (quitting) return;
            self.runWork();
            _ = c.pthread_mutex_lock(&self.mu);
            self.active_workers -= 1;
            if (self.active_workers == 0) _ = c.pthread_cond_signal(&self.done_cv);
            _ = c.pthread_mutex_unlock(&self.mu);
        }
    }

    pub fn readMany(self: *IoPool, files: []const fsr.file.File, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        for (requests) |req| {
            if (req.span.file >= files.len) return error.NoFile;
            if (req.span.length != req.destination.len or req.span.offset > std.math.maxInt(i64))
                return error.InvalidTensorSpan;
        }
        if (requests.len == 0) return;
        if (requests.len == 1 or self.workers.len == 0) {
            for (requests) |req| try readOne(files, req, &stats.calls, &stats.bytes);
            return;
        }
        _ = c.pthread_mutex_lock(&self.mu);
        self.cur_files = files;
        self.cur_reqs = requests;
        self.next_idx.store(0, .monotonic);
        self.calls_acc.store(0, .monotonic);
        self.bytes_acc.store(0, .monotonic);
        self.has_err.store(false, .monotonic);
        self.first_err = null;
        self.active_workers = self.workers.len;
        self.gen += 1;
        _ = c.pthread_cond_broadcast(&self.wake);
        _ = c.pthread_mutex_unlock(&self.mu);

        self.runWork();

        _ = c.pthread_mutex_lock(&self.mu);
        while (self.active_workers > 0) _ = c.pthread_cond_wait(&self.done_cv, &self.mu);
        const err = self.first_err;
        _ = c.pthread_mutex_unlock(&self.mu);

        stats.calls += self.calls_acc.load(.monotonic);
        stats.bytes += self.bytes_acc.load(.monotonic);
        if (err) |e| return e;
    }
};

/// Uncached macOS shard reader backing ArenaOf(Source, 3) with rolling coalesced AIO or parallel pread pool.
pub const Source = struct {
    pub const rolling_reads = true;
    pub const ahead_batch: usize = 24;
    files: []const fsr.file.File,
    io_pool: ?*IoPool = null,
    ahead_io_pool: ?*IoPool = null,

    pub fn fileSize(s: Source, which: usize) !u64 {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].fileSize(0);
    }

    pub fn readAt(s: Source, which: usize, out: []u8, offset: u64) !usize {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].readAt(0, out, offset);
    }

    pub fn readMany(s: Source, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        if (s.io_pool) |iop| return iop.readMany(s.files, requests, stats);
        return fsr.io_macos.readMany(s.files, requests, stats);
    }

    /// Background forecast worker uses its own dedicated IoPool so it saturates NVMe without racing demand's IoPool.
    pub fn forAhead(s: Source) Source {
        return .{ .files = s.files, .io_pool = s.ahead_io_pool, .ahead_io_pool = null };
    }
};

pub const Arena = fsr.arena.ArenaOf(Source, components);

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Computes safe pinned layer count so remaining dynamic layers retain at least `min_dyn_slots`.
pub fn clampPinLayers(req_pin: u32, num_layers: u32, experts_per_layer: u32, total_slots: usize, min_dyn_slots: usize) u32 {
    if (req_pin == 0 or num_layers == 0 or experts_per_layer == 0) return 0;
    const total_keys: usize = @as(usize, num_layers) * experts_per_layer;
    if (req_pin >= num_layers and total_slots >= total_keys) return num_layers;
    const max_pin_slots = total_slots -| min_dyn_slots;
    const max_pin: u32 = @intCast(@min(@as(usize, num_layers - 1), max_pin_slots / experts_per_layer));
    return @min(req_pin, max_pin);
}

fn preloadPinned(
    source: Source,
    spans: []const [components]fsr.reader.Span,
    strides: [components]usize,
    slabs: [components][]u8,
    pinned_slots: usize,
) !fsr.reader.Stats {
    var io_stats: fsr.reader.Stats = .{};
    if (pinned_slots == 0) return io_stats;
    var reqs: [fsr.reader.batch_width]fsr.reader.Request = undefined;
    var count: usize = 0;
    for (0..pinned_slots) |slot| {
        for (0..components) |part| {
            const sp = spans[slot][part];
            const dst = slabs[part][slot * strides[part] ..][0..sp.length];
            var at: usize = 0;
            while (at < sp.length) {
                const n = @min(fsr.reader.max_read_bytes, sp.length - at);
                reqs[count] = .{
                    .span = .{ .file = sp.file, .offset = sp.offset + at, .length = n },
                    .destination = dst[at..][0..n],
                };
                count += 1;
                if (count == reqs.len) {
                    try source.readMany(reqs[0..count], &io_stats);
                    count = 0;
                }
                at += n;
            }
            io_stats.logical_bytes += sp.length;
        }
    }
    if (count > 0) try source.readMany(reqs[0..count], &io_stats);
    return io_stats;
}

/// Bounded Metal GPU pool streaming Hybrid EXL3 routed expert trellises from SSD into per-layer Descriptor tables.
pub const Pool = struct {
    a: std.mem.Allocator,
    first_layer: u32,
    layers: u32,
    pinned_layers: u32,
    pinned_slots: usize,
    experts_per_layer: u32,
    strides: [components]usize,
    files: []fsr.file.File,
    spans: [][components]fsr.reader.Span,
    slot_map: []i32,
    slabs: [components]mtl.Buffer,
    /// Borrowed per-layer Descriptor tables (owned by each weights.Layer's x3_routed.table).
    tables: []?mtl.Buffer,
    keys_buf: []usize,
    unique_buf: []u32,
    seen: []bool,
    io_pool: ?*IoPool,
    ahead_io_pool: ?*IoPool,
    arena: ?Arena,
    heat_of: []u32,
    use_heat: bool,
    prefill_overlap: bool,
    decode_overlap: bool,
    forecast_enabled: bool,
    ev: mtl.SharedEvent,
    ev_seq: u64 = 0,
    heat_steps: u64 = 0,
    plan: fsr.plan.Pool,
    ensure_calls: u64 = 0,
    unique_picks: u64 = 0,
    demand_hits: u64 = 0,
    ensure_ns: u64 = 0,
    preload_ns: u64 = 0,
    preload_bytes: u64 = 0,
    layer_picks: [64]u64 = @splat(0),
    layer_misses: [64]u64 = @splat(0),
    last_picks: [64][32]u32 = @splat(@splat(0)),
    last_pick_len: [64]u16 = @splat(0),
    forecast_buf: [512]usize = @splat(0),

    pub fn init(
        a: std.mem.Allocator,
        device: mtl.Device,
        exl3_pack: *const Pack,
        c: *const Config,
        first_layer: u32,
        budget_bytes: u64,
        max_union: u32,
        opts: Options,
    ) !Pool {
        if (first_layer >= c.layers) return error.LayerOrder;
        if (exl3_pack.dir.len == 0) return error.PackHasNoDirectory;
        const num_layers: u32 = c.layers - first_layer;
        const e_per_layer: u32 = c.experts;
        if (e_per_layer == 0) return error.BadConfig;
        const total_keys: usize = @intCast(try std.math.mul(u64, num_layers, e_per_layer));

        // Open each shard referenced by routed EXL3 trellises once with macOS F_NOCACHE bypass.
        var files: std.ArrayList(fsr.file.File) = .empty;
        errdefer {
            for (files.items) |f| f.close();
            files.deinit(a);
        }
        var shard_to_file = try a.alloc(?usize, exl3_pack.files.items.len);
        defer a.free(shard_to_file);
        @memset(shard_to_file, null);

        const spans = try a.alloc([components]fsr.reader.Span, total_keys);
        errdefer a.free(spans);

        var max_strides_u64: [components]u64 = @splat(0);
        var block_buf: [32]u8 = undefined;
        var name_buf: [256]u8 = undefined;
        const projs = [_]names.ExpertProj{ .w1, .w3, .w2 };
        for (0..num_layers) |li| {
            const layer_id: u32 = first_layer + @as(u32, @intCast(li));
            if (c.expertsOf(layer_id).count != e_per_layer) return error.UnsupportedShape;
            const block = try names.blockPrefix(c, layer_id, &block_buf);
            for (0..e_per_layer) |e| {
                const key = li * e_per_layer + e;
                for (projs, 0..) |proj, pi| {
                    const prefix = try std.fmt.bufPrint(&name_buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, proj });
                    const pr = try host.projection.trellisGroup(exl3_pack, prefix);
                    if (pr != .exl3) return error.UnsupportedProjection;
                    const g = pr.exl3;
                    const kn = proj.kn(c);
                    if (g.geometry.k() != kn[0] or g.geometry.n() != kn[1]) return error.BadProjectionShape;
                    const info = g.trellis;
                    const fid = shard_to_file[info.file] orelse blk: {
                        const full = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ exl3_pack.dir, exl3_pack.files.items[info.file] }, 0);
                        defer a.free(full);
                        const opened = try fsr.file.File.open(full);
                        const idx = files.items.len;
                        try files.append(a, opened);
                        shard_to_file[info.file] = idx;
                        break :blk idx;
                    };
                    if (info.nbytes == 0 or info.nbytes > std.math.maxInt(u32)) return error.BadProjectionShape;
                    spans[key][pi] = .{ .file = fid, .offset = info.start, .length = @intCast(info.nbytes) };
                    // 256-byte aligned slab stride guarantees 4-byte aligned trellis pointers for all Apple9/fast kernels.
                    const aligned_len = std.mem.alignForward(u64, info.nbytes, 256);
                    max_strides_u64[pi] = @max(max_strides_u64[pi], aligned_len);
                }
            }
        }
        const owned_files = try files.toOwnedSlice(a);
        errdefer {
            for (owned_files) |f| f.close();
            a.free(owned_files);
        }

        const effective_union: usize = @min(@as(usize, @max(max_union, 1)), total_keys);
        const plan = try fsr.plan.poolOf(components, budget_bytes, max_strides_u64, total_keys, effective_union);
        var strides: [components]usize = undefined;
        for (max_strides_u64, 0..) |s, i| strides[i] = @intCast(s);

        // Compute non-uniform early-layer pinning split: reserve [0 .. pinned_slots) permanently.
        const pinned_layers = clampPinLayers(opts.pin_layers, num_layers, e_per_layer, plan.slots, effective_union);
        if (opts.pin_layers > 0 and pinned_layers != opts.pin_layers) {
            std.log.warn("dsv41 metal EXL3 FSR: clamped pin_layers {d} -> {d} to preserve >= {d} dynamic slots", .{ opts.pin_layers, pinned_layers, effective_union });
        }
        const pinned_slots: usize = @as(usize, pinned_layers) * e_per_layer;
        const dyn_layers: u32 = num_layers - pinned_layers;
        const dyn_keys: usize = @as(usize, dyn_layers) * e_per_layer;

        // Allocate three bounded shared-untracked Metal GPU slabs (w1, w3, w2 trellises).
        var slabs: [components]mtl.Buffer = undefined;
        var slab_slices: [components][]u8 = undefined;
        var made_slabs: usize = 0;
        errdefer for (slabs[0..made_slabs]) |b| b.deinit();
        for (0..components) |i| {
            const nbytes = try std.math.mul(usize, plan.slots, strides[i]);
            slabs[i] = try device.buffer(@max(nbytes, 256), mtl.ResourceOptions.shared_untracked);
            slab_slices[i] = slabs[i].contents()[0..nbytes];
            made_slabs += 1;
        }

        const io_pool: ?*IoPool = if (opts.io_threads > 0) try IoPool.init(a, opts.io_threads) else null;
        errdefer if (io_pool) |iop| iop.deinit();
        const ahead_io_pool: ?*IoPool = if (opts.forecast and dyn_keys > 0) try IoPool.init(a, @max(opts.io_threads, 8)) else null;
        errdefer if (ahead_io_pool) |iop| iop.deinit();
        const source: Source = .{ .files = owned_files, .io_pool = io_pool, .ahead_io_pool = ahead_io_pool };

        // Pre-load all pinned layers directly into slabs[0..2][0 .. pinned_slots * stride].
        var preload_ns: u64 = 0;
        var preload_bytes: u64 = 0;
        if (pinned_slots > 0) {
            const t0 = monotonicNs();
            const pre = try preloadPinned(source, spans[0..pinned_slots], strides, slab_slices, pinned_slots);
            preload_ns = monotonicNs() -| t0;
            preload_bytes = pre.bytes;
        }

        const tables = try a.alloc(?mtl.Buffer, num_layers);
        errdefer a.free(tables);
        @memset(tables, null);

        const slot_map = try a.alloc(i32, total_keys);
        errdefer a.free(slot_map);
        for (0..pinned_slots) |s| slot_map[s] = @intCast(s);

        const cap_e: usize = @max(@as(usize, effective_union), @as(usize, e_per_layer));
        const keys_buf = try a.alloc(usize, cap_e);
        errdefer a.free(keys_buf);
        const unique_buf = try a.alloc(u32, e_per_layer);
        errdefer a.free(unique_buf);
        const seen = try a.alloc(bool, e_per_layer);
        errdefer a.free(seen);
        @memset(seen, false);

        const heat_of: []u32 = if (opts.use_heat and dyn_keys > 0) try a.alloc(u32, dyn_keys) else &.{};
        errdefer if (heat_of.len > 0) a.free(heat_of);
        if (heat_of.len > 0) @memset(heat_of, 0);

        var arena: ?Arena = null;
        if (dyn_layers > 0) {
            var dyn_slabs: [components][]u8 = undefined;
            for (0..components) |i| {
                dyn_slabs[i] = slab_slices[i][pinned_slots * strides[i] .. plan.slots * strides[i]];
            }
            var ar = try Arena.initMapped(a, source, spans[pinned_slots..total_keys], strides, dyn_slabs, slot_map[pinned_slots..total_keys]);
            if (opts.use_heat) {
                ar.clock.heat = .{
                    .of = heat_of,
                    .per = e_per_layer,
                    .groups = dyn_layers,
                    .here = 0,
                };
            }
            arena = ar;
        }
        errdefer if (arena) |*ar| ar.deinit();
        const ev = try device.sharedEvent();
        errdefer ev.deinit();

        return .{
            .a = a,
            .first_layer = first_layer,
            .layers = num_layers,
            .pinned_layers = pinned_layers,
            .pinned_slots = pinned_slots,
            .experts_per_layer = e_per_layer,
            .strides = strides,
            .files = owned_files,
            .spans = spans,
            .slot_map = slot_map,
            .slabs = slabs,
            .tables = tables,
            .keys_buf = keys_buf,
            .unique_buf = unique_buf,
            .seen = seen,
            .io_pool = io_pool,
            .ahead_io_pool = ahead_io_pool,
            .arena = arena,
            .heat_of = heat_of,
            .use_heat = opts.use_heat and dyn_keys > 0,
            .prefill_overlap = opts.prefill_overlap,
            .decode_overlap = opts.decode_overlap,
            .forecast_enabled = opts.forecast and dyn_keys > 0,
            .ev = ev,
            .plan = plan,
            .preload_ns = preload_ns,
            .preload_bytes = preload_bytes,
        };
    }

    pub fn deinit(p: *Pool) void {
        p.ev.deinit();
        if (p.arena) |*ar| ar.deinit();
        if (p.ahead_io_pool) |iop| iop.deinit();
        if (p.io_pool) |iop| iop.deinit();
        if (p.heat_of.len > 0) p.a.free(p.heat_of);
        p.a.free(p.tables);
        for (p.slabs) |b| b.deinit();
        p.a.free(p.seen);
        p.a.free(p.unique_buf);
        p.a.free(p.keys_buf);
        p.a.free(p.slot_map);
        p.a.free(p.spans);
        for (p.files) |f| f.close();
        p.a.free(p.files);
        p.* = undefined;
    }

    pub fn isPinned(p: *const Pool, layer: u32) bool {
        if (layer < p.first_layer) return false;
        return (layer - p.first_layer) < p.pinned_layers;
    }

    pub fn registerLayer(p: *Pool, layer: u32, table: mtl.Buffer) !void {
        if (layer < p.first_layer or layer >= p.first_layer + p.layers) return error.InvalidLayer;
        const li: usize = @intCast(layer - p.first_layer);
        p.tables[li] = table;
        // Permanently patch descriptor trellis addresses for pinned layers; never touched again.
        if (li < p.pinned_layers) {
            const E: usize = p.experts_per_layer;
            const all = table.slice(x3.ExpertDescriptor, 3 * E);
            const b0 = p.slabs[0].gpuAddress();
            const b1 = p.slabs[1].gpuAddress();
            const b2 = p.slabs[2].gpuAddress();
            const base: u64 = @intCast(li * E);
            for (0..E) |e| {
                const slot: u64 = base + e;
                all[e].trellis = b0 + slot * p.strides[0];
                all[E + e].trellis = b1 + slot * p.strides[1];
                all[2 * E + e].trellis = b2 + slot * p.strides[2];
            }
        }
    }

    pub fn slots(p: *const Pool) usize {
        return p.plan.slots;
    }

    pub fn dynSlots(p: *const Pool) usize {
        return p.plan.slots - p.pinned_slots;
    }

    pub fn backing(p: *const Pool) []const mtl.Buffer {
        return &p.slabs;
    }

    /// Ensures every unique picked expert in `layer` is resident in the GPU slabs and patches `tables[li]`.
    /// Caller MUST have drained all GPU commands using prior dynamic slab leases before calling.
    pub fn ensureLayer(p: *Pool, layer: u32, raw_picks: []const u32) !void {
        if (layer < p.first_layer or layer >= p.first_layer + p.layers) return error.InvalidLayer;
        if (p.isPinned(layer) or raw_picks.len == 0) return;
        const li: usize = @intCast(layer - p.first_layer);
        const table = p.tables[li] orelse return error.FsrLayerUnregistered;
        const arena = if (p.arena) |*ar| ar else return error.InvalidLayer;
        const E: usize = p.experts_per_layer;
        var unique: usize = 0;
        defer for (p.unique_buf[0..unique]) |e| {
            p.seen[e] = false;
        };
        for (raw_picks) |e| {
            if (e >= E) return error.InvalidExpert;
            if (!p.seen[e]) {
                p.seen[e] = true;
                p.unique_buf[unique] = e;
                unique += 1;
            }
        }
        if (unique == 0) return;
        if (unique > p.dynSlots()) return error.ExpertPoolTooSmall;

        const dyn_li: usize = li - p.pinned_layers;
        const dyn_base: usize = dyn_li * E;
        const dyn_layers: usize = p.layers - p.pinned_layers;
        if (p.use_heat) {
            p.heat_steps += 1;
            // Decay once every 32 full dynamic-layer passes (matches oMLX#6112 slow decay=32).
            if (p.heat_steps >= 32 * dyn_layers) {
                p.heat_steps = 0;
                for (p.heat_of) |*h| h.* >>= 1;
            }
            for (p.unique_buf[0..unique]) |e| {
                p.heat_of[dyn_base + e] +|= 1;
            }
            if (arena.clock.heat) |*ht| ht.here = dyn_li;
        }

        for (p.unique_buf[0..unique], 0..) |e, i| p.keys_buf[i] = dyn_base + e;

        const t0 = monotonicNs();
        const misses_before = arena.demand_misses;
        try arena.demand(p.keys_buf[0..unique]);
        const misses = arena.demand_misses - misses_before;
        p.ensure_ns += monotonicNs() -| t0;
        p.ensure_calls += 1;
        p.unique_picks += unique;
        p.demand_hits += unique -| misses;
        if (li < p.layer_picks.len) {
            p.layer_picks[li] += unique;
            p.layer_misses[li] += misses;
            const keep: usize = @min(unique, p.last_picks[li].len);
            @memcpy(p.last_picks[li][0..keep], p.unique_buf[0..keep]);
            p.last_pick_len[li] = @intCast(keep);
        }

        const all = table.slice(x3.ExpertDescriptor, 3 * E);
        const b0 = p.slabs[0].gpuAddress();
        const b1 = p.slabs[1].gpuAddress();
        const b2 = p.slabs[2].gpuAddress();
        const map_base: usize = p.pinned_slots + dyn_base;
        for (p.unique_buf[0..unique]) |e| {
            const slot_i32 = p.slot_map[map_base + e];
            if (slot_i32 < 0) return error.ExpertNotReady;
            const global_slot: u64 = @as(u64, p.pinned_slots) + @as(u64, @intCast(slot_i32));
            all[e].trellis = b0 + global_slot * p.strides[0];
            all[E + e].trellis = b1 + global_slot * p.strides[1];
            all[2 * E + e].trellis = b2 + global_slot * p.strides[2];
        }
    }

    /// Asynchronously prefetches predicted cold experts for `next_layer` while GPU executes the current CB (INNOV-44).
    /// Safe because `arena.forecast` never evicts leased slots of the currently executing layer.
    pub fn forecastNext(p: *Pool, next_layer: u32) void {
        if (!p.forecast_enabled) return;
        if (next_layer < p.first_layer or next_layer >= p.first_layer + p.layers) return;
        if (p.isPinned(next_layer)) return;
        const li: usize = @intCast(next_layer - p.first_layer);
        if (li >= p.last_pick_len.len) return;
        const n_hist: usize = p.last_pick_len[li];
        if (n_hist == 0) return;
        const arena = if (p.arena) |*ar| ar else return;
        const E: usize = p.experts_per_layer;
        const dyn_li: usize = li - p.pinned_layers;
        const dyn_base: usize = dyn_li * E;
        const map_base: usize = p.pinned_slots + dyn_base;
        var cnt: usize = 0;
        for (p.last_picks[li][0..n_hist]) |e| {
            if (p.slot_map[map_base + e] < 0) {
                p.forecast_buf[cnt] = dyn_base + e;
                cnt += 1;
                if (cnt == p.forecast_buf.len) break;
            }
        }
        if (cnt > 0) {
            arena.forecast(p.forecast_buf[0..cnt]) catch {};
        }
    }

    /// Deterministic full-layer prefill async prefetch (INNOV-44): for R >= 256 tokens, >99.5% of all E experts
    /// in `next_layer` will be picked, so prefetch EVERY currently non-resident expert of `next_layer` in the
    /// background at 7 GiB/s while the GPU executes the current layer's routed EXL3 + next layer's attention!
    pub fn forecastPrefillLayer(p: *Pool, next_layer: u32) void {
        if (!p.forecast_enabled) return;
        if (next_layer < p.first_layer or next_layer >= p.first_layer + p.layers) return;
        if (p.isPinned(next_layer)) return;
        const arena = if (p.arena) |*ar| ar else return;
        const E: usize = p.experts_per_layer;
        const li: usize = @intCast(next_layer - p.first_layer);
        const dyn_li: usize = li - p.pinned_layers;
        const dyn_base: usize = dyn_li * E;
        const map_base: usize = p.pinned_slots + dyn_base;
        const max_pref = @min(p.forecast_buf.len, p.dynSlots() -| E);
        var cnt: usize = 0;
        for (0..E) |e| {
            if (p.slot_map[map_base + e] < 0) {
                if (cnt >= max_pref) break;
                p.forecast_buf[cnt] = dyn_base + e;
                cnt += 1;
            }
        }
        if (cnt > 0) {
            arena.clock.allow_forecast_wear = true;
            defer arena.clock.allow_forecast_wear = false;
            arena.forecast(p.forecast_buf[0..cnt]) catch {};
        }
    }

    pub fn stats(p: *const Pool) Stats {
        const misses: u64 = if (p.arena) |ar| ar.demand_misses else 0;
        const r_calls: u64 = if (p.arena) |ar| ar.io.calls + ar.ahead_io.calls else 0;
        const r_bytes: u64 = if (p.arena) |ar| ar.io.bytes + ar.ahead_io.bytes else 0;
        const l_bytes: u64 = if (p.arena) |ar| ar.io.logical_bytes + ar.ahead_io.logical_bytes else 0;
        return .{
            .slots = p.plan.slots,
            .pinned_layers = p.pinned_layers,
            .pinned_slots = p.pinned_slots,
            .dyn_slots = p.dynSlots(),
            .total_experts = @as(usize, p.layers) * p.experts_per_layer,
            .slabs_bytes = p.plan.slabs,
            .ensure_calls = p.ensure_calls,
            .unique_picks = p.unique_picks,
            .demand_hits = p.demand_hits,
            .demand_misses = misses,
            .read_calls = r_calls,
            .read_bytes = r_bytes,
            .logical_bytes = l_bytes,
            .ensure_ns = p.ensure_ns,
        };
    }

    pub fn logStats(p: *const Pool) void {
        const st = p.stats();
        const hit_pct: f64 = if (st.unique_picks > 0) 100.0 * @as(f64, @floatFromInt(st.demand_hits)) / @as(f64, @floatFromInt(st.unique_picks)) else 0.0;
        const read_gib: f64 = @as(f64, @floatFromInt(st.read_bytes)) / @as(f64, 1 << 30);
        const ensure_ms: f64 = @as(f64, @floatFromInt(st.ensure_ns)) / 1_000_000.0;
        const gbps: f64 = if (st.ensure_ns > 0) read_gib / (@as(f64, @floatFromInt(st.ensure_ns)) / 1_000_000_000.0) else 0.0;
        const fc_misses: u64 = if (p.arena) |ar| ar.forecast_misses else 0;
        const fc_cancel: u64 = if (p.arena) |ar| ar.cancelled_forecasts else 0;
        std.log.info(
            "dsv41 metal EXL3 FSR stats: slots={d}/{d} (pin={d}L/{d}, dyn={d}, {d:.2} GiB, heat={d}, io_t={d}, ovlp={d}, fc={d}), ensures={d}, picks={d}, hits={d} ({d:.1}%), misses={d}, fc_issued={d} (cancel={d}), read={d:.2} GiB ({d} ops), ensure_wall={d:.1} ms ({d:.2} GiB/s eff)",
            .{
                st.slots,
                st.total_experts,
                st.pinned_layers,
                st.pinned_slots,
                st.dyn_slots,
                @as(f64, @floatFromInt(st.slabs_bytes)) / @as(f64, 1 << 30),
                @intFromBool(p.use_heat),
                if (p.io_pool) |iop| iop.workers.len + 1 else 0,
                @intFromBool(p.prefill_overlap),
                @intFromBool(p.forecast_enabled),
                st.ensure_calls,
                st.unique_picks,
                st.demand_hits,
                hit_pct,
                st.demand_misses,
                fc_misses,
                fc_cancel,
                read_gib,
                st.read_calls,
                ensure_ms,
                gbps,
            },
        );
        // Per-layer miss histogram for data-driven pinning analysis (INNOV-47).
        var hbuf: [2048]u8 = undefined;
        var pos: usize = 0;
        const n_show = @min(@as(usize, p.layers), p.layer_picks.len);
        for (0..n_show) |li| {
            const pk = p.layer_picks[li];
            const ms = p.layer_misses[li];
            const chunk = if (li < p.pinned_layers)
                std.fmt.bufPrint(hbuf[pos..], " L{d:0>2}:PIN", .{p.first_layer + li}) catch break
            else if (pk > 0)
                std.fmt.bufPrint(hbuf[pos..], " L{d:0>2}:{d}/{d}({d:.1}%)", .{ p.first_layer + li, ms, pk, 100.0 * @as(f64, @floatFromInt(ms)) / @as(f64, @floatFromInt(pk)) }) catch break
            else
                continue;
            pos += chunk.len;
        }
        if (pos > 0) {
            std.log.info("dsv41 metal EXL3 FSR per-layer misses:{s}", .{hbuf[0..pos]});
        }
    }
};

test "dsv41 metal fsr_exl3: 3-component pool sizing and pin clamping for 2.0/2.5/3.0 bpw on 128 GiB M4 Max" {
    const gib: u64 = 1 << 30;
    const total_keys: usize = 40 * 384;
    // 2.0 bpw (H=4): 3 x 2880 KiB trellises = 8.4375 MiB/expert -> 80 GiB holds >63% of all experts.
    const s_h4 = [3]u64{ 2880 << 10, 2880 << 10, 2880 << 10 };
    const p_h4 = try fsr.plan.poolOf(components, 80 * gib, s_h4, total_keys, 64);
    try std.testing.expect(p_h4.slots > 9600 and p_h4.slots < total_keys);
    try std.testing.expectEqual(@as(u32, 16), clampPinLayers(16, 40, 384, p_h4.slots, 64));

    // 2.5 bpw (H=5): 3 x 3600 KiB trellises = 10.546875 MiB/expert -> 80 GiB holds >50% of all experts.
    const s_h5 = [3]u64{ 3600 << 10, 3600 << 10, 3600 << 10 };
    const p_h5 = try fsr.plan.poolOf(components, 80 * gib, s_h5, total_keys, 64);
    try std.testing.expect(p_h5.slots > 7700 and p_h5.slots < total_keys);
    try std.testing.expectEqual(@as(u32, 12), clampPinLayers(12, 40, 384, p_h5.slots, 64));
    // Over-pinning clamps safely leaving at least 64 dynamic slots.
    const max_p = clampPinLayers(35, 40, 384, p_h5.slots, 64);
    try std.testing.expect(p_h5.slots - @as(usize, max_p) * 384 >= 64);

    // 3.0 bpw (H=6): 3 x 4320 KiB trellises = 12.65625 MiB/expert -> 80 GiB holds >42% of all experts.
    const s_h6 = [3]u64{ 4320 << 10, 4320 << 10, 4320 << 10 };
    const p_h6 = try fsr.plan.poolOf(components, 80 * gib, s_h6, total_keys, 64);
    try std.testing.expect(p_h6.slots > 6400 and p_h6.slots < total_keys);
}

test "dsv41 metal fsr_exl3: parallel F_NOCACHE IoPool matches exact bytes across workers" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var payload: [64 * 1024]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 5));
    try tmp.dir.writeFile(io, .{ .sub_path = "shard.bin", .data = &payload });
    const path = try tmp.dir.realPathFileAlloc(io, "shard.bin", a);
    defer a.free(path);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(z);
    const f = try fsr.file.File.open(z);
    defer f.close();

    const iop = try IoPool.init(a, 4);
    defer iop.deinit();
    var out: [64 * 1024]u8 = @splat(0);
    var reqs: [16]fsr.reader.Request = undefined;
    for (0..16) |i| {
        const off = i * 4096;
        reqs[i] = .{ .span = .{ .file = 0, .offset = off, .length = 4096 }, .destination = out[off .. off + 4096] };
    }
    var st: fsr.reader.Stats = .{};
    const files = [_]fsr.file.File{f};
    try iop.readMany(&files, &reqs, &st);
    try std.testing.expectEqualSlices(u8, &payload, &out);
    try std.testing.expectEqual(@as(u64, payload.len), st.bytes);
    try std.testing.expect(st.calls >= 16);
}
