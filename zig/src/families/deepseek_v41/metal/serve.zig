//! DeepSeek-V4.1 on Metal as the lanes serve it (serve_lanes.Model): the target, DSpark's pass, costs and hooks.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const dspark = @import("dspark.zig");
const dspine2 = @import("dspine2.zig");
const prompt = @import("prompt.zig");
const target_ = @import("target.zig");
const pass_ = @import("pass.zig");
const early_ = @import("early.zig");
const early_ds2_ = @import("early_dspine2.zig");
const pipelines = @import("pipelines.zig");
const vision_prepare = @import("vision_prepare.zig");
const pool = @import("pool.zig");
const pool_bufs = @import("pool_bufs.zig");
const calib = @import("calib.zig");
const round_prof = @import("round_prof.zig");
const environment = @import("sys").environment;

const serve_lanes = host.serve_lanes;
const iface = host.iface;
const api = host.api;
const Allocator = std.mem.Allocator;

/// The parts a served model borrows; `owner` (boot.zig's model, or a test's rig) is closed after them.
pub const Parts = struct {
    env: target_.Env,
    top: *const weights.Top,
    /// the drafter's weights (null: serial windows, no drafts)
    dspark: ?*const dspark.Weights,
    /// standalone DSpine2-b8 drafter weights (null: use DSpark if present)
    dspine2: ?*const dspine2.Weights = null,
    owner: ?Owner = null,
    /// the weights' residency owner the target's buffers join (null: none join)
    resident: ?*mtl.resident.Resident = null,
    /// what a request's images may hold (null: the server is told of no image input)
    images: ?Images = null,
    /// optional MCDMA RoCE front-stage client for disaggregated EXL3 tail serving (ownership transfers to Target)
    front: ?*host.front_rpc.Client = null,
};

/// Image input as served: the decoder's io and a request's limits.
pub const Images = struct { io: std.Io, tokens: u32 = 4096, count: u32 = 4 };

pub const Owner = struct { ctx: *anyopaque, close: *const fn (ctx: *anyopaque) void };

/// Slot precedence: a stage link is one seat; a fixed --parallel wins; else TF_DSV41_SLOTS may override.
pub fn resolveSlots(stage_link_set: bool, lanes_fixed: bool, lanes: u32, env_slots: ?u32) u32 {
    if (stage_link_set) return 1;
    const asked = if (!lanes_fixed) env_slots orelse lanes else lanes;
    return @max(1, @min(asked, 16));
}

/// Peak after one reading: a reset restarts at the live value, else the high-water mark climbs.
pub fn updatePeak(peak: *u64, used: u64, reset_peak: bool) u64 {
    if (reset_peak) {
        peak.* = used;
        return used;
    }
    peak.* = @max(peak.*, used);
    return peak.*;
}

pub const Options = struct {
    slots: u32 = 4,
    limit: u32,
    /// DSpark's pass when the checkpoint has one (false: serial windows through the same lanes)
    drafts: bool = true,
    cache_bytes: u64 = 0,
    /// host RAM the Engram reader holds (caches, scales, a pinned table); null: estimated from the cache setting
    engram_ram_bytes: ?u64 = null,
    prompt: prompt.Opts = .{},
    /// prompts a chunk at a time between the other streams' rounds (serve_lanes.stepsFromEnv); false: whole prompts
    steps: bool = false,
    /// --decode-share (serve_lanes.Model.decode_share)
    decode_share: ?f64 = null,
    /// greedy windows' next passes queued behind them (the lanes' speculative pass, on unless TF_DSV41_SPEC_DRAFT=0)
    early: bool = true,
    /// drafts on the GPU over the whole vocabulary (TF_DSV41_MARKOV_GPU, on by default at boot)
    gpu_chain: bool = false,
    /// top-K GPU Markov chain width for filtered sampling (TF_DSV41_MARKOV_TOPK; 0: full-vocab; 1..256: top-K)
    markov_topk: u32 = 64,
    /// draft trees are on (TF_DSV41_TREE, as serve_lanes reads it): one-ask chains select candidates on the GPU
    trees: bool = false,
    /// the drafts of a pass after a window that verified fewer (0: every pass makes the config's block)
    narrow: u32 = 0,
    /// TF_DSV41_POOL_TOKENS: the slots share one pool of positions (null: `limit` positions a slot)
    pool: ?pool.Setting = null,
    /// the device and weights a stored cost table is specific to (0: none named)
    identity: u64 = 0,
    /// time each decode round and the drafter's passes (TF_DSV41_ROUND_PROF)
    round_prof: bool = false,
    /// log 3-node disaggregated front RDMA + tail GPU timings (TF_DSV41_3NODE_TIMING)
    front_timing: bool = false,
};

/// A position's draft candidates the pass keeps (the shape the lanes size their buffers by).
const candidates = 64;

/// Full EXL3 retains the eight-row dense fast-decode contract.
pub const exl3_forward_rows: u32 = 8;

/// The hybrid pack uses release dense projections. Limit its window independently for paired runs.
pub fn forwardRowsFor(c: *const host.config.Config, hybrid_exl3: bool, raw: ?[]const u8) !u32 {
    if (c.format == .exl3 or !hybrid_exl3) return forwardRows(c);
    return @min(pipelines.max_rows, try environment.value(u32, "TF_DSV41_HYBRID_EXL3_FORWARD_ROWS", raw, 16));
}

/// The widest decode window a pack may verify: eight for EXL3, the release's sixteen otherwise.
pub fn forwardRows(c: *const host.config.Config) u32 {
    return if (c.format == .exl3) @min(pipelines.max_rows, exl3_forward_rows) else pipelines.max_rows;
}

/// Effective DSpine2 tail slots: explicit `TF_DSV41_DRAFT_DEPTH` wins, else cap at `forward_rows - 1`.
pub fn effectiveTailSlots(block_size: u32, forward_rows: u32, env_cap: ?usize) u32 {
    if (env_cap) |cap| return @intCast(@max(1, @min(cap, block_size)));
    if (forward_rows <= 1) return @max(1, block_size);
    return @max(1, @min(block_size, forward_rows - 1));
}

/// Separate SSD launch limits and DSpine2 pass shapes, preserving the original 8-row, 7-draft key.
fn hybridPassIdentity(id: u64, launch_rows: u32, rows: u32, slots: ?u32) u64 {
    if (id == 0) return id;
    const key = if (launch_rows < pipelines.max_rows) std.hash.Wyhash.hash(id, "ssd-8") | 1 else id;
    const active = slots orelse return key;
    if (rows == exl3_forward_rows and active == exl3_forward_rows - 1) return key;
    const shape = [_]u32{ rows, active };
    return std.hash.Wyhash.hash(key, std.mem.asBytes(&shape)) | 1;
}

/// Unwired target memory estimate including optional NVFP4 Split-K `parts` buffer (`16,908,288` B when active).
pub fn unwiredTargetBytes(pool_bytes: u64, scratch: u64, rope: u64, decode: u64, slots: u64, nvfp4_parts: u64) u64 {
    return pool_bytes +| scratch +| rope +| decode +| slots +| nvfp4_parts;
}

/// Whether `serve` advertises kept states: an EXL3 pack keeps them but runs no speculative warm pass, nor its cut.
pub fn keptStates(c: *const host.config.Config, on: bool) bool {
    return on and c.format != .exl3;
}

pub const Metal = struct {
    a: Allocator,
    parts: Parts,
    opt: Options,
    forward_rows: u32,
    t: *target_.Target,
    dp: ?*dspark.Pass = null,
    ds2: ?*dspine2.Pass = null,
    /// the idle ticker's target: the weights' residency set (the target's buffers joined it), on a queue of its own
    warm: ?mtl.keepalive.Target = null,
    ad: pass_.Pass = undefined,
    early: ?*early_.Early = null,
    early_ds2: ?*early_ds2_.Early = null,
    rp: ?*round_prof.RoundProf = null,
    prep: Prep = undefined,
    /// whether companion NVFP4 shadow buffers joined `parts.resident`
    fp4_joined: bool = false,
    /// the highest device allocation seen by the memory hook
    peak: u64 = 0,

    const Prep = struct { io: std.Io, cfg: @import("vision.zig").Config };

    pub fn open(a: Allocator, parts: Parts, opt: Options) !*Metal {
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const layers = parts.env.model.layers;
        const hybrid = layers.len > 0 and layers[0].x3_routed != null;
        const rows = try forwardRowsFor(parts.env.c, hybrid, environment.rawText("TF_DSV41_HYBRID_EXL3_FORWARD_ROWS"));
        m.* = .{ .a = a, .parts = parts, .opt = opt, .forward_rows = rows, .t = undefined };
        m.t = try target_.Target.init(a, parts.env, .{ .slots = opt.slots, .limit = opt.limit, .prompt = opt.prompt, .cache_bytes = opt.cache_bytes, .resident = parts.resident, .pool = opt.pool, .front = parts.front, .front_timing = opt.front_timing, .dspine2 = opt.drafts and parts.dspine2 != null });
        errdefer m.t.deinit();
        m.forward_rows = @min(rows, m.t.launch_rows);
        if (rows > m.forward_rows) std.log.warn("dsv41 metal: SSD expert pool limits decode to {d} rows", .{m.forward_rows});
        if (hybrid) std.log.info("dsv41 metal: hybrid EXL3 verify cap {d} rows", .{m.forward_rows});
        m.joinFp4Resident();
        errdefer m.leaveFp4Resident();
        if (opt.round_prof) {
            // a diagnostic: without memory for it the server runs unprofiled
            m.rp = round_prof.RoundProf.init(a) catch null;
            m.t.prof = m.rp;
        }
        errdefer if (m.rp) |p| p.deinit();
        errdefer if (m.early_ds2) |ey| ey.deinit();
        errdefer if (m.ds2) |p| p.deinit();
        errdefer if (m.early) |ey| ey.deinit();
        errdefer if (m.dp) |p| p.deinit();
        const e = parts.env;
        if (opt.drafts) {
            if (parts.dspine2) |w| {
                m.ds2 = try dspine2.Pass.init(a, e.device, e.queue, e.c, e.p, e.s, e.tables, parts.top, w, m.t, opt.slots);
                if (!m.ds2.?.tail_slots_from_env) {
                    m.ds2.?.tail_slots = effectiveTailSlots(w.dc.block_size, m.forward_rows, null);
                }
                if (opt.early) m.early_ds2 = try early_ds2_.Early.init(a, m.ds2.?);
                m.ds2.?.early = m.early_ds2;
                m.t.behind = m.ds2.?.behind();
                m.ds2.?.prof = m.rp;
            } else if (parts.dspark) |w| {
                m.dp = try dspark.Pass.init(a, e.device, e.queue, e.c, e.p, e.s, e.tables, parts.top, w, .{ .slots = opt.slots, .candidates = @min(candidates, e.c.vocab), .gpu_chain = opt.gpu_chain, .markov_topk = opt.markov_topk, .trees = opt.trees, .narrow = opt.narrow });
                m.ad = .{ .x = m.dp.?, .t = m.t };
                if (opt.early) m.early = try early_.Early.init(a, m.dp.?);
                m.ad.early = m.early;
                m.t.behind = m.ad.behind();
                m.dp.?.prof = m.rp;
            }
        }
        try m.holdWarm();
        m.logBudget() catch |err| std.log.warn("dsv41 budget: {t}", .{err});
        if (hybrid) m.opt.identity = hybridPassIdentity(opt.identity, m.t.launch_rows, m.forward_rows, if (m.ds2) |d| d.tail_slots else null);
        return m;
    }

    fn joinFp4Resident(m: *Metal) void {
        const res = m.parts.resident orelse return;
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(m.a);
        for (m.t.slots) |*s| for (s.kv.regions) |r| if (r.fp4) |f| bufs.append(m.a, f.buf) catch return;
        if (m.parts.env.p.attn.nvfp4) |*np| bufs.append(m.a, np.parts) catch return;
        if (bufs.items.len > 0) m.fp4_joined = res.tryAddNow(bufs.items);
    }

    fn leaveFp4Resident(m: *Metal) void {
        if (!m.fp4_joined) return;
        m.fp4_joined = false;
        const res = m.parts.resident orelse return;
        for (m.t.slots) |*s| for (s.kv.regions) |r| if (r.fp4) |f| res.remove(f.buf);
        if (m.parts.env.p.attn.nvfp4) |*np| res.remove(np.parts);
    }

    /// The idle ticker's target: macOS unwires an idle model in 1-2 s and a request then re-wires all of it first.
    fn holdWarm(m: *Metal) !void {
        const r = m.parts.resident orelse return;
        var t = r.target();
        // a plain queue of its own: the ticker's thread never commits on the family's queue mid-round
        t.queue = try m.parts.env.device.queue();
        m.warm = t;
    }

    /// The server's ticker target (null without a residency owner): idle ticks, and probes while a long prompt runs.
    pub fn keepalive(m: *Metal) ?api.keepalive.Target {
        return if (m.warm != null) .{ .ctx = &m.warm.?, .tick = mtl.keepalive.Target.tick, .probe = mtl.keepalive.Target.busy } else null;
    }

    /// One slot per stream. The verify window may include context copies beyond the drafter's block.
    pub fn model(m: *Metal) serve_lanes.Model {
        const dshape = m.dsparkShape();
        return .{
            .ptr = m,
            .vision = m.vision(),
            .name = "dsv41-metal",
            .slots = m.opt.slots,
            .limit = m.opt.limit,
            .world = 1,
            .prefill_step = m.opt.prompt.chunk,
            .solo_prefill_step = m.opt.prompt.solo_chunk,
            .forward_rows = m.forward_rows,
            .shape = dshape,
            .target = targetFn,
            .pass = passFn,
            .draft_kv = if (m.dp) |d| .{ .bytes = d.rings.len * d.rings[0].length(), .dtype = .bf16, .scope = .rank } else if (m.ds2) |d| .{ .bytes = d.cx.own_swa_rings.len * d.cx.own_swa_rings[0].length(), .dtype = .bf16, .scope = .rank } else null,
            .calibrate = calibrate,
            .spec_default = m.early != null or m.early_ds2 != null,
            .spec_nucleus_default = m.early != null or m.early_ds2 != null,
            .hybrid_default = (m.dp != null or m.ds2 != null) and m.parts.env.c.format != .exl3 and m.parts.front == null,
            .memory = .{ .ctx = m, .read = memory },
            .health = .{ .ctx = m, .read = healthy },
            .keepalive = m.keepalive(),
            .close = close,
            // a cost table measured on this machine (TF_DSV41_CALIB or TF_DSV41_CALIB_FILE), else the defaults
            .calib_id = m.opt.identity,
            .calib = knobs(),
            .steps = m.opt.steps,
            .decode_share = m.opt.decode_share,
            .prompt_cache = keptStates(m.parts.env.c, m.t.cache.on()),
            .rewind_cuts = if (keptStates(m.parts.env.c, m.t.cache.on())) .enabled else .disabled,
        };
    }

    /// The server's image input: PNG, JPEG or WebP bytes to the tower's patches (null: no tower, or no limits given).
    fn vision(m: *Metal) ?api.Vision {
        const v = m.parts.env.vision orelse return null;
        const lim = m.parts.images orelse return null;
        m.prep = .{ .io = lim.io, .cfg = v.w.cfg };
        return .{ .ctx = &m.prep, .prepare = prepare, .image_token = v.w.cfg.image_token_id, .image_tokens = lim.tokens, .max_images = lim.count, .explain = explain };
    }

    /// The server's words for this family's prepare errors it cannot word.
    fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.TooFewTokens => "the visual-token budget is too small",
            else => null,
        };
    }

    fn prepare(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const p: *const Prep = @ptrCast(@alignCast(ctx));
        const got = try vision_prepare.prepare(p.io, a, bytes, max_tokens, p.cfg);
        return .{ .pixels = got.pixels, .gh = got.gh, .gw = got.gw, .tokens = got.tokens, .hash = got.hash };
    }

    fn dsparkShape(m: *const Metal) host.dspark.Shape {
        const c = m.parts.env.c;
        return .{ .block = c.dspark_block, .noise = c.dspark_noise_token, .window = c.window, .rank = c.dspark_markov_rank, .hidden = c.hidden, .candidates = @min(candidates, c.vocab) };
    }

    /// TF_DSV41_CALIB and its neighbours; unset or blank keeps TF_DSV41_CALIB_FILE when set, else defaults.
    fn knobs() host.calib_env.Knobs {
        var k = host.calib_env.Knobs.fromEnv();
        const no_mode = std.mem.trim(u8, k.mode orelse "", " \t\r\n").len == 0;
        const no_file = std.mem.trim(u8, k.file orelse "", " \t\r\n").len == 0;
        if (no_mode and no_file) k.mode = "default";
        return k;
    }

    fn self(ctx: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ctx));
    }

    fn targetFn(ctx: *anyopaque) iface.Target {
        return self(ctx).t.target();
    }

    fn passFn(ctx: *anyopaque) ?iface.Pass {
        const m = self(ctx);
        if (m.ds2) |d| return d.pass();
        return if (m.dp != null) m.ad.pass() else null;
    }

    fn calibrate(ctx: *anyopaque, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape) anyerror!host.calib_lanes.Boot {
        return self(ctx).calibrateReport(a, io, dir, k, want, null);
    }

    /// `calibrate`, with what the measurement did written to `report` (the tests bound it).
    pub fn calibrateReport(m: *Metal, a: Allocator, io: std.Io, dir: []const u8, k: host.calib_env.Knobs, want: host.calib_env.Shape, report: ?*calib.Report) !host.calib_lanes.Boot {
        return calib.run(a, io, dir, k, want, .{ .t = m.t, .pass = if (m.ds2) |d| d.pass() else if (m.dp != null) m.ad.pass() else null, .slots = m.opt.slots, .limit = m.opt.limit, .vocab = m.parts.env.c.vocab, .shape = m.dsparkShape(), .report = report });
    }

    /// The device's allocated bytes now, the wired weights and the 230 GiB budget beside them.
    fn memory(ctx: ?*anyopaque, reset_peak: bool) ?api.Memory {
        const m = self(ctx.?);
        const used = m.parts.env.device.allocated();
        const peak = updatePeak(&m.peak, used, reset_peak);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const limit = if (m.parts.resident) |r| r.held.limit else null;
        return .{ .active = used, .cache = m.t.cache.held, .peak = peak, .pinned = wired, .limit = limit };
    }

    fn gib(x: u64) f64 {
        return @as(f64, @floatFromInt(x)) / (1 << 30);
    }

    /// Weights, KV (2,730 B a position), Engram, cache, prompt scratch, slots and the 2 GiB margin against 230 GiB.
    fn logBudget(m: *Metal) !void {
        const c = m.parts.env.c;
        const pool_bytes: u64 = if (m.opt.pool) |p| @as(u64, p.blocks) * pool_bufs.bytesPerBlock(c) else 0;
        const default_engram: u32 = if ((mtl.ResidencySet.totalRam() orelse 0) >= 384 << 30) 16_777_216 else 4_194_304;
        const engram_cap = @min(try environment.read(u32, "TF_DSV41_ENGRAM_CACHE", default_engram), 16_777_216);
        const engram_bytes = m.opt.engram_ram_bytes orelse @as(u64, engram_cap) * 280 * @as(u64, c.engram_layers.len);
        const wired = if (m.parts.resident) |r| r.held.bytes else 0;
        const scratch: u64 = if (m.t.pr) |p| @as(u64, p.s.buf.length()) + @as(u64, p.b.buf.length()) else 0;
        const rope: u64 = @as(u64, m.parts.env.tables.window.length()) + @as(u64, m.parts.env.tables.compressed.length());
        const decode: u64 = @as(u64, m.parts.env.s.buf.length());
        var slots: u64 = 0;
        for (m.t.slots) |*s| {
            for (s.kv.regions) |r| {
                slots += @as(u64, r.window.length());
                if (r.owned) {
                    if (r.pool) |b| slots += @as(u64, b.length());
                    if (r.keys) |b| slots += @as(u64, b.length());
                }
                if (r.fp4) |f| slots += @as(u64, f.buf.length());
                if (r.carry) |b| slots += @as(u64, b.length());
                if (r.inputs) |b| slots += @as(u64, b.length());
            }
            if (s.kv.taps) |b| slots += @as(u64, b.length());
        }
        const nvfp4_parts: u64 = if (m.parts.env.p.attn.nvfp4) |*np| @as(u64, np.parts.length()) else 0;
        const target_bytes = unwiredTargetBytes(pool_bytes, scratch, rope, decode, slots, nvfp4_parts);
        const counted = if (wired > 0) wired else target_bytes;
        const total = counted +| engram_bytes +| m.opt.cache_bytes +| (2 << 30);
        const ceiling: u64 = if (m.parts.resident) |r| (r.held.limit orelse 230 << 30) else 230 << 30;
        std.log.info("dsv41 budget: weights+target {d:.1} GiB wired (KV {d:.2} GiB, {d} B/pos inside), Engram {d:.2} GiB, cache cap {d:.2} GiB, margin 2.0 GiB: {d:.1} GiB of {d:.1} GiB", .{ gib(counted), gib(pool_bytes), pool_bufs.bytesPerBlock(c) / pool.block, gib(engram_bytes), gib(m.opt.cache_bytes), gib(total), gib(ceiling) });
        if (m.parts.resident == null) std.log.warn("dsv41 budget: weights are unwired; the total omits them and cannot be trusted", .{});
        if (total > ceiling) std.log.warn("dsv41 budget: {d:.1} GiB exceeds the {d:.1} GiB ceiling; lower the prompt cache or pool", .{ gib(total), gib(ceiling) });
    }

    fn healthy(ctx: *anyopaque) bool {
        return !self(ctx).t.failed;
    }

    fn close(ctx: *anyopaque) void {
        const m = self(ctx);
        if (m.early) |e| {
            var buf: [160]u8 = undefined;
            std.log.info("dsv41 metal: {s}", .{e.describe(&buf)});
            e.deinit();
        }
        if (m.early_ds2) |e| {
            var buf: [160]u8 = undefined;
            std.log.info("dsv41 metal: {s}", .{e.describe(&buf)});
            e.deinit();
        }
        m.t.behind = null;
        if (m.warm) |w| w.queue.deinit();
        if (m.ds2) |p| p.deinit();
        if (m.dp) |p| p.deinit();
        if (m.rp) |p| p.log();
        m.leaveFp4Resident();
        m.t.deinit();
        if (m.rp) |p| p.deinit();
        if (m.parts.owner) |o| o.close(o.ctx);
        m.a.destroy(m);
    }
};

test "serve slots: a fixed --parallel beats TF_DSV41_SLOTS and a stage link is one seat" {
    try std.testing.expectEqual(@as(u32, 4), resolveSlots(false, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 64, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(false, false, 4, 1));
    try std.testing.expectEqual(@as(u32, 8), resolveSlots(false, false, 8, null));
    try std.testing.expectEqual(@as(u32, 16), resolveSlots(false, false, 64, null));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, true, 4, 1));
    try std.testing.expectEqual(@as(u32, 1), resolveSlots(true, false, 8, null));
}

test "memory peak: high-water mark climbs, a reset restarts at the live value" {
    var peak: u64 = 0;
    try std.testing.expectEqual(@as(u64, 100), updatePeak(&peak, 100, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 250, false));
    try std.testing.expectEqual(@as(u64, 250), updatePeak(&peak, 120, false));
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 120, true));
    try std.testing.expectEqual(@as(u64, 120), peak);
    try std.testing.expectEqual(@as(u64, 120), updatePeak(&peak, 90, false));
    try std.testing.expectEqual(@as(u64, 300), updatePeak(&peak, 300, false));
}

test "dsv41 metal serve: an EXL3 pack keeps its store but advertises no speculative warm pass" {
    var c: host.config.Config = .{};
    c.format = .exl3;
    // the store keeps a state for a resume; the warm pass and the cut it marks are not advertised
    try std.testing.expect(!keptStates(&c, true));
    try std.testing.expect(!keptStates(&c, false));
    c.format = .release_fp8;
    try std.testing.expect(keptStates(&c, true));
    try std.testing.expect(!keptStates(&c, false));
    // the gate is the advertisement alone: the decode window the pack verifies is not it
    try std.testing.expectEqual(@as(u32, 16), forwardRows(&c));
    c.format = .exl3;
    try std.testing.expectEqual(@as(u32, 8), forwardRows(&c));
}

test {
    _ = @import("target_launch.zig");
}

test "serve: hybrid DSpine2 calibration distinguishes wider passes and leaves unnamed tables alone" {
    try std.testing.expectEqual(0, hybridPassIdentity(0, 16, 16, 8));
    try std.testing.expectEqual(17, hybridPassIdentity(17, 16, 8, 7));
    try std.testing.expectEqual(17, hybridPassIdentity(17, 16, 16, null));
    try std.testing.expect(hybridPassIdentity(17, 8, 8, null) != 17);
    try std.testing.expect(hybridPassIdentity(17, 16, 16, 8) != 17);
    try std.testing.expect(hybridPassIdentity(17, 16, 16, 8) != hybridPassIdentity(17, 16, 16, 4));
    try std.testing.expect(hybridPassIdentity(17, 16, 16, 8) != hybridPassIdentity(17, 16, 8, 8));
    for ([_]u32{ 8, 16 }) |launch_rows| {
        const normal = hybridPassIdentity(17, launch_rows, 8, 7);
        try std.testing.expect(normal != hybridPassIdentity(17, launch_rows, 8, 4));
        try std.testing.expect(normal != hybridPassIdentity(17, launch_rows, 8, 8));
    }
}

test "serve: an eight-row window fits seven proposals and a wider one still caps DSpine2 at its block" {
    try std.testing.expectEqual(@as(u32, 7), effectiveTailSlots(8, 8, null));
    try std.testing.expectEqual(@as(u32, 8), effectiveTailSlots(8, 16, null));
    // Explicit TF_DSV41_DRAFT_DEPTH override always wins (clamped to 1..block_size)
    try std.testing.expectEqual(@as(u32, 8), effectiveTailSlots(8, 8, 8));
    try std.testing.expectEqual(@as(u32, 4), effectiveTailSlots(8, 16, 4));
    try std.testing.expectEqual(@as(u32, 1), effectiveTailSlots(8, 8, 0));
    try std.testing.expectEqual(@as(u32, 8), effectiveTailSlots(8, 8, 64));
    try std.testing.expectEqual(@as(u32, 8), effectiveTailSlots(8, 16, 15));
    // Defensive forward_rows <= 1 fallback
    try std.testing.expectEqual(@as(u32, 8), effectiveTailSlots(8, 1, null));
}

test "serve: unwiredTargetBytes accounts for 16,908,288 B NVFP4 parts buffer when active" {
    const parts = pipelines.attn.nvfp4PartsBytes();
    try std.testing.expectEqual(@as(usize, 16_908_288), parts);
    const base = unwiredTargetBytes(1000, 2000, 3000, 4000, 5000, 0);
    try std.testing.expectEqual(@as(u64, 15_000), base);
    const with_nvfp4 = unwiredTargetBytes(1000, 2000, 3000, 4000, 5000, parts);
    try std.testing.expectEqual(@as(u64, 15_000 + 16_908_288), with_nvfp4);
}
