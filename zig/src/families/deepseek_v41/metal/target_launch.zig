//! Decode launch shared by ordinary slot windows and tree shadow chains.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const forward = @import("forward.zig");
const scratch = @import("scratch.zig");
const round_prof = @import("round_prof.zig");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const target_ = @import("target.zig");
const Target = target_.Target;
const prompt = @import("prompt.zig");
const picks = @import("picks.zig");
pub const pick_rows = picks.rows;
const iface = host.iface;
const lanes = host.lanes;
const R = pipelines.max_rows;

/// A dynamic SSD layer must hold the entire launch's union of routed experts.
pub fn rowLimit(env: *const target_.Env) u32 {
    const layers = env.model.layers;
    if (layers.len == 0) return R;
    const routed = layers[0].x3_routed orelse return R;
    const pool = routed.fsr orelse return R;
    if (pool.pinned_layers == pool.layers) return R;
    return if (pool.dynSlots() >= @min(env.c.experts, R * env.c.topk)) R else 8;
}

/// A linear group stops at the launch limit, a tree or a repeated slot.
pub fn groupSize(segments: []const iface.Segment, slots: usize, limit: u32) !usize {
    var rows: usize = 0;
    for (segments, 0..) |g, i| {
        if (g.slot >= slots) return error.NoSlot;
        if (@import("tree.zig").branched(g)) return i;
        if (g.tokens.len > limit) return error.BadRows;
        if (rows + g.tokens.len > limit or duplicateSlot(segments[0..i], g.slot)) return i;
        rows += g.tokens.len;
    }
    return segments.len;
}

test "serve: a constrained SSD expert pool limits single windows and packed launches" {
    const check = std.testing;
    var pool: @import("fsr_exl3.zig").Pool = undefined;
    pool.layers = 2;
    pool.pinned_layers = 1;
    pool.pinned_slots = 384;
    var layer: @import("weights.zig").Layer = undefined;
    layer.x3_routed = .{ .arena = undefined, .table = undefined, .experts = undefined, .fsr = &pool };
    var env: target_.Env = undefined;
    env.c = &.{ .topk = 6, .experts = 384 };
    env.model.layers = &.{layer};
    const tokens: [8]u32 = @splat(1);
    var pair: [2]iface.Segment = @splat(.{ .slot = 0, .start = 0, .tokens = &tokens, .parents = null, .draws = &.{}, .sampling = null });
    pair[1].slot = 1;
    for ([_]usize{ 64, 80, 95, 96 }) |available| {
        pool.plan.slots = pool.pinned_slots + available;
        const limit = rowLimit(&env);
        try check.expectEqual(@as(u32, if (available < 96) 8 else 16), limit);
        try check.expectEqual(limit / 8, try groupSize(&pair, 2, limit));
    }
    try check.expectError(error.BadRows, groupSize(&pair, 2, 7));
    pool.pinned_layers = 2;
    pool.pinned_slots = 768;
    pool.plan.slots = 768;
    try check.expectEqual(16, rowLimit(&env));
}

/// One chain of a launch: the state it runs on, its ids from position `start`, the Engram ids before them.
pub const Run = struct { kv: *const kv.Slot, ids: []const u32, start: u32, lookback: []const u32 };

/// Build runs with the Engram lookback at each slot's starting position.
pub fn launch(t: *Target, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
    const look = t.env.c.engram_max_ngram - 1;
    var runs: [R]Run = undefined;
    for (group, runs[0..group.len]) |g, *r| {
        const s = &t.slots[g.slot];
        r.* = .{ .kv = &s.kv, .ids = g.tokens, .start = @intCast(g.start), .lookback = s.hist.items[@as(usize, @intCast(g.start)) -| look..@intCast(g.start)] };
    }
    return run(t, runs[0..group.len], group, rec);
}

/// One launch of the decode forward over the runs' rows, in order (at most R rows).
pub fn run(t: *Target, runs: []const Run, group: []const iface.Segment, rec: ?*round_prof.Round) !void {
    return runOpts(t, runs, group, rec, true);
}

fn runOpts(t: *Target, runs: []const Run, group: []const iface.Segment, rec: ?*round_prof.Round, allow_dense_mx: bool) !void {
    const e = t.env;
    const c = e.c;
    var pieces: [R]forward.Piece = undefined;
    var spans: [R]scratch.Span = undefined;
    var segs: [R]ctx_.Seg = undefined;
    var r0: u32 = 0;
    for (runs, 0..) |g, i| {
        const n: u32 = @intCast(g.ids.len);
        pieces[i] = .{ .ids = g.ids, .lookback = g.lookback };
        spans[i] = .{ .p0 = g.start, .n = n };
        segs[i] = .{ .slot = g.kv, .p0 = g.start, .r0 = r0, .n = n };
        r0 += n;
    }
    // the Engram rows' reads start now; each layer's rows land as its command buffer comes up (Hook.rows)
    const look_up = try forward.prepareIds(&t.b, c, pieces[0..runs.len], e.lookup);
    if (look_up) |l| forward.prefetchRows(pieces[0..runs.len], l);
    try e.s.writeSpans(c, spans[0..runs.len]);
    if (rec) |r| r.lap(.prepare);
    const x: ctx_.Ctx = .{ .c = c, .p = e.p, .s = e.s, .slot = segs[0].slot, .tables = e.tables, .p0 = segs[0].p0, .rows = r0, .segs = segs[0..runs.len], .allow_dense_mx = allow_dense_mx };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var hook: Hook = .{ .t = t, .group = group, .pieces = pieces[0..runs.len], .look_up = look_up };
    try forward.runTimed(&x, e.queue, e.model, &t.b, .{ .ctx = &hook, .rows = if (look_up != null) Hook.rows else null, .then = if (t.behind != null and group.len > 0) Hook.then else null }, rec);
}

/// A launch's hooks: each Engram layer's rows before the command buffer that reads them, the drafter's chain after.
const Hook = struct {
    t: *Target,
    group: []const iface.Segment,
    pieces: []const forward.Piece,
    look_up: ?forward.Lookup,

    fn rows(ctx: *anyopaque, li: usize) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        try forward.fillRows(&h.t.b, h.t.env.c, h.pieces, h.look_up.?, li);
    }

    fn then(ctx: *anyopaque) void {
        const h: *Hook = @ptrCast(@alignCast(ctx));
        const b = h.t.behind.?;
        var taps: [R]mtl.Buffer = undefined;
        if (h.group.len > R) return;
        for (h.group, 0..) |g, i| taps[i] = h.t.slots[g.slot].kv.taps orelse return;
        b.queue(b.ctx, h.group, h.t.b.logits.buf, h.t.b.logits.off, taps[0..h.group.len]);
    }
};

/// Whether the next segment would repeat a slot already in this launch.
pub fn duplicateSlot(done: []const iface.Segment, slot: u32) bool {
    for (done) |o| if (o.slot == slot) return true;
    return false;
}

/// Starts reading the Engram rows of the slot's next pending row (a guess: a cut commit only wastes the reads).
pub fn prefetchNext(t: *const Target, l: forward.Lookup, g: iface.Segment, out: []const u32) void {
    if (t.env.c.engram_layers.len == 0) return;
    var acc: usize = 0;
    while (acc + 1 < g.tokens.len and g.tokens[acc + 1] == out[acc]) acc += 1;
    const hist = t.slots[g.slot].hist.items;
    const at: usize = @intCast(g.start + acc + 1);
    const look = t.env.c.engram_max_ngram - 1;
    forward.prefetchRows(&.{.{ .ids = out[acc..][0..1], .lookback = hist[at -| look..at] }}, l);
}

/// Short completed-tail prompt suffix (1..48 rows, text-only, e.g. warm follow-up or trailing `<think>` after `keepAt`):
/// runs in <= 16-row decode forward chunks instead of the 4096-row prompt pipeline (~190+ ms).
pub fn finishPromptShort(t: *Target, s: *target_.Slot, n: u32) !?[]const f32 {
    const max_short: u32 = 48;
    const pr = &(t.pr orelse return null);
    if (pr.o.full or s.image_rows != null) return null;
    if (s.tail.end != s.tail.done or n <= s.tail.done) return null;
    const start: u32 = s.tail.done;
    const rem: u32 = n - start;
    if (rem > max_short) return null;
    pr.forget(&s.tail);
    const c = t.env.c;
    const look = c.engram_max_ngram - 1;
    const t0 = prompt.now();
    var pos: u32 = start;
    var last_step: u32 = 0;
    while (pos < n) {
        const step: u32 = @min(t.launch_rows, n - pos);
        const lb = s.hist.items[@as(usize, pos) -| look..pos];
        runOpts(t, &.{.{ .kv = &s.kv, .ids = s.hist.items[pos .. pos + step], .start = pos, .lookback = lb }}, &.{}, null, false) catch |e| return t.fail(e);
        if (s.kv.taps) |tb| {
            const w = c.dspark_targets.len * c.hidden;
            const tr = tb.slice(u16, @as(usize, step) * w);
            for (0..step) |i| t.ringPut(s, pos + @as(u32, @intCast(i)), tr[i * w ..][0..w]);
        }
        if (s.dspine2_cap) |*cap| cap.recordRows(pos, step);
        pos += step;
        last_step = step;
    }
    s.tail.end = n;
    s.tail.done = n;
    if (@import("sys").environment.Process.get(.{}, "TF_DSV41_PROMPT_PROF") != null) {
        std.log.scoped(.dsv41).info("prompt {d} rows (short decode +{d}): {d} ms", .{ n, rem, (prompt.now() - t0) / std.time.ns_per_ms });
    }
    const V: usize = c.vocab;
    const row = t.b.logitsOf(c, last_step)[@as(usize, last_step - 1) * V ..][0..V];
    pr.head = 1;
    @memcpy(pr.b.bytes(pr.b.logits, V * 4), std.mem.sliceAsBytes(row));
    return row;
}

/// The serial reference without lanes: the prompt, then one row a step, each drawn at its own position.
pub fn serial(t: *Target, slot: u32, ids: []const u32, n: usize, smp: ?lanes.Sampling) ![]u32 {
    const tg = t.target();
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(t.a);
    var tok = try tg.prefill(slot, ids, smp, ids.len);
    while (out.items.len < n) {
        try out.append(t.a, tok);
        const at: u64 = ids.len + out.items.len - 1;
        var ch: [1]u32 = undefined;
        var cs = [_][]u32{&ch};
        try tg.window(&.{.{ .slot = slot, .start = at, .tokens = &.{tok}, .parents = null, .draws = &.{at + 1}, .sampling = smp }}, &cs);
        tok = ch[0];
    }
    tg.release(slot);
    return out.toOwnedSlice(t.a);
}

/// Picks a segment's choices using GPU argmax for greedy rows (falling back on NaN or sampled rows).
pub fn chooseSegment(t: *const Target, lg: []const f32, r0: usize, n: usize, V: usize, g: iface.Segment, out: []u32) !void {
    if (t.env.p.decode_fused != null and (g.sampling == null or g.sampling.?.temperature <= 0)) {
        const ids = t.b.argmaxOf(r0 + n)[r0..][0..n];
        var ok = true;
        for (ids) |id| if (id >= V) {
            ok = false;
            break;
        };
        if (ok) {
            @memcpy(out, ids);
            return;
        }
    }
    try picks.chooseWindow(t, lg[r0 * V ..][0 .. n * V], g.draws, g.sampling, out);
}
