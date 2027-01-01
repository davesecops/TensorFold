//! Only a priced copy can bypass a single DSpine2-b8 pass. Zero trims use the current pass's confidence.
const std = @import("std");
const lanes = @import("lanes");
const ln = @import("lanes.zig");
const iface = @import("iface.zig");
const depth = @import("depth.zig");
const lookup = @import("lookup.zig");
const PassStats = @import("policy.zig").PassStats;

pub fn enabled(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, "TF_DSV41_PREPASS_GATE", raw, true);
}
const width = 8;
const history = 4;
const eps = 1e-12;

pub const Gate = struct {
    max_copy: u32,
    copy_cap: usize,

    /// Only Metal declares this capability. A shared server retains the shared planner even between admissions.
    pub fn init(x: *const ln.Lanes, cfg: *const lanes.Config) ?Gate {
        const d = &x.policy.depth;
        if (x.opts.slots != 1 or x.opts.shape.block != width or x.opts.lane_alloc or x.opts.siblings != 0) return null;
        if (x.autoskip != 0 or d.set.mode != .cost or d.set.hybrid.enabled or d.set.cap == 0) return null;
        if (d.forward_rows != width or cfg.family_width != width or !cfg.family_mtp) return null;
        if (cfg.root_copies or cfg.context_copies) return null;
        return .{
            .max_copy = if (cfg.lone_copies) cfg.max_copy else 0,
            .copy_cap = cfg.copy_cap orelse cfg.max_copy,
        };
    }
};

const Sample = struct { rows: u32, kept: u32 };
const Forecast = struct { tokens: f64, ms: f64 };

pub const State = struct {
    recent: [history]Sample = undefined,
    count: usize = 0,
    pending: ?usize = null, // length of the selected copy awaiting verification

    fn push(st: *State, rows: u32, kept: u32) void {
        if (st.count == history) {
            std.mem.copyForwards(Sample, st.recent[0 .. history - 1], st.recent[1..]);
            st.count -= 1;
        }
        st.recent[st.count] = .{ .rows = rows, .kept = kept };
        st.count += 1;
    }

    pub fn commit(st: *State, c: lanes.trim.Commit, shown: bool, paid: bool, passes: *PassStats) void {
        defer st.pending = null;
        if (!c.alone) return;
        if (paid) {
            // A zero trim paid for a pass and yielded one token. A copy tells us nothing about the unused head.
            if (shown and !c.copied) st.push(c.rows, @intCast(c.path.len));
        } else if (st.pending) |k| {
            // Retain the skip counter so an unexpected zero-length decision stays visible in the pass log.
            if (k == 0) {
                passes.prepass_skips += 1;
            } else if (c.copied and c.rows > 1) passes.prepass_copies += 1;
        }
    }

    /// Reprice recent neural windows at today's context and room. The cold prior matches Depth.price.
    fn forecast(st: *const State, d: *const depth.Depth, pos: u64, cap: usize) Forecast {
        const fixed = d.fixedMs(pos, true);
        if (st.count == 0) return .{ .tokens = 2, .ms = d.costs.windowMs(2) + fixed };
        var tokens: f64 = 0;
        var verify: f64 = 0;
        for (st.recent[0..st.count]) |s| {
            tokens += @floatFromInt(@min(s.kept, cap + 1));
            verify += d.costs.windowMs(@intCast(@min(s.rows, cap + 1)));
        }
        const n: f64 = @floatFromInt(st.count);
        return .{ .tokens = tokens / n, .ms = verify / n + fixed };
    }

    /// Null runs the head. The bare anchor is a price floor for copies, never a pre-pass action.
    pub fn choose(st: *const State, d: *const depth.Depth, slot: u32, pos: u64, cap: usize, qs: []const f64) ?usize {
        return st.chooseAtRate(d, d.price(slot, pos, true).rate, pos, cap, qs);
    }

    fn chooseAtRate(st: *const State, d: *const depth.Depth, rate: f64, pos: u64, cap: usize, qs: []const f64) ?usize {
        if (qs.len == 0) return null;
        const neural = st.forecast(d, pos, cap);
        const no_pass: depth.Price = .{ .rate = rate, .fixed = d.slotFixedMs(pos) };
        const plain_ms = d.costs.windowMs(1) + no_pass.fixed;
        const bare = 1.0 - rate * plain_ms;
        const head = neural.tokens - rate * neural.ms;
        const copy = no_pass.best(qs, d.costs.verify, 1);
        if (!(copy.surplus > @max(head, bare) + eps)) return null;
        if (copy.surplus > eps) return copy.k;
        // A streak of perfect copies can put every feasible forecast below the realized rate.
        const copy_ms = d.costs.verify[copy.k] + no_pass.fixed;
        const copy_tokens = copy.surplus + rate * copy_ms;
        if (copy_tokens * neural.ms > neural.tokens * copy_ms + eps) return copy.k;
        return null;
    }
};

fn eligible(s: *const lanes.Stream) bool {
    if (!s.drafts or s.finished or s.force.items.len != 0 or s.grammar != null) return false;
    if (s.draft_budget != null or s.draft_hint != null or s.entropy_gov != null) return false;
    // The core's ordinary suffix lookup keeps its own priority. Only the family can price a copy here.
    if (s.proposer) |p| if (p.vtable.priced and lookup.Proposer.of(s) == null) return false;
    return true;
}

/// The window starts at the last context token. Its remaining rows are the possible accepted prefix.
fn tokAt(context: []const u32, tokens: []const u32, i: usize) u32 {
    return if (i < context.len) context[i] else tokens[i - context.len + 1];
}

/// Both exclusive ends share a triple. The unknown bonus could match the token at `end`.
fn possibleLength(set: lookup.Settings, context: []const u32, tokens: []const u32, cur_end: usize, end: usize) usize {
    var prev: usize = 3;
    while (prev < @min(end, lookup.extend_to - 1)) : (prev += 1) {
        if (tokAt(context, tokens, end - 1 - prev) != tokAt(context, tokens, cur_end - 1 - prev)) break;
    }
    if (prev + 1 < set.min_match) return 0;
    if (set.copy_drafter) {
        if (end + 1 >= cur_end - prev) return 0;
        if (tokAt(context, tokens, end + 1) >= lookup.vbase) return 0;
    }
    return prev + 1;
}

/// Longest reachable suffix including the bonus. Null means that the index cannot safely rule out a copy.
fn maxPossibleCopyMatch(p: *const lookup.Proposer, context: []const u32, tokens: []const u32) ?usize {
    const index = &p.req.index;
    const set = p.planner.set;
    if (set.min_match < 4 or index.n != 3 or index.indexed != context.len or context.len < 3) return null;
    if (tokens.len == 0 or tokens.len > width or tokens[0] != context[context.len - 1]) return null;
    var tail: [width + 2]u32 = undefined;
    @memcpy(tail[0..2], context[context.len - 3 ..][0..2]);
    @memcpy(tail[2..][0..tokens.len], tokens);
    var best: usize = 0;
    for (0..tokens.len) |i| {
        const key = tail[i..][0..3].*;
        const cur_end = context.len + i;
        if (index.ends.get(key)) |ends| {
            // A truncated bucket could hide the only long match. Bound the work without losing an old hit.
            if (ends.items.len > 256) return lookup.extend_to;
            for (ends.items) |end| best = @max(best, possibleLength(set, context, tokens, cur_end, end));
        }
        // The index stops before the pending token. Include possible matches within the new prefix itself.
        for (0..i) |j| {
            if (std.mem.eql(u32, &key, tail[j..][0..3]))
                best = @max(best, possibleLength(set, context, tokens, cur_end, context.len + j));
        }
    }
    return best;
}

/// Use the strongest reachable band and longest offer, even if they belong to different prefixes.
fn copyBound(gate: Gate, s: *const lanes.Stream, tokens: []const u32, buf: *[width - 1]f64) ?[]const f64 {
    if (gate.max_copy == 0 or gate.copy_cap == 0) return &.{};
    const p = lookup.Proposer.of(s) orelse return &.{};
    const set = p.planner.set;
    if (!set.lookup) return &.{};
    const best = maxPossibleCopyMatch(p, s.context.items, tokens) orelse return null;
    if (best < set.min_match) return &.{};
    const n: usize = @intCast(@min(gate.max_copy, gate.copy_cap, set.max_rows - 1));
    var q: f64 = 0;
    for (lookup.bandOf(set.min_match)..lookup.bandOf(@intCast(best)) + 1) |b| {
        q = @max(q, p.planner.bandCandidate(&p.req, b, n).q);
    }
    @memset(buf[0..n], q);
    return buf[0..n];
}

/// In a full, indexed chain window, defer both launches only for a possible winning copy.
pub fn waitForCommit(x: *ln.Lanes, windows: []const lanes.backend.Window, segs: []const iface.Segment) bool {
    const gate = x.policy.gate orelse return false;
    if (windows.len != 1) return false;
    const s = windows[0].stream;
    if (!eligible(s)) return false;
    const st = x.state(s) orelse return true;
    const g = segs[0];
    if (!st.shown_set or !st.pass_queued or g.parents != null) return true;
    const rows: u32 = @intCast(g.tokens.len);
    const room = s.draftRoom();
    // Stop at the length or thinking limit. With two tokens left, even a one-row commit forces headDepth to zero.
    if (room <= rows or room <= 2) return true;
    var buf: [width - 1]f64 = undefined;
    const qs = copyBound(gate, s, g.tokens, &buf) orelse return true;
    if (qs.len == 0) return false;
    // Only a reachable copy needs the full next depth assumed by the price simulation.
    if (room < rows + width) return true;
    const d = &x.policy.depth;
    const ms = d.costs.windowMs(rows) + d.fixedMs(g.start, true);
    for (1..g.tokens.len + 1) |m| {
        var next = st.prepass;
        next.push(rows, @intCast(m));
        const rate = d.rateAfter(st.slot, .{ .tokens = @floatFromInt(m), .ms = ms });
        if (next.chooseAtRate(d, rate, g.start + m, @min(width - 1, d.set.cap), qs) != null) return true;
    }
    return false;
}

/// Called after kept taps land, before any proposal. Never credit a cancellation for an already launched pass.
pub fn suppress(x: *ln.Lanes, st: *ln.St, r: lanes.backend.DraftRequest, anchor: u32, requests: usize) bool {
    const gate = x.policy.gate orelse return false;
    const s = r.stream;
    if (requests != 1 or st.spec_queued or !eligible(s)) return false;
    const context = s.context.items;
    const opening = r.first != null and context.len == st.start;
    if (opening and (s.isEos(anchor) or s.think_end == anchor)) return false;
    if (!opening and (context.len != st.start + 1 or context[context.len - 1] != anchor)) return false;
    const room = s.draftRoom() - 1 - @as(i64, @intFromBool(opening));
    if (room <= 0) return false;

    if (gate.max_copy == 0 or gate.copy_cap == 0) return false;
    const p = lookup.Proposer.of(s) orelse return false;
    // Like windows.copyProposal, keep optional lookup failures off the request's error path.
    const found = p.prepare(context, if (opening) anchor else null, @min(gate.max_copy, room)) catch return false;
    const c = found orelse return false;
    var buf: [lookup.max_rows]f64 = undefined;
    const qs = c.chances(&buf)[0..@min(c.len, gate.copy_cap)];
    const d = &x.policy.depth;
    const k = st.prepass.choose(d, st.slot, st.start, @min(r.depth, d.set.cap), qs) orelse return false;
    p.prepared.?.selected = k;
    st.prepass.pending = k;
    return true;
}

test "prepass: one lambda, H on every path and F only on the neural path" {
    const t = std.testing;
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(t.allocator, .{ .verify = &verify, .draft = 6 }, 8, .{
        .joint = 2,
        .host_ms = 4,
        .ctx_ms_per_k = 1,
    });
    defer d.deinit();
    var state: State = .{};
    // Cold neural forecast is two tokens in 35 ms. The same copy loses if charged for the pass.
    const lambda = 2.0 / 35.0;
    try t.expect(1.7 - lambda * 29 > 0 and 1.7 - lambda * 35 < 0);
    try t.expectEqual(@as(?usize, 1), state.choose(&d, 0, 1024, 7, &.{0.7}));
    try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 1024, 7, &.{0.6}));
    // A positive copy is still worse than a productive recent head.
    var passes: PassStats = .{};
    state.commit(.{ .stream = undefined, .drafted = true, .rows = 4, .parents = null, .path = &.{ 0, 1, 2, 3 }, .bonus = 1 }, true, true, &passes);
    try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 1024, 7, &.{0.99}));
    const slot = try d.state(0);
    slot.rounds.push(.{ .tokens = 8, .ms = 50 });
    try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 1024, 7, &.{}));
}

test "prepass: ranked matches need a continuation before the suffix and cannot start on an image" {
    const ranked: lookup.Settings = .{ .copy_drafter = true, .min_match = 4 };
    const ordinary: lookup.Settings = .{ .min_match = 4 };
    const adjacent = [_]u32{ 1, 2, 3, 4, 1, 2, 3 };
    const image = [_]u32{ 1, 2, 3, 4, lookup.vbase, 1, 2, 3 };
    const valid = [_]u32{ 1, 2, 3, 4, 9, 1, 2, 3 };
    try std.testing.expectEqual(0, possibleLength(ranked, &adjacent, &.{3}, adjacent.len, 3));
    try std.testing.expectEqual(4, possibleLength(ordinary, &adjacent, &.{3}, adjacent.len, 3));
    try std.testing.expectEqual(0, possibleLength(ranked, &image, &.{3}, image.len, 3));
    try std.testing.expectEqual(4, possibleLength(ranked, &valid, &.{3}, valid.len, 3));
}

test "prepass: a shorter reachable match can have a stronger learned band than the longest one" {
    const t = std.testing;
    // After 6,7,8 a bonus of 9 completes an eight-token match. A bonus of 43 completes a four-token match.
    const context = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 44, 6, 7, 8, 43, 42, 44, 2, 3, 4, 5, 6, 7, 8 };
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    const costs: @import("costs.zig").Costs = .{ .verify = &verify, .draft = 6 };
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .max_rows = 6 }, &costs, true);
    var p = try lookup.Proposer.init(&pl, t.allocator, &context, &.{});
    defer p.deinit();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "bands", .prompt = &context, .max_new = 40, .proposer = p.proposer() });
    defer s.deinit(t.allocator);
    _ = try p.prepare(&context, null, 7);
    p.req.acc[0] = 100;
    p.req.tri[0] = 100;
    p.req.tri[1] = 100;
    try t.expectEqual(@as(?usize, 8), maxPossibleCopyMatch(&p, &context, &.{8}));
    const gate: Gate = .{ .max_copy = 7, .copy_cap = 6 };
    var buf: [width - 1]f64 = undefined;
    const bound = copyBound(gate, &s, &.{8}, &buf).?;
    try t.expectEqual(5, bound.len);
    try t.expectEqual(lookup.Planner.pOf(&p.req, 0), bound[0]);
    p.req.acc[0] = 0;
    p.req.skipped[1] = lookup.copy_probe_every - 1;
    const probe = copyBound(gate, &s, &.{8}, &buf).?;
    try t.expectApproxEqAbs(0.925, probe[0], 1e-12);
    try t.expectEqual(lookup.copy_probe_every - 1, p.req.skipped[1]);
}
