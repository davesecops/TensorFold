//! Real lane scheduling over the CPU twin, including asynchronous speculation and committed tap validation.
const std = @import("std");
const core = @import("lanes");
const ln = @import("lanes.zig");
const lookup = @import("lookup.zig");
const prepass = @import("prepass.zig");
const iface = @import("iface.zig");
const twin = @import("twin.zig");
const depth = @import("depth.zig");
const PassStats = @import("policy.zig").PassStats;
const t = std.testing;
const gpa = t.allocator;
const sampled: core.Sampling = .{ .temperature = 0.85, .top_p = 0.9, .seed = 42 };

test "prepass: deployment defaults on and only accepts explicit bits" {
    try t.expect(try prepass.enabled(null));
    try t.expect(try prepass.enabled("1"));
    try t.expect(!try prepass.enabled("0"));
    for ([_][]const u8{ "", " ", "01", " 1", "1 ", "true", "-1", "2" }) |raw|
        try t.expectError(error.InvalidEnvironment, prepass.enabled(raw));
}

test "prepass: one lambda, H on every path and F only on the neural path" {
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{
        .joint = 2,
        .host_ms = 4,
        .ctx_ms_per_k = 1,
    });
    defer d.deinit();
    var state: prepass.State = .{};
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

test "prepass: four one-token returns cannot suppress the pass without a winning copy" {
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{});
    defer d.deinit();
    var state: prepass.State = .{};
    train(&state, 4, 1);
    const slot = try d.state(0);
    for (0..4) |_| slot.rounds.push(.{ .tokens = 1, .ms = 37 });
    const rate = d.price(0, 0, true).rate;
    try t.expect(1.0 / verify[0] > rate);
    // A weak copy beats the head but loses to the bare anchor. Still run the head for its confidence.
    try t.expect(1.05 - rate * verify[1] > 0 and 1.05 - rate * verify[1] < 1 - rate * verify[0]);
    for ([_]bool{ true, false }) |skip| {
        d.set.skip = skip;
        try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 0, 7, &.{}));
        try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 0, 7, &.{0.05}));
        try t.expectEqual(@as(?usize, 1), state.choose(&d, 0, 0, 7, &.{0.7}));
    }
}

fn train(state: *prepass.State, rows: u32, kept: usize) void {
    const path = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var stats: PassStats = .{};
    for (0..4) |_| state.commit(.{
        .stream = undefined,
        .drafted = true,
        .rows = rows,
        .parents = null,
        .path = path[0..kept],
        .bonus = 1,
    }, true, true, &stats);
}

test "prepass: a full-hit copy cannot price the next fast copy out of reach" {
    var verify = [_]f64{ 20, 24, 27, 36, 38, 40, 42, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{});
    defer d.deinit();
    var state: prepass.State = .{};
    const slot = try d.state(0);
    const qs: [7]f64 = @splat(0.995);
    try t.expectEqual(@as(?usize, 7), state.choose(&d, 0, 0, 7, &qs));
    slot.rounds.push(.{ .tokens = 8, .ms = 44 });
    try t.expectEqual(@as(?usize, 7), state.choose(&d, 0, 8, 7, &qs));
}

test "prepass: compare rates when a warm copy streak puts every surplus below zero" {
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{ .joint = 2, .host_ms = 4, .ctx_ms_per_k = 1 });
    defer d.deinit();
    var state: prepass.State = .{};
    train(&state, 5, 3);
    const slot = try d.state(0);
    for (0..4) |_| slot.rounds.push(.{ .tokens = 3, .ms = 44 });
    for (0..8) |_| slot.rounds.push(.{ .tokens = 8, .ms = 48 });
    const qs: [7]f64 = @splat(0.925);
    try t.expect(d.price(0, 0, false).best(&qs, &verify, 1).surplus < 0);
    try t.expectEqual(@as(?usize, 7), state.choose(&d, 0, 0, 7, &qs));
}

test "prepass: high lambda cannot promote a short copy slower than the neural forecast" {
    var verify = [_]f64{ 20, 24, 27, 36, 38, 40, 42, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{});
    defer d.deinit();
    var state: prepass.State = .{};
    train(&state, 4, 4);
    const slot = try d.state(0);
    for (0..depth.rate_window) |_| slot.rounds.push(.{ .tokens = 8, .ms = 50 });
    const rate = d.price(0, 0, false).rate;
    try t.expect(1.7 - rate * 24 > @max(1 - rate * 20, 4 - rate * 42));
    try t.expectEqual(@as(?usize, null), state.choose(&d, 0, 0, 7, &.{0.70}));
}

test "prepass: copy preview excludes EOS, does not count a rejected candidate twice, and honors the scheduled head" {
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7 };
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{});
    defer d.deinit();
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &d.costs, true);
    var p = try lookup.Proposer.init(&pl, gpa, &prompt, &.{10});
    defer p.deinit();
    var s = try core.Stream.init(gpa, .{ .id = "copy", .prompt = &prompt, .max_new = 20, .proposer = p.proposer() });
    defer s.deinit(gpa);
    const preview = (try p.prepare(s.context.items, 8, 7)).?;
    try t.expectEqual(1, preview.len);
    try t.expectEqual(0, p.req.skipped[1]);
    _ = try s.commit(gpa, &.{8}, &.{});
    lookup.Proposer.schedule(&s, &d, 0, prompt.len, true, &.{ 1, 1, 1, 1 });
    for (0..2) |_| {
        const ds = try p.proposer().pricedWindow(s.context.items, 7, true);
        try t.expectEqual(0, ds.len);
    }
    try t.expectEqual(1, p.req.skipped[1]);
    try t.expectEqual(s.context.items.len, p.req.index.tokens.items.len);
    try t.expect(p.req.kind == .dspark);
}

/// Record real arm calls separately from the async begin and synchronous proposal calls.
const Probe = struct {
    inner: iface.Pass,
    arms: usize = 0,
    begins: usize = 0,

    fn pass(p: *Probe) iface.Pass {
        return .{ .ptr = p, .vtable = &.{
            .arm = arm,
            .begin = begin,
            .collect = collect,
            .ingest = ingest,
            .propose = propose,
            .reset = reset,
            .markov = markov,
        } };
    }

    fn self(ctx: *anyopaque) *Probe {
        return @ptrCast(@alignCast(ctx));
    }

    fn arm(ctx: *anyopaque, _: u32, _: u64, _: u32, _: bool) void {
        self(ctx).arms += 1;
    }

    fn begin(ctx: *anyopaque, asks: []const iface.Ask) anyerror!void {
        const p = self(ctx);
        p.begins += 1;
        try p.inner.vtable.begin.?(p.inner.ptr, asks);
    }

    fn collect(ctx: *anyopaque, out: []iface.Proposal) anyerror!void {
        const p = self(ctx);
        try p.inner.vtable.collect.?(p.inner.ptr, out);
    }

    fn ingest(ctx: *anyopaque, slot: u32, start: u64, taps: iface.Taps, rows: []const u32) anyerror!void {
        try self(ctx).inner.ingest(slot, start, taps, rows);
    }

    fn propose(ctx: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        try self(ctx).inner.propose(asks, out);
    }

    fn reset(ctx: *anyopaque, slot: u32) void {
        self(ctx).inner.reset(slot);
    }

    fn markov(_: *anyopaque) ?@import("dspark.zig").Markov {
        return null;
    }
};

const Case = enum { opening, behind, hard, gap, preview_oom, streak, short, weak, overlap };
const reply = 40;
const Result = struct {
    tokens: [reply]u32 = undefined,
    stats: PassStats = .{},
    resumed: usize = 0,
    arms: usize = 0,
    begins: usize = 0,
};

/// The latest committed tap and the entire visible ring must be correct even while no pass is being launched.
fn checkTaps(d: *twin.Drafter, st: *const ln.St) !void {
    try t.expectEqual(st.start, st.ring_end.?);
    const dim = d.t.dims.dim;
    const end: usize = @intCast(st.start);
    for (end -| d.shape.window..end) |pos| {
        const row = pos % d.shape.ring();
        try t.expectEqual(@as(i64, @intCast(pos)), d.tags[st.slot][row]);
        const expected = d.t.committedTaps(st.slot, pos) orelse return error.MissingCommittedTap;
        try t.expectEqualSlices(f32, expected, d.rings[st.slot][row * dim ..][0..dim]);
    }
}

// The more recent 15-token match fails. The next 16-token match uses an independent band and wins.
const opening = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 47 } ++
    [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 45, 44, 43, 42, 41, 40, 39, 46 } ++
    [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
const behind = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 45, 2, 3, 4, 5, 6, 7 };
const hard = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
const streak = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 } ++
    [_]u32{ 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 1, 2, 3, 4, 5, 6, 7 };
const strays = [_]u32{ 3, 4, 5, 6, 7, 8, 46, 12, 13, 14, 15, 16, 46, 21, 22, 23, 24, 46, 30, 31, 32, 46, 1, 2, 3, 4, 5, 6, 7 };

fn waitFor(x: *ln.Lanes, s: *core.Stream, tokens: []const u32) bool {
    const st = x.state(s).?;
    const shown = st.shown_set;
    defer st.shown_set = shown;
    st.shown_set = true;
    const w: core.backend.Window = .{ .stream = s, .pending = tokens[0], .held = 0, .tokens = tokens[1..], .parents = null, .positions = &.{} };
    const seg: iface.Segment = .{ .slot = st.slot, .start = st.start, .tokens = tokens, .parents = null, .draws = &.{}, .sampling = s.sampling };
    return prepass.waitForCommit(x, &.{w}, &.{seg});
}

fn run(case: Case, sampling: ?core.Sampling, enabled: bool, speculate: bool) !Result {
    const prompt: []const u32 = switch (case) {
        .opening, .preview_oom => &opening,
        .behind => &behind,
        .hard, .gap => &hard,
        .streak => &streak,
        .short, .weak => &strays,
        .overlap => &.{ 4, 1, 1 },
    };
    const target = try twin.Twin.init(gpa, .{ .block = 8, .window = 8, .head = if (case == .hard) 0.25 else 0 }, 2);
    defer target.deinit();
    if (case != .hard) {
        // A known continuation makes a copy eligible on precisely the desired round.
        const v = target.dims.vocab;
        @memset(target.bigram, 0);
        for (0..v) |i| target.bigram[i * v + (i + 1) % v] = 32;
        // At the last row of the winning copy the bonus must depend on the absolute-position draw.
        if (case == .opening or case == .behind) {
            const last: usize = if (case == .behind) 16 else 23;
            @memset(target.bigram[last * v ..][0..v], 0);
        }
        if (case == .overlap) {
            target.bigram[v + 2] = 0;
            target.bigram[v + 1] = 32;
        }
    }
    const d = try twin.Drafter.init(gpa, target, 2);
    defer d.deinit();
    d.check_ring = true;
    var probe: Probe = .{ .inner = d.passAsync() };
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    if (case == .hard) for (&verify, 0..) |*ms, i| {
        ms.* = 20 + 100 * @as(f64, @floatFromInt(i));
    };
    const x = try ln.Lanes.init(gpa, target.target(), probe.pass(), .{ .verify = &verify, .draft = 6 }, .{
        .slots = 1,
        .shape = d.shape,
        .spec = .{ .on = speculate, .nucleus = true },
        .depth = .{ .cap = 8, .joint = 2, .host_ms = 4, .ctx_ms_per_k = 0.095, .sampled_cal = true },
    });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try core.Config.init(gpa, try x.model(arena.allocator(), 64), 8, 7);
    defer cfg.deinit(gpa);
    x.policy.depth.forward_rows = 8;
    var clock: core.fake.FixedClock = .{};
    var e = core.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    if (try prepass.enabled(if (enabled) "1" else "0")) x.policy.gate = prepass.Gate.init(x, &cfg);
    try t.expectEqual(enabled, x.policy.gate != null);
    const min_match: i64 = if (case == .weak or case == .overlap) 4 else 8;
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = case != .overlap, .min_match = min_match }, &x.policy.depth.costs, true);
    var fail = std.testing.FailingAllocator.init(gpa, .{});
    var prop = try lookup.Proposer.init(&pl, fail.allocator(), prompt, &.{});
    defer prop.deinit();
    const count: u32 = if (case == .streak) 33 else reply;
    var s = try core.Stream.init(gpa, .{
        .id = "one",
        .prompt = prompt,
        .max_new = count,
        .sampling = sampling,
        .proposer = if (case == .hard or case == .gap) null else prop.proposer(),
        .think_budget = if (case == .gap) 6 else 0,
        .think_close = if (case == .gap) &.{ 40, 41, 42 } else &.{},
        .think_end = if (case == .gap) 41 else -1,
    });
    defer s.deinit(gpa);
    if (case == .preview_oom) fail.fail_index = fail.alloc_index + 4;
    try e.addStream(&s);
    if (case == .preview_oom) {
        try t.expect(fail.has_induced_failure);
        try t.expect(prop.req.index.indexed > 3 and prop.req.index.indexed < prompt.len);
        try t.expectEqual(1, d.passes);
        try t.expect(x.state(&s).?.prepass.pending == null);
        fail.fail_index = std.math.maxInt(usize);
    }
    if (case == .behind) {
        // Seven matching tokens at admission. The first bonus completes the match, even after a zero trim.
        const st = x.state(&s).?;
        @memset(st.conf[0..st.n], 0);
        try t.expectEqual(1, d.passes);
        if (enabled) try t.expect(waitFor(x, &s, &.{8}));
    }
    if (case == .short or case == .weak) {
        const st = x.state(&s).?;
        @memset(st.conf[0..st.n], 1);
        if (case == .weak) {
            train(&st.prepass, 8, 8);
            const slot = try x.policy.depth.state(st.slot);
            for (0..4) |_| slot.rounds.push(.{ .tokens = 8, .ms = 54 });
        }
        try t.expect(prop.req.index.ends.contains(.{ 6, 7, 8 }));
        try t.expect(!waitFor(x, &s, &.{ 8, 9, 10, 11, 12, 13, 14, 15 }));
    }
    if (case == .overlap) {
        const st = x.state(&s).?;
        st.conf[0] = 1;
        @memset(st.conf[1..st.n], 0);
        prop.req.acc[0] = 100;
        prop.req.tri[0] = 100;
        try t.expect(!prop.req.index.ends.contains(.{ 1, 1, 1 }));
        try t.expect(waitFor(x, &s, &.{ 1, 1 }));
    }
    if (case == .opening and enabled) {
        try t.expectEqual(0, d.passes);
        try t.expectEqual(7, x.state(&s).?.prepass.pending.?);
        try t.expectEqual(0, s.next.?.count);
    }

    var result: Result = .{};
    while (e.activeCount() != 0) {
        const prior = x.state(&s).?;
        const forced = s.force.items.len != 0;
        const paid = prior.pass_queued;
        const selected = prior.prepass.pending;
        const calls = d.passes;
        const arms = probe.arms;
        const begins = probe.begins;
        const before = x.policy.passes;
        try e.step();
        if (case == .preview_oom and s.rounds == 1) {
            // Retrying the preview through copyProposal must index every prefix exactly once.
            const ends = prop.req.index.ends.get(.{ 1, 2, 3 }).?;
            try t.expectEqualSlices(u32, &.{ 3, 27, 50 }, ends.items);
            try t.expectEqual(1, x.policy.passes.copies);
            try t.expectEqual(0, x.policy.passes.prepass_copies);
        }
        const stats = x.policy.passes;
        try t.expect(stats.queued >= stats.used);
        try t.expectEqual(d.passes, stats.queued);
        try t.expectEqual(0, stats.prepass_skips);
        if (selected) |k| {
            try t.expect(!paid and k > 0);
            try t.expectEqual(before.prepass_copies + 1, stats.prepass_copies);
            try t.expectEqual(before.copies + 1, stats.copies);
        }
        if ((case == .behind or case == .overlap) and s.rounds == 1 and enabled) {
            try t.expectEqual(0, probe.arms);
            try t.expectEqual(0, probe.begins);
            try t.expectEqual(1, d.passes);
            try t.expectEqual(7, x.state(&s).?.prepass.pending.?);
            if (case == .overlap) try t.expectEqual(0, stats.dropped());
        }
        if (case == .streak and s.rounds == 4) {
            try t.expectEqual(33, s.emitted().len);
            try t.expectEqual(4, stats.copies);
            try t.expectEqual(stats.copies, stats.prepass_copies);
            try t.expectEqual(0, stats.dropped());
        }
        if ((case == .short or case == .weak) and s.rounds == 1) {
            try t.expectEqual(1, probe.arms);
            try t.expectEqual(1, probe.begins);
        }
        if (case == .opening and s.rounds == 1 and enabled) {
            try t.expectEqual(2, s.emitted().len); // the first copy missed and only the anchor survived
            try t.expect(x.state(&s).?.prepass.pending.? > 0);
        }
        if (case == .hard and s.rounds >= 4 and s.rounds <= 8) {
            // Each neural pass was trimmed to its anchor. The next one still launches behind verify.
            try t.expectEqual(s.rounds, stats.zero_trim);
            try t.expectEqual(s.rounds + 1, s.emitted().len);
            const overlap: usize = @intFromBool(speculate);
            try t.expectEqual(arms + overlap, probe.arms);
            try t.expectEqual(begins + overlap, probe.begins);
            try t.expectEqual(calls + 1, d.passes);
        }
        const st = x.state(&s) orelse continue;
        // Include no-ask gaps (e.g. one token of room left), suppressed rounds and the first resumed pass.
        if (enabled) try checkTaps(d, st);
        if (s.force.items.len != 0) {
            // Gate-off may already have queued an unused speculative pass before learning about the close.
            try t.expect(st.n == 0 and st.prepass.pending == null);
            if (enabled) try t.expect(!st.pass_queued);
        }
        if (st.prepass.pending != null) {
            try t.expectEqual(calls, d.passes);
            try t.expectEqual(arms, probe.arms);
            try t.expectEqual(begins, probe.begins);
            try t.expectEqual(0, st.n);
            try t.expect(!st.pass_queued);
        }
        if ((selected != null or forced) and st.pass_queued) result.resumed += 1;
        if (forced) continue; // The forced close does not contribute a round to the price history.
        const slot = try x.policy.depth.state(st.slot);
        const ring = &slot.rounds;
        const last = ring.items[(ring.head + ring.len - 1) % ring.items.len];
        const expected = x.policy.depth.costs.windowMs(@intCast(slot.rows)) + x.policy.depth.fixedMs(st.base, paid);
        try t.expectApproxEqAbs(expected, last.ms, 1e-12);
    }
    try x.settle();
    // The deterministic bigram emits 7..11 before the budget replaces token six with the close.
    const prefix = hard ++ [_]u32{ 7, 8, 9, 10, 11, 40, 41, 42 };
    const given: []const u32 = if (case == .gap) &prefix else prompt;
    try t.expectEqualSlices(u32, given, s.context.items[0..given.len]);
    const want = try target.serial(1, given, count - (given.len - prompt.len), sampling, null);
    defer gpa.free(want);
    try t.expectEqualSlices(u32, want, s.context.items[given.len..]);
    try t.expect(target.widest <= 8);
    @memcpy(result.tokens[0..count], s.emitted());
    result.stats = x.policy.passes;
    result.arms = probe.arms;
    result.begins = probe.begins;
    return result;
}

test "prepass: copies before the opening and behind-verify launches preserve greedy and keyed token identity" {
    for ([_]Case{ .opening, .behind }) |case| {
        var other = sampled;
        other.seed = 44;
        var bonus: ?u32 = null;
        for ([_]?core.Sampling{ null, sampled, other }) |sampling| {
            const off = try run(case, sampling, false, true);
            const on = try run(case, sampling, true, true);
            try t.expectEqualSlices(u32, &off.tokens, &on.tokens);
            try t.expectEqual(0, off.stats.prepass_copies);
            try t.expect(on.stats.prepass_copies > 0 and on.stats.prepass_copies <= on.stats.copies);
            try t.expect(on.resumed > 0);
            if (sampling != null) {
                const id = on.tokens[9];
                if (bonus) |first| try t.expect(first != id);
                bonus = id;
            }
            if (case == .behind) try t.expect(off.arms > 0 and off.begins > 0);
        }
    }
}

test "prepass: an allocation failure partway through preview keeps the head and permits a clean lookup retry" {
    _ = try run(.preview_oom, null, true, true);
}

test "prepass: four consecutive full copy windows bypass all four passes" {
    const on = try run(.streak, null, true, true);
    try t.expect(on.stats.prepass_copies >= 4);
}

test "prepass: short suffix collisions preserve device arm and host speculation" {
    const on = try run(.short, null, true, true);
    try t.expect(on.arms > 0 and on.begins > 0);
}

test "prepass: weak reachable copy bands leave a productive neural chain overlapped" {
    const on = try run(.weak, null, true, true);
    try t.expect(on.arms > 0 and on.begins > 0);
}

test "prepass: the bonus completes a copy whose earlier end is inside the verify window" {
    const on = try run(.overlap, null, true, true);
    try t.expect(on.stats.prepass_copies > 0);
}

test "prepass: the oldest match in a crowded triple bucket cannot be lost to a scan limit" {
    var prompt: [10 + 256 * 4 + 8]u32 = undefined;
    @memcpy(prompt[0..10], &[_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 });
    for (0..256) |i| prompt[10 + 4 * i ..][0..4].* = .{ 44, 6, 7, 8 };
    prompt[prompt.len - 8 ..].* = .{ 46, 2, 3, 4, 5, 6, 7, 8 };
    const target = try twin.Twin.init(gpa, .{ .block = 8 }, 1);
    defer target.deinit();
    const d = try twin.Drafter.init(gpa, target, 1);
    defer d.deinit();
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    const x = try ln.Lanes.init(gpa, target.target(), d.pass(), .{ .verify = &verify, .draft = 6 }, .{ .slots = 1, .shape = d.shape });
    defer x.deinit();
    x.policy.gate = .{ .max_copy = 7, .copy_cap = 7 };
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .min_match = 8 }, &x.policy.depth.costs, true);
    var prop = try lookup.Proposer.init(&pl, gpa, &prompt, &.{});
    defer prop.deinit();
    var s = try core.Stream.init(gpa, .{ .id = "crowded", .prompt = &prompt, .max_new = 40, .proposer = prop.proposer() });
    defer s.deinit(gpa);
    _ = try prop.prepare(&prompt, null, 7);
    const ends = prop.req.index.ends.get(.{ 6, 7, 8 }).?.items;
    try t.expectEqual(257, ends.len);
    try t.expectEqual(8, ends[0]);
    var st: ln.St = .{ .slot = 0, .start = prompt.len - 1, .pass_queued = true };
    try x.streams.put(gpa, &s, &st);
    defer _ = x.streams.remove(&s);
    try t.expect(waitFor(x, &s, &.{8}));
}

test "prepass: preview evicts exactly one old round without changing the realized rate" {
    var verify = [_]f64{ 20, 24, 27, 31, 34, 38, 41, 44 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 6 }, 8, .{});
    defer d.deinit();
    const slot = try d.state(0);
    slot.rounds.push(.{ .tokens = 1, .ms = 150 });
    for (1..depth.rate_window) |_| slot.rounds.push(.{ .tokens = 2, .ms = 30 });
    const before = slot.rounds;
    const next: depth.Round = .{ .tokens = 8, .ms = 50 };
    const rate = d.rateAfter(0, next);
    try t.expectEqualDeep(before, slot.rounds);
    slot.rounds.push(next);
    try t.expectEqual(d.price(0, 0, true).rate, rate);
}

test "prepass: one-token streaks retain neural overlap and post-pass zero trims" {
    for ([_]?core.Sampling{ null, sampled }) |sampling| {
        const off = try run(.hard, sampling, false, true);
        const on = try run(.hard, sampling, true, true);
        const late = try run(.hard, sampling, true, false);
        try t.expectEqualSlices(u32, &off.tokens, &on.tokens);
        try t.expectEqualSlices(u32, &late.tokens, &on.tokens);
        try t.expectEqual(0, on.stats.prepass_skips);
        try t.expect(on.stats.zero_trim >= 8);
        try t.expectEqual(off.stats.zero_trim, on.stats.zero_trim);
        try t.expectEqual(on.stats.zero_trim, late.stats.zero_trim);
        try t.expect(on.arms > 0 and on.begins > 0);
        try t.expectEqual(0, late.arms);
        try t.expectEqual(0, late.begins);
    }
}

test "prepass: a forced thinking close keeps all committed taps through the gap and resumed pass" {
    const off = try run(.gap, null, false, true);
    const on = try run(.gap, null, true, true);
    try t.expectEqualSlices(u32, &off.tokens, &on.tokens);
    try t.expectEqual(0, on.stats.prepass_copies);
    try t.expectEqual(1, on.resumed);
}

test "prepass: shared servers keep the existing schedule and both streams retain their own taps" {
    const target = try twin.Twin.init(gpa, .{ .block = 8, .window = 8 }, 3);
    defer target.deinit();
    const d = try twin.Drafter.init(gpa, target, 3);
    defer d.deinit();
    d.check_ring = true;
    var verify = [_]f64{ 20, 120, 220, 320, 420, 520, 620, 720 };
    const x = try ln.Lanes.init(gpa, target.target(), d.passAsync(), .{ .verify = &verify, .draft = 6 }, .{
        .slots = 2,
        .shape = d.shape,
        .spec = .{ .on = true, .nucleus = true },
    });
    defer x.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cfg = try core.Config.init(gpa, try x.model(arena.allocator(), 64), 8, 7);
    defer cfg.deinit(gpa);
    x.policy.depth.forward_rows = 8;
    var clock: core.fake.FixedClock = .{};
    var e = core.Engine.init(gpa, &cfg, x.backend(), clock.clock());
    defer e.deinit();
    x.attach(&e);
    x.policy.gate = prepass.Gate.init(x, &cfg);
    try t.expect(x.policy.gate == null);
    var a = try core.Stream.init(gpa, .{ .id = "a", .prompt = &hard, .max_new = 24 });
    defer a.deinit(gpa);
    var b = try core.Stream.init(gpa, .{ .id = "b", .prompt = &behind, .max_new = 17, .sampling = sampled });
    defer b.deinit(gpa);
    try e.addStream(&a);
    try e.addStream(&b);
    while (e.activeCount() != 0) try e.step();
    for ([_]*core.Stream{ &a, &b }) |s| {
        const expected = try target.serial(2, s.prompt(), s.max_new, s.sampling, null);
        defer gpa.free(expected);
        try t.expectEqualSlices(u32, expected, s.emitted());
    }
    try t.expect(x.policy.passes.queued >= x.policy.passes.used);
    try t.expectEqual(0, x.policy.passes.prepass_skips);
    try t.expectEqual(0, x.policy.passes.prepass_copies);
}
