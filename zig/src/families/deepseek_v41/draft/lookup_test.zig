//! lookup.zig replays fixtures/lookup-golden.json round for round, then the same rounds through lookup.Proposer.
const std = @import("std");
const Value = std.json.Value;
const costs_mod = @import("costs.zig");
const lookup = @import("lookup.zig");

const gpa = std.testing.allocator;
const golden = @embedFile("fixtures/lookup-golden.json");

fn ints(a: std.mem.Allocator, v: Value) ![]u32 {
    const out = try a.alloc(u32, v.array.items.len);
    for (v.array.items, out) |x, *o| o.* = @intCast(x.integer);
    return out;
}

fn num(v: Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => unreachable,
    };
}

const Scenario = struct { costs: costs_mod.Costs, set: lookup.Settings, eos: []u32, prompt: []u32, rounds: []const Value };

fn scenario(a: std.mem.Allocator, s: Value) !Scenario {
    const o = s.object;
    const vs = o.get("costs").?.object.get("verify").?.array.items;
    const verify = try a.alloc(f64, vs.len);
    for (vs, verify) |x, *y| y.* = num(x);
    return .{
        .costs = .{ .verify = verify, .draft = num(o.get("costs").?.object.get("draft").?) },
        .set = .{ .plan = true, .min_match = o.get("min_match").?.integer, .max_rows = o.get("max_rows").?.integer },
        .eos = try ints(a, o.get("eos").?),
        .prompt = try ints(a, o.get("prompt").?),
        .rounds = o.get("rounds").?.array.items,
    };
}

fn kindOf(k: []const u8) lookup.Kind {
    return if (std.mem.eql(u8, k, "l")) .lookup else if (std.mem.eql(u8, k, "d")) .dspark else .serial;
}

test "the lookup plan replays Python's Planner round for round" {
    var parsed = try std.json.parseFromSlice(Value, gpa, golden, .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var rounds: usize = 0;
    var lookups: usize = 0;
    for (parsed.value.object.get("scenarios").?.array.items) |sv| {
        const sc = try scenario(a, sv);
        const pl = lookup.Planner.init(sc.set, &sc.costs, true);
        var r = try pl.start(gpa, sc.prompt);
        defer r.deinit();
        for (sc.rounds) |rv| {
            const o = rv.object;
            const want = try ints(a, o.get("drafts").?);
            const got = try pl.window(&r, o.get("left").?.integer, true, sc.eos);
            try std.testing.expectEqual(kindOf(o.get("kind").?.string), r.kind);
            try std.testing.expectEqualSlices(u32, want, got);
            try pl.observe(&r, @intCast(o.get("rows").?.integer), @intCast(o.get("kept").?.integer), try ints(a, o.get("emitted").?));
            rounds += 1;
            lookups += @intFromBool(r.kind == .lookup);
        }
    }
    try std.testing.expect(rounds > 3000 and lookups > 400);
}

test "the lanes proposer gives the Planner's drafts from the stream's context" {
    var parsed = try std.json.parseFromSlice(Value, gpa, golden, .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    for (parsed.value.object.get("scenarios").?.array.items) |sv| {
        const sc = try scenario(a, sv);
        const pl = lookup.Planner.init(sc.set, &sc.costs, true);
        var x = try lookup.Proposer.init(&pl, gpa, sc.prompt, sc.eos);
        defer x.deinit();
        const p = x.proposer();
        var context: std.ArrayList(u32) = .empty;
        defer context.deinit(gpa);
        try context.appendSlice(gpa, sc.prompt);
        for (sc.rounds) |rv| {
            const o = rv.object;
            const want = try ints(a, o.get("drafts").?);
            const room = o.get("left").?.integer - 1;
            const got = try p.propose(context.items, room);
            try std.testing.expectEqualSlices(u32, want, got);
            // a second ask in the same round reads the decision back (no second count of a skipped band)
            try std.testing.expectEqualSlices(u32, want, try p.propose(context.items, room));
            p.round(@intCast(o.get("rows").?.integer), @intCast(o.get("kept").?.integer));
            try context.appendSlice(gpa, try ints(a, o.get("emitted").?));
        }
    }
}

test "copy drafter: continuation-ranked band matching prefers full continuation in the same band and avoids tail wrap" {
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    const span = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    const cont = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107 };
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    // Earlier occurrence: 9-token match (band 1: 8..15) followed by 8 continuation tokens.
    try prompt.appendSlice(gpa, &span);
    try prompt.appendSlice(gpa, &cont);
    // Near-tail occurrence: 10-token match in band 1 (8..15) with only 1 continuation token (999) before the tail.
    try prompt.append(gpa, 9);
    try prompt.appendSlice(gpa, &span);
    try prompt.append(gpa, 999);
    try prompt.append(gpa, 9);
    try prompt.appendSlice(gpa, &span);

    // Baseline lookup (`copy_drafter = false`) picks the 10-token near-tail match and wraps into self-repetition.
    const pl_base = lookup.Planner.init(.{ .plan = true }, &c, true);
    var r_base = try pl_base.start(gpa, prompt.items);
    defer r_base.deinit();
    const ds_base = try pl_base.window(&r_base, 100, true, &.{});
    try std.testing.expect(ds_base.len > 0 and ds_base[0] == 999);

    // With `copy_drafter = true`, `matchRanked` stays in band 1 and picks the earlier 9-token match with all 8 drafts.
    const pl_copy = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &c, true);
    var r_copy = try pl_copy.start(gpa, prompt.items);
    defer r_copy.deinit();
    const ds_copy = try pl_copy.window(&r_copy, 100, true, &.{});
    try std.testing.expectEqual(lookup.Kind.lookup, r_copy.kind);
    try std.testing.expectEqual(@as(usize, 8), ds_copy.len);
    try std.testing.expectEqualSlices(u32, &cont, ds_copy);
}

test "copy drafter: matchRanked counts only non-image continuation tokens below vbase" {
    var idx = lookup.SuffixIndex.init(gpa, 3);
    defer idx.deinit();
    const span = [_]u32{ 7, 8, 9, 10, 11, 12, 13, 14 };
    try idx.extend(&.{0});
    try idx.extend(&span);
    try idx.extend(&.{ 31, 32, 33, 34, 35 });
    try idx.extend(&.{1});
    try idx.extend(&span);
    try idx.extend(&.{ lookup.vbase, 41, 42, 43, 44 });
    try idx.extend(&.{2});
    try idx.extend(&span);

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    const len = try idx.proposeRanked(4, 4, &out);
    try std.testing.expectEqual(@as(i64, 8), len);
    try std.testing.expectEqualSlices(u32, &.{ 31, 32, 33, 34 }, out.items);
}

test "copy drafter: adaptive doubling grows offer width 8 -> 15 on full acceptance and resets on partial rejection" {
    // DeepSeek-V4.1 TP=2 GB10 calibration curve (`calib-1bb.json` from `fixtures/calib-golden.json`).
    var verify = [_]f64{ 22.317, 26.801, 31.500, 36.072, 40.663, 45.000, 47.801, 51.334, 57.002, 59.882, 60.790, 62.123, 68.000, 70.001, 70.500, 72.250 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 3.614 };
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &c, true);
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    for (0..32) |i| try prompt.append(gpa, @intCast(10 + i));
    for (0..20) |i| try prompt.append(gpa, @intCast(200 + i));
    for (0..32) |i| try prompt.append(gpa, @intCast(10 + i));

    var r = try pl.start(gpa, prompt.items);
    defer r.deinit();
    // Even after a 3-keep DSpark round (`altYield = 3.0`), initial offer proposes all 8 drafts (`initial_offer = 8`).
    r.kind = .dspark;
    try pl.observe(&r, 6, 3, &.{});
    const d1 = try pl.window(&r, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 8), d1.len);
    for (d1, 0..) |tok, i| try std.testing.expectEqual(@as(u32, @intCast(200 + i)), tok);

    // Full acceptance of all 8 drafts (`rows = 9, kept = 8`) doubles the offer cap to 15 (`max_rows - 1`).
    try pl.observe(&r, 9, 8, &.{ 200, 201, 202, 203, 204, 205, 206, 207, 10 });
    try std.testing.expect(r.doubled);
    try r.index.extend(&.{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41 });
    const d2 = try pl.window(&r, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 15), d2.len);

    // Partial acceptance (`kept = 3 < drafts = 15`) resets `doubled` to false.
    try pl.observe(&r, 16, 3, &.{ 200, 201, 202, 999 });
    try std.testing.expect(!r.doubled);
}

test "copy drafter: geometric copy_yield and altYield gate short cold matches and high-yield DSpark rounds" {
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &c, true);
    const cont = [_]u32{ 30, 31, 32, 33, 34, 35, 36, 37 };

    // A short 5-token match in band 0 (q = 0.45, geometric yield ~0.82 < 1.0) is gated off on cold start.
    const short_span = [_]u32{ 10, 11, 12, 13, 14 };
    var short_prompt: std.ArrayList(u32) = .empty;
    defer short_prompt.deinit(gpa);
    try short_prompt.appendSlice(gpa, &short_span);
    try short_prompt.appendSlice(gpa, &cont);
    try short_prompt.appendSlice(gpa, &short_span);
    var r_short = try pl.start(gpa, short_prompt.items);
    defer r_short.deinit();
    const short_ds = try pl.window(&r_short, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 0), short_ds.len);
    try std.testing.expectEqual(lookup.Kind.dspark, r_short.kind);

    // A 12-token match in band 1 (q = 0.70, span q_eff = 0.925, yield ~5.76) opens with all 8 drafts.
    const span = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    try prompt.appendSlice(gpa, &span);
    try prompt.appendSlice(gpa, &cont);
    try prompt.appendSlice(gpa, &span);

    var r = try pl.start(gpa, prompt.items);
    defer r.deinit();
    const open = try pl.window(&r, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 8), open.len);
    try std.testing.expectEqual(lookup.Kind.lookup, r.kind);

    // A single 0-keep miss in band 1 drops q to 1.4/3.0 = 0.467 (< 0.70, yield ~0.86 < 1.0), gating the next round.
    r.doubled = true;
    try pl.observe(&r, open.len + 1, 0, &span);
    try std.testing.expect(!r.doubled);
    const after_miss = try pl.window(&r, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 0), after_miss.len);
    try std.testing.expectEqual(lookup.Kind.dspark, r.kind);

    // After the 1-skip cooldown (`copy_probe_every = 2`), the next band-1 match re-probes with all 8 drafts.
    try pl.observe(&r, 4, 2, &span);
    const reprobe = try pl.window(&r, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 8), reprobe.len);
    try std.testing.expectEqual(lookup.Kind.lookup, r.kind);

    // Against a normal 3-keep DSpark round (`altYield = 3.0`), cold band 1 (`yield ~5.76`) still fires.
    var r_mid = try pl.start(gpa, prompt.items);
    defer r_mid.deinit();
    r_mid.kind = .dspark;
    try pl.observe(&r_mid, 6, 3, &span);
    const mid_open = try pl.window(&r_mid, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 8), mid_open.len);
    try std.testing.expectEqual(lookup.Kind.lookup, r_mid.kind);

    // An ultra-high-yield DSpark round (`kept = 6` -> `altYield = 6.0 > 5.76`) gates cold band 1 and resets `doubled`.
    var r2 = try pl.start(gpa, prompt.items);
    defer r2.deinit();
    r2.kind = .dspark;
    try pl.observe(&r2, 7, 6, &span);
    r2.doubled = true;
    const gated = try pl.window(&r2, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 0), gated.len);
    try std.testing.expectEqual(lookup.Kind.dspark, r2.kind);
    try std.testing.expect(!r2.doubled);
}

test "copy drafter: lookup.Proposer through Lanes and Twin matches Twin.serial token for token" {
    const twin_mod = @import("twin.zig");
    const lanes_mod = @import("lanes.zig");
    const core_lanes = @import("lanes");
    const dims: twin_mod.Dims = .{ .bigram = 12.0, .head = 0.0 };
    const t = try twin_mod.Twin.init(gpa, dims, 3);
    defer t.deinit();
    const d = try twin_mod.Drafter.init(gpa, t, 3);
    defer d.deinit();
    var c = try costs_mod.defaults(gpa, 64);
    defer c.deinit(gpa);
    for (c.verify, 0..) |*v, i| v.* = 20.0 + 0.01 * @as(f64, @floatFromInt(i));
    c.draft = 5.6;
    const x = try lanes_mod.Lanes.init(gpa, t.target(), d.pass(), c, .{ .shape = d.shape, .slots = 2, .depth = .{ .joint = 2, .host_ms = 4, .ctx_ms_per_k = 0.095 } });
    defer x.deinit();

    const base_prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for ([_]enum { normal, suppressed, strong }{ .normal, .suppressed, .normal, .strong }) |mode| for ([_]?core_lanes.Sampling{ null, .{ .temperature = 0.85, .top_p = 0.9, .top_k = 4, .seed = 42 } }) |sampling| {
        const strong = mode == .strong;
        if (strong) @memset(x.policy.depth.cal.kept, 100);
        x.autoskip = if (mode == .suppressed) 2 else 0;
        const before = x.policy.passes;
        const serial_run = try t.serial(2, &base_prompt, 24, sampling, null);
        defer gpa.free(serial_run);

        var prompt: std.ArrayList(u32) = .empty;
        defer prompt.deinit(gpa);
        try prompt.appendSlice(gpa, &base_prompt);
        try prompt.appendSlice(gpa, serial_run[0..12]);
        try prompt.appendSlice(gpa, &base_prompt);

        const want = try t.serial(2, prompt.items, 20, sampling, null);
        defer gpa.free(want);

        // A two-draft copy beats a single neural draft but loses to the full high-confidence chain.
        const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true, .max_rows = if (strong) 3 else 8 }, &x.policy.depth.costs, true);
        var prop = try lookup.Proposer.init(&pl, gpa, prompt.items, &.{});
        defer prop.deinit();
        if (strong) {
            // A slow earlier history would make an unscheduled copy probe cap the next head at one.
            prop.req.alt = @splat(.{ 1, 30 });
            prop.req.alt_len = lookup.alt_window;
        }

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var cfg = try core_lanes.Config.init(gpa, try x.model(arena.allocator(), 8), 8, 7);
        defer cfg.deinit(gpa);
        var clock: core_lanes.fake.FixedClock = .{};
        var e = core_lanes.Engine.init(gpa, &cfg, x.backend(), clock.clock());
        defer e.deinit();
        x.attach(&e);
        var s = try core_lanes.Stream.init(gpa, .{ .id = "s0", .prompt = prompt.items, .max_new = 20, .sampling = sampling, .drafts = true, .proposer = prop.proposer() });
        defer s.deinit(gpa);
        try e.addStream(&s);
        var priced_copy = false;
        while (e.activeCount() > 0) {
            const copies = x.policy.passes.copies;
            try e.step();
            if (strong and s.rounds == 1) {
                try std.testing.expect(x.state(&s).?.n >= 2);
                try std.testing.expectEqual(1, prop.req.skipped[1]);
            }
            if (copies == x.policy.passes.copies) continue;
            const st = x.state(&s) orelse continue;
            const slot = try x.policy.depth.state(st.slot);
            const history = slot.rounds;
            const last = history.items[(history.head + history.len - 1) % history.items.len];
            const fixed = 4.0 + 0.095 * @as(f64, @floatFromInt(st.base)) / 1024;
            const pass = if (mode == .suppressed) 0 else c.draft;
            try std.testing.expectApproxEqAbs(c.windowMs(@intCast(slot.rows)) + fixed + pass, last.ms, 1e-12);
            priced_copy = true;
        }
        try std.testing.expectEqual(!strong, priced_copy);
        try std.testing.expectEqualSlices(u32, want, s.emitted());
        var copy_trials: f64 = 0.0;
        var copy_acc: f64 = 0.0;
        for (prop.req.tri, prop.req.acc) |tr, ac| {
            copy_trials += tr;
            copy_acc += ac;
        }
        const after = x.policy.passes;
        try std.testing.expect(t.widest <= 8);
        try std.testing.expectEqual(d.passes, after.queued);
        if (strong) {
            try std.testing.expectEqual(before.copies, after.copies);
            try std.testing.expect(after.used > before.used);
            try std.testing.expectEqual(0, copy_trials);
            continue;
        }
        if (mode == .suppressed) {
            try std.testing.expectEqual(before.queued, after.queued);
            try std.testing.expectEqual(before.used, after.used);
        } else {
            try std.testing.expect(after.queued > before.queued);
            try std.testing.expect(after.dropped() > before.dropped());
        }
        try std.testing.expect(after.copies > before.copies);
        try std.testing.expect(copy_trials > 0.0 and copy_acc > 0.0);
    };
}

test "priced copies compete with the current neural chain or bare anchor at one realized rate" {
    const depth = @import("depth.zig");
    var verify = [_]f64{ 10, 14, 18, 22, 26, 30, 34, 38 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 5 }, 7, .{ .joint = 2, .host_ms = 3, .ctx_ms_per_k = 2 });
    defer d.deinit();
    (try d.state(0)).rounds.push(.{ .tokens = 2, .ms = 40 });
    var offer: lookup.Offer = .{ .model = &d, .slot = 0, .pos = 1024, .queued = true, .sampled = false, .n = 2 };
    offer.conf[0..2].* = .{ 0.9, 0.8 };
    // A positive copy surplus loses to a better neural chain, including when a probe is due.
    const head = offer.choose(&.{ 0.8, 0.8 }, 2, true);
    try std.testing.expectEqual(0, head.k);
    try std.testing.expectApproxEqAbs(2.62 - 0.05 * (18 + 5 + 5), head.surplus, 1e-12);
    try std.testing.expectEqual(0, offer.choose(&.{ 0.9, 0.8 }, 2, true).k);
    offer.conf[0] = 0.1;
    const paid = offer.choose(&.{ 0.8, 0.8 }, 2, true);
    try std.testing.expectEqual(2, paid.k);
    try std.testing.expectApproxEqAbs(2.44 - 0.05 * (18 + 5 + 5), paid.surplus, 1e-12);
    offer.n = 0;
    offer.queued = false;
    const free = offer.choose(&.{ 0.8, 0.8 }, 2, true);
    try std.testing.expectEqual(2, free.k);
    try std.testing.expectApproxEqAbs(0.05 * 5, free.surplus - paid.surplus, 1e-12);
    try std.testing.expectEqual(0, offer.choose(&.{0.1}, 1, true).k);
}

fn expectSharedFloor(settings: @import("depth.zig").Settings, floor: usize) !void {
    const depth = @import("depth.zig");
    var verify = [_]f64{ 10, 16, 22, 28, 34, 40, 46, 52 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 4 }, 7, settings);
    defer d.deinit();
    (try d.state(0)).rounds.push(.{ .tokens = 2, .ms = 40 });
    const asks = [_]depth.Depth.Ask{
        .{ .slot = 0, .conf = &.{0.1}, .most = 1, .first = 3 },
        .{ .slot = 1, .conf = &.{0.1}, .most = 1, .first = 4 },
    };
    var ks: [2]usize = undefined;
    try d.chooseJoint(&asks, 0, 0, false, &ks);
    try std.testing.expectEqual([2]usize{ floor, floor }, ks);

    // At 0.05 tokens/ms the anchor scores 0.30, the copy 0.20 and the neural draft 0.10.
    var offer: lookup.Offer = .{ .model = &d, .slot = 0, .pos = 0, .queued = true, .sampled = false, .n = 1 };
    offer.conf[0] = asks[0].conf[0];
    const choice = offer.choose(&.{0.2}, 1, false);
    try std.testing.expectEqual(floor, choice.k);
    const expected: f64 = if (floor == 0) 0.30 else 0.20;
    try std.testing.expectApproxEqAbs(expected, choice.surplus, 1e-12);
    try std.testing.expectEqual(1, offer.choose(&.{0.7}, 1, false).k);
}

test "shared lookup: joint 2 keeps the bare anchor over a weaker copy when skipping is allowed" {
    try expectSharedFloor(.{ .joint = 2, .skip = true }, 0);
    try expectSharedFloor(.{ .joint = 2, .skip = false }, 1);
}

test "shared lookup: ForeSpark permits the bare anchor while ordinary joint 1 requires a draft" {
    try expectSharedFloor(.{ .joint = 1, .forespark = true, .skip = true }, 0);
    try expectSharedFloor(.{ .joint = 1, .forespark = true, .skip = false }, 1);
    try expectSharedFloor(.{ .joint = 1, .skip = true }, 1);
}

test "scheduled lookup uses the offered head even on a probe, then forgets it when suppressed" {
    const depth = @import("depth.zig");
    const core = @import("lanes");
    var verify = [_]f64{ 10, 11, 12, 13, 14, 15, 16, 17 };
    var d = try depth.Depth.init(gpa, .{ .verify = &verify, .draft = 5 }, 7, .{ .joint = 2, .host_ms = 3, .ctx_ms_per_k = 2 });
    defer d.deinit();
    const pl = lookup.Planner.init(.{ .plan = true, .copy_drafter = true }, &d.costs, true);
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8 };
    var prop = try lookup.Proposer.init(&pl, gpa, &prompt, &.{});
    defer prop.deinit();
    const pr = prop.proposer();
    var s = try core.Stream.init(gpa, .{ .id = "probe", .prompt = &prompt, .max_new = 8, .proposer = pr });
    defer s.deinit(gpa);
    prop.req.skipped[1] = 1;
    lookup.Proposer.schedule(&s, &d, 0, 1024, true, &.{ 0.99, 0.99 });
    try std.testing.expectEqual(0, (try pr.propose(&prompt, 2)).len);
    try std.testing.expectEqual(0, (try pr.propose(&prompt, 2)).len);
    try std.testing.expectEqual(2, prop.req.skipped[1]);
    pr.round(3, 2);
    try std.testing.expectEqual(22, prop.req.alt[0][1]);
    try std.testing.expect(prop.req.offer == null);
    lookup.Proposer.schedule(&s, &d, 0, 2048, false, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 9, 10 }, try pr.propose(&prompt, 2));
    pr.round(3, 1);
    try std.testing.expectEqual(1, prop.req.acc[1]);
    lookup.Proposer.schedule(&s, &d, 0, 3072, false, &.{});
    pr.round(1, 0);
    try std.testing.expectEqual(19, prop.req.alt[1][1]);
}

test "lane pass counts distinguish a verified head, zero trim and real suppression with identical tokens" {
    const core = @import("lanes");
    const twin = @import("twin.zig");
    const target = try twin.Twin.init(gpa, .{}, 2);
    defer target.deinit();
    const drafter = try twin.Drafter.init(gpa, target, 2);
    defer drafter.deinit();
    const prompt = [_]u32{ 1, 4, 5, 3, 9, 11 };
    const want = try target.serial(1, &prompt, 18, null, null);
    defer gpa.free(want);
    for ([_]enum { head, trim, suppressed, grammar }{ .head, .trim, .suppressed, .grammar }) |mode| {
        var verify: [8]f64 = @splat(if (mode == .trim) 300 else 10);
        verify[0] = 10;
        const x = try @import("lanes.zig").Lanes.init(gpa, target.target(), drafter.pass(), .{ .verify = &verify, .draft = 2 }, .{ .shape = drafter.shape, .slots = 1, .spec = .{ .on = true } });
        defer x.deinit();
        const suppressed = mode == .suppressed or mode == .grammar;
        if (suppressed) x.autoskip = 2;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var cfg = try core.Config.init(gpa, try x.model(arena.allocator(), 8), 8, 7);
        defer cfg.deinit(gpa);
        var clock: core.fake.FixedClock = .{};
        var e = core.Engine.init(gpa, &cfg, x.backend(), clock.clock());
        defer e.deinit();
        x.attach(&e);
        const Steps = @import("lanes_grammar_test.zig").Steps;
        var g: Steps = .{ .length = 17, .r = 0 };
        var rules = g.rules();
        var vt = rules.vtable.*;
        vt.drafts = struct {
            fn spell(ptr: *anyopaque, out: []u32) !usize {
                const steps: *Steps = @ptrCast(@alignCast(ptr));
                const n = @min(out.len, steps.length -| steps.at);
                for (out[0..n], 0..) |*id, i| id.* = @intCast(2 - (steps.at + i + 2) % 3);
                return n;
            }
        }.spell;
        rules.vtable = &vt;
        var constraint: core.grammar.Constraint = .init(rules, Steps.words, null);
        var s = try core.Stream.init(gpa, .{ .id = "one", .prompt = &prompt, .max_new = 18, .drafts = true, .grammar = if (mode == .grammar) &constraint else null });
        defer s.deinit(gpa);
        const before = drafter.passes;
        try e.addStream(&s);
        var used: usize = 0;
        while (e.activeCount() > 0) {
            const prior = e.drafted;
            try e.step();
            if (mode == .head and e.drafted > prior) used += 1;
        }
        try x.settle();
        if (mode == .grammar) {
            try std.testing.expect(s.drafted > 0);
        } else try std.testing.expectEqualSlices(u32, want, s.emitted());
        const passes = x.policy.passes;
        try std.testing.expectEqual(drafter.passes - before, passes.queued);
        try std.testing.expectEqual(0, passes.copies);
        try std.testing.expectEqual(mode == .head, used > 0);
        try std.testing.expectEqual(used, passes.used);
        try std.testing.expectEqual(drafter.passes - before - used, passes.dropped());
        try std.testing.expectEqual(mode == .trim, passes.zero_trim > 0);
        try std.testing.expectEqual(suppressed, passes.queued == 0);
        if (mode == .trim) try std.testing.expect(passes.dropped() >= passes.zero_trim);

        // Suppressing the late ask cannot refund work already queued behind the preceding verify.
        var state: @import("lanes.zig").St = .{ .slot = 0, .spec_queued = true };
        x.policy.scheduled(&s, &state, false);
        try std.testing.expect(state.pass_queued and !state.spec_queued);
        x.policy.scheduled(&s, &state, false);
        try std.testing.expect(!state.pass_queued);
    }
}
