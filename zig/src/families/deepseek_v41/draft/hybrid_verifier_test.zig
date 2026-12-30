//! Full-width held copy tails use the real target verifier and keep callbacks, including keyed sampled draws.
const std = @import("std");
const lanes = @import("lanes");
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const hs = @import("hybrid_spark.zig");
const calib = @import("calib.zig");
const t = std.testing;

test "Hybrid Spark verifier: wide sampled shared windows and rejected copy-tail keep" {
    for ([_]usize{ 9, 10, 11, 12, 13, 14, 15, 16, 32, 64 }) |width| {
        for ([_]?lanes.Sampling{ null, .{ .seed = 11, .temperature = 0.7, .top_p = 0.9 } }) |sampling| {
            for ([_]bool{ false, true }) |corrupt| try check(width, sampling, corrupt);
        }
    }
}

fn check(width: usize, sampling: ?lanes.Sampling, corrupt: bool) !void {
    const reject = if (width > 16) width - 6 else width - 2;
    const a = t.allocator;
    const target = try twin.Twin.init(a, .{}, 2);
    defer target.deinit();
    const drafter = try twin.Drafter.init(a, target, 2);
    defer drafter.deinit();
    var costs = try @import("costs.zig").defaults(a, 64);
    defer costs.deinit(a);
    const x = try ln.Lanes.init(a, target.target(), drafter.pass(), costs, .{ .shape = drafter.shape, .slots = 2, .depth = .{ .cap = width - 1, .hybrid = .{ .enabled = true, .max_rows = width, .contains = true } } });
    defer x.deinit();
    const b = x.backend();
    const prompts = [_][]const u32{ &.{ 3, 1, 4, 1, 5, 9 }, &.{ 2, 7, 1, 8, 2, 8 } };
    var ss: [2]lanes.Stream = undefined;
    var windows: [2]lanes.backend.Window = undefined;
    var results: [2]lanes.backend.Verified = undefined;
    var sampled: [2][64]u32 = undefined;
    var drafts: [2][63]u32 = undefined;
    var positions: [2][64]u64 = undefined;
    var wants: [2][]u32 = undefined;
    for (&ss, prompts, 0..) |*s, prompt, j| {
        s.* = try lanes.Stream.init(a, .{ .id = "hybrid", .prompt = prompt, .max_new = 80, .sampling = sampling });
        try b.prefill(s);
        const reference = try twin.Twin.init(a, .{}, 1);
        defer reference.deinit();
        wants[j] = try reference.serial(0, prompt, @intCast(width + 1), sampling, null);
        const st = x.state(s).?;
        // An exact held MTP prefix and context-copy tail; the independent target still verifies every row.
        @memcpy(st.held[0 .. width - 1], wants[j][1..width]);
        st.n = @intCast(width - 1);
        st.mtp_n = 5;
        st.hybrid.last_from_ctx = true;
        if (corrupt) st.held[reject] = (st.held[reject] + 1) % target.dims.vocab;
        for (positions[j][0..width], 0..) |*p, i| p.* = prompt.len + 1 + i;
        windows[j] = .{ .stream = s, .pending = wants[j][0], .held = st.n, .tokens = &.{}, .parents = null, .positions = positions[j][0..width], .drafted = true };
        results[j] = .{ .sampled = sampled[j][0..width], .drafts = drafts[j][0 .. width - 1] };
    }
    defer for (&ss, wants) |*s, want| {
        b.release(s);
        s.deinit(a);
        a.free(want);
    };
    try b.verify(&windows, &results);
    try t.expectEqual(2 * width, target.widest);
    var path: [64]u32 = undefined;
    for (&path, 0..) |*p, i| p.* = @intCast(i);
    var kept: [2][]const u32 = undefined;
    for (results, wants, 0..) |r, want, j| {
        var n: usize = 1;
        while (n < width and r.drafts[n - 1] == r.sampled[n - 1]) : (n += 1) {}
        try t.expectEqual(if (corrupt) reject + 1 else width, n);
        try t.expectEqualSlices(u32, want[1 .. n + 1], r.sampled[0..n]);
        kept[j] = path[0..n];
    }
    try b.keep(&windows, &kept);
    for (&ss, kept) |*s, path_| {
        const st = x.state(s).?;
        try t.expectEqual(s.prompt().len + path_.len, st.len);
        try t.expectEqual(@as(u32, 0), st.hybrid.last_len);
        try t.expect(st.hybrid.ctx_tried > 0 and st.hybrid.ctx_kept > 0);
        if (corrupt) try t.expect(st.hybrid.ctx_tried > st.hybrid.ctx_kept);
    }
}

test "Hybrid Spark graft: all available 32/64-row tail positions are appended without displacing MTP" {
    var c = try calib.Calibration.init(t.allocator, 5);
    defer c.deinit(t.allocator);
    for ([_]usize{ 32, 64 }) |width| {
        var ctx: [80]u32 = undefined;
        for (&ctx, 0..) |*v, i| v.* = @intCast(100 + i);
        var held: [hs.max_linear]u32 = @splat(0);
        var conf: [hs.max_linear]f64 = @splat(0.9);
        @memcpy(held[0..5], ctx[1..6]);
        var n: u32 = 5;
        var state: hs.State = .{};
        state.extend(.{ .enabled = true, .max_rows = width, .contains = true }, &ctx, ctx[0], &held, &conf, &n, @intCast(width - 1), &c);
        try t.expect(state.last_from_ctx);
        try t.expectEqual(width - 1, n);
        try t.expectEqualSlices(u32, ctx[1..width], held[0..n]);
    }
}

const PrefixPass = struct {
    prefix: usize,
    const iface = @import("iface.zig");

    fn propose(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) !void {
        const p: *PrefixPass = @ptrCast(@alignCast(ptr));
        for (asks, out) |ask, o| {
            try t.expectEqual(8, o.drafts.len);
            for (o.drafts, o.conf, 0..) |*tok, *q, j| {
                tok.* = if (j < p.prefix) (ask.anchor + @as(u32, @intCast(j)) + 1) % 24 else 30;
                q.* = if (j < p.prefix) 0.95 else 0.01;
            }
        }
    }
};

test "Hybrid Spark on DSpine2 credits only its own verified copies and preserves serial tokens" {
    const a = t.allocator;
    const smp: lanes.Sampling = .{ .seed = 42, .temperature = 1, .top_p = 0.9 };
    const target = try twin.Twin.init(a, .{ .block = 8, .head = 0, .bigram = 0 }, 1);
    defer target.deinit();
    var prompt: [34]u32 = undefined;
    for (&prompt, 0..) |*token, j| {
        token.* = @intCast(j % 24);
        target.bigram[token.* * target.dims.vocab + (token.* + 1) % 24] = 100;
    }
    const serial = try target.serial(0, &prompt, 48, smp, null);
    defer a.free(serial);
    const Case = struct { prefix: usize, trim: bool = false, lookup_width: ?u32 = null, lane_alloc: bool = false };
    for ([_]Case{
        .{ .prefix = 0 },                     .{ .prefix = 0, .trim = true },
        .{ .prefix = 2 },                     .{ .prefix = 2, .trim = true },
        .{ .prefix = 8 },                     .{ .prefix = 8, .trim = true },
        .{ .prefix = 2, .lookup_width = 8 },  .{ .prefix = 2, .lookup_width = 16 },
        .{ .prefix = 2, .lane_alloc = true }, .{ .prefix = 2, .lane_alloc = true, .lookup_width = 16 },
    }) |case| {
        const prefix = case.prefix;
        const trim = case.trim;
        const width = case.lookup_width orelse 16;
        var pass: PrefixPass = .{ .prefix = prefix };
        var nd: @import("drive.zig").NoDraft = .{};
        var vt = nd.pass().vtable.*;
        vt.propose = PrefixPass.propose;
        var verify: [16]f64 = @splat(20);
        if (trim and prefix == 0) verify[0] = 1; // the first copy costs too much to verify
        const x = try ln.Lanes.init(a, target.target(), .{ .ptr = &pass, .vtable = &vt }, .{ .verify = &verify, .draft = 1 }, .{
            .shape = .{ .block = 8 },
            .lane_alloc = case.lane_alloc,
            .slots = 1,
            .depth = .{ .cap = if (trim) @max(prefix, 1) else width - 1, .sampled_cal = true, .hybrid = .{ .enabled = width == 16, .max_rows = width, .contains = true, .copy_logistic = true } },
        });
        defer x.deinit();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var cfg = try lanes.Config.init(a, try x.model(arena.allocator(), 64), width, width - 1);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, x.backend(), clock.clock());
        defer e.deinit();
        x.attach(&e);
        var lookup = try lanes.SuffixLookup.init(a, .{ .min_match = 4 });
        defer lookup.deinit();
        var s = try lanes.Stream.init(a, .{ .id = "copy", .prompt = &prompt, .max_new = 48, .sampling = smp, .drafts = true, .proposer = if (case.lookup_width != null) lookup.proposer() else null });
        defer s.deinit(a);
        try e.addStream(&s);
        try e.step();
        const k = if (trim) prefix else width - 1;
        try t.expectEqual(k, e.drafted);
        try t.expectEqual(k, e.accepted);
        const standalone = case.lookup_width != null;
        if (standalone) try t.expectEqual(@as(i64, @intCast(k)), lookup.accepted_tokens);
        const credited: f64 = @floatFromInt(if (standalone) 0 else k - prefix);
        const hybrid = &x.state(&s).?.hybrid;
        try t.expectEqual(credited, hybrid.ctx_kept);
        try t.expectEqual(credited, hybrid.ctx_tried);
        while (e.activeCount() > 0) try e.step();
        try t.expectEqualSlices(u32, serial, s.emitted());
    }
}
