//! serve_lanes over the CPU twin: replies through LaneHost equal the twin's serial greedy, together and drafted or not.
const std = @import("std");
const api = @import("engine_api");
const twin = @import("draft/twin.zig");
const iface = @import("draft/iface.zig");
const calib_env = @import("draft/calib_env.zig");
const calib_lanes = @import("calib_lanes.zig");
const serve_lanes = @import("serve_lanes.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;

test {
    _ = @import("serve_steps_test.zig");
    _ = @import("lanes").logprob;
}

/// A reply's tokens and finish, written on LaneHost's thread and read on the test's.
const Box = struct {
    mutex: std.Io.Mutex = .init,
    out: std.ArrayList(u32) = .empty,
    done: bool = false,
    reason: ?api.Reason = null,
    drafted: u64 = 0,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(io);
        defer b.mutex.unlock(io);
        switch (e.*) {
            .tokens => |ts| b.out.appendSlice(gpa, ts) catch {},
            .finished => |fin| {
                b.done = true;
                b.reason = fin.reason;
                b.drafted = fin.stats.drafted;
            },
            else => {},
        }
    }

    fn wait(b: *Box) !void {
        for (0..60_000) |_| {
            b.mutex.lockUncancelable(io);
            const done = b.done;
            b.mutex.unlock(io);
            if (done) return;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }

    fn deinit(b: *Box) void {
        b.out.deinit(gpa);
    }
};

/// The twin as a serve_lanes.Model: its CPU target and DSpark pass; the cost table is the defaults, never measured.
const TwinModel = struct {
    t: *twin.Twin,
    d: *twin.Drafter,

    var calibrations: u32 = 0;

    fn open(slots: u32) !serve_lanes.Model {
        return openWith(slots, "default");
    }

    fn openWith(slots: u32, mode: []const u8) !serve_lanes.Model {
        return withDims(slots, mode, .{});
    }

    fn withDims(slots: u32, mode: []const u8, dims: twin.Dims) !serve_lanes.Model {
        const b = try gpa.create(TwinModel);
        errdefer gpa.destroy(b);
        b.t = try twin.Twin.init(gpa, dims, slots);
        errdefer b.t.deinit();
        b.d = try twin.Drafter.init(gpa, b.t, slots);
        return .{ .ptr = b, .name = "dsv41-twin", .slots = slots, .limit = 4096, .world = 1, .prefill_step = 16, .forward_rows = 16, .shape = b.d.shape, .target = target, .pass = pass, .calibrate = calibrate, .close = close, .calib = .{ .mode = mode } };
    }

    fn target(ctx: *anyopaque) iface.Target {
        const b: *TwinModel = @ptrCast(@alignCast(ctx));
        return b.t.target();
    }

    fn pass(ctx: *anyopaque) ?iface.Pass {
        const b: *TwinModel = @ptrCast(@alignCast(ctx));
        return b.d.pass();
    }

    fn calibrate(_: *anyopaque, _: std.mem.Allocator, _: std.Io, _: []const u8, _: calib_env.Knobs, _: calib_env.Shape) anyerror!calib_lanes.Boot {
        calibrations += 1;
        // a table a mode that measures would return: a 1-row window of 1 ms
        const verify = try gpa.alloc(f64, 64);
        for (verify, 0..) |*v, r| v.* = 1.0 + 0.1 * @as(f64, @floatFromInt(r));
        return .{ .costs = .{ .verify = verify, .draft = 0.2 }, .path = null };
    }

    // Make every extra verify row more expensive than a plain round, so the confidence trim chooses zero.
    fn costlyRows(_: *anyopaque, a: std.mem.Allocator, _: std.Io, _: []const u8, _: calib_env.Knobs, _: calib_env.Shape) anyerror!calib_lanes.Boot {
        const verify = try a.alloc(f64, 64);
        for (verify, 0..) |*v, i| v.* = 20 + 100 * @as(f64, @floatFromInt(i));
        return .{ .costs = .{ .verify = verify, .draft = 6 }, .path = null };
    }

    fn close(ctx: *anyopaque) void {
        const b: *TwinModel = @ptrCast(@alignCast(ctx));
        b.d.deinit();
        b.t.deinit();
        gpa.destroy(b);
    }
};

const max_new = 40;
const prompts = [_][]const u32{ &.{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 }, &.{ 2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9 } };

/// Each request on its own, then all together; every reply returned in `out` (gpa-owned).
fn serve(e: api.Engine, drafts: bool, together: bool, out: *[prompts.len][]u32, drafted: *u64) !void {
    var boxes: [prompts.len]Box = @splat(.{});
    defer for (&boxes) |*b| b.deinit();
    var reqs: [prompts.len]api.Request = undefined;
    for (&reqs, prompts) |*r, p| r.* = .{ .prompt = p, .max_tokens = max_new, .drafts = drafts };
    for (&reqs, &boxes, 0..) |*r, *b, i| {
        try e.submit(@intCast(i + 1 + @as(usize, if (together) 100 else 0) + @as(usize, if (drafts) 0 else 1000)), r, .{ .ctx = b, .event = Box.event });
        if (!together) try b.wait();
    }
    for (&boxes, out) |*b, *o| {
        try b.wait();
        try std.testing.expectEqual(api.Reason.length, b.reason.?);
        drafted.* += b.drafted;
        o.* = try b.out.toOwnedSlice(gpa);
    }
}

fn freeAll(xs: *[prompts.len][]u32) void {
    for (xs) |x| gpa.free(x);
}

test "serve lanes: prepass requires explicit b8 capability and preserves draft:false on a reused slot" {
    const t = std.testing;
    const raw = calib_env.env("TF_DSV41_PREPASS_GATE");
    const enabled = if (raw) |value| blk: {
        if (std.mem.eql(u8, value, "0")) break :blk false;
        if (std.mem.eql(u8, value, "1")) break :blk true;
        const m = try TwinModel.withDims(1, "default", .{ .block = 8 });
        defer m.close(m.ptr);
        return t.expectError(error.InvalidEnvironment, serve_lanes.Served.open(gpa, io, m, ".", null));
    } else true;
    for ([_]bool{ false, true }) |capable| {
        var m = try TwinModel.withDims(1, "default", .{ .block = 8 });
        m.forward_rows = 8;
        m.dspine2_b8 = capable;
        const s = try serve_lanes.Served.open(gpa, io, m, ".", null);
        defer serve_lanes.Served.close(s);
        try t.expectEqual(capable and enabled, s.x.policy.gate != null);
        const e = s.engine();
        var plain_drafted: u64 = 0;
        var drafted: u64 = 0;
        var plain: [prompts.len][]u32 = undefined;
        try serve(e, false, false, &plain, &plain_drafted);
        defer freeAll(&plain);
        var on: [prompts.len][]u32 = undefined;
        try serve(e, true, false, &on, &drafted);
        defer freeAll(&on);
        try t.expectEqual(0, plain_drafted);
        try t.expect(drafted > 0);
        for (plain, on) |a, b| try t.expectEqualSlices(u32, a, b);
    }

    // Through LaneHost, a run of single-row verifies still pays for fresh confidence after a forced gap.
    var m = try TwinModel.withDims(1, "measure", .{ .block = 8, .window = 8 });
    m.forward_rows = 8;
    m.dspine2_b8 = true;
    m.calibrate = TwinModel.costlyRows;
    const model: *TwinModel = @ptrCast(@alignCast(m.ptr));
    model.d.check_ring = true;
    var plain: Box = .{};
    defer plain.deinit();
    var drafted: Box = .{};
    defer drafted.deinit();
    const s = try serve_lanes.Served.open(gpa, io, m, ".", null);
    defer serve_lanes.Served.close(s);
    try t.expectEqual(enabled, s.x.policy.gate != null);
    const close = [_]u32{ 40, 41, 42 };
    for ([_]*Box{ &plain, &drafted }, 0..) |box, i| {
        const req: api.Request = .{ .prompt = prompts[0], .max_tokens = max_new, .drafts = i != 0, .think_budget = 2, .think_close = &close, .think_end = 41 };
        try s.engine().submit(@intCast(i + 1), &req, .{ .ctx = box, .event = Box.event });
        try box.wait();
        try t.expectEqual(api.Reason.length, box.reason.?);
        try t.expectEqual(max_new, box.out.items.len);
        try t.expectEqualSlices(u32, &close, box.out.items[1..4]);
    }
    s.host.halt("requests complete");
    try t.expectEqualSlices(u32, plain.out.items, drafted.out.items);
    try t.expect(s.x.policy.passes.zero_trim >= 4);
    try t.expectEqual(0, s.x.policy.passes.prepass_skips);
    s.x.policy.depth.set.cap = 0;
    try t.expect(@import("draft/prepass.zig").Gate.init(s.x, &s.cfg) == null);
}

test "serve lanes: replies through LaneHost over the twin, concurrent == solo == serial, drafted == draft:false" {
    const t = std.testing;
    // the reference: the twin's serial greedy decode of each prompt, no lanes
    var serial: [prompts.len][]u32 = undefined;
    {
        const ref = try twin.Twin.init(gpa, .{}, 1);
        defer ref.deinit();
        for (&serial, prompts) |*s, p| s.* = try ref.serial(0, p, max_new, null, null);
    }
    defer freeAll(&serial);
    const s = try serve_lanes.Served.open(gpa, io, try TwinModel.open(4), ".", null);
    defer serve_lanes.Served.close(s);
    const e = s.engine();
    var drafted: u64 = 0;
    var plain_drafted: u64 = 0;
    var solo: [prompts.len][]u32 = undefined;
    try serve(e, true, false, &solo, &drafted);
    defer freeAll(&solo);
    var together: [prompts.len][]u32 = undefined;
    try serve(e, true, true, &together, &drafted);
    defer freeAll(&together);
    var plain: [prompts.len][]u32 = undefined;
    try serve(e, false, true, &plain, &plain_drafted);
    defer freeAll(&plain);
    for (serial, solo, together, plain) |want, a, b, c| {
        try t.expectEqualSlices(u32, want, a);
        try t.expectEqualSlices(u32, want, b);
        try t.expectEqualSlices(u32, want, c);
    }
    try t.expect(drafted > 0); // the DSpark pass drafted: the drafted replies were not one token a round
    try t.expectEqual(@as(u64, 0), plain_drafted);
}

test "serve lanes: the default mode times nothing and prices by the defaults; measure times once and prices by the table" {
    const t = std.testing;
    var defaults = try @import("draft/costs.zig").defaults(gpa, 64);
    defer defaults.deinit(gpa);
    TwinModel.calibrations = 0;
    const plain = try serve_lanes.Served.open(gpa, io, try TwinModel.openWith(2, "default"), ".", null);
    defer serve_lanes.Served.close(plain);
    try t.expectEqual(@as(u32, 0), TwinModel.calibrations);
    try t.expectEqualSlices(f64, defaults.verify, plain.costs.verify);
    try t.expectEqualSlices(f64, defaults.verify, plain.x.policy.depth.costs.verify);
    const timed = try serve_lanes.Served.open(gpa, io, try TwinModel.openWith(2, "measure"), ".", null);
    defer serve_lanes.Served.close(timed);
    try t.expectEqual(@as(u32, 1), TwinModel.calibrations);
    try t.expectEqual(@as(f64, 0.2), timed.costs.draft);
    try t.expectEqual(@as(f64, 1.0), timed.costs.verify[0]);
    try t.expectEqual(@as(f64, 1.0), timed.x.policy.depth.costs.verify[0]);
}

test "the logprobs capability follows scored_prompt, as serve_lanes publishes it" {
    const lanes = @import("lanes");
    const Fixture = struct {
        fn scored(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64, _: u8, _: *lanes.logprob.Row, _: bool) anyerror!u32 {
            return 0;
        }
        fn promptRows(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64, _: u8, _: *std.ArrayList(lanes.logprob.Row), _: ?*lanes.logprob.Row, _: u8) anyerror!u32 {
            return 0;
        }
        fn prefill(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
            return 0;
        }
        fn window(_: *anyopaque, _: []const iface.Segment, _: [][]u32) anyerror!void {}
        fn keep(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
        fn taps(_: *anyopaque, _: u32) iface.Taps {
            return .{ .address = 0, .rows = 0, .stride = 0 };
        }
        fn release(_: *anyopaque, _: u32) void {}
    };
    const base: iface.Target.VTable = .{
        .prefill = Fixture.prefill,
        .window = Fixture.window,
        .keep = Fixture.keep,
        .taps = Fixture.taps,
        .release = Fixture.release,
    };
    var ptr: u8 = 0;
    const without: iface.Target = .{ .ptr = &ptr, .vtable = &base };
    var scored_table = base;
    scored_table.scored_prompt = Fixture.scored;
    const with: iface.Target = .{ .ptr = &ptr, .vtable = &scored_table };
    // serve_lanes.zig:182 publishes exactly this expression
    try std.testing.expectEqual(false, without.vtable.scored_prompt != null);
    try std.testing.expectEqual(true, with.vtable.scored_prompt != null);
    // serve_lanes.zig publishes prompt_logprobs from prompt_rows without touching lane_host.zig
    var prompt_table = base;
    prompt_table.prompt_rows = Fixture.promptRows;
    const with_rows: iface.Target = .{ .ptr = &ptr, .vtable = &prompt_table };
    try std.testing.expectEqual(false, without.vtable.prompt_rows != null);
    try std.testing.expectEqual(true, with_rows.vtable.prompt_rows != null);
    var rows: std.ArrayList(lanes.logprob.Row) = .empty;
    defer rows.deinit(std.testing.allocator);
    _ = try with_rows.promptRows(0, &.{ 1, 2 }, null, 0, 20, &rows, null, 0);
    try std.testing.expectError(error.LogprobsUnsupported, without.promptRows(0, &.{1}, null, 0, 20, &rows, null, 0));
    // and a prompt_logprobs ask reaches the scored path rather than failing unsupported
    var row: lanes.logprob.Row = undefined;
    _ = try with.scoredPrompt(0, &.{ 1, 2 }, null, 0, 20, &row, false);
    try std.testing.expectError(error.LogprobsUnsupported, without.scoredPrompt(0, &.{1}, null, 0, 20, &row, false));
}

test "serve lanes: Info.prompt_cache follows Model.prompt_cache" {
    const t = std.testing;
    var cached_model = try TwinModel.open(2);
    cached_model.prompt_cache = true;
    const cached = try serve_lanes.Served.open(gpa, io, cached_model, ".", null);
    defer serve_lanes.Served.close(cached);
    try t.expect(cached.engine().info().prompt_cache);

    var uncached_model = try TwinModel.open(2);
    uncached_model.prompt_cache = false;
    const uncached = try serve_lanes.Served.open(gpa, io, uncached_model, ".", null);
    defer serve_lanes.Served.close(uncached);
    try t.expect(!uncached.engine().info().prompt_cache);
}
