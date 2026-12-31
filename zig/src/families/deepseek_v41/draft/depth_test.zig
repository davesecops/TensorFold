//! Single-slot confidence calibration, pricing and commit feedback.
const std = @import("std");
const Depth = @import("depth.zig").Depth;

test "sampled_cal isolates T=0 and T>0 calibration while preserving single-bucket default" {
    const gpa = std.testing.allocator;
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 21.8 + 4.1 * @as(f64, @floatFromInt(r));
    var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 3.2, .slot = 0.65 }, 5, .{ .sampled_cal = true });
    defer d.deinit();
    const conf = [_]f64{ 0.55, 0.55, 0.55, 0.55, 0.55 };
    for (0..30) |_| {
        const kg = try d.chooseFor(0, &conf, 5, true, 1, false);
        try d.record(0, 1 + kg, 1 + kg, null); // greedy keeps all drafts
        const ks = try d.chooseFor(1, &conf, 5, true, 1, true);
        try d.record(1, 1 + ks, 1, null); // sampled rejects drafts
        if (ks == 0) d.bonus(1, 99);
    }
    try std.testing.expect(d.calForConst(false).factor(0) > 1.3);
    try std.testing.expect(d.calForConst(true).factor(0) < 0.6);
    var single = try Depth.init(gpa, .{ .verify = &verify, .draft = 3.2, .slot = 0.65 }, 5, .{});
    defer single.deinit();
    try std.testing.expect(single.sampled_cal == null);
    try std.testing.expectEqual(single.calForConst(false), single.calForConst(true));
}

test "exact_tree_rows rejects underpriced losing branches while preserving linear depth and winning splits" {
    const gpa = std.testing.allocator;
    var verify = [_]f64{ 17.6, 20.6, 23.8, 26.9, 30.0, 32.9, 35.8, 38.7, 41.6, 44.4, 47.1, 49.8, 52.5, 55.2, 57.8, 60.5 };
    var d = try Depth.init(gpa, .{ .verify = &verify, .draft = 2.7, .slot = 0.65 }, 5, .{ .exact_tree_rows = true });
    defer d.deinit();
    const st = try d.state(0);
    st.rounds.push(.{ .tokens = 2.6, .ms = 36.0 });
    const lose = try d.chooseTreeFor(0, &.{ 0.55, 0.60, 0.58, 0.56, 0.54 }, 5, &.{0.28}, true, 1, .{ .ms = 0.4, .rows = true }, 4, true);
    try std.testing.expectEqual(@as(usize, 0), lose.lens[0]);
    try std.testing.expect(lose.k >= 2);
    const win = try d.chooseTreeFor(0, &.{ 0.42, 0.85, 0.82, 0.80, 0.78 }, 5, &.{0.40}, true, 1, .{ .ms = 0.4, .rows = true }, 4, true);
    try std.testing.expect(win.lens[0] >= 2 and win.k >= 3);
}

test "single-slot joint=2 includes host_ms and ctx_ms_per_k in rate and record" {
    const gpa = std.testing.allocator;
    var verify: [16]f64 = undefined;
    for (&verify, 0..) |*v, r| v.* = 26.6 + 5.0 * @as(f64, @floatFromInt(r));
    var base = try Depth.init(gpa, .{ .verify = &verify, .draft = 5.2, .slot = 0.0 }, 7, .{ .joint = 1 });
    defer base.deinit();
    var tuned = try Depth.init(gpa, .{ .verify = &verify, .draft = 5.2, .slot = 0.0 }, 7, .{ .joint = 2, .host_ms = 3.0, .ctx_ms_per_k = 0.12 });
    defer tuned.deinit();
    const ask = [_]Depth.Ask{.{ .slot = 0, .conf = &.{ 0.8, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3 }, .most = 7, .first = 1, .position = 51200 }};
    var kb: [1]usize = undefined;
    var kt: [1]usize = undefined;
    try base.chooseJoint(&ask, 0, 0, true, &kb);
    try tuned.chooseJoint(&ask, 0, 0, true, &kt);
    try base.record(0, 1 + kb[0], 3, null);
    try tuned.record(0, 1 + kt[0], 3, null);
    try std.testing.expect(try tuned.rate(0) < try base.rate(0));
    try std.testing.expect(kt[0] >= kb[0]);
}

test "queued and suppressed rounds charge H at the current position and only scheduled passes pay F" {
    var verify = [_]f64{ 10, 14, 18, 22, 26, 30, 34, 38 };
    var d = try Depth.init(std.testing.allocator, .{ .verify = &verify, .draft = 5 }, 7, .{ .joint = 2, .host_ms = 3, .ctx_ms_per_k = 2 });
    defer d.deinit();
    const paid = d.price(0, 1024, true);
    const suppressed = d.price(0, 1024, false);
    try std.testing.expectEqual(10, paid.fixed);
    try std.testing.expectEqual(5, suppressed.fixed);
    try std.testing.expectEqual(2.0 / 24.0, paid.rate);
    try std.testing.expectEqual(1.0 / 15.0, suppressed.rate);
    const slot = try d.state(0);
    slot.pos = 1024;
    slot.pass_queued = true;
    try d.record(0, 3, 2, null); // copy after a paid pass
    try std.testing.expectEqual(2.0 / 28.0, try d.rate(0));
    try std.testing.expectEqual(0, d.stats.rounds);
    try std.testing.expectEqual(0, d.cal.prob[0]);
    slot.pos = 2048;
    try d.record(0, 1, 1, null); // no draft or pass, new history
    try std.testing.expectEqual(3.0 / 45.0, try d.rate(0));
    try std.testing.expectEqual(2.0 / 26.0, d.jointRate(1));
    try std.testing.expectEqual(0, try d.choose(0, &.{0.01}, 1, true, 9));
    try d.record(0, 1, 1, null); // trimmed to zero after a paid pass
    try std.testing.expectEqual(4.0 / 67.0, try d.rate(0));
    d.bonus(0, 9);
    try std.testing.expectEqual(1, d.stats.zero);
    try std.testing.expectEqual(1, d.cal.kept[0]);
    d.reset(0);
    try std.testing.expectEqual(paid, d.price(0, 1024, true));
}
