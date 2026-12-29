//! Pure-CPU unit tests for behind-verify DSpine2 chaining (fitsTables, Undo save/restore, and state transitions).
const std = @import("std");
const host = @import("dsv41");
const early = @import("early_dspine2.zig");

const iface = host.iface;

test "early_dspine2: fitsTables bounds and Undo save/restore exact bit-identity" {
    const t = std.testing;
    try t.expect(early.fitsTables(0, 8, 8, 16));
    try t.expect(!early.fitsTables(1, 8, 8, 16));
    try t.expect(!early.fitsTables(std.math.maxInt(u64) - 2, 8, 8, 4096));

    const a = t.allocator;
    var u = try early.Undo.init(a, 2, 4, 6, 4, 8);
    defer u.deinit();

    var r0: [2 * 8 * 4]u16 = @splat(0);
    var r1: [2 * 8 * 4]u16 = @splat(0);
    for (&r0, 0..) |*v, i| v.* = @intCast(100 + i);
    for (&r1, 0..) |*v, i| v.* = @intCast(500 + i);
    var ph = [_]u16{ 11, 22, 33, 44, 55, 66 };
    var sp = [_]i32{ 7, 9, -1, 13 };

    const orig_r0 = r0;
    const orig_r1 = r1;
    const orig_ph = ph;
    const orig_sp = sp;

    const c_rings = [_][]const u16{ &r0, &r1 };
    u.saveSlices(&c_rings, &ph, &sp, 1, 6, 4);

    @memset(r0[8 * 4 ..], 0xDEAD);
    @memset(r1[8 * 4 ..], 0xBEEF);
    @memset(&ph, 0xCAFE);
    @memset(&sp, -99);

    const m_rings = [_][]u16{ &r0, &r1 };
    u.restoreSlices(&m_rings, &ph, &sp, 1, 6, 4);

    for ([_]usize{ 6, 7, 0, 1 }) |wr| {
        const off = (8 + wr) * 4;
        try t.expectEqualSlices(u16, orig_r0[off..][0..4], r0[off..][0..4]);
        try t.expectEqualSlices(u16, orig_r1[off..][0..4], r1[off..][0..4]);
    }
    try t.expectEqualSlices(u16, orig_r0[0 .. 8 * 4], r0[0 .. 8 * 4]);
    try t.expectEqualSlices(u16, orig_r1[0 .. 8 * 4], r1[0 .. 8 * 4]);
    try t.expectEqualSlices(u16, &orig_ph, &ph);
    try t.expectEqualSlices(i32, &orig_sp, &sp);
}

test "early_dspine2: state-machine collect/drain/prefix/params transitions and negative controls" {
    const t = std.testing;
    try t.expect(early.isZeroBasedPrefix(&.{0}, 8));
    try t.expect(early.isZeroBasedPrefix(&.{ 0, 1, 2, 3 }, 8));
    try t.expect(!early.isZeroBasedPrefix(&.{}, 8));
    try t.expect(!early.isZeroBasedPrefix(&.{ 0, 1, 2, 3, 4 }, 4));
    try t.expect(!early.isZeroBasedPrefix(&.{ 1, 2 }, 8));
    try t.expect(!early.isZeroBasedPrefix(&.{ 0, 2 }, 8));

    const greedy_ask: iface.Ask = .{
        .slot = 0,
        .start = 104,
        .anchor = 777,
        .params = .{ .sampled = false, .temperature = 0.0, .seed = 999, .pos0 = 0 },
    };
    try t.expectEqual(early.CollectDecision.use_chain, early.decideCollect(3, 777, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(early.CollectDecision.keep_commit_repropose, early.decideCollect(3, 778, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(early.CollectDecision.rollback_reingest_repropose, early.decideCollect(2, 777, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(early.CollectDecision.rollback_reingest_repropose, early.decideCollect(5, 777, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(early.CollectDecision.rollback_reingest_repropose, early.decideCollect(0, 777, 2, false, 123, 0.0, greedy_ask));

    const samp_ask: iface.Ask = .{
        .slot = 0,
        .start = 200,
        .anchor = 42,
        .params = .{ .sampled = true, .temperature = 0.7, .seed = 0xCAFE, .pos0 = 201 },
    };
    try t.expectEqual(early.CollectDecision.use_chain, early.decideCollect(0, 42, 1, true, 0xCAFE, 0.7, samp_ask));
    try t.expectEqual(early.CollectDecision.keep_commit_repropose, early.decideCollect(0, 42, 1, false, 0xCAFE, 0.7, samp_ask));
    try t.expectEqual(early.CollectDecision.keep_commit_repropose, early.decideCollect(0, 42, 1, true, 0xBEEF, 0.7, samp_ask));
    try t.expectEqual(early.CollectDecision.keep_commit_repropose, early.decideCollect(0, 42, 1, true, 0xCAFE, 0.8, samp_ask));
    var bad_pos0 = samp_ask;
    bad_pos0.params.pos0 = 200;
    try t.expectEqual(early.CollectDecision.keep_commit_repropose, early.decideCollect(0, 42, 1, true, 0xCAFE, 0.7, bad_pos0));

    try t.expectEqual(early.DrainDecision.restore_undo, early.decideDrain(3, null));
    try t.expectEqual(early.DrainDecision.keep_commit, early.decideDrain(3, 4));
    try t.expectEqual(early.DrainDecision.rollback_reingest, early.decideDrain(2, 4));
    try t.expectEqual(early.DrainDecision.rollback_reingest, early.decideDrain(4, 2));
}
