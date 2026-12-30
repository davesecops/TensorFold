//! The confidence head's correction per draft position, the siblings' per rank, and the acceptance report.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const decay = 0.97; // evidence at a position fades by this each round that reaches it
pub const prior = 2.0; // the factor's prior weight, in units of summed probability
pub const f_min = 0.2;
pub const f_max = 3.0;
pub const q_max = 0.995; // a calibrated chance never reaches 1

/// Learn match rates by position and winning share. Even identical Gumbel races can have a tiny winning share.
pub const Race = struct {
    const Counts = struct { matched: f64 = 0, reached: f64 = 0 };
    const bands = 4;
    counts: [@import("costs.zig").slot_rows][bands]Counts = @splat(@splat(.{})),

    pub fn validShare(p: f64) bool {
        return p > 0 and std.math.isFinite(p);
    }

    fn band(p: f64) usize {
        return @intFromFloat(@min(p * bands, bands - 1));
    }

    fn chance(r: *const Race, j: usize, p: f64) f64 {
        if (!validShare(p) or j >= r.counts.len) return 0;
        const c = r.counts[j][band(p)];
        // Two prior observations at the current share until this band has enough evidence.
        return @min((c.matched + prior * p) / (c.reached + prior), q_max);
    }

    pub fn observe(r: *Race, j: usize, p: f64, matched: bool) void {
        if (!validShare(p) or j >= r.counts.len) return;
        const c = &r.counts[j][band(p)];
        c.matched = decay * c.matched + @as(f64, @floatFromInt(@intFromBool(matched)));
        c.reached = decay * c.reached + 1;
    }
};

/// Per draft position: decayed kept drafts and summed confidences.
pub const Calibration = struct {
    kept: []f64,
    prob: []f64,
    race: ?Race = null,

    pub fn init(gpa: Allocator, positions: usize) !Calibration {
        const kept = try gpa.alloc(f64, positions);
        errdefer gpa.free(kept);
        const prob = try gpa.alloc(f64, positions);
        @memset(kept, 0.0);
        @memset(prob, 0.0);
        return .{ .kept = kept, .prob = prob };
    }

    pub fn deinit(c: *Calibration, gpa: Allocator) void {
        gpa.free(c.kept);
        gpa.free(c.prob);
    }

    pub fn factor(c: *const Calibration, j: usize) f64 {
        const at = @min(j, c.kept.len - 1);
        return @min(@max((c.kept[at] + prior) / (c.prob[at] + prior), f_min), f_max);
    }

    /// Draft j's chance to be kept given the ones before it were, from the head's confidence `p`.
    pub fn q(c: *const Calibration, j: usize, p: f64) f64 {
        if (c.race) |*r| return r.chance(j, p);
        return @min(@max(p, 0.0) * c.factor(j), q_max);
    }

    /// A verified window: its drafts' confidences, `keep` the rows committed (1 + drafts kept).
    pub fn record(c: *Calibration, probs: []const f64, keep: usize) void {
        for (probs[0..@min(probs.len, c.kept.len)], 0..) |p, j| {
            if (j >= keep) break;
            if (c.race) |*r| {
                r.observe(j, p, j + 1 < keep);
                continue;
            }
            c.kept[j] = c.kept[j] * decay + (if (j + 1 < keep) @as(f64, 1.0) else 0.0);
            c.prob[j] = c.prob[j] * decay + @max(p, 0.0);
        }
    }
};

/// Per sibling rank (2nd, 3rd... first token): decayed kept and summed draft probabilities.
pub const SibCal = struct {
    pub const s_prior = 2.0;
    pub const s_min = 0.05;
    pub const s_max = 4.0;
    pub const s_q_max = 0.95;
    kept: [3]f64 = @splat(0.0),
    prob: [3]f64 = @splat(0.0),

    pub fn factor(c: SibCal, j: usize) f64 {
        return @min(@max((c.kept[j] + s_prior) / (c.prob[j] + s_prior), s_min), s_max);
    }

    pub fn q(c: SibCal, j: usize, p: f64) f64 {
        return @min(@max(p, 0.0) * c.factor(j), s_q_max);
    }

    pub fn record(c: *SibCal, j: usize, p: f64, kept: bool) void {
        c.kept[j] = c.kept[j] * decay + @as(f64, @floatFromInt(@intFromBool(kept)));
        c.prob[j] = c.prob[j] * decay + @max(p, 0.0);
    }
};

/// Acceptance evidence for reports: per position the verified / kept drafts, first drafts kept by calibrated q bin.
pub const Stats = struct {
    pub const bins = 10;
    reached: [16]u64 = @splat(0),
    kept: [16]u64 = @splat(0),
    positions: usize,
    q1: [bins][2]u64 = @splat(.{ 0, 0 }),
    rounds: u64 = 0,
    zero: u64 = 0,
    joint: [4]u64 = @splat(0), // joint rounds, their rows, their drafts verified, zero-depth slots

    pub fn add(s: *Stats, q1: ?f64, verified: usize, keep: usize, first_kept: ?bool) void {
        for (0..@min(@min(verified, keep), s.positions)) |j| {
            s.reached[j] += 1;
            s.kept[j] += @intFromBool(j + 1 < keep);
        }
        if (q1) |q| if (first_kept) |k| {
            const b: usize = @min(@as(usize, @intFromFloat(q * bins)), bins - 1);
            s.q1[b][0] += 1;
            s.q1[b][1] += @intFromBool(k);
        };
    }
};

/// Dual calibrator separating greedy (T=0) and sampled (T>0) streams deterministically across TP ranks.
pub const SplitCal = struct {
    greedy: Calibration,
    sampled: Calibration,

    pub fn init(gpa: Allocator, positions: usize) !SplitCal {
        var greedy = try Calibration.init(gpa, positions);
        errdefer greedy.deinit(gpa);
        const sampled = try Calibration.init(gpa, positions);
        return .{ .greedy = greedy, .sampled = sampled };
    }

    pub fn deinit(c: *SplitCal, gpa: Allocator) void {
        c.greedy.deinit(gpa);
        c.sampled.deinit(gpa);
    }

    pub fn forRegime(c: *SplitCal, is_sampled: bool) *Calibration {
        return if (is_sampled) &c.sampled else &c.greedy;
    }

    pub fn forRegimeConst(c: *const SplitCal, is_sampled: bool) *const Calibration {
        return if (is_sampled) &c.sampled else &c.greedy;
    }

    pub fn factor(c: *const SplitCal, j: usize, is_sampled: bool) f64 {
        return c.forRegimeConst(is_sampled).factor(j);
    }

    pub fn q(c: *const SplitCal, j: usize, p: f64, is_sampled: bool) f64 {
        return c.forRegimeConst(is_sampled).q(j, p);
    }

    pub fn record(c: *SplitCal, probs: []const f64, keep: usize, is_sampled: bool) void {
        c.forRegime(is_sampled).record(probs, keep);
    }
};

test "the factor moves toward kept over summed confidence" {
    const gpa = std.testing.allocator;
    var c = try Calibration.init(gpa, 5);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(f64, 1.0), c.factor(0));
    for (0..50) |_| c.record(&.{ 0.5, 0.5 }, 3); // both drafts kept every time at confidence 0.5
    try std.testing.expect(c.factor(0) > 1.5 and c.factor(9) == c.factor(4));
    try std.testing.expectEqual(q_max, c.q(0, 0.9));
}

test "split calibration isolates greedy and sampled regimes" {
    const gpa = std.testing.allocator;
    var sc = try SplitCal.init(gpa, 5);
    defer sc.deinit(gpa);
    for (0..40) |_| {
        sc.record(&.{ 0.5, 0.5 }, 3, false); // greedy keeps every draft
        sc.record(&.{ 0.5, 0.5 }, 1, true); // sampled rejects the first draft
    }
    try std.testing.expect(sc.factor(0, false) > 1.5);
    try std.testing.expect(sc.factor(0, true) < 0.4);
    try std.testing.expect(sc.q(0, 0.5, false) > sc.q(0, 0.5, true));
}

test "dspine2 race isolates position, share band, first miss and padding across the full block" {
    const gpa = std.testing.allocator;
    var c = try Calibration.init(gpa, 16);
    defer c.deinit(gpa);
    c.race = .{};
    const shares: [16]f64 = @splat(0.125);
    c.record(&shares, 14);
    try std.testing.expect(c.q(12, 0.125) > 0.125);
    try std.testing.expect(c.q(13, 0.125) < 0.125);
    try std.testing.expectEqual(0.125, c.q(14, 0.125));
    try std.testing.expectEqual(0.75, c.q(12, 0.75));
    try std.testing.expectEqual(0.0, c.q(12, 0));
}

test "dspine2 race ignores infinite winning shares" {
    var r: Race = .{};
    r.observe(0, std.math.inf(f64), true);
    try std.testing.expectEqual(0.0, r.chance(0, std.math.inf(f64)));
    try std.testing.expectEqual(0.75, r.chance(0, 0.75));
}
