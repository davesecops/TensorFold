//! TF_DSV41_ACCEPT_LOG=<path>: one JSON line per draft-policy event (rank 0) for draft-depth studies; off when unset.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel

var fd: c_int = -2; // -2: not looked up yet, -1: off
var round: u64 = 0;
var buf: [16384]u8 = undefined;

fn on() bool {
    if (fd == -2) {
        fd = -1;
        if (@import("sys").environment.Process.get(.{}, "TF_DSV41_ACCEPT_LOG")) |p| {
            const f = std.c.open(p.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
            if (f >= 0) fd = f else if (!quiet) std.log.warn("TF_DSV41_ACCEPT_LOG: cannot open {s}", .{p});
        }
    }
    return fd >= 0;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn put(s: []const u8) void {
    var at: usize = 0;
    while (at < s.len) {
        const n = std.c.write(fd, s[at..].ptr, s.len - at);
        if (n <= 0) return;
        at += @intCast(n);
    }
}

pub const Ask = struct { slot: u32, start: u64, most: usize, k: usize, conf: []const f64, q: []const f64 };

pub fn choose(windows: usize, rows: u64, others: u64, asks: []const Ask) void {
    if (!on()) return;
    round += 1;
    var w = std.Io.Writer.fixed(&buf);
    w.print("{{\"ev\":\"choose\",\"r\":{d},\"t\":{d},\"windows\":{d},\"rows\":{d},\"others\":{d},\"asks\":[", .{ round, nowNs(), windows, rows, others }) catch return;
    for (asks, 0..) |a, i| {
        w.print("{s}{{\"slot\":{d},\"start\":{d},\"most\":{d},\"k\":{d},\"conf\":[", .{ if (i > 0) "," else "", a.slot, a.start, a.most, a.k }) catch return;
        for (a.conf, 0..) |v, j| w.print("{s}{d:.5}", .{ if (j > 0) "," else "", v }) catch return;
        w.writeAll("],\"q\":[") catch return;
        for (a.q, 0..) |v, j| w.print("{s}{d:.5}", .{ if (j > 0) "," else "", v }) catch return;
        w.writeAll("]}") catch return;
    }
    w.writeAll("]}\n") catch return;
    put(w.buffered());
}

pub fn commit(slot: u32, c: @import("lanes").trim.Commit, next_match: ?bool) void {
    if (!on()) return;
    var w = std.Io.Writer.fixed(&buf);
    w.print("{{\"ev\":\"commit\",\"r\":{d},\"t\":{d},\"slot\":{d},\"rows\":{d},\"keep\":{d},\"drafted\":{},\"finished\":{},\"generated\":{d},\"max_new\":{d}", .{ round, nowNs(), slot, c.rows, c.path.len, c.drafted, c.stream.finished, c.stream.emitted().len, c.stream.max_new }) catch return;
    if (next_match) |matched| w.print(",\"next_match\":{}", .{matched}) catch return;
    w.writeAll("}\n") catch return;
    put(w.buffered());
}

test "dspine2 race equal-length grammar replacement must not teach or log a bonus match" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const saved_round = round;
    defer round = saved_round;
    for ([_]bool{ false, true }) |replace| {
        const file = try tmp.dir.createFile(io, "accept.jsonl", .{ .read = true });
        defer file.close(io);
        const saved_fd = fd;
        fd = file.handle;
        defer fd = saved_fd;
        const reached = try @import("lanes_test.zig").grammarRace(replace);
        var data: [2048]u8 = undefined;
        const events = data[0..try file.readPositionalAll(io, &data, 0)];
        try std.testing.expect(std.mem.indexOf(u8, events, "\"ev\":\"commit\"") != null);
        try std.testing.expectEqual(@as(f64, if (replace) 0 else 1), reached[2]);
        try std.testing.expectEqual(!replace, std.mem.indexOf(u8, events, "\"next_match\"") != null);
        try std.testing.expectEqual(1.0, reached[0]);
        try std.testing.expectEqual(@as(f64, if (replace) 0 else 1), reached[1]);
    }
}
