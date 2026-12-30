//! A target slot's device state, prompt tail, ids and taps; re-exported by target.zig.
const std = @import("std");
const mtl = @import("metal");
const kv = @import("kv.zig");
const prompt = @import("prompt.zig");
const vrows = @import("vision_rows.zig");
const prep = @import("vision_prep.zig");
const dspine2_ctx = @import("dspine2_ctx.zig");
const Config = @import("dsv41").config.Config;
const iface = @import("dsv41").iface;

/// The shortest system part kept on its own for later conversations.
pub const min_shared: usize = 256;

/// `ids` with each image position replaced by its virtual id (the prompt cache's and the Engram hash's view of it).
pub fn withVids(a: std.mem.Allocator, ids: []const u32, images: []const vrows.Image) ![]u32 {
    const out = try a.dupe(u32, ids);
    errdefer a.free(out);
    for (images) |im| {
        if (@as(u64, im.at) + im.tokens > ids.len) return error.BadImageSpan;
        for (0..im.tokens) |p| out[im.at + p] = prep.vid(im.hash, @intCast(p));
    }
    return out;
}

/// Extra kept states (0: none): before the first user turn, and before a thinking prompt's closing <think>.
pub fn keepPoints(c: *const Config, cache_on: bool, opt_prompt: prompt.Opts, ids: []const u32, at: u32) [2]u32 {
    const n = ids.len;
    var out: [2]u32 = .{ 0, 0 };
    if (!cache_on) return out;
    if (std.mem.indexOfScalar(u32, ids, c.user)) |u| {
        const floor = if (opt_prompt.isReplay()) @max(min_shared, prompt.keptOf(c, opt_prompt)) else min_shared;
        if (u >= floor and u > at) out[0] = @intCast(u);
    }
    if (!opt_prompt.isReplay() and n >= 2 and ids[n - 1] == c.think_open and ids[n - 2] == c.assistant and n - 1 > @max(at, out[0])) out[1] = @intCast(n - 1);
    return out;
}

/// The taps ring's rows: the drafter's context window.
pub fn ringRows(c: *const Config) u32 {
    return c.window;
}

/// Values in a taps row: every target layer's hidden.
pub fn tapWidth(c: *const Config) usize {
    return c.dspark_targets.len * c.hidden;
}

/// A slot: its device state, prompt tail, ids (rows run, the last window's included until its keep) and taps.
pub const Slot = struct {
    kv: kv.Slot,
    tail: prompt.Tail,
    hist: std.ArrayList(u32) = .empty,
    /// the last window: its first position and rows; `open` until its keep
    base: u64 = 0,
    rows: u32 = 0,
    open: bool = false,
    /// the taps of the last `ring rows` committed positions, position p at row p % ring rows
    ring: []u16,
    /// the taps `taps` names after a prompt: its last rows in order
    ptaps: mtl.Buffer,
    ptaps_rows: u32 = 0,
    after_prompt: bool = false,
    /// the most positions any request wrote here since the slot was last cleared
    high: u64 = 0,
    live: bool = false,
    prompt_rows_mode: bool = false,
    /// every launch since the request began completed (a release keeps only a whole state)
    whole: bool = false,
    /// the images `setImages` named for the next prompt (their pixels borrowed until it is prefilled)
    images: []vrows.Image = &.{},
    /// the ViT rows of this prompt's images, read by the encoder's prompt passes until the prompt ends
    image_rows: ?vrows.Rows = null,
    /// the rows the last prompt took from kept state
    resumed: u32 = 0,
    /// a prompt begun in pieces (prompt_steps.zig) and not yet finished: its rows from `tail.end` are still to run
    filling: bool = false,
    /// a begun prompt's choice logits when a kept state held the whole prompt (its entry may go before `finish`)
    hit: std.ArrayList(f32) = .empty,
    hit_on: bool = false,
    /// when the begun prompt began (its wall time on the profile line)
    began: u64 = 0,
    /// the target's launches when the begun prompt's last piece ran (Stats.most_between: other slots' rounds between)
    mark: u64 = 0,
    /// optional DSpine2 target capture buffers (L40 hidden + L32/L36 sparse indices; null when DSpine2 is off)
    dspine2_cap: ?dspine2_ctx.Capture = null,

    pub fn deinit(s: *Slot, a: std.mem.Allocator) void {
        if (s.dspine2_cap) |*cap| cap.deinit();
        s.kv.deinit();
        s.tail.deinit();
        s.ptaps.deinit();
        a.free(s.ring);
        s.hist.deinit(a);
        s.hit.deinit(a);
        a.free(s.images);
        if (s.image_rows) |*r| r.deinit();
    }

    pub fn appendBuffers(s: *const Slot, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (s.kv.regions) |r| {
            try out.append(a, r.window);
            if (r.owned) inline for (.{ "pool", "keys" }) |f| if (@field(r, f)) |b| try out.append(a, b);
            inline for (.{ "carry", "inputs" }) |f| if (@field(r, f)) |b| try out.append(a, b);
        }
        if (s.kv.taps) |b| try out.append(a, b);
        if (s.dspine2_cap) |*cap| try cap.appendBuffers(a, out);
        try out.appendSlice(a, &.{ s.tail.x, s.tail.pre, s.ptaps });
    }

    pub fn ringPut(s: *Slot, c: *const Config, pos: u64, row: []const u16) void {
        const w = tapWidth(c);
        if (w == 0) return;
        const at: usize = @intCast(pos % ringRows(c));
        @memcpy(s.ring[at * w ..][0..w], row);
    }

    /// The taps of the prompt's last rows (the ring's, up to `ring rows`) in order, for `taps` after a prefill.
    pub fn fillPromptTaps(s: *Slot, c: *const Config, n: u32) void {
        const w = tapWidth(c);
        s.after_prompt = true;
        s.ptaps_rows = if (w == 0) 0 else @min(n, ringRows(c));
        const out = s.ptaps.slice(u16, @as(usize, s.ptaps_rows) * w);
        for (0..s.ptaps_rows) |i| {
            const pos = n - s.ptaps_rows + i;
            @memcpy(out[i * w ..][0..w], s.ring[(pos % ringRows(c)) * w ..][0..w]);
        }
        if (s.dspine2_cap) |*cap| cap.fillOrdered(n - s.ptaps_rows, s.ptaps_rows);
    }

    /// The ring takes the first `m` rows of the slot's last window (its kept rows); rows not kept never land in it.
    pub fn commitTaps(s: *Slot, c: *const Config, m: u32) void {
        const tb = s.kv.taps orelse return;
        const w = tapWidth(c);
        for (0..m) |r| s.ringPut(c, s.base + r, tb.slice(u16, @as(usize, s.rows) * w)[r * w ..][0..w]);
        if (s.dspine2_cap) |*cap| cap.recordRows(s.base, m);
    }

    /// Committed rows' taps [start, start + rows) from the ring, in order, in the prompt-taps buffer.
    pub fn historyTaps(s: *Slot, c: *const Config, start: u64, rows: u32) ?iface.Taps {
        const w = tapWidth(c);
        const end: u64 = if (s.open) s.base else s.hist.items.len;
        if (w == 0 or s.after_prompt or rows == 0 or start + rows > end or start + ringRows(c) < end) return null;
        const out = s.ptaps.slice(u16, @as(usize, rows) * w);
        for (0..rows) |i| @memcpy(out[i * w ..][0..w], s.ring[((start + i) % ringRows(c)) * w ..][0..w]);
        if (s.dspine2_cap) |*cap| cap.fillOrdered(start, rows);
        return .{ .address = @intFromPtr(s.ptaps.contents()), .rows = rows, .stride = @intCast(w) };
    }
};
