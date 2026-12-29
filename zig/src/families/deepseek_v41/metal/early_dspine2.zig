//! Behind-the-verify speculative chaining for DeepSeek-V4.1 `DSpine2-b8` on Metal.
//! Queues GPU verify picks + dynamic `aux_hidden_fusion` + `union_l32_l36_dyn` + `swa_commit_dyn`
//! + full 3-stage `DSpine2-b8` draft pass directly behind Target verify CB4 on the same Metal queue,
//! eliminating the CPU-GPU seam stall (`seam: ~10.7 ms -> ~4.3 ms`) while preserving 0-ULP target parity
//! and exact undo rollback on any mismatch or drain.

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pipelines = @import("pipelines.zig");
const picks_ = @import("early_picks.zig");
const dspine2 = @import("dspine2.zig");
const dp = @import("dspine2_pipelines.zig");
const round_prof = @import("round_prof.zig");

const iface = host.iface;
const R = pipelines.max_rows;

/// Whether a verify window plus its speculative next DSpine2 block stays inside `positions` RoPE rows.
pub fn fitsTables(start: u64, win_len: usize, block: u32, positions: usize) bool {
    const tail: u64 = std.math.add(u64, win_len, block) catch return false;
    return tail <= positions and start <= @as(u64, positions) - tail;
}

/// Pure-CPU state-machine decision for `Early.collect`.
pub const CollectDecision = enum {
    /// Speculative picks, bonus token, and sampling parameters all matched: land run & reuse drafts.
    use_chain,
    /// Accepted length `acc + 1 == m` matched (committed SWA/prev_h/sparse are exact), but bonus token
    /// or sampling parameters differed: land run and re-run `proposeOne` without re-ingesting.
    keep_commit_repropose,
    /// Accepted length differed (`acc + 1 != m`): restore undo snapshot, re-ingest `m` rows, and re-run `proposeOne`.
    rollback_reingest_repropose,
};

/// Pure-CPU state-machine decision for `Early.drain`.
pub const DrainDecision = enum {
    /// `covers` was never called for this chain: restore full undo snapshot.
    restore_undo,
    /// `covers` deferred `m` rows and `acc + 1 == m`: keep committed GPU state and land run.
    keep_commit,
    /// `covers` deferred `m` rows and `acc + 1 != m`: restore undo snapshot and re-ingest `m` rows.
    rollback_reingest,
};

pub fn isZeroBasedPrefix(rows: []const u32, max_rows: u32) bool {
    if (rows.len == 0 or rows.len > max_rows) return false;
    for (rows, 0..) |r, i| if (r != i) return false;
    return true;
}

pub fn paramsMatch(
    staged_sampled: bool,
    staged_seed: u64,
    staged_temp: f32,
    ask: iface.Ask,
) bool {
    const ask_temp: f32 = @floatCast(@max(ask.params.temperature, 0.0));
    return ask.params.sampled == staged_sampled and
        (!ask.params.sampled or (ask.params.seed == staged_seed and @abs(ask_temp - staged_temp) <= 1e-6 and ask.params.pos0 == ask.start + 1));
}

pub fn decideCollect(
    got_acc: u32,
    got_bonus: u32,
    deferred_m: u32,
    staged_sampled: bool,
    staged_seed: u64,
    staged_temp: f32,
    ask: iface.Ask,
) CollectDecision {
    if (got_acc + 1 != deferred_m) return .rollback_reingest_repropose;
    if (got_bonus == ask.anchor and paramsMatch(staged_sampled, staged_seed, staged_temp, ask)) {
        return .use_chain;
    }
    return .keep_commit_repropose;
}

pub fn decideDrain(got_acc: u32, deferred: ?u32) DrainDecision {
    const m = deferred orelse return .restore_undo;
    return if (got_acc + 1 == m) .keep_commit else .rollback_reingest;
}

pub const Stats = struct {
    queued: u64 = 0,
    keyed: u64 = 0,
    used: u64 = 0,
    dropped: u64 = 0,
    restored: u64 = 0,
};

const Arm = struct { slot: u32, start: u64, rows: u32 };

/// CPU undo snapshot of the tiny DSpine2 per-slot state touched by a single-slot chain:
///   - `n` rows of `own_swa_rings[0..num_stages-1]` at `start .. start + n` (<= 3 * 16 * 512 * 2 = 48 KiB)
///   - `anchor_prev_hidden[slot]` (10 KiB)
///   - `anchor_sparse_slots[slot]` (3 KiB)
pub const Undo = struct {
    a: std.mem.Allocator,
    stages: u32,
    head_dim: u32,
    hidden: u32,
    sparse_topk: u32,
    window: u32,
    swa_rows: []u16, // [stages * R * head_dim]
    prev_h: []u16, // [hidden]
    sparse: []i32, // [sparse_topk]

    pub fn init(a: std.mem.Allocator, stages: u32, head_dim: u32, hidden: u32, sparse_topk: u32, window: u32) !Undo {
        const swa_rows = try a.alloc(u16, @as(usize, stages) * R * head_dim);
        errdefer a.free(swa_rows);
        const prev_h = try a.alloc(u16, hidden);
        errdefer a.free(prev_h);
        const sparse = try a.alloc(i32, sparse_topk);
        errdefer a.free(sparse);
        return .{
            .a = a,
            .stages = stages,
            .head_dim = head_dim,
            .hidden = hidden,
            .sparse_topk = sparse_topk,
            .window = window,
            .swa_rows = swa_rows,
            .prev_h = prev_h,
            .sparse = sparse,
        };
    }

    pub fn deinit(u: *Undo) void {
        u.a.free(u.sparse);
        u.a.free(u.prev_h);
        u.a.free(u.swa_rows);
    }

    /// Pure-slice snapshot of `n` rows starting at `start` (also unit-tested on CPU without Metal).
    pub fn saveSlices(
        u: *Undo,
        rings: []const []const u16,
        prev_h_slot: []const u16,
        sparse_slot: []const i32,
        slot: u32,
        start: u64,
        n: u32,
    ) void {
        const D: usize = u.head_dim;
        const W: usize = u.window;
        const base: usize = @as(usize, slot) * W;
        for (0..u.stages) |st| {
            for (0..n) |r| {
                const row_idx = base + @as(usize, @intCast((start + r) % W));
                const dst_off = (st * R + r) * D;
                @memcpy(u.swa_rows[dst_off..][0..D], rings[st][row_idx * D ..][0..D]);
            }
        }
        @memcpy(u.prev_h, prev_h_slot[0..u.hidden]);
        @memcpy(u.sparse, sparse_slot[0..u.sparse_topk]);
    }

    /// Restore `n` rows starting at `start` from the saved snapshot.
    pub fn restoreSlices(
        u: *const Undo,
        rings: []const []u16,
        prev_h_slot: []u16,
        sparse_slot: []i32,
        slot: u32,
        start: u64,
        n: u32,
    ) void {
        const D: usize = u.head_dim;
        const W: usize = u.window;
        const base: usize = @as(usize, slot) * W;
        for (0..u.stages) |st| {
            for (0..n) |r| {
                const row_idx = base + @as(usize, @intCast((start + r) % W));
                const src_off = (st * R + r) * D;
                @memcpy(rings[st][row_idx * D ..][0..D], u.swa_rows[src_off..][0..D]);
            }
        }
        @memcpy(prev_h_slot[0..u.hidden], u.prev_h);
        @memcpy(sparse_slot[0..u.sparse_topk], u.sparse);
    }
};

const Chain = struct {
    slot: u32,
    start: u64,
    rows: u32,
    taps: mtl.Buffer,
    staged_seed: u64,
    staged_temp: f32,
    staged_sampled: bool,
    deferred: ?u32 = null,
    ask: ?iface.Ask = null,
    begun: bool = false,
    cb: mtl.CommandBuffer = undefined,
    profile_start: u64 = 0,
};

pub const Early = struct {
    a: std.mem.Allocator,
    x: *dspine2.Pass,
    picks: picks_.Picks,
    /// Shared GPU staging: tokens [R] u32, picks [R] u32, result [2] u32, Row [R]
    state: mtl.Buffer,
    undo: Undo,
    armed: [R]Arm = undefined,
    n_armed: usize = 0,
    chain: ?Chain = null,
    draft_temp_scale: f64 = 1.0,
    stats: Stats = .{},
    skew_every: u32 = 0,

    const tokens_at = 0;
    const picks_at = 4 * R;
    const result_at = 8 * R;
    const rows_at = 16 * R;
    const state_bytes = rows_at + R * @sizeOf(picks_.Row);

    pub fn init(a: std.mem.Allocator, x: *dspine2.Pass) !*Early {
        const draft_temp_scale = try host.dspark.draftTempScale();
        var picks = try picks_.Picks.init(x.device);
        errdefer picks.deinit();
        const state = try x.device.buffer(state_bytes, mtl.ResourceOptions.shared);
        errdefer state.deinit();
        @memset(state.contents()[0..state_bytes], 0);
        const dc = &x.w.dc;
        var undo = try Undo.init(a, dc.num_stages, dc.head_dim, dc.hidden_size, dc.sparse_topk, dc.sliding_window);
        errdefer undo.deinit();
        if (x.resident) |set| {
            set.add(state);
            set.commit();
        }
        const e = try a.create(Early);
        e.* = .{
            .a = a,
            .x = x,
            .picks = picks,
            .state = state,
            .undo = undo,
            .draft_temp_scale = draft_temp_scale,
        };
        return e;
    }

    pub fn deinit(e: *Early) void {
        e.drain() catch {};
        e.undo.deinit();
        e.picks.deinit();
        e.state.deinit();
        e.a.destroy(e);
    }

    pub fn arm(e: *Early, slot: u32, start: u64, rows: u32, sampled: bool) void {
        _ = sampled;
        if (e.n_armed < R) {
            e.armed[e.n_armed] = .{ .slot = slot, .start = start, .rows = rows };
            e.n_armed += 1;
        }
    }

    /// Right after Target CB4: queue single-slot GPU picks + dynamic DSpine2 commit + full DSpine2 draft pass!
    pub fn queue(e: *Early, group: []const iface.Segment, logits: mtl.Buffer, logits_off: usize, taps: []const mtl.Buffer) void {
        const n_armed = e.n_armed;
        defer e.n_armed = 0;
        const x = e.x;
        const dc = &x.w.dc;
        if (group.len != 1 or n_armed != 1 or taps.len != 1 or e.chain != null) return;
        const g = group[0];
        const ar = e.armed[0];
        const n: u32 = @intCast(g.tokens.len);
        if (ar.slot != g.slot or ar.start != g.start or ar.rows != n) return;
        if (g.slot >= x.t.slots.len or g.slot >= x.cx.slots) return;
        if (n == 0 or n > R or g.draws.len != n or n > dc.sliding_window) return;
        if (!picks_.supported(g.sampling, x.c.vocab)) return;
        if (!fitsTables(g.start, n, dc.block_size, x.tables.positions)) return;

        const ts = &x.t.slots[g.slot];
        const cap = ts.dspine2_cap orelse return;
        const glob_region = &ts.kv.regions[dc.global_kv_layer];
        const glob_pool = glob_region.pool orelse return;
        const glob_pool_row0: u32 = @intCast(glob_region.pool_off / (@as(usize, dc.head_dim) * 2));

        // Save tiny CPU undo snapshot before GPU touches `own_swa_rings`, `anchor_prev_hidden`, `anchor_sparse_slots`
        e.saveUndo(g.slot, g.start, n);

        // Stage tokens & per-row pick specs
        const ids = e.state.slice(u32, R);
        const row_specs: []picks_.Row = @alignCast(std.mem.bytesAsSlice(picks_.Row, e.state.contents()[rows_at..][0 .. R * @sizeOf(picks_.Row)]));
        for (0..n) |r| {
            ids[r] = g.tokens[r];
            row_specs[r] = picks_.Row.of(g.sampling, g.draws[r]);
        }

        const p = host.dspark.Params.ofScaled(g.sampling, 0, e.draft_temp_scale);
        const staged_temp: f32 = @floatCast(@max(p.temperature, 0.0));
        const skew = e.skew_every > 0 and n > 1 and (e.stats.queued + 1) % e.skew_every == 0;
        const run = x.cx.runs[g.slot];

        const accept_args: dp.EarlyAcceptArgs = .{
            .start = g.start,
            .seed = p.seed,
            .win_first = run.first,
            .win_end = run.end,
            .n = n,
            .block_size = dc.block_size,
            .hidden = dc.hidden_size,
            .vocab = dc.vocab_size,
            .mask_token_id = dc.mask_token_id,
            .own_base = g.slot * dc.sliding_window,
            .own_window = dc.sliding_window,
            .glob_pool_row0 = glob_pool_row0,
            .sparse_topk = dc.sparse_topk,
            .temp = staged_temp,
            .sampled = @intFromBool(p.sampled),
            .skew = @intFromBool(skew),
        };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const started = if (x.prof) |pr| pr.clock() else 0;
        const cb = x.queue.commandBuffer();
        const ce = cb.compute(.concurrent);

        // Overlap `picks.encodeRows` concurrently with `aux_hidden_fusion` (no barrier between them!),
        // then overlap `union_l32_l36_dyn` + 3x Own-SWA commit concurrently with Entry Fusion!
        e.picks.encodeRows(
            ce,
            .{ .buf = logits, .off = logits_off },
            .{ .buf = e.state, .off = picks_at },
            .{ .buf = e.state, .off = rows_at },
            n,
            x.c.vocab,
        );

        const fused_src = x.cx.encodeCommitDynamicPrep(
            ce,
            x.p,
            &x.dsp,
            x.w,
            x.top.embed,
            g.slot,
            g.start,
            .{ .buf = taps[0], .off = 0 },
            .{ .buf = cap.l40, .off = 0 },
            .{ .buf = e.state, .off = tokens_at },
            .{ .buf = e.state, .off = picks_at },
            .{ .buf = e.state, .off = result_at },
            x.db.anc_pos,
            x.db.anc_ids,
            x.db.pos_rows,
            x.db.attn_ask,
            x.db.pick_ask,
            x.db.raw_embeds,
            x.db.prev_h,
            accept_args,
        ) catch {
            ce.end();
            return;
        };

        // Target CB4 just ran `syncKvFp4` on L20 (`global_kv_layer`); check pure host metadata (no GPU stall!)
        const glob_fp4: ?mtl.Buffer = if (x.p.attn.nvfp4 != null and glob_region.pool_off == 0) blk: {
            const fc = glob_region.fp4 orelse break :blk null;
            break :blk if (fc.last_end == g.start + n and fc.valid_rows > 0) fc.buf else null;
        } else null;

        x.encodeOneWithTail(ce, glob_pool, glob_fp4, .{
            .cx = &x.cx,
            .c = x.c,
            .target_kv = &ts.kv,
            .slot = g.slot,
            .n = n,
            .fused_src = fused_src,
            .sel_l32 = .{ .buf = cap.sel_l32, .off = 0 },
            .sel_l36 = .{ .buf = cap.sel_l36, .off = 0 },
            .result = .{ .buf = e.state, .off = result_at },
        }) catch {
            ce.end();
            return;
        };
        ce.end();
        cb.commit();

        e.chain = .{
            .slot = g.slot,
            .start = g.start,
            .rows = n,
            .taps = taps[0],
            .staged_seed = p.seed,
            .staged_temp = staged_temp,
            .staged_sampled = p.sampled,
            .cb = cb.retain(),
            .profile_start = started,
        };
        const keyed = if (g.sampling) |s| s.temperature > 0 else false;
        e.stats.keyed += @intFromBool(keyed);
        e.stats.queued += 1;
    }

    pub fn covers(e: *Early, slot: u32, start: u64, taps: mtl.Buffer, off: usize, rows: []const u32) bool {
        const ch = &(e.chain orelse return false);
        if (ch.slot != slot or ch.start != start or ch.deferred != null or taps.id != ch.taps.id or off != 0) return false;
        if (!isZeroBasedPrefix(rows, ch.rows)) return false;
        ch.deferred = @intCast(rows.len);
        return true;
    }

    pub fn begin(e: *Early, asks: []const iface.Ask) bool {
        const ch = &(e.chain orelse return false);
        if (asks.len != 1 or ch.begun) return false;
        const k = asks[0];
        const m = ch.deferred orelse return false;
        if (k.slot != ch.slot or k.start != ch.start + m) return false;
        ch.ask = k;
        ch.begun = true;
        return true;
    }

    pub fn collect(e: *Early, out: []iface.Proposal) !void {
        const ch = e.chain orelse return error.NothingBegun;
        if (!ch.begun or out.len != 1) return error.NothingBegun;
        e.chain = null;
        const got = try e.wait(ch);
        const m = ch.deferred.?;
        const ask = ch.ask.?;
        switch (decideCollect(got.acc, got.bonus, m, ch.staged_sampled, ch.staged_seed, ch.staged_temp, ask)) {
            .use_chain => {
                e.x.cx.runs[ch.slot].land(ch.start, m);
                e.x.readOutputs(&out[0]);
                e.stats.used += 1;
            },
            .keep_commit_repropose => {
                e.stats.dropped += 1;
                e.x.cx.runs[ch.slot].land(ch.start, m);
                try e.x.proposeOne(ask, &out[0]);
            },
            .rollback_reingest_repropose => {
                e.stats.dropped += 1;
                try e.replaceSlot(ch, m);
                try e.x.proposeOne(ask, &out[0]);
            },
        }
    }

    pub fn drain(e: *Early) !void {
        const ch = e.chain orelse return;
        e.chain = null;
        const got = try e.wait(ch);
        if (ch.begun) e.stats.dropped += 1;
        switch (decideDrain(got.acc, ch.deferred)) {
            .restore_undo => e.restoreUndo(ch.slot, ch.start, ch.rows),
            .keep_commit => e.x.cx.runs[ch.slot].land(ch.start, ch.deferred.?),
            .rollback_reingest => try e.replaceSlot(ch, ch.deferred.?),
        }
    }

    const Got = struct { acc: u32, bonus: u32 };

    fn wait(e: *Early, ch: Chain) !Got {
        defer ch.cb.release();
        ch.cb.wait();
        if (e.x.prof) |p| {
            p.event(.chain_wall, p.clock() -| ch.profile_start);
            p.event(.chain_gpu, round_prof.secondsNs(ch.cb.gpuSeconds()));
        }
        if (ch.cb.failure()) |msg| {
            std.debug.print("dsv41 dspine2 early drafts: command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
        const r = e.state.slice(u32, result_at / 4 + 2)[result_at / 4 ..][0..2];
        return .{ .acc = @min(r[0], ch.rows - 1), .bonus = r[1] };
    }

    fn saveUndo(e: *Early, slot: u32, start: u64, n: u32) void {
        const cx = &e.x.cx;
        const dc = &cx.dc;
        var rings: [8][]const u16 = undefined;
        const ring_elems = @as(usize, cx.slots) * dc.sliding_window * dc.head_dim;
        for (0..dc.num_stages) |st| rings[st] = cx.own_swa_rings[st].slice(u16, ring_elems);
        const H: usize = dc.hidden_size;
        const K: usize = dc.sparse_topk;
        const prev_h: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (cx.anchor_prev_hidden.contents() + @as(usize, slot) * H * 2)[0 .. H * 2]));
        const sparse: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, (cx.anchor_sparse_slots.contents() + @as(usize, slot) * K * 4)[0 .. K * 4]));
        e.undo.saveSlices(rings[0..dc.num_stages], prev_h, sparse, slot, start, n);
    }

    fn restoreUndo(e: *Early, slot: u32, start: u64, n: u32) void {
        const cx = &e.x.cx;
        const dc = &cx.dc;
        var rings: [8][]u16 = undefined;
        const ring_elems = @as(usize, cx.slots) * dc.sliding_window * dc.head_dim;
        for (0..dc.num_stages) |st| rings[st] = cx.own_swa_rings[st].slice(u16, ring_elems);
        const H: usize = dc.hidden_size;
        const K: usize = dc.sparse_topk;
        const prev_h: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (cx.anchor_prev_hidden.contents() + @as(usize, slot) * H * 2)[0 .. H * 2]));
        const sparse: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (cx.anchor_sparse_slots.contents() + @as(usize, slot) * K * 4)[0 .. K * 4]));
        e.undo.restoreSlices(rings[0..dc.num_stages], prev_h, sparse, slot, start, n);
        e.stats.restored += n;
    }

    fn replaceSlot(e: *Early, ch: Chain, m: u32) !void {
        e.restoreUndo(ch.slot, ch.start, ch.rows);
        var rows: [R]u32 = undefined;
        for (rows[0..m], 0..) |*r, i| r.* = @intCast(i);
        try e.x.ingestDirect(ch.slot, ch.start, ch.taps, 0, ch.rows, rows[0..m]);
    }

    pub fn describe(e: *const Early, buf: []u8) []const u8 {
        const s = e.stats;
        return std.fmt.bufPrint(buf, "dspine2 drafts behind the verify: {d} queued ({d} keyed), {d} used, {d} dropped; {d} ring rows put back", .{ s.queued, s.keyed, s.used, s.dropped, s.restored }) catch buf[0..0];
    }
};

test "early_dspine2: fitsTables bounds and Undo save/restore exact bit-identity" {
    const t = std.testing;
    try t.expect(fitsTables(0, 8, 8, 16));
    try t.expect(!fitsTables(1, 8, 8, 16));
    try t.expect(!fitsTables(std.math.maxInt(u64) - 2, 8, 8, 4096));

    const a = t.allocator;
    var u = try Undo.init(a, 2, 4, 6, 4, 8);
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
    u.saveSlices(&c_rings, &ph, &sp, 1, 6, 4); // wraps around window=8 (rows 6, 7, 0, 1)

    // Mutate all touched state
    @memset(r0[8 * 4 ..], 0xDEAD);
    @memset(r1[8 * 4 ..], 0xBEEF);
    @memset(&ph, 0xCAFE);
    @memset(&sp, -99);

    const m_rings = [_][]u16{ &r0, &r1 };
    u.restoreSlices(&m_rings, &ph, &sp, 1, 6, 4);

    // Every wrapped row [6, 7, 0, 1] of slot 1 + prev_h + sparse restored identically
    for ([_]usize{ 6, 7, 0, 1 }) |wr| {
        const off = (8 + wr) * 4;
        try t.expectEqualSlices(u16, orig_r0[off..][0..4], r0[off..][0..4]);
        try t.expectEqualSlices(u16, orig_r1[off..][0..4], r1[off..][0..4]);
    }
    // Slot 0 was untouched by slot 1's save/restore
    try t.expectEqualSlices(u16, orig_r0[0 .. 8 * 4], r0[0 .. 8 * 4]);
    try t.expectEqualSlices(u16, orig_r1[0 .. 8 * 4], r1[0 .. 8 * 4]);
    try t.expectEqualSlices(u16, &orig_ph, &ph);
    try t.expectEqualSlices(i32, &orig_sp, &sp);
}

test "early_dspine2: state-machine collect/drain/prefix/params transitions and negative controls" {
    const t = std.testing;
    // Prefix checks
    try t.expect(isZeroBasedPrefix(&.{0}, 8));
    try t.expect(isZeroBasedPrefix(&.{ 0, 1, 2, 3 }, 8));
    try t.expect(!isZeroBasedPrefix(&.{}, 8));
    try t.expect(!isZeroBasedPrefix(&.{ 0, 1, 2, 3, 4 }, 4)); // exceeds ch.rows
    try t.expect(!isZeroBasedPrefix(&.{ 1, 2 }, 8)); // non-zero start
    try t.expect(!isZeroBasedPrefix(&.{ 0, 2 }, 8)); // gap

    const greedy_ask: iface.Ask = .{
        .slot = 0,
        .start = 104,
        .anchor = 777,
        .params = .{ .sampled = false, .temperature = 0.0, .seed = 999, .pos0 = 0 },
    };
    // Exact greedy hit (ignores seed/pos0 differences when both greedy)
    try t.expectEqual(CollectDecision.use_chain, decideCollect(3, 777, 4, false, 123, 0.0, greedy_ask));
    // Bonus mismatch with exact acc + 1 == m keeps committed SWA state and only re-proposes
    try t.expectEqual(CollectDecision.keep_commit_repropose, decideCollect(3, 778, 4, false, 123, 0.0, greedy_ask));
    // Partial/zero accept mismatch triggers full rollback + re-ingest + re-propose
    try t.expectEqual(CollectDecision.rollback_reingest_repropose, decideCollect(2, 777, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(CollectDecision.rollback_reingest_repropose, decideCollect(5, 777, 4, false, 123, 0.0, greedy_ask));
    try t.expectEqual(CollectDecision.rollback_reingest_repropose, decideCollect(0, 777, 2, false, 123, 0.0, greedy_ask));

    // Sampled parameter matching & negative controls
    const samp_ask: iface.Ask = .{
        .slot = 0,
        .start = 200,
        .anchor = 42,
        .params = .{ .sampled = true, .temperature = 0.7, .seed = 0xCAFE, .pos0 = 201 },
    };
    try t.expectEqual(CollectDecision.use_chain, decideCollect(0, 42, 1, true, 0xCAFE, 0.7, samp_ask));
    // Mismatched sampled flag -> keep_commit_repropose
    try t.expectEqual(CollectDecision.keep_commit_repropose, decideCollect(0, 42, 1, false, 0xCAFE, 0.7, samp_ask));
    // Mismatched seed -> keep_commit_repropose
    try t.expectEqual(CollectDecision.keep_commit_repropose, decideCollect(0, 42, 1, true, 0xBEEF, 0.7, samp_ask));
    // Mismatched temperature -> keep_commit_repropose
    try t.expectEqual(CollectDecision.keep_commit_repropose, decideCollect(0, 42, 1, true, 0xCAFE, 0.8, samp_ask));
    // Mismatched pos0 (must equal ask.start + 1) -> keep_commit_repropose
    var bad_pos0 = samp_ask;
    bad_pos0.params.pos0 = 200;
    try t.expectEqual(CollectDecision.keep_commit_repropose, decideCollect(0, 42, 1, true, 0xCAFE, 0.7, bad_pos0));

    // Drain transitions
    try t.expectEqual(DrainDecision.restore_undo, decideDrain(3, null));
    try t.expectEqual(DrainDecision.keep_commit, decideDrain(3, 4));
    try t.expectEqual(DrainDecision.rollback_reingest, decideDrain(2, 4));
    try t.expectEqual(DrainDecision.rollback_reingest, decideDrain(4, 2));
}
