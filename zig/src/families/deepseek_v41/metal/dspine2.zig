//! DeepSeek-V4.1 `DSpine2-b8` Speculative Drafter on Metal (`iface.Pass` adapter + GPU runner).

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const forward = @import("forward.zig");
const target_ = @import("target.zig");
const round_prof = @import("round_prof.zig");
const dw = @import("dspine2_weights.zig");
const dp = @import("dspine2_pipelines.zig");
const dctx = @import("dspine2_ctx.zig");
const enc = @import("dspine2_encode.zig");
const early_dspine2 = @import("early_dspine2.zig");
const environment = @import("sys").environment;

const Config = host.config.Config;
const iface = host.iface;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Allocator = std.mem.Allocator;

pub const Weights = dw.Weights;
pub const loadWeights = dw.load;
pub const Capture = dctx.Capture;
pub const DraftBufs = enc.DraftBufs;

pub const Pass = struct {
    a: Allocator,
    c: *const Config,
    p: *const pipelines.Pipelines,
    dsp: dp.Pipelines,
    s: *const scratch.Scratch,
    tables: *const rope.Tables,
    top: *const weights.Top,
    w: *const Weights,
    t: *const target_.Target,
    device: mtl.Device,
    queue: mtl.Queue,
    b: forward.Bufs,
    db: DraftBufs,
    cx: dctx.Context,
    noslot: kv.Slot,
    resident: ?mtl.ResidencySet = null,
    prof: ?*round_prof.RoundProf = null,
    early: ?*early_dspine2.Early = null,
    begun: Begun = .none,
    pending_asks: [16]iface.Ask = undefined,
    n_pending: usize = 0,
    passes: u64 = 0,
    ingests: u64 = 0,
    tail_slots: u32 = 8,
    tail_slots_from_env: bool = false,
    conf_scale_sampled: f32 = 1.0,
    conf_scale_greedy: f32 = 2.0,

    const Begun = enum { none, chain, later };
    pub const CommitTail = enc.CommitTail;

    pub fn init(
        a: Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        c: *const Config,
        p: *const pipelines.Pipelines,
        s: *const scratch.Scratch,
        tables: *const rope.Tables,
        top: *const weights.Top,
        w: *const Weights,
        t: *const target_.Target,
        slots: u32,
    ) !*Pass {
        if (p.route_dspark == null) return error.NoDspark;
        const x = try a.create(Pass);
        errdefer a.destroy(x);
        x.* = .{
            .a = a,
            .c = c,
            .p = p,
            .dsp = undefined,
            .s = s,
            .tables = tables,
            .top = top,
            .w = w,
            .t = t,
            .device = device,
            .queue = queue,
            .b = undefined,
            .db = undefined,
            .cx = undefined,
            .noslot = .{ .regions = &.{}, .limit = 0, .a = a },
        };
        x.dsp = try dp.Pipelines.load(device);
        errdefer x.dsp.deinit();
        x.b = try forward.Bufs.init(device, &w.stage_cfg);
        errdefer x.b.deinit();
        x.db = try DraftBufs.init(device, &w.dc);
        errdefer x.db.deinit();
        x.cx = try dctx.Context.init(a, device, w.dc, slots);
        errdefer x.cx.deinit();
        const cap_env = environment.read(?usize, "TF_DSV41_DRAFT_DEPTH", null) catch null;
        x.tail_slots_from_env = cap_env != null;
        x.tail_slots = if (cap_env) |cap| @intCast(@max(1, @min(cap, w.dc.block_size))) else w.dc.block_size;
        const cs_env = environment.read(?f64, "TF_DSV41_DSPINE2_CONF_SCALE", null) catch null;
        if (cs_env) |v| x.conf_scale_sampled = @floatCast(@max(v, 0.1));
        const cg_env = environment.read(?f64, "TF_DSV41_DSPINE2_CONF_SCALE_GREEDY", null) catch null;
        if (cg_env) |v| x.conf_scale_greedy = @floatCast(@max(v, 0.1));
        x.resident = x.holdResident();
        return x;
    }

    fn holdResident(x: *const Pass) ?mtl.ResidencySet {
        const set = x.device.residencySet(64) catch return null;
        var bufs = std.ArrayList(mtl.Buffer).empty;
        defer bufs.deinit(x.a);
        bufs.appendSlice(x.a, &.{ x.b.buf, x.db.buf }) catch {};
        x.w.appendBuffers(x.a, &bufs) catch {};
        x.cx.appendBuffers(x.a, &bufs) catch {};
        for (bufs.items) |b| set.add(b);
        set.commit();
        set.requestResidency();
        x.queue.addResidencySet(set);
        std.log.info("dsv41 dspine2-b8: {d:.2} GiB kept resident (0 B/tok growing KV)", .{mtl.ResidencySet.gibs(set.allocatedSize())});
        return set;
    }

    pub fn deinit(x: *Pass) void {
        if (x.resident) |set| {
            x.queue.removeResidencySet(set);
            set.deinit();
        }
        x.cx.deinit();
        x.db.deinit();
        x.b.deinit();
        x.dsp.deinit();
        x.a.destroy(x);
    }

    pub fn pass(x: *Pass) iface.Pass {
        return .{
            .ptr = x,
            .vtable = &.{
                .ingest = ingestFn,
                .propose = proposeFn,
                .reset = resetFn,
                .markov = markovFn,
                .begin = beginFn,
                .collect = collectFn,
                .arm = armFn,
            },
        };
    }

    pub fn behind(x: *Pass) target_.Behind {
        return .{ .ctx = x, .queue = queueChainFn, .drain = drainFn };
    }

    fn self(ptr: *anyopaque) *Pass {
        return @ptrCast(@alignCast(ptr));
    }

    fn queueChainFn(ctx: *anyopaque, group: []const iface.Segment, logits: mtl.Buffer, off: usize, taps: []const mtl.Buffer) void {
        const x = self(ctx);
        if (x.early) |ey| ey.queue(group, logits, off, taps);
    }

    fn drainFn(ctx: *anyopaque) anyerror!void {
        const x = self(ctx);
        if (x.early) |ey| try ey.drain();
    }

    fn drainEarly(x: *Pass) !void {
        if (x.early) |ey| try ey.drain();
    }

    fn armFn(ptr: *anyopaque, slot: u32, start: u64, rows: u32, sampled: bool) void {
        const x = self(ptr);
        if (x.early) |ey| ey.arm(slot, start, rows, sampled);
    }

    fn markovFn(_: *anyopaque) ?host.dspark.Markov {
        return null;
    }

    fn resetFn(ptr: *anyopaque, slot: u32) void {
        const x = self(ptr);
        x.drainEarly() catch |err| std.log.err("dsv41 dspine2: drain before reset failed ({t})", .{err});
        x.cx.reset(slot);
    }

    pub fn ingestDirect(x: *Pass, slot: u32, start: u64, taps_buf: mtl.Buffer, taps_off: usize, taps_rows: u32, rows: []const u32) !void {
        if (rows.len == 0) return;
        if (slot >= x.t.slots.len) return error.NoSlot;
        for (rows, 0..) |r, i| if (r != rows[0] + i) return error.NotAPrefix;
        const ts = &x.t.slots[slot];
        const cap = ts.dspine2_cap orelse return error.DSpine2CaptureMissing;
        if (rows[rows.len - 1] >= cap.cap_rows or rows[rows.len - 1] >= taps_rows) return error.NotAPrefix;

        const r0: usize = rows[0];
        const H: usize = x.w.dc.hidden_size;
        const NA: usize = x.w.dc.target_layer_ids.len;
        const from_ptaps = taps_buf.id == ts.ptaps.id;
        const taps_ref: Ref = .{ .buf = taps_buf, .off = taps_off + r0 * NA * H * 2 };
        const l40_ref: Ref = .{ .buf = if (from_ptaps) cap.l40_ptaps else cap.l40, .off = r0 * H * 2 };
        const s32_ref: Ref = .{ .buf = cap.sel_l32, .off = r0 * pipelines.attn.max_selected * 4 };
        const s36_ref: Ref = .{ .buf = cap.sel_l36, .off = r0 * pipelines.attn.max_selected * 4 };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const t0 = if (x.prof) |q| q.clock() else 0;
        const cb = x.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        x.cx.encodeCommit(e, x.c, x.p, &x.dsp, x.w, x.tables, &ts.kv, slot, start, taps_ref, l40_ref, s32_ref, s36_ref, @intCast(rows.len)) catch |err| {
            e.end();
            return err;
        };
        e.end();
        cb.commit();
        cb.wait();
        if (x.prof) |q| {
            q.event(.ingest_wall, q.clock() -| t0);
            q.event(.ingest_gpu, round_prof.secondsNs(cb.gpuSeconds()));
        }
        if (cb.failure()) |msg| {
            std.debug.print("dspine2 ingest failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
        x.ingests += 1;
    }

    fn ingestFn(ptr: *anyopaque, slot: u32, start: u64, taps: iface.Taps, rows: []const u32) anyerror!void {
        const x = self(ptr);
        if (rows.len == 0) return;
        const at = x.t.bufferOf(taps.address) orelse return error.UnknownTaps;
        if (x.early) |ey| if (ey.covers(slot, start, at.buf, at.off, rows)) return;
        try x.drainEarly();
        try x.ingestDirect(slot, start, at.buf, at.off, taps.rows, rows);
    }

    fn beginFn(ptr: *anyopaque, asks: []const iface.Ask) anyerror!void {
        const x = self(ptr);
        if (x.begun != .none) return error.PassBegun;
        if (asks.len == 0 or asks.len > x.pending_asks.len) return error.TooManySlots;
        @memcpy(x.pending_asks[0..asks.len], asks);
        x.n_pending = asks.len;
        x.passes += 1;
        if (x.early) |ey| if (ey.begin(asks)) {
            x.begun = .chain;
            return;
        };
        try x.drainEarly();
        x.begun = .later;
    }

    fn collectFn(ptr: *anyopaque, out: []iface.Proposal) anyerror!void {
        const x = self(ptr);
        const how = x.begun;
        x.begun = .none;
        if (out.len != x.n_pending) return error.BadOutput;
        const asks = x.pending_asks[0..x.n_pending];
        switch (how) {
            .none => return error.NothingBegun,
            .later => {
                for (asks, out) |ask, *prop| try x.proposeOne(ask, prop);
            },
            .chain => {
                const ey = x.early.?;
                if (ey.chain != null and ey.chain.?.begun) return ey.collect(out);
                try x.drainEarly();
                for (asks, out) |ask, *prop| try x.proposeOne(ask, prop);
            },
        }
    }

    fn proposeFn(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const x = self(ptr);
        if (x.begun != .none) return error.PassBegun;
        if (out.len != asks.len) return error.BadOutput;
        try x.drainEarly();
        for (asks, out) |ask, *prop| {
            try x.proposeOne(ask, prop);
        }
        x.passes += 1;
    }

    /// Copy the B drafted tokens and calibrated confidences out of `x.db` into `out`.
    pub fn readOutputs(x: *const Pass, out: *iface.Proposal) void {
        const B: usize = x.w.dc.block_size;
        const active: usize = @min(B, x.tail_slots);
        const toks: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, (x.db.out_tokens.buf.contents() + x.db.out_tokens.off)[0 .. B * 4]));
        const confs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, (x.db.out_conf.buf.contents() + x.db.out_conf.off)[0 .. B * 4]));
        @memcpy(out.drafts[0..active], toks[0..active]);
        @memcpy(out.conf[0..active], confs[0..active]);
        if (out.drafts.len > active) {
            @memset(out.drafts[active..], toks[active - 1]);
            @memset(out.conf[active..], 0.0);
        }
    }

    /// Run one full 3-stage DSpine2-b8 draft + 2-hop Pre-MoE Spine + Pass-1 Top-1024 + 7-step Tail pass.
    pub fn proposeOne(x: *Pass, ask: iface.Ask, out: *iface.Proposal) !void {
        const dc = &x.w.dc;
        const B: u32 = dc.block_size;
        const H: usize = dc.hidden_size;
        const D: u32 = dc.head_dim;
        if (ask.slot >= x.t.slots.len) return error.NoSlot;
        if (out.drafts.len < B or out.conf.len < B) return error.BadOutput;
        if (ask.anchor >= dc.vocab_size) return error.BadToken;
        if (ask.start + B > x.tables.positions) return error.PastLimit;

        const ts = &x.t.slots[ask.slot];
        const glob_region = &ts.kv.regions[dc.global_kv_layer];
        const glob_pool = glob_region.pool orelse return error.NoPoolBuffer;
        const glob_pool_row0: u32 = @intCast(glob_region.pool_off / (@as(usize, D) * 2));

        x.cx.runs[ask.slot].cut(ask.start);
        const win_ctx = x.cx.runs[ask.slot].context(dc.sliding_window, ask.start);
        const embed_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (x.top.embed.buf.contents() + x.top.embed.off)[0 .. @as(usize, dc.vocab_size) * H * 2]));
        const raw_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, (x.db.raw_embeds.buf.contents() + x.db.raw_embeds.off)[0 .. B * H * 2]));
        @memcpy(raw_dst[0..H], embed_src[@as(usize, ask.anchor) * H ..][0..H]);
        const mask_id: usize = @min(@as(usize, dc.mask_token_id), dc.vocab_size - 1);
        for (1..B) |s| @memcpy(raw_dst[s * H ..][0..H], embed_src[mask_id * H ..][0..H]);

        @memcpy(
            (x.db.prev_h.buf.contents() + x.db.prev_h.off)[0 .. H * 2],
            (x.cx.anchor_prev_hidden.contents() + @as(usize, ask.slot) * H * 2)[0 .. H * 2],
        );
        @memcpy(
            (x.db.glob_slots.buf.contents() + x.db.glob_slots.off)[0 .. @as(usize, dc.sparse_topk) * 4],
            (x.cx.anchor_sparse_slots.contents() + @as(usize, ask.slot) * dc.sparse_topk * 4)[0 .. @as(usize, dc.sparse_topk) * 4],
        );
        std.mem.bytesAsSlice(u32, (x.db.anc_pos.buf.contents() + x.db.anc_pos.off)[0..4])[0] = @intCast(ask.start);
        std.mem.bytesAsSlice(u32, (x.db.anc_ids.buf.contents() + x.db.anc_ids.off)[0..4])[0] = ask.anchor;
        const pos_s: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (x.db.pos_rows.buf.contents() + x.db.pos_rows.off)[0 .. B * 4]));
        for (0..B) |i| pos_s[i] = @intCast(ask.start + i);

        const a_ask: *dp.AttnAsk = @ptrCast(@alignCast(x.db.attn_ask.buf.contents() + x.db.attn_ask.off));
        a_ask.* = .{
            .own_base = ask.slot * dc.sliding_window,
            .win_first_mod = @intCast(win_ctx.first % dc.sliding_window),
            .win_count = win_ctx.count,
            .start_pos = @intCast(ask.start),
            .glob_pool_row0 = glob_pool_row0,
            .glob_count = dc.sparse_topk,
            .anchor_pos = @intCast(ask.start),
        };

        const p_ask: *dp.TailPickAsk = @ptrCast(@alignCast(x.db.pick_ask.buf.contents() + x.db.pick_ask.off));
        p_ask.* = .{
            .seed = ask.params.seed,
            .pos0 = ask.params.pos0,
            .temp = @floatCast(@max(ask.params.temperature, 0.0)),
            .sampled = @intFromBool(ask.params.sampled),
        };

        // Use exact generation-validated NVFP4 L20 shadow; never rely on sparse probes.
        const glob_fp4: ?mtl.Buffer = if (x.p.attn.nvfp4 != null and glob_region.pool_off == 0) blk: {
            const fc = glob_region.fp4 orelse break :blk null;
            const ratio = x.c.compressRatio(dc.global_kv_layer);
            if (ratio == 0) break :blk null;
            const need_rows: u32 = @min(@as(u32, @intCast(ask.start)) / ratio, fc.rows);
            if (need_rows == 0 or !kv.fp4ReadyForRead(fc, need_rows, ask.start)) break :blk null;
            break :blk fc.buf;
        } else null;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const t0 = if (x.prof) |q| q.clock() else 0;
        const cb = x.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        x.encodeOneWithTail(e, glob_pool, glob_fp4, null) catch |err| {
            e.end();
            return err;
        };
        e.end();
        cb.commit();
        cb.wait();
        if (x.prof) |q| {
            q.event(.propose_wall, q.clock() -| t0);
            q.event(.propose_gpu, round_prof.secondsNs(cb.gpuSeconds()));
        }
        if (cb.failure()) |msg| {
            std.debug.print("dspine2 propose failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }

        x.readOutputs(out);
    }

    pub fn encodeOne(x: *const Pass, e: mtl.ComputeEncoder, glob_pool: mtl.Buffer) !void {
        return enc.encodeOneWithTail(x, e, glob_pool, null, null);
    }

    pub fn encodeOneWithTail(x: *const Pass, e: mtl.ComputeEncoder, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer, commit_tail: ?CommitTail) !void {
        return enc.encodeOneWithTail(x, e, glob_pool, glob_fp4, commit_tail);
    }

    pub fn encodeStageAttention(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, stage_idx: usize, glob_pool: mtl.Buffer) !void {
        return enc.encodeStageAttentionWith(x, cx, e, w, stage_idx, glob_pool, null);
    }

    pub fn encodeStageAttentionWith(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, stage_idx: usize, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer) !void {
        return enc.encodeStageAttentionWith(x, cx, e, w, stage_idx, glob_pool, glob_fp4);
    }

    pub fn encodeSpineHop(x: *const Pass, e: mtl.ComputeEncoder, hop: u32) !void {
        return enc.encodeSpineHopImpl(x, e, hop, false);
    }

    pub fn encodePass1Head(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder) !void {
        return enc.encodePass1Head(x, cx, e);
    }
};

test {
    _ = @import("dspine2_test.zig");
    _ = @import("dspine2_norm_test.zig");
    _ = @import("dspine2_topk_test.zig");
}
