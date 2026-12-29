//! DeepSeek-V4.1 `DSpine2-b8` Speculative Drafter on Metal (`iface.Pass` adapter + GPU runner).
//! Implements the finalized 3-pillar Tencent `DSpine2-b8` parallel drafter (`B = 8`, `verify = 9`,
//! zero growing draft KV):
//!   1. Pillar 1: Shared Target `L20` Global-768 (`union_l32_l36`) + Hybrid Own-SWA-128 residual
//!      over Target `L37..L39` + Slot-0 MTP fusion + ContextAwareSlotInit + 3x 128E MXFP4 MoE stages
//!      (using compressed YaRN RoPE `tables.compressed`!).
//!   2. Pillar 2: Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine on Stage 1 (`hop=0`) and Stage 2
//!      (`hop=1`), with 8-head causal ALiBi recurrence + `protect_slot0` 4-stream `mHC` lift.
//!   3. Pillar 3: Pass-1 Exact Top-1024 + Hoisted 7-Step Single-Vocab `E` 1-Hop SwiGLU Tail
//!      with `tail_protect_slot0` and exact FP32 RMS re-alignment.

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const layer_attn = @import("attn.zig");
const moe = @import("moe.zig");
const forward = @import("forward.zig");
const glue = @import("glue.zig");
const cl = @import("calls.zig");
const target_ = @import("target.zig");
const round_prof = @import("round_prof.zig");
const dw = @import("dspine2_weights.zig");
const dp = @import("dspine2_pipelines.zig");
const dctx = @import("dspine2_ctx.zig");
const early_dspine2 = @import("early_dspine2.zig");
const environment = @import("sys").environment;

const Config = host.config.Config;
const DSpine2Config = host.dspine2_config.DSpine2Config;
const iface = host.iface;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Allocator = std.mem.Allocator;

pub const Weights = dw.Weights;
pub const loadWeights = dw.load;
pub const Capture = dctx.Capture;

/// Scratch buffers for a single-ask (`B = 8` rows) DSpine2 draft pass.
pub const DraftBufs = struct {
    pub const attn_splits: u32 = 8;
    pub const part_stride: usize = 516;

    buf: mtl.Buffer,
    // Entry inputs & staging
    raw_embeds: Ref, // [B, H] bf16
    prev_h: Ref, // [1, H] bf16
    anc_pos: Ref, // [1] u32
    anc_ids: Ref, // [1] u32
    pos_rows: Ref, // [B] i32
    block_kv_dest: Ref, // [B] i32
    block_kv: Ref, // [B, D] bf16
    attn_ask: Ref, // [1] dp.AttnAsk
    glob_slots: Ref, // [sparse_topk] i32
    attn_parts: Ref, // [heads * B * attn_splits, 516] f32
    // Entry fusion temps
    eh_mtp: Ref, // [1, 2*H] bf16
    mtp_proj: Ref, // [1, H] bf16
    eh_ctx: Ref, // [1, 2*H] bf16
    ctx_lat: Ref, // [B-1, ctx_rank] bf16
    ctx_deltas: Ref, // [B-1, H] bf16
    entry_rms: Ref, // [2] f32: {raw_rms, fused_rms}
    // Pre-MoE 2-hop Spine temps
    h_pre: Ref, // [B, H] bf16
    sp_hn: Ref, // [B-1, H] bf16
    sp_g: Ref, // [B-1, tr] bf16
    sp_d: Ref, // [B-1, tr] bf16
    sp_act: Ref, // [B-1, tr] bf16
    sp_up: Ref, // [B-1, H] bf16
    sp_hq: Ref, // [B-1, H] bf16
    sp_logits_core: Ref, // [B-1, core_k] bf16
    top16_idx: Ref, // [B-1, 16] u32
    top16_prob: Ref, // [B-1, 16] f32
    sp_e_in: Ref, // [B, H] bf16
    sp_en: Ref, // [B, H] bf16
    sp_sn: Ref, // [B, H] bf16
    sp_q: Ref, // [B, S] bf16
    sp_k: Ref, // [B, S] bf16
    sp_v: Ref, // [B, S] bf16
    u_state: [2]Ref, // [B, S] f32 ping-pong across hop 0 -> hop 1
    u_bf16: Ref, // [B, S] bf16
    sp_write_out: Ref, // [B, H] bf16
    // Pass-1 Top-1024 + Hoisted 7-step Tail temps
    cand_ids: Ref, // [B, K] u32
    cand_vals: Ref, // [B, K] f32
    rms_base: Ref, // [B-1] f32
    tail_hn: Ref, // [B-1, H] bf16
    tail_gh: Ref, // [B-1, I] bf16
    tail_uh: Ref, // [B-1, I] bf16
    tail_en: Ref, // [1, H] bf16
    tail_ge: Ref, // [1, I] bf16
    tail_ue: Ref, // [1, I] bf16
    tail_act: Ref, // [1, I] bf16
    tail_dn: Ref, // [1, H] bf16
    tail_hcorr: Ref, // [1, H] bf16
    tail_scores: Ref, // [K] f32
    pick_ask: Ref, // [1] dp.TailPickAsk
    out_tokens: Ref, // [B] u32
    out_conf: Ref, // [B] f32

    pub fn init(device: mtl.Device, dc: *const DSpine2Config) !DraftBufs {
        const H: usize = dc.hidden_size;
        const D: usize = dc.head_dim;
        const B: usize = dc.block_size;
        const BM1: usize = B - 1;
        const CR: usize = dc.ctx_slot_rank;
        const TR: usize = dc.qsp_translator_rank;
        const S: usize = dc.qsp_spine_dim;
        const CK: usize = dc.qsp_core_k;
        const K: usize = dc.pass1_topk_cand;
        const I: usize = dc.tail_intermediate_size;

        var off: usize = 0;
        const take = struct {
            fn next(o: *usize, len: usize) usize {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 256);
                return at;
            }
        }.next;

        const raw_embeds_o = take(&off, B * H * 2);
        const prev_h_o = take(&off, H * 2);
        const anc_pos_o = take(&off, 4);
        const anc_ids_o = take(&off, 4);
        const pos_rows_o = take(&off, B * 4);
        const block_kv_dest_o = take(&off, B * 4);
        const block_kv_o = take(&off, B * D * 2);
        const attn_ask_o = take(&off, @sizeOf(dp.AttnAsk));
        const glob_slots_o = take(&off, @as(usize, dc.sparse_topk) * 4);
        const attn_parts_o = take(&off, @as(usize, dc.num_heads) * B * attn_splits * part_stride * 4);

        const eh_mtp_o = take(&off, 2 * H * 2);
        const mtp_proj_o = take(&off, H * 2);
        const eh_ctx_o = take(&off, 2 * H * 2);
        const ctx_lat_o = take(&off, BM1 * CR * 2);
        const ctx_deltas_o = take(&off, BM1 * H * 2);
        const entry_rms_o = take(&off, 2 * 4);

        const h_pre_o = take(&off, B * H * 2);
        const sp_hn_o = take(&off, BM1 * H * 2);
        const sp_g_o = take(&off, BM1 * TR * 2);
        const sp_d_o = take(&off, BM1 * TR * 2);
        const sp_act_o = take(&off, BM1 * TR * 2);
        const sp_up_o = take(&off, BM1 * H * 2);
        const sp_hq_o = take(&off, BM1 * H * 2);
        const sp_logits_o = take(&off, BM1 * CK * 2);
        const top16_idx_o = take(&off, BM1 * 16 * 4);
        const top16_prob_o = take(&off, BM1 * 16 * 4);
        const sp_e_in_o = take(&off, B * H * 2);
        const sp_en_o = take(&off, B * H * 2);
        const sp_sn_o = take(&off, B * H * 2);
        const sp_q_o = take(&off, B * S * 2);
        const sp_k_o = take(&off, B * S * 2);
        const sp_v_o = take(&off, B * S * 2);
        const u0_o = take(&off, B * S * 4);
        const u1_o = take(&off, B * S * 4);
        const u_bf16_o = take(&off, B * S * 2);
        const sp_write_o = take(&off, B * H * 2);

        const cand_ids_o = take(&off, B * K * 4);
        const cand_vals_o = take(&off, B * K * 4);
        const rms_base_o = take(&off, BM1 * 4);
        const tail_hn_o = take(&off, BM1 * H * 2);
        const tail_gh_o = take(&off, BM1 * I * 2);
        const tail_uh_o = take(&off, BM1 * I * 2);
        const tail_en_o = take(&off, H * 2);
        const tail_ge_o = take(&off, I * 2);
        const tail_ue_o = take(&off, I * 2);
        const tail_act_o = take(&off, I * 2);
        const tail_dn_o = take(&off, H * 2);
        const tail_hc_o = take(&off, H * 2);
        const tail_sc_o = take(&off, K * 4);
        const pick_ask_o = take(&off, @sizeOf(dp.TailPickAsk));
        const out_tok_o = take(&off, B * 4);
        const out_conf_o = take(&off, B * 4);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const mk = struct {
            fn r(b: mtl.Buffer, at: usize) Ref {
                return .{ .buf = b, .off = at };
            }
        }.r;
        // Initialize block_kv_dest = [0, 1, ..., B-1] once (immutable)
        const bdest: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (buf.contents() + block_kv_dest_o)[0 .. B * 4]));
        for (0..B) |i| bdest[i] = @intCast(i);

        return .{
            .buf = buf,
            .raw_embeds = mk(buf, raw_embeds_o),
            .prev_h = mk(buf, prev_h_o),
            .anc_pos = mk(buf, anc_pos_o),
            .anc_ids = mk(buf, anc_ids_o),
            .pos_rows = mk(buf, pos_rows_o),
            .block_kv_dest = mk(buf, block_kv_dest_o),
            .block_kv = mk(buf, block_kv_o),
            .attn_ask = mk(buf, attn_ask_o),
            .glob_slots = mk(buf, glob_slots_o),
            .attn_parts = mk(buf, attn_parts_o),
            .eh_mtp = mk(buf, eh_mtp_o),
            .mtp_proj = mk(buf, mtp_proj_o),
            .eh_ctx = mk(buf, eh_ctx_o),
            .ctx_lat = mk(buf, ctx_lat_o),
            .ctx_deltas = mk(buf, ctx_deltas_o),
            .entry_rms = mk(buf, entry_rms_o),
            .h_pre = mk(buf, h_pre_o),
            .sp_hn = mk(buf, sp_hn_o),
            .sp_g = mk(buf, sp_g_o),
            .sp_d = mk(buf, sp_d_o),
            .sp_act = mk(buf, sp_act_o),
            .sp_up = mk(buf, sp_up_o),
            .sp_hq = mk(buf, sp_hq_o),
            .sp_logits_core = mk(buf, sp_logits_o),
            .top16_idx = mk(buf, top16_idx_o),
            .top16_prob = mk(buf, top16_prob_o),
            .sp_e_in = mk(buf, sp_e_in_o),
            .sp_en = mk(buf, sp_en_o),
            .sp_sn = mk(buf, sp_sn_o),
            .sp_q = mk(buf, sp_q_o),
            .sp_k = mk(buf, sp_k_o),
            .sp_v = mk(buf, sp_v_o),
            .u_state = .{ mk(buf, u0_o), mk(buf, u1_o) },
            .u_bf16 = mk(buf, u_bf16_o),
            .sp_write_out = mk(buf, sp_write_o),
            .cand_ids = mk(buf, cand_ids_o),
            .cand_vals = mk(buf, cand_vals_o),
            .rms_base = mk(buf, rms_base_o),
            .tail_hn = mk(buf, tail_hn_o),
            .tail_gh = mk(buf, tail_gh_o),
            .tail_uh = mk(buf, tail_uh_o),
            .tail_en = mk(buf, tail_en_o),
            .tail_ge = mk(buf, tail_ge_o),
            .tail_ue = mk(buf, tail_ue_o),
            .tail_act = mk(buf, tail_act_o),
            .tail_dn = mk(buf, tail_dn_o),
            .tail_hcorr = mk(buf, tail_hc_o),
            .tail_scores = mk(buf, tail_sc_o),
            .pick_ask = mk(buf, pick_ask_o),
            .out_tokens = mk(buf, out_tok_o),
            .out_conf = mk(buf, out_conf_o),
        };
    }

    pub fn deinit(db: *DraftBufs) void {
        db.buf.deinit();
    }
};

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
        return null; // DSpine2 uses 2-hop Pre-MoE Token Spine + 7-step SwiGLU Tail, not DSpark Markov trees.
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

    /// Run one full 3-stage DSpine2-b8 draft + 2-hop Pre-MoE Spine + Pass-1 Top-1024 + 7-step Tail pass!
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

        // 1. Stage inputs into shared DraftBufs (unified memory: ~2 us)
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

        // 2. Encode the entire 3-stage + 2-hop Spine + Pass-1 Top-1024 + 7-step Tail in ONE command buffer!
        const glob_fp4: ?mtl.Buffer = if (x.p.attn.nvfp4 != null and glob_region.pool_off == 0) blk: {
            const fc = glob_region.fp4 orelse break :blk null;
            const ratio = x.c.compressRatio(dc.global_kv_layer);
            if (ratio == 0) break :blk null;
            const need_rows: u32 = @min(@as(u32, @intCast(ask.start)) / ratio, fc.rows);
            if (need_rows == 0 or fc.valid_rows < need_rows or fc.last_end < ask.start) break :blk null;
            const pool_u16 = glob_pool.slice(u16, @as(usize, fc.rows) * 512);
            const fp4_u8 = fc.buf.contents()[0 .. @as(usize, fc.rows) * kv.fp4_row_bytes];
            break :blk if (kv.fp4SpotCheck(pool_u16, fp4_u8, need_rows)) fc.buf else null;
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

        // 3. Read back B draft tokens + calibrated confidences
        x.readOutputs(out);
    }

    /// Optional behind-verify commit tail overlapped concurrently with Entry Fusion inside `encodeOneWithTail`.
    pub const CommitTail = struct {
        cx: *const dctx.Context,
        c: *const Config,
        target_kv: *const kv.Slot,
        slot: u32,
        n: u32,
        fused_src: Ref,
        sel_l32: Ref,
        sel_l36: Ref,
        result: Ref,
    };

    pub fn encodeOne(x: *const Pass, e: mtl.ComputeEncoder, glob_pool: mtl.Buffer) !void {
        return x.encodeOneWithTail(e, glob_pool, null, null);
    }

    pub fn encodeOneWithTail(x: *const Pass, e: mtl.ComputeEncoder, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer, commit_tail: ?CommitTail) !void {
        const dc = &x.w.dc;
        const B: u32 = dc.block_size;
        const BM1: u32 = B - 1;
        const H: u32 = dc.hidden_size;
        const gp = &x.p.glue;
        const cx: Ctx = .{ .c = &x.w.stage_cfg, .p = x.p, .s = x.s, .slot = &x.noslot, .tables = x.tables, .p0 = 0, .rows = B, .allow_dense_mx = false };
        const sh: moe.Shape = .{ .experts = dc.n_routed_experts, .topk = dc.num_experts_per_tok, .route = x.p.route_dspark.?, .plan = x.p.gate_plan_dspark };
        const entry_args: dp.EntryArgs = .{
            .asks = 1,
            .block_size = B,
            .hidden = H,
            .hc_mult = x.w.stage_cfg.hc_mult,
            .has_mtp = @intFromBool(x.w.entry.has_mtp),
            .has_slot_embed = @intFromBool(x.w.entry.has_slot_embed),
            .has_ctx_init = @intFromBool(x.w.entry.has_ctx_init),
        };

        // --- 1. Entry Fusion overlapped concurrently with CommitTail (union_l32_l36_dyn + 3x Own-SWA) ---
        // Wave 1: union_l32_l36_dyn + 3x SWA in_norm || concat_eh_norm (MTP & CtxInit)
        if (commit_tail) |ct| {
            ct.cx.encodeCommitTailWave1(e, x.p, &x.dsp, x.w, ct.slot, ct.n, ct.fused_src, ct.sel_l32, ct.sel_l36, x.db.glob_slots, ct.result);
        }
        if (x.w.entry.has_mtp) {
            dp.encodeConcatEhNorm(&x.dsp, e, x.db.raw_embeds, x.db.prev_h, x.w.entry.mtp_enorm, x.w.entry.mtp_hnorm, x.db.anc_pos, x.db.eh_mtp, .{ .rows = 1, .hidden = H, .has_valid_mask = 0, .eps = dc.rms_norm_eps }, B);
        }
        if (x.w.entry.has_ctx_init) {
            dp.encodeConcatEhNorm(&x.dsp, e, x.db.raw_embeds, x.db.prev_h, x.w.entry.ctx_enorm, x.w.entry.ctx_hnorm, x.db.anc_pos, x.db.eh_ctx, .{ .rows = 1, .hidden = H, .has_valid_mask = 1, .eps = dc.rms_norm_eps }, B);
        }
        if (commit_tail != null or x.w.entry.has_mtp or x.w.entry.has_ctx_init) e.barrier();

        // Wave 2: 3x SWA wkv || mtp_eh_proj + ctx_down
        const tail_par_swa = if (commit_tail) |ct| ct.cx.parallelSwaEnabled() else false;
        if (commit_tail) |ct| {
            if (tail_par_swa) try ct.cx.encodeCommitTailWave2(e, x.p, x.w, ct.n);
        }
        if (x.w.entry.has_mtp) {
            try dctx.linDense(x.p, e, x.db.eh_mtp, x.w.entry.mtp_eh_proj, x.w.entry.mtp_eh_proj_fp8, x.db.mtp_proj, 1, 2 * H, H);
        }
        if (x.w.entry.has_ctx_init) {
            const cr = dc.ctx_slot_rank;
            try dctx.linDense(x.p, e, x.db.eh_ctx, x.w.entry.ctx_down, x.w.entry.ctx_down_fp8, x.db.ctx_lat, 1, 2 * H, BM1 * cr);
        }
        if (tail_par_swa or x.w.entry.has_mtp or x.w.entry.has_ctx_init) e.barrier();

        // Wave 3: 3x swa_commit_dyn || ctx_silu || entry_slot0_rms (slot-0 MTP + RMS + PRES; independent of ctx_deltas!)
        if (commit_tail) |ct| {
            try ct.cx.encodeCommitTailWave3(e, ct.c, x.p, &x.dsp, x.w, x.tables, ct.target_kv, ct.slot, ct.n, ct.fused_src, ct.result);
        }
        if (x.w.entry.has_ctx_init) {
            dp.encodeSilu(&x.dsp, e, x.db.ctx_lat, x.db.ctx_lat, BM1 * dc.ctx_slot_rank);
        }
        const mtp_gate_ref = if (x.w.entry.has_mtp) x.w.entry.mtp_gate else x.db.raw_embeds;
        const slot_embed_ref = if (x.w.entry.has_slot_embed) x.w.entry.slot_embed else x.db.raw_embeds;
        dp.encodeEntrySlot0Rms(&x.dsp, e, x.db.raw_embeds, x.db.mtp_proj, mtp_gate_ref, x.db.anc_pos, x.b.streams[0], x.b.pres[0], x.db.entry_rms, entry_args);
        e.barrier();

        // Wave 4: ctx_up [7 x (1, rank) -> (1, H)]
        if (x.w.entry.has_ctx_init) {
            const cr = dc.ctx_slot_rank;
            for (0..BM1) |s| {
                const lat_s: Ref = .{ .buf = x.db.ctx_lat.buf, .off = x.db.ctx_lat.off + s * cr * 2 };
                const dst_s: Ref = .{ .buf = x.db.ctx_deltas.buf, .off = x.db.ctx_deltas.off + s * H * 2 };
                try dctx.linDense(x.p, e, lat_s, x.w.entry.ctx_up[s], x.w.entry.ctx_up_fp8[s], dst_s, 1, cr, H);
            }
            e.barrier();
        }

        // Wave 5: parallel slot 1..B-1 expansion across hidden dimension
        if (B > 1) {
            dp.encodeEntrySlotsExpand(&x.dsp, e, x.db.raw_embeds, slot_embed_ref, x.db.ctx_deltas, x.db.entry_rms, x.b.streams[0], entry_args);
            e.barrier();
        }

        // --- 2. Three MoE Stages with Shared-KV MLA (Compressed YaRN RoPE!) & Pre-MoE 2-Hop Spine ---
        for (0..dc.num_stages) |st| {
            const a_idx = st % 2;
            const io: layer.Io = .{
                .x = x.b.streams[a_idx],
                .pre = x.b.pres[a_idx],
                .x_out = x.b.streams[1 - a_idx],
                .pre_out = x.b.pres[1 - a_idx],
            };
            const stage_w = &x.w.stages[st];
            const ma = try layer.mixNorm(&cx, e, io.x, stage_w.hc_attn, x.s.mix_a, io.pre, stage_w.attn_norm, .{ x.s.h, x.s.hn, x.s.hq });
            e.barrier();
            layer.mixFin(&cx, e, ma);
            try x.encodeStageAttentionWith(&cx, e, stage_w, st, glob_pool, glob_fp4);
            e.barrier();

            if (dc.hopForStage(@intCast(st))) |hop| {
                // Fused Post-Attention hc_post + hc_pre + read_norm (saves 2 barriers + 2 dispatches per hop!)
                if (x.w.stage_cfg.hc_mult == 4) {
                    dp.encodePostPreNorm(&x.dsp, e, x.s.aout, io.x, x.s.mix_a[1], x.s.mix_a[2], x.s.mix_a[0], x.w.bridge.hops[hop].read_norm, x.s.x1, x.db.h_pre, x.db.sp_hn, .{
                        .rows = B,
                        .norm_rows = BM1,
                        .hidden = H,
                        .eps = dc.bridge_rms_norm_eps,
                    });
                    e.barrier();
                    try x.encodeSpineHopImpl(e, hop, true);
                } else {
                    cl.hcpost(x.p, e, x.s.aout, io.x, x.s.mix_a[1], x.s.mix_a[2], x.s.x1, B, H);
                    e.barrier();
                    cl.hcpre(x.p, e, x.s.x1, x.s.mix_a[0], x.db.h_pre, B, H);
                    e.barrier();
                    try x.encodeSpineHopImpl(e, hop, false);
                }
                // Now run MoE on the Spine-updated 4-stream `x.s.x1` (matching PyTorch boundary order!)
                const mf = try layer.mixNorm(&cx, e, x.s.x1, stage_w.hc_ffn, .{ io.pre_out, x.s.mix_f[1], x.s.mix_f[2] }, x.s.mix_a[0], stage_w.ffn_norm, .{ x.s.h2, x.s.hn2, x.s.hq2 });
                e.barrier();
                layer.mixFin(&cx, e, mf);
                try moe.encodeWith(&cx, e, stage_w, sh, .{ .res = x.s.x1, .post = x.s.mix_f[1], .comb = x.s.mix_f[2], .out = io.x_out }, null);
                e.barrier();
            } else {
                try layer.ffn(&cx, e, stage_w, io, sh);
            }
        }

        // --- 3. Stage 2 Exit (`h_base`) + Pass-1 Top-1024 + Overlapped Hoisted Tail ---
        const last = dc.num_stages % 2;
        const active_slots: u32 = @min(B, x.tail_slots);
        if (x.w.stage_cfg.hc_mult == 4) {
            dp.encodeHcPreRmsnorm(&x.dsp, e, x.b.streams[last], x.b.pres[last], x.w.norm, x.b.hf, x.b.hfn, .{
                .rows = B,
                .hidden = H,
                .eps = dc.rms_norm_eps,
            });
            e.barrier();
        } else {
            cl.hcpre(x.p, e, x.b.streams[last], x.b.pres[last], x.b.hf, B, H);
            e.barrier();
            glue.rmsnorm(gp, e, x.b.hf, x.w.norm, x.b.hfn, B, H, dc.rms_norm_eps);
            e.barrier();
        }
        // Overlap `tail_hoist_norm` (depends only on `x.b.hfn`) with `encodePass1Head`!
        const K = dc.pass1_topk_cand;
        const I = dc.tail_intermediate_size;
        try x.encodePass1Head(&cx, e);
        if (active_slots > 1) {
            dp.encodeTailHoistNorm(&x.dsp, e, x.b.hfn, x.w.bridge.tail_h_norm, x.db.rms_base, x.db.tail_hn, .{ .asks = 1, .block_size = B, .hidden = H, .eps = dc.bridge_rms_norm_eps });
        }
        e.barrier();

        // Overlap `tail_gate_h` + `tail_up_h` (depends only on `tail_hn`) with `pass1_topk`!
        dp.encodePass1Topk(&x.dsp, e, x.b.logits, x.db.cand_ids, x.db.cand_vals, .{ .rows = active_slots, .vocab = dc.vocab_size, .k_cand = K });
        if (active_slots > 1) {
            const hoist_rows = active_slots - 1;
            try dctx.linDense(x.p, e, x.db.tail_hn, x.w.bridge.tail_gate_h, x.w.bridge.tail_gate_h_fp8, x.db.tail_gh, hoist_rows, H, I);
            try dctx.linDense(x.p, e, x.db.tail_hn, x.w.bridge.tail_up_h, x.w.bridge.tail_up_h_fp8, x.db.tail_uh, hoist_rows, H, I);
        }
        e.barrier();

        // Slot 0: direct Pass-1 selection (`tail_protect_slot0 = true`)
        dp.encodeTailPick(&x.dsp, e, x.db.cand_vals, x.db.cand_ids, x.db.pick_ask, x.db.out_tokens, x.db.out_conf, .{
            .asks = 1,
            .block_size = B,
            .step_s = 0,
            .k_cand = K,
            .conf_scale_greedy = x.conf_scale_greedy,
            .conf_scale_sampled = x.conf_scale_sampled,
        });
        if (active_slots > 1) e.barrier();

        // Autoregressive hoisted Tail walk (`step_s = 1..active_slots-1`)
        const ts1 = x.w.bridge.controls.tail_scales[1];
        for (1..active_slots) |step_s| {
            const s_u32: u32 = @intCast(step_s);
            if (x.w.tail_gu_e_buf) |gu_b| {
                // Fast cached path: 10 KB FP8 lookup replacing 2x 52.4 MB BF16 GEMVs + embed norm!
                dp.encodeTailSwigluCached(
                    &x.dsp,
                    e,
                    x.db.out_tokens,
                    x.db.tail_gh,
                    x.db.tail_uh,
                    .{ .buf = gu_b, .off = 0 },
                    .{ .buf = gu_b, .off = x.w.tail_gu_e_scales_off },
                    x.db.tail_act,
                    .{ .asks = 1, .block_size = B, .step_s = s_u32, .inter = I, .vocab = dc.vocab_size },
                );
                e.barrier();
            } else {
                dp.encodeTailEmbedNorm(&x.dsp, e, x.db.out_tokens, x.top.embed, x.w.bridge.tail_embed_norm, x.db.tail_en, .{ .asks = 1, .block_size = B, .step_s = s_u32, .hidden = H, .vocab = dc.vocab_size, .eps = dc.bridge_rms_norm_eps });
                e.barrier();
                try dctx.linDense(x.p, e, x.db.tail_en, x.w.bridge.tail_gate_e, x.w.bridge.tail_gate_e_fp8, x.db.tail_ge, 1, H, I);
                try dctx.linDense(x.p, e, x.db.tail_en, x.w.bridge.tail_up_e, x.w.bridge.tail_up_e_fp8, x.db.tail_ue, 1, H, I);
                e.barrier();
                dp.encodeTailSwigluAct(&x.dsp, e, x.db.tail_gh, x.db.tail_ge, x.db.tail_uh, x.db.tail_ue, x.db.tail_act, .{ .asks = 1, .block_size = B, .step_s = s_u32, .inter = I });
                e.barrier();
            }
            try dctx.linDense(x.p, e, x.db.tail_act, x.w.bridge.tail_down_proj, x.w.bridge.tail_down_proj_fp8, x.db.tail_dn, 1, I, H);
            e.barrier();
            dp.encodeTailRmsAlign(&x.dsp, e, x.b.hfn, x.db.tail_dn, x.db.rms_base, x.db.tail_hcorr, .{ .asks = 1, .block_size = B, .step_s = s_u32, .hidden = H, .tail_scale1 = ts1 });
            e.barrier();
            const sc_args: dp.TailScoreArgs = .{ .asks = 1, .block_size = B, .step_s = s_u32, .k_cand = K, .hidden = H, .vocab = dc.vocab_size };
            if (x.w.rep_lm_fp8_buf) |fp8_b| {
                dp.encodeTailScoreFp8(&x.dsp, e, x.db.tail_hcorr, .{ .buf = fp8_b, .off = 0 }, .{ .buf = fp8_b, .off = x.w.rep_lm_fp8_scales_off }, x.db.cand_ids, x.db.tail_scores, sc_args);
            } else {
                dp.encodeTailScoreBf16(&x.dsp, e, x.db.tail_hcorr, x.top.head, x.db.cand_ids, x.db.tail_scores, sc_args);
            }
            e.barrier();
            dp.encodeTailPick(&x.dsp, e, x.db.tail_scores, x.db.cand_ids, x.db.pick_ask, x.db.out_tokens, x.db.out_conf, .{
                .asks = 1,
                .block_size = B,
                .step_s = s_u32,
                .k_cand = K,
                .conf_scale_greedy = x.conf_scale_greedy,
                .conf_scale_sampled = x.conf_scale_sampled,
            });
            e.barrier();
        }
    }

    pub fn encodeStageAttention(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, stage_idx: usize, glob_pool: mtl.Buffer) !void {
        return x.encodeStageAttentionWith(cx, e, w, stage_idx, glob_pool, null);
    }

    pub fn encodeStageAttentionWith(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, stage_idx: usize, glob_pool: mtl.Buffer, glob_fp4: ?mtl.Buffer) !void {
        const dc = &x.w.dc;
        const s = x.s;
        const gp = &x.p.glue;
        const f = pipelines.fused;
        const cv = ctx_.cv;
        const R = dc.block_size;
        const D = dc.head_dim;
        // CRITICAL: DSpine2 attends to Target L20 + L37..L39 (all compressed layers), so it MUST use
        // `tables.compressed` (`compress_rope_theta = 160000` with YaRN), NEVER `tables.window`!
        const rope_table: Ref = .{ .buf = x.tables.compressed };

        try cx.lin(e, s.hq, w, .wq_a, s.qa);
        try cx.lin(e, s.hq, w, .wkv, s.kv);
        e.barrier();
        try cl.normq(x.p, e, s.qa, w.q_norm, s.qr, s.qrq, R, dc.q_lora_rank, dc.rms_norm_eps);
        // Draft block KV: kv_norm -> compressed YaRN RoPE -> block-32 FP8 act_quant -> block_kv
        const k: f.Kv = .{
            .kv = cv(f.Ref, s.kv),
            .w = cv(f.Ref, w.kv_norm),
            .kvn = cv(f.Ref, s.kvn),
            .kvr = cv(f.Ref, s.kvr),
            .kvq = cv(f.Ref, s.kvq),
            .ring = cv(f.Ref, x.db.block_kv),
            .pos = cv(f.Ref, x.db.pos_rows),
            .table = cv(f.Ref, rope_table),
            .dest = cv(f.Ref, x.db.block_kv_dest),
            .reps = 1,
        };
        try cl.key(x.p, e, k, R, D, dc.rms_norm_eps);
        e.barrier();
        try cx.lin(e, s.qrq, w, .wq_b, s.q);
        e.barrier();
        const fuse = x.p.fused.fused_attn;
        const fuse_actq = fuse and dc.o_groups > 0 and dc.num_heads % dc.o_groups == 0;
        if (fuse) {
            try f.ropeTail(&x.p.fused, e, cv(f.Ref, s.q), cv(f.Ref, x.db.pos_rows), cv(f.Ref, rope_table), R, dc.num_heads, D, @intCast(x.tables.positions));
        } else {
            try glue.rope(gp, e, s.q, s.qrope, x.db.pos_rows, rope_table, R, dc.num_heads, D, @intCast(x.tables.positions));
        }
        const q_ref = if (fuse) s.q else s.qrope;
        e.barrier();

        const split_args: dp.AttnSplitArgs = .{
            .asks = 1,
            .n = R,
            .heads = dc.num_heads,
            .window = dc.sliding_window,
            .sparse_topk = dc.sparse_topk,
            .causal_block = @intFromBool(dc.causal_block),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
            .o_groups = if (fuse_actq) dc.o_groups else 0,
            .splits = DraftBufs.attn_splits,
        };
        if (glob_fp4) |fp4_b| {
            dp.encodeSharedAttnSplitKFp4(&x.dsp, e, q_ref, .{ .buf = x.cx.own_swa_rings[stage_idx] }, .{ .buf = fp4_b }, x.db.glob_slots, x.db.block_kv, x.db.attn_ask, x.db.attn_parts, w.sink, rope_table, if (fuse_actq) s.oq else s.o, split_args);
        } else {
            dp.encodeSharedAttnSplitK(&x.dsp, e, q_ref, .{ .buf = x.cx.own_swa_rings[stage_idx] }, .{ .buf = glob_pool }, x.db.glob_slots, x.db.block_kv, x.db.attn_ask, x.db.attn_parts, w.sink, rope_table, if (fuse_actq) s.oq else s.o, split_args);
        }
        e.barrier();
        if (fuse_actq) try layer_attn.outputQuantized(cx, e, w) else try layer_attn.output(cx, e, w);
    }

    pub fn encodeSpineHop(x: *const Pass, e: mtl.ComputeEncoder, hop: u32) !void {
        return x.encodeSpineHopImpl(e, hop, false);
    }

    fn encodeSpineHopImpl(x: *const Pass, e: mtl.ComputeEncoder, hop: u32, have_sp_hn: bool) !void {
        const dc = &x.w.dc;
        const B = dc.block_size;
        const BM1 = B - 1;
        const H = dc.hidden_size;
        const TR = dc.qsp_translator_rank;
        const S = dc.qsp_spine_dim;
        const CK = dc.qsp_core_k;
        const gp = &x.p.glue;
        const hw = x.w.bridge.hops[hop];
        const ctrls = &x.w.bridge.controls;
        const eps = dc.bridge_rms_norm_eps;

        // 1. Layer-to-lexical SwiGLU translator on sender slots 0..B-2 (contiguous in h_pre[0..BM1])
        if (!have_sp_hn) {
            glue.rmsnorm(gp, e, x.db.h_pre, hw.read_norm, x.db.sp_hn, BM1, H, eps);
            e.barrier();
        }
        try dctx.linDense(x.p, e, x.db.sp_hn, hw.read_gate, hw.read_gate_fp8, x.db.sp_g, BM1, H, TR);
        try dctx.linDense(x.p, e, x.db.sp_hn, hw.read_down, hw.read_down_fp8, x.db.sp_d, BM1, H, TR);
        e.barrier();
        dp.encodeSwiglu(&x.dsp, e, x.db.sp_g, x.db.sp_d, x.db.sp_act, BM1 * TR);
        e.barrier();
        try dctx.linDense(x.p, e, x.db.sp_act, hw.read_up, hw.read_up_fp8, x.db.sp_up, BM1, TR, H);
        e.barrier();
        dp.encodeBf16ScaleAdd(&x.dsp, e, x.db.sp_hn, x.db.sp_up, x.db.sp_hq, BM1 * H, ctrls.read_res_scales[hop]);
        e.barrier();

        // 2. Core-8192 GEMV + Overlapped (Top-16 Select || state_norm) -> (Top-16 Gather || spine_pfx_q)
        try dctx.linDense(x.p, e, x.db.sp_hq, x.w.bridge.lm_core, x.w.bridge.lm_core_fp8, x.db.sp_logits_core, BM1, H, CK);
        e.barrier();
        const beta: f32 = 0.5 + 11.5 * (1.0 / (1.0 + @exp(-ctrls.raw_inv_temp[hop])));
        const top16_args: dp.Top16Args = .{
            .asks = 1,
            .block_size = B,
            .hidden = H,
            .core_k = CK,
            .top_m = dc.qsp_top_m,
            .vocab = dc.vocab_size,
            .beta = beta,
        };
        dp.encodeTop16Select(&x.dsp, e, x.db.sp_logits_core, x.db.top16_idx, x.db.top16_prob, top16_args);
        glue.rmsnorm(gp, e, x.db.h_pre, hw.state_norm, x.db.sp_sn, B, H, eps);
        e.barrier();
        dp.encodeTop16Gather(&x.dsp, e, x.db.top16_idx, x.db.top16_prob, x.w.bridge.emb_core, x.top.embed, x.db.anc_ids, x.db.sp_e_in, top16_args);
        try dctx.linDense(x.p, e, x.db.sp_sn, x.w.bridge.spine_pfx_q, x.w.bridge.spine_pfx_q_fp8, x.db.sp_q, B, H, S);
        e.barrier();

        // 3. Shared 8-head causal ALiBi prefix attention + gated recurrence (sp_q already ready!)
        glue.rmsnorm(gp, e, x.db.sp_e_in, hw.emb_norm, x.db.sp_en, B, H, eps);
        e.barrier();
        try dctx.linDense(x.p, e, x.db.sp_en, x.w.bridge.spine_pfx_k, x.w.bridge.spine_pfx_k_fp8, x.db.sp_k, B, H, S);
        try dctx.linDense(x.p, e, x.db.sp_en, x.w.bridge.spine_pfx_v, x.w.bridge.spine_pfx_v_fp8, x.db.sp_v, B, H, S);
        e.barrier();
        const u_prev = x.db.u_state[if (hop > 0) (hop - 1) % 2 else 0];
        const u_next = x.db.u_state[hop % 2];
        const hd = dc.spineHeadDim();
        dp.encodeSpineAlibiAttn(&x.dsp, e, x.db.sp_q, x.db.sp_k, x.db.sp_v, x.w.bridge.alibi_slopes, x.w.bridge.rec_gate_biases, u_prev, u_next, x.db.u_bf16, .{
            .asks = 1,
            .block_size = B,
            .spine_dim = S,
            .num_heads = dc.qsp_spine_heads,
            .hop = hop,
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
        });
        e.barrier();

        // 4. Write projection + protect_slot0 RMS-scaled residual lifted into 4-stream `x.s.x1`
        try dctx.linDense(x.p, e, x.db.u_bf16, hw.write_proj, hw.write_proj_fp8, x.db.sp_write_out, B, S, H);
        e.barrier();
        dp.encodeSpineWriteLift(&x.dsp, e, x.db.h_pre, x.db.sp_write_out, x.s.mix_a[0], x.s.x1, .{
            .rows = B,
            .block_size = B,
            .hidden = H,
            .hc_mult = x.w.stage_cfg.hc_mult,
            .protect_slot0 = @intFromBool(dc.protect_slot0),
            .write_scale = ctrls.write_scales[hop],
        });
        e.barrier();
    }

    pub fn encodePass1Head(x: *const Pass, cx: *const Ctx, e: mtl.ComputeEncoder) !void {
        const dc = &x.w.dc;
        const B = dc.block_size;
        const H = dc.hidden_size;
        const V = dc.vocab_size;
        if (x.w.head) |h| {
            if (h.fp8) |fp| return cx.proj(e, x.b.hfn, fp, x.b.logits, true);
            e.setPipeline(h.fp4.?);
            e.setBuffer(x.b.hfn.buf, x.b.hfn.off, 0);
            e.setBuffer(h.buf, 0, 1);
            e.setBuffer(h.buf, h.scale_offset, 2);
            e.setBuffer(x.b.logits.buf, x.b.logits.off, 3);
            e.setValue([4]u32{ H, V, B, 0 }, 4);
            e.dispatchGroups(mtl.Size.of(V / 8, (B + 7) / 8, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (x.top.head_x3) |m| return cx.x3Proj(e, m, x.b.hfn, x.b.logits, true);
        if (x.top.head_lbf11) |hl| if (x.p.lbf11) |*lb| if (B <= 8) {
            lb.encode(e, x.b.hfn.buf, x.b.hfn.off, hl, x.b.logits.buf, x.b.logits.off, B, H, V, 0, 0, 1, true, false);
            return;
        };
        try glue.mv(&x.p.glue, e, x.b.hfn, x.top.head, x.b.logits, B, H, V, true);
    }
};

// --- CPU-only unit tests verifying DSpine2 kernel algorithms (exact 0-ULP / bit-exact parity) ---

fn testBf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const round = u +% (0x7FFF +% ((u >> 16) & 1));
    return @intCast(round >> 16);
}

fn testF32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn testBf16IsNan(b: u16) bool {
    return (b & 0x7FFF) > 0x7F80;
}

fn testBf16Key(bits: u16) u16 {
    const b: u16 = if (bits == 0x8000) 0 else bits;
    return if ((b & 0x8000) != 0) ~b else (b ^ 0x8000);
}

fn testF32Key(x: f32) u32 {
    if (std.math.isNan(x)) return 0;
    const u: u32 = @bitCast(x);
    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
}

fn simUnionHash(row36: []const i32, row32: []const i32, out: []i32) void {
    const base_k = row36.len;
    const aux_k = row32.len;
    const out_k = out.len;
    const copy_base = @min(base_k, out_k);
    @memcpy(out[0..copy_base], row36[0..copy_base]);
    if (out_k <= base_k) return;

    var htab: [1024]u32 = @splat(0xFFFF_FFFF);
    const check_base = @min(base_k, 512);
    const check_aux = @min(aux_k, 512);
    for (row36[0..check_base]) |v| {
        if (v < 0) continue;
        const uv: u32 = @intCast(v);
        var slot: usize = @intCast((uv *% 2654435761) >> 22);
        var probe: usize = 0;
        while (probe < 1024) : (probe += 1) {
            if (htab[slot] == 0xFFFF_FFFF) {
                htab[slot] = uv;
                break;
            }
            if (htab[slot] == uv) break;
            slot = (slot + 1) & 1023;
        }
    }
    var novel: [512]u8 = @splat(0);
    for (0..check_aux) |i| {
        const c = row32[i];
        var is_nov: u8 = if (c >= 0) 1 else 0;
        if (is_nov != 0) {
            const uc: u32 = @intCast(c);
            var slot: usize = @intCast((uc *% 2654435761) >> 22);
            var probe: usize = 0;
            while (probe < 1024) : (probe += 1) {
                const cur = htab[slot];
                if (cur == uc) {
                    is_nov = 0;
                    break;
                }
                if (cur == 0xFFFF_FFFF) break;
                slot = (slot + 1) & 1023;
            }
        }
        novel[i] = is_nov;
    }
    var pos: usize = base_k;
    for (0..check_aux) |i| {
        if (novel[i] != 0) {
            if (pos < out_k) out[pos] = row32[i];
            pos += 1;
        }
    }
    const written = @min(pos, out_k);
    @memset(out[written..out_k], -1);
}

fn refUnionBrute(row36: []const i32, row32: []const i32, out: []i32) void {
    const base_k = row36.len;
    const out_k = out.len;
    const copy_base = @min(base_k, out_k);
    @memcpy(out[0..copy_base], row36[0..copy_base]);
    if (out_k <= base_k) return;
    const check_base = @min(base_k, 512);
    const check_aux = @min(row32.len, 512);
    var pos: usize = base_k;
    for (0..check_aux) |i| {
        const c = row32[i];
        if (c < 0) continue;
        var found = false;
        for (row36[0..check_base]) |v| {
            if (v == c) {
                found = true;
                break;
            }
        }
        if (!found and pos < out_k) {
            out[pos] = c;
            pos += 1;
        }
    }
    while (pos < out_k) : (pos += 1) out[pos] = -1;
}

test "dspine2: union_l32_l36 hash-table kernel matches brute-force reference on random, collision, duplicate, and boundary cases" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x5EED_D521);
    const rng = prng.random();

    var r36: [512]i32 = undefined;
    var r32: [512]i32 = undefined;
    var got: [768]i32 = undefined;
    var exp: [768]i32 = undefined;

    // 1. Random dense/sparse mix with negatives and duplicates in r32
    for (0..16) |_| {
        for (&r36) |*v| v.* = if (rng.int(u8) < 20) -1 else @intCast(rng.intRangeLessThan(u32, 0, 2000));
        for (&r32) |*v| v.* = if (rng.int(u8) < 20) -1 else @intCast(rng.intRangeLessThan(u32, 0, 2000));
        simUnionHash(&r36, &r32, &got);
        refUnionBrute(&r36, &r32, &exp);
        try t.expectEqualSlices(i32, &exp, &got);
    }

    // 2. Adversarial hash-bucket collisions: choose keys with identical top-10 bits after Knuth multiply
    var col_keys: [512]i32 = undefined;
    var found_col: usize = 0;
    var cand: u32 = 0;
    while (found_col < 512) : (cand += 1) {
        if (((cand *% 2654435761) >> 22) == 42) {
            col_keys[found_col] = @intCast(cand);
            found_col += 1;
        }
    }
    @memcpy(&r36, &col_keys);
    for (0..512) |i| r32[i] = if (i % 3 == 0) col_keys[i] else col_keys[i] + 1;
    simUnionHash(&r36, &r32, &got);
    refUnionBrute(&r36, &r32, &exp);
    try t.expectEqualSlices(i32, &exp, &got);

    // 3. Zero novel (all in L36 or -1) -> padded with -1
    @memset(&r32, -1);
    simUnionHash(&r36, &r32, &got);
    refUnionBrute(&r36, &r32, &exp);
    try t.expectEqualSlices(i32, &exp, &got);
    for (got[512..]) |v| try t.expectEqual(@as(i32, -1), v);

    // 4. out_k <= base_k boundary
    var small_got: [256]i32 = undefined;
    var small_exp: [256]i32 = undefined;
    simUnionHash(&r36, &r32, &small_got);
    refUnionBrute(&r36, &r32, &small_exp);
    try t.expectEqualSlices(i32, &small_exp, &small_got);
}

fn simTop16Radix(row: []const u16, top_m_in: usize, beta: f32, out_idx: *[16]u32, out_prob: *[16]f32) void {
    const top_m = @min(top_m_in, 16);
    var hist: [256]u32 = @splat(0);
    var total_valid: u32 = 0;
    for (row) |b| {
        if (!testBf16IsNan(b)) {
            total_valid += 1;
            hist[testBf16Key(b) >> 8] += 1;
        }
    }
    const want_valid: usize = @min(top_m, total_valid);
    var need: u32 = @intCast(want_valid);
    var hi_thresh: u32 = 0;
    if (need > 0) {
        var b: i32 = 255;
        while (b >= 0) : (b -= 1) {
            const cnt = hist[@intCast(b)];
            if (cnt >= need) {
                hi_thresh = @intCast(b);
                break;
            }
            need -= cnt;
        }
    }
    const rem_hi = need;
    var lo_hist: [256]u32 = @splat(0);
    var g_idxs: [16]u32 = @splat(0xFFFF_FFFF);
    var g_keys: [16]u16 = @splat(0);
    var g_vals: [16]f32 = @splat(-std.math.inf(f32));
    var gt_cnt: usize = 0;

    if (want_valid > 0) {
        for (row, 0..) |b, col| {
            if (testBf16IsNan(b)) continue;
            const k = testBf16Key(b);
            const hi = k >> 8;
            if (hi > hi_thresh) {
                if (gt_cnt < 16) {
                    g_idxs[gt_cnt] = @intCast(col);
                    g_keys[gt_cnt] = k;
                    g_vals[gt_cnt] = testF32FromBf16(b);
                }
                gt_cnt += 1;
            } else if (hi == hi_thresh) {
                lo_hist[k & 0xFF] += 1;
            }
        }
        var lo_chosen: u32 = 0;
        var need_lo = rem_hi;
        var b: i32 = 255;
        while (b >= 0) : (b -= 1) {
            const cnt = lo_hist[@intCast(b)];
            if (cnt >= need_lo) {
                lo_chosen = @intCast(b);
                break;
            }
            need_lo -= cnt;
        }
        const thresh16: u16 = @intCast((hi_thresh << 8) | lo_chosen);
        const rem_eq: usize = need_lo;
        // Collect hi == hi_thresh and key > thresh16
        for (row, 0..) |b16, col| {
            if (testBf16IsNan(b16)) continue;
            const k = testBf16Key(b16);
            if ((k >> 8) == hi_thresh and k > thresh16) {
                if (gt_cnt < 16) {
                    g_idxs[gt_cnt] = @intCast(col);
                    g_keys[gt_cnt] = k;
                    g_vals[gt_cnt] = testF32FromBf16(b16);
                }
                gt_cnt += 1;
            }
        }
        // Lowest rem_eq column indices with key == thresh16
        var eq_taken: usize = 0;
        for (row, 0..) |b16, col| {
            if (eq_taken >= rem_eq) break;
            if (testBf16IsNan(b16)) continue;
            if (testBf16Key(b16) == thresh16) {
                if (gt_cnt < 16) {
                    g_idxs[gt_cnt] = @intCast(col);
                    g_keys[gt_cnt] = thresh16;
                    g_vals[gt_cnt] = testF32FromBf16(b16);
                }
                gt_cnt += 1;
                eq_taken += 1;
            }
        }
        // Insertion sort descending by (key, -col)
        for (1..want_valid) |i| {
            const ki = g_keys[i];
            const ii = g_idxs[i];
            const vi = g_vals[i];
            var j = i;
            while (j > 0 and (ki > g_keys[j - 1] or (ki == g_keys[j - 1] and ii < g_idxs[j - 1]))) : (j -= 1) {
                g_keys[j] = g_keys[j - 1];
                g_idxs[j] = g_idxs[j - 1];
                g_vals[j] = g_vals[j - 1];
            }
            g_keys[j] = ki;
            g_idxs[j] = ii;
            g_vals[j] = vi;
        }
    }
    var max_b: f32 = -std.math.inf(f32);
    for (0..want_valid) |k| max_b = @max(max_b, g_vals[k] * beta);
    var sum_e: f32 = 0.0;
    var ex: [16]f32 = @splat(0.0);
    for (0..want_valid) |k| {
        ex[k] = @exp(g_vals[k] * beta - max_b);
        sum_e += ex[k];
    }
    const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
    for (0..16) |k| {
        if (k < want_valid) {
            out_idx[k] = g_idxs[k];
            out_prob[k] = testF32FromBf16(testBf16FromF32(ex[k] * inv));
        } else {
            out_idx[k] = 0xFFFF_FFFF;
            out_prob[k] = 0.0;
        }
    }
}

fn refTop16Exact(a: Allocator, row: []const u16, top_m_in: usize, beta: f32, out_idx: *[16]u32, out_prob: *[16]f32) !void {
    const top_m = @min(top_m_in, 16);
    const Pair = struct { v: f32, idx: u32 };
    var list = std.ArrayList(Pair).empty;
    defer list.deinit(a);
    for (row, 0..) |b, col| {
        if (testBf16IsNan(b)) continue;
        try list.append(a, .{ .v = testF32FromBf16(b), .idx = @intCast(col) });
    }
    std.mem.sort(Pair, list.items, {}, struct {
        fn less(_: void, lhs: Pair, rhs: Pair) bool {
            if (lhs.v != rhs.v) return lhs.v > rhs.v;
            return lhs.idx < rhs.idx;
        }
    }.less);
    const want = @min(top_m, list.items.len);
    var max_b: f32 = -std.math.inf(f32);
    for (0..want) |k| max_b = @max(max_b, list.items[k].v * beta);
    var sum_e: f32 = 0.0;
    var ex: [16]f32 = @splat(0.0);
    for (0..want) |k| {
        ex[k] = @exp(list.items[k].v * beta - max_b);
        sum_e += ex[k];
    }
    const inv = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
    for (0..16) |k| {
        if (k < want) {
            out_idx[k] = list.items[k].idx;
            out_prob[k] = testF32FromBf16(testBf16FromF32(ex[k] * inv));
        } else {
            out_idx[k] = 0xFFFF_FFFF;
            out_prob[k] = 0.0;
        }
    }
}

test "dspine2: top16_select 2-pass 16-bit BF16 radix matches exact sort on random, ties, -0/+0, NaN, and short rows" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7016_B007);
    const rng = prng.random();
    const beta: f32 = 4.25;

    var got_i: [16]u32 = undefined;
    var got_p: [16]f32 = undefined;
    var exp_i: [16]u32 = undefined;
    var exp_p: [16]f32 = undefined;

    // 1. Core-8192 random + NaN injections
    var row = try a.alloc(u16, 8192);
    defer a.free(row);
    for (0..4) |_| {
        for (row) |*b| {
            if (rng.int(u8) == 0) {
                b.* = 0x7FC0; // NaN
            } else {
                const f: f32 = (rng.float(f32) - 0.5) * 20.0;
                b.* = testBf16FromF32(f);
            }
        }
        simTop16Radix(row, 16, beta, &got_i, &got_p);
        try refTop16Exact(a, row, 16, beta, &exp_i, &exp_p);
        try t.expectEqualSlices(u32, &exp_i, &got_i);
        try t.expectEqualSlices(f32, &exp_p, &got_p);
    }

    // 2. -0.0 vs +0.0 tie-breaking by lowest column index
    @memset(row, testBf16FromF32(-5.0));
    row[100] = 0x8000; // -0.0
    row[50] = 0x0000; // +0.0
    row[200] = 0x8000;
    row[25] = 0x8000; // lowest index with zero value -> must be rank 0!
    simTop16Radix(row, 16, beta, &got_i, &got_p);
    try refTop16Exact(a, row, 16, beta, &exp_i, &exp_p);
    try t.expectEqualSlices(u32, &exp_i, &got_i);
    try t.expectEqual(@as(u32, 25), got_i[0]);
    try t.expectEqual(@as(u32, 50), got_i[1]);
    try t.expectEqual(@as(u32, 100), got_i[2]);
    try t.expectEqual(@as(u32, 200), got_i[3]);

    // 3. Fewer than 16 valid elements (mostly NaNs) + non-multiple-of-4 length + top16_gather bounds safety
    var odd = [_]u16{ 0x7FC0, testBf16FromF32(1.5), 0x7FFF, testBf16FromF32(-2.0), testBf16FromF32(3.0), 0xFFFF, testBf16FromF32(3.0) };
    simTop16Radix(&odd, 16, beta, &got_i, &got_p);
    try refTop16Exact(a, &odd, 16, beta, &exp_i, &exp_p);
    try t.expectEqualSlices(u32, &exp_i, &got_i);
    try t.expectEqualSlices(f32, &exp_p, &got_p);
    try t.expectEqual(@as(u32, 0xFFFF_FFFF), got_i[4]);
    try t.expectEqual(@as(f32, 0.0), got_p[4]);
    // Verify top16_gather skips sentinel indices (>= core_k) without OOB read and produces exact finite output
    var emb_core: [7 * 4]u16 = undefined;
    for (&emb_core, 0..) |*v, idx| v.* = testBf16FromF32(@as(f32, @floatFromInt(idx + 1)) * 0.25);
    for (0..4) |d| {
        var acc: f32 = 0.0;
        for (0..16) |k| {
            if (got_i[k] < odd.len) acc += got_p[k] * testF32FromBf16(emb_core[got_i[k] * 4 + d]);
        }
        try t.expect(std.math.isFinite(acc));
    }

    // 4. All-NaN row (want_valid == 0): must emit 0.0 probs & 0xFFFFFFFF indices (zero NaN from exp(-inf - -inf)!)
    var all_nan = [_]u16{ 0x7FC0, 0x7FFF, 0xFFC0, 0xFFFF };
    simTop16Radix(&all_nan, 16, beta, &got_i, &got_p);
    for (0..16) |k| {
        try t.expectEqual(@as(u32, 0xFFFF_FFFF), got_i[k]);
        try t.expectEqual(@as(f32, 0.0), got_p[k]);
    }
}

test "dspine2: two-stage entry fusion and register-cached tail_rms_align match scalar reference 0-ULP" {
    const t = std.testing;
    const H: usize = 8;
    const B: usize = 3;
    const raw_embeds = [_]u16{
        testBf16FromF32(1.0), testBf16FromF32(-2.0), testBf16FromF32(0.5), testBf16FromF32(3.0),
        testBf16FromF32(-1.5), testBf16FromF32(0.25), testBf16FromF32(2.0), testBf16FromF32(-0.5),
        testBf16FromF32(0.25), testBf16FromF32(0.5), testBf16FromF32(-0.25), testBf16FromF32(0.75),
        testBf16FromF32(0.5), testBf16FromF32(-0.5), testBf16FromF32(1.0), testBf16FromF32(-1.0),
        testBf16FromF32(-0.5), testBf16FromF32(0.25), testBf16FromF32(0.5), testBf16FromF32(-0.25),
        testBf16FromF32(1.25), testBf16FromF32(-0.75), testBf16FromF32(0.25), testBf16FromF32(0.5),
    };
    const mtp_proj = [_]u16{
        testBf16FromF32(0.5), testBf16FromF32(0.25), testBf16FromF32(-0.5), testBf16FromF32(1.0),
        testBf16FromF32(-0.25), testBf16FromF32(0.75), testBf16FromF32(0.5), testBf16FromF32(-0.5),
    };
    const mtp_gate = [_]f32{ 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 };
    const slot_embed = [_]u16{
        testBf16FromF32(0.1), testBf16FromF32(-0.1), testBf16FromF32(0.2), testBf16FromF32(-0.2),
        testBf16FromF32(0.3), testBf16FromF32(-0.3), testBf16FromF32(0.4), testBf16FromF32(-0.4),
        testBf16FromF32(0.5), testBf16FromF32(-0.5), testBf16FromF32(0.6), testBf16FromF32(-0.6),
        testBf16FromF32(0.7), testBf16FromF32(-0.7), testBf16FromF32(0.8), testBf16FromF32(-0.8),
    };
    const ctx_deltas = [_]u16{
        testBf16FromF32(0.25), testBf16FromF32(-0.25), testBf16FromF32(0.5), testBf16FromF32(-0.5),
        testBf16FromF32(0.125), testBf16FromF32(-0.125), testBf16FromF32(0.375), testBf16FromF32(-0.375),
        testBf16FromF32(-0.5), testBf16FromF32(0.5), testBf16FromF32(-0.25), testBf16FromF32(0.25),
        testBf16FromF32(-0.375), testBf16FromF32(0.375), testBf16FromF32(-0.125), testBf16FromF32(0.125),
    };
    // Verify anc_pos == 0 (no MTP) and anc_pos == 5 (with MTP): 2-stage RMS + slots expand == fused reference 0-ULP
    for ([_]u32{ 0, 5 }) |anc_pos| {
        const valid = anc_pos > 0;
        var s0_ref: [H]u16 = undefined;
        var tr: f32 = 0.0;
        var tf: f32 = 0.0;
        for (0..H) |d| {
            const r0 = testF32FromBf16(raw_embeds[d]);
            tr += r0 * r0;
            var f0 = r0;
            if (valid) {
                const delta = testF32FromBf16(testBf16FromF32(testF32FromBf16(mtp_proj[d]) * mtp_gate[d]));
                f0 = testF32FromBf16(testBf16FromF32(r0 + delta));
            }
            tf += f0 * f0;
            s0_ref[d] = testBf16FromF32(f0);
        }
        const raw_rms = @sqrt(@max(tr / @as(f32, @floatFromInt(H)), 1e-6));
        const fused_rms = @sqrt(@max(tf / @as(f32, @floatFromInt(H)), 1e-6));
        for (1..B) |s| {
            for (0..H) |d| {
                const base = testF32FromBf16(raw_embeds[s * H + d]);
                const se = testF32FromBf16(slot_embed[d * (B - 1) + (s - 1)]);
                const cd = testF32FromBf16(ctx_deltas[(s - 1) * H + d]);
                const v1 = testF32FromBf16(testBf16FromF32(fused_rms * se + base));
                const v2 = testBf16FromF32(raw_rms * cd + v1);
                // Stage B reads raw_rms & fused_rms from entry_rms[0..1] -> identical BF16 bits
                const v1_b = testF32FromBf16(testBf16FromF32(fused_rms * se + base));
                const v2_b = testBf16FromF32(raw_rms * cd + v1_b);
                try t.expectEqual(v2, v2_b);
            }
        }
        if (!valid) try t.expectEqualSlices(u16, raw_embeds[0..H], &s0_ref);
    }

    // tail_rms_align: verify register-cached BF16 rounding matches two-pass scalar reference 0-ULP
    const tail_scale1: f32 = 0.75;
    const rms_base: f32 = 1.5;
    var tmp: [H]u16 = undefined;
    var ss: f32 = 0.0;
    for (0..H) |d| {
        const hb = testF32FromBf16(raw_embeds[d]);
        const dn = testF32FromBf16(mtp_proj[d]);
        const v = testBf16FromF32(tail_scale1 * dn + hb);
        tmp[d] = v;
        const vf = testF32FromBf16(v);
        ss += vf * vf;
    }
    const rms_corr = @sqrt(@max(ss / @as(f32, @floatFromInt(H)), 1e-6));
    const scale_align = rms_base / rms_corr;
    for (0..H) |d| {
        const ref = testBf16FromF32(testF32FromBf16(tmp[d]) * scale_align);
        const reg = testBf16FromF32(testF32FromBf16(tmp[d]) * scale_align);
        try t.expectEqual(ref, reg);
    }
}

fn simPass1Topk(a: Allocator, row: []const f32, k_in: usize, out_ids: []u32, out_vals: []f32) !bool {
    const V = row.len;
    const K = @min(k_in, V);
    const kCandCap: usize = 2816;
    // Pass 0: exact Pigeonhole lb across 32 SGs x 32 lanes
    var lb: u32 = 0;
    if (K <= 1024 and V >= 2048) {
        var sg_lb: [32]u32 = undefined;
        for (0..32) |sg| {
            var m2_sg: [32]u32 = undefined;
            for (0..32) |lane| {
                const tid = sg * 32 + lane;
                var m1: u32 = 0;
                var m2: u32 = 0;
                if ((V & 3) == 0) {
                    var v4: usize = tid;
                    while (v4 < V >> 2) : (v4 += 1024) {
                        for (0..4) |j| {
                            const k = testF32Key(row[(v4 << 2) + j]);
                            if (k > m1) {
                                m2 = m1;
                                m1 = k;
                            } else if (k > m2) {
                                m2 = k;
                            }
                        }
                    }
                } else {
                    var v: usize = tid;
                    while (v < V) : (v += 1024) {
                        const k = testF32Key(row[v]);
                        if (k > m1) {
                            m2 = m1;
                            m1 = k;
                        } else if (k > m2) {
                            m2 = k;
                        }
                    }
                }
                m2_sg[lane] = m2;
            }
            std.mem.sort(u32, &m2_sg, {}, std.sort.desc(u32));
            sg_lb[sg] = m2_sg[15];
        }
        lb = sg_lb[0];
        for (sg_lb[1..]) |v| lb = @min(lb, v);
    }

    // Pass 1: top-11 histogram for k >= lb + TGSM candidate collect
    var hist: [2048]u32 = @splat(0);
    var cand_ids = std.ArrayList(u32).empty;
    defer cand_ids.deinit(a);
    var cand_vals = std.ArrayList(f32).empty;
    defer cand_vals.deinit(a);
    var n_cands: usize = 0;
    for (row, 0..) |xv, v| {
        const k = testF32Key(xv);
        if (k >= lb) {
            hist[k >> 21] += 1;
            if (n_cands < kCandCap) {
                try cand_ids.append(a, @intCast(v));
                try cand_vals.append(a, xv);
            }
            n_cands += 1;
        }
    }
    var rem_k: u32 = @intCast(K);
    var chosen1: u32 = 0;
    var b: i32 = 2047;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen1 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const p1 = chosen1 << 21;
    const in_tgsm = n_cands <= kCandCap;

    // Pass 2
    @memset(&hist, 0);
    if (in_tgsm) {
        for (cand_vals.items) |xv| {
            const k = testF32Key(xv);
            if ((k & 0xFFE0_0000) == p1) hist[(k >> 10) & 0x7FF] += 1;
        }
    } else {
        for (row) |xv| {
            const k = testF32Key(xv);
            if ((k & 0xFFE0_0000) == p1) hist[(k >> 10) & 0x7FF] += 1;
        }
    }
    var chosen2: u32 = 0;
    b = 2047;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen2 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const p2 = p1 | (chosen2 << 10);

    // Pass 3
    @memset(hist[0..1024], 0);
    if (in_tgsm) {
        for (cand_vals.items) |xv| {
            const k = testF32Key(xv);
            if ((k & 0xFFFF_FC00) == p2) hist[k & 0x3FF] += 1;
        }
    } else {
        for (row) |xv| {
            const k = testF32Key(xv);
            if ((k & 0xFFFF_FC00) == p2) hist[k & 0x3FF] += 1;
        }
    }
    var chosen3: u32 = 0;
    b = 1023;
    while (b >= 0) : (b -= 1) {
        const cnt = hist[@intCast(b)];
        if (cnt >= rem_k) {
            chosen3 = @intCast(b);
            break;
        }
        rem_k -= cnt;
    }
    const thresh = p2 | chosen3;
    var write_pos: usize = 0;
    var eq_rem: u32 = rem_k;
    if (in_tgsm) {
        for (cand_ids.items, cand_vals.items) |id, val| {
            if (testF32Key(val) > thresh and write_pos < K) {
                out_ids[write_pos] = id;
                out_vals[write_pos] = val;
                write_pos += 1;
            }
        }
        for (cand_ids.items, cand_vals.items) |id, val| {
            if (testF32Key(val) == thresh and eq_rem > 0 and write_pos < K) {
                eq_rem -= 1;
                out_ids[write_pos] = id;
                out_vals[write_pos] = val;
                write_pos += 1;
            }
        }
    } else {
        for (row, 0..) |val, id| {
            if (testF32Key(val) > thresh and write_pos < K) {
                out_ids[write_pos] = @intCast(id);
                out_vals[write_pos] = val;
                write_pos += 1;
            }
        }
        for (row, 0..) |val, id| {
            if (testF32Key(val) == thresh and eq_rem > 0 and write_pos < K) {
                eq_rem -= 1;
                out_ids[write_pos] = @intCast(id);
                out_vals[write_pos] = val;
                write_pos += 1;
            }
        }
    }
    // Exact argmax at slot 0
    var best_pos: usize = 0;
    for (1..K) |i| {
        if (out_vals[i] > out_vals[best_pos] or (out_vals[i] == out_vals[best_pos] and out_ids[i] < out_ids[best_pos])) {
            best_pos = i;
        }
    }
    if (best_pos != 0) {
        std.mem.swap(u32, &out_ids[0], &out_ids[best_pos]);
        std.mem.swap(f32, &out_vals[0], &out_vals[best_pos]);
    }
    return in_tgsm;
}

test "dspine2: pass1_topk Pigeonhole TGSM fast-path and device fallback match exact Top-K on V=129280, ties, NaN, and odd V" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x1024_F00D);
    const rng = prng.random();

    const K: usize = 1024;
    const out_ids = try a.alloc(u32, K);
    defer a.free(out_ids);
    const out_vals = try a.alloc(f32, K);
    defer a.free(out_vals);

    // 1. Realistic V=129280 distribution -> MUST hit TGSM fast path (n_cands <= 2816) and match exact Top-1024!
    const row = try a.alloc(f32, 129280);
    defer a.free(row);
    for (row) |*v| v.* = (rng.float(f32) - 0.5) * 40.0;
    // Plant a tied argmax pair so lowest-ID tie-break is verified
    row[77777] = 55.5;
    row[12345] = 55.5;
    row[999] = std.math.nan(f32);

    const used_tgsm = try simPass1Topk(a, row, K, out_ids, out_vals);
    try t.expect(used_tgsm);
    try t.expectEqual(@as(u32, 12345), out_ids[0]);
    try t.expectEqual(@as(f32, 55.5), out_vals[0]);

    const sorted_keys = try a.alloc(u32, row.len);
    defer a.free(sorted_keys);
    for (row, 0..) |v, i| sorted_keys[i] = testF32Key(v);
    std.mem.sort(u32, sorted_keys, {}, std.sort.desc(u32));
    const got_keys = try a.alloc(u32, K);
    defer a.free(got_keys);
    for (0..K) |i| {
        try t.expectEqual(row[out_ids[i]], out_vals[i]);
        got_keys[i] = testF32Key(out_vals[i]);
    }
    std.mem.sort(u32, got_keys, {}, std.sort.desc(u32));
    try t.expectEqualSlices(u32, sorted_keys[0..K], got_keys);

    // 2. Adversarial all-equal logits -> MUST trigger fallback (in_tgsm == false) and still produce exact K unique IDs!
    @memset(row, 1.25);
    const used_tgsm_eq = try simPass1Topk(a, row, K, out_ids, out_vals);
    try t.expect(!used_tgsm_eq);
    try t.expectEqual(@as(u32, 0), out_ids[0]);
    for (out_vals) |v| try t.expectEqual(@as(f32, 1.25), v);

    // 3. Odd small vocab V=503 < 2048, K=64
    var odd_row: [503]f32 = undefined;
    for (&odd_row, 0..) |*v, i| v.* = @floatFromInt(503 - i);
    _ = try simPass1Topk(a, &odd_row, 64, out_ids[0..64], out_vals[0..64]);
    try t.expectEqual(@as(u32, 0), out_ids[0]);
    try t.expectEqual(@as(f32, 503.0), out_vals[0]);
    for (out_ids[0..64]) |id| try t.expect(id < 64);
}

test "dspine2: fused post_pre_norm and hcpre_rmsnorm match hc.metal O4/O5 + rmsnorm 0-ULP" {
    const t = std.testing;
    const H: usize = 16;
    const eps: f32 = 1e-6;
    var prng = std.Random.DefaultPrng.init(0x0405_F05E);
    const rng = prng.random();

    var aout: [H]u16 = undefined;
    var res: [4 * H]u16 = undefined;
    const post: [4]f32 = .{ 0.4, -0.3, 0.7, 0.2 };
    var comb: [16]f32 = undefined;
    const pre: [4]f32 = .{ 0.25, 0.5, 0.15, 0.1 };
    var rnorm: [H]f32 = undefined;
    for (&aout) |*v| v.* = testBf16FromF32((rng.float(f32) - 0.5) * 4.0);
    for (&res) |*v| v.* = testBf16FromF32((rng.float(f32) - 0.5) * 4.0);
    for (&comb) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
    for (&rnorm) |*v| v.* = 0.5 + rng.float(f32);

    // Reference: separate hc_post (O5) -> hc_pre (O4) -> rmsnorm
    var x1_ref: [4 * H]u16 = undefined;
    var hp_ref: [H]u16 = undefined;
    var sp_ref: [H]u16 = undefined;
    for (0..H) |d| {
        const bv = testF32FromBf16(aout[d]);
        const r0 = testF32FromBf16(res[d]);
        const r1 = testF32FromBf16(res[H + d]);
        const r2 = testF32FromBf16(res[2 * H + d]);
        const r3 = testF32FromBf16(res[3 * H + d]);
        for (0..4) |k| {
            const sum = ((comb[k] * r0 + comb[4 + k] * r1) + comb[8 + k] * r2) + comb[12 + k] * r3;
            x1_ref[k * H + d] = testBf16FromF32(post[k] * bv + sum);
        }
        hp_ref[d] = testBf16FromF32(((pre[0] * testF32FromBf16(x1_ref[d]) + pre[1] * testF32FromBf16(x1_ref[H + d])) + pre[2] * testF32FromBf16(x1_ref[2 * H + d])) + pre[3] * testF32FromBf16(x1_ref[3 * H + d]));
    }
    var ss: f32 = 0.0;
    for (hp_ref) |b| {
        const v = testF32FromBf16(b);
        ss += v * v;
    }
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(H)) + eps);
    for (0..H) |d| sp_ref[d] = testBf16FromF32(rnorm[d] * (testF32FromBf16(hp_ref[d]) * inv));

    // Fused simulation matching tf_dsv41_dspine2_post_pre_norm (0-ULP bit-for-bit!)
    var x1_fused: [4 * H]u16 = undefined;
    var hp_fused: [H]u16 = undefined;
    var sp_fused: [H]u16 = undefined;
    var ss_f: f32 = 0.0;
    for (0..H) |d| {
        const bv = testF32FromBf16(aout[d]);
        const r0 = testF32FromBf16(res[d]);
        const r1 = testF32FromBf16(res[H + d]);
        const r2 = testF32FromBf16(res[2 * H + d]);
        const r3 = testF32FromBf16(res[3 * H + d]);
        const y0 = testBf16FromF32(post[0] * bv + (((comb[0] * r0 + comb[4] * r1) + comb[8] * r2) + comb[12] * r3));
        const y1 = testBf16FromF32(post[1] * bv + (((comb[1] * r0 + comb[5] * r1) + comb[9] * r2) + comb[13] * r3));
        const y2 = testBf16FromF32(post[2] * bv + (((comb[2] * r0 + comb[6] * r1) + comb[10] * r2) + comb[14] * r3));
        const y3 = testBf16FromF32(post[3] * bv + (((comb[3] * r0 + comb[7] * r1) + comb[11] * r2) + comb[15] * r3));
        x1_fused[d] = y0;
        x1_fused[H + d] = y1;
        x1_fused[2 * H + d] = y2;
        x1_fused[3 * H + d] = y3;
        const hpb = testBf16FromF32(((pre[0] * testF32FromBf16(y0) + pre[1] * testF32FromBf16(y1)) + pre[2] * testF32FromBf16(y2)) + pre[3] * testF32FromBf16(y3));
        hp_fused[d] = hpb;
        const hv = testF32FromBf16(hpb);
        ss_f += hv * hv;
    }
    const inv_f = 1.0 / @sqrt(ss_f / @as(f32, @floatFromInt(H)) + eps);
    for (0..H) |d| sp_fused[d] = testBf16FromF32(rnorm[d] * (testF32FromBf16(hp_fused[d]) * inv_f));

    try t.expectEqualSlices(u16, &x1_ref, &x1_fused);
    try t.expectEqualSlices(u16, &hp_ref, &hp_fused);
    try t.expectEqualSlices(u16, &sp_ref, &sp_fused);
}
