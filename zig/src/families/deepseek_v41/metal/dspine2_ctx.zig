//! Per-slot DSpine2-b8 runtime context:
//!   - Tiny Own-SWA-128 residual rings (`3 * slots * 128 * 512 * 2 B` = 384 KiB/slot; zero growing draft KV!)
//!   - Per-slot `anchor_prev_hidden [slots, 5120]` BF16 (post `aux_hidden_fusion`)
//!   - Per-slot `anchor_sparse_slots [slots, 768]` i32 (`union_l32_l36` indices into Target L20 KV pool)
//!   - GPU encoders for `aux_hidden_fusion`, `union_l32_l36`, and Hybrid Own-SWA residual commit.

const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const glue = @import("glue.zig");
const pipelines = @import("pipelines.zig");
const weights = @import("weights.zig");
const dw = @import("dspine2_weights.zig");
const dp = @import("dspine2_pipelines.zig");
const plan_ = @import("dspark_plan.zig");

const Config = host.config.Config;
const DSpine2Config = host.dspine2_config.DSpine2Config;
const Allocator = std.mem.Allocator;
const Ref = glue.Ref;

pub const index_layer: u32 = 36;
pub const aux_index_layer: u32 = 32;

/// Dense linear projection for DSpine2 bridge/entry/aux/tail: dispatches fast 32x32 block FP8
/// (`fp8_tile` MMA at >= 6 rows or `fp8_rows` whole-block GEMV at 1..5 rows) when `fp8_w` is
/// available and `rows <= 16`, otherwise falls back to exact BF16 `glue.mv`.
pub fn linDense(
    p: *const pipelines.Pipelines,
    e: mtl.ComputeEncoder,
    in: Ref,
    bf16_w: Ref,
    fp8_w: ?weights.Fp8,
    out: Ref,
    rows: u32,
    k: u32,
    n: u32,
) !void {
    if (fp8_w) |fw| if (rows <= pipelines.max_rows) {
        const t = pipelines.fp8_tile;
        const tc: t.Call = .{ .k = fw.k, .n = fw.n, .rows = rows, .out = .bf16 };
        if (t.takes(tc, 1)) {
            return t.encode(&p.tile, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = fw.w.buf, .off = fw.w.off }, .{ .buf = fw.s.buf, .off = fw.s.off }, .{ .buf = out.buf, .off = out.off }, tc, .{});
        }
        const call: pipelines.fp8.Call = .{ .k = fw.k, .n = fw.n, .rows = rows, .split = pipelines.fp8.splitOf(fw.k), .out = .bf16 };
        return pipelines.fp8.encodeWhole(&p.fp8, e, .{ .buf = in.buf, .off = in.off }, .{ .buf = fw.w.buf, .off = fw.w.off }, .{ .buf = fw.s.buf, .off = fw.s.off }, .{ .buf = out.buf, .off = out.off }, call, .{});
    };
    try glue.mv(&p.glue, e, in, bf16_w, out, rows, k, n, false);
}

/// Target-side per-slot capture buffers populated during Target prefill and verify forwards
/// when DSpine2 is active (`null` when DSpine2 is off — zero overhead on stock DSpark!).
pub const Capture = struct {
    a: Allocator,
    hidden: u32,
    window: u32,
    cap_rows: u32,
    /// Target post-norm L40 hidden states [cap_rows][hidden] bf16 (last decode launch or prompt decoderPass)
    l40: mtl.Buffer,
    /// Ordered L40 hidden states [window][hidden] bf16 matching `target_slot.ptaps` (prompt & history)
    l40_ptaps: mtl.Buffer,
    /// Host ring of committed L40 hidden states [window][hidden] bf16 matching `target_slot.ring`
    l40_ring: []u16,
    /// Target Layer-32 top-512 sparse indices [cap_rows][512] i32
    sel_l32: mtl.Buffer,
    /// Target Layer-36 top-512 sparse indices [cap_rows][512] i32
    sel_l36: mtl.Buffer,
    /// Latest committed L32 & L36 top-512 indices (preserved across finishPromptShort & history)
    sel_l32_last: [pipelines.attn.max_selected]i32 = @splat(-1),
    sel_l36_last: [pipelines.attn.max_selected]i32 = @splat(-1),

    pub fn init(a: Allocator, device: mtl.Device, c: *const Config) !Capture {
        const cap: u32 = @max(pipelines.max_rows, c.window);
        const l40_bytes = @as(usize, cap) * c.hidden * 2;
        const pt_bytes = @as(usize, c.window) * c.hidden * 2;
        const sel_bytes = @as(usize, cap) * pipelines.attn.max_selected * 4;
        const l40 = try device.buffer(l40_bytes, mtl.ResourceOptions.shared);
        errdefer l40.deinit();
        @memset(l40.contents()[0..l40_bytes], 0);
        const l40_ptaps = try device.buffer(pt_bytes, mtl.ResourceOptions.shared);
        errdefer l40_ptaps.deinit();
        @memset(l40_ptaps.contents()[0..pt_bytes], 0);
        const l40_ring = try a.alloc(u16, @as(usize, c.window) * c.hidden);
        errdefer a.free(l40_ring);
        @memset(l40_ring, 0);
        const s32 = try device.buffer(sel_bytes, mtl.ResourceOptions.shared);
        errdefer s32.deinit();
        @memset(s32.slice(i32, @as(usize, cap) * pipelines.attn.max_selected), -1);
        const s36 = try device.buffer(sel_bytes, mtl.ResourceOptions.shared);
        errdefer s36.deinit();
        @memset(s36.slice(i32, @as(usize, cap) * pipelines.attn.max_selected), -1);
        return .{
            .a = a,
            .hidden = c.hidden,
            .window = c.window,
            .cap_rows = cap,
            .l40 = l40,
            .l40_ptaps = l40_ptaps,
            .l40_ring = l40_ring,
            .sel_l32 = s32,
            .sel_l36 = s36,
        };
    }

    pub fn deinit(cap: *Capture) void {
        cap.sel_l36.deinit();
        cap.sel_l32.deinit();
        cap.a.free(cap.l40_ring);
        cap.l40_ptaps.deinit();
        cap.l40.deinit();
    }

    pub fn appendBuffers(cap: *const Capture, a: Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.appendSlice(a, &.{ cap.l40, cap.l40_ptaps, cap.sel_l32, cap.sel_l36 });
    }

    pub fn ringPutL40(cap: *Capture, pos: u64, row: []const u16) void {
        const H: usize = cap.hidden;
        const at: usize = @intCast(pos % cap.window);
        @memcpy(cap.l40_ring[at * H ..][0..H], row[0..H]);
    }

    /// Record rows `[0..count)` of `cap.l40` into `l40_ring` at positions `start..start+count`,
    /// and save row `count - 1`'s L32 & L36 sparse indices into `sel_l32_last` / `sel_l36_last`.
    pub fn recordRows(cap: *Capture, start: u64, count: u32) void {
        if (count == 0) return;
        const H: usize = cap.hidden;
        const src = cap.l40.slice(u16, @as(usize, count) * H);
        for (0..count) |r| cap.ringPutL40(start + r, src[r * H ..][0..H]);
        const K: usize = pipelines.attn.max_selected;
        const last: usize = count - 1;
        @memcpy(&cap.sel_l32_last, cap.sel_l32.slice(i32, @as(usize, count) * K)[last * K ..][0..K]);
        @memcpy(&cap.sel_l36_last, cap.sel_l36.slice(i32, @as(usize, count) * K)[last * K ..][0..K]);
    }

    /// Materialize ordered `rows` L40 rows `[start..start+rows)` into `l40_ptaps` and copy latest
    /// L32/L36 sparse indices into row `rows - 1` of `sel_l32`/`sel_l36` (matching `ptaps`).
    pub fn fillOrdered(cap: *Capture, start: u64, rows: u32) void {
        if (rows == 0) return;
        const H: usize = cap.hidden;
        const dst = cap.l40_ptaps.slice(u16, @as(usize, rows) * H);
        for (0..rows) |i| {
            const at: usize = @intCast((start + i) % cap.window);
            @memcpy(dst[i * H ..][0..H], cap.l40_ring[at * H ..][0..H]);
        }
        const K: usize = pipelines.attn.max_selected;
        const last: usize = rows - 1;
        @memcpy(cap.sel_l32.slice(i32, @as(usize, rows) * K)[last * K ..][0..K], &cap.sel_l32_last);
        @memcpy(cap.sel_l36.slice(i32, @as(usize, rows) * K)[last * K ..][0..K], &cap.sel_l36_last);
    }
};

/// Scratch buffers used during commit (`aux_hidden_fusion` + parallel 3-stage Hybrid Own-SWA projection).
pub const CommitScratch = struct {
    pub const max_swa_stages: usize = 4;

    buf: mtl.Buffer,
    cap: u32,
    swa_stages: usize,
    aux_cat: Ref,
    l40_n: Ref,
    a_lat: Ref,
    g_lat: Ref,
    prod: Ref,
    up_out: Ref,
    fused: Ref,
    swa_in: [max_swa_stages]Ref,
    swa_k: [max_swa_stages]Ref,
    pos: Ref,

    pub fn init(device: mtl.Device, dc: *const DSpine2Config) !CommitScratch {
        const cap: u32 = @max(pipelines.max_rows, dc.sliding_window);
        const H: usize = dc.hidden_size;
        const D: usize = dc.head_dim;
        const R: usize = dc.aux_fusion_rank;
        const NA: usize = @max(1, dc.target_layer_ids.len);
        const ns: usize = @max(1, @min(@as(usize, dc.num_stages), max_swa_stages));

        var off: usize = 0;
        const take = struct {
            fn next(o: *usize, len: usize) usize {
                const at = std.mem.alignForward(usize, o.*, 256);
                o.* = at + @max(len, 256);
                return at;
            }
        }.next;

        const aux_cat_off = take(&off, @as(usize, cap) * NA * H * 2);
        const l40_n_off = take(&off, @as(usize, cap) * H * 2);
        const a_lat_off = take(&off, @as(usize, cap) * R * 2);
        const g_lat_off = take(&off, @as(usize, cap) * R * 2);
        const prod_off = take(&off, @as(usize, cap) * R * 2);
        const up_off = take(&off, @as(usize, cap) * H * 2);
        const fused_off = take(&off, @as(usize, cap) * H * 2);
        var swa_in_offs: [max_swa_stages]usize = @splat(0);
        var swa_k_offs: [max_swa_stages]usize = @splat(0);
        for (0..ns) |st| {
            swa_in_offs[st] = take(&off, @as(usize, cap) * H * 2);
            swa_k_offs[st] = take(&off, @as(usize, cap) * D * 2);
        }
        const pos_off = take(&off, @as(usize, cap) * 4);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        var swa_in_refs: [max_swa_stages]Ref = undefined;
        var swa_k_refs: [max_swa_stages]Ref = undefined;
        for (0..max_swa_stages) |st| {
            const idx = if (st < ns) st else 0;
            swa_in_refs[st] = .{ .buf = buf, .off = swa_in_offs[idx] };
            swa_k_refs[st] = .{ .buf = buf, .off = swa_k_offs[idx] };
        }
        return .{
            .buf = buf,
            .cap = cap,
            .swa_stages = ns,
            .aux_cat = .{ .buf = buf, .off = aux_cat_off },
            .l40_n = .{ .buf = buf, .off = l40_n_off },
            .a_lat = .{ .buf = buf, .off = a_lat_off },
            .g_lat = .{ .buf = buf, .off = g_lat_off },
            .prod = .{ .buf = buf, .off = prod_off },
            .up_out = .{ .buf = buf, .off = up_off },
            .fused = .{ .buf = buf, .off = fused_off },
            .swa_in = swa_in_refs,
            .swa_k = swa_k_refs,
            .pos = .{ .buf = buf, .off = pos_off },
        };
    }

    pub fn deinit(cs: *CommitScratch) void {
        cs.buf.deinit();
    }
};

/// Persistent zero-KV DSpine2 per-slot tables:
///   - `own_swa_rings[stage]`: `[slots * sliding_window, head_dim]` BF16
///   - `anchor_prev_hidden`: `[slots, hidden]` BF16
///   - `anchor_sparse_slots`: `[slots, sparse_topk]` i32
pub const Context = struct {
    a: Allocator,
    dc: DSpine2Config,
    slots: u32,
    /// Per-stage Own-SWA-128 residual rings (holds target_L(37+s) + own_swa[s] in BF16!)
    own_swa_rings: []mtl.Buffer,
    /// Latest committed `fused_hidden` per slot [slots, H] BF16
    anchor_prev_hidden: mtl.Buffer,
    /// Latest committed `union_l32_l36` global L20 slot IDs per slot [slots, sparse_topk] i32
    anchor_sparse_slots: mtl.Buffer,
    /// Valid Own-SWA window run per slot
    runs: []plan_.Run,
    /// Commit scratch for `aux_hidden_fusion` + Own-SWA commit
    cs: CommitScratch,

    pub fn init(a: Allocator, device: mtl.Device, dc: DSpine2Config, slots: u32) !Context {
        const rings = try a.alloc(mtl.Buffer, dc.num_stages);
        errdefer a.free(rings);
        var made: usize = 0;
        errdefer for (rings[0..made]) |r| r.deinit();
        const ring_bytes = @as(usize, slots) * dc.sliding_window * dc.head_dim * 2;
        for (rings) |*r| {
            r.* = try device.buffer(@max(ring_bytes, 256), mtl.ResourceOptions.shared);
            @memset(r.contents()[0..@max(ring_bytes, 256)], 0);
            made += 1;
        }
        const ph_bytes = @as(usize, slots) * dc.hidden_size * 2;
        const prev_h = try device.buffer(@max(ph_bytes, 256), mtl.ResourceOptions.shared);
        errdefer prev_h.deinit();
        @memset(prev_h.contents()[0..@max(ph_bytes, 256)], 0);

        const sp_count = @as(usize, slots) * dc.sparse_topk;
        const sp_buf = try device.buffer(@max(sp_count * 4, 256), mtl.ResourceOptions.shared);
        errdefer sp_buf.deinit();
        @memset(sp_buf.slice(i32, sp_count), -1);

        const runs = try a.alloc(plan_.Run, slots);
        errdefer a.free(runs);
        @memset(runs, .{});

        const cs = try CommitScratch.init(device, &dc);
        return .{
            .a = a,
            .dc = dc,
            .slots = slots,
            .own_swa_rings = rings,
            .anchor_prev_hidden = prev_h,
            .anchor_sparse_slots = sp_buf,
            .runs = runs,
            .cs = cs,
        };
    }

    pub fn deinit(cx: *Context) void {
        cx.cs.deinit();
        cx.a.free(cx.runs);
        cx.anchor_sparse_slots.deinit();
        cx.anchor_prev_hidden.deinit();
        for (cx.own_swa_rings) |r| r.deinit();
        cx.a.free(cx.own_swa_rings);
    }

    pub fn reset(cx: *Context, slot: u32) void {
        if (slot >= cx.slots) return;
        cx.runs[slot] = .{};
        const H: usize = cx.dc.hidden_size;
        @memset((cx.anchor_prev_hidden.contents() + @as(usize, slot) * H * 2)[0 .. H * 2], 0);
        const K: usize = cx.dc.sparse_topk;
        const sp = cx.anchor_sparse_slots.slice(i32, @as(usize, cx.slots) * K);
        @memset(sp[@as(usize, slot) * K ..][0..K], -1);
    }

    pub fn appendBuffers(cx: *const Context, a: Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (cx.own_swa_rings) |r| try out.append(a, r);
        try out.appendSlice(a, &.{ cx.anchor_prev_hidden, cx.anchor_sparse_slots, cx.cs.buf });
    }

    /// Encode `aux_hidden_fusion([L21, L37, L38, L39] -> L40)` over `keep` rows into `cs.fused`,
    /// returning `cs.fused` (or `l40_at` when `aux_fusion` is disabled).
    pub fn encodeAuxFusion(
        cx: *Context,
        e: mtl.ComputeEncoder,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        taps_at: Ref,
        l40_at: Ref,
        keep: u32,
    ) !Ref {
        const af = w.aux_fusion orelse return l40_at;
        const gp = &p.glue;
        const H: u32 = cx.dc.hidden_size;
        const NA: u32 = af.num_aux;
        var same_arena = NA <= 8;
        const arena = af.l40_norm.buf;
        if (same_arena) {
            for (0..NA) |ai| {
                if (af.aux_norms[ai].buf.id != arena.id) {
                    same_arena = false;
                    break;
                }
            }
        }
        if (same_arena) {
            var args: dp.AuxConcatNormArgs = .{
                .rows = keep,
                .num_aux = NA,
                .hidden = H,
                .eps = cx.dc.rms_norm_eps,
            };
            for (0..NA) |ai| args.norm_byte_offs[ai] = af.aux_norms[ai].off;
            args.norm_byte_offs[NA] = af.l40_norm.off;
            dp.encodeAuxConcatNorm(dsp, e, taps_at, l40_at, .{ .buf = arena, .off = 0 }, cx.cs.aux_cat, cx.cs.l40_n, args);
        } else {
            for (0..NA) |ai| {
                for (0..keep) |r| {
                    const src_r: Ref = .{ .buf = taps_at.buf, .off = taps_at.off + (r * NA + ai) * H * 2 };
                    const dst_r: Ref = .{ .buf = cx.cs.aux_cat.buf, .off = cx.cs.aux_cat.off + (r * NA + ai) * H * 2 };
                    glue.rmsnorm(gp, e, src_r, af.aux_norms[ai], dst_r, 1, H, cx.dc.rms_norm_eps);
                }
            }
            glue.rmsnorm(gp, e, l40_at, af.l40_norm, cx.cs.l40_n, keep, H, cx.dc.rms_norm_eps);
        }
        e.barrier();
        try linDense(p, e, cx.cs.aux_cat, af.down, af.down_fp8, cx.cs.a_lat, keep, NA * H, af.rank);
        try linDense(p, e, cx.cs.l40_n, af.gate_w, af.gate_w_fp8, cx.cs.g_lat, keep, H, af.rank);
        e.barrier();
        dp.encodeAuxGateSilu(dsp, e, cx.cs.a_lat, cx.cs.g_lat, af.gate_b, cx.cs.prod, .{ .rows = keep, .rank = af.rank });
        e.barrier();
        try linDense(p, e, cx.cs.prod, af.up, af.up_fp8, cx.cs.up_out, keep, af.rank, H);
        e.barrier();
        dp.encodeBf16ScaleAdd(dsp, e, l40_at, cx.cs.up_out, cx.cs.fused, keep * H, 1.0);
        e.barrier();
        return cx.cs.fused;
    }

    /// Encode commit of `n` committed rows (indices `row0 .. row0 + n` inside `taps_buf`, `l40_buf`,
    /// `sel_l32`, `sel_l36`) landing at positions `start .. start + n` for `slot`:
    ///   1. `aux_hidden_fusion([L21, L37, L38, L39] -> L40)` -> `fused_hidden`
    ///   2. Store `fused_hidden[n - 1]` into `anchor_prev_hidden[slot]`
    ///   3. Run `union_l32_l36(sel_l36[n - 1], sel_l32[n - 1])` -> `anchor_sparse_slots[slot]`
    ///   4. Commit Hybrid Own-SWA-128 residual (`target_L(37+s) + own_swa[s]`) into `own_swa_rings[s]`!
    pub fn encodeCommit(
        cx: *Context,
        e: mtl.ComputeEncoder,
        c: *const Config,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        tables: *const rope.Tables,
        target_kv: *const kv.Slot,
        slot: u32,
        start: u64,
        taps_ref: Ref,
        l40_ref: Ref,
        sel_l32_ref: Ref,
        sel_l36_ref: Ref,
        n: u32,
    ) !void {
        if (n == 0 or slot >= cx.slots) return;
        const gp = &p.glue;
        const keep: u32 = @min(n, cx.dc.sliding_window);
        const skip: u32 = n - keep;
        const H: u32 = cx.dc.hidden_size;
        const D: u32 = cx.dc.head_dim;
        const NA: u32 = @intCast(cx.dc.target_layer_ids.len);
        const stride_taps = @as(usize, NA) * H * 2;
        const taps_at: Ref = .{ .buf = taps_ref.buf, .off = taps_ref.off + @as(usize, skip) * stride_taps };
        const l40_at: Ref = .{ .buf = l40_ref.buf, .off = l40_ref.off + @as(usize, skip) * H * 2 };

        // Write positions for committed rows into cs.pos
        const pos_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (cx.cs.pos.buf.contents() + cx.cs.pos.off)[0 .. @as(usize, keep) * 4]));
        for (0..keep) |r| pos_slice[r] = @intCast(start + skip + r);

        // 1. AuxHiddenFusion: [L21, L37, L38, L39] -> L40 -> cs.fused [keep, H]
        const fused_src = try cx.encodeAuxFusion(e, p, dsp, w, taps_at, l40_at, keep);

        // 2. Copy last committed row's fused_hidden into anchor_prev_hidden[slot]
        const last_fused: Ref = .{ .buf = fused_src.buf, .off = fused_src.off + @as(usize, keep - 1) * H * 2 };
        const dst_prev: Ref = .{ .buf = cx.anchor_prev_hidden, .off = @as(usize, slot) * H * 2 };
        dp.encodeBf16ScaleAdd(dsp, e, last_fused, last_fused, dst_prev, H, 0.0);

        // 3. union_l32_l36 for the last committed row -> anchor_sparse_slots[slot]
        const last_row_off = @as(usize, n - 1) * pipelines.attn.max_selected * 4;
        const s36_last: Ref = .{ .buf = sel_l36_ref.buf, .off = sel_l36_ref.off + last_row_off };
        const s32_last: Ref = .{ .buf = sel_l32_ref.buf, .off = sel_l32_ref.off + last_row_off };
        const dst_sp: Ref = .{ .buf = cx.anchor_sparse_slots, .off = @as(usize, slot) * cx.dc.sparse_topk * 4 };
        dp.encodeUnionL32L36(dsp, e, s36_last, s32_last, dst_sp, .{
            .rows = 1,
            .base_k = pipelines.attn.max_selected,
            .aux_k = if (cx.dc.multi_index == .union_l32_l36) pipelines.attn.max_selected else 0,
            .out_k = cx.dc.sparse_topk,
        });

        // 4. Hybrid Own-SWA-128 residual commit for all stages (parallelized across stages using per-stage scratch!)
        if (cx.dc.hybrid_swa != .none) {
            const win_slots = kv.windowSlots(c);
            const cs_ref: Ref = .{ .buf = tables.compressed };
            const mode_u32: u32 = if (cx.dc.hybrid_swa == .residual) 1 else 2;
            if (cx.dc.num_stages <= cx.cs.swa_stages) {
                for (0..cx.dc.num_stages) |st| {
                    glue.rmsnorm(gp, e, fused_src, w.swa[st].in_norm, cx.cs.swa_in[st], keep, H, cx.dc.rms_norm_eps);
                }
                e.barrier();
                for (0..cx.dc.num_stages) |st| {
                    try glue.mv(gp, e, cx.cs.swa_in[st], w.swa[st].wkv, cx.cs.swa_k[st], keep, H, D, false);
                }
                e.barrier();
                for (0..cx.dc.num_stages) |st| {
                    const sw = w.swa[st];
                    const tgt_layer = cx.dc.window_kv_layers.items()[st];
                    const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
                    dp.encodeSwaCommit(dsp, e, cx.cs.swa_k[st], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, .{
                        .rows = keep,
                        .head_dim = D,
                        .rope_dim = cx.dc.rope_dim,
                        .tgt_win_slots = win_slots,
                        .own_window = cx.dc.sliding_window,
                        .own_slot_base = slot * cx.dc.sliding_window,
                        .mode = mode_u32,
                        .positions = @intCast(tables.positions),
                        .eps = cx.dc.rms_norm_eps,
                    });
                }
                e.barrier();
            } else {
                for (0..cx.dc.num_stages) |st| {
                    const sw = w.swa[st];
                    const tgt_layer = cx.dc.window_kv_layers.items()[st];
                    const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
                    glue.rmsnorm(gp, e, fused_src, sw.in_norm, cx.cs.swa_in[0], keep, H, cx.dc.rms_norm_eps);
                    e.barrier();
                    try glue.mv(gp, e, cx.cs.swa_in[0], sw.wkv, cx.cs.swa_k[0], keep, H, D, false);
                    e.barrier();
                    dp.encodeSwaCommit(dsp, e, cx.cs.swa_k[0], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, .{
                        .rows = keep,
                        .head_dim = D,
                        .rope_dim = cx.dc.rope_dim,
                        .tgt_win_slots = win_slots,
                        .own_window = cx.dc.sliding_window,
                        .own_slot_base = slot * cx.dc.sliding_window,
                        .mode = mode_u32,
                        .positions = @intCast(tables.positions),
                        .eps = cx.dc.rms_norm_eps,
                    });
                    e.barrier();
                }
            }
        }

        cx.runs[slot].land(start + skip, keep);
    }

    /// Dynamic behind-verify commit Phase A (prep): runs `aux_hidden_fusion` (concurrent with an
    /// already-encoded `picks.encodeRows` on the same concurrent encoder!) and then `early_accept`,
    /// returning `fused_src` ready for Phase B (`union_l32_l36_dyn` + parallel SWA commit waves).
    pub fn encodeCommitDynamicPrep(
        cx: *Context,
        e: mtl.ComputeEncoder,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        full_embed: Ref,
        slot: u32,
        start: u64,
        taps_ref: Ref,
        l40_ref: Ref,
        tokens_ref: Ref,
        picks_ref: Ref,
        result_ref: Ref,
        anc_pos_ref: Ref,
        anc_ids_ref: Ref,
        pos_rows_ref: Ref,
        attn_ask_ref: Ref,
        pick_ask_ref: Ref,
        raw_embeds_ref: Ref,
        db_prev_h_ref: Ref,
        accept_args: dp.EarlyAcceptArgs,
    ) !Ref {
        const n = accept_args.n;
        if (n == 0 or n > cx.dc.sliding_window or slot >= cx.slots) return error.BadRows;
        const H: u32 = cx.dc.hidden_size;

        // Write positions for all `n` candidate verify rows into cs.pos
        const pos_slice: []i32 = @alignCast(std.mem.bytesAsSlice(i32, (cx.cs.pos.buf.contents() + cx.cs.pos.off)[0 .. @as(usize, n) * 4]));
        for (0..n) |r| pos_slice[r] = @intCast(start + r);

        // 1. AuxHiddenFusion over all `n` verify rows (overlaps with preceding `picks.encodeRows`!)
        const fused_src = try cx.encodeAuxFusion(e, p, dsp, w, taps_ref, l40_ref, n);
        // When aux_fusion is disabled, encodeAuxFusion emits no barrier; ensure picks completed before early_accept.
        if (w.aux_fusion == null) e.barrier();

        // 2. Dynamic GPU accept + draft staging (also copies `fused_src[acc]` to `anchor_prev_hidden[slot]` & `db_prev_h`)
        const dst_prev: Ref = .{ .buf = cx.anchor_prev_hidden, .off = @as(usize, slot) * H * 2 };
        dp.encodeEarlyAccept(
            dsp,
            e,
            tokens_ref,
            picks_ref,
            full_embed,
            fused_src,
            result_ref,
            anc_pos_ref,
            anc_ids_ref,
            pos_rows_ref,
            attn_ask_ref,
            pick_ask_ref,
            raw_embeds_ref,
            dst_prev,
            db_prev_h_ref,
            accept_args,
        );
        e.barrier();
        return fused_src;
    }

    pub fn parallelSwaEnabled(cx: *const Context) bool {
        return cx.dc.hybrid_swa != .none and cx.dc.num_stages <= cx.cs.swa_stages;
    }

    /// Dynamic commit Phase B Wave 1 (overlaps with Entry `concat_eh_norm`):
    /// `union_l32_l36_dyn` + parallel SWA `in_norm` for all stages.
    pub fn encodeCommitTailWave1(
        cx: *const Context,
        e: mtl.ComputeEncoder,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        slot: u32,
        n: u32,
        fused_src: Ref,
        sel_l32_ref: Ref,
        sel_l36_ref: Ref,
        db_glob_slots_ref: Ref,
        result_ref: Ref,
    ) void {
        const dst_sp: Ref = .{ .buf = cx.anchor_sparse_slots, .off = @as(usize, slot) * cx.dc.sparse_topk * 4 };
        dp.encodeUnionL32L36Dyn(dsp, e, sel_l36_ref, sel_l32_ref, dst_sp, db_glob_slots_ref, result_ref, .{
            .rows = 1,
            .base_k = pipelines.attn.max_selected,
            .aux_k = if (cx.dc.multi_index == .union_l32_l36) pipelines.attn.max_selected else 0,
            .out_k = cx.dc.sparse_topk,
        });
        if (cx.parallelSwaEnabled()) {
            const H: u32 = cx.dc.hidden_size;
            for (0..cx.dc.num_stages) |st| {
                glue.rmsnorm(&p.glue, e, fused_src, w.swa[st].in_norm, cx.cs.swa_in[st], n, H, cx.dc.rms_norm_eps);
            }
        }
    }

    /// Dynamic commit Phase B Wave 2 (overlaps with Entry `mtp_eh_proj` + `ctx_down`):
    /// parallel SWA `wkv` GEMMs for all stages.
    pub fn encodeCommitTailWave2(
        cx: *const Context,
        e: mtl.ComputeEncoder,
        p: *const pipelines.Pipelines,
        w: *const dw.Weights,
        n: u32,
    ) !void {
        if (!cx.parallelSwaEnabled()) return;
        const H: u32 = cx.dc.hidden_size;
        const D: u32 = cx.dc.head_dim;
        for (0..cx.dc.num_stages) |st| {
            try glue.mv(&p.glue, e, cx.cs.swa_in[st], w.swa[st].wkv, cx.cs.swa_k[st], n, H, D, false);
        }
    }

    /// Dynamic commit Phase B Wave 3 (overlaps with Entry `silu` + `entry_slot0_rms`):
    /// parallel SWA `swa_commit_dyn` for all stages (or serial fallback when `num_stages > max_swa_stages`).
    pub fn encodeCommitTailWave3(
        cx: *const Context,
        e: mtl.ComputeEncoder,
        c: *const Config,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        tables: *const rope.Tables,
        target_kv: *const kv.Slot,
        slot: u32,
        n: u32,
        fused_src: Ref,
        result_ref: Ref,
    ) !void {
        if (cx.dc.hybrid_swa == .none) return;
        const H: u32 = cx.dc.hidden_size;
        const D: u32 = cx.dc.head_dim;
        const win_slots = kv.windowSlots(c);
        const cs_ref: Ref = .{ .buf = tables.compressed };
        const mode_u32: u32 = if (cx.dc.hybrid_swa == .residual) 1 else 2;
        if (cx.parallelSwaEnabled()) {
            for (0..cx.dc.num_stages) |st| {
                const sw = w.swa[st];
                const tgt_layer = cx.dc.window_kv_layers.items()[st];
                const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
                dp.encodeSwaCommitDyn(dsp, e, cx.cs.swa_k[st], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, result_ref, .{
                    .rows = n,
                    .head_dim = D,
                    .rope_dim = cx.dc.rope_dim,
                    .tgt_win_slots = win_slots,
                    .own_window = cx.dc.sliding_window,
                    .own_slot_base = slot * cx.dc.sliding_window,
                    .mode = mode_u32,
                    .positions = @intCast(tables.positions),
                    .eps = cx.dc.rms_norm_eps,
                });
            }
        } else {
            for (0..cx.dc.num_stages) |st| {
                const sw = w.swa[st];
                const tgt_layer = cx.dc.window_kv_layers.items()[st];
                const tgt_win: Ref = .{ .buf = target_kv.regions[tgt_layer].window };
                glue.rmsnorm(&p.glue, e, fused_src, sw.in_norm, cx.cs.swa_in[0], n, H, cx.dc.rms_norm_eps);
                e.barrier();
                try glue.mv(&p.glue, e, cx.cs.swa_in[0], sw.wkv, cx.cs.swa_k[0], n, H, D, false);
                e.barrier();
                dp.encodeSwaCommitDyn(dsp, e, cx.cs.swa_k[0], sw.kv_norm, sw.gate orelse sw.kv_norm, cs_ref, cx.cs.pos, tgt_win, .{ .buf = cx.own_swa_rings[st] }, result_ref, .{
                    .rows = n,
                    .head_dim = D,
                    .rope_dim = cx.dc.rope_dim,
                    .tgt_win_slots = win_slots,
                    .own_window = cx.dc.sliding_window,
                    .own_slot_base = slot * cx.dc.sliding_window,
                    .mode = mode_u32,
                    .positions = @intCast(tables.positions),
                    .eps = cx.dc.rms_norm_eps,
                });
                e.barrier();
            }
        }
    }

    /// Dynamic behind-verify commit (standalone convenience combining Prep + Tail waves).
    pub fn encodeCommitDynamic(
        cx: *Context,
        e: mtl.ComputeEncoder,
        c: *const Config,
        p: *const pipelines.Pipelines,
        dsp: *const dp.Pipelines,
        w: *const dw.Weights,
        tables: *const rope.Tables,
        target_kv: *const kv.Slot,
        full_embed: Ref,
        slot: u32,
        start: u64,
        taps_ref: Ref,
        l40_ref: Ref,
        sel_l32_ref: Ref,
        sel_l36_ref: Ref,
        tokens_ref: Ref,
        picks_ref: Ref,
        result_ref: Ref,
        anc_pos_ref: Ref,
        anc_ids_ref: Ref,
        pos_rows_ref: Ref,
        attn_ask_ref: Ref,
        pick_ask_ref: Ref,
        raw_embeds_ref: Ref,
        db_prev_h_ref: Ref,
        db_glob_slots_ref: Ref,
        accept_args: dp.EarlyAcceptArgs,
    ) !void {
        const n = accept_args.n;
        const fused_src = try cx.encodeCommitDynamicPrep(
            e,
            p,
            dsp,
            w,
            full_embed,
            slot,
            start,
            taps_ref,
            l40_ref,
            tokens_ref,
            picks_ref,
            result_ref,
            anc_pos_ref,
            anc_ids_ref,
            pos_rows_ref,
            attn_ask_ref,
            pick_ask_ref,
            raw_embeds_ref,
            db_prev_h_ref,
            accept_args,
        );
        cx.encodeCommitTailWave1(e, p, dsp, w, slot, n, fused_src, sel_l32_ref, sel_l36_ref, db_glob_slots_ref, result_ref);
        e.barrier();
        if (cx.parallelSwaEnabled()) {
            try cx.encodeCommitTailWave2(e, p, w, n);
            e.barrier();
        }
        try cx.encodeCommitTailWave3(e, c, p, dsp, w, tables, target_kv, slot, n, fused_src, result_ref);
        if (cx.parallelSwaEnabled()) e.barrier();
    }
};
