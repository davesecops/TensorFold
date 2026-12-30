//! Engram prompt pass encoding and host-layer lookup helpers for DeepSeek-V4.1 Metal.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const forward = @import("forward.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const pb = @import("prompt_bufs.zig");
const pl = @import("prompt_layer.zig");

const Config = host.config.Config;
const Ref = ctx_.Ref;
const eng = pipelines.engram;
const cv = ctx_.cv;
const plus = ctx_.plus;

/// forward.zig's step (bf16 rows in, from act_quant), wkv on the prompt MMA, into chunk rows [r0, r0 + rows).
pub fn encode(b: *const pb.Bufs, x: *const pl.Px, e: mtl.ComputeEncoder, l: *const weights.Layer, li: usize, streams: Ref, r0: u32, rows: u32) !void {
    const w = l.engram orelse return error.EngramWeightsMissing;
    const ep = &x.p.engram;
    const call = forward.engramCall(x.c, rows);
    // a TFQ pack's wkv is a trellis group, its dense sibling bf16, the release's an FP8 projection
    const x3: ?weights.X3Matrix = if (l.x3) |*m| m.m.engram_wkv else null;
    const bf16: ?weights.DenseHalf = if (l.x3 != null) w.wkv_bf16 else null;
    if (l.x3 != null and x3 == null and bf16 == null) return error.EngramWeightsMissing;
    if (x3 != null and bf16 != null) return error.BadEngramShape;
    if ((x3 != null or bf16 != null) and (w.wkv.n != 0 or w.wkv.k != 0)) return error.BadEngramShape;
    const kn = if (x3) |v| [2]usize{ v.k, v.n } else if (bf16) |v| [2]usize{ v.k, v.n } else [2]usize{ w.wkv.k, w.wkv.n };
    if (kn[0] != call.cols * eng.head or kn[1] != call.n) return error.BadEngramShape;
    const st = plus(streams, @as(usize, r0) * 8 * x.c.hidden);
    try eng.encodeAq(ep, e, cv(eng.Ref, plus(b.rows[li], @as(usize, r0) * kn[0] * 2)), cv(eng.Ref, b.emb), call);
    e.barrier();
    if (x3) |v| {
        try x.x3Proj(e, v, b.emb, b.ekv, rows, false);
    } else if (bf16) |v| {
        try x.mv(e, b.emb, v.w, b.ekv, rows, v.k, v.n, false);
    } else try x.proj(e, b.emb, w.wkv, b.ekv, rows);
    e.barrier();
    try eng.encodeGate(ep, e, cv(eng.Ref, st), cv(eng.Ref, b.ekv), cv(eng.Ref, w.q), cv(eng.Ref, w.k), cv(eng.Ref, plus(b.mask, r0)), cv(eng.Ref, b.gate), call);
    e.barrier();
    try eng.encodeAdd(ep, e, cv(eng.Ref, st), cv(eng.Ref, b.ekv), cv(eng.Ref, b.gate), cv(eng.Ref, st), call);
    e.barrier();
}

/// The Engram layer the encoder meets first (its reads start before the first commit).
pub fn firstEngram(c: *const Config) usize {
    return std.mem.indexOfMin(u32, c.engram_layers.items());
}

/// The host's index of the config's Engram layer index `li`.
pub fn hostIndex(l: forward.Lookup, c: *const Config, li: usize) ?usize {
    return std.mem.indexOfScalar(u32, l.host.layer_ids, c.engram_layers.items()[li]);
}

/// Host layer index `hl`'s ids of set `set`'s first `n` rows.
pub fn ixOf(ix: []i64, chunk: u32, c: *const Config, set: usize, hl: usize, n: u32) []i64 {
    const per = @as(usize, chunk) * c.hashCols();
    return ix[(set * c.engram_layers.len + hl) * per ..][0 .. @as(usize, n) * c.hashCols()];
}

/// Set `set`'s Engram rows' ids of every layer for the chunk [a, b), one hash pass.
pub fn hashRows(ix: []i64, chunk: u32, c: *const Config, lookup: ?forward.Lookup, hist: []const u32, a: u32, b: u32, set: usize) !void {
    const l = lookup orelse return error.EngramLookupMissing;
    const L = c.engram_layers.len;
    if (l.host.layer_ids.len != L) return error.EngramLayers;
    var outs: [host.engram_host.max_layers][]i64 = undefined;
    for (outs[0..L], 0..) |*o, hl| o.* = ixOf(ix, chunk, c, set, hl, b - a);
    const hs = ix[(2 + set) * @as(usize, chunk) * L * c.hashCols() ..][0 .. @as(usize, b - a) * L * c.hashCols()];
    try l.host.shardIndexAll(hist[a..b], hist[a -| (c.engram_max_ngram - 1)..a], 0, 1, hs, outs[0..L]);
}

/// Starts reading Engram layer index `li`'s rows of set `set`'s rows [r0, r1); a failure is only logged.
pub fn issue(ix: []i64, chunk: u32, c: *const Config, lookup: ?forward.Lookup, set: usize, li: usize, r0: u32, r1: u32) void {
    const l = lookup orelse return;
    const s = l.source orelse return;
    const hl = hostIndex(l, c, li) orelse return;
    const C = c.hashCols();
    s.vtable.issue(s.ptr, hl, ixOf(ix, chunk, c, set, hl, r1)[r0 * C ..]) catch |e| if (!@import("builtin").is_test) std.log.scoped(.dsv41).warn("engram: prefetch of layer {d} failed ({t})", .{ c.engram_layers.items()[li], e });
}

/// Engram layer index `li`'s rows of set `set`'s rows [r0, r1) (their ids from `hashRows`) into the set.
pub fn engramRows(b: *const pb.Bufs, ix: []i64, chunk: u32, c: *const Config, lookup: ?forward.Lookup, set: usize, li: usize, r0: u32, r1: u32) !void {
    const l = lookup orelse return error.EngramLookupMissing;
    const K = c.hashCols() * c.engram_head_dim;
    const all: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b.bytes(b.sets[set].rows[li], 2 * @as(usize, r1) * K)));
    const out = all[r0 * K ..];
    const hl = hostIndex(l, c, li) orelse return error.NotEngram;
    const idx = ixOf(ix, chunk, c, set, hl, r1)[r0 * c.hashCols() ..];
    const s = l.source orelse return host.engram_host.indexRows(idx, c.engram_head_dim, out);
    try s.vtable.rows(s.ptr, hl, idx, c.engram_head_dim, out);
}

/// After the decoder waits, copy the final row's rounded taps between the two shared buffers.
pub fn publishTaps(c: *const Config, d: u32, taps: u32, all: []const u16, slot_taps_opt: ?mtl.Buffer) void {
    const targets = c.dspark_targets.items();
    if (taps == 0 or targets.len == 0) return;
    const width = targets.len * c.hidden;
    const last = all[all.len - width ..];
    const slot_taps = slot_taps_opt orelse return;
    const dst = slot_taps.slice(u16, width);
    for (targets, 0..) |layer, t| {
        if (layer < d or layer >= c.layers or std.mem.indexOfScalar(u32, targets[0..t], layer) != null) continue;
        const col = t * c.hidden;
        @memcpy(dst[col..][0..c.hidden], last[col..][0..c.hidden]);
    }
}

/// Tail decoder's optional DSpine2 L40 capture and final-norm + LM-head logits launch.
pub fn encodeDecoderTail(
    x: *const pl.Px,
    env: anytype,
    bb: *const pb.Bufs,
    slot: *const @import("kv.zig").Slot,
    ch: *@import("prompt_chunk.zig").Chunk,
    d: u32,
    taps: u32,
    head: u32,
    a: u32,
    b: u32,
    n: u32,
) !void {
    const c = env.c;
    const H = c.hidden;
    const last = (c.layers - d) % 2;
    const cl = @import("calls.zig");
    const g = pipelines.glue;
    if (slot.dspine2_l40) |l40_dst| {
        const t0 = @max(a, n - taps);
        if (t0 < b) {
            try ch.room(env.queue);
            const mark_ds2 = ch.used();
            const l40_at = plus(ctx_.whole(l40_dst), @as(usize, t0 - (n - taps)) * H * 2);
            cl.hcpre(env.p, ch.e, x.at(bb.streams[last], t0, 8 * H), x.at(bb.pres[last], t0, 16), bb.hf, b - t0, H);
            ch.e.barrier();
            g.rmsnorm(&env.p.glue, ch.e, bb.hf, env.model.top.norm, l40_at, b - t0, H, c.eps);
            ch.e.barrier();
            ch.spent(mark_ds2);
        }
    }
    const h0 = @max(a, n - head);
    if (h0 < b) {
        try ch.room(env.queue);
        const mark = ch.used();
        const hr = plus(bb.hf, @as(usize, h0 - (n - head)) * H * 2);
        const hn = plus(bb.hfn, @as(usize, h0 - (n - head)) * H * 2);
        const lg = plus(bb.logits, @as(usize, h0 - (n - head)) * c.vocab * 4);
        cl.hcpre(env.p, ch.e, x.at(bb.streams[last], h0, 8 * H), x.at(bb.pres[last], h0, 16), hr, b - h0, H);
        ch.e.barrier();
        g.rmsnorm(&env.p.glue, ch.e, hr, env.model.top.norm, hn, b - h0, H, c.eps);
        ch.e.barrier();
        if (env.model.top.head_x3) |m| {
            try x.x3Proj(ch.e, m, hn, lg, b - h0, true);
        } else if (env.model.top.quant_head) |h| {
            try h.encode(ch.e, hn, lg, b - h0);
        } else if (env.model.top.head_lbf11 != null and env.p.lbf11 != null and (b - h0) <= 8) {
            env.p.lbf11.?.encode(ch.e, hn.buf, hn.off, env.model.top.head_lbf11.?, lg.buf, lg.off, b - h0, H, c.vocab, 0, 0, 1, true, false);
        } else try g.mv(&env.p.glue, ch.e, hn, env.model.top.head, lg, b - h0, H, c.vocab, true);
        ch.e.barrier();
        ch.spent(mark);
    }
}
