//! A layer's CSA2 attention for one launch's rows, in model.py's order: q and window KV, compressor, indexer, output.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const indexer = @import("indexer.zig");
const segs_ = @import("segs.zig");
const each = @import("attn_segs.zig");
const kv = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const g = pipelines.glue;
const cp = pipelines.compress;
const f = pipelines.fused;
const attn = pipelines.attn;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;

/// hn and hq [rows][hidden] to aout [rows][hidden]: q, window key, compressor and indexer in barrier-separated waves.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    return encodeWithFin(x, e, w, null);
}

/// `encode` with an optional pending attention hc mix finish that rides concurrently in the q_norm/kv wave.
pub fn encodeWithFin(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const l = w.layer;
    const D = c.head_dim;
    const pos = x.meta(Meta.pos);
    const table = x.table(l);
    const ratio = c.compressRatio(l);
    const kv_src = ratio > 0 and c.isKvSource(l);
    const ix_src = ratio > 0 and c.isIndexSource(l);
    var buf: [pipelines.max_rows]Ctx = undefined;
    const segs = x.parts(&buf);
    // rows of several slots: each slot-bound stage is one dispatch over the layer's slot table
    const tab: ?Ref = if (segs_.many(x)) try segs_.table(x, l) else null;
    // every reader of hq and hn: wq_a, wkv, the compressor's linears, the index weights
    var batched = false;
    if (batchable(x)) {
        if (w.x3) |*xm| {
            const x3_comp = xm.m.comp_wkv != null and (ratio == 1 or xm.m.comp_wgate != null);
            const bf16_comp = xm.m.comp_wkv == null and (ratio == 1 or xm.m.comp_wgate == null);
            if (!kv_src or x3_comp or bf16_comp) {
                var wave: [4]ctx_.Ctx.Wave = undefined;
                var wn: usize = 0;
                wave[wn] = .{ .m = xm.m.wq_a, .in = s.hq, .out = s.qa };
                wn += 1;
                wave[wn] = .{ .m = xm.m.wkv, .in = s.hq, .out = s.kv };
                wn += 1;
                if (kv_src and x3_comp) {
                    const cw = xm.m.comp_wkv.?;
                    if (ratio == 1) {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.lat };
                        wn += 1;
                    } else {
                        wave[wn] = .{ .m = cw, .in = s.hn, .out = s.cf, .f32_out = true };
                        wn += 1;
                        wave[wn] = .{ .m = xm.m.comp_wgate.?, .in = s.hn, .out = s.cg, .f32_out = true };
                        wn += 1;
                    }
                }
                if (kv_src and bf16_comp) try compressIn(x, e, w, ratio);
                try x.x3ProjWaveBatch(e, wave[0..wn], false);
                batched = true;
            }
        }
    }
    if (!batched) {
        if (x.p.fp8_dec != null and w.x3 == null) {
            try x.projDual(e, s.hq, ctx_.fp8Of(w, .wq_a) orelse return error.MissingProjection, s.qa, ctx_.fp8Of(w, .wkv) orelse return error.MissingProjection, s.kv);
        } else {
            try x.linWave(e, s.hq, w, .wq_a, s.qa);
            try x.linWave(e, s.hq, w, .wkv, s.kv);
        }
        if (kv_src) try compressIn(x, e, w, ratio);
    }
    if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
    e.barrier();
    // q_norm; the window key (kv_norm, RoPE, act_quant) into both mirror slots of the ring; the ratio-2 pool
    if (x.p.decode_fused != null and c.q_lora <= 1280 and c.q_lora % 32 == 0 and D == 512 and (tab != null or segs.len == 1)) {
        if (tab) |t| each.normqKv(x, e, w, t) else {
            const px = &segs[0];
            const nk: pipelines.decode_fused.NormKv = .{
                .qa = s.qa,
                .qw = w.q_norm,
                .qr = s.qr,
                .qrq = s.qrq,
                .kv = px.row(s.kv, D * 2),
                .kvw = w.kv_norm,
                .kvn = px.row(s.kvn, D * 2),
                .kvr = px.row(s.kvr, D * 2),
                .kvq = px.row(s.kvq, D * 2),
                .win = .{ .buf = px.slot.regions[l].window },
                .pos = px.meta(Meta.pos),
                .table = table,
                .dest = px.metaRow(Meta.wdest, 2),
                .reps = 2,
            };
            pipelines.decode_fused.normqKv(&x.p.decode_fused.?, e, nk, R, c.q_lora, D, c.eps);
        }
    } else {
        try f.normq(&x.p.fused, e, cv(f.Ref, s.qa), cv(f.Ref, w.q_norm), cv(f.Ref, s.qr), cv(f.Ref, s.qrq), R, c.q_lora, c.eps);
        if (tab) |t| try each.kv(x, e, w, t) else for (segs) |*px| {
            const region = &px.slot.regions[l];
            const k: f.Kv = .{
                .kv = cv(f.Ref, px.row(s.kv, D * 2)),
                .w = cv(f.Ref, w.kv_norm),
                .kvn = cv(f.Ref, px.row(s.kvn, D * 2)),
                .kvr = cv(f.Ref, px.row(s.kvr, D * 2)),
                .kvq = cv(f.Ref, px.row(s.kvq, D * 2)),
                .ring = .{ .buf = region.window },
                .pos = cv(f.Ref, px.meta(Meta.pos)),
                .table = cv(f.Ref, table),
                .dest = cv(f.Ref, px.metaRow(Meta.wdest, 2)),
                .reps = 2,
            };
            try f.kv(&x.p.fused, e, k, px.rows, D, c.eps);
        }
    }
    if (kv_src and ratio != 1) {
        if (tab) |t| each.pool(x, e, t) else pool(x, e, w, segs);
    }
    e.barrier();
    if (fin) |m| f.mixFinish(&x.p.fused, e, m, R);
    // wq_b (+ ix_wq_b) by `proj`, then RoPE: the fused FP8 kernels' trees change with the row count (#11182)
    const cpos = x.byRatio(Meta.cpos, if (ratio > 0) ratio else 1);
    if (ix_src and x.p.fp8_dec != null and w.x3 == null) {
        try x.projDual(e, s.qrq, ctx_.fp8Of(w, .wq_b) orelse return error.MissingProjection, s.q, ctx_.fp8Of(w, .ix_wq_b) orelse return error.MissingProjection, s.ixq);
    } else if (if (ix_src) qrqWave(x, w) else null) |wave| {
        try x.x3ProjWaveBatch(e, &wave, false);
    } else if (ix_src and w.x3 != null and x.p.x3 != null and x.p.x3.?.apple9_fast) {
        const m = &w.x3.?.m;
        try x.x3ProjWaveBatch(e, &.{
            .{ .m = m.wq_b, .in = s.qrq, .out = s.q },
            .{ .m = m.ix_wq_b orelse return error.MissingProjection, .in = s.qrq, .out = s.ixq },
        }, false);
    } else {
        try x.linWave(e, s.qrq, w, .wq_b, s.q);
        if (ix_src) try x.linWave(e, s.qrq, w, .ix_wq_b, s.ixq);
    }
    if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
    e.barrier();
    const fuse = x.p.fused.fused_attn;
    const fuse_actq = fuse and x.p.attn.decodeNax() == null and x.p.attn.sgmm_pipes == null and c.o_groups > 0 and c.heads % c.o_groups == 0 and (segs.len == 1 or tab != null);
    const nvfp4_cap = D == 512 and x.p.attn.decodeNax() == null and x.p.attn.sgmm_pipes == null and x.p.attn.nvfp4Active(c.heads, R);
    const nvfp4_on = segs.len == 1 and tab == null and nvfp4_cap;
    const positions: u32 = @intCast(x.tables.positions);
    // RoPE on each head's last 64 dims, the index queries' RoPE; the latent's index key and its RoPE
    if (fuse) {
        try f.ropeTail(&x.p.fused, e, cv(f.Ref, s.q), cv(f.Ref, pos), cv(f.Ref, table), R, c.heads, D, positions);
    } else {
        try g.rope(gp, e, s.q, s.qrope, pos, table, R, c.heads, D, positions);
    }
    const q_ref = if (fuse) s.q else s.qrope;
    const fuse_ixq = fuse and c.index_dim == 128;
    const fuse_kv = fuse and c.index_dim == 128 and D >= 64 and D % 32 == 0;
    if (ix_src) {
        if (fuse_ixq) {
            f.ixqRopePack(&x.p.fused, e, cv(f.Ref, s.ixq), cv(f.Ref, pos), cv(f.Ref, table), cv(f.Ref, s.ixqc), cv(f.Ref, s.ixqs), R, c.index_heads, positions);
        } else {
            try g.rope(gp, e, s.ixq, s.ixqr, pos, table, R, c.index_heads, c.index_dim, positions);
        }
    }
    if (kv_src) {
        const wk: ?weights.X3Matrix = if (w.x3) |*m| m.m.ix_wk else null;
        if (wk) |v| try x.x3Proj(e, v, s.latn, s.ik, false) else try g.mv(gp, e, s.latn, w.ix_wk orelse return error.MissingProjection, s.ik, R, D, c.index_dim, false);
        if (fuse_kv) {
            if (tab) |t| try each.latRopeFp4Rt(x, e, w, ratio, t) else for (segs) |*px| {
                try f.latRopeFp4Rt(&x.p.fused, e, cv(f.Ref, px.row(s.latn, D * 2)), cv(f.Ref, kv.poolRef(&px.slot.regions[l])), cv(f.Ref, px.byRatio(Meta.cpos, ratio)), cv(f.Ref, table), cv(f.Ref, px.byRatio(Meta.dest, ratio)), px.rows, D, positions);
            }
        } else {
            try g.rope(gp, e, s.latn, s.latr, cpos, table, R, 1, D, positions);
        }
    }
    e.barrier();
    if (ix_src and !fuse_ixq) {
        const qdim = c.index_heads * c.index_dim;
        cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
    }
    if (kv_src) {
        if (fuse_kv) {
            if (tab) |t| each.ikNormRopePack(x, e, w, ratio, t) else for (segs) |*px| {
                f.ikNormRopePack(&x.p.fused, e, cv(f.Ref, px.row(s.ik, c.index_dim * 2)), cv(f.Ref, w.ix_k_norm.?), cv(f.Ref, kv.keysRef(&px.slot.regions[l])), cv(f.Ref, px.byRatio(Meta.cpos, ratio)), cv(f.Ref, table), cv(f.Ref, px.byRatio(Meta.dest, ratio)), px.rows, positions, c.eps);
            }
            if (nvfp4_on) syncKvFp4(&segs[0], e, l, ratio) else for (segs) |*px| kv.invalidateFp4(&px.slot.regions[l]);
        } else {
            g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
            if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
            e.barrier();
            if (nvfp4_on) syncKvFp4(&segs[0], e, l, ratio) else for (segs) |*px| kv.invalidateFp4(&px.slot.regions[l]);
            try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, positions);
            e.barrier();
            if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
        }
    }
    if ((ix_src and !fuse_ixq) or kv_src) e.barrier();
    if (ix_src) try indexer.select(x, e, w, ratio, tab);
    // sparse attention over the window and the selected compressed rows, each slot's rows over its own state
    if (tab) |t| {
        if (ratio > 0 and nvfp4_cap and allSegsHaveFp4(segs, c, l)) {
            const b: attn.Bind = .{
                .q = cv(attn.Ref, q_ref),
                .w = cv(attn.Ref, q_ref),
                .c = cv(attn.Ref, q_ref),
                .i = cv(attn.Ref, s.sel),
                .m = cv(attn.Ref, x.metaRow(Meta.attn_comp, 8)),
                .sk = cv(attn.Ref, w.sink),
                .cs = cv(attn.Ref, table),
                .o = cv(attn.Ref, if (fuse_actq) s.oq else s.o),
            };
            const call: attn.Call = .{ .rows = R, .heads = c.heads, .out = .bf16, .o_groups = if (fuse_actq) c.o_groups else 0 };
            try attn.encodeDecodeNvfp4Segs(&x.p.attn, e, b, cv(attn.Ref, t), cv(attn.Ref, segs_.rowSlots(x)), call);
        } else {
            try each.attendWith(x, e, w, ratio, t, q_ref, if (fuse_actq) s.oq else s.o, if (fuse_actq) c.o_groups else 0);
        }
    } else for (segs, 0..) |*px, si| {
        const region = &px.slot.regions[l];
        const src = px.slot.source(c, l);
        const b: attn.Bind = .{
            .q = cv(attn.Ref, px.row(q_ref, c.heads * D * 2)),
            .w = .{ .buf = region.window },
            .c = cv(attn.Ref, if (src) |r| kv.poolRef(r) else whole(region.window)),
            .i = cv(attn.Ref, px.row(s.sel, attn.max_selected * 4)),
            .m = cv(attn.Ref, px.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8)),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, if (fuse_actq) s.oq else px.row(s.o, c.heads * D * 2)),
        };
        const call: attn.Call = .{ .rows = px.rows, .heads = c.heads, .out = .bf16, .o_groups = if (fuse_actq) c.o_groups else 0 };
        if (x.p.attn.decodeNax()) |np| {
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (attn.nax.eligible(call.heads)) {
                if (si > 0 and attn.nax.decodeSplits(px.rows, max_keys) > 1) e.barrier();
                try attn.nax.encodeDecode(np, e, attn.naxBind(b), attn.naxCall(call), max_keys);
            } else if (ratio == 0) try attn.encodeDecodeSwa(&x.p.attn, e, b, call) else try attn.encodeDecodeComp(&x.p.attn, e, b, call, max_keys);
        } else if (x.p.attn.sgmm_pipes) |*sp| {
            const max_keys: u32 = if (ratio == 0) 0 else px.keys(ratio);
            if (si > 0 and attn.sgmm.splitsOf(px.rows, max_keys) > 1) e.barrier();
            try attn.sgmm.encodeDecode(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), attn.sgmmCall(call), max_keys);
        } else if (ratio == 0) {
            try attn.encodeDecodeSwa(&x.p.attn, e, b, call);
        } else if (nvfp4_on and src != null and src.?.fp4 != null) {
            const max_keys = px.keys(ratio);
            const fp4 = src.?.fp4.?;
            if (!kv_src and max_keys > 0) {
                const need_rows: u32 = @min(@max((px.p0 + px.rows) / ratio, max_keys), fp4.rows);
                if (!kv.fp4ReadyForRead(fp4, need_rows, px.p0 + px.rows) or fp4.last_p0 != px.p0 or fp4.last_end != px.p0 + px.rows) {
                    attn.encodeKvPackNvfp4(&x.p.attn, e, cv(attn.Ref, kv.poolRef(src.?)), .{ .buf = fp4.buf }, 0, need_rows);
                    e.barrier();
                    kv.markFp4Synced(src.?, need_rows, px.p0, px.p0 + px.rows);
                }
            }
            var b_fp4 = b;
            b_fp4.c = .{ .buf = fp4.buf, .off = 0 };
            try attn.encodeDecodeNvfp4(&x.p.attn, e, b_fp4, call, max_keys);
        } else {
            try attn.encodeDecodeComp(&x.p.attn, e, b, call, px.keys(ratio));
        }
    }
    e.barrier();
    if (fuse_actq) try outputQuantized(x, e, w) else try output(x, e, w);
}

fn allSegsHaveFp4(segs: []const Ctx, c: *const @import("dsv41").config.Config, l: u32) bool {
    for (segs) |*px| {
        const src = px.slot.source(c, l) orelse return false;
        if (src.fp4 == null) return false;
    }
    return true;
}

/// Sync a KV source's 288 B/row NVFP4 shadow concurrently with `ikNormRopePack` using exact generation tracking.
fn syncKvFp4(px: *const Ctx, e: mtl.ComputeEncoder, l: u32, ratio: u32) void {
    const region = &px.slot.regions[l];
    const fp4 = region.fp4 orelse return;
    if (region.pool_off != 0) return;
    const pre_rows: u32 = @min(px.p0 / ratio, fp4.rows);
    if (kv.needsFp4FullPack(fp4, px.p0, pre_rows)) {
        attn.encodeKvPackNvfp4(&px.p.attn, e, cv(attn.Ref, kv.poolRef(region)), .{ .buf = fp4.buf }, 0, pre_rows);
    }
    attn.encodeKvPackNvfp4Rows(&px.p.attn, e, cv(attn.Ref, kv.poolRef(region)), .{ .buf = fp4.buf }, cv(attn.Ref, px.byRatio(Meta.dest, ratio)), px.rows, fp4.rows);
    const post_rows: u32 = @min((px.p0 + px.rows) / ratio, fp4.rows);
    kv.markFp4Synced(region, post_rows, px.p0, px.p0 + px.rows);
}

/// Whether the opt-in fast decode is loaded: only then may a wave be batched, else every item keeps its barrier.
fn batchable(x: *const Ctx) bool {
    return if (x.p.x3) |*q| (q.fast_decode != null or q.ozaki != null) else false;
}

/// wq_b and ix_wq_b as one staged wave when TF_DSV41_EXL3_EXACT's lane takes both; null keeps their two launches.
fn qrqWave(x: *const Ctx, w: *const weights.Layer) ?[2]ctx_.Ctx.Wave {
    const m = if (w.x3) |*v| &v.m else return null;
    const wave = [2]ctx_.Ctx.Wave{ .{ .m = m.wq_b, .in = x.s.qrq, .out = x.s.q }, .{ .m = m.ix_wq_b orelse return null, .in = x.s.qrq, .out = x.s.ixq } };
    return if (x.x3Takes(&wave)) wave else null;
}

/// One optional dense projection: its EXL3 group when present, else its dense bf16/f16 fallback.
fn halfProj(x: *const Ctx, e: mtl.ComputeEncoder, x3: ?weights.X3Matrix, w: ?Ref, in: Ref, out: Ref, k: u32, n: u32, f32_out: bool) !void {
    if (x3) |v| return x.x3ProjWave(e, v, in, out, f32_out);
    const wr = w orelse return error.MissingProjection;
    return g.mv(&x.p.glue, e, in, wr, out, x.rows, k, n, f32_out);
}

/// The KV source's compressor linears on hn (bf16 in the release): a bf16 latent at ratio 1, fp32 kv and gate above.
fn compressIn(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32) !void {
    const c = x.c;
    const s = x.s;
    const x3kv: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wkv else null;
    const x3gate: ?weights.X3Matrix = if (w.x3) |*m| m.m.comp_wgate else null;
    if (ratio == 1) return halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.lat, c.hidden, c.head_dim, false);
    try halfProj(x, e, x3kv, w.comp_wkv, s.hn, s.cf, c.hidden, c.head_dim, true);
    return halfProj(x, e, x3gate, w.comp_wgate, s.hn, s.cg, c.hidden, c.head_dim, true);
}

/// The ratio-2 pool of each slot's rows over its carry into the latent, and the inputs kept to undo a draft row.
fn pool(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, segs: []const Ctx) void {
    const s = x.s;
    const gp = &x.p.glue;
    const D = x.c.head_dim;
    for (segs) |*px| {
        const region = &px.slot.regions[w.layer];
        const cf = px.row(s.cf, D * 4);
        const cg = px.row(s.cg, D * 4);
        cp.pool2(&x.p.compress, e, cf, cg, whole(region.carry.?), px.meta(Meta.pos), px.row(s.lat, D * 2), px.rows, D);
        // the inputs kept per row, so a rejected draft row's carry can be undone (kv.rewindCarry)
        if (region.inputs) |b| {
            g.scatter(gp, e, cf, whole(b), px.meta(Meta.iota), px.rows, D * 4, 1);
            g.scatter(gp, e, cg, plus(whole(b), pipelines.max_rows * D * 4), px.meta(Meta.iota), px.rows, D * 4, 1);
        }
    }
}

/// o [rows][heads][512]: act_quant per group, wo_a group by group (block-diagonal), act_quant, then wo_b.
pub fn output(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    try f.actq(&x.p.fused, e, cv(f.Ref, s.o), cv(f.Ref, s.oq), g.Strides{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    try outputQuantized(x, e, w);
}

/// Output projections starting from already-quantized/transposed s.oq [G][rows][kg].
pub fn outputQuantized(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    if (w.x3) |*m| {
        // an EXL3 pack holds each group of wo_a as its own matrix: one launch a group, its input and output R rows on
        if (batchable(x) and G <= 8) {
            var wave: [8]ctx_.Ctx.Wave = undefined;
            for (m.m.wo_a[0..G], 0..) |o, gi| wave[gi] = .{ .m = o orelse return error.MissingProjection, .in = plus(s.oq, gi * R * kg * 2), .out = plus(s.oa, gi * R * ol * 2) };
            try x.x3ProjWaveBatch(e, wave[0..G], false);
        } else for (m.m.wo_a[0..G], 0..) |o, gi| try x.x3ProjWave(e, o orelse return error.MissingProjection, plus(s.oq, gi * R * kg * 2), plus(s.oa, gi * R * ol * 2), false);
    } else {
        // wo_a's groups in one dispatch: group gi's input, weight rows, scales and output a fixed stride on
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol, .decode = w.wo_a.decode, .mx = w.wo_a.mx };
        try x.projBatch(e, s.oq, wg, s.oa, false, .{ .n = G, .xs = R * kg * 2, .ws = ol * kg, .ss = ol / 32 * (kg / 32), .ys = R * ol * 2 });
    }
    e.barrier();
    try f.actq(&x.p.fused, e, cv(f.Ref, s.oa), cv(f.Ref, s.ob), g.Strides{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    e.barrier();
    try x.linWave(e, s.ob, w, .wo_b, s.aout);
}
