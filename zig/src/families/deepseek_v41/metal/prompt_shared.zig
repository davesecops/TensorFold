//! Shared expert w1/w3 and batched wo_a: Ozaki V2 dynamic S=6/7/8 CRT + exact small-row/OOM fallback.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz = @import("exl3_proj").exl3_ozaki;
const mma = @import("fp8_mma.zig");
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const calls = @import("calls.zig");
const weights = @import("weights.zig");
const Ref = ctx_.Ref;
const plus = ctx_.plus;
const cv = ctx_.cv;

pub fn gateUp(p: *const pipelines.Pipelines, e: mtl.ComputeEncoder, sh: [3]weights.X3Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    const q = if (p.x3) |*v| v else return error.Exl3PipelinesMissing;
    if (q.ozaki != null and rows >= 64) {
        const r0: x3.Rows = .{ .count = rows, .x_stride = sh[0].k, .y_stride = sh[0].n };
        const r2: x3.Rows = .{ .count = rows, .x_stride = sh[2].k, .y_stride = sh[2].n };
        if (x3_oz.supportsSmall(sh[0], rows, r0) and x3_oz.supportsSmall(sh[2], rows, r2)) {
            try pipelines.exl3.proj(q, e, sh[0], in, y, rows, false, scratch);
            try pipelines.exl3.proj(q, e, sh[2], in, yq, rows, false, scratch);
            e.barrier();
            calls.swiglu(p, e, y, yq, y, yq, @intCast(rows * sh[0].n), limit);
            e.barrier();
            return;
        }
    }
    try pipelines.exl3.gateUp(q, e, sh[0], sh[2], in, y, yq, rows, limit, scratch);
}

/// Batched wo_a projections of an EXL3 layer: Ozaki V2 batch chain when loaded, else per-group exact launches.
pub fn outputX3(x: anytype, e: mtl.ComputeEncoder, m: *const weights.X3, oq: Ref, oa: Ref, G: u32, R: u32, kg: u32, ol: u32) !void {
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    var ms: [8]weights.X3Matrix = undefined;
    var ins: [8]Ref = undefined;
    var outs: [8]Ref = undefined;
    for (0..G) |gi| {
        ms[gi] = m.m.wo_a[gi] orelse return error.MissingProjection;
        ins[gi] = ctx_.plus(oq, gi * R * kg * 2);
        outs[gi] = ctx_.plus(oa, gi * R * ol * 2);
    }
    if (!try pipelines.exl3.projBatch(p, e, ms[0..G], ins[0..G], outs[0..G], R, false)) {
        for (0..G) |gi| {
            try x.x3Proj(e, ms[gi], ins[gi], outs[gi], R, false);
            e.barrier();
        }
    }
}

/// Batched wo_a (single 128x64x64 NAX dispatch over all G groups) or per-group fallback.
pub fn encodeWoA(x: anytype, e: mtl.ComputeEncoder, w: *const weights.Layer, R: u32, G: u32, kg: u32, ol: u32) !void {
    const s = x.s;
    if (w.x3 == null and w.wo_a.n != 0) {
        const xs = std.math.mul(u32, R, kg) catch null;
        const ws = std.math.mul(u32, ol, kg) catch null;
        const ss = std.math.mul(u32, ol / 32, kg / 32) catch null;
        const ys = std.math.mul(u32, R, ol) catch null;
        if (xs != null and ws != null and ss != null and ys != null) {
            if (try mma.encodeBatched(&x.p.mma, e, cv(mma.Ref, s.oq), cv(mma.Ref, w.wo_a.w), cv(mma.Ref, w.wo_a.s), cv(mma.Ref, s.oa), .{ .k = kg, .n = ol, .rows = R, .out = .bf16 }, G, xs.?, ws.?, ss.?, ys.?)) return;
        }
    }
    if (w.x3) |*m| {
        if (x.p.x3) |*xp| if (xp.apple9_fast) {
            var wave: [pipelines.exl3.max_groups]pipelines.exl3.Wave = undefined;
            for (0..G) |gi| wave[gi] = .{
                .m = m.m.wo_a[gi] orelse return error.MissingProjection,
                .in = plus(s.oq, gi * R * kg * 2),
                .out = plus(s.oa, gi * R * ol * 2),
            };
            return pipelines.exl3.projFastWave(xp, e, wave[0..G], R, s.x3, true);
        };
        return outputX3(x, e, m, s.oq, s.oa, G, R, kg, ol);
    }
    for (0..G) |gi| {
        const in = plus(s.oq, gi * R * kg * 2);
        const out = plus(s.oa, gi * R * ol * 2);
        const wg: weights.Fp8 = .{
            .w = plus(w.wo_a.w, gi * ol * kg),
            .s = plus(w.wo_a.s, gi * ol / 32 * (kg / 32)),
            .k = kg,
            .n = ol,
            .f16 = if (w.wo_a.f16) |h| plus(h, gi * ol * kg * 2) else null,
            .f16_inv_scale = w.wo_a.f16_inv_scale,
            .lane = if (w.wo_a.lane) |view| plus(view, gi * ol * kg * 2) else null,
        };
        try x.proj(e, in, wg, out, R);
    }
}
