//! Native prompt projections. These pipelines never replace the verify kernels.
const mtl = @import("metal");
const sources = @import("kernel_sources").dsv41;
const shape = @import("fp8_mma_shape.zig");
const Ref = @import("glue.zig").Ref;

pub const Projections = struct {
    fast: bool,
    fp8: mtl.Pipeline,
    mv_bf16: mtl.Pipeline,
    mv_f32: mtl.Pipeline,
    half: mtl.Pipeline,

    pub fn load(device: mtl.Device, fast: bool) !Projections {
        const lib = try mtl.Library.fromSource(device, sources.fast_prefill, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const fp8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_mma_fast_bf16", false);
        errdefer fp8.deinit();
        const bf = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_mma_fast_bf16", false);
        errdefer bf.deinit();
        const single = try mtl.Pipeline.init(device, lib, "tf_dsv41_mv_mma_fast_f32", false);
        errdefer single.deinit();
        return .{ .fast = fast, .fp8 = fp8, .mv_bf16 = bf, .mv_f32 = single, .half = try mtl.Pipeline.init(device, lib, "tf_dsv41_f16_mma_bf16", false) };
    }

    pub fn deinit(p: Projections) void {
        p.fp8.deinit();
        p.mv_bf16.deinit();
        p.mv_f32.deinit();
        p.half.deinit();
    }

    pub fn dense(p: Projections, e: mtl.ComputeEncoder, x: Ref, w: @import("weights.zig").Fp8, y: Ref, rows: u32) !void {
        const l = try shape.Layout.init(w.k, w.n, rows, true, true);
        try shape.span(x.off, x.buf.length(), l.x, 16);
        try shape.span(y.off, y.buf.length(), l.y, 2);
        if (w.f16) |h| {
            try shape.span(h.off, h.buf.length(), 2 * l.w, 16);
            e.setPipeline(p.half);
            for ([_]Ref{ x, h, y }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
            e.setValue([4]u32{ w.k, w.n, rows, @bitCast(w.f16_inv_scale) }, 3);
        } else {
            try shape.span(w.w.off, w.w.buf.length(), l.w, 16);
            try shape.span(w.s.off, w.s.buf.length(), l.s, 1);
            e.setPipeline(p.fp8);
            for ([_]Ref{ x, w.w, w.s, y }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
            e.setValue([3]u32{ w.k, w.n, rows }, 4);
        }
        e.dispatchGroups(mtl.Size.of(l.gx, l.gy, 1), mtl.Size.of(if (w.f16 != null) 128 else 256, 1, 1));
    }

    pub fn mv(p: Projections, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, rows: u32, k: u32, n: u32, single: bool) !void {
        if (n == 0 or rows == 0 or k == 0) return error.BadMvMmaShape;
        try shape.span(x.off, x.buf.length(), @as(usize, rows) * k * 2, 16);
        try shape.span(w.off, w.buf.length(), @as(usize, n) * k * 2, 16);
        try shape.span(y.off, y.buf.length(), @as(usize, rows) * n * (if (single) @as(usize, 4) else 2), if (single) 4 else 2);
        e.setPipeline(if (single) p.mv_f32 else p.mv_bf16);
        for ([_]Ref{ x, w, y }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue([3]u32{ k, n, rows }, 3);
        e.dispatchGroups(mtl.Size.of((n + 63) / 64, (rows + 63) / 64, 1), mtl.Size.of(256, 1, 1));
    }
};

pub fn unpacker(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, sources.fast_prefill, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_dsv41_fp8_to_f16", false);
}
