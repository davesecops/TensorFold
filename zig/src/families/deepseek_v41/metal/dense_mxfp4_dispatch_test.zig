//! CPU-only dual-layout dispatch geometry, alignment routing, base-order parity, OOM unwind, and PipelinesOf tests.
const std = @import("std");
const sources = @import("kernel_sources");
const dmx = @import("dense_mxfp4.zig");
const named = @import("dsv41").named_mxfp4;
const mx_test = @import("dense_mxfp4_test.zig");

test "dense_mxfp4 dispatch geometry: r<=2 STRIPE8 GEMV and r>=3 interleaved MMA across DSV4.1" {
    const shapes = [_]struct {
        k: u32,
        n: u32,
        g: u32,
        want_kc: u32,
        want_r1: dmx.Kernel,
        want_r2: dmx.Kernel,
        want_gemv_gx: u32,
        want_gemv_t: u32,
        want_mma: dmx.Kernel,
        want_mma_gx: u32,
        want_mma_t: u32,
    }{
        .{ .k = 5120, .n = 512, .g = 1, .want_kc = 16, .want_r1 = .g16_c8_r1, .want_r2 = .g16_c8_r2, .want_gemv_gx = 64, .want_gemv_t = 128, .want_mma = .mx16_1, .want_mma_gx = 64, .want_mma_t = 512 }, // wkv
        .{ .k = 5120, .n = 1280, .g = 1, .want_kc = 16, .want_r1 = .g16_c8_r1, .want_r2 = .g16_c8_r2, .want_gemv_gx = 160, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 80, .want_mma_t = 512 }, // wq_a
        .{ .k = 5120, .n = 2304, .g = 1, .want_kc = 16, .want_r1 = .g16_c16_r1, .want_r2 = .g16_c16_r2, .want_gemv_gx = 144, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 144, .want_mma_t = 512 }, // shared.w1/w3
        .{ .k = 2304, .n = 5120, .g = 1, .want_kc = 16, .want_r1 = .g16_c16_r1, .want_r2 = .g16_c16_r2, .want_gemv_gx = 320, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 320, .want_mma_t = 512 }, // shared.w2
        .{ .k = 8192, .n = 5120, .g = 1, .want_kc = 16, .want_r1 = .g16_c16_r1, .want_r2 = .g16_c16_r2, .want_gemv_gx = 320, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 320, .want_mma_t = 512 }, // wo_b
        .{ .k = 1280, .n = 4096, .g = 1, .want_kc = 4, .want_r1 = .g4_r1, .want_r2 = .g4_r2, .want_gemv_gx = 128, .want_gemv_t = 64, .want_mma = .mx4_4, .want_mma_gx = 128, .want_mma_t = 128 }, // ix_wq_b
        .{ .k = 4096, .n = 1024, .g = 8, .want_kc = 16, .want_r1 = .g16_c16_r1, .want_r2 = .g16_c16_r2, .want_gemv_gx = 64, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 64, .want_mma_t = 512 }, // wo_a
        .{ .k = 1280, .n = 32768, .g = 1, .want_kc = 4, .want_r1 = .g4_r1, .want_r2 = .g4_r2, .want_gemv_gx = 1024, .want_gemv_t = 64, .want_mma = .mx4_4, .want_mma_gx = 1024, .want_mma_t = 128 }, // wq_b
        .{ .k = 6144, .n = 25600, .g = 1, .want_kc = 16, .want_r1 = .g16_c16_r1, .want_r2 = .g16_c16_r2, .want_gemv_gx = 1600, .want_gemv_t = 128, .want_mma = .mx16_2, .want_mma_gx = 1600, .want_mma_t = 512 }, // engram.wkv
    };
    for (shapes) |s| {
        for (1..17) |r_usize| {
            const r: u32 = @intCast(r_usize);
            for ([_]bool{ true, false }) |align16| {
                const dr = try dmx.planDispatch(r, s.k, s.n, s.g, align16);
                try std.testing.expectEqual(s.want_kc, dr.kc);
                try std.testing.expectEqual(s.g, dr.grid_z);
                if (r <= 2 and align16) {
                    try std.testing.expectEqual(if (r == 1) s.want_r1 else s.want_r2, dr.kernel);
                    try std.testing.expect(!dr.kernel.isMma());
                    try std.testing.expectEqual(s.want_gemv_gx, dr.grid_x);
                    try std.testing.expectEqual(@as(u32, 1), dr.grid_y);
                    try std.testing.expectEqual(s.want_gemv_t, dr.threads);
                } else {
                    try std.testing.expectEqual(s.want_mma, dr.kernel);
                    try std.testing.expect(dr.kernel.isMma());
                    try std.testing.expectEqual(s.want_mma_gx, dr.grid_x);
                    try std.testing.expectEqual((r + 7) / 8, dr.grid_y);
                    try std.testing.expectEqual(s.want_mma_t, dr.threads);
                }
            }
        }
    }
    // Pin exact K=2048, MMA total_n=1024, and GEMV total_n=1536 thresholds (both g=1 and grouped g>1).
    try std.testing.expectEqual(dmx.Kernel.g4_r2, (try dmx.planDispatch(2, 2016, 1024, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.mx4_4, (try dmx.planDispatch(3, 2016, 1024, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.g16_c8_r2, (try dmx.planDispatch(2, 2048, 1536, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.g16_c16_r2, (try dmx.planDispatch(2, 2048, 1568, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.g16_c8_r2, (try dmx.planDispatch(2, 2048, 512, 3, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.g16_c16_r2, (try dmx.planDispatch(2, 2048, 512, 4, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.mx16_1, (try dmx.planDispatch(3, 2048, 992, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.mx16_2, (try dmx.planDispatch(3, 2048, 1024, 1, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.mx16_1, (try dmx.planDispatch(3, 2048, 256, 3, true)).kernel);
    try std.testing.expectEqual(dmx.Kernel.mx16_2, (try dmx.planDispatch(3, 2048, 256, 4, true)).kernel);
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(0, 5120, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(17, 5120, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 16, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 16, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 512, 0, true));
    try std.testing.expectError(error.Overflow, dmx.bytes(std.math.maxInt(u32) - 31, 64));
    // Verify exact 33/32-byte dual-layout sizing (16B STRIPE8 + 16B interleaved + 1B shared scale per 32 elems).
    try std.testing.expectEqual(@as(usize, (5120 * 2304 / 32) * 33), try dmx.bytes(5120, 2304));
}

test "dense_mxfp4 packRaw refuses invalid FP8 codes, out-of-range scales, and unwinds OOM cleanly" {
    const a = std.testing.allocator;
    var wc: [32 * 32]u8 = @splat(0);
    var ws: [1]u8 = .{127};
    var dst: [32 * 33]u8 = undefined;
    try dmx.packRaw(a, &wc, &ws, 32, 32, &dst);
    // OOM on both pair.w (index 0) and pair.s (index 1) allocations must unwind with zero leaks.
    for ([_]usize{ 0, 1 }) |fail_idx| {
        var fail_a = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        try std.testing.expectError(error.OutOfMemory, dmx.packRaw(fail_a.allocator(), &wc, &ws, 32, 32, &dst));
    }
    wc[0] = 0x7F;
    try std.testing.expectError(error.BadDenseMxCode, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    wc[0] = 0x38;
    ws[0] = 255;
    try std.testing.expectError(error.BadDenseMxScale, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    ws[0] = 10;
    try std.testing.expectError(error.BadDenseMxScale, dmx.packRaw(a, &wc, &ws, 32, 32, &dst));
    try std.testing.expectError(error.BadDenseMxSize, dmx.packRaw(a, &wc, &ws, 32, 32, dst[0 .. 32 * 17]));
}

test "dense_mxfp4 edge scales (0 zero-block, 1..254) match and packDual rejects E8M0 255 or nonzero 0" {
    const ctx = try mx_test.parseEvalCtx(sources.dsv41.dense_mxfp4);
    var raw_w: [32 * 16]u8 align(16) = @splat(0);
    var raw_s: [32]u8 align(16) = undefined;
    var dual_buf: [32 * 33]u8 = undefined;
    // Reject out-of-domain E8M0 endpoints where STRIPE8 GEMV and verbatim MMA diverge (255, or 0 with nonzero code).
    @memset(&raw_s, 255);
    try std.testing.expectError(error.BadDenseMxScale, dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32));
    raw_w[0] = 0x02;
    try std.testing.expectError(error.BadDenseMxScale, dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32));
    @memset(&raw_s, 0);
    try std.testing.expectError(error.BadDenseMxScale, dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32));
    raw_w[0] = 0x10;
    try std.testing.expectError(error.BadDenseMxScale, dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32));

    var x_e0: [3 * 32]u16 = @splat(0);
    for (0..3) |r| x_e0[r * 32] = mx_test.bf16Round(1.0);
    for ([_]u8{ 0, 1, 32, 127, 172, 240, 241, 254 }) |esc| {
        @memset(&raw_s, esc);
        @memset(&raw_w, 0);
        raw_w[0] = 0x08;
        if (esc == 0) {
            raw_w[16] = 0x88;
        } else for (1..32) |col| {
            raw_w[col * 16] = 0x02;
        }
        try dmx.packDual(.{ .w = &raw_w, .s = &raw_s }, &dual_buf, 32, 32);
        var g_out: [3 * 32]u16 = undefined;
        var m_out: [3 * 32]u16 = undefined;
        var ve: mx_test.EvalView = .{ .x_bf16 = &x_e0, .packed_buf = &dual_buf, .rows = 3, .k = 32, .n = 32, .groups = 1, .kc = 4, .use_mma = false, .ctx = ctx };
        ve.run(&g_out);
        ve.use_mma = true;
        ve.run(&m_out);
        try std.testing.expectEqualSlices(u16, &g_out, &m_out);
    }
}

test "dense_mxfp4 base reduction parity: all 7 served shapes and r=1..16 match base KC order and FP64 (0x3b81)" {
    const a = std.testing.allocator;
    const ctx = try mx_test.parseEvalCtx(sources.dsv41.dense_mxfp4);
    const x_vals = [5]u16{
        mx_test.bf16Round(1.0),
        mx_test.bf16Round(-1.0),
        mx_test.bf16Round(std.math.ldexp(@as(f32, 1.0), -4)),
        mx_test.bf16Round(std.math.ldexp(@as(f32, 1.0), -8)),
        mx_test.bf16Round(std.math.ldexp(@as(f32, 1.0), -13)),
    };
    const sc_vals = [5]u8{ 127, 127, 123, 119, 115 };
    const fixtures = [_]struct { k: u32, n: u32, groups: u32, gz: usize, col: usize, grp_idx: [5]usize }{
        .{ .k = 5120, .n = 2304, .groups = 1, .gz = 0, .col = 0, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // shared.w1/w3
        .{ .k = 2304, .n = 5120, .groups = 1, .gz = 0, .col = 1, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // shared.w2
        .{ .k = 1280, .n = 32768, .groups = 1, .gz = 0, .col = 0, .grp_idx = .{ 0, 4, 2, 3, 1 } }, // wq_b
        .{ .k = 4096, .n = 1024, .groups = 8, .gz = 5, .col = 7, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // grouped wo_a
        .{ .k = 8192, .n = 5120, .groups = 1, .gz = 0, .col = 6, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // wo_b
        .{ .k = 5120, .n = 512, .groups = 1, .gz = 0, .col = 3, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // wkv
        .{ .k = 5120, .n = 1280, .groups = 1, .gz = 0, .col = 5, .grp_idx = .{ 0, 1, 2, 3, 8 } }, // wq_a
    };
    for (fixtures) |fx| {
        const total_n = fx.n * fx.groups;
        const wc = try a.alloc(u8, @as(usize, total_n) * fx.k);
        defer a.free(wc);
        @memset(wc, 0);
        const ws = try a.alloc(u8, @as(usize, total_n) * fx.k / 1024);
        defer a.free(ws);
        @memset(ws, 127);
        const global_col = fx.gz * fx.n + fx.col;
        const g_cnt = fx.k / 32;
        var fp64_sum: f64 = 0.0;
        for (fx.grp_idx, sc_vals, x_vals) |gi, sc, xb| {
            wc[global_col * fx.k + 32 * gi] = 0x38;
            ws[(global_col / 32) * g_cnt + gi] = sc;
            fp64_sum += @as(f64, named.e4m3_lut[0x38]) * @as(f64, named.ue8m0ToF32(sc)) * @as(f64, mx_test.bf16Widen(xb));
        }
        try std.testing.expectEqual(@as(u16, 0x3b81), mx_test.bf16Round(@floatCast(fp64_sum)));

        const packed_bytes = try a.alloc(u8, try dmx.bytes(fx.k, total_n));
        defer a.free(packed_bytes);
        try dmx.packRaw(a, wc, ws, fx.k, total_n, packed_bytes);

        const base_kc: u32 = if (fx.k < 2048) 4 else 16;
        for (1..17) |r_usize| {
            const rows: u32 = @intCast(r_usize);
            const x = try a.alloc(u16, @as(usize, fx.groups) * rows * fx.k);
            defer a.free(x);
            @memset(x, 0);
            for (0..rows) |r| {
                for (fx.grp_idx, x_vals) |gi, xb| x[(fx.gz * rows + r) * fx.k + 32 * gi] = xb;
            }
            for ([_]bool{ true, false }) |align16| {
                const plan = try dmx.planDispatch(rows, fx.k, fx.n, fx.groups, align16);
                try std.testing.expectEqual(base_kc, plan.kc);
                const use_mma = plan.kernel.isMma();
                try std.testing.expectEqual(rows > 2 or !align16, use_mma);
                const base_v: mx_test.EvalView = .{ .x_bf16 = x, .packed_buf = packed_bytes, .rows = rows, .k = fx.k, .n = fx.n, .groups = fx.groups, .kc = base_kc, .use_mma = true, .ctx = ctx };
                var got_v = base_v;
                got_v.kc = plan.kc;
                got_v.use_mma = use_mma;
                const want_base = base_v.elem(fx.gz, rows - 1, fx.col);
                const got = got_v.elem(fx.gz, rows - 1, fx.col);
                try std.testing.expectEqual(@as(u16, 0x3b81), want_base);
                try std.testing.expectEqual(want_base, got);
            }
        }
    }
}

const FakeMetal = struct {
    pub const Device = struct {};
    pub const Buffer = struct {
        id: usize,
        len: usize,
        pub fn length(b: Buffer) usize {
            return b.len;
        }
    };
    pub const Size = struct {
        width: usize,
        height: usize = 1,
        depth: usize = 1,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Record = struct {
        pipeline: []const u8,
        buffers: [4]usize,
        args: [4]u32,
        groups: Size,
        threads: Size,
    };

    pub var live_libs: usize = 0;
    pub var live_pipes: usize = 0;
    pub var fail_lib: bool = false;
    pub var fail_pipe_at: ?usize = null;
    pub var simd_width: usize = 32;
    pub var max_threads: usize = 1024;
    pub var pipe_attempts: usize = 0;
    pub var last: Record = undefined;
    pub var dispatches: usize = 0;

    pub fn reset() void {
        live_libs = 0;
        live_pipes = 0;
        fail_lib = false;
        fail_pipe_at = null;
        simd_width = 32;
        max_threads = 1024;
        pipe_attempts = 0;
        dispatches = 0;
    }

    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            if (fail_lib) return error.LibraryBuildFailed;
            live_libs += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {
            live_libs -= 1;
        }
    };

    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            const idx = pipe_attempts;
            pipe_attempts += 1;
            if (fail_pipe_at) |at| if (idx == at) return error.PipelineInitFailed;
            live_pipes += 1;
            return .{ .name = name };
        }
        pub fn deinit(_: Pipeline) void {
            live_pipes -= 1;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return simd_width;
        }
        pub fn maxThreads(_: Pipeline) usize {
            return max_threads;
        }
    };

    pub const ComputeEncoder = struct {
        pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
            last.pipeline = p.name;
        }
        pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, index: usize) void {
            last.buffers[index] = b.id + off;
        }
        pub fn setValue(_: ComputeEncoder, val: [4]u32, index: usize) void {
            std.debug.assert(index == 4);
            last.args = val;
        }
        pub fn dispatchGroups(_: ComputeEncoder, groups: Size, threads: Size) void {
            last.groups = groups;
            last.threads = threads;
            dispatches += 1;
        }
    };
};

test "dense_mxfp4 PipelinesOf: unwind releases every library and pipeline on load failure and encodes exact dual buffers" {
    const FakePipes = dmx.PipelinesOf(FakeMetal);

    // Inject library build failure: zero leaks.
    FakeMetal.reset();
    FakeMetal.fail_lib = true;
    try std.testing.expectError(error.LibraryBuildFailed, FakePipes.load(.{}));
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);

    // Every Zig Kernel symbol must match its live DMX_K template instantiation 1-to-1; no stale MMA symbols.
    const k_vals = std.enums.values(dmx.Kernel);
    try std.testing.expectEqual(k_vals.len, std.mem.count(u8, sources.dsv41.dense_mxfp4, "DMX_K(\""));
    for ([_][]const u8{ "tf_dsv41_dense_mx_m4_c32", "tf_dsv41_dense_mx_m16_c8", "tf_dsv41_dense_mx_m16_c16" }) |dead|
        try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.dense_mxfp4, dead) == null);
    for (k_vals) |kv| {
        const tmpl: []const u8 = switch (kv) {
            .g4_r1 => "tf_dsv41_dense_mx_g4<1>",
            .g4_r2 => "tf_dsv41_dense_mx_g4<2>",
            .g16_c8_r1 => "tf_dsv41_dense_mx_g16<1, 1>",
            .g16_c8_r2 => "tf_dsv41_dense_mx_g16<2, 1>",
            .g16_c16_r1 => "tf_dsv41_dense_mx_g16<1, 2>",
            .g16_c16_r2 => "tf_dsv41_dense_mx_g16<2, 2>",
            .mx4_4 => "tf_dsv41_dense_mx<4, 4>",
            .mx16_1 => "tf_dsv41_dense_mx<16, 1>",
            .mx16_2 => "tf_dsv41_dense_mx<16, 2>",
        };
        var needle_buf: [96]u8 = undefined;
        const needle = try std.fmt.bufPrint(&needle_buf, "DMX_K(\"{s}\", {s})", .{ kv.symbol(), tmpl });
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, sources.dsv41.dense_mxfp4, needle));
    }

    // Inject failure at every pipeline slot 0..total_pipes-1: every previously built pipeline must unwind to 0.
    const total_pipes = @typeInfo(dmx.Kernel).@"enum".field_names.len;
    try std.testing.expectEqual(@as(usize, 9), total_pipes);
    for (0..total_pipes) |fail_idx| {
        FakeMetal.reset();
        FakeMetal.fail_pipe_at = fail_idx;
        try std.testing.expectError(error.PipelineInitFailed, FakePipes.load(.{}));
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
    }

    // Refuse non-32 SIMD width and insufficient maxThreads for 64T/128T/512T kernels, unwinding all prior pipelines.
    FakeMetal.reset();
    FakeMetal.simd_width = 16;
    try std.testing.expectError(error.UnsupportedDenseMxSimd, FakePipes.load(.{}));
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
    for ([_]usize{ 32, 64, 256 }) |limit| {
        FakeMetal.reset();
        FakeMetal.max_threads = limit;
        try std.testing.expectError(error.UnsupportedDenseMxSimd, FakePipes.load(.{}));
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
    }

    // Clean retry encodes grouped wo_a (k=4096, n=1024, g=8) at r=1,2 (GEMV) and r=3..16 (interleaved MMA).
    FakeMetal.reset();
    const pipes = try FakePipes.load(.{});
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(total_pipes, FakeMetal.live_pipes);

    const k: u32 = 4096;
    const n: u32 = 1024;
    const g: u32 = 8;
    const w_bytes: usize = (@as(usize, k) * n * g) / 2;
    const view_bytes = try dmx.bytes(k, n * g);
    const x_buf: FakeMetal.Buffer = .{ .id = 0x100000, .len = 16 * g * k * 2 + 64 };
    const v_buf: FakeMetal.Buffer = .{ .id = 0x200000, .len = view_bytes + 256 };
    const y_buf: FakeMetal.Buffer = .{ .id = 0x300000, .len = 16 * g * n * 2 + 64 };

    // r=1,2 aligned: STRIPE8 GEMV reads W_stripe at view.off and shared scales S at view.off + 2 * w_bytes.
    try pipes.encode(.{}, .{ .buf = x_buf, .off = 16 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_g16_c16_r1", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 16), FakeMetal.last.buffers[0]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256), FakeMetal.last.buffers[1]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + 2 * w_bytes), FakeMetal.last.buffers[2]);
    try std.testing.expectEqual(@as(usize, y_buf.id + 12), FakeMetal.last.buffers[3]);
    try std.testing.expectEqual([4]u32{ k, n, 1, 0 }, FakeMetal.last.args);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(128, 1, 1), FakeMetal.last.threads);

    try pipes.encode(.{}, .{ .buf = x_buf, .off = 16 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 2, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_g16_c16_r2", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256), FakeMetal.last.buffers[1]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + 2 * w_bytes), FakeMetal.last.buffers[2]);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(128, 1, 1), FakeMetal.last.threads);

    // 4-byte-only aligned X offset safely routes to bit-equal KC=16 interleaved MMA (W_inter at +w_bytes, same S).
    try pipes.encode(.{}, .{ .buf = x_buf, .off = 4 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx16_2", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 4), FakeMetal.last.buffers[0]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + w_bytes), FakeMetal.last.buffers[1]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + 2 * w_bytes), FakeMetal.last.buffers[2]);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(512, 1, 1), FakeMetal.last.threads);

    // r=3..16 route to NS=16, TN=2 interleaved MMA reading W_inter (+w_bytes) and shared S (+2*w_bytes).
    for (3..17) |r_usize| {
        const rows: u32 = @intCast(r_usize);
        try pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, rows, k, n, g);
        try std.testing.expectEqualStrings("tf_dsv41_dense_mx16_2", FakeMetal.last.pipeline);
        try std.testing.expectEqual(@as(usize, v_buf.id + 256 + w_bytes), FakeMetal.last.buffers[1]);
        try std.testing.expectEqual(@as(usize, v_buf.id + 256 + 2 * w_bytes), FakeMetal.last.buffers[2]);
        try std.testing.expectEqual([4]u32{ k, n, rows, 0 }, FakeMetal.last.args);
        try std.testing.expectEqual(FakeMetal.Size.of(64, (rows + 7) / 8, 8), FakeMetal.last.groups);
        try std.testing.expectEqual(FakeMetal.Size.of(512, 1, 1), FakeMetal.last.threads);
    }

    // Mode toggle back to r=1 GEMV; misaligned and truncated buffers (incl. single-layout size) return exact errors.
    try pipes.encode(.{}, .{ .buf = x_buf, .off = 16 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_g16_c16_r1", FakeMetal.last.pipeline);
    const before_err = FakeMetal.dispatches;
    try std.testing.expectError(error.BadDenseMxShape, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 17, k, n, g));
    try std.testing.expectError(error.BadFp8Alignment, pipes.encode(.{}, .{ .buf = x_buf, .off = 2 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Alignment, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 8 }, .{ .buf = y_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Alignment, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 2 }, 1, k, n, g));
    const short_x: FakeMetal.Buffer = .{ .id = 0x100000, .len = g * k * 2 - 2 };
    const short_v: FakeMetal.Buffer = .{ .id = 0x200000, .len = view_bytes - 16 };
    const short_y: FakeMetal.Buffer = .{ .id = 0x300000, .len = g * n * 2 - 2 };
    try std.testing.expectError(error.BadFp8Span, pipes.encode(.{}, .{ .buf = short_x, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Span, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = short_v, .off = 0 }, .{ .buf = y_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Span, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = short_y, .off = 0 }, 1, k, n, g));
    // Reject output aliasing input X or packed weight view, while accepting disjoint slices in the same buffer.
    const shared_buf: FakeMetal.Buffer = .{ .id = 0x400000, .len = view_bytes + g * k * 2 + g * n * 2 + 256 };
    const x_sz: usize = g * k * 2;
    const y_sz: usize = g * n * 2;
    try std.testing.expectError(error.BadFp8Alias, pipes.encode(.{}, .{ .buf = shared_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = shared_buf, .off = x_sz - 4 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Alias, pipes.encode(.{}, .{ .buf = shared_buf, .off = y_sz - 4 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = shared_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Alias, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = shared_buf, .off = 0 }, .{ .buf = shared_buf, .off = view_bytes - 4 }, 1, k, n, g));
    try std.testing.expectError(error.BadFp8Alias, pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = shared_buf, .off = y_sz - 16 }, .{ .buf = shared_buf, .off = 0 }, 1, k, n, g));
    try std.testing.expectEqual(before_err, FakeMetal.dispatches);
    try pipes.encode(.{}, .{ .buf = shared_buf, .off = 0 }, .{ .buf = shared_buf, .off = x_sz }, .{ .buf = shared_buf, .off = x_sz + view_bytes }, 1, k, n, g);
    try std.testing.expectEqual(before_err + 1, FakeMetal.dispatches);

    pipes.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
}
