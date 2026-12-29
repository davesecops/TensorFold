//! CPU-only dispatch geometry, alignment routing, and PipelinesOf resource unwind tests for dense_mxfp4.
const std = @import("std");
const dmx = @import("dense_mxfp4.zig");

test "dense_mxfp4 dispatch geometry: KC is row-invariant across 1..16 and covers all DeepSeek-V4.1 matrices" {
    const shapes = [_]struct { k: u32, n: u32, g: u32, want_kc: u32, want_mma: dmx.Kernel }{
        .{ .k = 5120, .n = 512, .g = 1, .want_kc = 16, .want_mma = .m16_c8_r8 }, // wkv
        .{ .k = 5120, .n = 1280, .g = 1, .want_kc = 16, .want_mma = .m16_c8_r8 }, // wq_a
        .{ .k = 5120, .n = 2304, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // shared.w1/w3
        .{ .k = 2304, .n = 5120, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // shared.w2
        .{ .k = 8192, .n = 5120, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // wo_b
        .{ .k = 1280, .n = 4096, .g = 1, .want_kc = 8, .want_mma = .m8_c16_r8 }, // ix_wq_b
        .{ .k = 4096, .n = 1024, .g = 8, .want_kc = 8, .want_mma = .m8_c32_r8 }, // wo_a
        .{ .k = 1280, .n = 32768, .g = 1, .want_kc = 8, .want_mma = .m8_c32_r8 }, // wq_b
        .{ .k = 6144, .n = 25600, .g = 1, .want_kc = 8, .want_mma = .m8_c32_r8 }, // engram.wkv
    };
    for (shapes) |s| {
        const d1 = try dmx.planDispatch(1, s.k, s.n, s.g, true);
        try std.testing.expectEqual(s.want_kc, d1.kc);
        try std.testing.expectEqual(@as(u32, s.g), d1.grid_z);
        for (1..17) |r| {
            const dr = try dmx.planDispatch(@intCast(r), s.k, s.n, s.g, true);
            // Canonical K-chain count must never depend on row count (guarantees r=1 == r=8 invariance).
            try std.testing.expectEqual(s.want_kc, dr.kc);
            try std.testing.expectEqual(@as(u32, s.g), dr.grid_z);
            try std.testing.expect(dr.grid_x > 0 and dr.grid_y == 1 and dr.threads >= 64 and dr.threads <= 512);
        }
        const d8 = try dmx.planDispatch(8, s.k, s.n, s.g, true);
        try std.testing.expectEqual(s.want_mma, d8.kernel);
    }
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(0, 5120, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(17, 5120, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 16, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 16, 512, 1, true));
    try std.testing.expectError(error.BadDenseMxShape, dmx.planDispatch(1, 5120, 512, 0, true));
    try std.testing.expectError(error.Overflow, dmx.bytes(std.math.maxInt(u32) - 31, 64));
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
    pub var pipe_attempts: usize = 0;
    pub var last: Record = undefined;
    pub var dispatches: usize = 0;

    pub fn reset() void {
        live_libs = 0;
        live_pipes = 0;
        fail_lib = false;
        fail_pipe_at = null;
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

test "dense_mxfp4 PipelinesOf: unwind releases every library and pipeline on load failure and encodes exact buffers" {
    const FakePipes = dmx.PipelinesOf(FakeMetal);

    // Inject library build failure: zero leaks.
    FakeMetal.reset();
    FakeMetal.fail_lib = true;
    try std.testing.expectError(error.LibraryBuildFailed, FakePipes.load(.{}));
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);

    // Inject failure at every pipeline slot 0..13: every previously built pipeline must unwind to 0.
    const total_pipes = @typeInfo(dmx.Kernel).@"enum".field_names.len;
    for (0..total_pipes) |fail_idx| {
        FakeMetal.reset();
        FakeMetal.fail_pipe_at = fail_idx;
        try std.testing.expectError(error.PipelineInitFailed, FakePipes.load(.{}));
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
        try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
    }

    // Clean retry succeeds and encodes grouped wo_a (k=4096, n=1024, g=8) at r=1 (GEMV) and r=8 (MMA).
    FakeMetal.reset();
    const pipes = try FakePipes.load(.{});
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_libs);
    try std.testing.expectEqual(total_pipes, FakeMetal.live_pipes);

    const k: u32 = 4096;
    const n: u32 = 1024;
    const g: u32 = 8;
    const view_bytes = try dmx.bytes(k, n * g);
    const x_buf: FakeMetal.Buffer = .{ .id = 0x100000, .len = 16 * g * k * 2 + 64 };
    const v_buf: FakeMetal.Buffer = .{ .id = 0x200000, .len = view_bytes + 256 };
    const y_buf: FakeMetal.Buffer = .{ .id = 0x300000, .len = 16 * g * n * 2 + 64 };

    try pipes.encode(.{}, .{ .buf = x_buf, .off = 16 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_g8_r1", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 16), FakeMetal.last.buffers[0]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256), FakeMetal.last.buffers[1]);
    try std.testing.expectEqual(@as(usize, v_buf.id + 256 + (@as(usize, k) * n * g) / 2), FakeMetal.last.buffers[2]);
    try std.testing.expectEqual(@as(usize, y_buf.id + 12), FakeMetal.last.buffers[3]);
    try std.testing.expectEqual([4]u32{ k, n, 1, 0 }, FakeMetal.last.args);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(64, 1, 1), FakeMetal.last.threads);

    // 4-byte-only aligned X offset safely routes to bit-equal MMA without violating uint4 alignment.
    try pipes.encode(.{}, .{ .buf = x_buf, .off = 4 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 12 }, 1, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_m8_c32_r8", FakeMetal.last.pipeline);
    try std.testing.expectEqual(@as(usize, x_buf.id + 4), FakeMetal.last.buffers[0]);

    try pipes.encode(.{}, .{ .buf = x_buf, .off = 0 }, .{ .buf = v_buf, .off = 256 }, .{ .buf = y_buf, .off = 0 }, 8, k, n, g);
    try std.testing.expectEqualStrings("tf_dsv41_dense_mx_m8_c32_r8", FakeMetal.last.pipeline);
    try std.testing.expectEqual(FakeMetal.Size.of(32, 1, 8), FakeMetal.last.groups);
    try std.testing.expectEqual(FakeMetal.Size.of(256, 1, 1), FakeMetal.last.threads);

    pipes.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeMetal.live_pipes);
}
