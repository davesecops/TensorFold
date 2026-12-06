const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;

pub const Mixed = struct {
    q27_cache: @import("metal_q27_qk_cache.zig").Suite,
    q27_qk: @import("metal_q27_qk.zig").Suite,
    q27_mixed: @import("metal_q27_mixed.zig").Suite,
    lfm3_suite: @import("metal_lfm3_suite.zig").Suite,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel)) Mixed {
        return .{
            .q27_cache = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .q27_qk = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .q27_mixed = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .lfm3_suite = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
        };
    }

    pub fn collect(m: *Mixed, only: ?[]const u8) !void {
        try m.q27_cache.collect(only);
        try m.q27_qk.collect(only);
        try m.q27_mixed.collect(only);
        try m.lfm3_suite.collect(only);
    }

    pub fn deinit(m: *Mixed) void {
        m.lfm3_suite.deinit();
        m.q27_mixed.deinit();
        m.q27_qk.deinit();
        m.q27_cache.deinit();
    }
};

pub const Stack = struct {
    a: std.mem.Allocator,
    picks: @import("metal_tree_round_picks.zig").Suite = .{},
    q27_stack: @import("metal_q27_stack.zig").Suite = .{},
    lfm2: @import("metal_lfm2_suite.zig").Suite,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel)) Stack {
        return .{
            .a = a,
            .lfm2 = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
        };
    }

    pub fn collect(s: *Stack, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        try s.picks.collect(s.a, device, queue, only, kernels);
        try s.q27_stack.collect(s.a, device, queue, only, kernels);
        try s.lfm2.collect(only);
    }

    pub fn deinit(s: *Stack) void {
        s.lfm2.deinit();
        s.q27_stack.deinit(s.a);
        s.picks.deinit(s.a);
    }
};
