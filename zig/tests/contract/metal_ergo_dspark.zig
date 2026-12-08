//! Metal kernel contract suite aggregating Ergo-dspark drafter, bf16_linear_verify_mvm, and ring compaction kernels.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const lin_k = @import("metal_ergo_dspark_linear.zig");
const row_sums_k = @import("metal_ergo_dspark_row_sums.zig");
const core_k = @import("metal_ergo_dspark_core.zig");
const attn_k = @import("metal_ergo_dspark_attn.zig");
const markov_k = @import("metal_ergo_dspark_markov.zig");
const chain_k = @import("metal_ergo_dspark_chain.zig");
const norm_k = @import("metal_ergo_norm.zig");

const g = contract.gates;

pub const Suite = struct {
    a: std.mem.Allocator,
    lin: std.ArrayList(*lin_k.Probe) = .empty,
    row_sums: std.ArrayList(*row_sums_k.Probe) = .empty,
    core: std.ArrayList(*core_k.Probe) = .empty,
    attn: std.ArrayList(*attn_k.Probe) = .empty,
    markov: std.ArrayList(*markov_k.Probe) = .empty,
    chain: std.ArrayList(*chain_k.Probe) = .empty,
    norm: std.ArrayList(*norm_k.Probe) = .empty,

    pub fn create(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        kernels: *std.ArrayList(g.Kernel),
        only: ?[]const u8,
    ) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        try lin_k.collect(a, device, queue, &s.lin, kernels, only);
        try row_sums_k.collect(a, device, queue, &s.row_sums, kernels, only);
        try core_k.collect(a, device, queue, &s.core, kernels, only);
        try attn_k.collect(a, device, queue, &s.attn, kernels, only);
        try markov_k.collect(a, device, queue, &s.markov, kernels, only);
        try chain_k.collect(a, device, queue, &s.chain, kernels, only);
        try norm_k.collect(a, device, queue, &s.norm, kernels, only);
        return s;
    }

    pub fn destroy(self: *Suite) void {
        for (self.lin.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.lin.deinit(self.a);
        for (self.row_sums.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.row_sums.deinit(self.a);
        for (self.core.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.core.deinit(self.a);
        for (self.attn.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.attn.deinit(self.a);
        for (self.markov.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.markov.deinit(self.a);
        for (self.chain.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.chain.deinit(self.a);
        for (self.norm.items) |p| {
            p.deinit();
            self.a.destroy(p);
        }
        self.norm.deinit(self.a);
        self.a.destroy(self);
    }
};
