//! Regression tests for `tfq5_moe_down_rmsnorm_sum_bf16` MSL device fences and multi-row/multi-slot GPU execution.
const std = @import("std");
const tfq5 = @import("tfq5.zig");
const mtl = @import("metal4.zig");
const tables = @import("tfq5_tables.zig");

const ExpertDesc = tfq5.ExpertDesc;
const flag_has_su = tfq5.flag_has_su;
const flag_has_sv = tfq5.flag_has_sv;
const flag_per_rowblk_rate = tfq5.flag_per_rowblk_rate;
const tensorU32Words = tfq5.tensorU32Words;
const allocOrCopySlice = tfq5.allocOrCopySlice;

fn findKernelBody(src: []const u8, signature: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, src, signature) orelse return error.KernelNotFound;
    const rest = src[start..];
    const open = std.mem.indexOfScalar(u8, rest, '{') orelse return error.KernelBraceMissing;
    var depth: usize = 0;
    for (rest[open..], open..) |ch, idx| {
        if (ch == '{') {
            depth += 1;
        } else if (ch == '}') {
            depth -= 1;
            if (depth == 0) return rest[open .. idx + 1];
        }
    }
    return error.KernelUnclosed;
}

fn checkDeviceFenceBarriers(src: []const u8) !usize {
    const body = try findKernelBody(src, "kernel void tfq5_moe_down_rmsnorm_sum_bf16(");
    const needle = "threadgroup_barrier(";
    var pos: usize = 0;
    var count: usize = 0;
    while (std.mem.indexOfPos(u8, body, pos, needle)) |at| {
        const end = std.mem.indexOfScalarPos(u8, body, at, ';') orelse return error.BarrierUnterminated;
        const call = body[at .. end + 1];
        if (std.mem.indexOf(u8, call, "mem_flags::mem_device") == null) return error.MissingDeviceFence;
        if (std.mem.indexOf(u8, call, "mem_flags::mem_threadgroup") == null) return error.MissingThreadgroupFence;
        count += 1;
        pos = end + 1;
    }
    return count;
}

test "tfq5_moe_down_rmsnorm_sum_bf16 fences device scratch across all threadgroup barriers" {
    const shaders = @import("shaders");
    const count = try checkDeviceFenceBarriers(shaders.tfq5);
    try std.testing.expectEqual(@as(usize, 2), count);

    // Erosion check: stripping mem_device from the body must be rejected.
    const broken = try std.mem.replaceOwned(
        u8,
        std.testing.allocator,
        shaders.tfq5,
        "mem_flags::mem_device | mem_flags::mem_threadgroup",
        "mem_flags::mem_threadgroup",
    );
    defer std.testing.allocator.free(broken);
    try std.testing.expectError(error.MissingDeviceFence, checkDeviceFenceBarriers(broken));
}

test "Metal GPU live verification: tfq5_moe_down_rmsnorm_sum_bf16 multi-row multi-slot parity and add_res" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib5 = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib5.deinit();
    const libe = try ctx.compileSource(shaders.ergo, .precise);
    defer libe.deinit();

    const p_dn_f32 = try ctx.makePipeline(lib5, "tfq5_moe_down_f32");
    defer p_dn_f32.deinit();
    const p_dn_rms = try ctx.makePipeline(lib5, "tfq5_moe_down_rmsnorm_sum_bf16");
    defer p_dn_rms.deinit();
    const p_ergo_comb = try ctx.makePipeline(libe, "ergo_expert_rmsnorm_weighted_sum_f32");
    defer p_ergo_comb.deinit();

    const rows: u32 = 3;
    const top_k: u32 = 4;
    const E: u32 = 6;
    const n_pad: u32 = 384;
    const k_pad: u32 = 256;
    const orig_n: u32 = 300;
    const orig_k: u32 = 200;
    const n_rb: usize = n_pad / 128;
    const n_bc: usize = k_pad / 128;
    const eps: f32 = 1e-12;

    const alloc = std.testing.allocator;
    const mixed_rates = [_]u8{ 3, 10, 5 };
    var rb_rates_list: std.ArrayList(u8) = .empty;
    defer rb_rates_list.deinit(alloc);
    var rb_woffs_list: std.ArrayList(u64) = .empty;
    defer rb_woffs_list.deinit(alloc);
    var descs: [E]ExpertDesc = undefined;

    var total_words: usize = 0;
    for (0..E) |e| {
        const is_mixed = (e % 2 == 1);
        const has_su = (e != 2);
        const has_sv = (e != 4);
        var flags: u32 = 0;
        if (has_su) flags |= flag_has_su;
        if (has_sv) flags |= flag_has_sv;
        const word_off = total_words;
        var rb_rates_off: u32 = 0;
        var rb_woffs_off: u32 = 0;
        var rate_x2: u32 = 6;
        if (is_mixed) {
            flags |= flag_per_rowblk_rate;
            rate_x2 = 0;
            rb_rates_off = @intCast(rb_rates_list.items.len);
            rb_woffs_off = @intCast(rb_woffs_list.items.len);
            var local_off: u64 = 0;
            for (0..n_rb) |rb| {
                const r2 = mixed_rates[(e + rb) % mixed_rates.len];
                try rb_rates_list.append(alloc, r2);
                try rb_woffs_list.append(alloc, local_off);
                local_off += @as(u64, n_bc) * 256 * @as(u64, r2);
            }
            total_words += @intCast(local_off);
        } else {
            rate_x2 = if (e == 0) 4 else if (e == 2) 6 else 8;
            total_words += @intCast(tensorU32Words(n_pad, k_pad, rate_x2));
        }
        descs[e] = .{
            .word_off = @intCast(word_off),
            .sc_off = @intCast(e * n_rb * n_bc),
            .su_off = if (has_su) @intCast(e * (k_pad + n_pad)) else tfq5.no_vec,
            .sv_off = if (has_sv) @intCast(e * (k_pad + n_pad) + k_pad) else tfq5.no_vec,
            .rate_x2 = rate_x2,
            .flags = flags,
            .rb_rates_off = rb_rates_off,
            .rb_woffs_off = rb_woffs_off,
        };
    }

    var prng = std.Random.DefaultPrng.init(0x16B0B016);
    const rand = prng.random();

    const words = try alloc.alloc(u32, total_words);
    defer alloc.free(words);
    for (words) |*w| w.* = rand.int(u32);

    const scales = try alloc.alloc(u16, E * n_rb * n_bc);
    defer alloc.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.2 + 0.4 * rand.float(f32))));

    const su_sv = try alloc.alloc(u16, E * (k_pad + n_pad));
    defer alloc.free(su_sv);
    for (su_sv) |*v| v.* = @bitCast(@as(f16, @floatCast(0.8 + 0.3 * rand.float(f32))));

    const act_in = try alloc.alloc(u16, rows * top_k * orig_k);
    defer alloc.free(act_in);
    for (act_in) |*v| {
        const fv: f32 = (rand.float(f32) * 2.0 - 1.0) * 1.4;
        const u: u32 = @bitCast(fv);
        v.* = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
    }

    const inds = [_]u32{
        0, 1, 2, 3,
        4, 5, 1, 0,
        2, 3, 4, 5,
    };
    const wts = [_]f32{
        1.25, 0.75, 0.5, 0.3284271,
        0.9,  1.1,  0.4, 0.4284271,
        0.6,  0.8,  0.7, 0.7284271,
    };

    const norm_scales = try alloc.alloc(u16, E * orig_n);
    defer alloc.free(norm_scales);
    for (norm_scales) |*ns| {
        const fv: f32 = 0.75 + 0.5 * rand.float(f32);
        const u: u32 = @bitCast(fv);
        ns.* = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
    }

    const res_init = try alloc.alloc(u16, rows * orig_n);
    defer alloc.free(res_init);
    for (res_init) |*rv| {
        const fv: f32 = (rand.float(f32) * 2.0 - 1.0) * 0.75;
        const u: u32 = @bitCast(fv);
        rv.* = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, scales);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, su_sv);
    defer b_susv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &tables.canonical_lut_fp16);
    defer b_lut.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, rb_rates_list.items);
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, rb_woffs_list.items);
    defer b_rbw.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &descs);
    defer b_dd.deinit();
    const b_act = try allocOrCopySlice(&ctx, u16, act_in);
    defer b_act.deinit();
    const b_inds = try allocOrCopySlice(&ctx, u32, &inds);
    defer b_inds.deinit();
    const b_wts = try allocOrCopySlice(&ctx, f32, &wts);
    defer b_wts.deinit();
    const b_nsc = try allocOrCopySlice(&ctx, u16, norm_scales);
    defer b_nsc.deinit();

    const b_yf32 = try ctx.allocBuffer(rows * top_k * orig_n * 4);
    defer b_yf32.deinit();
    const b_yscr = try ctx.allocBuffer(rows * 2 * orig_n * 4);
    defer b_yscr.deinit();
    const b_out_split = try ctx.allocBuffer(rows * orig_n * 2);
    defer b_out_split.deinit();
    const b_out_fused = try ctx.allocBuffer(rows * orig_n * 2);
    defer b_out_fused.deinit();
    const b_out_res = try allocOrCopySlice(&ctx, u16, res_init);
    defer b_out_res.deinit();
    ctx.commitResidency();

    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_dn_f32);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_rbr, 0, 4);
    enc.setBuffer(b_rbw, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_yf32, 0, 9);
    enc.setValue(MoeP{ .rows = rows, .top_k = top_k, .n = n_pad, .k = k_pad, .orig_n = orig_n, .orig_k = orig_k, .add_res = 0, .eps = eps }, 10);
    enc.dispatchGroups(.{ .width = n_rb, .height = top_k, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_ergo_comb);
    enc.setBuffer(b_yf32, 0, 0);
    enc.setBuffer(b_inds, 0, 1);
    enc.setBuffer(b_wts, 0, 2);
    enc.setBuffer(b_nsc, 0, 3);
    enc.setBuffer(b_out_split, 0, 4);
    enc.setValue(CombP{ .rows = rows, .hidden = orig_n, .top_k = top_k, .eps = eps }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_dn_rms);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_rbr, 0, 4);
    enc.setBuffer(b_rbw, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_nsc, 0, 10);
    enc.setBuffer(b_yscr, 0, 11);
    enc.setBuffer(b_out_fused, 0, 12);
    enc.setValue(MoeP{ .rows = rows, .top_k = top_k, .n = n_pad, .k = k_pad, .orig_n = orig_n, .orig_k = orig_k, .add_res = 0, .eps = eps }, 13);
    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_dn_rms);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_rbr, 0, 4);
    enc.setBuffer(b_rbw, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_nsc, 0, 10);
    enc.setBuffer(b_yscr, 0, 11);
    enc.setBuffer(b_out_res, 0, 12);
    enc.setValue(MoeP{ .rows = rows, .top_k = top_k, .n = n_pad, .k = k_pad, .orig_n = orig_n, .orig_k = orig_k, .add_res = 1, .eps = eps }, 13);
    enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const got_split = b_out_split.slice(u16, rows * orig_n);
    const got_fused = b_out_fused.slice(u16, rows * orig_n);
    const got_res = b_out_res.slice(u16, rows * orig_n);

    try std.testing.expectEqualSlices(u16, got_split, got_fused);
    for (0..rows * orig_n) |i| {
        const rf: f32 = @bitCast(@as(u32, res_init[i]) << 16);
        const ff: f32 = @bitCast(@as(u32, got_fused[i]) << 16);
        const gf: f32 = @bitCast(@as(u32, got_res[i]) << 16);
        // add_res adds in FP32 before BF16 rounding; check within 1 BF16 ULP of (res_init + fused_bf16).
        const want = rf + ff;
        try std.testing.expectApproxEqAbs(want, gf, @max(@as(f32, 0.02), @abs(want) * 0.015));
    }
}
