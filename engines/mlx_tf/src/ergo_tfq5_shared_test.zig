//! GPU parity and admission tests for global bf16_linear_mm FMA, TFQ5 shared experts, and BF16 shape guards.
const std = @import("std");
const ergo = @import("ergo.zig");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const shaders = @import("shaders");
const tfq5 = @import("tfq5.zig");
const tables = @import("tfq5_tables.zig");

const f32ToBf16 = ergo.f32ToBf16;
const bf16ToF32 = ergo.bf16ToF32;

pub fn testContext(capacity: usize) !mtl.Context {
    return mtl.Context.init(capacity) catch |err| switch (err) {
        error.NoMetalDevice => error.SkipZigTest,
        else => err,
    };
}

const StEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeFile(path: []const u8, data: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, data);
}

fn writeSafetensors(a: std.mem.Allocator, path: []const u8, entries: []const StEntry) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try hdr.append(a, ',');
        const head = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        defer a.free(head);
        try hdr.appendSlice(a, head);
        for (e.shape, 0..) |d, j| {
            if (j > 0) try hdr.append(a, ',');
            const ds = try std.fmt.allocPrint(a, "{d}", .{d});
            defer a.free(ds);
            try hdr.appendSlice(a, ds);
        }
        const tail = try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.data.len });
        defer a.free(tail);
        try hdr.appendSlice(a, tail);
        off += e.data.len;
    }
    try hdr.append(a, '}');
    while ((hdr.items.len & 7) != 0) try hdr.append(a, ' ');

    const total = 8 + hdr.items.len + off;
    const out = try a.alloc(u8, total);
    defer a.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (entries) |e| {
        @memcpy(out[cur .. cur + e.data.len], e.data);
        cur += e.data.len;
    }
    try writeFile(path, out);
}

const Tfp5Spec = struct {
    name: []const u8,
    R: u32,
    C: u32,
    orig_rows: ?u32 = null,
    rate_x2: u32,
    words: []const u32,
    scales: []const u16,
};

fn writeTfp5Shard(a: std.mem.Allocator, path: []const u8, specs: []const Tfp5Spec) !void {
    var total_sc: u64 = 0;
    var total_w: u64 = 0;
    for (specs) |s| {
        total_sc += s.scales.len;
        total_w += s.words.len;
    }
    const off_meta: u64 = @sizeOf(tfq5.Tfp5Header);
    const meta_end: u64 = off_meta + @as(u64, specs.len) * @sizeOf(tfq5.Tfp5TensorMeta);
    const off_scales: u64 = tfq5.align16K(@intCast(meta_end));
    const off_su_sv: u64 = tfq5.align16K(@intCast(off_scales + total_sc * 2));
    const off_weights: u64 = tfq5.align16K(@intCast(off_su_sv));
    const total_bytes: usize = tfq5.align16K(@intCast(off_weights + total_w * 4));

    const buf = try a.alloc(u8, total_bytes);
    defer a.free(buf);
    @memset(buf, 0);

    const hdr = tfq5.Tfp5Header{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(specs.len),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_sc,
        .total_weight_words = total_w,
    };
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&hdr));

    var sc_cur: u32 = 0;
    var w_cur: u64 = 0;
    for (specs, 0..) |s, i| {
        var meta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
        @memcpy(meta.name[0..s.name.len], s.name);
        meta.R = s.R;
        meta.C = s.C;
        meta.orig_R = s.orig_rows orelse s.R;
        meta.orig_C = s.C;
        meta.rate_x2 = s.rate_x2;
        meta.sc_off = sc_cur;
        meta.su_off = tfq5.no_vec;
        meta.sv_off = tfq5.no_vec;
        meta.word_off = w_cur;
        meta.word_count = s.words.len;
        meta.weight_xxh64 = tfq5.xxh64(std.mem.sliceAsBytes(s.words), 0);

        const m_off: usize = @intCast(off_meta + @as(u64, i) * @sizeOf(tfq5.Tfp5TensorMeta));
        @memcpy(buf[m_off .. m_off + @sizeOf(tfq5.Tfp5TensorMeta)], std.mem.asBytes(&meta));

        const sc_off_b: usize = @intCast(off_scales + @as(u64, sc_cur) * 2);
        @memcpy(buf[sc_off_b .. sc_off_b + s.scales.len * 2], std.mem.sliceAsBytes(s.scales));
        const w_off_b: usize = @intCast(off_weights + w_cur * 4);
        @memcpy(buf[w_off_b .. w_off_b + s.words.len * 4], std.mem.sliceAsBytes(s.words));
        sc_cur += @intCast(s.scales.len);
        w_cur += s.words.len;
    }
    try writeFile(path, buf);
}

fn dequantTfq5TransposedBf16(
    a: std.mem.Allocator,
    words: []const u32,
    scales: []const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
) ![]u16 {
    // Reconstruct W[R, C] by evaluating W * e_j for each column j, then store transposed [C, R] BF16.
    const x = try a.alloc(f32, C);
    defer a.free(x);
    const y = try a.alloc(f32, R);
    defer a.free(y);
    const out = try a.alloc(u16, @as(usize, C) * @as(usize, R));
    @memset(x, 0.0);
    for (0..C) |col| {
        x[col] = 1.0;
        tfq5.matvecCpu(words, scales, null, null, &tables.canonical_lut_fp16, null, null, R, C, rate_x2, x, y);
        x[col] = 0.0;
        for (0..R) |row| {
            out[col * R + row] = f32ToBf16(y[row]);
        }
    }
    return out;
}

fn fillDetF32(buf: []f32, seed: u64, scale: f32, bias: f32) void {
    var x: u64 = seed ^ 0x9E3779B97F4A7C15;
    for (buf) |*dst| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u = x *% 2685821657736338717;
        const f = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        dst.* = f * scale + bias;
    }
}

pub fn fillDetBf16(buf: []u16, seed: u64, scale: f32) void {
    var x: u64 = seed ^ 0xA0761D6478BD642F;
    for (buf) |*dst| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u = x *% 2685821657736338717;
        const f = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        dst.* = f32ToBf16(f * scale);
    }
}

pub const SharedMode = enum {
    tfq5_shared,
    bf16_dequant,
    f16_dequant,
    f32_dequant,
    bad_rank_1d,
    bad_shape_swapped,
    bad_truncated,
    bad_dtype_i32,
    bad_wqkv_shape,
    bad_gate_shape,
    bad_gate_dtype_i32,
    bad_tfq5_swapped,
    bad_tfq5_padded,
    bad_norm_shape,
};

pub fn writeSyntheticMoeErgo(a: std.mem.Allocator, dir_path: []const u8, mode: SharedMode) !void {
    // Non-square shared expert (H=256, S=128) catches shape-swap or transpose errors immediately.
    const H: usize = 256;
    const D0: usize = 256;
    const S: usize = 128;
    const E: usize = 4;
    const nh: usize = 4;
    const nkv: usize = 2;
    const hd: usize = 128;
    const qkv_out: usize = nh * hd + 2 * nkv * hd;
    const V: usize = 256;

    const cfg_json =
        \\{"architectures":["ErgoForCausalLM"],"model_type":"ergo","hidden_size":256,"num_hidden_layers":2,
        \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"vocab_size":256,"rms_norm_eps":1e-12,
        \\"rope_theta":1000000.0,"local_attention_window":8,"global_attention_every_n_layers":2,
        \\"global_attention_scale":1.0,"num_dense_blocks":1,"first_dense_intermediate_size":256,
        \\"moe_intermediate_size":128,"shared_intermediate_size":128,"num_routed_experts":4,
        \\"num_experts_per_tok":2,"max_position_embeddings":256,"eos_token_id":255}
    ;
    const cfg_path = try std.fs.path.join(a, &.{ dir_path, "config.json" });
    defer a.free(cfg_path);
    try writeFile(cfg_path, cfg_json);

    // Deterministic TFQ5 weights for layer 1 shared_up [S=128, H=256] and shared_down [H=256, S=128].
    const rate_x2: u32 = 8; // 4.0 bpw
    const up_words = try a.alloc(u32, @intCast(tfq5.tensorU32Words(S, H, rate_x2)));
    defer a.free(up_words);
    const dn_words = try a.alloc(u32, @intCast(tfq5.tensorU32Words(H, S, rate_x2)));
    defer a.free(dn_words);
    var prng = std.Random.DefaultPrng.init(0x51A8ED01);
    for (up_words) |*w| w.* = prng.random().int(u32);
    for (dn_words) |*w| w.* = prng.random().int(u32);

    const sc_val: u16 = @bitCast(@as(f16, 0.08));
    const up_scales = [_]u16{ sc_val, sc_val };
    const dn_scales = [_]u16{ sc_val, sc_val };

    const pw = tfq5.buildCanonicalPwV5();
    const pw_path = try std.fs.path.join(a, &.{ dir_path, tfq5.tables_filename });
    defer a.free(pw_path);
    try writeFile(pw_path, std.mem.asBytes(&pw));

    const routed_path = try std.fs.path.join(a, &.{ dir_path, "moe_L01.tffp5" });
    defer a.free(routed_path);
    var experts: [E * 2]Tfp5Spec = undefined;
    inline for (0..E) |i| {
        experts[2 * i] = .{ .name = std.fmt.comptimePrint("e{d}.up", .{i}), .R = S, .C = H, .rate_x2 = rate_x2, .words = up_words, .scales = &up_scales };
        experts[2 * i + 1] = .{ .name = std.fmt.comptimePrint("e{d}.down", .{i}), .R = H, .C = S, .rate_x2 = rate_x2, .words = dn_words, .scales = &dn_scales };
    }
    try writeTfp5Shard(a, routed_path, &experts);

    const shared_shard = mode == .tfq5_shared or mode == .bad_tfq5_swapped or mode == .bad_tfq5_padded;
    if (shared_shard) {
        const shard_path = try std.fs.path.join(a, &.{ dir_path, "dense.tffp5" });
        defer a.free(shard_path);
        const up_r: u32 = if (mode == .bad_tfq5_swapped) H else S;
        const up_c: u32 = if (mode == .bad_tfq5_swapped) S else H;
        try writeTfp5Shard(a, shard_path, &.{
            .{ .name = "layers.1.feed_forward.shared_up_proj", .R = up_r, .C = up_c, .orig_rows = if (mode == .bad_tfq5_padded) S - 1 else null, .rate_x2 = rate_x2, .words = up_words, .scales = &up_scales },
            .{ .name = "layers.1.feed_forward.shared_down_proj", .R = H, .C = S, .rate_x2 = rate_x2, .words = dn_words, .scales = &dn_scales },
        });
    }

    var specs: std.ArrayList(StEntry) = .empty;
    defer specs.deinit(a);
    var bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (bufs.items) |b| a.free(b);
        bufs.deinit(a);
    }
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }

    const addF32 = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(StEntry), bf: *std.ArrayList([]u8), name: []const u8, shape: []const usize, seed: u64, scale: f32, bias: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try alloc.alloc(u8, n * 4);
            try bf.append(alloc, raw);
            const fl: []f32 = @as([*]f32, @ptrCast(@alignCast(raw.ptr)))[0..n];
            fillDetF32(fl, seed, scale, bias);
            try sp.append(alloc, .{ .name = name, .dtype = "F32", .shape = shape, .data = raw });
        }
    }.call;

    const addBf16 = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(StEntry), bf: *std.ArrayList([]u8), name: []const u8, shape: []const usize, seed: u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try alloc.alloc(u8, n * 2);
            try bf.append(alloc, raw);
            const u16s: []u16 = @as([*]u16, @ptrCast(@alignCast(raw.ptr)))[0..n];
            fillDetBf16(u16s, seed, scale);
            try sp.append(alloc, .{ .name = name, .dtype = "BF16", .shape = shape, .data = raw });
        }
    }.call;

    const addZero = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(StEntry), bf: *std.ArrayList([]u8), name: []const u8, dtype: []const u8, shape: []const usize, nbytes: usize) !void {
            const raw = try alloc.alloc(u8, nbytes);
            @memset(raw, 0);
            try bf.append(alloc, raw);
            try sp.append(alloc, .{ .name = name, .dtype = dtype, .shape = shape, .data = raw });
        }
    }.call;

    const s_emb = [_]usize{ V, H };
    const s_h = [_]usize{H};
    const s_h_bad = [_]usize{H - 1};
    const s_hd = [_]usize{hd};
    const s_e = [_]usize{E};
    const s_qkv = [_]usize{ qkv_out, H };
    const s_qkv_bad = [_]usize{ qkv_out - 2, H };
    const s_wo = [_]usize{ H, nh * hd };
    const s_up = [_]usize{ D0, H };
    const s_dn = [_]usize{ H, D0 };
    const s_gk = [_]usize{ H, E };
    const s_gk_bad = [_]usize{ H, E + 1 };
    const s_en = [_]usize{ E, H };
    const s_hs = [_]usize{ H, S };
    const s_sh = [_]usize{ S, H };
    const s_1d = [_]usize{H * S};

    try addF32(a, &specs, &bufs, "tok_embeddings.weight", &s_emb, 11, 0.4, 0.0);
    try addF32(a, &specs, &bufs, "norm.weight", if (mode == .bad_norm_shape) &s_h_bad else &s_h, 12, 0.1, 1.0);
    try addBf16(a, &specs, &bufs, "output.weight", &s_emb, 13, 0.12);

    const NormSpec = struct { suffix: []const u8, is_hd: bool, scale: f32, bias: f32 };
    const norm_specs = [_]NormSpec{
        .{ .suffix = "attention_norm.weight", .is_hd = false, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "attention.q_norm.weight", .is_hd = true, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "attention.k_norm.weight", .is_hd = true, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "post_attention_norm.weight", .is_hd = false, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "post_attention_residual.scale", .is_hd = false, .scale = 0.3, .bias = -0.4 },
        .{ .suffix = "ffn_norm.weight", .is_hd = false, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "post_ffn_norm.weight", .is_hd = false, .scale = 0.1, .bias = 1.0 },
        .{ .suffix = "post_ffn_residual.scale", .is_hd = false, .scale = 0.3, .bias = -0.4 },
    };

    for (0..2) |li| {
        const base: u64 = 500 + li * 41;
        for (norm_specs, 0..) |ns, ni| {
            const nm = try std.fmt.allocPrint(a, "layers.{d}.{s}", .{ li, ns.suffix });
            try names.append(a, nm);
            try addF32(a, &specs, &bufs, nm, if (ns.is_hd) &s_hd else &s_h, base + 1 + ni, ns.scale, ns.bias);
        }
        const n_wqkv = try std.fmt.allocPrint(a, "layers.{d}.attention.wqkv.weight", .{li});
        const n_wo = try std.fmt.allocPrint(a, "layers.{d}.attention.wo.weight", .{li});
        try names.append(a, n_wqkv);
        try names.append(a, n_wo);
        try addBf16(a, &specs, &bufs, n_wqkv, if (li == 0 and mode == .bad_wqkv_shape) &s_qkv_bad else &s_qkv, base + 9, 0.08);
        try addBf16(a, &specs, &bufs, n_wo, &s_wo, base + 10, 0.08);

        if (li == 0) {
            try addBf16(a, &specs, &bufs, "layers.0.feed_forward.up_proj.weight", &s_up, base + 11, 0.08);
            try addBf16(a, &specs, &bufs, "layers.0.feed_forward.down_proj.weight", &s_dn, base + 12, 0.08);
        } else {
            if (mode == .bad_gate_shape) {
                try addZero(a, &specs, &bufs, "layers.1.feed_forward.gate_kernel", "BF16", &s_gk_bad, H * (E + 1) * 2);
            } else if (mode == .bad_gate_dtype_i32) {
                try addZero(a, &specs, &bufs, "layers.1.feed_forward.gate_kernel", "I32", &s_gk, H * E * 4);
            } else {
                try addBf16(a, &specs, &bufs, "layers.1.feed_forward.gate_kernel", &s_gk, base + 13, 0.08);
            }
            try addF32(a, &specs, &bufs, "layers.1.feed_forward.router_bias", &s_e, base + 14, 0.05, 0.0);
            try addBf16(a, &specs, &bufs, "layers.1.feed_forward.expert_output_norm.scale", &s_en, base + 15, 0.1);
            try addF32(a, &specs, &bufs, "layers.1.feed_forward.shared_expert_output_norm.scale", &s_h, base + 16, 0.1, 1.0);

            if (mode == .bf16_dequant or mode == .f16_dequant or mode == .f32_dequant) {
                const sup_t = try dequantTfq5TransposedBf16(a, up_words, &up_scales, S, H, rate_x2);
                defer a.free(sup_t);
                const sdn_t = try dequantTfq5TransposedBf16(a, dn_words, &dn_scales, H, S, rate_x2);
                defer a.free(sdn_t);
                for ([_]struct { name: []const u8, shape: []const usize, src: []const u16 }{
                    .{ .name = "layers.1.feed_forward.shared_up_proj", .shape = &s_hs, .src = sup_t },
                    .{ .name = "layers.1.feed_forward.shared_down_proj", .shape = &s_sh, .src = sdn_t },
                }) |item| {
                    const elem_sz: usize = if (mode == .f32_dequant) 4 else 2;
                    const dt = if (mode == .f32_dequant) "F32" else if (mode == .f16_dequant) "F16" else "BF16";
                    const raw = try a.alloc(u8, item.src.len * elem_sz);
                    try bufs.append(a, raw);
                    if (mode == .bf16_dequant) {
                        @memcpy(raw, std.mem.sliceAsBytes(item.src));
                    } else if (mode == .f16_dequant) {
                        const dst: []u16 = @as([*]u16, @ptrCast(@alignCast(raw.ptr)))[0..item.src.len];
                        for (dst, item.src) |*d, s| d.* = @bitCast(@as(f16, @floatCast(bf16ToF32(s))));
                    } else {
                        const dst: []f32 = @as([*]f32, @ptrCast(@alignCast(raw.ptr)))[0..item.src.len];
                        for (dst, item.src) |*d, s| d.* = bf16ToF32(s);
                    }
                    try specs.append(a, .{ .name = item.name, .dtype = dt, .shape = item.shape, .data = raw });
                }
            } else if (!shared_shard) {
                try addZero(a, &specs, &bufs, "layers.1.feed_forward.shared_down_proj", "BF16", &s_sh, S * H * 2);
                const up_name = "layers.1.feed_forward.shared_up_proj";
                switch (mode) {
                    .bad_rank_1d => try addZero(a, &specs, &bufs, up_name, "BF16", &s_1d, H * S * 2),
                    .bad_shape_swapped => try addZero(a, &specs, &bufs, up_name, "BF16", &s_sh, H * S * 2),
                    .bad_truncated => try addZero(a, &specs, &bufs, up_name, "BF16", &s_hs, H * S * 2 - 4),
                    .bad_dtype_i32 => try addZero(a, &specs, &bufs, up_name, "I32", &s_hs, H * S * 4),
                    .bad_wqkv_shape, .bad_gate_shape, .bad_gate_dtype_i32, .bad_norm_shape => try addZero(a, &specs, &bufs, up_name, "BF16", &s_hs, H * S * 2),
                    else => unreachable,
                }
            }
        }
    }

    const st_path = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });
    defer a.free(st_path);
    try writeSafetensors(a, st_path, specs.items);
}

test "bf16_linear_mm matches bf16_linear_mv1 with 0-ULP parity across rows 2..17 including cancellation" {
    var ctx = try testContext(32);
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.affine_any, .fast);
    defer lib.deinit();
    const p_mv1 = try ctx.makePipeline(lib, "bf16_linear_mv1");
    defer p_mv1.deinit();
    const p_mm = try ctx.makePipeline(lib, "bf16_linear_mm");
    defer p_mm.deinit();

    const K: u32 = 8192;
    const N: u32 = 256;
    const max_r: u32 = 17;

    const w_buf = try ctx.allocBuffer(@as(usize, N) * K * 2);
    defer w_buf.deinit();
    const x_buf = try ctx.allocBuffer(@as(usize, max_r) * K * 2);
    defer x_buf.deinit();
    const y_ref = try ctx.allocBuffer(@as(usize, max_r) * N * 2);
    defer y_ref.deinit();
    const y_mm = try ctx.allocBuffer(@as(usize, max_r) * N * 2);
    defer y_mm.deinit();

    const w = w_buf.slice(u16, @as(usize, N) * K);
    const x = x_buf.slice(u16, @as(usize, max_r) * K);
    fillDetBf16(w, 0xCAFE1001, 1.0);
    fillDetBf16(x, 0xCAFE2002, 1.0);

    // Directed cancellation in row 0 / col 0: dot() gives 0.0 (or 1.0 pairwise) while chained fma gives 2.0.
    for (0..K) |k| {
        w[k] = f32ToBf16(1.0);
        x[k] = f32ToBf16(0.0);
    }
    x[0] = f32ToBf16(16_777_216.0);
    x[1] = f32ToBf16(1.0);
    x[2] = f32ToBf16(1.0);
    x[3] = f32ToBf16(-16_777_216.0);
    ctx.commitResidency();

    // Compute exact reference via repeated 1-row bf16_linear_mv1.
    for (0..max_r) |r| {
        const params = model_mod.AffineParams{ .rows = 1, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_mv1);
        enc.setBuffer(x_buf, r * @as(usize, K) * 2, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_ref, r * @as(usize, N) * 2, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }
    const ref_vals = y_ref.slice(u16, @as(usize, max_r) * N);
    try std.testing.expectEqual(f32ToBf16(2.0), ref_vals[0]);

    for ([_]u32{ 2, 4, 8, 9, 10, 17 }) |rows| {
        @memset(y_mm.slice(u16, @as(usize, max_r) * N), 0);
        const params = model_mod.AffineParams{ .rows = rows, .N = N, .K = K, .ldx = K, .ldo = N, .bits = 0, .gs = 0, .sb_dtype = 0, .add_res = 0 };
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_mm);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_buf, 0, 1);
        enc.setBuffer(y_mm, 0, 2);
        enc.setValue(params, 3);
        enc.dispatchGroups(.{ .width = (N + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const got = y_mm.slice(u16, @as(usize, rows) * N);
        try std.testing.expectEqualSlices(u16, ref_vals[0 .. @as(usize, rows) * N], got);
    }
}

test "Ergo TFQ5 shared experts match dequantized BF16 and stay 0-ULP exact across verifyChain rows 2..9" {
    const a = std.testing.allocator;
    var ctx = try testContext(128);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "tfq5");
    try tmp.dir.createDirPath(std.Options.debug_io, "bf16");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const tfq_dir = try std.fs.path.join(a, &.{ base_dir, "tfq5" });
    defer a.free(tfq_dir);
    const bf_dir = try std.fs.path.join(a, &.{ base_dir, "bf16" });
    defer a.free(bf_dir);

    try writeSyntheticMoeErgo(a, tfq_dir, .tfq5_shared);
    try writeSyntheticMoeErgo(a, bf_dir, .bf16_dequant);

    var m_tfq = try model_mod.Model.init(a, &ctx, tfq_dir, .{ .max_context = 128 });
    defer m_tfq.deinit();
    var m_bf = try model_mod.Model.init(a, &ctx, bf_dir, .{ .max_context = 128 });
    defer m_bf.deinit();

    try std.testing.expect(m_tfq.w.layers[1].ergo.shared_up == .tfq5);
    try std.testing.expect(m_tfq.w.layers[1].ergo.shared_down == .tfq5);
    try std.testing.expect(m_bf.w.layers[1].ergo.shared_up == .bf16);
    try std.testing.expect(m_bf.w.layers[1].ergo.shared_down == .bf16);

    // 1. TFQ5-shared vs exact CPU-dequantized BF16 parity (cos > 0.9999 and identical greedy tokens).
    const prompt = [_]u32{ 5, 17, 42, 99, 123, 7, 19, 63, 111, 200 };
    var t_tfq = try m_tfq.prefill(&prompt, 64);
    var t_bf = try m_bf.prefill(&prompt, 64);
    try std.testing.expectEqual(t_bf, t_tfq);
    for (0..4) |_| {
        t_tfq = try m_tfq.stepWithLogits(t_tfq);
        t_bf = try m_bf.stepWithLogits(t_bf);
        try std.testing.expectEqual(t_bf, t_tfq);
    }
    const V = m_tfq.c.vocab_size;
    const l_tfq = m_tfq.logits_buf.slice(u16, V);
    const l_bf = m_bf.logits_buf.slice(u16, V);
    var dot_ab: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..V) |i| {
        const va: f64 = bf16ToF32(l_tfq[i]);
        const vb: f64 = bf16ToF32(l_bf[i]);
        dot_ab += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const cos = dot_ab / @sqrt(na * nb);
    try std.testing.expect(cos > 0.9999);

    // 2. 0-ULP bit-exact parity of verifyChain(rows) vs sequential step(1) for rows = 2, 4, 8, 9, 10 across ring wrap.
    const chain = [_]u32{ 31, 77, 12, 88, 145, 203, 9, 54, 176, 41 };
    for ([_]usize{ 2, 4, 8, 9, 10 }) |rows| {
        m_tfq.reset();
        _ = try m_tfq.prefill(&prompt, 64); // pos=10 > local_attention_window=8 (wraps ring)

        var seq_picks: [10]u32 = undefined;
        const seq_logits = try a.alloc(u16, rows * V);
        defer a.free(seq_logits);
        for (0..rows) |r| {
            seq_picks[r] = try m_tfq.stepWithLogits(chain[r]);
            @memcpy(seq_logits[r * V ..][0..V], m_tfq.logits_buf.slice(u16, V));
        }

        m_tfq.reset();
        _ = try m_tfq.prefill(&prompt, 64);
        const ver_picks = try m_tfq.verifyChain(chain[0..rows]);
        try std.testing.expectEqualSlices(u32, seq_picks[0..rows], ver_picks);
        try std.testing.expectEqualSlices(u16, seq_logits, m_tfq.logits_buf.slice(u16, rows * V));

        // Partial commitKeep + next step parity on the same TFQ5-shared model.
        const keep_n: usize = @min(rows, 3);
        const keep_rows = [_]u32{ 0, 1, 2 };
        try m_tfq.commitKeep(keep_rows[0..keep_n]);
        const after_ver = try m_tfq.step(chain[keep_n]);

        m_tfq.reset();
        _ = try m_tfq.prefill(&prompt, 64);
        for (0..keep_n) |r| _ = try m_tfq.step(chain[r]);
        const after_seq = try m_tfq.step(chain[keep_n]);
        try std.testing.expectEqual(after_seq, after_ver);
    }
}
