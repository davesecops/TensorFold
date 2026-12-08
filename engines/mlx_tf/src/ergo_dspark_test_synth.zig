//! Deterministic synthetic checkpoint writers for Ergo-dspark unit and GPU parity tests.
const std = @import("std");
const ergo_mod = @import("ergo.zig");
const mtl = @import("metal4.zig");
const tfq5 = @import("tfq5.zig");
const test_options = @import("test_options");

pub fn mapMetalInitError(err: mtl.Error) anyerror {
    return switch (err) {
        error.NoMetalDevice => error.SkipZigTest,
        else => err,
    };
}

pub fn initTestContextWith(
    residency_capacity: usize,
    init_fn: *const fn (usize) mtl.Error!mtl.Context,
) !mtl.Context {
    var ctx = init_fn(residency_capacity) catch |err| return mapMetalInitError(err);
    if (test_options.force_simd) {
        ctx.force_simd = true;
        ctx.api = .metal3_serial;
    }
    return ctx;
}

pub fn initTestContext(residency_capacity: usize) !mtl.Context {
    return initTestContextWith(residency_capacity, mtl.Context.init);
}

pub const Tfq5DenseSpec = struct {
    name: []const u8,
    rows: u32,
    cols: u32,
    rate_x2: u32 = 9,
    scale: f32 = 0.08,
};

/// Write canonical PWV5 tables and a dense TFP5 shard with deterministic PRNG-packed weights.
pub fn writeSyntheticTfq5DenseShard(
    a: std.mem.Allocator,
    dir_path: []const u8,
    specs: []const Tfq5DenseSpec,
    prng: *std.Random.DefaultPrng,
) !void {
    var pw = tfq5.buildCanonicalPwV5();
    const pw_path = try std.fs.path.join(a, &.{ dir_path, tfq5.tables_filename });
    defer a.free(pw_path);
    {
        const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, pw_path, .{});
        defer f.close(std.Options.debug_io);
        try f.writeStreamingAll(std.Options.debug_io, std.mem.asBytes(&pw));
    }

    var total_scales: usize = 0;
    var total_words: usize = 0;
    for (specs) |sp| {
        total_scales += @as(usize, sp.rows / 128) * @as(usize, sp.cols / 128);
        total_words += tfq5.tensorU32Words(sp.rows, sp.cols, sp.rate_x2);
    }

    const off_meta: u64 = 64;
    const meta_end: usize = @as(usize, @intCast(off_meta)) + specs.len * @sizeOf(tfq5.Tfp5TensorMeta);
    const off_scales: u64 = tfq5.align16K(@max(meta_end, tfq5.page_size));
    const scales_len: usize = tfq5.align16K(@max(total_scales * 2, tfq5.page_size));
    const off_su_sv: u64 = off_scales + scales_len;
    const off_weights: u64 = off_su_sv;
    const weights_len: usize = tfq5.align16K(@max(total_words * 4, tfq5.page_size));
    const total_len: usize = @intCast(off_weights + weights_len);

    const file_buf = try a.alloc(u8, total_len);
    defer a.free(file_buf);
    @memset(file_buf, 0);

    const sc_all: []u16 = @as([*]u16, @ptrCast(@alignCast(file_buf.ptr + @as(usize, @intCast(off_scales)))))[0..total_scales];
    const wt_all: []u32 = @as([*]u32, @ptrCast(@alignCast(file_buf.ptr + @as(usize, @intCast(off_weights)))))[0..total_words];
    const rand = prng.random();

    var sc_cur: usize = 0;
    var wt_cur: usize = 0;
    for (specs, 0..) |sp, idx| {
        const n_sc: usize = @as(usize, sp.rows / 128) * @as(usize, sp.cols / 128);
        const n_wt: usize = tfq5.tensorU32Words(sp.rows, sp.cols, sp.rate_x2);
        const sc_bits: u16 = @bitCast(@as(f16, @floatCast(sp.scale)));
        @memset(sc_all[sc_cur..][0..n_sc], sc_bits);
        const wt_slice = wt_all[wt_cur..][0..n_wt];
        for (wt_slice) |*w| w.* = rand.int(u32);

        var meta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
        @memcpy(meta.name[0..sp.name.len], sp.name);
        meta.R = sp.rows;
        meta.C = sp.cols;
        meta.orig_R = sp.rows;
        meta.orig_C = sp.cols;
        meta.rate_x2 = sp.rate_x2;
        meta.sc_off = @intCast(sc_cur);
        meta.su_off = tfq5.no_vec;
        meta.sv_off = tfq5.no_vec;
        meta.word_off = @intCast(wt_cur);
        meta.word_count = @intCast(n_wt);
        meta.weight_xxh64 = tfq5.xxh64(std.mem.sliceAsBytes(wt_slice), 0);

        const m_off: usize = @as(usize, @intCast(off_meta)) + idx * @sizeOf(tfq5.Tfp5TensorMeta);
        @memcpy(file_buf[m_off..][0..@sizeOf(tfq5.Tfp5TensorMeta)], std.mem.asBytes(&meta));
        sc_cur += n_sc;
        wt_cur += n_wt;
    }

    var hdr = tfq5.Tfp5Header{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(specs.len),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_scales,
        .total_weight_words = total_words,
    };
    @memcpy(file_buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&hdr));

    const shard_path = try std.fs.path.join(a, &.{ dir_path, "dense.tffp5" });
    defer a.free(shard_path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, shard_path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, file_buf);
}

const TestTensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeSafetensorsFile(a: std.mem.Allocator, path: []const u8, tensors: []const TestTensorSpec) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var data_off: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(a, ',');
        const end_off = data_off + t.data.len;
        const entry = try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        defer a.free(entry);
        try hdr.appendSlice(a, entry);
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try hdr.append(a, ',');
            const ds = try std.fmt.allocPrint(a, "{d}", .{dim});
            defer a.free(ds);
            try hdr.appendSlice(a, ds);
        }
        const tail = try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ data_off, end_off });
        defer a.free(tail);
        try hdr.appendSlice(a, tail);
        data_off = end_off;
    }
    try hdr.append(a, '}');
    while ((hdr.items.len & 7) != 0) try hdr.append(a, ' ');

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, 8 + hdr.items.len + data_off);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, @intCast(hdr.items.len), .little);
    try out.appendSlice(a, &len_bytes);
    try out.appendSlice(a, hdr.items);
    for (tensors) |t| try out.appendSlice(a, t.data);

    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, out.items);
}

fn fillDetF32(buf: []f32, seed: u64, scale: f32) void {
    var x: u64 = seed ^ 0x9E3779B97F4A7C15;
    for (buf) |*dst| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u = x *% 2685821657736338717;
        const f = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        dst.* = f * scale;
    }
}

fn fillDetBf16(buf: []u16, seed: u64, scale: f32) void {
    if (scale == 0.0) {
        @memset(buf, 0);
        return;
    }
    var x: u64 = seed ^ 0xA0761D6478BD642F;
    for (buf) |*dst| {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const u = x *% 2685821657736338717;
        const f = @as(f32, @floatFromInt(@as(i32, @bitCast(@as(u32, @truncate(u >> 32)))))) / 2147483648.0;
        dst.* = ergo_mod.f32ToBf16(f * scale);
    }
}

pub fn writeSyntheticErgoTarget(a: std.mem.Allocator, dir_path: []const u8) !void {
    return writeSyntheticErgoTargetInner(a, dir_path, 0.15);
}

/// Write a synthetic Ergo target with zeroed output.weight so target logits are exact Uniform(512).
pub fn writeUniformErgoTarget(a: std.mem.Allocator, dir_path: []const u8) !void {
    return writeSyntheticErgoTargetInner(a, dir_path, 0.0);
}

fn writeSyntheticErgoTargetInner(a: std.mem.Allocator, dir_path: []const u8, output_scale: f32) !void {
    const H: usize = 256;
    const D0: usize = 512;
    const nh: usize = 4;
    const nkv: usize = 2;
    const hd: usize = 128;
    const qkv_out: usize = nh * hd + 2 * nkv * hd;
    const V: usize = 512;
    const n_layers: usize = 8;

    const cfg_json =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 256,
        \\  "num_hidden_layers": 8,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "vocab_size": 512,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "local_attention_window": 16,
        \\  "global_attention_every_n_layers": 4,
        \\  "global_attention_scale": 1.0,
        \\  "num_dense_blocks": 8,
        \\  "first_dense_intermediate_size": 512,
        \\  "moe_intermediate_size": 256,
        \\  "shared_intermediate_size": 256,
        \\  "num_experts": 4,
        \\  "num_experts_per_tok": 2,
        \\  "max_position_embeddings": 1024,
        \\  "eos_token_id": 511
        \\}
    ;
    const cfg_path = try std.fs.path.join(a, &.{ dir_path, "config.json" });
    defer a.free(cfg_path);
    {
        const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, cfg_path, .{});
        defer f.close(std.Options.debug_io);
        try f.writeStreamingAll(std.Options.debug_io, cfg_json);
    }

    var specs: std.ArrayList(TestTensorSpec) = .empty;
    defer specs.deinit(a);
    var bufs_to_free: std.ArrayList([]u8) = .empty;
    defer {
        for (bufs_to_free.items) |b| a.free(b);
        bufs_to_free.deinit(a);
    }
    var names_to_free: std.ArrayList([]u8) = .empty;
    defer {
        for (names_to_free.items) |n| a.free(n);
        names_to_free.deinit(a);
    }

    const addF32 = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(TestTensorSpec), bf: *std.ArrayList([]u8), name: []const u8, shape: []const usize, seed: u64, scale: f32, bias_val: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try alloc.alloc(u8, n * 4);
            try bf.append(alloc, raw);
            const fl: []f32 = @as([*]f32, @ptrCast(@alignCast(raw.ptr)))[0..n];
            fillDetF32(fl, seed, scale);
            for (fl) |*v| v.* += bias_val;
            try sp.append(alloc, .{ .name = name, .dtype = "F32", .shape = shape, .data = raw });
        }
    }.call;

    const addBf16 = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(TestTensorSpec), bf: *std.ArrayList([]u8), name: []const u8, shape: []const usize, seed: u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try alloc.alloc(u8, n * 2);
            try bf.append(alloc, raw);
            const u16s: []u16 = @as([*]u16, @ptrCast(@alignCast(raw.ptr)))[0..n];
            fillDetBf16(u16s, seed, scale);
            try sp.append(alloc, .{ .name = name, .dtype = "BF16", .shape = shape, .data = raw });
        }
    }.call;

    const s_emb = try a.dupe(usize, &.{ V, H });
    defer a.free(s_emb);
    const s_h = try a.dupe(usize, &.{H});
    defer a.free(s_h);
    const s_hd = try a.dupe(usize, &.{hd});
    defer a.free(s_hd);
    const s_qkv = try a.dupe(usize, &.{ qkv_out, H });
    defer a.free(s_qkv);
    const s_wo = try a.dupe(usize, &.{ H, nh * hd });
    defer a.free(s_wo);
    const s_up = try a.dupe(usize, &.{ D0, H });
    defer a.free(s_up);
    const s_dn = try a.dupe(usize, &.{ H, D0 });
    defer a.free(s_dn);

    try addF32(a, &specs, &bufs_to_free, "tok_embeddings.weight", s_emb, 101, 0.5, 0.0);
    try addF32(a, &specs, &bufs_to_free, "norm.weight", s_h, 102, 0.1, 1.0);
    try addBf16(a, &specs, &bufs_to_free, "output.weight", s_emb, 103, output_scale);

    for (0..n_layers) |li| {
        const base: u64 = 1000 + li * 37;
        const n_an = try std.fmt.allocPrint(a, "layers.{d}.attention_norm.weight", .{li});
        const n_qn = try std.fmt.allocPrint(a, "layers.{d}.attention.q_norm.weight", .{li});
        const n_kn = try std.fmt.allocPrint(a, "layers.{d}.attention.k_norm.weight", .{li});
        const n_pan = try std.fmt.allocPrint(a, "layers.{d}.post_attention_norm.weight", .{li});
        const n_par = try std.fmt.allocPrint(a, "layers.{d}.post_attention_residual.scale", .{li});
        const n_fn = try std.fmt.allocPrint(a, "layers.{d}.ffn_norm.weight", .{li});
        const n_pfn = try std.fmt.allocPrint(a, "layers.{d}.post_ffn_norm.weight", .{li});
        const n_pfr = try std.fmt.allocPrint(a, "layers.{d}.post_ffn_residual.scale", .{li});
        const n_wqkv = try std.fmt.allocPrint(a, "layers.{d}.attention.wqkv.weight", .{li});
        const n_wo = try std.fmt.allocPrint(a, "layers.{d}.attention.wo.weight", .{li});
        const n_up = try std.fmt.allocPrint(a, "layers.{d}.feed_forward.up_proj.weight", .{li});
        const n_dn = try std.fmt.allocPrint(a, "layers.{d}.feed_forward.down_proj.weight", .{li});
        for ([_][]u8{ n_an, n_qn, n_kn, n_pan, n_par, n_fn, n_pfn, n_pfr, n_wqkv, n_wo, n_up, n_dn }) |nm| {
            try names_to_free.append(a, nm);
        }

        try addF32(a, &specs, &bufs_to_free, n_an, s_h, base + 1, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_qn, s_hd, base + 2, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_kn, s_hd, base + 3, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_pan, s_h, base + 4, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_par, s_h, base + 5, 0.5, -0.5);
        try addF32(a, &specs, &bufs_to_free, n_fn, s_h, base + 6, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_pfn, s_h, base + 7, 0.1, 1.0);
        try addF32(a, &specs, &bufs_to_free, n_pfr, s_h, base + 8, 0.5, -0.5);
        try addBf16(a, &specs, &bufs_to_free, n_wqkv, s_qkv, base + 9, 0.08);
        try addBf16(a, &specs, &bufs_to_free, n_wo, s_wo, base + 10, 0.08);
        try addBf16(a, &specs, &bufs_to_free, n_up, s_up, base + 11, 0.08);
        try addBf16(a, &specs, &bufs_to_free, n_dn, s_dn, base + 12, 0.08);
    }

    const st_path = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });
    defer a.free(st_path);
    try writeSafetensorsFile(a, st_path, specs.items);
}

pub fn writeSyntheticDsparkDraft(a: std.mem.Allocator, dir_path: []const u8, sliding_window: u32) !void {
    return writeSyntheticDsparkDraftInner(a, dir_path, sliding_window, 512, "[0, 1, 3, 5, 7]", 5, 0.15, &.{});
}

/// Write a synthetic DSpark drafter with zeroed markov_w2 so coupled uniform targets give exact Q = P = Uniform(512).
pub fn writeUniformDsparkDraft(a: std.mem.Allocator, dir_path: []const u8, sliding_window: u32) !void {
    return writeSyntheticDsparkDraftInner(a, dir_path, sliding_window, 512, "[0, 1, 3, 5, 7]", 5, 0.0, &.{});
}

/// Write a synthetic DSpark drafter with custom vocab size and target tap layers (for dense or MoE targets).
pub fn writeSyntheticDsparkDraftCustom(
    a: std.mem.Allocator,
    dir_path: []const u8,
    sliding_window: u32,
    vocab_size: usize,
    target_layers_json: []const u8,
    num_taps: usize,
) !void {
    return writeSyntheticDsparkDraftInner(a, dir_path, sliding_window, vocab_size, target_layers_json, num_taps, 0.15, &.{});
}

pub const MarkovTransition = struct {
    prev: u32,
    next: u32,
};

/// Write a synthetic DSpark drafter whose Markov head proposes `next` after `prev` for every planted transition.
pub fn writeGuidedDsparkDraft(
    a: std.mem.Allocator,
    dir_path: []const u8,
    sliding_window: u32,
    transitions: []const MarkovTransition,
) !void {
    return writeSyntheticDsparkDraftInner(a, dir_path, sliding_window, 512, "[0, 1, 3, 5, 7]", 5, 0.15, transitions);
}

fn writeSyntheticDsparkDraftInner(
    a: std.mem.Allocator,
    dir_path: []const u8,
    sliding_window: u32,
    vocab_size: usize,
    target_layers_json: []const u8,
    num_taps: usize,
    markov_w2_scale: f32,
    transitions: []const MarkovTransition,
) !void {
    const H: usize = 256;
    const inter: usize = 512;
    const nh: usize = 4;
    const nkv: usize = 2;
    const hd: usize = 128;
    const V: usize = vocab_size;
    const R: usize = 32;
    const n_layers: usize = 2;

    if (transitions.len > R) return error.TooManyMarkovTransitions;
    for (transitions) |tr| {
        if (tr.prev >= V or tr.next >= V) return error.InvalidMarkovTransition;
    }

    const cfg_json = try std.fmt.allocPrint(a,
        \\{{
        \\  "architectures": ["DSparkDraftModel"],
        \\  "model_type": "qwen3",
        \\  "block_size": 8,
        \\  "hidden_size": 256,
        \\  "intermediate_size": 512,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 4,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "vocab_size": {d},
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000,
        \\  "sliding_window": {d},
        \\  "layer_types": ["sliding_attention", "sliding_attention"],
        \\  "markov_head_type": "vanilla",
        \\  "markov_rank": 32,
        \\  "enable_confidence_head": true,
        \\  "confidence_head_with_markov": true,
        \\  "dflash_config": {{
        \\    "mask_token_id": 4,
        \\    "projector_type": "dspark",
        \\    "target_layer_ids": {s},
        \\    "markov_rank": 32,
        \\    "enable_confidence_head": true,
        \\    "confidence_head_with_markov": true
        \\  }}
        \\}}
    , .{ V, sliding_window, target_layers_json });
    defer a.free(cfg_json);

    const cfg_path = try std.fs.path.join(a, &.{ dir_path, "config.json" });
    defer a.free(cfg_path);
    {
        const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, cfg_path, .{});
        defer f.close(std.Options.debug_io);
        try f.writeStreamingAll(std.Options.debug_io, cfg_json);
    }

    var specs: std.ArrayList(TestTensorSpec) = .empty;
    defer specs.deinit(a);
    var bufs_to_free: std.ArrayList([]u8) = .empty;
    defer {
        for (bufs_to_free.items) |b| a.free(b);
        bufs_to_free.deinit(a);
    }
    var names_to_free: std.ArrayList([]u8) = .empty;
    defer {
        for (names_to_free.items) |n| a.free(n);
        names_to_free.deinit(a);
    }

    const addBf16 = struct {
        fn call(alloc: std.mem.Allocator, sp: *std.ArrayList(TestTensorSpec), bf: *std.ArrayList([]u8), name: []const u8, shape: []const usize, seed: u64, scale: f32, bias_val: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try alloc.alloc(u8, n * 2);
            try bf.append(alloc, raw);
            const u16s: []u16 = @as([*]u16, @ptrCast(@alignCast(raw.ptr)))[0..n];
            fillDetBf16(u16s, seed, scale);
            if (bias_val != 0.0) {
                for (u16s) |*v| v.* = ergo_mod.f32ToBf16(ergo_mod.bf16ToF32(v.*) + bias_val);
            }
            try sp.append(alloc, .{ .name = name, .dtype = "BF16", .shape = shape, .data = raw });
        }
    }.call;

    const s_1 = try a.dupe(usize, &.{1});
    defer a.free(s_1);
    const s_cw = try a.dupe(usize, &.{ 1, H + R });
    defer a.free(s_cw);
    const s_fc = try a.dupe(usize, &.{ H, num_taps * H });
    defer a.free(s_fc);
    const s_h = try a.dupe(usize, &.{H});
    defer a.free(s_h);
    const s_hd = try a.dupe(usize, &.{hd});
    defer a.free(s_hd);
    const s_q = try a.dupe(usize, &.{ nh * hd, H });
    defer a.free(s_q);
    const s_kv = try a.dupe(usize, &.{ nkv * hd, H });
    defer a.free(s_kv);
    const s_o = try a.dupe(usize, &.{ H, nh * hd });
    defer a.free(s_o);
    const s_gu = try a.dupe(usize, &.{ inter, H });
    defer a.free(s_gu);
    const s_dn = try a.dupe(usize, &.{ H, inter });
    defer a.free(s_dn);
    const s_mk = try a.dupe(usize, &.{ V, R });
    defer a.free(s_mk);

    // Place 2-byte confidence_head.proj.bias first to exercise unaligned safetensors offsets.
    try addBf16(a, &specs, &bufs_to_free, "confidence_head.proj.bias", s_1, 201, 0.1, 0.2);
    try addBf16(a, &specs, &bufs_to_free, "confidence_head.proj.weight", s_cw, 202, 0.05, 0.0);
    try addBf16(a, &specs, &bufs_to_free, "fc.weight", s_fc, 203, 0.05, 0.0);
    try addBf16(a, &specs, &bufs_to_free, "hidden_norm.weight", s_h, 204, 0.1, 1.0);
    try addBf16(a, &specs, &bufs_to_free, "norm.weight", s_h, 205, 0.1, 1.0);
    if (transitions.len == 0) {
        try addBf16(a, &specs, &bufs_to_free, "markov_head.markov_w1.weight", s_mk, 206, 0.15, 0.0);
        try addBf16(a, &specs, &bufs_to_free, "markov_head.markov_w2.weight", s_mk, 207, markov_w2_scale, 0.0);
    } else {
        // One rank slot per transition: dot(w2[next], w1[prev]) dominates every base logit.
        const names = [_][]const u8{ "markov_head.markov_w1.weight", "markov_head.markov_w2.weight" };
        for (names, 0..) |name, which| {
            const raw = try a.alloc(u8, V * R * 2);
            try bufs_to_free.append(a, raw);
            @memset(raw, 0);
            const vals: []u16 = @as([*]u16, @ptrCast(@alignCast(raw.ptr)))[0 .. V * R];
            for (transitions, 0..) |tr, slot| {
                const row: usize = if (which == 0) tr.prev else tr.next;
                vals[row * R + slot] = ergo_mod.f32ToBf16(8.0);
            }
            try specs.append(a, .{ .name = name, .dtype = "BF16", .shape = s_mk, .data = raw });
        }
    }

    for (0..n_layers) |li| {
        const base: u64 = 3000 + li * 29;
        const n_in = try std.fmt.allocPrint(a, "layers.{d}.input_layernorm.weight", .{li});
        const n_pn = try std.fmt.allocPrint(a, "layers.{d}.post_attention_layernorm.weight", .{li});
        const n_qn = try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_norm.weight", .{li});
        const n_kn = try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_norm.weight", .{li});
        const n_qp = try std.fmt.allocPrint(a, "layers.{d}.self_attn.q_proj.weight", .{li});
        const n_kp = try std.fmt.allocPrint(a, "layers.{d}.self_attn.k_proj.weight", .{li});
        const n_vp = try std.fmt.allocPrint(a, "layers.{d}.self_attn.v_proj.weight", .{li});
        const n_op = try std.fmt.allocPrint(a, "layers.{d}.self_attn.o_proj.weight", .{li});
        const n_gp = try std.fmt.allocPrint(a, "layers.{d}.mlp.gate_proj.weight", .{li});
        const n_up = try std.fmt.allocPrint(a, "layers.{d}.mlp.up_proj.weight", .{li});
        const n_dp = try std.fmt.allocPrint(a, "layers.{d}.mlp.down_proj.weight", .{li});
        for ([_][]u8{ n_in, n_pn, n_qn, n_kn, n_qp, n_kp, n_vp, n_op, n_gp, n_up, n_dp }) |nm| {
            try names_to_free.append(a, nm);
        }

        try addBf16(a, &specs, &bufs_to_free, n_in, s_h, base + 1, 0.1, 1.0);
        try addBf16(a, &specs, &bufs_to_free, n_pn, s_h, base + 2, 0.1, 1.0);
        try addBf16(a, &specs, &bufs_to_free, n_qn, s_hd, base + 3, 0.1, 1.0);
        try addBf16(a, &specs, &bufs_to_free, n_kn, s_hd, base + 4, 0.1, 1.0);
        try addBf16(a, &specs, &bufs_to_free, n_qp, s_q, base + 5, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_kp, s_kv, base + 6, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_vp, s_kv, base + 7, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_op, s_o, base + 8, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_gp, s_gu, base + 9, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_up, s_gu, base + 10, 0.08, 0.0);
        try addBf16(a, &specs, &bufs_to_free, n_dp, s_dn, base + 11, 0.08, 0.0);
    }

    const st_path = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });
    defer a.free(st_path);
    try writeSafetensorsFile(a, st_path, specs.items);
}

/// Write a synthetic BPE tokenizer mapping printable ASCII 32..126 to IDs 32..126 for chat prompts.
pub fn writeAsciiTokenizer(a: std.mem.Allocator, dir_path: []const u8, vocab_size: usize) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..vocab_size) |i| {
        if (i > 0) try buf.append(a, ',');
        if (i >= 32 and i <= 126) {
            const ch: u8 = @intCast(i);
            const entry = switch (ch) {
                '"' => try std.fmt.allocPrint(a, "\"\\\"\":{d}", .{i}),
                '\\' => try std.fmt.allocPrint(a, "\"\\\\\":{d}", .{i}),
                else => try std.fmt.allocPrint(a, "\"{c}\":{d}", .{ ch, i }),
            };
            defer a.free(entry);
            try buf.appendSlice(a, entry);
        } else {
            const entry = try std.fmt.allocPrint(a, "\"t{d}\":{d}", .{ i, i });
            defer a.free(entry);
            try buf.appendSlice(a, entry);
        }
    }
    try buf.appendSlice(a, "},\"merges\":[]}}");
    const path = try std.fs.path.join(a, &.{ dir_path, "tokenizer.json" });
    defer a.free(path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, buf.items);
}
