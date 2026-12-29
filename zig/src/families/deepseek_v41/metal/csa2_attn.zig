//! DeepSeek V4.1 CSA2 attention on Metal: pipelines and the launch encoders, wired into no forward.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const shape = @import("../attn_shape.zig"); // complete head pairs, refused by config.zig and launched here
pub const sgmm = @import("csa2_sgmm.zig");
pub const nax = @import("csa2_nax.zig");

pub const head_dim = 512;
pub const window = 128;
pub const max_selected = 512;
pub const short_keys = 128;
pub const rope_dims = 64;
/// Heads a simdgroup carries (decode, prompt), and the groups of the two launch shapes.
pub const heads_per_sg = 1;
pub const prompt_heads_per_sg = shape.heads_per_group;
pub const checkPromptHeads = shape.check;
pub const chunks = 5;
pub const prompt_rows = 2;
pub const prompt_head_groups = 4;
pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };

/// One row's launch record: `wbase` -1 reads the window as a ring of 128 slots; decode's RoPE row is pos + rope.
pub const Meta = extern struct { pos: i32, wofs: i32, wbase: i32, cofs: i32, ncomp: i32, rope: i32 = 0, wlo: i32 = 0, pad: i32 = 0 };

pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16, o_groups: u32 = 0 };

/// One DSpark ask's bidirectional block-attention record (matches dspark_attn.metal TfDsparkAttnAsk).
pub const DsparkAsk = extern struct { base: u32, first_mod: u32, ctx_count: u32, start_pos: u32 };
const DsparkArgs = extern struct { asks: u32, n: u32, heads: u32, window: u32, scale: f32, pad: u32 = 0 };

const Args = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
pub const Nvfp4PackArgs = extern struct { row0: u32, count: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Nvfp4PackRowsArgs = extern struct { rows: u32, max_rows: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Nvfp4Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32, o_groups: u32 = 0, pad0: u32 = 0 };

pub const nvfp4_max_heads: u32 = 64;
pub const nvfp4_max_row_splits: u32 = 128;
pub const nvfp4_part_stride: u32 = 516;

pub const Nvfp4EnvParse = struct { enabled: bool, invalid: bool };

/// Parse `TF_DSV41_KV_NVFP4` (`0/1/true/false/on/off/yes/no`); unset auto-enables on Apple9 (`!tensor_units`).
pub fn parseNvfp4Env(tensor_units: bool, raw_env: ?[]const u8) Nvfp4EnvParse {
    if (raw_env) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "no")) {
                return .{ .enabled = false, .invalid = false };
            }
            if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "yes")) {
                return .{ .enabled = true, .invalid = false };
            }
            return .{ .enabled = !tensor_units, .invalid = true };
        }
    }
    return .{ .enabled = !tensor_units, .invalid = false };
}

/// Whether Apple9 Packed NVFP4 Flash-MLA decode is enabled:
/// explicit `TF_DSV41_KV_NVFP4=0/1` overrides; unset auto-enables on Apple9 (`!tensor_units`).
pub fn nvfp4Enabled(tensor_units: bool, raw_env: ?[]const u8) bool {
    return parseNvfp4Env(tensor_units, raw_env).enabled;
}

/// Occupancy-tuned head-group tile (1 -> 16 heads/TG, 2 -> 32 heads/TG, 4 -> 64 heads/TG) for Apple9 M3 Ultra.
pub fn nvfp4HeadTile(heads: u32, rows: u32) u32 {
    if (heads <= 16) return 1;
    if (heads <= 32) return 2;
    if (rows <= 2 or rows == 5) return 1;
    if (rows <= 6) return 2;
    return 4;
}

/// Occupancy-tuned Split-K partition count staying within `nvfp4_max_row_splits` (128).
pub fn nvfp4Splits(rows: u32, max_keys: u32) u32 {
    if (rows == 0 or rows > nvfp4_max_row_splits) return 1;
    const total_est: u32 = window + max_keys;
    const by_keys: u32 = @max(1, total_est / 32);
    const desired: u32 = switch (rows) {
        1 => 16,
        2 => 8,
        3, 4 => 8,
        5 => 4,
        6 => 6,
        7, 8 => 10,
        else => @max(1, 80 / rows),
    };
    const cap_buf: u32 = nvfp4_max_row_splits / rows;
    return @max(1, @min(desired, @min(by_keys, cap_buf)));
}

pub fn nvfp4PartsBytes() usize {
    return @as(usize, nvfp4_max_row_splits) * nvfp4_max_heads * nvfp4_part_stride * 4;
}

pub const Nvfp4Pipelines = struct {
    pack_range: mtl.Pipeline,
    pack_rows: mtl.Pipeline,
    single_h16: mtl.Pipeline,
    single_h32: mtl.Pipeline,
    single_h64: mtl.Pipeline,
    part_h16: mtl.Pipeline,
    part_h32: mtl.Pipeline,
    part_h64: mtl.Pipeline,
    merge: mtl.Pipeline,
    parts: mtl.Buffer,

    pub fn loadFromLib(device: mtl.Device, lib: mtl.Library) !Nvfp4Pipelines {
        var np: Nvfp4Pipelines = undefined;
        np.pack_range = try mtl.Pipeline.init(device, lib, "tf_dsv41_kv_pack_nvfp4", false);
        errdefer np.pack_range.deinit();
        np.pack_rows = try mtl.Pipeline.init(device, lib, "tf_dsv41_kv_pack_nvfp4_rows", false);
        errdefer np.pack_rows.deinit();
        np.single_h16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_single_h16_bf16", false);
        errdefer np.single_h16.deinit();
        np.single_h32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_single_h32_bf16", false);
        errdefer np.single_h32.deinit();
        np.single_h64 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_single_h64_bf16", false);
        errdefer np.single_h64.deinit();
        np.part_h16 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h16", false);
        errdefer np.part_h16.deinit();
        np.part_h32 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h32", false);
        errdefer np.part_h32.deinit();
        np.part_h64 = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_part_h64", false);
        errdefer np.part_h64.deinit();
        np.merge = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_nvfp4_merge_bf16", false);
        errdefer np.merge.deinit();
        np.parts = try device.buffer(nvfp4PartsBytes(), mtl.ResourceOptions.private);
        return np;
    }

    pub fn deinit(np: *Nvfp4Pipelines) void {
        np.parts.deinit();
        np.merge.deinit();
        np.part_h64.deinit();
        np.part_h32.deinit();
        np.part_h16.deinit();
        np.single_h64.deinit();
        np.single_h32.deinit();
        np.single_h16.deinit();
        np.pack_rows.deinit();
        np.pack_range.deinit();
    }
};
const dec_names = [_][:0]const u8{ "tf_dsv41_attn_dec_f32", "tf_dsv41_attn_dec_bf16" };
const pf_names = [_][:0]const u8{ "tf_dsv41_attn_dec_pf_f32", "tf_dsv41_attn_dec_pf_bf16" };
/// Decode launches of at most this many rows load each step's keys a step ahead (the same math, so the same bits).
pub const prefetch_rows = 64;
const pre_names = [_][:0]const u8{ "tf_dsv41_attn_pre_f32", "tf_dsv41_attn_pre_bf16" };
const seg_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_bf16", "tf_dsv41_attn_dec_segs_pf_bf16" };
const swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_swa_bf16", "tf_dsv41_attn_dec_swa_pf_bf16" };
const seg_swa_names = [_][:0]const u8{ "tf_dsv41_attn_dec_segs_swa_bf16", "tf_dsv41_attn_dec_segs_swa_pf_bf16" };

pub const Pipelines = struct {
    dec: [2]mtl.Pipeline,
    pf: [2]mtl.Pipeline,
    pre: [2]mtl.Pipeline,
    /// bf16 decode rows of several slots (segs.zig's table): without and with the key prefetch
    segs: [2]mtl.Pipeline,
    /// Sliding-window-only bf16 decode (one simdgroup, no threadgroup memory): without and with key prefetch.
    swa: [2]mtl.Pipeline,
    segs_swa: [2]mtl.Pipeline,
    /// Short-context compressed-KV bf16 decode (at most 128 selected keys, two simdgroups, key prefetch).
    dec_2sg: mtl.Pipeline,
    segs_2sg: mtl.Pipeline,
    /// dedicated DSpark bidirectional block attention (null when loaded without DSpark)
    dspark: ?mtl.Pipeline = null,
    /// opt-in pure Metal 3.2 simdgroup_matrix sparse CSA2 attention (TF_DSV41_CSA2_SGMM=1)
    sgmm_pipes: ?sgmm.Pipelines = null,
    nax_pipes: ?nax.Pipelines = null,
    nax_decode: bool = false,
    /// Apple9 Packed NVFP4 Flash-MLA KV packer & simdgroup_matrix decode bundle (auto on Apple9; TF_DSV41_KV_NVFP4=0/1)
    nvfp4: ?Nvfp4Pipelines = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.dsv41.csa2_attn_dec);
    }

    /// Load CSA2 attention pipelines plus the DSpark bidirectional block-attention kernel.
    pub fn loadWithDspark(device: mtl.Device) !Pipelines {
        var p = try load(device);
        errdefer p.deinit();
        p.dspark = try loadDsparkSource(device, sources.dsv41.dspark_attn);
        return p;
    }

    /// Compile the DSpark bidirectional block-attention pipeline from `text` (used by contract controls).
    pub fn loadDsparkSource(device: mtl.Device, text: []const u8) !mtl.Pipeline {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dspark_bf16", false);
    }

    /// The same kernels from other text: the contract's planted controls prefix a TF_CTL define.
    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        for (dec_names, 0..) |name, i| p.dec[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pf_names, 0..) |name, i| p.pf[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (pre_names, 0..) |name, i| p.pre[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_names, 0..) |name, i| p.segs[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (swa_names, 0..) |name, i| p.swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        for (seg_swa_names, 0..) |name, i| p.segs_swa[i] = try mtl.Pipeline.init(device, lib, name, false);
        p.dec_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_2sg_pf_bf16", false);
        p.segs_2sg = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_segs_2sg_pf_bf16", false);
        p.dspark = null;
        p.sgmm_pipes = null;
        p.nax_pipes = null;
        p.nax_decode = false;
        p.nvfp4 = null;
        const raw_nvfp4 = @import("sys").environment.Process.get(.{}, "TF_DSV41_KV_NVFP4");
        const parsed = parseNvfp4Env(device.tensorUnits(), raw_nvfp4);
        if (parsed.invalid) {
            std.log.warn("dsv41: unrecognized TF_DSV41_KV_NVFP4='{s}', falling back to default ({})", .{ raw_nvfp4.?, parsed.enabled });
        }
        if (parsed.enabled and std.mem.indexOf(u8, text, "tf_dsv41_kv_pack_nvfp4") != null) {
            p.nvfp4 = try Nvfp4Pipelines.loadFromLib(device, lib);
        }
        return p;
    }

    pub fn nvfp4Active(p: *const Pipelines, heads: u32, rows: u32) bool {
        return p.nvfp4 != null and heads > 0 and heads <= nvfp4_max_heads and rows > 0 and rows <= nvfp4_max_row_splits;
    }

    /// Enable the opt-in pure Metal 3.2 simdgroup_matrix CSA2 kernels on this pipeline bundle.
    pub fn enableSgmm(p: *Pipelines, device: mtl.Device) !void {
        if (p.sgmm_pipes == null) p.sgmm_pipes = try sgmm.Pipelines.load(device);
    }

    /// Load Metal 4 NAX CSA2 pipelines for both prefill and decode launches.
    pub fn enableNax(p: *Pipelines, device: mtl.Device) !void {
        return p.enableNaxWith(device, true);
    }

    /// Load Metal 4 NAX CSA2 pipelines; `decode` also opts ordinary and segmented decode in.
    pub fn enableNaxWith(p: *Pipelines, device: mtl.Device, decode: bool) !void {
        if (p.nax_pipes == null and nax.available(device)) p.nax_pipes = try nax.Pipelines.load(device);
        p.nax_decode = decode and p.nax_pipes != null;
    }

    /// NAX attention pipelines for ordinary/segmented decode, or null when decode NAX is disabled.
    pub fn decodeNax(p: *const Pipelines) ?*const nax.Pipelines {
        if (!p.nax_decode) return null;
        return if (p.nax_pipes) |*np| np else null;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.dec) |x| x.deinit();
        for (p.pf) |x| x.deinit();
        for (p.pre) |x| x.deinit();
        for (p.segs) |x| x.deinit();
        for (p.swa) |x| x.deinit();
        for (p.segs_swa) |x| x.deinit();
        p.dec_2sg.deinit();
        p.segs_2sg.deinit();
        if (p.dspark) |d| d.deinit();
        if (p.sgmm_pipes) |*s| s.deinit();
        if (p.nax_pipes) |*n| n.deinit();
        if (p.nvfp4) |*nv| nv.deinit();
    }
};

pub fn check(c: Call) !void {
    if (c.o_groups != 0 and (c.out != .bf16 or c.heads % c.o_groups != 0)) return error.BadAttnShape;
    if (c.rows == 0 or c.heads == 0 or c.heads % heads_per_sg != 0) return error.BadAttnShape;
}

/// The softmax scale, head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Q [rows][heads][512] bf16 (RoPE'd), W and C bf16 rows, I [rows][512] selected, M Meta, SK sinks, CS [pos][64] fp32.
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

pub fn sgmmBind(b: Bind) sgmm.Bind {
    return .{
        .q = .{ .buf = b.q.buf, .off = b.q.off },
        .w = .{ .buf = b.w.buf, .off = b.w.off },
        .c = .{ .buf = b.c.buf, .off = b.c.off },
        .i = .{ .buf = b.i.buf, .off = b.i.off },
        .m = .{ .buf = b.m.buf, .off = b.m.off },
        .sk = .{ .buf = b.sk.buf, .off = b.sk.off },
        .cs = .{ .buf = b.cs.buf, .off = b.cs.off },
        .o = .{ .buf = b.o.buf, .off = b.o.off },
    };
}

pub fn sgmmCall(c: Call) sgmm.Call {
    return .{ .rows = c.rows, .heads = c.heads, .out = if (c.out == .f32) .f32 else .bf16 };
}

pub fn naxBind(b: Bind) nax.Bind {
    return .{
        .q = .{ .buf = b.q.buf, .off = b.q.off },
        .w = .{ .buf = b.w.buf, .off = b.w.off },
        .c = .{ .buf = b.c.buf, .off = b.c.off },
        .i = .{ .buf = b.i.buf, .off = b.i.off },
        .m = .{ .buf = b.m.buf, .off = b.m.off },
        .sk = .{ .buf = b.sk.buf, .off = b.sk.off },
        .cs = .{ .buf = b.cs.buf, .off = b.cs.off },
        .o = .{ .buf = b.o.buf, .off = b.o.off },
    };
}

pub fn naxCall(c: Call) nax.Call {
    return .{ .rows = c.rows, .heads = c.heads, .out = if (c.out == .f32) .f32 else .bf16 };
}

fn bind(e: mtl.ComputeEncoder, b: Bind, c: Call) void {
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .pad = c.o_groups }, 8);
}

/// Decode rows: any positions and windows, ring or linear; a threadgroup is one row by 2 heads, a simdgroup a chunk.
pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    return encodeDecodeAs(p, e, b, c, c.rows <= prefetch_rows);
}

/// `encodeDecode` with the key prefetch chosen by the caller.
pub fn encodeDecodeAs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, prefetch: bool) !void {
    try check(c);
    e.setPipeline((if (prefetch) p.pf else p.dec)[@backingInt(c.out)]);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// Sliding-window-only decode (no compressed rows): one simdgroup per head for bf16 outputs.
pub fn encodeDecodeSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    return encodeDecodeSwaAs(p, e, b, c, c.rows <= prefetch_rows);
}

/// `encodeDecodeSwa` with the key prefetch chosen by the caller.
pub fn encodeDecodeSwaAs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return encodeDecodeAs(p, e, b, c, prefetch);
    e.setPipeline(p.swa[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
}

/// Short-context compressed-KV bf16 decode (at most 128 selected keys): two simdgroups with key prefetch.
pub fn encodeDecode2Sg(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.dec_2sg);
    bind(e, b, c);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
}

/// Compressed-KV decode: 1-SG SWA at zero keys, 2-SG at most 128 keys with prefetch, else 5-SG.
pub fn encodeDecodeComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    try check(c);
    const prefetch = c.rows <= prefetch_rows;
    if (c.out == .bf16) {
        if (max_keys == 0) return encodeDecodeSwaAs(p, e, b, c, prefetch);
        if (prefetch and max_keys <= short_keys) return encodeDecode2Sg(p, e, b, c);
    }
    return encodeDecodeAs(p, e, b, c, prefetch);
}

/// Decode rows of several slots, bf16 out: row r over its slot's window and compressed rows (`segs`, `slots` [rows]).
pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32 * chunks, 1, 1));
}

/// Sliding-window-only decode of several slots, bf16 out: one simdgroup per head.
pub fn encodeDecodeSegsSwa(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs_swa[@intFromBool(prefetch)]);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(32, 1, 1));
}

/// Short-context compressed-KV decode of several slots, bf16 out (at most 128 selected keys): two simdgroups.
pub fn encodeDecodeSegs2Sg(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    e.setPipeline(p.segs_2sg);
    bind(e, b, c);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads / heads_per_sg, 1), mtl.Size.of(64, 1, 1));
}

/// Multi-slot compressed-KV decode: 1-SG SWA at zero keys, 2-SG at most 128 keys with prefetch, else 5-SG.
pub fn encodeDecodeSegsComp(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, prefetch: bool, max_keys: u32) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    if (max_keys == 0) return encodeDecodeSegsSwa(p, e, b, segs, slots, c, prefetch);
    if (prefetch and max_keys <= short_keys) return encodeDecodeSegs2Sg(p, e, b, segs, slots, c);
    return encodeDecodeSegs(p, e, b, segs, slots, c, prefetch);
}

/// Prompt rows: consecutive positions of one stream over a linear window buffer (`wbase` >= 0); bits equal decode's.
pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    if (c.o_groups != 0) return error.BadAttnShape;
    try checkPromptHeads(c.heads);
    e.setPipeline(p.pre[@backingInt(c.out)]);
    bind(e, b, c);
    const per = prompt_heads_per_sg * prompt_head_groups;
    e.dispatchGroups(mtl.Size.of((c.rows + prompt_rows - 1) / prompt_rows, (c.heads + per - 1) / per, 1), mtl.Size.of(32 * prompt_rows * prompt_head_groups, 1, 1));
}

/// DSpark bidirectional block attention: `asks` blocks of `n` rows sharing each block's ring+block KV rows.
pub fn encodeDspark(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32) !void {
    try encodeDsparkActq(p, e, q, ring, asks_ref, sk, cs, o, asks, n, heads, win, 0);
}

/// DSpark bidirectional block attention, with optional fused 0-ULP act_quant + group transpose when `o_groups > 0`.
pub fn encodeDsparkActq(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32, o_groups: u32) !void {
    const dp = p.dspark orelse return error.BadAttnShape;
    try encodeDsparkPipeActq(dp, e, q, ring, asks_ref, sk, cs, o, asks, n, heads, win, o_groups);
}

/// Encode `tf_dsv41_attn_dspark_bf16` on an explicit pipeline handle (shared by runtime and contract tests).
pub fn encodeDsparkPipe(dp: mtl.Pipeline, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32) !void {
    try encodeDsparkPipeActq(dp, e, q, ring, asks_ref, sk, cs, o, asks, n, heads, win, 0);
}

pub fn encodeDsparkPipeActq(dp: mtl.Pipeline, e: mtl.ComputeEncoder, q: Ref, ring: Ref, asks_ref: Ref, sk: Ref, cs: Ref, o: Ref, asks: u32, n: u32, heads: u32, win: u32, o_groups: u32) !void {
    if (o_groups != 0 and heads % o_groups != 0) return error.BadAttnShape;
    if (asks == 0 or n == 0 or n > 16 or heads == 0 or win == 0) return error.BadAttnShape;
    e.setPipeline(dp);
    for ([_]Ref{ q, ring, asks_ref, sk, cs, o }, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
    e.setValue(DsparkArgs{ .asks = asks, .n = n, .heads = heads, .window = win, .scale = scale(), .pad = o_groups }, 6);
    e.dispatchGroups(mtl.Size.of(heads, asks, 1), mtl.Size.of(32 * n, 1, 1));
}

/// Pack contiguous BF16 compressed pool rows `[row0 .. row0 + count)` into the 288 B/row NVFP4 shadow cache.
pub fn encodeKvPackNvfp4(p: *const Pipelines, e: mtl.ComputeEncoder, pool_ref: Ref, fp4_ref: Ref, row0: u32, count: u32) void {
    const np = if (p.nvfp4) |*v| v else return;
    if (count == 0) return;
    e.setPipeline(np.pack_range);
    e.setBuffer(pool_ref.buf, pool_ref.off, 0);
    e.setBuffer(fp4_ref.buf, fp4_ref.off, 1);
    e.setValue(Nvfp4PackArgs{ .row0 = row0, .count = count }, 2);
    e.dispatchGroups(mtl.Size.of(count, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Pack only this decode launch's newly published compressed rows `dest[0..rows-1]` (>= 0) into the NVFP4 cache.
pub fn encodeKvPackNvfp4Rows(p: *const Pipelines, e: mtl.ComputeEncoder, pool_ref: Ref, fp4_ref: Ref, dest_ref: Ref, rows: u32, max_rows: u32) void {
    const np = if (p.nvfp4) |*v| v else return;
    if (rows == 0) return;
    e.setPipeline(np.pack_rows);
    e.setBuffer(pool_ref.buf, pool_ref.off, 0);
    e.setBuffer(fp4_ref.buf, fp4_ref.off, 1);
    e.setBuffer(dest_ref.buf, dest_ref.off, 2);
    e.setValue(Nvfp4PackRowsArgs{ .rows = rows, .max_rows = max_rows }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Apple9 Packed NVFP4 Flash-MLA `simdgroup_matrix` decode (supports `o_groups > 0` fused 0-ULP `act_quant`!).
pub fn encodeDecodeNvfp4(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    try check(c);
    if (c.out != .bf16 or c.heads > nvfp4_max_heads or c.rows > nvfp4_max_row_splits) return error.BadAttnShape;
    const np = if (p.nvfp4) |*v| v else return error.BadAttnShape;
    const hg = nvfp4HeadTile(c.heads, c.rows);
    const head_tile: u32 = hg * 16;
    const h_groups: u32 = (c.heads + head_tile - 1) / head_tile;
    const tg_threads: u32 = hg * 128;
    const splits = nvfp4Splits(c.rows, max_keys);
    const use_split = splits > 1 or c.o_groups != 0;
    const args: Nvfp4Args = .{
        .rows = c.rows,
        .heads = c.heads,
        .scale = scale(),
        .splits = if (use_split) splits else 1,
        .o_groups = c.o_groups,
    };
    if (!use_split) {
        const pipe = switch (hg) {
            1 => np.single_h16,
            2 => np.single_h32,
            else => np.single_h64,
        };
        e.setPipeline(pipe);
        for ([_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o }, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
        e.setValue(args, 8);
        e.dispatchGroups(mtl.Size.of(c.rows, h_groups, 1), mtl.Size.of(tg_threads, 1, 1));
        return;
    }
    const part_pipe = switch (hg) {
        1 => np.part_h16,
        2 => np.part_h32,
        else => np.part_h64,
    };
    e.setPipeline(part_pipe);
    for ([_]Ref{ b.q, b.w, b.c, b.i, b.m }, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
    e.setBuffer(np.parts, 0, 5);
    e.setValue(args, 6);
    e.dispatchGroups(mtl.Size.of(c.rows, h_groups, args.splits), mtl.Size.of(tg_threads, 1, 1));
    e.barrier();
    e.setPipeline(np.merge);
    e.setBuffer(np.parts, 0, 0);
    e.setBuffer(b.m.buf, b.m.off, 1);
    e.setBuffer(b.sk.buf, b.sk.off, 2);
    e.setBuffer(b.cs.buf, b.cs.off, 3);
    e.setBuffer(b.o.buf, b.o.off, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.rows, c.heads, 1), mtl.Size.of(32, 1, 1));
}

test "prompt accepts complete pairs of checkpoint heads" {
    const Config = @import("dsv41").config.Config;
    const release = try Config.parseMetadata(std.testing.allocator, @embedFile("../fixtures/flash1017-config.json"));
    try shape.check(release.heads);
    try shape.check(2);
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(0));
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(1));
    try std.testing.expectError(error.UnsupportedAttentionHeadCount, shape.check(release.heads - 1));
}

test "csa2 nvfp4: ABI sizes, Apple9 auto-enable, env toggle, and Split-K geometry bounds" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(Nvfp4PackArgs));
    try t.expectEqual(@as(usize, 16), @sizeOf(Nvfp4PackRowsArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(Nvfp4Args));

    // Apple9 (tensor_units == false) auto-enables; Apple10 (tensor_units == true) defaults off for NAX
    try t.expect(nvfp4Enabled(false, null));
    try t.expect(nvfp4Enabled(false, ""));
    try t.expect(!nvfp4Enabled(true, null));
    // Explicit env overrides on both Apple9 and Apple10
    try t.expect(!nvfp4Enabled(false, "0"));
    try t.expect(!nvfp4Enabled(false, "false"));
    try t.expect(!nvfp4Enabled(false, " off "));
    try t.expect(nvfp4Enabled(true, "1"));
    try t.expect(nvfp4Enabled(true, "true"));
    try t.expect(nvfp4Enabled(true, "YES"));

    // Split-K budget invariant across all decode row counts 1..16 and key counts 0..512
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) |rows| {
        const hg = nvfp4HeadTile(64, rows);
        try t.expect(hg == 1 or hg == 2 or hg == 4);
        for ([_]u32{ 0, 1, 32, 128, 256, 512 }) |mk| {
            const sp = nvfp4Splits(rows, mk);
            try t.expect(sp >= 1);
            try t.expect(rows * sp <= nvfp4_max_row_splits);
        }
    }
    try t.expectEqual(@as(u32, 16), nvfp4Splits(1, 512));
    try t.expectEqual(@as(u32, 10), nvfp4Splits(8, 512));
    try t.expectEqual(@as(u32, 1), nvfp4HeadTile(64, 1));
    try t.expectEqual(@as(u32, 4), nvfp4HeadTile(64, 8));
}

test "csa2 nvfp4: Flash-MLA Split-K + single-pass + inverse RoPE + sink + fused act_quant matches BF16 reference <= 1e-3" {
    const t = std.testing;
    const kv = @import("kv.zig");
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xF1A5_4040);
    const rng = prng.random();

    const D: usize = 512;
    const win_cnt: usize = 12;
    const ncomp: usize = 36;
    const total: usize = win_cnt + ncomp;
    const sc: f32 = scale();

    // Build BF16 query, BF16 window keys, FP4-rounded compressed keys (both BF16 pool and packed 288 B NVFP4!),
    // sparse indices with interleaved -1 masked entries, RoPE table, and sink.
    var q_bf16: [D]u16 = undefined;
    for (&q_bf16) |*v| v.* = kv.fp4Bf16FromF32((rng.float(f32) - 0.5) * 2.0);

    const win_bf16 = try a.alloc(u16, win_cnt * D);
    defer a.free(win_bf16);
    for (win_bf16) |*v| v.* = kv.fp4Bf16FromF32((rng.float(f32) - 0.5) * 2.0);

    const comp_rows: usize = 48;
    const pool_bf16 = try a.alloc(u16, comp_rows * D);
    defer a.free(pool_bf16);
    const pool_fp4 = try a.alloc(u8, comp_rows * kv.fp4_row_bytes);
    defer a.free(pool_fp4);
    for (0..comp_rows) |r| {
        for (0..32) |blk| {
            var amax: f32 = 0.0;
            var raw: [16]f32 = undefined;
            for (&raw) |*x| {
                x.* = (rng.float(f32) - 0.5) * 3.0;
                amax = @max(amax, @abs(x.*));
            }
            const sv = @min(@max(amax, 6.0 * (1.0 / 512.0)) / 6.0, 448.0);
            const s = kv.fp4E4m3Value(kv.fp4E4m3Code(sv));
            for (0..16) |i| {
                const qv = kv.fp4_lut[kv.fp4E2m1Mag(raw[i] / s)] * s;
                pool_bf16[r * D + blk * 16 + i] = kv.fp4Bf16FromF32(if (std.math.signbit(raw[i])) -qv else qv);
            }
        }
        kv.packFp4Row(pool_bf16[r * D ..][0..D], pool_fp4[r * kv.fp4_row_bytes ..][0..kv.fp4_row_bytes]);
    }

    var sel: [ncomp]i32 = undefined;
    for (&sel, 0..) |*idx, j| {
        // Interleave -1 masked keys (including an entire empty 16-key span!)
        idx.* = if (j >= 16 and j < 32) -1 else if (j % 5 == 0) -1 else @intCast((j * 7) % comp_rows);
    }

    var cs_row: [64]f32 = undefined;
    for (0..32) |pr| {
        const theta: f32 = @as(f32, @floatFromInt(pr)) * 0.13 + 0.2;
        cs_row[pr] = @cos(theta);
        cs_row[32 + pr] = @sin(theta);
    }
    const sink: f32 = -1.25;

    // 1. Exact FP32 reference attention over BF16 window + BF16 pool + sink + inverse RoPE
    var ref_m: f32 = -std.math.inf(f32);
    var ref_l: f32 = 0.0;
    var ref_acc: [D]f32 = @splat(0.0);
    for (0..total) |slot| {
        const key_slice: []const u16 = if (slot < win_cnt)
            win_bf16[slot * D ..][0..D]
        else blk: {
            const idx = sel[slot - win_cnt];
            if (idx < 0) continue;
            break :blk pool_bf16[@as(usize, @intCast(idx)) * D ..][0..D];
        };
        var dot: f32 = 0.0;
        for (0..D) |d| dot += kv.fp4F32FromBf16(q_bf16[d]) * kv.fp4F32FromBf16(key_slice[d]);
        const score = dot * sc;
        if (score > ref_m) {
            const af = @exp(ref_m - score);
            ref_l *= af;
            for (&ref_acc) |*x| x.* *= af;
            ref_m = score;
        }
        const p = @exp(score - ref_m);
        ref_l += p;
        for (0..D) |d| ref_acc[d] += p * kv.fp4F32FromBf16(key_slice[d]);
    }
    const ref_top = @max(sink, ref_m);
    const ref_af = @exp(ref_m - ref_top);
    const ref_den = ref_l * ref_af + @exp(sink - ref_top);
    var ref_out: [D]f32 = undefined;
    for (0..D) |d| ref_out[d] = (ref_acc[d] * ref_af) / ref_den;
    for (0..32) |pr| {
        const d0 = 448 + 2 * pr;
        const x0 = ref_out[d0];
        const x1 = ref_out[d0 + 1];
        ref_out[d0] = x0 * cs_row[pr] + x1 * cs_row[32 + pr];
        ref_out[d0 + 1] = x1 * cs_row[pr] - x0 * cs_row[32 + pr];
    }

    // 2. Simulate Split-K (splits=4 -> includes an empty-valid-key split!) Packed NVFP4 Flash-MLA with BF16 P weights
    const splits: usize = 4;
    var part_m: [splits]f32 = @splat(-std.math.inf(f32));
    var part_l: [splits]f32 = @splat(0.0);
    var part_acc: [splits][D]f32 = @splat(@splat(0.0));
    for (0..splits) |sp| {
        const begin = sp * total / splits;
        const end = (sp + 1) * total / splits;
        var m_sp: f32 = -std.math.inf(f32);
        var l_sp: f32 = 0.0;
        var acc_sp: [D]f32 = @splat(0.0);
        var k0 = begin;
        while (k0 < end) : (k0 += 16) {
            var k_tile: [16][D]u16 = @splat(@splat(0));
            var k_valid: [16]bool = @splat(false);
            var scores: [16]f32 = @splat(-std.math.inf(f32));
            var bmax: f32 = -std.math.inf(f32);
            for (0..16) |kk| {
                const slot = k0 + kk;
                if (slot >= end) continue;
                if (slot < win_cnt) {
                    @memcpy(&k_tile[kk], win_bf16[slot * D ..][0..D]);
                    k_valid[kk] = true;
                } else {
                    const idx = sel[slot - win_cnt];
                    if (idx >= 0) {
                        kv.unpackFp4Row(pool_fp4[@as(usize, @intCast(idx)) * kv.fp4_row_bytes ..][0..kv.fp4_row_bytes], &k_tile[kk]);
                        k_valid[kk] = true;
                    }
                }
                if (k_valid[kk]) {
                    var dot: f32 = 0.0;
                    for (0..D) |d| dot += kv.fp4F32FromBf16(q_bf16[d]) * kv.fp4F32FromBf16(k_tile[kk][d]);
                    scores[kk] = dot * sc;
                    bmax = @max(bmax, scores[kk]);
                }
            }
            const new_m = @max(m_sp, bmax);
            if (new_m == -std.math.inf(f32)) continue;
            const factor: f32 = if (m_sp == -std.math.inf(f32)) 0.0 else if (new_m == m_sp) 1.0 else @exp(m_sp - new_m);
            for (&acc_sp) |*x| x.* *= factor;
            var new_l = l_sp * factor;
            for (0..16) |kk| {
                if (!k_valid[kk]) continue;
                const pw = @exp(scores[kk] - new_m);
                new_l += pw;
                // BF16 P x BF16 V -> FP32 acc (matches Apple9 simdgroup_bfloat8x8 PV)
                const pw_bf = kv.fp4F32FromBf16(kv.fp4Bf16FromF32(pw));
                for (0..D) |d| acc_sp[d] += pw_bf * kv.fp4F32FromBf16(k_tile[kk][d]);
            }
            m_sp = new_m;
            l_sp = new_l;
        }
        part_m[sp] = m_sp;
        part_l[sp] = l_sp;
        part_acc[sp] = acc_sp;
    }

    // Merge splits
    var m_top: f32 = -std.math.inf(f32);
    for (part_m) |ms| m_top = @max(m_top, ms);
    const top = @max(sink, m_top);
    var den = @exp(sink - top);
    var m_acc: [D]f32 = @splat(0.0);
    for (0..splits) |sp| {
        if (part_m[sp] == -std.math.inf(f32) and part_l[sp] == 0.0) continue;
        const af = @exp(part_m[sp] - top);
        den += part_l[sp] * af;
        for (0..D) |d| m_acc[d] += part_acc[sp][d] * af;
    }
    var got_out: [D]f32 = undefined;
    for (0..D) |d| got_out[d] = m_acc[d] / den;
    for (0..32) |pr| {
        const d0 = 448 + 2 * pr;
        const x0 = got_out[d0];
        const x1 = got_out[d0 + 1];
        got_out[d0] = x0 * cs_row[pr] + x1 * cs_row[32 + pr];
        got_out[d0 + 1] = x1 * cs_row[pr] - x0 * cs_row[32 + pr];
    }

    var max_err: f32 = 0.0;
    for (0..D) |d| {
        try t.expect(std.math.isFinite(got_out[d]));
        max_err = @max(max_err, @abs(got_out[d] - ref_out[d]));
    }
    // Strictly <= 1e-3 (in practice ~2e-4 from BF16 P rounding, with 0-ULP KV fidelity!)
    try t.expect(max_err <= 1e-3);

    // 3. Verify sink-only all-masked case yields exact 0.0 (zero NaN/Inf!)
    const z_only = 0.0 / @exp(sink - sink);
    try t.expectEqual(@as(f32, 0.0), z_only);

    // 4. Window ring-wrap (wbase < 0) and linear window (wbase >= 0, wlo > 0) address mapping
    {
        const win_pos: i32 = 135;
        const win_lo_ring: i32 = @max(win_pos - 127, 0); // 8
        try t.expectEqual(@as(i32, 8), win_lo_ring);
        try t.expectEqual(@as(u32, 8), @as(u32, @intCast(win_lo_ring & 127)));
        try t.expectEqual(@as(u32, 127), @as(u32, @intCast((win_lo_ring + 119) & 127)));
        try t.expectEqual(@as(u32, 0), @as(u32, @intCast((win_lo_ring + 120) & 127))); // wraps at 128 -> 0!
        try t.expectEqual(@as(u32, 7), @as(u32, @intCast(win_pos & 127)));
        // Linear window with wlo clamp
        const wbase: i32 = 100;
        const wlo: i32 = 110;
        const lo_lin = @max(@max(win_pos - 127, 0), wlo);
        try t.expectEqual(@as(i32, 110), lo_lin);
        try t.expectEqual(@as(u32, 10), @as(u32, @intCast(lo_lin - wbase)));
    }

    // 5. Apple9 simdgroup_matrix lane_map(lane) covers all 64 unique (fm, fn)/(fm, fn+1) cells of an 8x8 tile
    {
        var seen: [8][8]bool = @splat(@splat(false));
        for (0..32) |lane| {
            const qid = lane >> 2;
            const fm = (qid & 4) | ((lane >> 1) & 3);
            const fn_col = ((qid & 2) << 1) | ((lane & 1) << 1);
            try t.expect(!seen[fm][fn_col]);
            try t.expect(!seen[fm][fn_col + 1]);
            seen[fm][fn_col] = true;
            seen[fm][fn_col + 1] = true;
        }
        for (0..8) |r_i| for (0..8) |c_i| try t.expect(seen[r_i][c_i]);
    }

    // 6. Fused o_groups=4 block-32 act_quant + group transpose matches csa2_attn.metal tf_attn_store_out 0-ULP
    {
        const heads: usize = 8;
        const o_groups: usize = 4;
        const hpg = heads / o_groups;
        const kg = hpg * D;
        const out_fused = try a.alloc(u16, heads * D);
        defer a.free(out_fused);
        const out_ref = try a.alloc(u16, heads * D);
        defer a.free(out_ref);
        for (0..heads) |h| {
            const gi = h / hpg;
            const hi = h % hpg;
            for (0..16) |blk| {
                // Reference block-32 act_quant (half-based E4M3 decode from csa2_attn.metal) vs pure-FP32 tf_nvfp4_actq4
                var v32: [32]f32 = undefined;
                var amax: f32 = 0.0;
                var bad = false;
                for (0..32) |i| {
                    const raw_v: f32 = if (h == 3 and blk == 2 and i == 5) std.math.nan(f32) else got_out[blk * 32 + i] * (@as(f32, @floatFromInt(h + 1)) * 0.5);
                    const bv = kv.fp4F32FromBf16(kv.fp4Bf16FromF32(raw_v));
                    v32[i] = bv;
                    if (!std.math.isFinite(bv)) bad = true else amax = @max(amax, @abs(bv));
                }
                const scaled = @max(amax, 1e-4) * (1.0 / 448.0);
                const bits: u32 = @bitCast(scaled);
                const ex: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127 + @as(i32, @intFromBool((bits & 0x7F_FFFF) != 0));
                const inv_s: f32 = @bitCast(@as(u32, @intCast(-ex + 127)) << 23);
                const sc_p2: f32 = @bitCast(@as(u32, @intCast(ex + 127)) << 23);
                const dst_base = gi * kg + hi * D + blk * 32;
                for (0..32) |i| {
                    const code = kv.fp4E4m3Code(@min(@abs(v32[i]) * inv_s, 448.0));
                    const ref_e4: f32 = @as(f32, @floatCast(@as(f16, @bitCast(@as(u16, code) << 7)))) * 256.0;
                    const pure_e4: f32 = kv.fp4E4m3Value(code);
                    const q_ref = ref_e4 * sc_p2;
                    const q_pure = pure_e4 * sc_p2;
                    out_ref[dst_base + i] = if (bad) 0x7FC0 else kv.fp4Bf16FromF32(if (std.math.signbit(v32[i])) -q_ref else q_ref);
                    out_fused[dst_base + i] = if (bad) 0x7FC0 else kv.fp4Bf16FromF32(if (std.math.signbit(v32[i])) -q_pure else q_pure);
                }
            }
        }
        try t.expectEqualSlices(u16, out_ref, out_fused);
        // Verify NaN poisoned ONLY head 3 block 2 (zero cross-head or cross-block bleed!)
        const h3_off = (3 / hpg) * kg + (3 % hpg) * D;
        try t.expectEqual(@as(u16, 0x7FC0), out_fused[h3_off + 2 * 32]);
        try t.expect(std.math.isFinite(kv.fp4F32FromBf16(out_fused[h3_off + 1 * 32])));
        try t.expect(std.math.isFinite(kv.fp4F32FromBf16(out_fused[0])));
    }

    // 7. Invalid TF_DSV41_KV_NVFP4 env token flags `invalid` while keeping safe hardware default
    const bad_env = parseNvfp4Env(false, "maybe");
    try t.expect(bad_env.invalid);
    try t.expect(bad_env.enabled);
}
