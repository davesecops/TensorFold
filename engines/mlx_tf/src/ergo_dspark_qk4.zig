//! Opt-in 4-bit qk4_g64 pipeline compilation, shape admission, and tile packing for Ergo-dspark.
const owner = @import("ergo_dspark.zig");
const init_mod = @import("ergo_dspark_init.zig");
const draft_mod = @import("drafter.zig");
const std = owner.std;
const shaders = owner.shaders;
const mtl = owner.mtl;
const st = owner.st;
const w_mod = owner.w_mod;
const Buffer = owner.Buffer;
const DsparkConfig = owner.DsparkConfig;
const Pipeline = owner.Pipeline;
const QkMatrix = owner.QkMatrix;

pub const Qk4Pipes = struct {
    lib: mtl.Library,
    m5_lib: ?mtl.Library = null,
    has_tensor_ops: bool = false,
    p_row_sums: Pipeline,
    p_qmm_simd_8: Pipeline,
    p_qmm_simd_16: Pipeline,
    p_qk_16: ?Pipeline = null,
    p_qk_32: ?Pipeline = null,
    p_qk_48: ?Pipeline = null,

    pub fn compile(ctx: *mtl.Context, lin_lib: mtl.Library) !Qk4Pipes {
        const lib = try ctx.compileSource(shaders.qk_universal, .fast);
        errdefer lib.deinit();
        const p_row_sums = try ctx.makePipeline(lin_lib, "dspark_row_sums_bf16");
        errdefer p_row_sums.deinit();
        const p_qmm_simd_8 = try ctx.makePipeline(lib, "qmm_simd_8");
        errdefer p_qmm_simd_8.deinit();
        const p_qmm_simd_16 = try ctx.makePipeline(lib, "qmm_simd_16");
        errdefer p_qmm_simd_16.deinit();

        var m5_lib: ?mtl.Library = null;
        var p_qk_16: ?Pipeline = null;
        var p_qk_32: ?Pipeline = null;
        var p_qk_48: ?Pipeline = null;
        var has_tensor_ops = false;
        if (!ctx.force_simd) {
            if (ctx.compileSourceM4(shaders.qk, .fast)) |l_m5| {
                const p16 = ctx.makePipeline(l_m5, "qk_16") catch null;
                const p32 = if (p16 != null) ctx.makePipeline(l_m5, "qk_32") catch null else null;
                const p48 = if (p32 != null) ctx.makePipeline(l_m5, "qk_48") catch null else null;
                if (p16 != null and p32 != null and p48 != null) {
                    m5_lib = l_m5;
                    p_qk_16 = p16;
                    p_qk_32 = p32;
                    p_qk_48 = p48;
                    has_tensor_ops = true;
                } else {
                    if (p48) |p| p.deinit();
                    if (p32) |p| p.deinit();
                    if (p16) |p| p.deinit();
                    l_m5.deinit();
                }
            } else |_| {}
        }
        return .{
            .lib = lib,
            .m5_lib = m5_lib,
            .has_tensor_ops = has_tensor_ops,
            .p_row_sums = p_row_sums,
            .p_qmm_simd_8 = p_qmm_simd_8,
            .p_qmm_simd_16 = p_qmm_simd_16,
            .p_qk_16 = p_qk_16,
            .p_qk_32 = p_qk_32,
            .p_qk_48 = p_qk_48,
        };
    }

    pub fn deinit(self: *Qk4Pipes) void {
        if (self.p_qk_48) |p| p.deinit();
        if (self.p_qk_32) |p| p.deinit();
        if (self.p_qk_16) |p| p.deinit();
        if (self.m5_lib) |l| l.deinit();
        self.p_qmm_simd_16.deinit();
        self.p_qmm_simd_8.deinit();
        self.p_row_sums.deinit();
        self.lib.deinit();
    }
};

/// Verify every qk4-packed projection meets QkMatrix tile (32) and group (64) divisibility rules.
pub fn validateQk4Shapes(cfg: DsparkConfig) !void {
    const h_ok = (cfg.hidden_size % w_mod.qk_gs) == 0;
    const inter_ok = (cfg.intermediate_size % w_mod.qk_gs) == 0;
    const q_ok = (cfg.qSize() % w_mod.qk_gs) == 0;
    const kv_ok = ((2 * cfg.kvSize()) % w_mod.qk_nt) == 0;
    if (!h_ok or !inter_ok or !q_ok or !kv_ok) return error.UnsupportedDsparkQk4Shape;
}

/// Parse `--draft-quant` accepting `bf16`, `qk4`, and its alias `qk4_g64`.
pub fn parseDraftQuant(raw: []const u8) !owner.DraftQuant {
    if (std.mem.eql(u8, raw, "bf16")) return .bf16;
    if (std.mem.eql(u8, raw, "qk4") or std.mem.eql(u8, raw, "qk4_g64")) return .qk4;
    return error.InvalidDraftQuant;
}

pub const TensorPart = struct { t: st.Tensor, n: usize };

/// Pack one to three vertically concatenated BF16/F16/F32 tensors into a 4-bit qk4_g64 matrix.
pub fn packTensorsQk4(
    a: std.mem.Allocator,
    buf: Buffer,
    off: *usize,
    parts: []const TensorPart,
    total_n: usize,
    k: usize,
) !QkMatrix {
    var srcs: [3]draft_mod.Bf16Src = undefined;
    var tmps: [3]?[]u16 = .{ null, null, null };
    defer for (tmps) |opt| if (opt) |s| a.free(s);
    for (parts, 0..) |pt, i| {
        const elems = pt.n * k;
        if (pt.t.dtype == .bf16) {
            srcs[i] = .{ .src = pt.t.asSlice(u16), .n = pt.n };
        } else {
            const tmp = try a.alloc(u16, elems);
            tmps[i] = tmp;
            init_mod.copyTensorBf16Raw(@ptrCast(tmp.ptr), pt.t, elems);
            srcs[i] = .{ .src = tmp, .n = pt.n };
        }
    }
    const start = off.*;
    const size = QkMatrix.byteSize(total_n, k);
    draft_mod.packBf16ConcatToQk(buf.ptr + start, srcs[0..parts.len], total_n, k);
    off.* = (start + size + 255) & ~@as(usize, 255);
    return .{ .ref = buf.view(start), .n = @intCast(total_n), .k = @intCast(k) };
}
