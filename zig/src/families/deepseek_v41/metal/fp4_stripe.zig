//! Permute intact 32-value groups in private backbone pages before publishing any expert pointer.
const std = @import("std");
const ex = @import("experts.zig");
const weights = @import("weights.zig");
const Config = @import("dsv41").config.Config;
const env = @import("sys").environment;

pub fn enabled(c: *const Config) !bool {
    if (c.format != .release_fp8 or c.hidden != ex.hidden or c.expert_width != ex.width) return false;
    if (!try env.read(bool, "TF_DSV41_FP4_PREFILL", false)) return false;
    return true;
}

const Manifest = struct {
    format: []const u8,
    stripe_width: u32,
    source_index_sha256: []const u8,
    layers: u32,
    tensors_permuted: u32,
    shards: u32,
};

/// Returns true iff `dir` holds a verified v1 pre-striped (stripe4) overlay whose index SHA256 matches.
/// Returns false when no manifest exists; fails closed on corrupt or mismatched manifests.
pub fn detectPreStriped(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const Config) !bool {
    const cwd = std.Io.Dir.cwd();
    const mpath = try std.fs.path.join(a, &.{ dir, "fp4_stripe_manifest.json" });
    defer a.free(mpath);
    const text = cwd.readFileAlloc(io, mpath, a, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    defer a.free(text);
    const parsed = std.json.parseFromSlice(Manifest, a, text, .{ .ignore_unknown_fields = true }) catch return error.InvalidPreStripedManifest;
    defer parsed.deinit();
    const m = parsed.value;
    if (!std.mem.eql(u8, m.format, "tensorfold_dsv41_fp4_stripe4_v1") or m.stripe_width != 4 or m.source_index_sha256.len != 64)
        return error.InvalidPreStripedManifest;
    // The index is copied unchanged from the native model. Check layout coverage independently.
    if (m.layers != c.layers or m.shards == 0 or m.tensors_permuted != 3 * @as(u64, c.layers) * c.experts)
        return error.InvalidPreStripedManifest;
    const ipath = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(ipath);
    const ibytes = cwd.readFileAlloc(io, ipath, a, .limited(1 << 26)) catch return error.InvalidPreStripedManifest;
    defer a.free(ibytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(ibytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &hex, m.source_index_sha256)) return error.InvalidPreStripedManifest;
    return true;
}

const Group = [16]u8;
const workers = 12;
const Job = struct {
    table: []const weights.HostExpertPtrs,

    fn run(ctx: *const anyopaque, worker: usize) callconv(.c) void {
        const j: *const Job = @ptrCast(@alignCast(ctx));
        const start = worker * j.table.len / workers;
        const end = (worker + 1) * j.table.len / workers;
        for (j.table[start..end]) |w| {
            stripe(ex.hidden, ex.width, @ptrFromInt(w.w1p));
            stripe(ex.hidden, ex.width, @ptrFromInt(w.w3p));
            stripe(ex.width, ex.hidden, @ptrFromInt(w.w2p));
        }
    }
};

extern "c" fn dispatch_apply_f(usize, ?*anyopaque, *const anyopaque, *const fn (*const anyopaque, usize) callconv(.c) void) void;

/// Synchronous dispatch. The input must be a newly loaded private layer with disjoint validated tensors.
pub fn pack(l: *weights.Layer) void {
    std.debug.assert(!l.fp4_striped);
    const job = Job{ .table = l.host_table.? };
    dispatch_apply_f(workers, null, &job, Job.run);
    l.fp4_striped = true;
}

/// [output / 4][output % 4][group] -> [output / 4][group][output % 4]. Scales keep their original order.
fn stripe(comptime k: usize, comptime n: usize, matrix: [*]Group) void {
    const groups = k / 32;
    var tmp: [4 * groups]Group align(64) = undefined;
    for (0..n / 4) |i| {
        const block = matrix[4 * groups * i ..][0 .. 4 * groups];
        @memcpy(&tmp, block);
        for (0..groups) |g| {
            inline for (0..4) |r| block[4 * g + r] = tmp[r * groups + g];
        }
    }
}

test "striping preserves every byte of each group across output blocks at both release widths" {
    inline for (.{ ex.hidden, ex.width }) |k| {
        const groups = k / 32;
        var a: [groups * 8]Group = undefined;
        for (&a, 0..) |*group, i| for (group, 0..) |*b, j| {
            b.* = @truncate((i * 31) ^ (i >> @intCast(j % 12)) ^ j);
        };
        const native = a;
        stripe(k, 8, &a);
        for (a, 0..) |group, i| {
            const n = i / (4 * groups) * 4 + i % 4;
            const g = i / 4 % groups;
            try std.testing.expectEqualSlices(u8, &native[n * groups + g], &group);
        }
    }
}
