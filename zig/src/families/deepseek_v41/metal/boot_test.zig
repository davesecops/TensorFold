//! Host unit tests split out from `boot.zig` to keep `boot.zig` under the 600-line budget.
const std = @import("std");
const boot = @import("boot.zig");
const eng_st = @import("engram_safetensors.zig");
const environment = @import("sys").environment;

const TestEnv = struct {
    name: [*:0]const u8,
    saved: ?[:0]u8,

    fn save(name: [*:0]const u8, current: ?[:0]const u8) !TestEnv {
        return .{ .name = name, .saved = if (current) |v|
            try std.testing.allocator.dupeSentinel(u8, v, 0)
        else
            null };
    }

    fn restore(self: TestEnv) void {
        const env = @import("sys").env;
        const rc = if (self.saved) |v| env.setenv(self.name, v.ptr, 1) else env.unsetenv(self.name);
        std.debug.assert(rc == 0);
        if (self.saved) |v| std.testing.allocator.free(v);
    }
};

fn tokenMapFromRows() !void {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    const env = @import("sys").env;
    const assets_before = try TestEnv.save("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    defer assets_before.restore();
    const rows_before = try TestEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer rows_before.restore();
    var checkpoint = t.tmpDir(.{});
    defer checkpoint.cleanup();
    var rows = t.tmpDir(.{});
    defer rows.cleanup();
    const ck_dir = try checkpoint.dir.realPathFileAlloc(io, ".", a);
    defer a.free(ck_dir);
    const rows_dir = try rows.dir.realPathFileAlloc(io, ".", a);
    defer a.free(rows_dir);
    const map_abs = try std.fs.path.join(a, &.{ rows_dir, boot.token_map });
    defer a.free(map_abs);
    const written = "DSENGR01-test-token-map";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = map_abs, .data = written });
    try t.expectEqual(@as(c_int, 0), env.unsetenv("TF_DSV41_ASSETS"));
    var rows_buf: [std.fs.max_path_bytes]u8 = undefined;
    try t.expect(rows_dir.len < rows_buf.len);
    @memcpy(rows_buf[0..rows_dir.len], rows_dir);
    rows_buf[rows_dir.len] = 0;
    const rows_z: [:0]const u8 = rows_buf[0..rows_dir.len :0];
    try t.expectEqual(@as(c_int, 0), env.setenv("TF_DSV41_ENGRAM_DIR", rows_z.ptr, 1));
    const resolved = try boot.resolveRowsDir(a, ck_dir, null, "");
    defer a.free(resolved);
    try t.expectEqualStrings(rows_dir, resolved);
    const assets = try environment.path("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    try t.expect(assets == null);
    const bytes = try boot.tokenMapBytes(a, io, ck_dir, resolved, assets);
    defer a.free(bytes);
    try t.expectEqualStrings(written, bytes);
}

test "engram map (TF_DSV41_ENGRAM_DIR) alone resolves the map and restores both variables" {
    const sys = @import("sys");
    const assets_before = try TestEnv.save("TF_DSV41_ASSETS", environment.Process.get(.{}, "TF_DSV41_ASSETS"));
    defer assets_before.restore();
    const rows_before = try TestEnv.save("TF_DSV41_ENGRAM_DIR", environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    defer rows_before.restore();
    const values = [_]?[:0]const u8{ null, "", "original-directory" };
    for (values) |assets| for (values) |rows| {
        inline for (.{ .{ "TF_DSV41_ASSETS", assets }, .{ "TF_DSV41_ENGRAM_DIR", rows } }) |entry| {
            const rc = if (entry[1]) |v| sys.env.setenv(entry[0], v.ptr, 1) else sys.env.unsetenv(entry[0]);
            try std.testing.expectEqual(@as(c_int, 0), rc);
        }
        try tokenMapFromRows();
        try std.testing.expectEqualDeep(assets, environment.Process.get(.{}, "TF_DSV41_ASSETS"));
        try std.testing.expectEqualDeep(rows, environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR"));
    };
}

test "dsv41 metal Engram RAM defaults: scales preload from 192 GiB, row slots by RAM within the cache's clamp" {
    const gib: u64 = 1 << 30;
    for ([_]u64{ 0, 64 * gib, 191 * gib, 192 * gib, 256 * gib, 383 * gib, 384 * gib, 512 * gib }, [_]u64{ 0, 0, 0, 8, 8, 8, 8, 8 }, [_]u32{
        4_194_304, 4_194_304, 4_194_304, 8_388_608, 8_388_608, 8_388_608, 16_777_216, 16_777_216,
    }) |ram, scales_gib, slots| {
        const d = boot.engramRamDefaults(ram);
        try std.testing.expectEqual(scales_gib * gib, d.scale_budget);
        try std.testing.expectEqual(slots, d.cache_slots);
        try std.testing.expect(d.cache_slots <= eng_st.max_cache_slots and std.math.isPowerOfTwo(d.cache_slots));
    }
}

test "dsv41 metal prompt cache: default auto-sizes safely from working set, 0 and tails opt out" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(16 * gib, boot.resolveCacheBytes(false, null, 210 * gib, 384 * gib));
    try std.testing.expectEqual(32 * gib, boot.resolveCacheBytes(false, null, 210 * gib, 440 * gib));
    try std.testing.expectEqual(16 * gib, boot.resolveCacheBytes(false, null, 210 * gib, 439 * gib));
    try std.testing.expectEqual(20 * gib, boot.resolveCacheBytes(false, null, 398 * gib, 440 * gib));
    try std.testing.expectEqual(32 * gib, boot.resolveCacheBytes(false, null, 210 * gib, 512 * gib));
    try std.testing.expectEqual(9 * gib, boot.resolveCacheBytes(false, null, 210 * gib, 230 * gib));
    try std.testing.expectEqual(2 * gib, boot.resolveCacheBytes(false, null, 226 * gib, 230 * gib));
    try std.testing.expectEqual(@as(u64, 0), boot.resolveCacheBytes(false, null, 229 * gib, 230 * gib));
    try std.testing.expectEqual(4 * gib, boot.resolveCacheBytes(false, null, 0, 0));
    try std.testing.expectEqual(@as(u64, 0), boot.resolveCacheBytes(false, 0, 210 * gib, 384 * gib));
    try std.testing.expectEqual(24 * gib, boot.resolveCacheBytes(false, 24 * gib, 210 * gib, 384 * gib));
    try std.testing.expectEqual(@as(u64, 0), boot.resolveCacheBytes(true, null, 50 * gib, 384 * gib));
    try std.testing.expectEqual(@as(u64, 0), boot.resolveCacheBytes(true, 8 * gib, 50 * gib, 384 * gib));
}

test "dsv41 metal prompt chunk: 805796615's 8192 on 384+ GiB NAX Macs, 4096 otherwise, seg 30 always" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u32, 8192), boot.defaultPromptChunk(true, 512 * gib, 262144).chunk);
    try std.testing.expectEqual(@as(u32, 30), boot.defaultPromptChunk(true, 512 * gib, 16384).seg);
    try std.testing.expectEqual(@as(u32, 8192), boot.defaultPromptChunk(true, 384 * gib, 8192).chunk);
    try std.testing.expectEqual(@as(u32, 30), boot.defaultPromptChunk(true, 384 * gib, 8192).seg);
    try std.testing.expectEqual(@as(u32, 4096), boot.defaultPromptChunk(true, 384 * gib, 4096).chunk);
    try std.testing.expectEqual(@as(u32, 30), boot.defaultPromptChunk(true, 256 * gib, 262144).seg);
    try std.testing.expectEqual(@as(u32, 4096), boot.defaultPromptChunk(false, 512 * gib, 262144).chunk);
}
