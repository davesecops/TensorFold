//! Compile the registered prompt fixtures and test their host-visible coverage without a Metal device.
const std = @import("std");
const contract = @import("contract");
const fixtures = @import("tests/contract/metal_dsv41_exl3_tensorops_moe.zig");
const projections = @import("tests/contract/metal_dsv41_exl3_moe_projection.zig");
const cases = @import("tests/contract/exl3_moe_cases.zig");
const ex = @import("exl3_proj");
pub const exl3_projection = ex.exl3_projection;
pub const exl3_projection_row_ref = ex.exl3_projection_row_ref;
pub const exl3_projection_decode = ex.exl3_projection_decode;
pub const exl3_fast = ex.exl3_fast;
pub const exl3_tensorops_moe = ex.exl3_tensorops_moe;
// Match tensorfold's contract exports. The serve package's attn is the layer, csa2_attn the kernel API.
pub const dsv41_metal = struct {
    const family = @import("dsv41_metal");
    pub const host = family.host;
    pub const exl3_lane = family.exl3_lane;
    pub const prompt_scratch = family.prompt_scratch;
    pub const attn = family.csa2_attn;
    pub const csa2_sgmm = family.csa2_sgmm;
    pub const segs = family.segs;
};

test {
    _ = @import("tests/contract/dsv41_attn_ref.zig");
}

pub fn compileFixture() void {
    var kernels: std.ArrayList(contract.gates.Kernel) = .empty;
    defer kernels.deinit(std.testing.allocator);
    const suite = fixtures.Suite.create(std.testing.allocator, undefined, undefined, &kernels, null) catch return;
    defer suite.destroy();
    const attn = @import("tests/contract/metal_dsv41_attn.zig");
    const attention = attn.Suite.create(std.testing.allocator, undefined, undefined, &kernels, null) catch return;
    defer attention.destroy();
    const sgmm = @import("tests/contract/metal_dsv41_csa2_sgmm.zig");
    const matrix = sgmm.Suite.create(std.testing.allocator, undefined, undefined, &kernels, null) catch return;
    defer matrix.destroy();
    var tally: contract.gates.Tally = .{};
    contract.gates.runAll(std.testing.allocator, kernels.items, 17, &tally) catch return;
    attention.invariance(std.testing.io, 17, &tally) catch return;
    attention.timing(std.testing.io) catch return;
    matrix.segsParity(17, &tally) catch return;
    matrix.timing(std.testing.io) catch return;
}

test "MoE contract host: registered cases retain replacement bits and explicit row tails" {
    const a = std.testing.allocator;
    for (cases.list) |entry| {
        const s = fixtures.spec(entry.v, entry.name);
        try std.testing.expect(s.replaces != null);
        try std.testing.expect(s.known == null);
        try std.testing.expect(s.tiles[0].size != 0);
        const shapes = try contract.spec.shapes(a, s);
        defer a.free(shapes);
        try std.testing.expect(shapes.len >= s.served.len);
    }
    try std.testing.expectEqual(@as(usize, 3072), cases.shared[0].rows);
    try std.testing.expectEqual(@as(usize, 3073), cases.shared[1].rows);
    try std.testing.expectEqual(@as(usize, 4097), cases.shared[2].rows);
}

test "MoE contract host: every shader control changes exactly one source site" {
    inline for (.{ projections.Tile.bm16, .bm32 }) |tile| inline for (.{ .nonfinite, .guard, .h5, .tail, .sums }) |ctl| {
        if (tile == .bm16 and ctl == .tail) continue;
        const text = try projections.controlSource(std.testing.allocator, tile, ctl);
        defer std.testing.allocator.free(text);
        try std.testing.expect(!std.mem.eql(u8, text, @import("kernel_sources").core_exl3_tensorops_moe));
    };
}

test "MoE contract host: projection stress uses independent float64 and reduced accumulators" {
    inline for (.{ false, true }) |bm32| inline for (.{ cases.Kind.gate, .up, .down }) |role| {
        const s = projections.spec(.{ .role = role, .tile = if (bm32) .bm32 else .bm16 }, "probe");
        try std.testing.expect(s.replaces != null);
        try std.testing.expect(s.sums.f16 >= 4);
        try std.testing.expect(!s.sums.exact);
    };
}

test "MoE contract host: launch rejects a backing allocation's suffix as scratch capacity" {
    const call: exl3_tensorops_moe.Call = .{
        .rows = 3072,
        .experts = 16,
        .picks = 8,
        .hidden = 256,
        .width = 256,
        .limit = 10,
        .scratch = .{ .act_bytes = 12_582_912, .eout_bytes = 12_582_912 },
    };
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(call));
    var part = call;
    part.rows = 1536;
    try exl3_tensorops_moe.checkLaunch(part);
    part.rows += 1;
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(part));
    part.rows = 16;
    part.scratch.act_bytes = 15 * 8 * 256 * 2;
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(part));
}

test "MoE contract host: h5 covers all codebooks in every projection role" {
    for ([_]cases.Kind{ .gate, .up, .down }) |role| for ([_]exl3_projection.format.Codebook{ .mul1, .mcg, .inst3 }) |book| {
        var seen = false;
        for (0..cases.experts) |e| if (fixtures.bookFor(.h5, role, e) == book) {
            seen = true;
        };
        try std.testing.expect(seen);
    };
}

test "MoE contract host: SGMM64 plants row 48 only for the tail control" {
    const a = std.testing.allocator;
    const clean = try projections.controlSource(a, .sgmm64, .none);
    defer a.free(clean);
    try std.testing.expectEqualStrings(@import("kernel_sources").core_exl3_sgmm_moe, clean);
    const tail = try projections.controlSource(a, .sgmm64, .tail);
    defer a.free(tail);
    try std.testing.expectEqual(1, std.mem.count(u8, tail, "TOTAL_M == 64u && row == 48u ? 17.0f : out"));
    inline for (.{ .nonfinite, .guard, .h5, .sums }) |ctl| {
        try std.testing.expectError(error.UnsupportedTile, projections.controlSource(a, .sgmm64, ctl));
    }
}

test "MoE contract host: SGMM H5 replacement retains an independently launchable staged BM64" {
    const a = std.testing.allocator;
    const staged = try projections.stagedSource(a);
    defer a.free(staged);
    try std.testing.expect(std.mem.startsWith(u8, staged, "#define TF_EXL3_SGMM_MOE 1\n"));
    const planted = try projections.controlSource(a, .sgmm64, .tail);
    defer a.free(planted);
    const source = @import("kernel_sources").core_exl3_sgmm_moe;
    try std.testing.expect(!std.mem.eql(u8, staged, source));
    try std.testing.expect(!std.mem.eql(u8, planted, source));
    try std.testing.expect(!std.mem.eql(u8, planted, staged));
    const s = projections.spec(.{ .role = .gate, .tile = .sgmm64 }, "probe");
    try std.testing.expectEqual(64, s.tiles[0].size);
    try std.testing.expectEqual(49, s.served[0].rows);
    try std.testing.expectEqual(cases.sh(63, 5120, 2304), s.served[1]);
    try std.testing.expectEqual(cases.sh(64, 2304, 5120), s.served[2]);
    try std.testing.expect(s.replaces != null);
}

// Rebuild the four 8x8 fragments for comparison with the scalar bit walk in format.unpack.
fn registerTile(q: *const [20]u32, tile: *[16][16]f16) void {
    for (0..32) |lane| {
        const li = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
        const start = (li * 20 + 626) % 640;
        const word = start / 32;
        const bit: u5 = @intCast(start % 32);
        const next = q[(word + 1) % 20];
        const c0 = (q[word] << bit) | (if (bit == 0) 0 else next >> (0 -% bit));
        const c1 = next << bit;
        const fm = (lane / 4 & 4) + (lane / 2 & 3);
        const col_pair = (lane / 4 & 2) * 2 + (lane & 1) * 2;
        for (0..8) |j| {
            const off = (5 * j + (j & 1)) / 2;
            const state: u16 = @truncate(if (off <= 16) c0 >> @intCast(16 - off) else (c0 << @intCast(off - 16)) | (c1 >> @intCast(48 - off)));
            const pair: [2]f16 = @bitCast(((@as(u32, state) *% 0xcbac1fed) & 0x8fff8fff) ^ 0x3b603b60);
            tile[fm + 8 * (j / 4)][col_pair + 8 * (j / 2 % 2) + j % 2] = pair[0] + pair[1];
        }
    }
}

test "MoE contract host: H5 MCG register fragments match scalar unpack for every stream bit" {
    var prng = std.Random.DefaultPrng.init(172);
    var q: [20]u32 = undefined;
    for (0..672) |i| {
        if (i < 640) {
            @memset(&q, 0);
            q[i / 32] = @as(u32, 1) << @intCast(i % 32);
        } else prng.random().bytes(std.mem.asBytes(&q));
        var want: [256]f16 = undefined;
        var tile: [16][16]f16 = undefined;
        exl3_projection.format.unpack(.{ .halves = 5 }, .mcg, std.mem.bytesAsSlice(i16, std.mem.asBytes(&q)), 1, 1, &want);
        registerTile(&q, &tile);
        for (0..16) |n| for (0..16) |k| {
            try std.testing.expectEqual(@as(u16, @bitCast(want[k * 16 + n])), @as(u16, @bitCast(tile[n][k])));
        };
    }
}

test "MoE contract host: wide plan threshold and transposed BM64 output cover each live slot once" {
    const moe = exl3_tensorops_moe;
    try std.testing.expectEqual(32, moe.chooseTileM(2048 * 6, 384));
    try std.testing.expectEqual(64, moe.chooseTileM(2049 * 6, 384));
    try std.testing.expectEqual(64, moe.chooseTileM(4096 * 6, 384));
    try std.testing.expectEqual(16, moe.chooseTileM(248 * 6, 384));
    // Scatter absolute source coordinates in a non-identity order with a nonzero tile and slot offset.
    const untouched = std.math.maxInt(u32);
    for (49..65) |live| {
        var got: [66][128]u32 = @splat(@splat(untouched));
        for (0..2) |pass| {
            var red: [32][128]u32 = undefined;
            for (0..4) |sg| for (0..4) |rm| for (0..4) |cn| {
                for (0..8) |i| for (0..8) |j| {
                    const col = sg * 32 + cn * 8 + i;
                    const row = (pass * 4 + rm) * 8 + j;
                    red[rm * 8 + j][col] = @intCast((48 + row) * 128 + col);
                };
            };
            for (0..4) |sg| for (0..8) |ri| {
                const r = sg + ri * 4;
                const row = pass * 32 + r;
                if (row >= live) continue;
                const slot = 1 + row * 13 % 64;
                for (0..32) |lane| for (0..4) |q| {
                    const n = lane + q * 32;
                    try std.testing.expectEqual(untouched, got[slot][n]);
                    got[slot][n] = red[r][n];
                };
            };
        }
        for (got, 0..) |row, slot| for (row, 0..) |value, col| {
            const src = if (slot == 0 or slot == 65) 64 else (slot - 1) * 5 % 64;
            try std.testing.expectEqual(if (src < live) (src + 48) * 128 + col else untouched, value);
        };
    }
}
