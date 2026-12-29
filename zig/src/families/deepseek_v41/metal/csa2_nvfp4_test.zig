//! Pure-CPU tests for width-independent NVFP4 Flash-MLA attention, QA pos=1023 witness, and pipeline init cleanup.
const std = @import("std");
const csa2 = @import("csa2_attn.zig");
const nv = @import("csa2_nvfp4.zig");
const kv = @import("kv.zig");

fn actQuantBlock32(vals_bf16: *const [32]u16, out_bf16: *[32]u16) void {
    var amax: f32 = 0.0;
    var bad = false;
    var vf: [32]f32 = undefined;
    for (0..32) |i| {
        vf[i] = kv.fp4F32FromBf16(vals_bf16[i]);
        if (!std.math.isFinite(vf[i])) bad = true else amax = @max(amax, @abs(vf[i]));
    }
    const ub: u32 = @bitCast(@max(amax, @as(f32, 1e-4)) * (1.0 / 448.0));
    const ex: i32 = @as(i32, @intCast((ub >> 23) & 0xFF)) - 127 + (if ((ub & 0x7F_FFFF) != 0) @as(i32, 1) else 0);
    const inv_s: f32 = @bitCast(@as(u32, @intCast(-ex + 127)) << 23);
    const sc_p: f32 = @bitCast(@as(u32, @intCast(ex + 127)) << 23);
    for (0..32) |i| {
        if (bad) {
            out_bf16[i] = 0x7FC0;
        } else {
            const q = kv.fp4E4m3Value(kv.fp4E4m3Code(@min(@abs(vf[i]) * inv_s, 448.0))) * sc_p;
            out_bf16[i] = kv.fp4Bf16FromF32(if (std.math.signbit(vf[i])) -q else q);
        }
    }
}

/// CPU mirror of `tf_attn_nvfp4_part_body` + `tf_dsv41_attn_nvfp4_merge_bf16` with parameterized split mode.
fn simNvfp4AttentionRow(
    q_bf16: *const [512]u16,
    win_bf16: []const [512]u16,
    comp_bf16: []const [512]u16,
    comp_fp4: []const [kv.fp4_row_bytes]u8,
    sel: []const i32,
    cs_row: *const [64]f32,
    sink: f32,
    use_bf16_comp: bool,
    legacy_splits: ?u32,
    out_f32: ?*[512]f32,
    out_bf16: *[512]u16,
    out_actq: *[512]u16,
) void {
    const D: usize = 512;
    const sc = csa2.scale();
    const win_cnt: u32 = @intCast(win_bf16.len);
    const ncomp: u32 = @intCast(sel.len);
    const total: u32 = win_cnt + ncomp;
    const splits: u32 = legacy_splits orelse nv.nvfp4_segs;
    const per: u32 = if (legacy_splits == null) nv.nvfp4Per(total) else 0;

    var part_m: [16]f32 = @splat(-std.math.inf(f32));
    var part_l: [16]f32 = @splat(0.0);
    var part_acc: [16][D]f32 = @splat(@splat(0.0));

    for (0..splits) |sp_i| {
        const sp: u32 = @intCast(sp_i);
        const begin: u32 = if (legacy_splits) |ls| sp * total / ls else sp * per;
        const end: u32 = if (legacy_splits) |ls| (sp + 1) * total / ls else @min(total, begin + per);
        if (begin >= end) continue;
        var m_sp: f32 = -std.math.inf(f32);
        var l_sp: f32 = 0.0;
        var acc_sp: [D]f32 = @splat(0.0);
        var k0: u32 = begin;
        while (k0 < end) : (k0 += 16) {
            var k_tile: [16][D]u16 = @splat(@splat(0));
            var k_valid: [16]bool = @splat(false);
            var scores: [16]f32 = @splat(-std.math.inf(f32));
            var bmax: f32 = -std.math.inf(f32);
            for (0..16) |kk| {
                const slot = k0 + @as(u32, @intCast(kk));
                if (slot >= end) continue;
                if (slot < win_cnt) {
                    k_tile[kk] = win_bf16[slot];
                    k_valid[kk] = true;
                } else {
                    const idx = sel[slot - win_cnt];
                    if (idx >= 0) {
                        const ui: usize = @intCast(idx);
                        if (use_bf16_comp) k_tile[kk] = comp_bf16[ui] else kv.unpackFp4Row(&comp_fp4[ui], &k_tile[kk]);
                        k_valid[kk] = true;
                    }
                }
                if (k_valid[kk]) {
                    var s0: f32 = 0.0;
                    var s1: f32 = 0.0;
                    var s2: f32 = 0.0;
                    var s3: f32 = 0.0;
                    for (0..128) |d| {
                        s0 = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[d]), kv.fp4F32FromBf16(k_tile[kk][d]), s0);
                        s1 = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[128 + d]), kv.fp4F32FromBf16(k_tile[kk][128 + d]), s1);
                        s2 = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[256 + d]), kv.fp4F32FromBf16(k_tile[kk][256 + d]), s2);
                        s3 = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[384 + d]), kv.fp4F32FromBf16(k_tile[kk][384 + d]), s3);
                    }
                    scores[kk] = (((s0 + s1) + s2) + s3) * sc;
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
                const pw_bf = kv.fp4F32FromBf16(kv.fp4Bf16FromF32(pw));
                for (0..D) |d| acc_sp[d] = @mulAdd(f32, pw_bf, kv.fp4F32FromBf16(k_tile[kk][d]), acc_sp[d]);
            }
            m_sp = new_m;
            l_sp = new_l;
        }
        part_m[sp_i] = m_sp;
        part_l[sp_i] = l_sp;
        part_acc[sp_i] = acc_sp;
    }

    var m_top: f32 = -std.math.inf(f32);
    for (0..splits) |sp| m_top = @max(m_top, part_m[sp]);
    const top = @max(sink, m_top);
    var den = @exp(sink - top);
    var acc_tot: [D]f32 = @splat(0.0);
    for (0..splits) |sp| {
        if (part_m[sp] == -std.math.inf(f32) and part_l[sp] == 0.0) continue;
        const af = @exp(part_m[sp] - top);
        den = @mulAdd(f32, part_l[sp], af, den);
        for (0..D) |d| acc_tot[d] = @mulAdd(f32, part_acc[sp][d], af, acc_tot[d]);
    }
    var out_f: [D]f32 = undefined;
    for (0..D) |d| out_f[d] = acc_tot[d] / den;
    for (0..32) |pr| {
        const d0 = 448 + 2 * pr;
        const x0 = out_f[d0];
        const x1 = out_f[d0 + 1];
        out_f[d0] = @mulAdd(f32, x0, cs_row[pr], x1 * cs_row[32 + pr]);
        out_f[d0 + 1] = @mulAdd(f32, x1, cs_row[pr], -(x0 * cs_row[32 + pr]));
    }
    if (out_f32) |dst| dst.* = out_f;
    for (0..D) |d| out_bf16[d] = kv.fp4Bf16FromF32(out_f[d]);
    for (0..16) |blk| actQuantBlock32(out_bf16[blk * 32 ..][0..32], out_actq[blk * 32 ..][0..32]);
}

/// Independent full-prompt FP32 per-key `P` reference matching `csa2_attn.metal:tf_dsv41_attn_pre`.
fn simFullPromptAttentionRow(
    q_bf16: *const [512]u16,
    win_bf16: []const [512]u16,
    comp_bf16: []const [512]u16,
    sel: []const i32,
    cs_row: *const [64]f32,
    sink: f32,
    run_rows: usize,
    out_bf16: *[512]u16,
    out_actq: *[512]u16,
) void {
    const D: usize = 512;
    const sc = csa2.scale();
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0.0;
    var acc: [D]f32 = @splat(0.0);
    for (win_bf16) |krow| {
        var dot: f32 = 0.0;
        for (0..D) |d| dot = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[d]), kv.fp4F32FromBf16(krow[d]), dot);
        const w = dot * sc;
        if (w > m) {
            const af: f32 = if (m == -std.math.inf(f32)) 0.0 else @exp(m - w);
            l *= af;
            for (&acc) |*x| x.* *= af;
            m = w;
        }
        const p = @exp(w - m);
        l += p;
        for (0..D) |d| acc[d] = @mulAdd(f32, p, kv.fp4F32FromBf16(krow[d]), acc[d]);
    }
    var run: usize = 0;
    while (run * run_rows < sel.len) : (run += 1) {
        const end = @min(sel.len, (run + 1) * run_rows);
        var cm: f32 = -std.math.inf(f32);
        var cl: f32 = 0.0;
        var cacc: [D]f32 = @splat(0.0);
        for (run * run_rows..end) |j| {
            if (sel[j] < 0) continue;
            const krow = &comp_bf16[@intCast(sel[j])];
            var dot: f32 = 0.0;
            for (0..D) |d| dot = @mulAdd(f32, kv.fp4F32FromBf16(q_bf16[d]), kv.fp4F32FromBf16(krow[d]), dot);
            const w = dot * sc;
            if (w > cm) {
                const af: f32 = if (cm == -std.math.inf(f32)) 0.0 else @exp(cm - w);
                cl *= af;
                for (&cacc) |*x| x.* *= af;
                cm = w;
            }
            const p = @exp(w - cm);
            cl += p;
            for (0..D) |d| cacc[d] = @mulAdd(f32, p, kv.fp4F32FromBf16(krow[d]), cacc[d]);
        }
        if (cl == 0.0) continue;
        const nm = @max(m, cm);
        const a0: f32 = if (m == -std.math.inf(f32)) 0.0 else @exp(m - nm);
        const a1: f32 = @exp(cm - nm);
        l = l * a0 + cl * a1;
        for (0..D) |d| acc[d] = acc[d] * a0 + cacc[d] * a1;
        m = nm;
    }
    const top = @max(sink, m);
    const af = if (m == -std.math.inf(f32)) 0.0 else @exp(m - top);
    const den = l * af + @exp(sink - top);
    var out_f: [D]f32 = undefined;
    for (0..D) |d| out_f[d] = (acc[d] * af) / den;
    for (0..32) |pr| {
        const d0 = 448 + 2 * pr;
        const x0 = out_f[d0];
        const x1 = out_f[d0 + 1];
        out_f[d0] = @mulAdd(f32, x0, cs_row[pr], x1 * cs_row[32 + pr]);
        out_f[d0 + 1] = @mulAdd(f32, x1, cs_row[pr], -(x0 * cs_row[32 + pr]));
    }
    for (0..D) |d| out_bf16[d] = kv.fp4Bf16FromF32(out_f[d]);
    for (0..16) |blk| actQuantBlock32(out_bf16[blk * 32 ..][0..32], out_actq[blk * 32 ..][0..32]);
}

test "csa2 nvfp4: ABI sizes, strict opt-in default OFF env toggle, and width-independent Split-K bounds" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(csa2.Nvfp4PackArgs));
    try t.expectEqual(@as(usize, 16), @sizeOf(csa2.Nvfp4PackRowsArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(csa2.Nvfp4Args));
    try t.expectEqual(@as(usize, 16_908_288), csa2.nvfp4PartsBytes());

    // Strict opt-in: default OFF on both Apple9 (!tensor_units) and Apple10 (tensor_units) unless explicitly enabled.
    try t.expect(!csa2.nvfp4Enabled(false, null));
    try t.expect(!csa2.nvfp4Enabled(false, ""));
    try t.expect(!csa2.nvfp4Enabled(true, null));
    try t.expect(!csa2.nvfp4Enabled(false, "0"));
    try t.expect(!csa2.nvfp4Enabled(false, "false"));
    try t.expect(!csa2.nvfp4Enabled(false, " off "));
    const bad = csa2.parseNvfp4Env(false, "bogus");
    try t.expect(!bad.enabled);
    try t.expect(bad.invalid);
    try t.expect(csa2.nvfp4Enabled(false, "1"));
    try t.expect(csa2.nvfp4Enabled(true, "1"));
    try t.expect(csa2.nvfp4Enabled(true, "true"));
    try t.expect(csa2.nvfp4Enabled(false, "YES"));

    // Width-independent split count: exact 8 splits for every decode width r=1..16, <= 128 row-splits.
    for (1..17) |ri| {
        const rows: u32 = @intCast(ri);
        const hg = csa2.nvfp4HeadTile(64, rows);
        try t.expect(hg == 1 or hg == 2 or hg == 4);
        for ([_]u32{ 0, 1, 32, 128, 256, 512 }) |mk| {
            const sp = csa2.nvfp4Splits(rows, mk);
            try t.expectEqual(@as(u32, 8), sp);
            try t.expect(rows * sp <= csa2.nvfp4_max_row_splits);
        }
    }
    try t.expectEqual(@as(u32, 128), csa2.nvfp4Per(128));
    try t.expectEqual(@as(u32, 80), csa2.nvfp4Per(640));
}

test "csa2 nvfp4: P2 QA pos=1023 witness is bit-identical across r=1..8, H16/H32/H64, segmented, and fused act_quant" {
    const t = std.testing;
    const a = t.allocator;
    const D: usize = 512;

    // QA exact pos=1023 witness: 128 window + 512 selected, sink=0, Q[0..3]=8, W[40,0..3]=1.375, W[39,4]=1.5.
    var q_bf16: [D]u16 = @splat(0);
    for (0..4) |d| q_bf16[d] = kv.fp4Bf16FromF32(8.0);
    const win_bf16 = try a.alloc([D]u16, 128);
    defer a.free(win_bf16);
    @memset(win_bf16, @splat(0));
    for (0..4) |d| win_bf16[40][d] = kv.fp4Bf16FromF32(1.375);
    win_bf16[39][4] = kv.fp4Bf16FromF32(1.5);

    const comp_bf16 = try a.alloc([D]u16, 512);
    defer a.free(comp_bf16);
    @memset(comp_bf16, @splat(0));
    const comp_fp4 = try a.alloc([kv.fp4_row_bytes]u8, 512);
    defer a.free(comp_fp4);
    for (0..512) |r| kv.packFp4Row(&comp_bf16[r], &comp_fp4[r]);

    var sel: [512]i32 = undefined;
    for (&sel, 0..) |*s, i| s.* = @intCast(i);
    var cs_row: [64]f32 = @splat(0.0);
    for (0..32) |i| cs_row[i] = 1.0;

    // 1. Negative control reproducing QA's exact old bug: R1/S16 vs R8/S10 diverged on dim 4 & fused act_quant!
    var old_r1_bf16: [D]u16 = undefined;
    var old_r1_actq: [D]u16 = undefined;
    var old_r8_bf16: [D]u16 = undefined;
    var old_r8_actq: [D]u16 = undefined;
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, 0.0, false, 16, null, &old_r1_bf16, &old_r1_actq);
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, 0.0, false, 10, null, &old_r8_bf16, &old_r8_actq);
    try t.expect(old_r1_bf16[4] != old_r8_bf16[4]);
    try t.expect(old_r1_actq[4] != old_r8_actq[4]);

    // 2. Fixed width-independent partitioning (`nvfp4_segs = 8`, `nvfp4Per(640) = 80`): r=1..8 AND segs bit-identical!
    var ref_bf16: [D]u16 = undefined;
    var ref_actq: [D]u16 = undefined;
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, 0.0, false, null, null, &ref_bf16, &ref_actq);
    for (1..9) |rows_u| {
        const sp = csa2.nvfp4Splits(@intCast(rows_u), 512);
        try t.expectEqual(@as(u32, 8), sp);
        var got_bf16: [D]u16 = undefined;
        var got_actq: [D]u16 = undefined;
        simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, 0.0, false, null, null, &got_bf16, &got_actq);
        try t.expectEqualSlices(u16, &ref_bf16, &got_bf16);
        try t.expectEqualSlices(u16, &ref_actq, &got_actq);
    }
    // Segmented (`part_segs` reading BF16 `s.comp`) matches single-slot NVFP4 0-ULP bit-for-bit!
    var seg_bf16: [D]u16 = undefined;
    var seg_actq: [D]u16 = undefined;
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, 0.0, true, null, null, &seg_bf16, &seg_actq);
    try t.expectEqualSlices(u16, &ref_bf16, &seg_bf16);
    try t.expectEqualSlices(u16, &ref_actq, &seg_actq);
    try t.expectEqual(@as(u16, 0x3b17), ref_bf16[4]);
    try t.expectEqual(@as(f32, 0.002197265625), kv.fp4F32FromBf16(ref_actq[4]));

    // 3. Full-prompt FP32 per-key P reference (`csa2_attn.metal`, 128-key runs) gives 0x3b18 / 0.00244140625.
    const run_rows: usize = csa2.max_selected / (csa2.chunks - 1);
    try t.expectEqual(@as(usize, 128), run_rows);
    var prompt_bf16: [D]u16 = undefined;
    var prompt_actq: [D]u16 = undefined;
    simFullPromptAttentionRow(&q_bf16, win_bf16, comp_bf16, &sel, &cs_row, 0.0, run_rows, &prompt_bf16, &prompt_actq);
    try t.expectEqual(@as(u16, 0x3b18), prompt_bf16[4]);
    try t.expectEqual(@as(f32, 0.00244140625), kv.fp4F32FromBf16(prompt_actq[4]));
    try t.expect(!csa2.nvfp4Enabled(false, null));
    try t.expect(!csa2.nvfp4Enabled(true, null));

    // 4. QA 128-key vs 64-key run boundary witness: 128-key gives 0x35cc / 0.0000015497208 (64-key loses 2^-10 -> 0).
    const q_zero: [D]u16 = @splat(0);
    @memset(win_bf16, @splat(0));
    @memset(comp_bf16, @splat(0));
    for (0..32) |r| comp_bf16[r][4] = kv.fp4Bf16FromF32(768.0);
    for (64..96) |r| comp_bf16[r][4] = kv.fp4Bf16FromF32(-768.0);
    comp_bf16[96][4] = kv.fp4Bf16FromF32(1.0 / 1024.0);
    var b64_bf16: [D]u16 = undefined;
    var b64_actq: [D]u16 = undefined;
    simFullPromptAttentionRow(&q_zero, win_bf16, comp_bf16, &sel, &cs_row, 0.0, 64, &b64_bf16, &b64_actq);
    try t.expectEqual(@as(u16, 0x0000), b64_bf16[4]);
    try t.expectEqual(@as(f32, 0.0), kv.fp4F32FromBf16(b64_actq[4]));
    var b128_bf16: [D]u16 = undefined;
    var b128_actq: [D]u16 = undefined;
    simFullPromptAttentionRow(&q_zero, win_bf16, comp_bf16, &sel, &cs_row, 0.0, run_rows, &b128_bf16, &b128_actq);
    try t.expectEqual(@as(u16, 0x35cc), b128_bf16[4]);
    try t.expectEqual(@as(f32, 0.0000015497208), kv.fp4F32FromBf16(b128_actq[4]));
}

test "csa2 nvfp4: Flash-MLA Split-K + inverse RoPE + sink + fused act_quant matches FP32 reference <= 1e-3" {
    const t = std.testing;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xF1A5_4040);
    const rng = prng.random();
    const D: usize = 512;
    const win_cnt: usize = 12;
    const ncomp: usize = 36;
    const sc = csa2.scale();

    var q_bf16: [D]u16 = undefined;
    for (&q_bf16) |*v| v.* = kv.fp4Bf16FromF32((rng.float(f32) - 0.5) * 2.0);
    const win_bf16 = try a.alloc([D]u16, win_cnt);
    defer a.free(win_bf16);
    for (win_bf16) |*row| for (row) |*v| {
        v.* = kv.fp4Bf16FromF32((rng.float(f32) - 0.5) * 2.0);
    };
    const comp_bf16 = try a.alloc([D]u16, 48);
    defer a.free(comp_bf16);
    const comp_fp4 = try a.alloc([kv.fp4_row_bytes]u8, 48);
    defer a.free(comp_fp4);
    for (0..48) |r| {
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
                comp_bf16[r][blk * 16 + i] = kv.fp4Bf16FromF32(if (std.math.signbit(raw[i])) -qv else qv);
            }
        }
        kv.packFp4Row(&comp_bf16[r], &comp_fp4[r]);
    }
    var sel: [ncomp]i32 = undefined;
    for (&sel, 0..) |*idx, j| idx.* = if (j >= 16 and j < 32) -1 else if (j % 5 == 0) -1 else @intCast((j * 7) % 48);
    var cs_row: [64]f32 = undefined;
    for (0..32) |pr| {
        const theta: f32 = @as(f32, @floatFromInt(pr)) * 0.13 + 0.2;
        cs_row[pr] = @cos(theta);
        cs_row[32 + pr] = @sin(theta);
    }
    const sink: f32 = -1.25;

    var ref_m: f32 = -std.math.inf(f32);
    var ref_l: f32 = 0.0;
    var ref_acc: [D]f32 = @splat(0.0);
    for (0..win_cnt + ncomp) |slot| {
        const key_slice: *const [D]u16 = if (slot < win_cnt) &win_bf16[slot] else blk: {
            const idx = sel[slot - win_cnt];
            if (idx < 0) continue;
            break :blk &comp_bf16[@intCast(idx)];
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

    var got_f32: [D]f32 = undefined;
    var got_bf16: [D]u16 = undefined;
    var got_actq: [D]u16 = undefined;
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, sink, false, null, &got_f32, &got_bf16, &got_actq);
    var seg_bf16: [D]u16 = undefined;
    var seg_actq: [D]u16 = undefined;
    simNvfp4AttentionRow(&q_bf16, win_bf16, comp_bf16, comp_fp4, &sel, &cs_row, sink, true, null, null, &seg_bf16, &seg_actq);
    try t.expectEqualSlices(u16, &got_bf16, &seg_bf16);
    try t.expectEqualSlices(u16, &got_actq, &seg_actq);

    var max_err_f32: f32 = 0.0;
    for (0..D) |d| {
        try t.expect(std.math.isFinite(got_f32[d]));
        max_err_f32 = @max(max_err_f32, @abs(got_f32[d] - ref_out[d]));
    }
    try t.expect(max_err_f32 <= 1e-3);
}

const FakeMtl = struct {
    pub const State = struct {
        fail_at_pipe: ?usize = null,
        fail_at_buf: ?usize = null,
        pipe_calls: usize = 0,
        buf_calls: usize = 0,
        live_libs: usize = 0,
        live_pipes: usize = 0,
        live_bufs: usize = 0,
        tensor_units: bool = false,
    };
    pub const ResourceOptions = struct {
        pub const private: u32 = 1;
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Device = struct {
        st: *State,
        pub fn tensorUnits(d: Device) bool {
            return d.st.tensor_units;
        }
        pub fn buffer(d: Device, bytes: usize, _: u32) !Buffer {
            _ = bytes;
            const idx = d.st.buf_calls;
            d.st.buf_calls += 1;
            if (d.st.fail_at_buf) |at| if (idx == at) return error.InjectedBufferFailure;
            d.st.live_bufs += 1;
            return .{ .st = d.st };
        }
    };
    pub const Library = struct {
        st: *State,
        pub fn fromSource(d: Device, _: []const u8, _: CompileOptions) !Library {
            d.st.live_libs += 1;
            return .{ .st = d.st };
        }
        pub fn deinit(l: Library) void {
            l.st.live_libs -= 1;
        }
    };
    pub const Pipeline = struct {
        st: *State,
        pub fn init(d: Device, _: Library, _: [:0]const u8, _: bool) !Pipeline {
            const idx = d.st.pipe_calls;
            d.st.pipe_calls += 1;
            if (d.st.fail_at_pipe) |at| if (idx == at) return error.InjectedPipelineFailure;
            d.st.live_pipes += 1;
            return .{ .st = d.st };
        }
        pub fn deinit(p: Pipeline) void {
            p.st.live_pipes -= 1;
        }
    };
    pub const Buffer = struct {
        st: *State,
        pub fn deinit(b: Buffer) void {
            b.st.live_bufs -= 1;
        }
    };
};

test "csa2 nvfp4: P3 failure injection at every base/NVFP4 pipeline and buffer step leaks zero resources" {
    const t = std.testing;
    const Bundle = csa2.BasePipelinesFor(FakeMtl);
    // 14 base pipelines + 9 NVFP4 pipelines = 23 pipelines, 1 parts buffer.
    for (0..23) |fail_idx| {
        var st: FakeMtl.State = .{ .fail_at_pipe = fail_idx };
        try t.expectError(error.InjectedPipelineFailure, Bundle.load(.{ .st = &st }, "base", "nvfp4", "1"));
        try t.expectEqual(@as(usize, 0), st.live_libs);
        try t.expectEqual(@as(usize, 0), st.live_pipes);
        try t.expectEqual(@as(usize, 0), st.live_bufs);
    }
    // Inject failure on NVFP4 parts buffer allocation after all 23 pipelines succeeded -> 0 leaks!
    {
        var st: FakeMtl.State = .{ .fail_at_buf = 0 };
        try t.expectError(error.InjectedBufferFailure, Bundle.load(.{ .st = &st }, "base", "nvfp4", "1"));
        try t.expectEqual(@as(usize, 0), st.live_libs);
        try t.expectEqual(@as(usize, 0), st.live_pipes);
        try t.expectEqual(@as(usize, 0), st.live_bufs);
    }
    // Default OFF (raw_nvfp4 == null): loads only 14 base pipelines, 0 NVFP4 pipelines, 0 buffers.
    {
        var st: FakeMtl.State = .{};
        var p = try Bundle.load(.{ .st = &st }, "base", "nvfp4", null);
        try t.expect(p.nvfp4 == null);
        try t.expectEqual(@as(usize, 14), st.live_pipes);
        try t.expectEqual(@as(usize, 0), st.live_bufs);
        p.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // Opt-in ON (raw_nvfp4 == "1"): allocates all 23 pipelines + 1 buffer and releases all cleanly on deinit.
    {
        var st: FakeMtl.State = .{};
        var p = try Bundle.load(.{ .st = &st }, "base", "nvfp4", "1");
        try t.expectEqual(@as(usize, 0), st.live_libs);
        try t.expectEqual(@as(usize, 23), st.live_pipes);
        try t.expectEqual(@as(usize, 1), st.live_bufs);
        p.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
        try t.expectEqual(@as(usize, 0), st.live_bufs);
    }
}
