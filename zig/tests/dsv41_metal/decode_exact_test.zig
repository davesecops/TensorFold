//! Device-side comparisons against the uncompressed and unfused DeepSeek paths.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const src = @import("kernel_sources");
const expect = std.testing.expect;

fn randomBf16(b: mtl.Buffer, n: usize, seed: u64) void {
    var p = std.Random.DefaultPrng.init(seed);
    for (b.slice(u16, n)) |*v| {
        const x = p.random().int(u16);
        v.* = (x & 0x807f) | ((113 + (x >> 7) % 17) << 7);
    }
}

test "the lossless draft-independent target head reproduces the bf16 matvec's fp32 bits" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const k = 5120;
    const n = 4128;
    const x = try dev.buffer(8 * k * 2, mtl.ResourceOptions.shared);
    defer x.deinit();
    const w = try dev.buffer(n * k * 2, mtl.ResourceOptions.shared);
    defer w.deinit();
    const y = try dev.buffer(n * 8 * 4, mtl.ResourceOptions.shared);
    defer y.deinit();
    const z = try dev.buffer(n * 8 * 4, mtl.ResourceOptions.shared);
    defer z.deinit();
    randomBf16(x, k * 8, 34);
    randomBf16(w, k * n, 67);
    // Exercise the escape stream at both ends of each exponent range.
    const edge = [_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000, 0x0001, 0x7f7f, 0, 0x8080 };
    for (edge, 0..) |v, i| w.slice(u16, k * n)[k * i + 32 * i + 17] = v;
    var mv = try pkg.mv.Pipelines.load(dev);
    defer mv.deinit();
    inline for (.{ "", "#define TF_DSV41_LANE_ORDER 1\n" }) |prefix| {
        var packer = try mtl.lbf11.Packer.load(dev, prefix ++ src.lbf11_pack);
        defer packer.deinit();
        var lb = try mtl.lbf11.GemvPipelines.load(dev, prefix ++ src.lbf11_gemv);
        defer lb.deinit();
        var packed_w = try packer.packBuffer(dev, w, 0, n, k);
        defer packed_w.deinit();
        try expect(try packer.verifyBitExact(dev, w.contents()[0 .. k * n * 2], packed_w));
        var diff: usize = 0;
        var count: usize = 0;
        for (1..9) |r| {
            const rows: u32 = @intCast(r);
            const cmd = q.commandBuffer();
            const e = cmd.compute(.serial);
            try pkg.mv.encode(&mv, e, .{ .buf = x }, .{ .buf = w }, .{ .buf = y }, .{ .k = k, .n = n, .rows = rows });
            lb.encode(e, x, 0, packed_w, z, 0, rows, k, n, 0, 0, 1, true, false);
            e.end();
            cmd.commit();
            cmd.wait();
            try expect(cmd.failure() == null);
            for (y.slice(u32, n * r), z.slice(u32, n * r)) |a, b| diff += @intFromBool(a != b);
            count += n * r;
        }
        std.debug.print("LBF11 lane_order={} unequal logits {d}/{d}\n", .{ prefix.len != 0, diff, count });
        if (prefix.len != 0) try expect(diff == 0);
    }
}

const f = pkg.pipelines.fused;
const g = pkg.glue;
const cp = pkg.pipelines.compress;

fn complete(cmd: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cmd.commit();
    cmd.wait();
    try expect(cmd.failure() == null);
}

fn shared(dev: mtl.Device, n: usize) !mtl.Buffer {
    const b = try dev.buffer(n, mtl.ResourceOptions.shared);
    @memset(b.contents()[0..n], 0xa5);
    return b;
}

fn same(a: mtl.Buffer, b: mtl.Buffer, n: usize) !void {
    try std.testing.expectEqualSlices(u8, a.contents()[0..n], b.contents()[0..n]);
}

test "fused query, latent and index keys match standalone stages with special values, skipped rows and two slots" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    var fp = try f.Pipelines.load(dev);
    defer fp.deinit();
    var gp = try g.Pipelines.load(dev, src.dsv41.glue_tmp);
    defer gp.deinit();
    var comp = try cp.Pipelines.load(dev);
    defer comp.deinit();
    const R = 10;
    const bytes = R * 128 * 2;
    const x = try shared(dev, bytes);
    defer x.deinit();
    randomBf16(x, 128 * R, 93);
    for ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000, 0, 0x0001, 0x3e80, 0x7f7f }, 0..) |b, i| {
        x.slice(u16, 128 * R)[128 * i + 2] = b;
        x.slice(u16, 128 * R)[128 * i + 67] = b;
    }
    const wt = try shared(dev, 128 * 4);
    defer wt.deinit();
    @memset(wt.slice(f32, 128), 1.25);
    const cs = try shared(dev, 64 * 4 * 2);
    defer cs.deinit();
    for (cs.slice(f32, 128), 0..) |*v, i| v.* = if (i % 64 < 32) 0.8 else 0.6;
    const pos = try shared(dev, R * 4);
    defer pos.deinit();
    @memcpy(pos.slice(i32, R), &[_]i32{ 0, 1, 0, 1, 0, 1, 0, 1, -1, 2 });
    const dest = try shared(dev, R * 4);
    defer dest.deinit();
    @memcpy(dest.slice(i32, R), &[_]i32{ 0, 1, 2, 3, 4, 5, 6, -1, -1, -1 });
    const rot = try shared(dev, bytes);
    defer rot.deinit();
    const tail = try shared(dev, bytes);
    defer tail.deinit();
    for ([_]mtl.Buffer{ rot, tail }) |b| @memcpy(b.contents()[0..bytes], x.contents()[0..bytes]);
    const norm = try shared(dev, bytes);
    defer norm.deinit();
    const normrot = try shared(dev, bytes);
    defer normrot.deinit();
    const a = try shared(dev, bytes);
    defer a.deinit();
    const b = try shared(dev, bytes);
    defer b.deinit();
    const ka = try shared(dev, R * 68);
    defer ka.deinit();
    const kb = try shared(dev, R * 68);
    defer kb.deinit();
    const qa = try shared(dev, R * 68);
    defer qa.deinit();
    const qb = try shared(dev, R * 68);
    defer qb.deinit();
    const cmd = q.commandBuffer();
    const e = cmd.compute(.serial);
    try g.rope(&gp, e, .{ .buf = x }, .{ .buf = rot }, .{ .buf = pos }, .{ .buf = cs }, R, 1, 128, 2);
    try f.ropeTail(&fp, e, .{ .buf = tail }, .{ .buf = pos }, .{ .buf = cs }, R, 1, 128, 2);
    cp.fp4pack(&comp, e, .{ .buf = rot }, .{ .buf = qa }, .{ .buf = qa, .off = R * 64 }, R - 2, .{ .blocks = 4, .in_stride = 128, .code_row = 64, .scale_row = 4 });
    f.ixqRopePack(&fp, e, .{ .buf = x }, .{ .buf = pos }, .{ .buf = cs }, .{ .buf = qb }, .{ .buf = qb, .off = R * 64 }, R, 1, 2);
    cp.fp4rt(&comp, e, .{ .buf = rot }, .{ .buf = a }, .{ .buf = dest }, R, 128);
    try f.latRopeFp4Rt(&fp, e, .{ .buf = x }, .{ .buf = b }, .{ .buf = pos }, .{ .buf = cs }, .{ .buf = dest }, R, 128, 2);
    g.rmsnorm(&gp, e, .{ .buf = x }, .{ .buf = wt }, .{ .buf = norm }, R, 128, 1e-6);
    try g.rope(&gp, e, .{ .buf = norm }, .{ .buf = normrot }, .{ .buf = pos }, .{ .buf = cs }, R, 1, 128, 2);
    cp.fp4pack(&comp, e, .{ .buf = normrot }, .{ .buf = ka }, .{ .buf = ka }, R, .{ .blocks = 4, .in_stride = 128, .code_row = 68, .scale_row = 68, .scale_off = 64, .dest = .{ .buf = dest } });
    f.ikNormRopePack(&fp, e, .{ .buf = x }, .{ .buf = wt }, .{ .buf = kb }, .{ .buf = pos }, .{ .buf = cs }, .{ .buf = dest }, R, 2, 1e-6);
    try complete(cmd, e);
    try same(rot, tail, bytes);
    try same(qa, qb, 68 * R);
    try same(a, b, bytes);
    try same(ka, kb, 68 * R);

    @memset(b.contents()[0..bytes], 0xa5);
    @memset(kb.contents()[0 .. R * 68], 0xa5);
    const slots = try shared(dev, R * 4);
    defer slots.deinit();
    const table = try shared(dev, 2 * @sizeOf(pkg.segs.Seg));
    defer table.deinit();
    for (table.slice(pkg.segs.Seg, 2), 0..) |*s, i| s.* = .{ .pool = b.gpuAddress() + i * 4 * 256, .keys = kb.gpuAddress() + i * 4 * 68, .base = @intCast(i * 4), .rows = if (i == 0) 4 else 6 };
    @memcpy(slots.slice(i32, R), &[_]i32{ 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 });
    @memcpy(dest.slice(i32, R), &[_]i32{ 0, 1, 2, 3, 0, 1, 2, -1, 4, 5 });
    const cmd2 = q.commandBuffer();
    const e2 = cmd2.compute(.serial);
    e2.useResources(&.{ b.id, kb.id }, mtl.ResourceUsage.write);
    try f.latRopeFp4RtSegs(&fp, e2, .{ .buf = x }, .{ .buf = pos }, .{ .buf = cs }, .{ .buf = dest }, .{ .buf = table }, .{ .buf = slots }, R, 128, 2);
    f.ikNormRopePackSegs(&fp, e2, .{ .buf = x }, .{ .buf = wt }, .{ .buf = pos }, .{ .buf = cs }, .{ .buf = dest }, .{ .buf = table }, .{ .buf = slots }, R, 2, 1e-6);
    try complete(cmd2, e2);
    try same(a, b, bytes);
    try same(ka, kb, 68 * R);
}

test "attention output and grouped act_quant match separately launched kernels" {
    const att = pkg.csa2_attn;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var p = try att.Pipelines.loadWithDspark(dev);
    defer p.deinit();
    var fp = try f.Pipelines.load(dev);
    defer fp.deinit();
    const H = 4;
    const R = 6;
    const D = 512;
    const bytes = R * H * D * 2;
    const query = try shared(dev, bytes);
    defer query.deinit();
    randomBf16(query, bytes / 2, 7);
    for ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000, 0, 1 }, 0..) |b, i| query.slice(u16, bytes / 2)[H * D * i + 31] = b;
    const kv = try shared(dev, 2 * (128 + R) * D * 2);
    defer kv.deinit();
    randomBf16(kv, 2 * (128 + R) * D, 42);
    const ix = try shared(dev, R * 512 * 4);
    defer ix.deinit();
    for (ix.slice(i32, R * 512), 0..) |*v, i| v.* = if (i % 9 == 0) -1 else @intCast(i % 128);
    const meta = try shared(dev, R * @sizeOf(att.Meta));
    defer meta.deinit();
    const asks = try shared(dev, 2 * @sizeOf(att.DsparkAsk));
    defer asks.deinit();
    asks.slice(att.DsparkAsk, 2)[0] = .{ .base = 0, .ctx_count = 13, .first_mod = 120, .start_pos = 1 };
    asks.slice(att.DsparkAsk, 2)[1] = .{ .base = 128 + R, .ctx_count = 128, .first_mod = 3, .start_pos = 9 };
    const sink = try shared(dev, H * 4);
    defer sink.deinit();
    @memset(sink.slice(f32, H), 0.5);
    const cs = try shared(dev, 128 * 64 * 4);
    defer cs.deinit();
    for (cs.slice(f32, 128 * 64), 0..) |*v, i| v.* = if (i % 64 < 32) 0.8 else 0.6;
    const plain = try shared(dev, bytes);
    defer plain.deinit();
    const ref = try shared(dev, bytes + 256);
    defer ref.deinit();
    const out = try shared(dev, bytes + 256);
    defer out.deinit();
    const cases = [_]u32{ 0, 128, 129, 512, 513 };
    for (cases) |keys| {
        for (meta.slice(att.Meta, R), 0..) |*v, i| v.* = .{ .pos = @intCast(120 + i), .wofs = 0, .wbase = -1, .cofs = 0, .ncomp = @intCast(@min(keys, 512)) };
        const cmd = queue.commandBuffer();
        const e = cmd.compute(.serial);
        for ([_]u32{ 0, 2 }) |groups| {
            const dest = if (groups == 0) plain else out;
            if (keys > 512) {
                try att.encodeDsparkActq(&p, e, .{ .buf = query }, .{ .buf = kv }, .{ .buf = asks }, .{ .buf = sink }, .{ .buf = cs }, .{ .buf = dest }, 2, R / 2, H, 128, groups);
            } else {
                const bind: att.Bind = .{ .q = .{ .buf = query }, .w = .{ .buf = kv }, .c = .{ .buf = kv }, .i = .{ .buf = ix }, .m = .{ .buf = meta }, .sk = .{ .buf = sink }, .cs = .{ .buf = cs }, .o = .{ .buf = dest } };
                try att.encodeDecodeComp(&p, e, bind, .{ .heads = H, .rows = R, .o_groups = groups }, keys);
            }
        }
        const kg = H * D / 2;
        try f.actq(&fp, e, .{ .buf = plain }, .{ .buf = ref }, g.Strides{ .k = kg, .nb = R, .na = 2, .sa = kg, .sb = H * D, .ta = R * kg, .tb = kg });
        try complete(cmd, e);
        try same(ref, out, bytes + 256);
    }
    try std.testing.expectError(error.BadAttnShape, att.check(.{ .heads = H, .rows = R, .o_groups = 3 }));
    try std.testing.expectError(error.BadAttnShape, att.check(.{ .heads = H, .rows = R, .o_groups = 2, .out = .f32 }));
}

test "packed decode FP8 matches each independent row for grouped and ungrouped projections" {
    const mma = pkg.pipelines.fp8_mma;
    const fp8 = pkg.pipelines.fp8;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = try dev.queue();
    defer q.deinit();
    const d = try mma.Decode.init(dev);
    defer d.deinit();
    var base = try fp8.Pipelines.load(dev);
    defer base.deinit();
    const Shape = struct { u32, u32, u32 };
    for ([_]Shape{ .{ 1280, 32768, 1 }, .{ 4096, 1024, 8 }, .{ 8192, 5120, 1 }, .{ 5120, 1280, 1 }, .{ 2304, 5120, 1 } }) |shape| {
        const k, const n, const groups = shape;
        const nk = k * n * groups;
        const w = try shared(dev, nk);
        defer w.deinit();
        const s = try shared(dev, nk / 1024);
        defer s.deinit();
        const view = try shared(dev, nk);
        defer view.deinit();
        const x = try shared(dev, 8 * k * groups * 2);
        defer x.deinit();
        const y = try shared(dev, 8 * n * groups * 2 + 256);
        defer y.deinit();
        const z = try shared(dev, 8 * n * groups * 2 + 256);
        defer z.deinit();
        const flag = try shared(dev, 4);
        defer flag.deinit();
        var rng = std.Random.DefaultPrng.init(99);
        rng.random().bytes(w.contents()[0..nk]);
        for (w.contents()[0..nk]) |*code| if (code.* & 127 == 127) {
            code.* = 0;
        };
        for (s.contents()[0 .. nk / 1024]) |*code| code.* = 105 + @as(u8, rng.random().int(u4));
        randomBf16(x, 8 * k * groups, 71);
        flag.slice(u32, 1)[0] = 0;
        const cmd = q.commandBuffer();
        const e = cmd.compute(.serial);
        e.setPipeline(d.pack);
        for ([_]mtl.Buffer{ w, s, view, flag }, 0..) |b, i| e.setBuffer(b, 0, i);
        e.setValue(k, 4);
        e.dispatchThreads(mtl.Size.of(nk / 8, 1, 1), mtl.Size.of(256, 1, 1));
        try complete(cmd, e);
        try expect(flag.slice(u32, 1)[0] == 0);
        // The last row includes exceptional BF16 inputs, including a NaN and both infinities.
        for ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000, 1 }, 0..) |v, i| x.slice(u16, 8 * k * groups)[7 * k + 31 + i] = v;
        for (1..9) |r| {
            const rows: u32 = @intCast(r);
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            try fp8.encodeWhole(&base, enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = s }, .{ .buf = y }, .{ .k = k, .n = n, .rows = rows, .out = .bf16, .split = fp8.splitOf(k) }, .{ .n = groups, .xs = rows * k * 2, .ws = n * k, .ss = n * k / 1024, .ys = rows * n * 2 });
            try d.encode(enc, .{ .buf = x }, .{ .buf = view }, .{ .buf = s }, .{ .buf = z }, rows, k, n, groups);
            try complete(cb, enc);
            try same(y, z, 8 * n * groups * 2 + 256);
        }
    }
}

test "prompt F16 unpack agrees with raw index scores at an odd pair tail with masked and nonfinite inputs" {
    const ix = pkg.pipelines.index;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const queue = try dev.queue();
    defer queue.deinit();
    var p = try ix.Pipelines.load(dev);
    defer p.deinit();
    const R = 19;
    const K = 129;
    const q = try shared(dev, R * 32 * 64);
    defer q.deinit();
    const qs = try shared(dev, R * 32 * 4);
    defer qs.deinit();
    const w = try shared(dev, R * 32 * 2);
    defer w.deinit();
    const ik = try shared(dev, K * 68);
    defer ik.deinit();
    const qf = try shared(dev, R * 32 * 128 * 2);
    defer qf.deinit();
    const we = try shared(dev, R * 32 * 4);
    defer we.deinit();
    const kf = try shared(dev, (K + 1) * 128 * 2);
    defer kf.deinit();
    const ks = try shared(dev, (K + 1) * 4);
    defer ks.deinit();
    const cm = try shared(dev, R * 17);
    defer cm.deinit();
    const ref = try shared(dev, R * K * 4 + 256);
    defer ref.deinit();
    const out = try shared(dev, R * K * 4 + 256);
    defer out.deinit();
    var rng = std.Random.DefaultPrng.init(101);
    rng.random().bytes(q.contents()[0 .. R * 32 * 64]);
    rng.random().bytes(ik.contents()[0 .. K * 68]);
    randomBf16(w, R * 32, 13);
    for (qs.contents()[0 .. R * 32 * 4], 0..) |*x, i| x.* = @intCast(116 + i % 15);
    for (0..K) |i| @memset(ik.contents()[i * 68 + 64 ..][0..4], @intCast(119 + i % 13));
    for (cm.contents()[0 .. R * 17], 0..) |*x, i| x.* = @intFromBool(i % 3 != 1);
    for ([_]u16{ 0x8000, 0x7fc1, 0x7f80, 0xff80 }, 0..) |b, i| w.slice(u16, R * 32)[i * 32 + 2] = b;
    ik.contents()[64] = 255;
    qs.contents()[11 * 32 * 4 + 7] = 0;
    for ([_]u32{ 0, 17 }) |mask| {
        const call: ix.Call = .{ .keys = K, .rows = R, .mask_stride = mask, .start = K - 8, .chunk = 32 };
        const cmd = queue.commandBuffer();
        const e = cmd.compute(.serial);
        try ix.encode(&p, e, .{ .buf = q }, .{ .buf = qs }, .{ .buf = w }, .{ .buf = ik }, .{ .buf = ref }, .{ .buf = cm }, call);
        ix.encodeUnpackQ(&p, e, .{ .buf = q }, .{ .buf = w }, .{ .buf = qf }, .{ .buf = we }, R, 32, 0x1p-6);
        ix.encodeUnpackK(&p, e, .{ .buf = ik }, .{ .buf = kf }, .{ .buf = ks }, K, 68);
        try ix.encodeF16(&p, e, .{ .buf = qf }, .{ .buf = we }, .{ .buf = kf }, .{ .buf = ks }, .{ .buf = out }, .{ .buf = cm }, .{ .buf = qs }, call);
        try complete(cmd, e);
        try same(ref, out, R * K * 4 + 256);
    }
}
