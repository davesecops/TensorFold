//! CSA2 prompt pairs against serial softmax for one of the 512 identically weighted dimensions per head.
const std = @import("std");

const Key = struct {
    score: [2]f32,
    value: f32,
    valid: bool = true,
};

const Head = struct {
    max: f32 = -1e30,
    sum: f32 = 0,
    acc: f32 = 0,

    fn push(s: *Head, w: f32, value: f32) void {
        if (w > s.max) {
            const scale = @exp(s.max - w);
            s.acc *= scale;
            s.sum *= scale;
            s.max = w;
        }
        const p = @exp(w - s.max);
        s.sum += p;
        s.acc = @mulAdd(f32, p, value, s.acc);
    }
};

fn serial(heads: *[2]Head, keys: []const Key) void {
    for (keys) |k| {
        if (!k.valid) continue;
        for (heads, k.score) |*head, w| head.push(w, k.value);
    }
}

fn pair(heads: *[2]Head, keys: *const [2]Key) bool {
    for (heads, 0..) |head, h| {
        if (!(keys[0].score[h] <= head.max and keys[1].score[h] <= head.max)) {
            serial(heads, keys);
            return false;
        }
    }
    var quad: [4]f32 = undefined;
    for (&quad, 0..) |*p, lane| {
        const h = lane & 1;
        p.* = @exp(keys[lane >> 1].score[h] - heads[h].max);
    }
    for (heads, 0..) |*s, h| {
        const a = quad[h];
        const b = quad[h + 2];
        s.sum = (s.sum + a) + b;
        s.acc = @mulAdd(f32, b, keys[1].value, @mulAdd(f32, a, keys[0].value, s.acc));
    }
    return true;
}

test "dsv41 prefill: reduce2 duplicates the two head scores in quad lanes 2 and 3" {
    var prng = std.Random.DefaultPrng.init(172);
    for (0..128) |_| {
        var partial: [2][32]f32 = undefined;
        for (&partial) |*head| for (head) |*v| {
            v.* = @as(f32, @floatFromInt(prng.random().int(i32))) * 0x1p-28;
        };
        var w: [32]f32 = undefined;
        for (&w, 0..) |*v, lane| v.* = partial[lane & 1][lane] + partial[lane & 1][lane ^ 1];
        for ([_]usize{ 2, 4, 8, 16 }) |mask| {
            const prev = w;
            for (&w, 0..) |*v, lane| v.* += prev[lane ^ mask];
        }
        for (w, 0..) |v, lane| try std.testing.expectEqual(@as(u32, @bitCast(w[lane & 1])), @as(u32, @bitCast(v)));
    }
}

test "dsv41 prefill: CSA2 paired probabilities preserve serial bits through window and selected tails" {
    var keys: [512]Key = undefined;
    var prng = std.Random.DefaultPrng.init(173);
    for (&keys) |*key| {
        const r = prng.random();
        key.* = .{ .score = .{ r.float(f32) * 12 - 6, r.float(f32) * 8 - 4 }, .value = r.float(f32) * 100 - 50 };
    }
    var fast: usize = 0;
    var slow: usize = 0;
    for ([_]usize{ 2, 4 }) |width| {
        // A linear window consumes pairs. A selected int4 with holes falls back to individual keys.
        if (width == 4) for ([_]usize{ 0, 7, 126, 128, 257, 510 }) |i| {
            keys[i].valid = false;
        };
        for ([_]usize{ 0, 1, 2, 3, 4, 5, 127, 128, 129, 255, 256, 511, 512 }) |count| {
            var offset: usize = 0;
            while (offset < count) : (offset += 128) {
                const run = keys[offset..@min(count, offset + 128)];
                var want: [2]Head = @splat(.{});
                var got = want;
                serial(&want, run);
                var j: usize = 0;
                while (j < run.len) : (j += width) {
                    const group = run[j..@min(j + width, run.len)];
                    var complete = group.len == width;
                    for (group) |k| complete = complete and k.valid;
                    if (!complete) {
                        serial(&got, group);
                        continue;
                    }
                    for (0..width / 2) |i| {
                        if (pair(&got, group[i * 2 ..][0..2])) fast += 1 else slow += 1;
                    }
                }
                try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
            }
        }
    }
    try std.testing.expect(fast > 0 and slow > 0);
}

test "dsv41 prefill: ties can share an exponential, rises and NaN scores must rescale in order" {
    const tie: Key = .{ .score = .{ 2, 3 }, .value = 0.375 };
    const seed: [2]Head = .{ .{ .max = 2, .acc = -1, .sum = 2 }, .{ .max = 3, .acc = 1, .sum = 4 } };
    for ([_]f32{ 2, 4, std.math.inf(f32), std.math.nan(f32) }) |score| {
        for (0..4) |lane| {
            var keys = [_]Key{ tie, tie };
            keys[lane / 2].score[lane & 1] = score;
            var want = seed;
            var got = seed;
            serial(&want, &keys);
            try std.testing.expectEqual(score == 2, pair(&got, &keys));
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
        }
    }
}
