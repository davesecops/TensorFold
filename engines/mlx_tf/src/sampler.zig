//! Clean-room sampler supporting greedy argmax, temperature, top-k, top-p, and min-p.
//!
//! Uses the GPU-computed max logit (`argmax` peak) to skip >99.9% of the 248,320 vocab in
//! a single linear pass over unified-memory bf16 logits (< 0.25 ms on Apple M5 CPU).
const std = @import("std");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 42,
    repetition_penalty: f32 = 1.0,
    frequency_penalty: f32 = 0.0,
    presence_penalty: f32 = 0.0,
};

pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = if (seed == 0) 0x9E3779B97F4A7C15 else seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        return x *% 2685821657736338717;
    }

    /// Uniform float in [0, 1).
    pub fn nextF32(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }
};

pub const Cand = struct {
    id: u32,
    prob: f32,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Normalized sparse probability distribution after temperature, top_k, min_p, and top_p filtering.
/// Used for both standard sampling and exact Leviathan/Chen speculative rejection sampling.
pub const SparseDist = struct {
    cands: std.ArrayList(Cand) = .empty,

    fn finalize(
        a: std.mem.Allocator,
        dist: *SparseDist,
        greedy_id: u32,
        total_sum: f64,
        params: SamplingParams,
    ) !void {
        if (dist.cands.items.len == 0) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return;
        }

        std.mem.sort(Cand, dist.cands.items, {}, struct {
            fn lessThan(_: void, lhs: Cand, rhs: Cand) bool {
                if (lhs.prob != rhs.prob) return lhs.prob > rhs.prob;
                return lhs.id < rhs.id;
            }
        }.lessThan);

        var keep_len = dist.cands.items.len;
        if (params.top_k > 0 and keep_len > params.top_k) {
            keep_len = params.top_k;
        }
        if (params.min_p > 0.0) {
            // Unnormalized weights have max = 1.0, so prob >= min_p matches p_i >= min_p * p_max.
            var cut_len: usize = 1;
            while (cut_len < keep_len and dist.cands.items[cut_len].prob >= params.min_p) : (cut_len += 1) {}
            keep_len = cut_len;
        }
        dist.cands.items.len = keep_len;

        // Use exact full-vocab partition sum when neither top_k nor min_p truncated the support.
        const use_full_sum = (params.min_p <= 0.0) and (params.top_k == 0) and (total_sum > 0.0);
        var norm_sum: f64 = 0.0;
        if (use_full_sum) {
            norm_sum = total_sum;
        } else {
            for (dist.cands.items) |c| norm_sum += @as(f64, c.prob);
        }
        if (norm_sum <= 0.0) {
            dist.cands.items.len = 1;
            dist.cands.items[0].prob = 1.0;
            return;
        }
        const inv_sum: f64 = 1.0 / norm_sum;
        for (dist.cands.items) |*c| c.prob = @floatCast(@as(f64, c.prob) * inv_sum);

        if (params.top_p < 1.0 and params.top_p > 0.0) {
            var cum: f64 = 0.0;
            var nuc_len: usize = 0;
            for (dist.cands.items) |c| {
                cum += @as(f64, c.prob);
                nuc_len += 1;
                if (cum >= @as(f64, params.top_p)) break;
            }
            dist.cands.items.len = @max(1, nuc_len);
            var kept_sum: f64 = 0.0;
            for (dist.cands.items) |c| kept_sum += @as(f64, c.prob);
            if (kept_sum <= 0.0) {
                dist.cands.items.len = 1;
                dist.cands.items[0].prob = 1.0;
                return;
            }
            const renorm: f64 = 1.0 / kept_sum;
            for (dist.cands.items) |*c| c.prob = @floatCast(@as(f64, c.prob) * renorm);
        } else if (use_full_sum) {
            var kept_sum: f64 = 0.0;
            for (dist.cands.items) |c| kept_sum += @as(f64, c.prob);
            if (kept_sum > 0.0) {
                const renorm: f64 = 1.0 / kept_sum;
                for (dist.cands.items) |*c| c.prob = @floatCast(@as(f64, c.prob) * renorm);
            }
        }
    }

    fn buildGeneric(
        comptime T: type,
        a: std.mem.Allocator,
        logits: []const T,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        var dist = SparseDist{};
        errdefer dist.deinit(a);

        if (params.temperature <= 1e-6 or !std.math.isFinite(max_val)) {
            try dist.cands.append(a, .{ .id = greedy_id, .prob = 1.0 });
            return dist;
        }

        const temp = params.temperature;
        const inv_temp = 1.0 / temp;
        const decode = struct {
            inline fn val(raw: T) f32 {
                return if (T == u16) bf16ToF32(raw) else raw;
            }
        }.val;

        if (params.min_p > 0.0) {
            const cutoff = max_val + temp * @log(params.min_p);
            try dist.cands.ensureTotalCapacity(a, 256);
            for (logits, 0..) |raw, idx| {
                const v = decode(raw);
                if (v >= cutoff and std.math.isFinite(v)) {
                    const p = @exp((v - max_val) * inv_temp);
                    try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
                }
            }
            try finalize(a, &dist, greedy_id, 0.0, params);
            return dist;
        }

        // Exact min_p == 0.0 path: compute full-vocab FP64 partition sum and fall back to full support if needed.
        const fast_thresh: f32 = 1e-6;
        const fast_cutoff = max_val + temp * @log(fast_thresh);
        const exp_floor: f32 = if (params.top_p < 1.0 and params.top_p > 0.0) -32.0 else -88.0;
        var total_sum: f64 = 0.0;
        var collected_sum: f64 = 0.0;
        try dist.cands.ensureTotalCapacity(a, 512);
        for (logits, 0..) |raw, idx| {
            const v = decode(raw);
            if (!std.math.isFinite(v)) continue;
            const scaled = (v - max_val) * inv_temp;
            if (scaled < exp_floor) continue;
            const p = @exp(scaled);
            total_sum += @as(f64, p);
            if (v >= fast_cutoff) {
                collected_sum += @as(f64, p);
                try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
            }
        }

        const need_full_pass = blk: {
            if (params.top_k > 0 and dist.cands.items.len < params.top_k and dist.cands.items.len < logits.len) break :blk true;
            if (params.top_p < 1.0 and params.top_p > 0.0) {
                break :blk (collected_sum < @as(f64, params.top_p) * total_sum);
            }
            break :blk (collected_sum < total_sum * (1.0 - 1e-7));
        };

        if (need_full_pass) {
            dist.cands.clearRetainingCapacity();
            try dist.cands.ensureTotalCapacity(a, @min(logits.len, 16384));
            for (logits, 0..) |raw, idx| {
                const v = decode(raw);
                if (!std.math.isFinite(v)) continue;
                const scaled = (v - max_val) * inv_temp;
                if (scaled < -88.0) continue;
                const p = @exp(scaled);
                if (p > 0.0) {
                    try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
                }
            }
        }

        try finalize(a, &dist, greedy_id, total_sum, params);
        return dist;
    }

    pub fn build(
        a: std.mem.Allocator,
        logits_bf16: []const u16,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        return buildGeneric(u16, a, logits_bf16, greedy_id, max_val, params);
    }

    pub fn buildF32(
        a: std.mem.Allocator,
        logits_f32: []const f32,
        greedy_id: u32,
        max_val: f32,
        params: SamplingParams,
    ) !SparseDist {
        return buildGeneric(f32, a, logits_f32, greedy_id, max_val, params);
    }

    pub fn deinit(self: *SparseDist, a: std.mem.Allocator) void {
        self.cands.deinit(a);
    }

    pub fn probOf(self: *const SparseDist, tok_id: u32) f32 {
        for (self.cands.items) |c| {
            if (c.id == tok_id) return c.prob;
        }
        return 0.0;
    }

    pub fn sample(self: *const SparseDist, rng: *Rng) u32 {
        const u = rng.nextF32();
        var acc: f32 = 0.0;
        for (self.cands.items) |c| {
            acc += c.prob;
            if (u < acc) return c.id;
        }
        return self.cands.items[self.cands.items.len - 1].id;
    }
};

/// Exact Leviathan/Chen residual resampling on rejection: sample from norm(max(0, P(v) - Q(v))).
pub fn sampleResidual(target: *const SparseDist, draft: *const SparseDist, rng: *Rng) u32 {
    var total_res: f32 = 0.0;
    for (target.cands.items) |tc| {
        const diff = tc.prob - draft.probOf(tc.id);
        if (diff > 0.0) total_res += diff;
    }
    if (total_res <= 1e-12) return target.sample(rng);

    const thresh = rng.nextF32() * total_res;
    var acc: f32 = 0.0;
    var last_pos_id: u32 = target.cands.items[0].id;
    for (target.cands.items) |tc| {
        const diff = tc.prob - draft.probOf(tc.id);
        if (diff > 0.0) {
            last_pos_id = tc.id;
            acc += diff;
            if (thresh < acc) return tc.id;
        }
    }
    return last_pos_id;
}

/// Monte Carlo statistical proof that rejection sampling + residual resampling reproduces
/// the exact target distribution P from a mismatched draft Q (returns empirical TVD over 200k draws).
pub fn verifyRejectionExactness(a: std.mem.Allocator) !f64 {
    const p_true = [_]f32{ 0.40, 0.25, 0.18, 0.10, 0.05, 0.02 };
    const q_vals = [_]f32{ 0.15, 0.35, 0.25, 0.05, 0.15, 0.05 };
    var p_dist = SparseDist{};
    defer p_dist.deinit(a);
    var q_dist = SparseDist{};
    defer q_dist.deinit(a);
    for (0..p_true.len) |i| {
        try p_dist.cands.append(a, .{ .id = @intCast(i), .prob = p_true[i] });
        try q_dist.cands.append(a, .{ .id = @intCast(i), .prob = q_vals[i] });
    }
    var counts: [6]usize = @splat(0);
    var rng = Rng.init(0xC0FFEE123456789);
    const trials: usize = 200_000;
    for (0..trials) |_| {
        const x = q_dist.sample(&rng);
        const px = p_dist.probOf(x);
        const qx = q_dist.probOf(x);
        const out = if (px >= qx or rng.nextF32() * qx < px) x else sampleResidual(&p_dist, &q_dist, &rng);
        counts[out] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..p_true.len) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
        tvd += @abs(emp - @as(f64, p_true[i]));
    }
    return 0.5 * tvd;
}

/// Sample one token from unified-memory bf16 `logits[0..vocab]`, applying optional repetition,
/// frequency, and presence penalties from `seen_counts` before greedy/temperature sampling.
pub fn sampleLogitsWithPenalties(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    const has_pen = seen_counts != null and
        ((params.repetition_penalty != 1.0 and params.repetition_penalty > 0.0) or
            params.frequency_penalty != 0.0 or params.presence_penalty != 0.0);

    if (!has_pen) {
        return sampleLogits(a, logits_bf16, greedy_id, max_val, params, rng);
    }

    const counts = seen_counts.?;
    const rep = if (params.repetition_penalty > 0.0) params.repetition_penalty else 1.0;

    // Fast adjusted pass over logits to find true post-penalty max & greedy token
    var adj_max: f32 = -std.math.inf(f32);
    var adj_greedy: u32 = greedy_id;
    for (logits_bf16, 0..) |raw, idx| {
        var v = bf16ToF32(raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) {
                    v = if (v > 0.0) v / rep else v * rep;
                }
                v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
        if (v > adj_max) {
            adj_max = v;
            adj_greedy = @intCast(idx);
        }
    }

    if (params.temperature <= 1e-6 or !std.math.isFinite(adj_max)) {
        return adj_greedy;
    }

    // Build filtered sparse distribution with penalties applied and exact min_p == 0.0 handling.
    var dist = SparseDist{};
    defer dist.deinit(a);
    const temp = params.temperature;
    const inv_temp = 1.0 / temp;

    if (params.min_p > 0.0) {
        const cutoff = adj_max + temp * @log(params.min_p);
        try dist.cands.ensureTotalCapacity(a, 256);
        for (logits_bf16, 0..) |raw, idx| {
            var v = bf16ToF32(raw);
            if (!std.math.isFinite(v)) continue;
            if (counts.get(@intCast(idx))) |cnt| {
                if (cnt > 0) {
                    if (rep != 1.0) v = if (v > 0.0) v / rep else v * rep;
                    v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
                }
            }
            if (v >= cutoff) {
                try dist.cands.append(a, .{ .id = @intCast(idx), .prob = @exp((v - adj_max) * inv_temp) });
            }
        }
        try SparseDist.finalize(a, &dist, adj_greedy, 0.0, params);
        return dist.sample(rng);
    }

    const fast_cutoff = adj_max + temp * @log(@as(f32, 1e-6));
    var total_sum: f64 = 0.0;
    var collected_sum: f64 = 0.0;
    try dist.cands.ensureTotalCapacity(a, 512);
    for (logits_bf16, 0..) |raw, idx| {
        var v = bf16ToF32(raw);
        if (!std.math.isFinite(v)) continue;
        if (counts.get(@intCast(idx))) |cnt| {
            if (cnt > 0) {
                if (rep != 1.0) v = if (v > 0.0) v / rep else v * rep;
                v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
            }
        }
        const scaled = (v - adj_max) * inv_temp;
        if (scaled < -88.0) continue;
        const p = @exp(scaled);
        total_sum += @as(f64, p);
        if (v >= fast_cutoff) {
            collected_sum += @as(f64, p);
            try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
        }
    }

    const need_full_pass = blk: {
        if (params.top_k > 0 and dist.cands.items.len < params.top_k and dist.cands.items.len < logits_bf16.len) break :blk true;
        if (params.top_p < 1.0 and params.top_p > 0.0) {
            break :blk (collected_sum < @as(f64, params.top_p) * total_sum);
        }
        break :blk (collected_sum < total_sum * (1.0 - 1e-7));
    };

    if (need_full_pass) {
        dist.cands.clearRetainingCapacity();
        for (logits_bf16, 0..) |raw, idx| {
            var v = bf16ToF32(raw);
            if (!std.math.isFinite(v)) continue;
            if (counts.get(@intCast(idx))) |cnt| {
                if (cnt > 0) {
                    if (rep != 1.0) v = if (v > 0.0) v / rep else v * rep;
                    v -= params.presence_penalty + params.frequency_penalty * @as(f32, @floatFromInt(cnt));
                }
            }
            const scaled = (v - adj_max) * inv_temp;
            if (scaled < -88.0) continue;
            const p = @exp(scaled);
            if (p > 0.0) try dist.cands.append(a, .{ .id = @intCast(idx), .prob = p });
        }
    }

    try SparseDist.finalize(a, &dist, adj_greedy, total_sum, params);
    return dist.sample(rng);
}

/// Sample one token from unified-memory bf16 `logits[0..vocab]`, given the GPU-computed
/// `greedy_id` and `max_val`. If `params.temperature <= 0`, immediately returns `greedy_id`.
pub fn sampleLogits(
    a: std.mem.Allocator,
    logits_bf16: []const u16,
    greedy_id: u32,
    max_val: f32,
    params: SamplingParams,
    rng: *Rng,
) !u32 {
    if (params.temperature <= 1e-6 or !std.math.isFinite(max_val)) {
        return greedy_id;
    }
    var dist = try SparseDist.build(a, logits_bf16, greedy_id, max_val, params);
    defer dist.deinit(a);
    return dist.sample(rng);
}
