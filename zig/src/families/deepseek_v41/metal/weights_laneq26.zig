//! LQ26 v2. W13 and W2 are dense 336-byte slabs, followed by per-matrix sparse corrections.
const std = @import("std");
const pack = @import("weights_laneq3.zig");
const Header = pack.PackHeader;
const Config = @import("dsv41").config.Config;

pub fn validateHeader(h: *const Header, size: u64, layer: u32, c: *const Config) !pack.ExpectedLayout {
    if (h.version != 2) return error.UnsupportedLaneQVersion;
    if (h.layer_idx != layer) return error.LaneQLayerMismatch;
    if (h.experts != c.expertsOf(layer).count or h.hidden != c.hidden or h.expert_width != c.expert_width)
        return error.InvalidLaneQGeometry;
    // Bound E, H and W before any products. No sign mask or K rotation in v2.
    var layout = try pack.expectedLayout(h.experts, h.hidden, h.expert_width);
    if (h.use_k_h128 != 0 or h.sign_seed != 0) return error.InvalidLaneQMode;
    if (h.reserved0 != 0 or !std.mem.allEqual(u32, &h.w13_sign_bits, 0) or
        !std.mem.allEqual(u32, &h.w2_sign_bits, 0) or !std.mem.allEqual(u32, &h.pad_tail, 0))
        return error.InvalidLaneQHeader;
    const weights = @as(u64, h.hidden) * h.expert_width;
    const mat = weights / 1024 * 336;
    const w2 = pack.header_pad_off + 2 * mat * h.experts;
    const tail = w2 + mat * h.experts;
    if (h.w13_packed_off != pack.header_pad_off or h.w13_scales_off != w2 or
        h.w2_packed_off != w2 or h.w2_scales_off != tail) return error.InvalidLaneQAlignment;
    const minimum = @as(u64, h.experts) * (2 * (h.expert_width / 8 + 1) + h.hidden / 8 + 1) * 4;
    if (h.w13_packed_size != w2 - pack.header_pad_off or h.w2_packed_size != tail - w2 or
        h.w13_scales_size != 0 or h.w2_scales_size % 4 != 0 or h.w2_scales_size < minimum or
        h.w2_scales_size > minimum + weights * 12 * h.experts) return error.InvalidLaneQSectionSize;
    if (h.total_file_bytes != size or size != tail + h.w2_scales_size) return error.InvalidLaneQFileSize;
    layout.w13_mat_bytes = mat;
    layout.w2_mat_bytes = mat;
    layout.w13_packed_size = h.w13_packed_size;
    layout.w2_packed_size = h.w2_packed_size;
    layout.w13_scales_size = 0;
    layout.w2_scales_size = h.w2_scales_size;
    layout.w13_sc_stride = 0;
    layout.w2_sc_stride = 0;
    return layout;
}

// Use v1's four address slots in the order read by the LQ26 Metal descriptor.
fn descriptor(qw: u64, tails: u64, tags: u64, csr: u64) pack.MatrixDesc {
    return .{ .q_lo = qw, .q_hi_sgn = tails, .row_scale = tags, .pad0 = csr };
}

/// Each CSR offset array is followed immediately by its entries.
pub fn validateTables(h: *const Header, lay: pack.ExpectedLayout, payload: []const u8, addr: u64, out: ?[]pack.ExpertDesc) !void {
    if (payload.len != h.total_file_bytes - pack.header_pad_off) return error.InvalidLaneQFileSize;
    if (out) |dst| if (dst.len != h.experts) return error.InvalidLaneQGeometry;
    _ = std.math.add(u64, addr, payload.len) catch return error.InvalidLaneQSectionSize;
    var cursor: usize = @intCast(h.w2_scales_off - pack.header_pad_off);
    const mat = lay.w13_mat_bytes;
    const slabs = mat / 336;
    for (0..h.experts) |e| {
        var desc: pack.ExpertDesc = undefined;
        for ([_]*pack.MatrixDesc{ &desc.w1, &desc.w3, &desc.w2 }, 0..) |dst, m| {
            const k = if (m == 2) h.expert_width else h.hidden;
            const strips = (if (m == 2) h.hidden else h.expert_width) / 8;
            const dense = addr + (if (m == 2) 2 * @as(u64, h.experts) + e else 2 * e + m) * mat;
            dst.* = descriptor(dense, dense + slabs * 256, dense + slabs * 320, addr + cursor);
            const remaining = std.mem.bytesAsSlice(u32, payload[cursor..]);
            if (remaining.len < strips + 1 or remaining[0] != 0) return error.InvalidLaneQResidual;
            const entries = remaining[strips + 1 ..];
            var start: u32 = 0;
            for (remaining[1 .. strips + 1]) |end| {
                if (end < start or end > entries.len or end - start > k * 8) return error.InvalidLaneQResidual;
                var prev: u32 = 0;
                for (entries[start..end], 0..) |word, i| {
                    const key = word & 0xffff;
                    if (key & 8191 >= k or word & 0x7c000000 == 0x7c000000 or
                        (i != 0 and key <= prev)) return error.InvalidLaneQResidual;
                    prev = key;
                }
                start = end;
            }
            cursor += (strips + 1 + start) * 4;
        }
        if (out) |dst| dst[e] = desc;
    }
    if (cursor != payload.len) return error.InvalidLaneQResidual;
}
