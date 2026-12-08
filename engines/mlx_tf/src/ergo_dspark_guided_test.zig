//! Seeded T>0 exact-sequence tests that force accepted drafts on non-uniform target logits via a guided Markov head.
const std = @import("std");
const dspark = @import("ergo_dspark.zig");
const model_mod = @import("model.zig");
const samp_mod = @import("sampler.zig");
const synth = @import("ergo_dspark_test_synth.zig");
const collectTargetSampled = @import("ergo_dspark_sample_mode_test.zig").collectTargetSampled;

const Model = model_mod.Model;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

test "Ergo-dspark argmax and crn sampled decode match target-only across accepted rows, bonus, rejection, and EOS" {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContext(32);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft");

    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const target_dir = try std.fs.path.join(a, &.{ base_dir, "target" });
    defer a.free(target_dir);
    const draft_dir = try std.fs.path.join(a, &.{ base_dir, "draft" });
    defer a.free(draft_dir);

    try synth.writeSyntheticErgoTarget(a, target_dir);

    var m_ref = try Model.init(a, &ctx, target_dir, .{ .max_rows = 64, .max_context = 256 });
    defer m_ref.deinit();
    var m_spec = try Model.init(a, &ctx, target_dir, .{ .max_rows = 64, .max_context = 256, .capture_taps = true, .ergo_tap_layers = .{ 0, 1, 3, 5, 7 } });
    defer m_spec.deinit();
    const vocab: u32 = @intCast(m_ref.c.vocab_size);

    const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17, 19, 31, 64, 128, 3, 8, 15, 22, 33, 44, 55, 66, 77, 88, 91, 102 };
    var sp = samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .min_p = 0.0, .seed = 1337 };
    var ref: [24]u32 = undefined;

    // Each planted transition is keyed on its previous token, so the guided span needs distinct tokens.
    var found_distinct = false;
    for (0..32) |bump| {
        sp.seed = 1337 + bump;
        try collectTargetSampled(&m_ref, &prompt, sp, &ref);
        var seen = std.mem.zeroes([4096]bool);
        var distinct = true;
        for (ref[0..13]) |tok| {
            if (seen[tok]) distinct = false;
            seen[tok] = true;
        }
        if (distinct) {
            found_distinct = true;
            break;
        }
    }
    try std.testing.expect(found_distinct);

    // Round 1 drafts ref[1..9] (all accepted, bonus ref[9]); round 2 drafts ref[10..13] then a wrong token.
    var transitions: [12]synth.MarkovTransition = undefined;
    for (0..8) |i| transitions[i] = .{ .prev = ref[i], .next = ref[i + 1] };
    for (9..12) |i| transitions[i - 1] = .{ .prev = ref[i], .next = ref[i + 1] };
    transitions[11] = .{ .prev = ref[12], .next = (ref[13] + 1) % vocab };
    try synth.writeGuidedDsparkDraft(a, draft_dir, 64, &transitions);

    var drafter = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer drafter.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_spec, &drafter);
    defer dec.deinit();

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    const saved_eos = m_spec.c.eos_ids;
    const saved_eos_count = m_spec.c.eos_count;

    for ([_]dspark.DraftSampleMode{ .argmax, .crn }) |mode| {
        dec.draft_sample_mode = mode;

        // One round, every draft accepted, bonus token drawn from the last verify row.
        out.clearRetainingCapacity();
        const full = try dec.generate(&prompt, 10, false, sp, &out, a, null, null);
        try std.testing.expectEqualSlices(u32, ref[0..10], out.items);
        try std.testing.expectEqual(@as(usize, 1), full.spec_rounds);
        try std.testing.expectEqual(@as(usize, 8), full.drafts_proposed);
        try std.testing.expectEqual(@as(usize, 8), full.drafts_accepted);

        // Full accept, partial accept, rejection at the planted wrong draft, then unguided recovery.
        out.clearRetainingCapacity();
        const all = try dec.generate(&prompt, ref.len, false, sp, &out, a, null, null);
        try std.testing.expectEqualSlices(u32, &ref, out.items);
        try std.testing.expect(all.drafts_accepted >= 11);
        try std.testing.expect(all.drafts_accepted < all.drafts_proposed);

        // A capped block still accepts drafts and draws its bonus from row draft_max_gamma.
        dec.draft_max_gamma = 4;
        out.clearRetainingCapacity();
        const capped = try dec.generate(&prompt, ref.len, false, sp, &out, a, null, null);
        try std.testing.expectEqualSlices(u32, &ref, out.items);
        try std.testing.expect(capped.drafts_accepted >= 8);
        dec.draft_max_gamma = dspark.max_block_size;

        // EOS drawn mid-block (index 4) and as the bonus token (index 9) stops at the target-only prefix.
        for ([_]usize{ 4, 9 }) |eos_idx| {
            m_spec.c.eos_ids[0] = ref[eos_idx];
            m_spec.c.eos_count = 1;
            out.clearRetainingCapacity();
            const stopped = try dec.generate(&prompt, ref.len, true, sp, &out, a, null, null);
            try std.testing.expectEqual(eos_idx, stopped.tokens_generated);
            try std.testing.expectEqualSlices(u32, ref[0..eos_idx], out.items);
            try std.testing.expect(stopped.drafts_accepted > 0);
        }
        m_spec.c.eos_ids = saved_eos;
        m_spec.c.eos_count = saved_eos_count;
    }
}
