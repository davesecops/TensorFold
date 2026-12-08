//! QA regressions for stop acceptance, uniform Q=P CRN coupling, Metal init errors, and dspark-check qualification.
const std = @import("std");
const dspark = @import("ergo_dspark.zig");
const verify = @import("ergo_dspark_verify.zig");
const model_mod = @import("model.zig");
const mtl = @import("metal4.zig");
const samp_mod = @import("sampler.zig");
const srv_mod = @import("server.zig");
const tok_mod = @import("tokenizer.zig");
const synth = @import("ergo_dspark_test_synth.zig");
const sample_test = @import("ergo_dspark_sample_mode_test.zig");
const http_test = @import("ergo_dspark_sample_mode_http_test.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const ServerEngine = srv_mod.ServerEngine;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

const ParsedComp = struct {
    meta: http_test.HttpSpecMeta,
    text: []u8,
    completion_tokens: usize,

    fn deinit(self: ParsedComp, a: std.mem.Allocator) void {
        a.free(self.text);
    }
};

fn parseCompletionResponse(a: std.mem.Allocator, resp: []const u8, is_stream: bool) !ParsedComp {
    const meta = try http_test.parseHttpSpecMeta(a, resp, is_stream);
    const body_off = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    const body = resp[body_off + 4 ..];

    var text_buf: std.ArrayList(u8) = .empty;
    errdefer text_buf.deinit(a);
    var comp_toks: usize = 0;

    if (is_stream) {
        var it = std.mem.splitSequence(u8, body, "\n");
        while (it.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \r\t");
            if (!std.mem.startsWith(u8, line, "data:")) continue;
            const payload = std.mem.trim(u8, line[5..], " \t");
            if (std.mem.eql(u8, payload, "[DONE]")) continue;
            const parsed = try std.json.parseFromSlice(std.json.Value, a, payload, .{});
            defer parsed.deinit();
            const obj = parsed.value.object;
            if (obj.get("choices")) |ch| {
                const c0 = ch.array.items[0].object;
                if (c0.get("text")) |tv| try text_buf.appendSlice(a, tv.string);
            }
            if (obj.get("usage")) |uv| {
                if (uv == .object) {
                    if (uv.object.get("completion_tokens")) |ct| comp_toks = @intCast(ct.integer);
                }
            }
        }
    } else {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const c0 = obj.get("choices").?.array.items[0].object;
        try text_buf.appendSlice(a, c0.get("text").?.string);
        comp_toks = @intCast(obj.get("usage").?.object.get("completion_tokens").?.integer);
    }

    return .{ .meta = meta, .text = try text_buf.toOwnedSlice(a), .completion_tokens = comp_toks };
}

fn failNoMetalDevice(_: usize) mtl.Error!mtl.Context {
    return error.NoMetalDevice;
}

fn failCommandQueue(_: usize) mtl.Error!mtl.Context {
    return error.CommandQueueCreationFailed;
}

test "verifyExactChain counts matching stops and budget hits while leaving mismatching stops and EOS unaccepted" {
    const FakeHooks = struct {
        draws: []const u32,
        eos_id: u32,
        stop_on_tok: ?u32 = null,
        emitted: [8]u32 = @splat(0),
        emitted_len: usize = 0,
        draw_calls: usize = 0,

        pub fn draw(h: *@This(), row: usize) !u32 {
            h.draw_calls += 1;
            return h.draws[row];
        }
        pub fn isEos(h: *@This(), tok: u32) bool {
            return tok == h.eos_id;
        }
        pub fn onEmit(h: *@This(), tok: u32) !bool {
            h.emitted[h.emitted_len] = tok;
            h.emitted_len += 1;
            return if (h.stop_on_tok) |st| tok == st else false;
        }
    };

    // 1. Matching proposal triggers stop hook: accepted_drafts must count it and skip the bonus draw.
    {
        var h = FakeHooks{ .draws = &.{ 400, 999 }, .eos_id = 511, .stop_on_tok = 400 };
        const vr = try verify.verifyExactChain(&.{400}, 5, &h);
        try std.testing.expect(vr.hit_stop);
        try std.testing.expectEqual(@as(usize, 1), vr.emitted);
        try std.testing.expectEqual(@as(usize, 1), vr.accepted_drafts);
        try std.testing.expectEqual(@as(usize, 1), h.draw_calls);
        try std.testing.expectEqualSlices(u32, &.{400}, h.emitted[0..h.emitted_len]);
    }

    // 2. Matching proposal exhausts rem_budget: accepted_drafts still counts it without bonus draw.
    {
        var h = FakeHooks{ .draws = &.{ 400, 401, 999 }, .eos_id = 511 };
        const vr = try verify.verifyExactChain(&.{ 400, 401 }, 2, &h);
        try std.testing.expect(vr.hit_stop);
        try std.testing.expectEqual(@as(usize, 2), vr.emitted);
        try std.testing.expectEqual(@as(usize, 2), vr.accepted_drafts);
        try std.testing.expectEqual(@as(usize, 2), h.draw_calls);
    }

    // 3. Mismatching proposal triggers stop hook: accepted_drafts must NOT count the mismatched token.
    {
        var h = FakeHooks{ .draws = &.{ 400, 999 }, .eos_id = 511, .stop_on_tok = 400 };
        const vr = try verify.verifyExactChain(&.{0}, 5, &h);
        try std.testing.expect(vr.hit_stop);
        try std.testing.expectEqual(@as(usize, 1), vr.emitted);
        try std.testing.expectEqual(@as(usize, 0), vr.accepted_drafts);
        try std.testing.expectEqual(@as(usize, 1), h.draw_calls);
    }

    // 4. EOS on a matching draft token is neither emitted nor counted as accepted.
    {
        var h = FakeHooks{ .draws = &.{ 400, 999 }, .eos_id = 400 };
        const vr = try verify.verifyExactChain(&.{400}, 5, &h);
        try std.testing.expect(vr.hit_stop);
        try std.testing.expectEqual(@as(usize, 0), vr.emitted);
        try std.testing.expectEqual(@as(usize, 0), vr.accepted_drafts);
        try std.testing.expectEqual(@as(usize, 0), h.emitted_len);
    }
}

test "dspark-check qualification rejects 0 proposals and diffs while accepting 0-acceptance exact runs" {
    try std.testing.expectEqual(verify.DsparkCheckStatus.unexercised, verify.qualifyDsparkCheck(true, 0));
    try std.testing.expectEqualStrings("UNEXERCISED (0 proposals)", verify.qualifyDsparkCheck(true, 0).label());
    try std.testing.expectEqual(verify.DsparkCheckStatus.diff, verify.qualifyDsparkCheck(false, 0));
    try std.testing.expectEqual(verify.DsparkCheckStatus.diff, verify.qualifyDsparkCheck(false, 12));
    try std.testing.expectEqualStrings("DIFF", verify.qualifyDsparkCheck(false, 12).label());
    try std.testing.expectEqual(verify.DsparkCheckStatus.pass, verify.qualifyDsparkCheck(true, 1));
    try std.testing.expectEqualStrings("100% BIT-EXACT", verify.qualifyDsparkCheck(true, 1).label());
}

test "GPU parity tests map NoMetalDevice to SkipZigTest and propagate other Metal init errors" {
    try std.testing.expectError(error.SkipZigTest, sample_test.runGpu3ArmParity(failNoMetalDevice));
    try std.testing.expectError(error.CommandQueueCreationFailed, sample_test.runGpu3ArmParity(failCommandQueue));
    try std.testing.expectError(error.SkipZigTest, http_test.runHttpSse3ArmParity(failNoMetalDevice));
    try std.testing.expectError(error.CommandQueueCreationFailed, http_test.runHttpSse3ArmParity(failCommandQueue));
    try std.testing.expectEqual(error.SkipZigTest, synth.mapMetalInitError(error.NoMetalDevice));
    try std.testing.expectEqual(error.CommandQueueCreationFailed, synth.mapMetalInitError(error.CommandQueueCreationFailed));
    try std.testing.expectEqual(error.NoMetal4Support, synth.mapMetalInitError(error.NoMetal4Support));
}

test "Metal GPU uniform Q=P production decoder exercises CRN coupling vs argmax" {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContext(64);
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

    try synth.writeUniformErgoTarget(a, target_dir);
    try synth.writeUniformDsparkDraft(a, draft_dir, 64);

    var m_ref = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 256, .capture_taps = false });
    defer m_ref.deinit();
    var m_dr = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 256, .capture_taps = true });
    defer m_dr.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_dr, &dr);
    defer dec.deinit();

    const prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17 };
    const sp = samp_mod.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0, .seed = 42 };

    var ref_ids: [128]u32 = undefined;
    try sample_test.collectTargetSampled(&m_ref, &prompt, sp, &ref_ids);

    // gamma=1: 128 tokens = 1 anchor + 63 rounds*(1 draft + 1 bonus) + 1 final single step -> 63/63 CRN accepts.
    dec.draft_max_gamma = 1;
    dec.draft_conf_thresh = 0.0;

    dec.draft_sample_mode = .crn;
    var crn_g1: std.ArrayList(u32) = .empty;
    defer crn_g1.deinit(a);
    const st_crn_g1 = try dec.generate(&prompt, ref_ids.len, false, sp, &crn_g1, a, null, null);
    try std.testing.expectEqualSlices(u32, &ref_ids, crn_g1.items);
    try std.testing.expectEqual(@as(usize, 63), st_crn_g1.drafts_proposed);
    try std.testing.expectEqual(@as(usize, 63), st_crn_g1.drafts_accepted);
    try std.testing.expectEqual(@as(usize, 64), st_crn_g1.rounds);

    dec.draft_sample_mode = .argmax;
    var arg_g1: std.ArrayList(u32) = .empty;
    defer arg_g1.deinit(a);
    const st_arg_g1 = try dec.generate(&prompt, ref_ids.len, false, sp, &arg_g1, a, null, null);
    try std.testing.expectEqualSlices(u32, &ref_ids, arg_g1.items);
    try std.testing.expect(st_arg_g1.drafts_proposed >= 100);
    try std.testing.expect(st_arg_g1.drafts_accepted <= 2);

    // Multi-token chain (gamma=4): exact Q=P CRN coupling accepts 100% of every proposed draft token.
    dec.draft_max_gamma = 4;
    dec.draft_sample_mode = .crn;
    var crn_g4: std.ArrayList(u32) = .empty;
    defer crn_g4.deinit(a);
    const st_crn_g4 = try dec.generate(&prompt, ref_ids.len, false, sp, &crn_g4, a, null, null);
    try std.testing.expectEqualSlices(u32, &ref_ids, crn_g4.items);
    try std.testing.expect(st_crn_g4.drafts_proposed >= 96);
    try std.testing.expectEqual(st_crn_g4.drafts_proposed, st_crn_g4.drafts_accepted);
}

test "HTTP SSE & JSON stop acceptance, EOS handling, and prefix-cache continuation parity" {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContext(64);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.Options.debug_io, "target_u");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft_u");
    try tmp.dir.createDirPath(std.Options.debug_io, "target_nz");
    try tmp.dir.createDirPath(std.Options.debug_io, "draft_nz");
    const base_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(base_dir);
    const tgt_u = try std.fs.path.join(a, &.{ base_dir, "target_u" });
    defer a.free(tgt_u);
    const dr_u = try std.fs.path.join(a, &.{ base_dir, "draft_u" });
    defer a.free(dr_u);
    const tgt_nz = try std.fs.path.join(a, &.{ base_dir, "target_nz" });
    defer a.free(tgt_nz);
    const dr_nz = try std.fs.path.join(a, &.{ base_dir, "draft_nz" });
    defer a.free(dr_nz);

    try synth.writeUniformErgoTarget(a, tgt_u);
    try synth.writeAsciiTokenizer(a, tgt_u, 512);
    try synth.writeUniformDsparkDraft(a, dr_u, 64);

    var m_ref = try Model.init(a, &ctx, tgt_u, .{ .max_rows = 32, .max_context = 256, .capture_taps = false });
    defer m_ref.deinit();
    var m_dr = try Model.init(a, &ctx, tgt_u, .{ .max_rows = 32, .max_context = 256, .capture_taps = true });
    defer m_dr.deinit();
    var tok = try Tokenizer.load(a, tgt_u);
    defer tok.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, dr_u, 256);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_dr, &dr);
    defer dec.deinit();
    dec.draft_max_gamma = 1;
    dec.draft_sample_mode = .crn;

    var srv_ref = try ServerEngine.initWithCache(a, &ctx, &m_ref, &tok, "ergo", null, null, null, null, 1, 0);
    defer srv_ref.deinit();
    var srv_dr = try ServerEngine.initWithCache(a, &ctx, &m_dr, &tok, "ergo", null, &dec, null, null, 1, 0);
    defer srv_dr.deinit();
    var srv_cached = try ServerEngine.init(a, &ctx, &m_dr, &tok, "ergo", null, &dec, null, null, 1);
    defer srv_cached.deinit();

    // Verify baseline without stop generates t173t400... with 2/2 CRN accepts.
    const base_req = "{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"draft\":true,\"draft_sample_mode\":\"crn\"}";
    const base_resp = try http_test.postJson(a, &srv_dr, "/v1/completions", base_req);
    defer a.free(base_resp);
    const base_p = try parseCompletionResponse(a, base_resp, false);
    defer base_p.deinit(a);
    try std.testing.expect(std.mem.startsWith(u8, base_p.text, "t173t400"));
    try std.testing.expectEqual(@as(usize, 2), base_p.meta.drafts_proposed);
    try std.testing.expectEqual(@as(usize, 2), base_p.meta.drafts_accepted);

    // 1. Matching stop ("t400") in JSON and SSE: CRN accepts 1/1, argmax mismatches 0/1, stripped text & SHA match.
    for ([_]bool{ false, true }) |is_stream| {
        const s_tail = if (is_stream) ",\"stream\":true,\"stream_options\":{\"include_usage\":true}" else "";
        const req_ref = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"stop\":\"t400\"{s},\"draft\":false}}", .{s_tail});
        defer a.free(req_ref);
        const req_arg = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"stop\":\"t400\"{s},\"draft\":true,\"draft_sample_mode\":\"argmax\"}}", .{s_tail});
        defer a.free(req_arg);
        const req_crn = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"stop\":\"t400\"{s},\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{s_tail});
        defer a.free(req_crn);

        const r_ref = try http_test.postJson(a, &srv_ref, "/v1/completions", req_ref);
        defer a.free(r_ref);
        const p_ref = try parseCompletionResponse(a, r_ref, is_stream);
        defer p_ref.deinit(a);

        const r_arg = try http_test.postJson(a, &srv_dr, "/v1/completions", req_arg);
        defer a.free(r_arg);
        const p_arg = try parseCompletionResponse(a, r_arg, is_stream);
        defer p_arg.deinit(a);

        const r_crn = try http_test.postJson(a, &srv_dr, "/v1/completions", req_crn);
        defer a.free(r_crn);
        const p_crn = try parseCompletionResponse(a, r_crn, is_stream);
        defer p_crn.deinit(a);

        try std.testing.expectEqualStrings("t173", p_ref.text);
        try std.testing.expectEqualStrings("t173", p_arg.text);
        try std.testing.expectEqualStrings("t173", p_crn.text);
        try std.testing.expectEqualStrings("stop", p_ref.meta.finishReason());
        try std.testing.expectEqualStrings("stop", p_arg.meta.finishReason());
        try std.testing.expectEqualStrings("stop", p_crn.meta.finishReason());
        try std.testing.expectEqual(@as(usize, 2), p_ref.completion_tokens);
        try std.testing.expectEqual(@as(usize, 2), p_arg.completion_tokens);
        try std.testing.expectEqual(@as(usize, 2), p_crn.completion_tokens);
        try std.testing.expectEqualStrings(&p_ref.meta.token_sha256, &p_arg.meta.token_sha256);
        try std.testing.expectEqualStrings(&p_ref.meta.token_sha256, &p_crn.meta.token_sha256);
        try std.testing.expectEqual(@as(usize, 1), p_crn.meta.rounds);
        try std.testing.expectEqual(@as(usize, 1), p_crn.meta.drafts_proposed);
        try std.testing.expectEqual(@as(usize, 1), p_crn.meta.drafts_accepted);
        try std.testing.expectEqual(@as(usize, 1), p_arg.meta.rounds);
        try std.testing.expectEqual(@as(usize, 1), p_arg.meta.drafts_proposed);
        try std.testing.expectEqual(@as(usize, 0), p_arg.meta.drafts_accepted);
    }

    // 2. Cached continuation after matching stop (4 committed tokens) vs mismatching stop (3 committed tokens).
    {
        srv_cached.prefix_cache.?.invalidate();
        const stop_crn = "{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"stop\":\"t400\",\"draft\":true,\"draft_sample_mode\":\"crn\"}";
        const r1 = try http_test.postJson(a, &srv_cached, "/v1/completions", stop_crn);
        defer a.free(r1);
        const p1 = try parseCompletionResponse(a, r1, false);
        defer p1.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), p1.meta.drafts_accepted);
        try std.testing.expectEqualSlices(u32, &.{ 5, 11, 173, 400 }, srv_cached.prefix_cache.?.live_tokens.items);
        try std.testing.expectEqual(@as(u32, 4), m_dr.pos);
        try std.testing.expectEqual(@as(u32, 4), dr.ctx_len);

        // Exact-length T=0 continuation exercises last_committed_next_tok = picks[1] directly; T=1 exercises KV reuse.
        for ([_][]const u8{
            "{\"prompt\":[5,11,173,400],\"max_tokens\":4,\"temperature\":0.0,\"draft\":true,\"draft_sample_mode\":\"crn\"}",
            "{\"prompt\":[5,11,173,400,7],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":99,\"draft\":true,\"draft_sample_mode\":\"crn\"}",
        }) |cont_req| {
            srv_cached.prefix_cache.?.invalidate();
            const rs = try http_test.postJson(a, &srv_cached, "/v1/completions", stop_crn);
            defer a.free(rs);
            const ps = try parseCompletionResponse(a, rs, false);
            defer ps.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), ps.meta.drafts_accepted);
            try std.testing.expectEqualSlices(u32, &.{ 5, 11, 173, 400 }, srv_cached.prefix_cache.?.live_tokens.items);

            const rc = try http_test.postJson(a, &srv_cached, "/v1/completions", cont_req);
            defer a.free(rc);
            const pc_m = try http_test.parseHttpSpecMeta(a, rc, false);
            const rf = try http_test.postJson(a, &srv_ref, "/v1/completions", cont_req);
            defer a.free(rf);
            const pf_m = try http_test.parseHttpSpecMeta(a, rf, false);
            try std.testing.expectEqual(@as(usize, 4), pc_m.cached_tokens);
            try std.testing.expectEqualStrings(&pf_m.token_sha256, &pc_m.token_sha256);
        }

        // Mismatching stop (argmax): commits only [5, 11, 173], not the mismatched token 400.
        srv_cached.prefix_cache.?.invalidate();
        const stop_arg = "{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42,\"stop\":\"t400\",\"draft\":true,\"draft_sample_mode\":\"argmax\"}";
        const ra = try http_test.postJson(a, &srv_cached, "/v1/completions", stop_arg);
        defer a.free(ra);
        const pa = try parseCompletionResponse(a, ra, false);
        defer pa.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), pa.meta.drafts_accepted);
        try std.testing.expectEqualSlices(u32, &.{ 5, 11, 173 }, srv_cached.prefix_cache.?.live_tokens.items);
        try std.testing.expectEqual(@as(u32, 3), m_dr.pos);
        try std.testing.expectEqual(@as(u32, 3), dr.ctx_len);

        const cont_m = "{\"prompt\":[5,11,173,7],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":99,\"draft\":true,\"draft_sample_mode\":\"crn\"}";
        const rcm = try http_test.postJson(a, &srv_cached, "/v1/completions", cont_m);
        defer a.free(rcm);
        const pcm = try http_test.parseHttpSpecMeta(a, rcm, false);
        const rfm = try http_test.postJson(a, &srv_ref, "/v1/completions", cont_m);
        defer a.free(rfm);
        const pfm = try http_test.parseHttpSpecMeta(a, rfm, false);
        try std.testing.expectEqual(@as(usize, 3), pcm.cached_tokens);
        try std.testing.expectEqualStrings(&pfm.token_sha256, &pcm.token_sha256);
    }

    // 3. EOS on a matching CRN proposal (eos_id = 400): neither emitted, nor accepted, nor committed.
    {
        const orig_ref_eos = m_ref.c.eos_ids[0];
        const orig_dr_eos = m_dr.c.eos_ids[0];
        defer {
            m_ref.c.eos_ids[0] = orig_ref_eos;
            m_dr.c.eos_ids[0] = orig_dr_eos;
        }
        m_ref.c.eos_ids[0] = 400;
        m_dr.c.eos_ids[0] = 400;

        for ([_]bool{ false, true }) |is_stream| {
            const s_tail = if (is_stream) ",\"stream\":true,\"stream_options\":{\"include_usage\":true}" else "";
            const req_ref = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42{s},\"draft\":false}}", .{s_tail});
            defer a.free(req_ref);
            const req_crn = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":42{s},\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{s_tail});
            defer a.free(req_crn);

            const r_ref = try http_test.postJson(a, &srv_ref, "/v1/completions", req_ref);
            defer a.free(r_ref);
            const p_ref = try parseCompletionResponse(a, r_ref, is_stream);
            defer p_ref.deinit(a);

            const r_crn = try http_test.postJson(a, &srv_dr, "/v1/completions", req_crn);
            defer a.free(r_crn);
            const p_crn = try parseCompletionResponse(a, r_crn, is_stream);
            defer p_crn.deinit(a);

            try std.testing.expectEqualStrings("t173", p_ref.text);
            try std.testing.expectEqualStrings("t173", p_crn.text);
            try std.testing.expectEqualStrings("stop", p_crn.meta.finishReason());
            try std.testing.expectEqual(@as(usize, 1), p_ref.completion_tokens);
            try std.testing.expectEqual(@as(usize, 1), p_crn.completion_tokens);
            try std.testing.expectEqualStrings(&p_ref.meta.token_sha256, &p_crn.meta.token_sha256);
            try std.testing.expectEqual(@as(usize, 1), p_crn.meta.rounds);
            try std.testing.expectEqual(@as(usize, 1), p_crn.meta.drafts_proposed);
            try std.testing.expectEqual(@as(usize, 0), p_crn.meta.drafts_accepted);
        }

        srv_cached.prefix_cache.?.invalidate();
        const r_ec = try http_test.postJson(a, &srv_cached, "/v1/completions", base_req);
        defer a.free(r_ec);
        try std.testing.expectEqualSlices(u32, &.{ 5, 11, 173 }, srv_cached.prefix_cache.?.live_tokens.items);
        try std.testing.expectEqual(@as(u32, 3), m_dr.pos);
        try std.testing.expectEqual(@as(u32, 3), dr.ctx_len);

        const cont_e = "{\"prompt\":[5,11,173,7],\"max_tokens\":6,\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"min_p\":0,\"seed\":99,\"draft\":true,\"draft_sample_mode\":\"crn\"}";
        const rce = try http_test.postJson(a, &srv_cached, "/v1/completions", cont_e);
        defer a.free(rce);
        const pce = try http_test.parseHttpSpecMeta(a, rce, false);
        const rfe = try http_test.postJson(a, &srv_ref, "/v1/completions", cont_e);
        defer a.free(rfe);
        const pfe = try http_test.parseHttpSpecMeta(a, rfe, false);
        try std.testing.expectEqual(@as(usize, 3), pce.cached_tokens);
        try std.testing.expectEqualStrings(&pfe.token_sha256, &pce.token_sha256);
    }

    // 4. Non-uniform fixture: cached continuation after a real matching draft stop depends on live KV contents.
    {
        try synth.writeSyntheticErgoTarget(a, tgt_nz);
        try synth.writeAsciiTokenizer(a, tgt_nz, 512);
        try synth.writeSyntheticDsparkDraft(a, dr_nz, 64);

        var m_nz_ref = try Model.init(a, &ctx, tgt_nz, .{ .max_rows = 32, .max_context = 256, .capture_taps = false });
        defer m_nz_ref.deinit();
        var m_nz_dr = try Model.init(a, &ctx, tgt_nz, .{ .max_rows = 32, .max_context = 256, .capture_taps = true });
        defer m_nz_dr.deinit();
        var dr_nz_m = try ErgoDsparkDrafter.init(a, &ctx, dr_nz, 256);
        defer dr_nz_m.deinit();
        var dec_nz = try ErgoDsparkDecoder.init(a, &m_nz_dr, &dr_nz_m);
        defer dec_nz.deinit();
        dec_nz.draft_sample_mode = .crn;
        dec_nz.draft_max_gamma = 8;

        var srv_nz_ref = try ServerEngine.initWithCache(a, &ctx, &m_nz_ref, &tok, "ergo-nz", null, null, null, null, 1, 0);
        defer srv_nz_ref.deinit();
        var srv_nz_c = try ServerEngine.init(a, &ctx, &m_nz_dr, &tok, "ergo-nz", null, &dec_nz, null, null, 1);
        defer srv_nz_c.deinit();

        const nz_prompt = [_]u32{ 5, 11, 23, 7, 42, 99, 13, 17 };
        const StopAt = struct {
            seen: usize = 0,
            limit: usize,
            fn onTok(raw: ?*anyopaque, _: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                s.seen += 1;
            }
            fn stopped(raw: ?*anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                return s.seen >= s.limit;
            }
        };

        // Locate a seed and exact emitted count m < 12 where token m-1 is a genuine accepted CRN draft proposal.
        var matched_seed: ?u64 = null;
        var matched_m: usize = 0;
        var matched_acc: usize = 0;
        var matched_ids: std.ArrayList(u32) = .empty;
        defer matched_ids.deinit(a);

        var s_try: u64 = 1;
        while (s_try <= 64 and matched_seed == null) : (s_try += 1) {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(a);
            const sp_try = samp_mod.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .seed = s_try };
            const st = try dec_nz.generate(&nz_prompt, 12, false, sp_try, &ids, a, null, null);
            if (st.drafts_accepted == 0 or ids.items.len < 4) continue;

            var prev_acc: usize = 0;
            for (2..ids.items.len) |m| {
                var probe_ids: std.ArrayList(u32) = .empty;
                defer probe_ids.deinit(a);
                var st_at = StopAt{ .limit = m };
                const st_m = try dec_nz.generateWithStop(&nz_prompt, 12, false, sp_try, &probe_ids, a, StopAt.onTok, StopAt.stopped, &st_at);
                if (st_m.drafts_accepted > prev_acc and probe_ids.items.len == m and m < 12) {
                    matched_seed = s_try;
                    matched_m = m;
                    matched_acc = st_m.drafts_accepted;
                    try matched_ids.appendSlice(a, probe_ids.items);
                    break;
                }
                prev_acc = st_m.drafts_accepted;
            }
        }
        try std.testing.expect(matched_seed != null);
        try std.testing.expect(matched_m >= 2 and matched_m < 12);
        try std.testing.expect(matched_acc >= 1);

        // Build a unique stop suffix ending exactly on matched_ids[matched_m - 1] (no earlier occurrence).
        var full_prefix: std.ArrayList(u8) = .empty;
        defer full_prefix.deinit(a);
        for (matched_ids.items) |tid| try full_prefix.appendSlice(a, tok.decodeToken(tid));
        var suffix_start = matched_m - 1;
        var stop_str: []const u8 = "";
        while (true) {
            var cand: std.ArrayList(u8) = .empty;
            defer cand.deinit(a);
            for (matched_ids.items[suffix_start..matched_m]) |tid| try cand.appendSlice(a, tok.decodeToken(tid));
            if (std.mem.indexOf(u8, full_prefix.items, cand.items) == full_prefix.items.len - cand.items.len) {
                stop_str = full_prefix.items[full_prefix.items.len - cand.items.len ..];
                break;
            }
            if (suffix_start == 0) break;
            suffix_start -= 1;
        }
        try std.testing.expect(stop_str.len > 0);

        var stop_esc: std.ArrayList(u8) = .empty;
        defer stop_esc.deinit(a);
        try srv_mod.appendJsonEscaped(a, &stop_esc, stop_str);
        const nz_stop_req = try std.fmt.allocPrint(
            a,
            "{{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":1.0,\"top_p\":1.0,\"seed\":{d},\"stop\":\"{s}\",\"draft\":true,\"draft_sample_mode\":\"crn\"}}",
            .{ matched_seed.?, stop_esc.items },
        );
        defer a.free(nz_stop_req);

        // Verify both exact-length T=0 (checks picks[vr.accepted_drafts]) and extended T=0.8 continuations.
        for ([_]bool{ true, false }) |exact_t0| {
            srv_nz_c.prefix_cache.?.invalidate();
            const r_nz_s = try http_test.postJson(a, &srv_nz_c, "/v1/completions", nz_stop_req);
            defer a.free(r_nz_s);
            const p_nz_s = try parseCompletionResponse(a, r_nz_s, false);
            defer p_nz_s.deinit(a);
            try std.testing.expectEqualStrings("stop", p_nz_s.meta.finishReason());
            try std.testing.expectEqual(matched_m, p_nz_s.completion_tokens);
            try std.testing.expectEqual(matched_acc, p_nz_s.meta.drafts_accepted);

            const pc_nz = &srv_nz_c.prefix_cache.?;
            const comm_len = pc_nz.live_tokens.items.len;
            try std.testing.expectEqual(nz_prompt.len + matched_m, comm_len);
            try std.testing.expectEqual(@as(u32, @intCast(comm_len)), m_nz_dr.pos);
            try std.testing.expectEqual(@as(u32, @intCast(comm_len)), dr_nz_m.ctx_len);

            var cont_buf: std.ArrayList(u8) = .empty;
            defer cont_buf.deinit(a);
            try cont_buf.appendSlice(a, "{\"prompt\":[");
            for (pc_nz.live_tokens.items, 0..) |tid, k| {
                if (k > 0) try cont_buf.append(a, ',');
                const ts = try std.fmt.allocPrint(a, "{d}", .{tid});
                defer a.free(ts);
                try cont_buf.appendSlice(a, ts);
            }
            const nz_cont_c = if (exact_t0)
                try std.fmt.allocPrint(a, "{s}],\"max_tokens\":6,\"temperature\":0.0,\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{cont_buf.items})
            else
                try std.fmt.allocPrint(a, "{s},205],\"max_tokens\":8,\"temperature\":0.8,\"top_p\":0.95,\"seed\":42,\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{cont_buf.items});
            defer a.free(nz_cont_c);
            const nz_cont_f = if (exact_t0)
                try std.fmt.allocPrint(a, "{s}],\"max_tokens\":6,\"temperature\":0.0,\"draft\":false}}", .{cont_buf.items})
            else
                try std.fmt.allocPrint(a, "{s},205],\"max_tokens\":8,\"temperature\":0.8,\"top_p\":0.95,\"seed\":42,\"draft\":false}}", .{cont_buf.items});
            defer a.free(nz_cont_f);

            const r_nz_cc = try http_test.postJson(a, &srv_nz_c, "/v1/completions", nz_cont_c);
            defer a.free(r_nz_cc);
            const m_nz_cc = try http_test.parseHttpSpecMeta(a, r_nz_cc, false);
            const r_nz_cf = try http_test.postJson(a, &srv_nz_ref, "/v1/completions", nz_cont_f);
            defer a.free(r_nz_cf);
            const m_nz_cf = try http_test.parseHttpSpecMeta(a, r_nz_cf, false);
            try std.testing.expectEqual(comm_len, m_nz_cc.cached_tokens);
            try std.testing.expectEqualStrings(&m_nz_cf.token_sha256, &m_nz_cc.token_sha256);
        }
    }
}
