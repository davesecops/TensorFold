//! HTTP SSE, per-phase timing breakdown, and draft_sample_mode validation tests for Ergo-dspark.
const std = @import("std");
const dspark = @import("ergo_dspark.zig");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const srv_mod = @import("server.zig");
const tok_mod = @import("tokenizer.zig");
const synth = @import("ergo_dspark_test_synth.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const ServerEngine = srv_mod.ServerEngine;
const ErgoDsparkDrafter = dspark.ErgoDsparkDrafter;
const ErgoDsparkDecoder = dspark.ErgoDsparkDecoder;

extern "c" fn socketpair(domain: c_int, sock_type: c_int, protocol: c_int, sv: *[2]c_int) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;

pub fn sendHttp(a: std.mem.Allocator, srv: *ServerEngine, raw_req: []const u8) ![]u8 {
    var fds: [2]c_int = undefined;
    if (socketpair(1, 1, 0, &fds) != 0) return error.SocketFailed;
    defer _ = close(fds[0]);
    _ = write(fds[0], raw_req.ptr, raw_req.len);
    {
        defer _ = close(fds[1]);
        try srv.handleClient(fds[1]);
    }
    var resp: std.ArrayList(u8) = .empty;
    errdefer resp.deinit(a);
    var tmp: [4096]u8 = undefined;
    while (true) {
        const n = read(fds[0], &tmp, tmp.len);
        if (n <= 0) break;
        try resp.appendSlice(a, tmp[0..@intCast(n)]);
    }
    return resp.toOwnedSlice(a);
}

pub fn postJson(a: std.mem.Allocator, srv: *ServerEngine, path: []const u8, body: []const u8) ![]u8 {
    const req = try std.fmt.allocPrint(
        a,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ path, body.len, body },
    );
    defer a.free(req);
    return sendHttp(a, srv, req);
}

pub const HttpSpecMeta = struct {
    drafts: bool,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    drafts_proposed: usize,
    drafts_accepted: usize,
    cached_tokens: usize = 0,
    tokens_per_round: f64,
    draft_ms: f64,
    verify_ms: f64,
    ingest_ms: f64,
    mode_buf: [16]u8 = @splat(0),
    mode_len: usize = 0,
    finish_buf: [16]u8 = @splat(0),
    finish_len: usize = 0,
    token_sha256: [64]u8,

    pub fn mode(self: *const HttpSpecMeta) []const u8 {
        return self.mode_buf[0..self.mode_len];
    }

    pub fn finishReason(self: *const HttpSpecMeta) []const u8 {
        return self.finish_buf[0..self.finish_len];
    }
};

fn jsonF64(val: std.json.Value) !f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidFloatField,
    };
}

pub fn parseHttpSpecMeta(a: std.mem.Allocator, resp: []const u8, is_stream: bool) !HttpSpecMeta {
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
    const body_off = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    const body = resp[body_off + 4 ..];
    var last_json: []const u8 = body;
    if (is_stream) {
        var saw_done = false;
        var it = std.mem.splitSequence(u8, body, "\n");
        while (it.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \r\t");
            if (!std.mem.startsWith(u8, line, "data:")) continue;
            const payload = std.mem.trim(u8, line[5..], " \t");
            if (std.mem.eql(u8, payload, "[DONE]")) {
                saw_done = true;
            } else {
                last_json = payload;
            }
        }
        try std.testing.expect(saw_done);
    }

    const parsed = try std.json.parseFromSlice(std.json.Value, a, last_json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const tf = root.get("tensorfold").?.object;
    const sp = tf.get("speculative").?.object;
    const sha_s = tf.get("token_sha256").?.string;
    const mode_s = sp.get("draft_sample_mode").?.string;
    try std.testing.expectEqual(@as(usize, 64), sha_s.len);

    var cached_toks: usize = 0;
    if (root.get("usage")) |uv| {
        if (uv == .object) {
            if (uv.object.get("prompt_tokens_details")) |dv| {
                if (dv == .object) {
                    if (dv.object.get("cached_tokens")) |cv| {
                        if (cv == .integer and cv.integer >= 0) cached_toks = @intCast(cv.integer);
                    }
                }
            }
        }
    }
    var fin_s: []const u8 = "";
    if (root.get("choices")) |chv| {
        if (chv == .array and chv.array.items.len > 0 and chv.array.items[0] == .object) {
            if (chv.array.items[0].object.get("finish_reason")) |fv| {
                if (fv == .string) fin_s = fv.string;
            }
        }
    }

    var out = HttpSpecMeta{
        .drafts = tf.get("drafts").?.bool,
        .rounds = @intCast(sp.get("rounds").?.integer),
        .drafted = @intCast(sp.get("drafted").?.integer),
        .accepted = @intCast(sp.get("accepted").?.integer),
        .drafts_proposed = @intCast(sp.get("drafts_proposed").?.integer),
        .drafts_accepted = @intCast(sp.get("drafts_accepted").?.integer),
        .cached_tokens = cached_toks,
        .tokens_per_round = try jsonF64(sp.get("tokens_per_round").?),
        .draft_ms = try jsonF64(sp.get("draft_ms").?),
        .verify_ms = try jsonF64(sp.get("verify_ms").?),
        .ingest_ms = try jsonF64(sp.get("ingest_ms").?),
        .token_sha256 = undefined,
    };
    @memcpy(&out.token_sha256, sha_s);
    out.mode_len = @min(mode_s.len, out.mode_buf.len);
    @memcpy(out.mode_buf[0..out.mode_len], mode_s[0..out.mode_len]);
    out.finish_len = @min(fin_s.len, out.finish_buf.len);
    @memcpy(out.finish_buf[0..out.finish_len], fin_s[0..out.finish_len]);
    return out;
}

pub fn runHttpSse3ArmParity(init_fn: *const fn (usize) mtl.Error!mtl.Context) !void {
    const a = std.testing.allocator;
    var ctx = try synth.initTestContextWith(64, init_fn);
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
    try synth.writeAsciiTokenizer(a, target_dir, 512);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    var m_ref = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 256, .capture_taps = false });
    defer m_ref.deinit();
    var m_dr = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 256, .capture_taps = true });
    defer m_dr.deinit();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_dr, &dr);
    defer dec.deinit();

    var srv_ref = try ServerEngine.initWithCache(a, &ctx, &m_ref, &tok, "ergo", null, null, null, null, 1, 0);
    defer srv_ref.deinit();
    var srv_dr = try ServerEngine.initWithCache(a, &ctx, &m_dr, &tok, "ergo", null, &dec, null, null, 1, 0);
    defer srv_dr.deinit();

    // GET /health surfaces active draft_sample_mode.
    const h_ref = try sendHttp(a, &srv_ref, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(h_ref);
    try std.testing.expect(std.mem.indexOf(u8, h_ref, "\"draft_sample_mode\":\"none\"") != null);
    const h_dr = try sendHttp(a, &srv_dr, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(h_dr);
    try std.testing.expect(std.mem.indexOf(u8, h_dr, "\"draft_sample_mode\":\"argmax\"") != null);

    // prose_seeded (T=0.8, seed=424242) vs control seed (989898) over SSE /v1/chat/completions.
    const req_ref_a = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";
    const req_arg_a = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true,\"draft_sample_mode\":\"argmax\"}";
    const req_crn_a = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true,\"draft_sample_mode\":\"crn\"}";
    const req_def_a = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":false},\"draft\":true}";
    const req_ctrl_f = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":989898,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";
    const req_ctrl_c = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":989898,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true,\"draft_sample_mode\":\"crn\"}";

    const r_ref = try postJson(a, &srv_ref, "/v1/chat/completions", req_ref_a);
    defer a.free(r_ref);
    const m_ref_a = try parseHttpSpecMeta(a, r_ref, true);
    try std.testing.expect(!m_ref_a.drafts and m_ref_a.drafts_proposed == 0);
    try std.testing.expectEqualStrings("none", m_ref_a.mode());

    const r_arg = try postJson(a, &srv_dr, "/v1/chat/completions", req_arg_a);
    defer a.free(r_arg);
    const m_arg = try parseHttpSpecMeta(a, r_arg, true);
    try std.testing.expect(m_arg.drafts and m_arg.rounds > 0 and m_arg.drafts_proposed > 0);
    try std.testing.expectEqual(m_arg.drafted, m_arg.drafts_proposed);
    try std.testing.expectEqual(m_arg.accepted, m_arg.drafts_accepted);
    try std.testing.expect(m_arg.draft_ms > 0.0 and m_arg.verify_ms > 0.0 and m_arg.ingest_ms > 0.0);
    try std.testing.expect(m_arg.tokens_per_round > 0.0);
    try std.testing.expectEqualStrings("argmax", m_arg.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &m_arg.token_sha256);

    const r_crn = try postJson(a, &srv_dr, "/v1/chat/completions", req_crn_a);
    defer a.free(r_crn);
    const m_crn = try parseHttpSpecMeta(a, r_crn, true);
    try std.testing.expect(m_crn.drafts and m_crn.rounds > 0 and m_crn.drafts_proposed > 0);
    try std.testing.expectEqual(m_crn.drafted, m_crn.drafts_proposed);
    try std.testing.expectEqual(m_crn.accepted, m_crn.drafts_accepted);
    try std.testing.expect(m_crn.draft_ms > 0.0 and m_crn.verify_ms > 0.0 and m_crn.ingest_ms > 0.0);
    try std.testing.expectEqualStrings("crn", m_crn.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &m_crn.token_sha256);

    // Per-request override must restore server default ("argmax") on the next omitted request.
    const r_def = try postJson(a, &srv_dr, "/v1/chat/completions", req_def_a);
    defer a.free(r_def);
    const m_def = try parseHttpSpecMeta(a, r_def, true);
    try std.testing.expectEqualStrings("argmax", m_def.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &m_def.token_sha256);

    // Control seed 989898 diverges from 424242 while still matching target-only.
    const r_ctrl_f = try postJson(a, &srv_ref, "/v1/chat/completions", req_ctrl_f);
    defer a.free(r_ctrl_f);
    const m_ctrl_f = try parseHttpSpecMeta(a, r_ctrl_f, true);
    try std.testing.expect(!std.mem.eql(u8, &m_ref_a.token_sha256, &m_ctrl_f.token_sha256));

    const r_ctrl_c = try postJson(a, &srv_dr, "/v1/chat/completions", req_ctrl_c);
    defer a.free(r_ctrl_c);
    const m_ctrl_c = try parseHttpSpecMeta(a, r_ctrl_c, true);
    try std.testing.expectEqualStrings(&m_ctrl_f.token_sha256, &m_ctrl_c.token_sha256);

    // Non-streaming /v1/chat/completions also surfaces timing fields and exact token_sha256.
    const req_ns = "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a storm story.\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"min_p\":0,\"seed\":424242,\"stream\":false,\"draft\":true,\"draft_sample_mode\":\"crn\"}";
    const r_ns = try postJson(a, &srv_dr, "/v1/chat/completions", req_ns);
    defer a.free(r_ns);
    const m_ns = try parseHttpSpecMeta(a, r_ns, false);
    try std.testing.expectEqualStrings("crn", m_ns.mode());
    try std.testing.expect(m_ns.draft_ms > 0.0 and m_ns.verify_ms > 0.0 and m_ns.ingest_ms > 0.0);
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &m_ns.token_sha256);

    // Unrecognized or non-string draft_sample_mode must return HTTP 400 on both endpoints & servers.
    const bad_reqs = [_][]const u8{
        "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"draft_sample_mode\":\"bogus\"}",
        "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"stream\":true,\"draft_sample_mode\":\"\"}",
        "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"draft_sample_mode\":\"ARGMAX\"}",
        "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"draft_sample_mode\":123}",
        "{\"model\":\"ergo\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"draft_sample_mode\":null}",
    };
    for ([_]*ServerEngine{ &srv_ref, &srv_dr }) |srv| {
        for (bad_reqs) |bad| {
            const resp = try postJson(a, srv, "/v1/chat/completions", bad);
            defer a.free(resp);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request"));
        }
    }
    const bad_comp = try postJson(a, &srv_dr, "/v1/completions", "{\"prompt\":[5,11],\"max_tokens\":4,\"draft_sample_mode\":\"bad\"}");
    defer a.free(bad_comp);
    try std.testing.expect(std.mem.startsWith(u8, bad_comp, "HTTP/1.1 400 Bad Request"));

    // Server configured with crn default + prefix cache achieves real cached_tokens>0 hits across mode switches.
    dec.draft_sample_mode = .crn;
    var srv_crn_cached = try ServerEngine.init(a, &ctx, &m_dr, &tok, "ergo", null, &dec, null, null, 1);
    defer srv_crn_cached.deinit();

    const h_crn = try sendHttp(a, &srv_crn_cached, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(h_crn);
    try std.testing.expect(std.mem.indexOf(u8, h_crn, "\"draft_sample_mode\":\"crn\"") != null);

    // 1. Seed shared prefix P=[5,11,23,7,42,99,13,17] at T=0.8 (checkpoints P and commits sampled reply).
    const p_seed_crn = "{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":true}";
    const p_seed_ref = "{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":false}";
    const rs_ref = try postJson(a, &srv_ref, "/v1/completions", p_seed_ref);
    defer a.free(rs_ref);
    const ms_ref = try parseHttpSpecMeta(a, rs_ref, false);

    const rs_crn = try postJson(a, &srv_crn_cached, "/v1/completions", p_seed_crn);
    defer a.free(rs_crn);
    const ms_crn = try parseHttpSpecMeta(a, rs_crn, false);
    try std.testing.expectEqualStrings("crn", ms_crn.mode());
    try std.testing.expectEqual(@as(usize, 0), ms_crn.cached_tokens);
    try std.testing.expectEqualStrings(&ms_ref.token_sha256, &ms_crn.token_sha256);

    // 2. Extended prompt P+[201,202] must reuse all 8 cached prefix tokens across crn -> argmax -> draft=false -> crn.
    const ext_ref_b = "{\"prompt\":[5,11,23,7,42,99,13,17,201,202],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";
    const ext_def_b = "{\"prompt\":[5,11,23,7,42,99,13,17,201,202],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true}";
    const ext_arg_b = "{\"prompt\":[5,11,23,7,42,99,13,17,201,202],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true,\"draft_sample_mode\":\"argmax\"}";

    const re_ref = try postJson(a, &srv_ref, "/v1/completions", ext_ref_b);
    defer a.free(re_ref);
    const me_ref = try parseHttpSpecMeta(a, re_ref, true);

    const rc1 = try postJson(a, &srv_crn_cached, "/v1/completions", ext_def_b);
    defer a.free(rc1);
    const mc1 = try parseHttpSpecMeta(a, rc1, true);
    try std.testing.expectEqualStrings("crn", mc1.mode());
    try std.testing.expectEqual(@as(usize, 8), mc1.cached_tokens);
    try std.testing.expectEqualStrings(&me_ref.token_sha256, &mc1.token_sha256);

    const rc2 = try postJson(a, &srv_crn_cached, "/v1/completions", ext_arg_b);
    defer a.free(rc2);
    const mc2 = try parseHttpSpecMeta(a, rc2, true);
    try std.testing.expectEqualStrings("argmax", mc2.mode());
    try std.testing.expectEqual(@as(usize, 8), mc2.cached_tokens);
    try std.testing.expectEqualStrings(&me_ref.token_sha256, &mc2.token_sha256);

    const rc3 = try postJson(a, &srv_crn_cached, "/v1/completions", ext_ref_b);
    defer a.free(rc3);
    const mc3 = try parseHttpSpecMeta(a, rc3, true);
    try std.testing.expect(!mc3.drafts);
    try std.testing.expectEqual(@as(usize, 8), mc3.cached_tokens);
    try std.testing.expectEqualStrings(&me_ref.token_sha256, &mc3.token_sha256);

    const rc4 = try postJson(a, &srv_crn_cached, "/v1/completions", ext_def_b);
    defer a.free(rc4);
    const mc4 = try parseHttpSpecMeta(a, rc4, true);
    try std.testing.expectEqualStrings("crn", mc4.mode());
    try std.testing.expectEqual(@as(usize, 8), mc4.cached_tokens);
    try std.testing.expectEqualStrings(&me_ref.token_sha256, &mc4.token_sha256);

    // 3. Multi-turn follow-up reusing tokens committed by the sampled drafted turn (cached_tokens > 10).
    {
        const pc = &srv_crn_cached.prefix_cache.?;
        try std.testing.expect(pc.live_tokens.items.len > 10);
        const reuse_n = pc.live_tokens.items.len;
        var fup: std.ArrayList(u8) = .empty;
        defer fup.deinit(a);
        try fup.appendSlice(a, "{\"prompt\":[");
        for (pc.live_tokens.items, 0..) |tid, k| {
            if (k > 0) try fup.append(a, ',');
            const s = try std.fmt.allocPrint(a, "{d}", .{tid});
            defer a.free(s);
            try fup.appendSlice(a, s);
        }
        try fup.appendSlice(a, ",205]");
        const fup_ref_b = try std.fmt.allocPrint(a, "{s},\"max_tokens\":8,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":false}}", .{fup.items});
        defer a.free(fup_ref_b);
        const fup_crn_b = try std.fmt.allocPrint(a, "{s},\"max_tokens\":8,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":true}}", .{fup.items});
        defer a.free(fup_crn_b);
        const rf_ref = try postJson(a, &srv_ref, "/v1/completions", fup_ref_b);
        defer a.free(rf_ref);
        const mf_ref = try parseHttpSpecMeta(a, rf_ref, false);
        const rf_crn = try postJson(a, &srv_crn_cached, "/v1/completions", fup_crn_b);
        defer a.free(rf_crn);
        const mf_crn = try parseHttpSpecMeta(a, rf_crn, false);
        try std.testing.expectEqual(reuse_n, mf_crn.cached_tokens);
        try std.testing.expectEqualStrings(&mf_ref.token_sha256, &mf_crn.token_sha256);
    }

    // 4. T>0 stop-sequence parity across draft=false, argmax, and crn (streaming and non-streaming).
    {
        const ref_json_off = std.mem.indexOf(u8, rs_ref, "\r\n\r\n").? + 4;
        const rp = try std.json.parseFromSlice(std.json.Value, a, rs_ref[ref_json_off..], .{});
        defer rp.deinit();
        const full_txt = rp.value.object.get("choices").?.array.items[0].object.get("text").?.string;
        const stop_slice = full_txt[@min(3, full_txt.len)..@min(6, full_txt.len)];
        var stop_esc: std.ArrayList(u8) = .empty;
        defer stop_esc.deinit(a);
        try srv_mod.appendJsonEscaped(a, &stop_esc, stop_slice);
        const st_ref_b = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stop\":\"{s}\",\"draft\":false}}", .{stop_esc.items});
        defer a.free(st_ref_b);
        const st_arg_b = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stop\":\"{s}\",\"draft\":true,\"draft_sample_mode\":\"argmax\"}}", .{stop_esc.items});
        defer a.free(st_arg_b);
        const st_crn_b = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,42,99,13,17],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"stop\":\"{s}\",\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{stop_esc.items});
        defer a.free(st_crn_b);
        const rst_f = try postJson(a, &srv_ref, "/v1/completions", st_ref_b);
        defer a.free(rst_f);
        const mst_f = try parseHttpSpecMeta(a, rst_f, false);
        const rst_a = try postJson(a, &srv_dr, "/v1/completions", st_arg_b);
        defer a.free(rst_a);
        const mst_a = try parseHttpSpecMeta(a, rst_a, false);
        const rst_c = try postJson(a, &srv_dr, "/v1/completions", st_crn_b);
        defer a.free(rst_c);
        const mst_c = try parseHttpSpecMeta(a, rst_c, false);
        try std.testing.expectEqualStrings("stop", mst_f.finishReason());
        try std.testing.expectEqualStrings("stop", mst_a.finishReason());
        try std.testing.expectEqualStrings("stop", mst_c.finishReason());
        try std.testing.expectEqualStrings(&mst_f.token_sha256, &mst_a.token_sha256);
        try std.testing.expectEqualStrings(&mst_f.token_sha256, &mst_c.token_sha256);
    }

    // 5. HTTP OOM unwind after per-request draft_sample_mode override restores server default and residency.
    {
        dec.draft_sample_mode = .argmax;
        ctx.commitResidency();
        const res_before = ctx.residencyAllocationCount();
        var hit_oom = false;
        var fail_idx: usize = 1;
        while (fail_idx < 64) : (fail_idx += 1) {
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            srv_dr.a = fa.allocator();
            var fds: [2]c_int = undefined;
            if (socketpair(1, 1, 0, &fds) != 0) return error.SocketFailed;
            defer _ = close(fds[0]);
            const err = srv_dr.handleCompletion(fds[1], req_crn_a, true);
            _ = close(fds[1]);
            srv_dr.a = a;
            if (err) |_| {
                break;
            } else |e| {
                try std.testing.expectEqual(error.OutOfMemory, e);
                try std.testing.expectEqual(dspark.DraftSampleMode.argmax, dec.draft_sample_mode);
                hit_oom = true;
            }
        }
        try std.testing.expect(hit_oom);
        try std.testing.expectEqual(dspark.DraftSampleMode.argmax, dec.draft_sample_mode);
        ctx.commitResidency();
        try std.testing.expectEqual(res_before, ctx.residencyAllocationCount());
        const r_after = try postJson(a, &srv_dr, "/v1/chat/completions", req_def_a);
        defer a.free(r_after);
        const m_after = try parseHttpSpecMeta(a, r_after, true);
        try std.testing.expectEqualStrings("argmax", m_after.mode());
        try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &m_after.token_sha256);
    }

    // Cold-cache TFQ5 server with default max_rows=128 and 68-token prompt (aligns 128-row prefill chunk across arms).
    try tmp.dir.createDirPath(std.Options.debug_io, "target_tfq5");
    const tfq5_dir = try std.fs.path.join(a, &.{ base_dir, "target_tfq5" });
    defer a.free(tfq5_dir);
    try synth.writeSyntheticErgoTarget(a, tfq5_dir);
    try synth.writeAsciiTokenizer(a, tfq5_dir, 512);
    var prng = std.Random.DefaultPrng.init(0x7F05BEEF);
    try synth.writeSyntheticTfq5DenseShard(a, tfq5_dir, &.{
        .{ .name = "layers.0.attention.wqkv", .rows = 1024, .cols = 256, .rate_x2 = 9, .scale = 0.08 },
    }, &prng);

    var m_tfq5 = try Model.init(a, &ctx, tfq5_dir, .{ .max_rows = 128, .max_context = 256, .capture_taps = true });
    defer m_tfq5.deinit();
    var dec_tfq5 = try ErgoDsparkDecoder.init(a, &m_tfq5, &dr);
    defer dec_tfq5.deinit();
    var srv_tfq5 = try ServerEngine.initWithCache(a, &ctx, &m_tfq5, &tok, "ergo-tfq5", null, &dec_tfq5, null, null, 1, 0);
    defer srv_tfq5.deinit();

    var body_buf: std.ArrayList(u8) = .empty;
    defer body_buf.deinit(a);
    try body_buf.appendSlice(a, "{\"prompt\":[");
    for (0..68) |idx| {
        if (idx > 0) try body_buf.append(a, ',');
        const tok_str = try std.fmt.allocPrint(a, "{d}", .{(idx * 17 + 5) % 400});
        defer a.free(tok_str);
        try body_buf.appendSlice(a, tok_str);
    }
    const p68_f = try std.fmt.allocPrint(a, "{s}],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":false}}", .{body_buf.items});
    defer a.free(p68_f);
    const p68_a = try std.fmt.allocPrint(a, "{s}],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":true,\"draft_sample_mode\":\"argmax\"}}", .{body_buf.items});
    defer a.free(p68_a);
    const p68_c = try std.fmt.allocPrint(a, "{s}],\"max_tokens\":12,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":40,\"seed\":424242,\"draft\":true,\"draft_sample_mode\":\"crn\"}}", .{body_buf.items});
    defer a.free(p68_c);

    const r68_f = try postJson(a, &srv_tfq5, "/v1/completions", p68_f);
    defer a.free(r68_f);
    const m68_f = try parseHttpSpecMeta(a, r68_f, false);
    const r68_a = try postJson(a, &srv_tfq5, "/v1/completions", p68_a);
    defer a.free(r68_a);
    const m68_a = try parseHttpSpecMeta(a, r68_a, false);
    const r68_c = try postJson(a, &srv_tfq5, "/v1/completions", p68_c);
    defer a.free(r68_c);
    const m68_c = try parseHttpSpecMeta(a, r68_c, false);

    try std.testing.expectEqualStrings(&m68_f.token_sha256, &m68_a.token_sha256);
    try std.testing.expectEqualStrings(&m68_f.token_sha256, &m68_c.token_sha256);
}

test "HTTP SSE /v1/chat/completions 3-arm prose_seeded parity, phase timings, and HTTP 400 mode validation" {
    try runHttpSse3ArmParity(mtl.Context.init);
}
