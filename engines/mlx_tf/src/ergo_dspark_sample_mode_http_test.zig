//! HTTP SSE, per-phase timing breakdown, and draft_sample_mode validation tests for Ergo-dspark.
const std = @import("std");
const dspark = @import("ergo_dspark.zig");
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

fn writeAsciiTokenizer(a: std.mem.Allocator, dir_path: []const u8, vocab_size: usize) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..vocab_size) |i| {
        if (i > 0) try buf.append(a, ',');
        if (i >= 32 and i <= 126) {
            const ch: u8 = @intCast(i);
            const entry = switch (ch) {
                '"' => try std.fmt.allocPrint(a, "\"\\\"\":{d}", .{i}),
                '\\' => try std.fmt.allocPrint(a, "\"\\\\\":{d}", .{i}),
                else => try std.fmt.allocPrint(a, "\"{c}\":{d}", .{ ch, i }),
            };
            defer a.free(entry);
            try buf.appendSlice(a, entry);
        } else {
            const entry = try std.fmt.allocPrint(a, "\"t{d}\":{d}", .{ i, i });
            defer a.free(entry);
            try buf.appendSlice(a, entry);
        }
    }
    try buf.appendSlice(a, "},\"merges\":[]}}");
    const path = try std.fs.path.join(a, &.{ dir_path, "tokenizer.json" });
    defer a.free(path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, buf.items);
}

fn sendHttp(a: std.mem.Allocator, srv: *ServerEngine, raw_req: []const u8) ![]u8 {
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

fn postJson(a: std.mem.Allocator, srv: *ServerEngine, path: []const u8, body: []const u8) ![]u8 {
    const req = try std.fmt.allocPrint(
        a,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ path, body.len, body },
    );
    defer a.free(req);
    return sendHttp(a, srv, req);
}

const HttpSpecMeta = struct {
    drafts: bool,
    rounds: usize,
    drafted: usize,
    accepted: usize,
    drafts_proposed: usize,
    drafts_accepted: usize,
    tokens_per_round: f64,
    draft_ms: f64,
    verify_ms: f64,
    ingest_ms: f64,
    mode_buf: [16]u8 = @splat(0),
    mode_len: usize = 0,
    token_sha256: [64]u8,

    fn mode(self: *const HttpSpecMeta) []const u8 {
        return self.mode_buf[0..self.mode_len];
    }
};

fn jsonF64(val: std.json.Value) !f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidFloatField,
    };
}

fn parseHttpSpecMeta(a: std.mem.Allocator, resp: []const u8, is_stream: bool) !HttpSpecMeta {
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
    const tf = parsed.value.object.get("tensorfold").?.object;
    const sp = tf.get("speculative").?.object;
    const sha_s = tf.get("token_sha256").?.string;
    const mode_s = sp.get("draft_sample_mode").?.string;
    try std.testing.expectEqual(@as(usize, 64), sha_s.len);

    var out = HttpSpecMeta{
        .drafts = tf.get("drafts").?.bool,
        .rounds = @intCast(sp.get("rounds").?.integer),
        .drafted = @intCast(sp.get("drafted").?.integer),
        .accepted = @intCast(sp.get("accepted").?.integer),
        .drafts_proposed = @intCast(sp.get("drafts_proposed").?.integer),
        .drafts_accepted = @intCast(sp.get("drafts_accepted").?.integer),
        .tokens_per_round = try jsonF64(sp.get("tokens_per_round").?),
        .draft_ms = try jsonF64(sp.get("draft_ms").?),
        .verify_ms = try jsonF64(sp.get("verify_ms").?),
        .ingest_ms = try jsonF64(sp.get("ingest_ms").?),
        .token_sha256 = undefined,
    };
    @memcpy(&out.token_sha256, sha_s);
    out.mode_len = @min(mode_s.len, out.mode_buf.len);
    @memcpy(out.mode_buf[0..out.mode_len], mode_s[0..out.mode_len]);
    return out;
}

test "HTTP SSE /v1/chat/completions 3-arm prose_seeded parity, phase timings, and HTTP 400 mode validation" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(64) catch return;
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
    try writeAsciiTokenizer(a, target_dir, 512);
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

    // Server configured with crn default + prefix cache keeps exact parity across mode switches.
    dec.draft_sample_mode = .crn;
    var srv_crn_cached = try ServerEngine.init(a, &ctx, &m_dr, &tok, "ergo", null, &dec, null, null, 1);
    defer srv_crn_cached.deinit();

    const h_crn = try sendHttp(a, &srv_crn_cached, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(h_crn);
    try std.testing.expect(std.mem.indexOf(u8, h_crn, "\"draft_sample_mode\":\"crn\"") != null);

    const rc1 = try postJson(a, &srv_crn_cached, "/v1/chat/completions", req_def_a);
    defer a.free(rc1);
    const mc1 = try parseHttpSpecMeta(a, rc1, true);
    try std.testing.expectEqualStrings("crn", mc1.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &mc1.token_sha256);

    const rc2 = try postJson(a, &srv_crn_cached, "/v1/chat/completions", req_arg_a);
    defer a.free(rc2);
    const mc2 = try parseHttpSpecMeta(a, rc2, true);
    try std.testing.expectEqualStrings("argmax", mc2.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &mc2.token_sha256);

    const rc3 = try postJson(a, &srv_crn_cached, "/v1/chat/completions", req_ref_a);
    defer a.free(rc3);
    const mc3 = try parseHttpSpecMeta(a, rc3, true);
    try std.testing.expect(!mc3.drafts);
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &mc3.token_sha256);

    const rc4 = try postJson(a, &srv_crn_cached, "/v1/chat/completions", req_def_a);
    defer a.free(rc4);
    const mc4 = try parseHttpSpecMeta(a, rc4, true);
    try std.testing.expectEqualStrings("crn", mc4.mode());
    try std.testing.expectEqualStrings(&m_ref_a.token_sha256, &mc4.token_sha256);

    // Cold-cache TFQ5 server with default max_rows=128 and 68-token prompt (aligns 128-row prefill chunk across arms).
    try tmp.dir.createDirPath(std.Options.debug_io, "target_tfq5");
    const tfq5_dir = try std.fs.path.join(a, &.{ base_dir, "target_tfq5" });
    defer a.free(tfq5_dir);
    try synth.writeSyntheticErgoTarget(a, tfq5_dir);
    try writeAsciiTokenizer(a, tfq5_dir, 512);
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
