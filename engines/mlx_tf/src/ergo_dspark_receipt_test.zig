//! Per-request draft toggle, canonical token_sha256, and cold-cache (--prompt-cache-gib 0) HTTP tests.
const std = @import("std");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const srv_mod = @import("server.zig");
const srv_comp = @import("server_completion.zig");
const dspark = @import("ergo_dspark.zig");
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

/// Write a 512-token synthetic BPE tokenizer mapping printable ASCII 32..126 to IDs 32..126 for chat prompts.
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

fn postEndpoint(a: std.mem.Allocator, srv: *ServerEngine, path: []const u8, body: []const u8) ![]u8 {
    var fds: [2]c_int = undefined;
    if (socketpair(1, 1, 0, &fds) != 0) return error.SocketFailed;
    defer _ = close(fds[0]);

    const req = try std.fmt.allocPrint(
        a,
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ path, body.len, body },
    );
    defer a.free(req);
    _ = write(fds[0], req.ptr, req.len);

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

fn httpBody(resp: []const u8) []const u8 {
    const idx = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return resp;
    return resp[idx + 4 ..];
}

const ReplyMeta = struct {
    drafts: bool,
    drafted: usize,
    rounds: usize,
    tokens: usize,
    cached_tokens: usize,
    tok_per_round: f64,
    token_sha256: [64]u8,
    saw_done: bool,
};

fn parseReplyMeta(a: std.mem.Allocator, resp: []const u8, is_stream: bool) !ReplyMeta {
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK"));
    const body = httpBody(resp);
    var last_json: []const u8 = body;
    var saw_done = false;
    if (is_stream) {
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
    const spec = tf.get("speculative").?.object;
    const usage = root.get("usage").?.object;
    const details = usage.get("prompt_tokens_details").?.object;

    const sha256_s = tf.get("token_sha256").?.string;
    const sha12_s = tf.get("token_sha").?.string;
    try std.testing.expectEqual(@as(usize, 64), sha256_s.len);
    try std.testing.expectEqual(@as(usize, 12), sha12_s.len);
    try std.testing.expectEqualStrings(sha256_s[0..12], sha12_s);

    var sha_buf: [64]u8 = undefined;
    @memcpy(&sha_buf, sha256_s);
    const tpr_val = spec.get("tokens_per_round").?;
    const tpr: f64 = switch (tpr_val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidTokensPerRound,
    };

    return .{
        .drafts = tf.get("drafts").?.bool,
        .drafted = @intCast(spec.get("drafted").?.integer),
        .rounds = @intCast(spec.get("rounds").?.integer),
        .tokens = @intCast(usage.get("completion_tokens").?.integer),
        .cached_tokens = @intCast(details.get("cached_tokens").?.integer),
        .tok_per_round = tpr,
        .token_sha256 = sha_buf,
        .saw_done = saw_done,
    };
}

test "QA R4 P2: tokenSha256 matches native canonical encoding and parsePromptCacheGib validates budgets" {
    const ids = [_]u32{ 1, 23, 456, 0xffffffff };
    try std.testing.expectEqualStrings(
        "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c",
        &srv_comp.tokenSha256(&ids),
    );
    try std.testing.expectEqualStrings(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        &srv_comp.tokenSha256(&.{}),
    );
    try std.testing.expect(!std.mem.eql(u8, &srv_comp.tokenSha256(&.{ 1, 23 }), &srv_comp.tokenSha256(&.{ 12, 3 })));

    try std.testing.expectEqual(@as(f64, 0.0), try ServerEngine.parsePromptCacheGib("0"));
    try std.testing.expectEqual(@as(f64, 0.0), try ServerEngine.parsePromptCacheGib("0.0"));
    try std.testing.expectEqual(@as(f64, 2.5), try ServerEngine.parsePromptCacheGib("2.5"));
    try std.testing.expectError(error.InvalidPromptCacheGib, ServerEngine.parsePromptCacheGib("-1"));
    try std.testing.expectError(error.InvalidPromptCacheGib, ServerEngine.parsePromptCacheGib("nan"));
    try std.testing.expectError(error.InvalidPromptCacheGib, ServerEngine.parsePromptCacheGib("inf"));
    try std.testing.expectError(error.InvalidPromptCacheGib, ServerEngine.parsePromptCacheGib("abc"));
}

test "QA R4 P2: per-request draft false->true->false toggle, canonical token_sha256, and cold prompt cache" {
    const a = std.testing.allocator;
    var ctx = synth.initTestContext(32) catch return;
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
    var m_srv = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 256, .capture_taps = true });
    defer m_srv.deinit();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 256);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m_srv, &dr);
    defer dec.deinit();

    // Fresh target-only baseline server (no drafter attached).
    var srv_ref = try ServerEngine.initWithCache(a, &ctx, &m_ref, &tok, "qa", null, null, null, null, 1, false);
    defer srv_ref.deinit();

    // Draft-enabled server with prefix cache enabled (tests false -> true -> false with reused prefix).
    var srv_dr = try ServerEngine.init(a, &ctx, &m_srv, &tok, "qa", null, &dec, null, null, 1);
    defer srv_dr.deinit();

    // 1. /v1/completions greedy non-streaming: false -> true -> default(omitted) -> false.
    const ref_comp_r = try postEndpoint(a, &srv_ref, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":24,\"temperature\":0}");
    defer a.free(ref_comp_r);
    const ref_comp = try parseReplyMeta(a, ref_comp_r, false);
    try std.testing.expect(!ref_comp.drafts and ref_comp.drafted == 0 and ref_comp.tokens > 0);
    try std.testing.expectEqual(ref_comp.tokens, ref_comp.rounds);

    const comp_f1_r = try postEndpoint(a, &srv_dr, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":24,\"temperature\":0,\"draft\":false}");
    defer a.free(comp_f1_r);
    const comp_f1 = try parseReplyMeta(a, comp_f1_r, false);
    try std.testing.expect(!comp_f1.drafts and comp_f1.drafted == 0);
    try std.testing.expectEqual(comp_f1.tokens, comp_f1.rounds);
    try std.testing.expectEqualStrings(&ref_comp.token_sha256, &comp_f1.token_sha256);

    const comp_t_r = try postEndpoint(a, &srv_dr, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":24,\"temperature\":0,\"draft\":true}");
    defer a.free(comp_t_r);
    const comp_t = try parseReplyMeta(a, comp_t_r, false);
    try std.testing.expect(comp_t.drafts and comp_t.drafted > 0);
    try std.testing.expectEqualStrings(&ref_comp.token_sha256, &comp_t.token_sha256);

    const comp_def_r = try postEndpoint(a, &srv_dr, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":24,\"temperature\":0}");
    defer a.free(comp_def_r);
    const comp_def = try parseReplyMeta(a, comp_def_r, false);
    try std.testing.expect(comp_def.drafts and comp_def.drafted > 0);
    try std.testing.expectEqualStrings(&ref_comp.token_sha256, &comp_def.token_sha256);

    const comp_f2_r = try postEndpoint(a, &srv_dr, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":24,\"temperature\":0,\"draft\":false}");
    defer a.free(comp_f2_r);
    const comp_f2 = try parseReplyMeta(a, comp_f2_r, false);
    try std.testing.expect(!comp_f2.drafts and comp_f2.drafted == 0);
    try std.testing.expectEqual(comp_f2.tokens, comp_f2.rounds);
    try std.testing.expectEqualStrings(&ref_comp.token_sha256, &comp_f2.token_sha256);

    // 2. /v1/chat/completions greedy streaming SSE: false -> true -> false with reused prefix.
    const chat_body_f = "{\"model\":\"qa\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello GPU\"}],\"max_tokens\":16,\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";
    const chat_body_t = "{\"model\":\"qa\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello GPU\"}],\"max_tokens\":16,\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true}";
    const ref_chat_r = try postEndpoint(a, &srv_ref, "/v1/chat/completions", chat_body_f);
    defer a.free(ref_chat_r);
    const ref_chat = try parseReplyMeta(a, ref_chat_r, true);
    try std.testing.expect(!ref_chat.drafts and ref_chat.drafted == 0 and ref_chat.tokens > 0);

    const ch_f1_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", chat_body_f);
    defer a.free(ch_f1_r);
    const ch_f1 = try parseReplyMeta(a, ch_f1_r, true);
    try std.testing.expect(!ch_f1.drafts and ch_f1.drafted == 0);
    try std.testing.expectEqualStrings(&ref_chat.token_sha256, &ch_f1.token_sha256);

    const ch_t_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", chat_body_t);
    defer a.free(ch_t_r);
    const ch_t = try parseReplyMeta(a, ch_t_r, true);
    try std.testing.expect(ch_t.drafts and ch_t.drafted > 0 and ch_t.cached_tokens > 0);
    try std.testing.expectEqualStrings(&ref_chat.token_sha256, &ch_t.token_sha256);

    const ch_f2_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", chat_body_f);
    defer a.free(ch_f2_r);
    const ch_f2 = try parseReplyMeta(a, ch_f2_r, true);
    try std.testing.expect(!ch_f2.drafts and ch_f2.drafted == 0);
    try std.testing.expectEqualStrings(&ref_chat.token_sha256, &ch_f2.token_sha256);

    // 3. Seeded /v1/chat/completions streaming SSE: false -> true -> false, plus distinct control seed.
    const seed_a_f = "{\"model\":\"qa\",\"messages\":[{\"role\":\"user\",\"content\":\"Storm\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":20,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";
    const seed_a_t = "{\"model\":\"qa\",\"messages\":[{\"role\":\"user\",\"content\":\"Storm\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":20,\"min_p\":0,\"seed\":424242,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":true}";
    const seed_b_f = "{\"model\":\"qa\",\"messages\":[{\"role\":\"user\",\"content\":\"Storm\"}],\"max_tokens\":16,\"temperature\":0.8,\"top_p\":0.95,\"top_k\":20,\"min_p\":0,\"seed\":989898,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"draft\":false}";

    const ref_sa_r = try postEndpoint(a, &srv_ref, "/v1/chat/completions", seed_a_f);
    defer a.free(ref_sa_r);
    const ref_sa = try parseReplyMeta(a, ref_sa_r, true);
    const ref_sb_r = try postEndpoint(a, &srv_ref, "/v1/chat/completions", seed_b_f);
    defer a.free(ref_sb_r);
    const ref_sb = try parseReplyMeta(a, ref_sb_r, true);
    try std.testing.expect(!std.mem.eql(u8, &ref_sa.token_sha256, &ref_sb.token_sha256));

    const dr_sa_f1_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", seed_a_f);
    defer a.free(dr_sa_f1_r);
    const dr_sa_f1 = try parseReplyMeta(a, dr_sa_f1_r, true);
    try std.testing.expect(!dr_sa_f1.drafts and dr_sa_f1.drafted == 0);
    try std.testing.expectEqualStrings(&ref_sa.token_sha256, &dr_sa_f1.token_sha256);

    const dr_sa_t_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", seed_a_t);
    defer a.free(dr_sa_t_r);
    const dr_sa_t = try parseReplyMeta(a, dr_sa_t_r, true);
    try std.testing.expect(dr_sa_t.drafts and dr_sa_t.drafted > 0);

    const dr_sa_f2_r = try postEndpoint(a, &srv_dr, "/v1/chat/completions", seed_a_f);
    defer a.free(dr_sa_f2_r);
    const dr_sa_f2 = try parseReplyMeta(a, dr_sa_f2_r, true);
    try std.testing.expect(!dr_sa_f2.drafts and dr_sa_f2.drafted == 0);
    try std.testing.expectEqualStrings(&ref_sa.token_sha256, &dr_sa_f2.token_sha256);

    // 4. Cold cache (--prompt-cache-gib 0 -> enable_prefix_cache = false): 0 cached tokens on repeats.
    ctx.commitResidency();
    const base_res = ctx.residencyAllocationCount();
    var srv_cold = try ServerEngine.initWithCache(a, &ctx, &m_srv, &tok, "qa", null, &dec, null, null, 1, false);
    defer srv_cold.deinit();
    try std.testing.expect(srv_cold.prefix_cache == null);
    ctx.commitResidency();
    try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());

    const cold1_r = try postEndpoint(a, &srv_cold, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":12,\"temperature\":0,\"stream\":true,\"draft\":true}");
    defer a.free(cold1_r);
    const cold1 = try parseReplyMeta(a, cold1_r, true);
    const cold2_r = try postEndpoint(a, &srv_cold, "/v1/completions", "{\"prompt\":[5,11,23,7],\"max_tokens\":12,\"temperature\":0,\"stream\":true,\"draft\":true}");
    defer a.free(cold2_r);
    const cold2 = try parseReplyMeta(a, cold2_r, true);
    try std.testing.expectEqual(@as(usize, 0), cold1.cached_tokens);
    try std.testing.expectEqual(@as(usize, 0), cold2.cached_tokens);
    try std.testing.expectEqualStrings(&cold1.token_sha256, &cold2.token_sha256);
}
