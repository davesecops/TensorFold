//! HTTP completion, prefix-cache EOS/boundary, and C-API failure-cleanup regression tests for Ergo-dspark.
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const pcache_mod = @import("prefix_cache.zig");
const srv_mod = @import("server.zig");
const srv_comp = @import("server_completion.zig");
const c_api = @import("c_api.zig");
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

fn writeSyntheticTokenizer(a: std.mem.Allocator, dir_path: []const u8, vocab_size: usize) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..vocab_size) |i| {
        if (i > 0) try buf.append(a, ',');
        const entry = try std.fmt.allocPrint(a, "\"t{d}\":{d}", .{ i, i });
        defer a.free(entry);
        try buf.appendSlice(a, entry);
    }
    try buf.appendSlice(a, "},\"merges\":[]}}");
    const path = try std.fs.path.join(a, &.{ dir_path, "tokenizer.json" });
    defer a.free(path);
    const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, path, .{});
    defer f.close(std.Options.debug_io);
    try f.writeStreamingAll(std.Options.debug_io, buf.items);
}

fn postCompletions(a: std.mem.Allocator, srv: *ServerEngine, body: []const u8) ![]u8 {
    var fds: [2]c_int = undefined;
    if (socketpair(1, 1, 0, &fds) != 0) return error.SocketFailed;
    defer _ = close(fds[0]);

    const req = try std.fmt.allocPrint(
        a,
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}",
        .{ body.len, body },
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
    if (std.mem.indexOf(u8, resp, "\r\n\r\n")) |p| return resp[p + 4 ..];
    return resp;
}

test "QA F1: parsePromptTokenArray validates 262144-vocab bounds and overflow with zero leaks" {
    const a = std.testing.allocator;
    const good_json = "[0, 1, 262143]";
    const parsed_good = try std.json.parseFromSlice(std.json.Value, a, good_json, .{});
    defer parsed_good.deinit();
    const ids = try srv_comp.parsePromptTokenArray(a, parsed_good.value.array.items, 262_144);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 262_143 }, ids);

    const bad_cases = [_][]const u8{
        "[-1]",
        "[0, -5]",
        "[1.5]",
        "[\"1\"]",
        "[null]",
        "[true]",
        "[262144]",
        "[4294967295]",
        "[4294967296]",
    };
    for (bad_cases) |raw| {
        const p = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidTokenId, srv_comp.parsePromptTokenArray(a, p.value.array.items, 262_144));
    }
}

test "QA F1: HTTP /v1/completions rejects invalid token arrays with 400, zero leaks, with/without drafting and streaming" {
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
    try writeSyntheticTokenizer(a, target_dir, 512);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    var m = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer m.deinit();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m, &dr);
    defer dec.deinit();

    const invalid_bodies = [_][]const u8{
        "{\"prompt\":[-1],\"max_tokens\":1}",
        "{\"prompt\":[0,-1],\"max_tokens\":1}",
        "{\"prompt\":[1.5],\"max_tokens\":1}",
        "{\"prompt\":[\"1\"],\"max_tokens\":1}",
        "{\"prompt\":[512],\"max_tokens\":1}",
        "{\"prompt\":[4294967295],\"max_tokens\":1}",
        "{\"prompt\":[4294967296],\"max_tokens\":1}",
        "{\"prompt\":[512],\"max_tokens\":1,\"stream\":true}",
        "{\"prompt\":[4294967296],\"max_tokens\":1,\"stream\":true}",
        "[1,2,3]",
    };

    for ([_]?*ErgoDsparkDecoder{ null, &dec }) |ed_opt| {
        var srv = try ServerEngine.init(a, &ctx, &m, &tok, "synth-ergo", null, ed_opt, null, null, 1);
        defer srv.deinit();

        for (invalid_bodies) |bad_body| {
            const resp = try postCompletions(a, &srv, bad_body);
            defer a.free(resp);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 400 Bad Request"));
        }

        // Valid boundary IDs [0, 511] (both non-streaming and SSE streaming) must succeed after errors.
        const ok_json = try postCompletions(a, &srv, "{\"prompt\":[0,511],\"max_tokens\":2,\"temperature\":0}");
        defer a.free(ok_json);
        try std.testing.expect(std.mem.startsWith(u8, ok_json, "HTTP/1.1 200 OK"));
        try std.testing.expect(std.mem.indexOf(u8, ok_json, "\"completion_tokens\":") != null);

        const ok_sse = try postCompletions(a, &srv, "{\"prompt\":[0,511],\"max_tokens\":2,\"temperature\":0,\"stream\":true}");
        defer a.free(ok_sse);
        try std.testing.expect(std.mem.startsWith(u8, ok_sse, "HTTP/1.1 200 OK"));
        try std.testing.expect(std.mem.indexOf(u8, ok_sse, "data: [DONE]") != null);
    }
}

test "QA F7: target-only Ergo prefix cache preserves EOS, length, stop, sampled, null-metadata, and drafter-guard" {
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
    try writeSyntheticTokenizer(a, target_dir, 512);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    var m = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer m.deinit();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();

    // Determine exact cold greedy continuation g0, g1, g2, g3 for prompt [5, 11, 23, 7].
    const p0 = [_]u32{ 5, 11, 23, 7 };
    const g0 = try m.prefill(&p0, 32);
    const g1 = try m.step(g0);
    const g2 = try m.step(g1);
    const g3 = try m.step(g2);
    try std.testing.expect(g0 != 0 and g1 != 0 and g1 != g0);

    // 1. EOS boundary: set EOS = g1, run Req1 -> commits [p0..., g0] with next_tok = g1 (EOS).
    {
        m.c.eos_ids[0] = g1;
        m.c.eos_count = 1;
        m.reset();

        var srv = try ServerEngine.init(a, &ctx, &m, &tok, "synth-ergo", null, null, null, null, 1);
        defer srv.deinit();

        const r1 = try postCompletions(a, &srv, "{\"prompt\":[5,11,23,7],\"max_tokens\":8,\"temperature\":0}");
        defer a.free(r1);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r1), "\"completion_tokens\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r1), "\"finish_reason\":\"stop\"") != null);

        // Full cache hit at [5, 11, 23, 7, g0] must immediately stop on EOS (0 tokens, NOT token 0).
        const req_eos = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,{d}],\"max_tokens\":4,\"temperature\":0}}", .{g0});
        defer a.free(req_eos);
        const r2 = try postCompletions(a, &srv, req_eos);
        defer a.free(r2);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r2), "\"cached_tokens\":5") != null);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r2), "\"completion_tokens\":0") != null);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r2), "\"text\":\"\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r2), "\"finish_reason\":\"stop\"") != null);
    }

    // 2. Length boundary & stop-sequence boundary & sampled->greedy boundary (restore EOS = 511).
    {
        m.c.eos_ids[0] = 511;
        m.c.eos_count = 1;
        m.reset();

        var srv = try ServerEngine.init(a, &ctx, &m, &tok, "synth-ergo", null, null, null, null, 1);
        defer srv.deinit();

        // max_tokens=2 emits [g0, g1] and steps [g0] -> checkpoint at len 5 has next_tok = g1.
        const r_len = try postCompletions(a, &srv, "{\"prompt\":[5,11,23,7],\"max_tokens\":2,\"temperature\":0}");
        defer a.free(r_len);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_len), "\"finish_reason\":\"length\"") != null);

        const want_g1 = try std.fmt.allocPrint(a, "\"text\":\"t{d}\"", .{g1});
        defer a.free(want_g1);
        const req_p1 = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,{d}],\"max_tokens\":1,\"temperature\":0}}", .{g0});
        defer a.free(req_p1);
        const r_hit = try postCompletions(a, &srv, req_p1);
        defer a.free(r_hit);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_hit), "\"cached_tokens\":5") != null);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_hit), want_g1) != null);

        // Stop sequence triggers on g1 -> next request at [p0..., g0] still matches exact cold g1.
        const stop_req = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7],\"max_tokens\":6,\"temperature\":0,\"stop\":[\"t{d}\"]}}", .{g1});
        defer a.free(stop_req);
        const r_stop = try postCompletions(a, &srv, stop_req);
        defer a.free(r_stop);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_stop), "\"finish_reason\":\"stop\"") != null);

        const r_after_stop = try postCompletions(a, &srv, req_p1);
        defer a.free(r_after_stop);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_after_stop), want_g1) != null);

        // Sampled turn followed by greedy request on committed prefix must still match cold greedy token.
        const r_samp = try postCompletions(a, &srv, "{\"prompt\":[5,11,23,7],\"max_tokens\":3,\"temperature\":1.0,\"seed\":7}");
        defer a.free(r_samp);
        try std.testing.expect(std.mem.startsWith(u8, r_samp, "HTTP/1.1 200 OK"));

        const req_p2 = try std.fmt.allocPrint(a, "{{\"prompt\":[5,11,23,7,{d},{d}],\"max_tokens\":1,\"temperature\":0}}", .{ g0, g1 });
        defer a.free(req_p2);
        const want_g2 = try std.fmt.allocPrint(a, "\"text\":\"t{d}\"", .{g2});
        defer a.free(want_g2);
        const r_after_samp = try postCompletions(a, &srv, req_p2);
        defer a.free(r_after_samp);
        try std.testing.expect(std.mem.indexOf(u8, httpBody(r_after_samp), want_g2) != null);
    }

    // 3. Explicit null next_tok forces recomputation instead of returning 0; attached-drafter guard stays intact.
    {
        var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
        defer dr.deinit();

        var pc_null = try pcache_mod.HybridPrefixCache.init(a, &m, 2, 0);
        defer pc_null.deinit();
        _ = try pc_null.prefillCached(&p0, 32, false);
        _ = try m.step(g0);
        try pc_null.commitGenerated(&.{g0}, null);
        const pr_recomp = try pc_null.prefillCached(&.{ 5, 11, 23, 7, g0 }, 32, false);
        try std.testing.expectEqual(g1, pr_recomp.next_tok);
        try std.testing.expect(pr_recomp.prefilled_tokens >= 1);

        // Attached-drafter position guard: advancing target without drafter must NOT save incoherent checkpoint.
        var pc_dr = try pcache_mod.HybridPrefixCache.initWithDraft(a, &m, &dr, 2, 0);
        defer pc_dr.deinit();
        _ = try pc_dr.prefillCached(&p0, 32, false);
        try std.testing.expectEqual(@as(u32, 4), m.pos);
        try std.testing.expectEqual(@as(u32, 4), dr.ctx_len);
        _ = try m.step(g0);
        try pc_dr.commitGenerated(&.{g0}, g1);
        try std.testing.expectEqual(@as(usize, 4), pc_dr.live_tokens.items.len);
        const pr_guarded = try pc_dr.prefillCached(&.{ 5, 11, 23, 7, g0 }, 32, false);
        try std.testing.expectEqual(@as(usize, 4), pr_guarded.cached_tokens);
        try std.testing.expectEqual(@as(usize, 1), pr_guarded.prefilled_tokens);
        try std.testing.expectEqual(g1, pr_guarded.next_tok);
        try std.testing.expectEqual(@as(u32, 5), m.pos);
        try std.testing.expectEqual(@as(u32, 5), dr.ctx_len);
        _ = g3;
    }

    // 4. C-API mlxtf_load_ex returns null cleanly on incompatible drafter dir without crashing.
    {
        try tmp.dir.createDirPath(std.Options.debug_io, "bad_draft");
        const bad_draft = try std.fs.path.join(a, &.{ base_dir, "bad_draft" });
        defer a.free(bad_draft);
        const bad_cfg_path = try std.fs.path.join(a, &.{ bad_draft, "config.json" });
        defer a.free(bad_cfg_path);
        {
            const f = try std.Io.Dir.cwd().createFile(std.Options.debug_io, bad_cfg_path, .{});
            defer f.close(std.Options.debug_io);
            try f.writeStreamingAll(std.Options.debug_io, "{\"architectures\":[\"DSparkDraftModel\"],\"block_size\":16}");
        }
        const t_z = try a.dupeSentinel(u8, target_dir, 0);
        defer a.free(t_z);
        const d_z = try a.dupeSentinel(u8, bad_draft, 0);
        defer a.free(d_z);
        try std.testing.expect(c_api.mlxtf_load_ex(t_z.ptr, d_z.ptr, null, 128, 1, 0, 0) == null);
    }
}

/// One-shot failing allocator that fails only a single allocation index so fallback paths can still succeed.
const OneShotFailAllocator = struct {
    child: std.mem.Allocator,
    fail_at: usize,
    index: usize = 0,
    triggered: bool = false,

    fn allocator(self: *OneShotFailAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *OneShotFailAllocator = @ptrCast(@alignCast(ctx));
        const cur = self.index;
        self.index += 1;
        if (cur == self.fail_at) {
            self.triggered = true;
            return null;
        }
        return self.child.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *OneShotFailAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *OneShotFailAllocator = @ptrCast(@alignCast(ctx));
        return self.child.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *OneShotFailAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

test "QA R3 P2: ServerEngine.init releases prefix cache on AdaptiveSpecDecoder OOM and recovers" {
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
    try writeSyntheticTokenizer(a, target_dir, 512);
    try synth.writeSyntheticDsparkDraft(a, draft_dir, 64);

    var m = try Model.init(a, &ctx, target_dir, .{ .max_rows = 32, .max_context = 128, .capture_taps = true });
    defer m.deinit();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var dr = try ErgoDsparkDrafter.init(a, &ctx, draft_dir, 128);
    defer dr.deinit();
    var dec = try ErgoDsparkDecoder.init(a, &m, &dr);
    defer dec.deinit();

    const dec_cases = [_]?*ErgoDsparkDecoder{ null, &dec };
    for (dec_cases) |dec_ptr| {
        ctx.commitResidency();
        const base_res = ctx.residencyAllocationCount();

        // 1. Counting run confirms prefix cache is created and captures the allocation budget.
        var fa_ok = std.testing.FailingAllocator.init(a, .{});
        var srv_ok = try ServerEngine.init(fa_ok.allocator(), &ctx, &m, &tok, "synth-ergo", null, dec_ptr, null, null, 1);
        try std.testing.expect(srv_ok.prefix_cache != null);
        srv_ok.deinit();
        ctx.commitResidency();
        try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
        try std.testing.expectEqual(fa_ok.allocated_bytes, fa_ok.freed_bytes);
        try std.testing.expect(fa_ok.alloc_index > 1);

        // 2. Sweep single-allocation failures across ServerEngine.init: covers both optional-cache fallback
        // and AdaptiveSpecDecoder.init OOM (which must unwind the already-created prefix cache cleanly).
        var saw_oom = false;
        var saw_fallback = false;
        for (0..fa_ok.alloc_index + 2) |fail_at| {
            var one_shot = OneShotFailAllocator{ .child = a, .fail_at = fail_at };
            var fa_track = std.testing.FailingAllocator.init(one_shot.allocator(), .{});
            if (ServerEngine.init(fa_track.allocator(), &ctx, &m, &tok, "synth-ergo", null, dec_ptr, null, null, 1)) |srv_val| {
                var srv = srv_val;
                if (one_shot.triggered and srv.prefix_cache == null) saw_fallback = true;
                srv.deinit();
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expect(one_shot.triggered);
                saw_oom = true;
            }
            ctx.commitResidency();
            try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
            try std.testing.expectEqual(fa_track.allocated_bytes, fa_track.freed_bytes);
            if (!one_shot.triggered) break;
        }
        try std.testing.expect(saw_oom);
        try std.testing.expect(saw_fallback);

        // 3. A subsequent retry on the same surviving Context succeeds cleanly with balanced residency.
        var srv_retry = try ServerEngine.init(a, &ctx, &m, &tok, "synth-ergo", null, dec_ptr, null, null, 1);
        try std.testing.expect(srv_retry.prefix_cache != null);
        srv_retry.deinit();
        ctx.commitResidency();
        try std.testing.expectEqual(base_res, ctx.residencyAllocationCount());
    }
}
