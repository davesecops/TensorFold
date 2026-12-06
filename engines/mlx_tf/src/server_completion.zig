//! A completion request (chat or text): parse, generate, and stream or return the reply.
const server = @import("server.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");
const std = @import("std");
const ServerEngine = server.ServerEngine;
const StopMatcher = server.StopMatcher;
const Tokenizer = server.Tokenizer;
const appendJsonEscaped = server.appendJsonEscaped;
const getJsonBool = server.getJsonBool;
const getJsonF32 = server.getJsonF32;
const getJsonUsize = server.getJsonUsize;
const nowMs = server.nowMs;
const sendError = server.sendError;
const sendJson = server.sendJson;
const writeAll = server.writeAll;
const qwen4 = @import("server_qwen4.zig");

pub const handleCompletion = Methods.handleCompletion;

/// Canonical SHA-256 of comma-separated decimal token IDs, matching native `tokens.tokenSha256`.
pub fn tokenSha256(tokens: []const u32) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [16]u8 = undefined;
    for (tokens, 0..) |t, i| {
        if (i > 0) h.update(",");
        h.update(std.fmt.bufPrint(&buf, "{d}", .{t}) catch unreachable);
    }
    var d: [32]u8 = undefined;
    h.final(&d);
    return std.fmt.bytesToHex(d, .lower);
}

/// Validate every token-array entry against [0, vocab_size) before allocating or casting to u32.
pub fn parsePromptTokenArray(a: std.mem.Allocator, items: []const std.json.Value, vocab_size: usize) ![]u32 {
    for (items) |item| {
        if (item != .integer) return error.InvalidTokenId;
        const tok_id = std.math.cast(u32, item.integer) orelse return error.InvalidTokenId;
        if (@as(usize, tok_id) >= vocab_size) return error.InvalidTokenId;
    }
    const ids = try a.alloc(u32, items.len);
    for (items, 0..) |item, i| ids[i] = @intCast(item.integer);
    return ids;
}

/// Format the `tensorfold` metadata JSON object including speculative counters and per-phase timings.
fn formatTensorfoldJson(
    a: std.mem.Allocator,
    used_drafts: bool,
    tok_sha256: *const [64]u8,
    stats: spec_mod.SpecStats,
    draft_ms: f64,
    verify_ms: f64,
    ingest_ms: f64,
    sample_mode: []const u8,
) ![]u8 {
    return std.fmt.allocPrint(
        a,
        "\"tensorfold\":{{\"drafts\":{},\"token_sha\":\"{s}\",\"token_sha256\":\"{s}\",\"speculative\":{{\"rounds\":{d},\"drafted\":{d},\"accepted\":{d},\"drafts_proposed\":{d},\"drafts_accepted\":{d},\"tokens_per_round\":{d:.2},\"draft_ms\":{d:.3},\"verify_ms\":{d:.3},\"ingest_ms\":{d:.3},\"draft_sample_mode\":\"{s}\"}}}}",
        .{
            used_drafts,
            tok_sha256[0..12],
            tok_sha256,
            stats.rounds,
            stats.drafts_proposed,
            stats.drafts_accepted,
            stats.drafts_proposed,
            stats.drafts_accepted,
            stats.avgTokensPerRound(),
            draft_ms,
            verify_ms,
            ingest_ms,
            sample_mode,
        },
    );
}

pub const Methods = struct {
    pub fn handleCompletion(self: *ServerEngine, fd: c_int, body: []const u8, is_chat: bool) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, body, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return sendError(fd, 400, "invalid_request_error", "request body must be a JSON object");
        const obj = parsed.value.object;
        if (self.qwen4) |q| {
            if (qwen4.check(obj, self.model_name, is_chat)) |refusal|
                return sendError(fd, refusal.status, if (refusal.status == 404) "model_not_found" else "invalid_request_error", refusal.message);
            if (!q.available(q.ctx)) return sendError(fd, 503, "engine_unavailable", "Qwen4 inference is unavailable");
        }

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 256));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = self.default_thinking;
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", self.default_thinking);
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0;
        const draft_disabled = if (obj.get("draft")) |dv| (dv == .bool and !dv.bool) else false;
        const allow_draft = !draft_disabled;
        var req_draft_sample_mode: ?ergo_dspark_mod.DraftSampleMode = null;
        if (obj.get("draft_sample_mode")) |mv| {
            if (mv != .string) return sendError(fd, 400, "invalid_request_error", "draft_sample_mode must be 'argmax' or 'crn'");
            req_draft_sample_mode = ergo_dspark_mod.parseDraftSampleMode(mv.string) catch
                return sendError(fd, 400, "invalid_request_error", "invalid draft_sample_mode (expected 'argmax' or 'crn')");
        }

        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(@min(getJsonUsize(obj, "top_k", 0), std.math.maxInt(u32))),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const stop_matcher = StopMatcher.parse(obj);

        var all_vis_embs: std.ArrayList(u16) = .empty;
        defer all_vis_embs.deinit(self.a);
        var has_images = false;

        const prompt_ids: []u32 = if (self.qwen4) |q| q.encode(q.ctx, self.a, qwen4.prompt(obj, is_chat, enable_thinking)) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.MissingChatTemplate => return sendError(fd, 400, "invalid_request_error", "Qwen4 chat requires a chat template"),
            else => return sendError(fd, 400, "invalid_request_error", "unable to encode the Qwen4 text request"),
        } else if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse return sendJson(fd, 400, "{\"error\":\"missing messages\"}");
            // Check if any message contains multimodal content arrays with image_url/image parts
            for (msgs_val.array.items) |item| {
                if (item.object.get("content")) |cv| {
                    if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part == .object) {
                                const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                                if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                    has_images = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!has_images) {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
                defer self.a.free(msgs);
                var tmp_strs: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_strs.items) |s| self.a.free(s);
                    tmp_strs.deinit(self.a);
                }
                for (msgs_val.array.items, 0..) |item, i| {
                    const mo = item.object;
                    const role = mo.get("role").?.string;
                    var content: []const u8 = "";
                    if (mo.get("content")) |cv| {
                        if (cv == .string) {
                            content = cv.string;
                        } else if (cv == .array) {
                            var txt_acc: std.ArrayList(u8) = .empty;
                            errdefer txt_acc.deinit(self.a);
                            for (cv.array.items) |part| {
                                if (part == .object) {
                                    if (part.object.get("text")) |tv| {
                                        if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                                    }
                                }
                            }
                            const owned = try txt_acc.toOwnedSlice(self.a);
                            try tmp_strs.append(self.a, owned);
                            content = owned;
                        }
                    }
                    msgs[i] = .{ .role = role, .content = content };
                }
                const rendered = try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
                defer self.a.free(rendered);
                break :blk try self.tok.encode(self.a, rendered);
            }

            // Multimodal chat prompt construction (Qwen3.5-VL & Gemma 3-VL)
            const ve = self.vision orelse return sendError(fd, 400, "invalid_request_error", "model does not include a vision encoder");
            var ids_acc: std.ArrayList(u32) = .empty;
            errdefer ids_acc.deinit(self.a);
            const is_gemma = (ve.c.kind == .gemma3_siglip);
            if (is_gemma) {
                const bos = try self.tok.encode(self.a, "<bos>");
                defer self.a.free(bos);
                try ids_acc.appendSlice(self.a, bos);
            }
            for (msgs_val.array.items) |item| {
                const mo = item.object;
                const role = mo.get("role").?.string;
                const hdr = if (is_gemma)
                    try std.fmt.allocPrint(self.a, "<start_of_turn>{s}\n", .{if (std.mem.eql(u8, role, "assistant")) "model" else role})
                else
                    try std.fmt.allocPrint(self.a, "<|im_start|>{s}\n", .{role});
                defer self.a.free(hdr);
                const h_ids = try self.tok.encode(self.a, hdr);
                defer self.a.free(h_ids);
                try ids_acc.appendSlice(self.a, h_ids);

                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        const t_ids = try self.tok.encode(self.a, cv.string);
                        defer self.a.free(t_ids);
                        try ids_acc.appendSlice(self.a, t_ids);
                    } else if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part != .object) continue;
                            const po = part.object;
                            const pt = if (po.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                            if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                var url_opt: ?[]const u8 = null;
                                if (po.get("image_url")) |iu| {
                                    if (iu == .object) {
                                        if (iu.object.get("url")) |uv| if (uv == .string) {
                                            url_opt = uv.string;
                                        };
                                    } else if (iu == .string) {
                                        url_opt = iu.string;
                                    }
                                } else if (po.get("image")) |iv| {
                                    if (iv == .string) url_opt = iv.string;
                                }
                                if (url_opt) |url| {
                                    const enc_img = try ve.encodeImage(self.a, url);
                                    defer enc_img.deinit(self.a);
                                    try all_vis_embs.appendSlice(self.a, enc_img.embs);
                                    try ids_acc.append(self.a, ve.c.vision_start_token_id);
                                    for (0..enc_img.num_tokens) |_| try ids_acc.append(self.a, ve.c.image_token_id);
                                    try ids_acc.append(self.a, ve.c.vision_end_token_id);
                                }
                            } else if (po.get("text")) |tv| {
                                if (tv == .string and tv.string.len > 0) {
                                    const t_ids = try self.tok.encode(self.a, tv.string);
                                    defer self.a.free(t_ids);
                                    try ids_acc.appendSlice(self.a, t_ids);
                                }
                            }
                        }
                    }
                }
                const ftr = if (is_gemma) "<end_of_turn>\n" else "<|im_end|>\n";
                const f_ids = try self.tok.encode(self.a, ftr);
                defer self.a.free(f_ids);
                try ids_acc.appendSlice(self.a, f_ids);
            }
            const gen_hdr = if (is_gemma)
                "<start_of_turn>model\n"
            else if (enable_thinking)
                "<|im_start|>assistant\n<think>\n"
            else
                "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            const g_ids = try self.tok.encode(self.a, gen_hdr);
            defer self.a.free(g_ids);
            try ids_acc.appendSlice(self.a, g_ids);
            break :blk try ids_acc.toOwnedSlice(self.a);
        } else blk: {
            const p = obj.get("prompt") orelse return sendError(fd, 400, "invalid_request_error", "missing prompt");
            if (p == .array) {
                break :blk parsePromptTokenArray(self.a, p.array.items, self.model.?.c.vocab_size) catch |err| switch (err) {
                    error.InvalidTokenId => return sendError(fd, 400, "invalid_request_error", "invalid token id in prompt array"),
                    else => return err,
                };
            }
            if (p != .string) return sendError(fd, 400, "invalid_request_error", "prompt must be string or token_id array");
            break :blk try self.tok.encode(self.a, p.string);
        };
        defer self.a.free(prompt_ids);

        if (prompt_ids.len == 0) {
            sendError(fd, 400, "invalid_request_error", "empty prompt");
            return;
        }
        if (prompt_ids.len >= self.maxContext()) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, self.maxContext() });
            defer self.a.free(msg);
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, self.maxContext()) - prompt_ids.len;
        const max_tokens_clamped: usize = @min(max_tokens, avail_tokens);

        const SseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            stops: StopMatcher,
            pending: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,

            fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                if (text.len == 0) return;
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                if (s.is_chat) {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
                } else {
                    buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, s.model_name) catch return;
                    buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
                    appendJsonEscaped(s.a, &buf, text) catch return;
                    buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n") catch return;
                }
                if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
            }

            fn emit(raw: ?*anyopaque, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return;
                const piece = s.tok.decodeToken(tok_id);
                if (s.stops.count == 0) {
                    s.writeDelta(piece);
                    return;
                }
                s.pending.appendSlice(s.a, piece) catch return;
                if (s.stops.findEarliest(s.pending.items)) |pos| {
                    s.writeDelta(s.pending.items[0..pos]);
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return;
                }
                const hold = s.stops.max_len - 1;
                if (s.pending.items.len > hold) {
                    const flush_n = s.pending.items.len - hold;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
                    s.pending.items.len = hold;
                }
            }

            fn flushRemainder(s: *@This()) void {
                if (!s.hit_stop and s.pending.items.len > 0) {
                    s.writeDelta(s.pending.items);
                    s.pending.clearRetainingCapacity();
                }
            }

            fn shouldStop(raw: ?*anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                return s.hit_stop;
            }
        };

        var sse_ctx = SseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .model_name = self.model_name, .is_chat = is_chat, .stops = stop_matcher };
        defer sse_ctx.deinit();
        if (stream) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(self.a);
        const cb: ?*const fn (?*anyopaque, u32) void = if (stream) SseCtx.emit else null;

        var stats = spec_mod.SpecStats{};
        var cached_tokens: usize = 0;
        var hit_stop_seq = false;
        var draft_ms: f64 = 0.0;
        var verify_ms: f64 = 0.0;
        var ingest_ms: f64 = 0.0;
        var active_sample_mode: []const u8 = "none";

        // Fast Ergo-dspark path supporting greedy T=0, exact-sequence T>0 (argmax/crn), and HybridPrefixCache.
        const ran_ergo_dspark = (self.qwen4 == null and allow_draft and self.ergo_dspark_dec != null and !has_images and !has_penalties);
        if (ran_ergo_dspark) {
            const ed = self.ergo_dspark_dec.?;
            const prev_mode = ed.draft_sample_mode;
            if (req_draft_sample_mode) |rm| ed.draft_sample_mode = rm;
            defer ed.draft_sample_mode = prev_mode;
            active_sample_mode = ed.draft_sample_mode.name();
            const need_logits = (sampling.temperature > 1e-6);
            const NonStreamStop = struct {
                a: std.mem.Allocator,
                tok: *Tokenizer,
                stops: StopMatcher,
                buf: std.ArrayList(u8) = .empty,
                hit: bool = false,
                fn onTok(raw: ?*anyopaque, tid: u32) void {
                    const ns: *@This() = @ptrCast(@alignCast(raw.?));
                    if (ns.hit) return;
                    ns.buf.appendSlice(ns.a, ns.tok.decodeToken(tid)) catch return;
                    if (ns.stops.findEarliest(ns.buf.items) != null) ns.hit = true;
                }
                fn stopped(raw: ?*anyopaque) bool {
                    const ns: *@This() = @ptrCast(@alignCast(raw.?));
                    return ns.hit;
                }
            };
            var ns = NonStreamStop{ .a = self.a, .tok = self.tok, .stops = stop_matcher };
            defer ns.buf.deinit(self.a);
            const tok_cb: ?*const fn (?*anyopaque, u32) void = if (stream) cb else if (stop_matcher.count > 0) NonStreamStop.onTok else null;
            const stop_cb: ?*const fn (?*anyopaque) bool = if (stream) SseCtx.shouldStop else if (stop_matcher.count > 0) NonStreamStop.stopped else null;
            const cb_ptr: ?*anyopaque = if (stream) @ptrCast(&sse_ctx) else if (stop_matcher.count > 0) @ptrCast(&ns) else null;

            if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, ed.effectivePrefillChunk(), need_logits);
                cached_tokens = pr.cached_tokens;
                ed.last_prefill_ms = pr.restore_ms + pr.prefill_ms;
                stats = try ed.generateFromPrefilled(pr.next_tok, prompt_ids.len > 0, max_tokens_clamped, true, sampling, &out_ids, self.a, tok_cb, stop_cb, cb_ptr);
                const committed = @min(ed.last_committed_gen, out_ids.items.len);
                if (committed > 0) try pc.commitGenerated(out_ids.items[0..committed], ed.last_committed_next_tok);
            } else {
                stats = try ed.generateWithStop(prompt_ids, max_tokens_clamped, true, sampling, &out_ids, self.a, tok_cb, stop_cb, cb_ptr);
            }
            draft_ms = ed.last_draft_ms_sum;
            verify_ms = ed.last_verify_ms_sum;
            ingest_ms = ed.last_ingest_ms_sum;
            if ((stream and sse_ctx.hit_stop) or (!stream and ns.hit)) hit_stop_seq = true;
        }

        // Use token-by-token loop when drafting is disabled or images, stops, penalties, Nemotron-H, or sampling apply.
        const use_direct_loop = self.qwen4 == null and (!allow_draft or has_images or (self.model.?.c.arch == .nemotron_h) or (self.model.?.c.arch == .ergo) or has_penalties or (stop_matcher.count > 0) or
            (sampling.temperature > 1e-6 and self.cross_dec == null));
        const used_drafts = ran_ergo_dspark or (self.qwen4 == null and !use_direct_loop);

        if (self.qwen4) |q| {
            var sink: qwen4.Sink = .{ .a = self.a, .out = &out_ids, .emit = cb, .ctx = &sse_ctx };
            stats = try q.generate(q.ctx, prompt_ids, max_tokens_clamped, &sink);
        } else if (ran_ergo_dspark) {
            // Completed via ErgoDsparkDecoder above.
        } else if (!use_direct_loop and sampling.temperature <= 1e-6) {
            if (self.dflash_dec) |dd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try dd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.cross_dec) |cd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try cd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, false);
                cached_tokens = pr.cached_tokens;
                stats = try self.copy_dec.generateFromPrefilled(self.model.?, prompt_ids, pr.next_tok, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
                const committed = @min(self.copy_dec.last_committed_gen, out_ids.items.len);
                if (committed > 0) try pc.commitGenerated(out_ids.items[0..committed], self.copy_dec.last_committed_next_tok);
            } else {
                self.model.?.reset();
                stats = try self.copy_dec.generate(self.model.?, prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            }
        } else if (!use_direct_loop and self.cross_dec != null) {
            if (self.prefix_cache) |*pc| pc.invalidate();
            stats = try self.cross_dec.?.generateSampled(prompt_ids, max_tokens_clamped, true, sampling, &out_ids, self.a, cb, &sse_ctx);
        } else {
            // Direct prefill + token loop supporting penalties, stop sequences, sampling, Nemotron-H, and prefix cache!
            var rng = samp_mod.Rng.init(sampling.seed);
            const need_logits = (sampling.temperature > 1e-6) or has_penalties;
            var counts = std.AutoHashMap(u32, u32).init(self.a);
            defer counts.deinit();
            if (has_penalties) {
                for (prompt_ids) |pid| {
                    const gop = try counts.getOrPut(pid);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            }

            var next_tok: u32 = 0;
            if (has_images) {
                if (self.prefix_cache) |*pc| pc.invalidate();
                self.model.?.reset();
                next_tok = try self.model.?.prefillWithEmbeddings(prompt_ids, all_vis_embs.items, self.vision.?.c.image_token_id, 128);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, need_logits);
                cached_tokens = pr.cached_tokens;
                next_tok = pr.next_tok;
            } else {
                self.model.?.reset();
                next_tok = try self.model.?.prefill(prompt_ids, if (self.model.?.c.arch == .nemotron_h) 64 else 128);
            }
            if (need_logits) {
                next_tok = try self.model.?.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
            }

            var running_text: std.ArrayList(u8) = .empty;
            defer running_text.deinit(self.a);
            var stepped_count: usize = 0;
            var last_greedy_next: ?u32 = null;
            const td0 = nowMs();
            while (stats.tokens_generated < max_tokens_clamped) {
                if (self.model.?.c.isEos(next_tok)) break;
                if (has_penalties) {
                    const gop = try counts.getOrPut(next_tok);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                try out_ids.append(self.a, next_tok);
                if (cb) |f| f(&sse_ctx, next_tok);
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (sse_ctx.hit_stop) {
                    hit_stop_seq = true;
                    break;
                }
                if (!stream and stop_matcher.count > 0) {
                    try running_text.appendSlice(self.a, self.tok.decodeToken(next_tok));
                    if (stop_matcher.findEarliest(running_text.items) != null) {
                        hit_stop_seq = true;
                        break;
                    }
                }
                if (stats.tokens_generated >= max_tokens_clamped) break;
                if (need_logits) {
                    last_greedy_next = try self.model.?.stepWithLogits(next_tok);
                    stepped_count += 1;
                    next_tok = try self.model.?.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
                } else {
                    next_tok = try self.model.?.step(next_tok);
                    last_greedy_next = next_tok;
                    stepped_count += 1;
                }
            }
            stats.decode_ms = nowMs() - td0;
            if (!has_images and stepped_count > 0) {
                if (self.prefix_cache) |*pc| try pc.commitGenerated(out_ids.items[0..stepped_count], last_greedy_next);
            }
        }

        const finish_reason: []const u8 = if (hit_stop_seq or stats.tokens_generated < max_tokens_clamped) "stop" else "length";
        const tok_sha256 = tokenSha256(out_ids.items);
        const tf_meta = try formatTensorfoldJson(self.a, used_drafts, &tok_sha256, stats, draft_ms, verify_ms, ingest_ms, active_sample_mode);
        defer self.a.free(tf_meta);

        if (stream) {
            sse_ctx.flushRemainder();
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            const done_chunk = if (include_usage)
                try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1}}},{s}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason, prompt_ids.len, stats.tokens_generated, prompt_ids.len + stats.tokens_generated, cached_tokens, stats.tokPerSec(), tf_meta,
                })
            else
                try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],{s}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason, tf_meta,
                });
            defer self.a.free(done_chunk);
            _ = writeAll(fd, done_chunk);
            return;
        }

        // Assemble full response text (and trim at first stop sequence if triggered)
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        for (out_ids.items) |tid| try text_buf.appendSlice(self.a, self.tok.decodeToken(tid));
        var final_text = text_buf.items;
        if (stop_matcher.count > 0) {
            if (stop_matcher.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\"},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1},\"tok_per_round\":{d:.2}}},{s}}}", .{
            prompt_ids.len, stats.tokens_generated, prompt_ids.len + stats.tokens_generated, cached_tokens, stats.tokPerSec(), stats.avgTokensPerRound(), tf_meta,
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(fd, 200, json_buf.items);
    }
};
