//! Persistent JSONL sweep worker for fork arms (target-only, fork-argmax, fork-crn).
const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const samp_mod = @import("sampler.zig");
const spec_mod = @import("speculate.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const nowMs = model_mod.nowMs;

extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;

const max_line_bytes: usize = 4 * 1024 * 1024;
const ArmMode = enum { target_only, fork_argmax, fork_crn };

fn writeAllStdout(bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(1, bytes.ptr + off, bytes.len - off);
        if (n < 0) {
            if (std.posix.errno(n) == .INTR) continue;
            break;
        }
        if (n == 0) break;
        off += @intCast(n);
    }
}

fn readLineStdin(a: std.mem.Allocator, out: *std.ArrayList(u8)) !bool {
    out.clearRetainingCapacity();
    var ch: [1]u8 = undefined;
    while (true) {
        const n = read(0, &ch, 1);
        if (n < 0) {
            if (std.posix.errno(n) == .INTR) continue;
            return out.items.len > 0;
        }
        if (n == 0) return out.items.len > 0;
        if (ch[0] == '\n') return true;
        if (ch[0] != '\r') {
            if (out.items.len >= max_line_bytes) return error.LineTooLong;
            try out.append(a, ch[0]);
        }
    }
}

fn tokenSha256(tokens: []const u32) [64]u8 {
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

fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => if (c < 0x20) {
                const esc = try std.fmt.allocPrint(a, "\\u{x:0>4}", .{c});
                defer a.free(esc);
                try out.appendSlice(a, esc);
            } else {
                try out.append(a, c);
            },
        }
    }
    try out.append(a, '"');
}

fn appendU32Array(a: std.mem.Allocator, out: *std.ArrayList(u8), vals: []const u32) !void {
    try out.append(a, '[');
    var buf: [16]u8 = undefined;
    for (vals, 0..) |v, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable);
    }
    try out.append(a, ']');
}

fn parseOptF32(obj: std.json.ObjectMap, key: []const u8, def: f32) !f32 {
    const v = obj.get(key) orelse return def;
    const f: f32 = switch (v) {
        .number_string => |s| std.fmt.parseFloat(f32, s) catch return error.InvalidFloat,
        .float => |fl| @floatCast(fl),
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidFloat,
    };
    if (!std.math.isFinite(f)) return error.InvalidFloat;
    return f;
}

fn parseOptU64(obj: std.json.ObjectMap, key: []const u8, def: u64) !u64 {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .number_string => |s| std.fmt.parseUnsigned(u64, s, 10) catch return error.InvalidUnsignedInt,
        .integer => |i| if (i >= 0) @intCast(i) else return error.InvalidUnsignedInt,
        else => return error.InvalidUnsignedInt,
    };
}

fn parseU32Item(v: std.json.Value) !u32 {
    return switch (v) {
        .number_string => |s| std.fmt.parseUnsigned(u32, s, 10) catch return error.InvalidTokenId,
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else return error.InvalidTokenId,
        else => return error.InvalidTokenId,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, def: bool) bool {
    const v = obj.get(key) orelse return def;
    return if (v == .bool) v.bool else def;
}

fn emitErrJson(a: std.mem.Allocator, key: []const u8, err: anyerror) void {
    const msg = std.fmt.allocPrint(a, "{{\"{s}\":false,\"error\":\"{s}\"}}\n", .{ key, @errorName(err) }) catch return;
    defer a.free(msg);
    writeAllStdout(msg);
}

fn parseMode(s: []const u8) !ArmMode {
    if (std.mem.eql(u8, s, "target-only")) return .target_only;
    if (std.mem.eql(u8, s, "fork-argmax")) return .fork_argmax;
    if (std.mem.eql(u8, s, "fork-crn")) return .fork_crn;
    return error.InvalidArmMode;
}

fn handleTokenize(a: std.mem.Allocator, tok: *Tokenizer, obj: std.json.ObjectMap) !void {
    const p_val = obj.get("prompt") orelse {
        emitErrJson(a, "ok", error.MissingPrompt);
        return;
    };
    if (p_val != .string) {
        emitErrJson(a, "ok", error.InvalidPrompt);
        return;
    }
    const use_chat = jsonBool(obj, "use_chat", true);
    const think = jsonBool(obj, "think", false);
    const text = if (use_chat)
        (tok.formatChat(a, p_val.string, think) catch |err| {
            emitErrJson(a, "ok", err);
            return;
        })
    else
        try a.dupe(u8, p_val.string);
    defer a.free(text);
    const ids = tok.encode(a, text) catch |err| {
        emitErrJson(a, "ok", err);
        return;
    };
    defer a.free(ids);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"ok\":true,\"prompt_token_ids\":");
    try appendU32Array(a, &out, ids);
    const tail = try std.fmt.allocPrint(a, ",\"prompt_tokens\":{d}}}\n", .{ids.len});
    defer a.free(tail);
    try out.appendSlice(a, tail);
    writeAllStdout(out.items);
}

pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.smp_allocator;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var mode: ArmMode = .target_only;
    var model_dir: ?[]const u8 = null;
    var draft_dir: ?[]const u8 = null;
    var draft_quant: ergo_dspark_mod.DraftQuant = .bf16;
    var max_context: u32 = 8192;
    var force_simd = false;
    var tokenize_only = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--mode")) {
            if (i + 1 >= args.len) return 2;
            i += 1;
            mode = parseMode(args[i]) catch {
                std.debug.print("Error: invalid --mode '{s}'\n", .{args[i]});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--model")) {
            if (i + 1 >= args.len) return 2;
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--draft")) {
            if (i + 1 >= args.len) return 2;
            i += 1;
            draft_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--draft-quant")) {
            if (i + 1 >= args.len) return 2;
            i += 1;
            draft_quant = ergo_dspark_mod.parseDraftQuant(args[i]) catch {
                std.debug.print("Error: invalid --draft-quant '{s}'\n", .{args[i]});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--max-context")) {
            if (i + 1 >= args.len) return 2;
            i += 1;
            max_context = std.fmt.parseInt(u32, args[i], 10) catch return 2;
        } else if (std.mem.eql(u8, arg, "--force-simd")) {
            force_simd = true;
        } else if (std.mem.eql(u8, arg, "--tokenize-only")) {
            tokenize_only = true;
        } else {
            std.debug.print("Error: unknown flag '{s}'\n", .{arg});
            return 2;
        }
    }

    const mdir = model_dir orelse {
        std.debug.print("usage: mlx_tf_sweep_worker --mode target-only|fork-argmax|fork-crn --model DIR [--draft DIR] [--draft-quant bf16|qk4] [--max-context N] [--force-simd] [--tokenize-only]\n", .{});
        return 2;
    };
    if (!tokenize_only and mode != .target_only and draft_dir == null) {
        std.debug.print("Error: --draft is required for mode {s}\n", .{@tagName(mode)});
        return 2;
    }

    var tok = Tokenizer.load(a, mdir) catch |err| {
        emitErrJson(a, "ready", err);
        return 1;
    };
    defer tok.deinit();

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(a);

    if (tokenize_only) {
        writeAllStdout("{\"ready\":true,\"tokenize_only\":true}\n");
        while (readLineStdin(a, &line_buf) catch |err| {
            emitErrJson(a, "ok", err);
            return 1;
        }) {
            if (line_buf.items.len == 0) continue;
            const parsed = std.json.parseFromSlice(std.json.Value, a, line_buf.items, .{}) catch |err| {
                emitErrJson(a, "ok", err);
                continue;
            };
            defer parsed.deinit();
            if (parsed.value != .object) {
                emitErrJson(a, "ok", error.InvalidRequest);
                continue;
            }
            const obj = parsed.value.object;
            const cmd_val = obj.get("cmd") orelse {
                emitErrJson(a, "ok", error.MissingCmd);
                continue;
            };
            if (cmd_val != .string) {
                emitErrJson(a, "ok", error.InvalidCmd);
                continue;
            }
            if (std.mem.eql(u8, cmd_val.string, "quit")) break;
            if (std.mem.eql(u8, cmd_val.string, "tokenize")) {
                try handleTokenize(a, &tok, obj);
            } else {
                emitErrJson(a, "ok", error.TokenizeOnlyMode);
            }
        }
        return 0;
    }

    const t0 = nowMs();
    var ctx = mtl.Context.init(1024) catch |err| {
        emitErrJson(a, "ready", err);
        return 1;
    };
    defer ctx.deinit();
    if (force_simd) ctx.force_simd = true;

    var m = Model.init(a, &ctx, mdir, .{ .max_context = max_context, .capture_taps = (mode != .target_only) }) catch |err| {
        emitErrJson(a, "ready", err);
        return 1;
    };
    defer m.deinit();

    var dr: ?ergo_dspark_mod.ErgoDsparkDrafter = null;
    var dec: ?ergo_dspark_mod.ErgoDsparkDecoder = null;
    defer {
        if (dec) |*d| d.deinit();
        if (dr) |*d| d.deinit();
    }
    var draft_bytes: usize = 0;
    if (mode != .target_only) {
        dr = ergo_dspark_mod.ErgoDsparkDrafter.initWithOptions(a, &ctx, draft_dir.?, max_context, .{ .quant = draft_quant }) catch |err| {
            emitErrJson(a, "ready", err);
            return 1;
        };
        draft_bytes = dr.?.total_weight_bytes;
        dec = ergo_dspark_mod.ErgoDsparkDecoder.init(a, &m, &dr.?) catch |err| {
            emitErrJson(a, "ready", err);
            return 1;
        };
    }

    const load_ms = nowMs() - t0;
    {
        var ready_buf: std.ArrayList(u8) = .empty;
        defer ready_buf.deinit(a);
        try ready_buf.appendSlice(a, "{\"ready\":true,\"device\":");
        try appendJsonStr(a, &ready_buf, ctx.deviceName());
        const tail = try std.fmt.allocPrint(
            a,
            ",\"m5_tensor_ops\":{},\"force_simd\":{},\"max_context\":{d},\"load_ms\":{d:.3},\"target_weight_bytes\":{d},\"draft_weight_bytes\":{d}}}\n",
            .{ ctx.has_tensor_ops, ctx.force_simd, m.max_context, load_ms, m.w.total_bytes, draft_bytes },
        );
        defer a.free(tail);
        try ready_buf.appendSlice(a, tail);
        writeAllStdout(ready_buf.items);
    }

    while (readLineStdin(a, &line_buf) catch |err| {
        emitErrJson(a, "ok", err);
        return 1;
    }) {
        if (line_buf.items.len == 0) continue;
        const parsed = std.json.parseFromSlice(std.json.Value, a, line_buf.items, .{ .parse_numbers = false }) catch |err| {
            emitErrJson(a, "ok", err);
            continue;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            emitErrJson(a, "ok", error.InvalidRequest);
            continue;
        }
        const obj = parsed.value.object;
        const cmd_val = obj.get("cmd") orelse {
            emitErrJson(a, "ok", error.MissingCmd);
            continue;
        };
        if (cmd_val != .string) {
            emitErrJson(a, "ok", error.InvalidCmd);
            continue;
        }
        const cmd = cmd_val.string;
        if (std.mem.eql(u8, cmd, "quit")) break;
        if (std.mem.eql(u8, cmd, "tokenize")) {
            try handleTokenize(a, &tok, obj);
            continue;
        }
        if (!std.mem.eql(u8, cmd, "run")) {
            emitErrJson(a, "ok", error.UnknownCmd);
            continue;
        }

        const pids_val = obj.get("prompt_token_ids") orelse {
            emitErrJson(a, "ok", error.MissingPromptTokenIds);
            continue;
        };
        if (pids_val != .array or pids_val.array.items.len == 0) {
            emitErrJson(a, "ok", error.InvalidPromptTokenIds);
            continue;
        }
        const prompt_ids = try a.alloc(u32, pids_val.array.items.len);
        defer a.free(prompt_ids);
        var bad_id = false;
        for (pids_val.array.items, 0..) |it, idx| {
            const tid = parseU32Item(it) catch {
                bad_id = true;
                break;
            };
            if (tid >= m.c.vocab_size) {
                bad_id = true;
                break;
            }
            prompt_ids[idx] = tid;
        }
        if (bad_id) {
            emitErrJson(a, "ok", error.InvalidTokenId);
            continue;
        }
        if (prompt_ids.len >= m.max_context) {
            emitErrJson(a, "ok", error.PromptTooLong);
            continue;
        }

        const raw_max = parseOptU64(obj, "max_tokens", 128) catch {
            emitErrJson(a, "ok", error.InvalidMaxTokens);
            continue;
        };
        if (raw_max > std.math.maxInt(usize)) {
            emitErrJson(a, "ok", error.InvalidMaxTokens);
            continue;
        }
        const req_max: usize = @intCast(raw_max);
        const max_toks = @min(req_max, @as(usize, m.max_context) - prompt_ids.len);
        const stop_on_eos = jsonBool(obj, "stop_on_eos", true);
        const conf_thresh = parseOptF32(obj, "conf_thresh", 0.0) catch {
            emitErrJson(a, "ok", error.InvalidConfThresh);
            continue;
        };
        if (conf_thresh < 0.0 or conf_thresh > 1.0) {
            emitErrJson(a, "ok", error.InvalidConfThresh);
            continue;
        }
        const raw_top_k = parseOptU64(obj, "top_k", 0) catch {
            emitErrJson(a, "ok", error.InvalidTopK);
            continue;
        };
        if (raw_top_k > std.math.maxInt(u32)) {
            emitErrJson(a, "ok", error.InvalidTopK);
            continue;
        }
        const top_k: u32 = @intCast(raw_top_k);
        const temperature = parseOptF32(obj, "temperature", 0.0) catch {
            emitErrJson(a, "ok", error.InvalidTemperature);
            continue;
        };
        const top_p = parseOptF32(obj, "top_p", 1.0) catch {
            emitErrJson(a, "ok", error.InvalidTopP);
            continue;
        };
        const min_p = parseOptF32(obj, "min_p", 0.0) catch {
            emitErrJson(a, "ok", error.InvalidMinP);
            continue;
        };
        const seed = parseOptU64(obj, "seed", 42) catch {
            emitErrJson(a, "ok", error.InvalidSeed);
            continue;
        };
        const sp = samp_mod.SamplingParams{
            .temperature = temperature,
            .top_p = top_p,
            .top_k = top_k,
            .min_p = min_p,
            .seed = seed,
        };

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(a);
        var stats = spec_mod.SpecStats{};
        var prefill_ms: f64 = 0.0;
        var wall_ms: f64 = 0.0;
        var has_phase = false;
        var phase = ergo_dspark_mod.PhaseTimings{};

        if (mode == .target_only) {
            const tw0 = nowMs();
            m.reset();
            var rng = samp_mod.Rng.init(sp.seed);
            const tp0 = nowMs();
            var next_tok = m.prefill(prompt_ids, 128) catch |err| {
                emitErrJson(a, "ok", err);
                continue;
            };
            if (!sp.isGreedy()) {
                next_tok = m.sampleRow(0, sp, &rng) catch |err| {
                    emitErrJson(a, "ok", err);
                    continue;
                };
            }
            prefill_ms = nowMs() - tp0;
            const td0 = nowMs();
            var run_err: ?anyerror = null;
            while (stats.tokens_generated < max_toks) {
                if (stop_on_eos and m.c.isEos(next_tok)) break;
                try out_ids.append(a, next_tok);
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (stats.tokens_generated >= max_toks) break;
                if (!sp.isGreedy()) {
                    _ = m.stepWithLogits(next_tok) catch |err| {
                        run_err = err;
                        break;
                    };
                    next_tok = m.sampleRow(0, sp, &rng) catch |err| {
                        run_err = err;
                        break;
                    };
                } else {
                    next_tok = m.step(next_tok) catch |err| {
                        run_err = err;
                        break;
                    };
                }
            }
            if (run_err) |err| {
                emitErrJson(a, "ok", err);
                continue;
            }
            stats.decode_ms = nowMs() - td0;
            wall_ms = nowMs() - tw0;
        } else {
            const ed = &dec.?;
            ed.draft_sample_mode = if (mode == .fork_crn) .crn else .argmax;
            ed.draft_conf_thresh = conf_thresh;
            const tw0 = nowMs();
            stats = ed.generate(prompt_ids, max_toks, stop_on_eos, sp, &out_ids, a, null, null) catch |err| {
                emitErrJson(a, "ok", err);
                continue;
            };
            wall_ms = nowMs() - tw0;
            prefill_ms = ed.last_prefill_ms;
            phase = ed.lastPhaseTimings();
            has_phase = true;
        }

        const sha = tokenSha256(out_ids.items);
        const e2e_tps = if (wall_ms > 0.0) @as(f64, @floatFromInt(stats.tokens_generated)) / (wall_ms / 1e3) else 0.0;
        var resp: std.ArrayList(u8) = .empty;
        defer resp.deinit(a);
        const head = try std.fmt.allocPrint(
            a,
            "{{\"ok\":true,\"seed\":{d},\"max_context\":{d},\"requested_max_tokens\":{d},\"effective_max_tokens\":{d},\"is_greedy\":{},\"conf_truncation_enabled\":{},\"prompt_tokens\":{d},\"completion_tokens\":{d},\"rounds\":{d},\"drafts_accepted\":{d},\"drafts_proposed\":{d},\"prefill_ms\":{d:.4},\"decode_ms\":{d:.4},\"wall_ms\":{d:.4},\"tok_per_sec\":{d:.4},\"e2e_tok_per_sec\":{d:.4},\"token_sha256\":\"{s}\"",
            .{
                sp.seed,
                m.max_context,
                req_max,
                max_toks,
                sp.isGreedy(),
                conf_thresh > 0.0,
                prompt_ids.len,
                stats.tokens_generated,
                stats.rounds,
                stats.drafts_accepted,
                stats.drafts_proposed,
                prefill_ms,
                stats.decode_ms,
                wall_ms,
                stats.tokPerSec(),
                e2e_tps,
                sha,
            },
        );
        defer a.free(head);
        try resp.appendSlice(a, head);
        if (has_phase) {
            const ph = try std.fmt.allocPrint(
                a,
                ",\"draft_ms\":{d:.4},\"verify_ms\":{d:.4},\"ingest_ms\":{d:.4}",
                .{ phase.draft_ms, phase.verify_ms, phase.ingest_ms },
            );
            defer a.free(ph);
            try resp.appendSlice(a, ph);
        } else {
            try resp.appendSlice(a, ",\"draft_ms\":null,\"verify_ms\":null,\"ingest_ms\":null");
        }
        try resp.appendSlice(a, ",\"token_ids\":");
        try appendU32Array(a, &resp, out_ids.items);
        try resp.appendSlice(a, "}\n");
        writeAllStdout(resp.items);
    }

    return 0;
}
