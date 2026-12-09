//! Drafter subcommands: the DFlash check and the target/drafter cross-check.
const main_mod = @import("main.zig");
const cfg_mod = @import("config.zig");
const cross_mod = @import("cross_draft.zig");
const draft_mod = @import("drafter.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const ergo_dspark_verify = @import("ergo_dspark_verify.zig");
const mtl = @import("metal4.zig");
const samp_mod = @import("sampler.zig");
const std = @import("std");
const Model = main_mod.Model;
const Tokenizer = main_mod.Tokenizer;
const nowMs = main_mod.nowMs;

pub fn cmdDflashCheck(a: std.mem.Allocator, ctx: *mtl.Context, target_dir: []const u8, drafter_dir: []const u8) !u8 {
    const t0 = nowMs();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, target_dir, .{ .max_context = 4096, .capture_taps = true });
    defer m.deinit();
    const t_target = nowMs() - t0;

    const td_load0 = nowMs();
    var dr = try draft_mod.Drafter.init(a, ctx, &m, drafter_dir);
    defer dr.deinit();
    const t_draft = nowMs() - td_load0;
    std.debug.print("Loaded 27B ({d:.0} ms) + DFlash2 4-bit ({d:.0} ms) on {s}\n", .{ t_target, t_draft, ctx.deviceName() });

    var dec = try draft_mod.HybridDFlashDecoder.init(a, &dr, 15);
    defer dec.deinit();

    const Case = struct { name: []const u8, prompt: []const u8, max_toks: usize, check_exact: bool };
    const cases = [_]Case{
        .{
            .name = "open_prose",
            .prompt = "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.",
            .max_toks = 96,
            .check_exact = true,
        },
        .{
            .name = "greenfield_code",
            .prompt = "Write a clean, idiomatic TypeScript ring buffer class with push, pop, peek, length, and iterator support.",
            .max_toks = 128,
            .check_exact = false,
        },
        .{
            .name = "copy_passage",
            .prompt = "Repeat the following technical passage word for word without changing a single word or punctuation mark:\n\nModern Apple Silicon GPUs execute matrix multiplications on dedicated hardware tensor units arranged in sixteen-row blocks across forty compute cores. When a language model decodes one token at a time, fifteen of those sixteen hardware rows remain completely idle while the entire weight matrix streams from unified memory. By verifying sixteen to sixty-four candidate tokens simultaneously in a single forward pass, a bare Metal engine converts wasted hardware rows directly into lossless token throughput without altering a single output bit.",
            .max_toks = 110,
            .check_exact = true,
        },
    };

    var all_ok = true;
    for (cases) |cs| {
        const chat = try Tokenizer.formatChatPrompt(a, cs.prompt, false);
        defer a.free(chat);
        const ids = try tok.encode(a, chat);
        defer a.free(ids);

        var spec_ids: std.ArrayList(u32) = .empty;
        defer spec_ids.deinit(a);
        const stats = try dec.generate(ids, cs.max_toks, true, &spec_ids, a, null, null);

        if (cs.check_exact) {
            // Compare against plain c=1 using qk_16 for bit-exact reduction order
            const prev_qmv = Model.use_qmv_1;
            Model.use_qmv_1 = false;
            defer Model.use_qmv_1 = prev_qmv;

            m.reset();
            var ref_ids: std.ArrayList(u32) = .empty;
            defer ref_ids.deinit(a);
            const t_p0 = nowMs();
            var cur = try m.prefill(ids, 128);
            const t_d0 = nowMs();
            if (!m.c.isEos(cur)) {
                try ref_ids.append(a, cur);
                while (ref_ids.items.len < cs.max_toks) {
                    cur = try m.step(cur);
                    if (m.c.isEos(cur)) break;
                    try ref_ids.append(a, cur);
                }
            }
            const ref_ms = nowMs() - t_d0;
            _ = t_p0;
            const ref_tps = @as(f64, @floatFromInt(ref_ids.items.len)) / (ref_ms / 1e3);

            var exact = (ref_ids.items.len == spec_ids.items.len);
            var match_cnt: usize = 0;
            for (0..@min(ref_ids.items.len, spec_ids.items.len)) |k| {
                if (ref_ids.items[k] == spec_ids.items[k]) match_cnt += 1 else exact = false;
            }
            if (!exact) all_ok = false;
            std.debug.print("  [{s:<16}] DFlash2+Copy: {d:6.1} tok/s ({d:.2} tok/rnd, {d} rnds, last draft {d:.2} ms) vs Plain: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
                cs.name,
                stats.tokPerSec(),
                stats.avgTokensPerRound(),
                stats.rounds,
                dr.last_draft_ms,
                ref_tps,
                stats.tokPerSec() / ref_tps,
                match_cnt,
                ref_ids.items.len,
                if (exact) "100% BIT-EXACT" else "DIFF",
            });
        } else {
            std.debug.print("  [{s:<16}] DFlash2+Copy: {d:6.1} tok/s ({d:.2} tok/rnd, {d} rnds, last draft {d:.2} ms, {d} tok)\n", .{
                cs.name,
                stats.tokPerSec(),
                stats.avgTokensPerRound(),
                stats.rounds,
                dr.last_draft_ms,
                stats.tokens_generated,
            });
        }
    }
    return if (all_ok) 0 else 1;
}

pub fn cmdCrossCheck(a: std.mem.Allocator, ctx: *mtl.Context, target_dir: []const u8, draft_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var k_steps: usize = 5;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--k") and i + 1 < rest.len) {
            i += 1;
            k_steps = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var target = try Model.init(a, ctx, target_dir, .{ .max_context = 4096 });
    defer target.deinit();
    const t_target = nowMs() - t0;

    const td0 = nowMs();
    var draft = try Model.init(a, ctx, draft_dir, .{ .max_context = 4096 });
    defer draft.deinit();
    const t_draft = nowMs() - td0;
    std.debug.print("Loaded target ({d:.1} MiB, {d:.0} ms) + draft ({d:.1} MiB, {d:.0} ms) on {s} (K={d})\n", .{
        @as(f64, @floatFromInt(target.w.total_bytes)) / (1024.0 * 1024.0),
        t_target,
        @as(f64, @floatFromInt(draft.w.total_bytes)) / (1024.0 * 1024.0),
        t_draft,
        ctx.deviceName(),
        k_steps,
    });

    var dec = try cross_mod.CrossModelDecoder.init(a, &target, &draft, k_steps);
    defer dec.deinit();

    const Case = struct { name: []const u8, prompt: []const u8, max_toks: usize };
    const cases = [_]Case{
        .{
            .name = "open_prose",
            .prompt = "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.",
            .max_toks = 128,
        },
        .{
            .name = "greenfield_code",
            .prompt = "Write a clean, idiomatic TypeScript ring buffer class with push, pop, peek, length, and iterator support.",
            .max_toks = 128,
        },
        .{
            .name = "copy_passage",
            .prompt = "Repeat the following technical passage word for word without changing a single word or punctuation mark:\n\nModern Apple Silicon GPUs execute matrix multiplications on dedicated hardware tensor units arranged in sixteen-row blocks across forty compute cores. When a language model decodes one token at a time, fifteen of those sixteen hardware rows remain completely idle while the entire weight matrix streams from unified memory. By verifying sixteen to sixty-four candidate tokens simultaneously in a single forward pass, a bare Metal engine converts wasted hardware rows directly into lossless token throughput without altering a single output bit.",
            .max_toks = 110,
        },
    };

    var all_ok = true;
    for (cases) |cs| {
        const chat = try Tokenizer.formatChatPrompt(a, cs.prompt, false);
        defer a.free(chat);
        const ids = try tok.encode(a, chat);
        defer a.free(ids);

        // Warmup first case once
        var spec_ids: std.ArrayList(u32) = .empty;
        defer spec_ids.deinit(a);
        const stats = try dec.generate(ids, cs.max_toks, true, &spec_ids, a, null, null);

        // Plain c=1 reference (with qk_16 for bit-exact fp32 parity verification, plus timed with qmv_1!)
        const prev_qmv = Model.use_qmv_1;
        Model.use_qmv_1 = false;
        target.reset();
        var ref_ids: std.ArrayList(u32) = .empty;
        defer ref_ids.deinit(a);
        var cur = try target.prefill(ids, 128);
        if (!target.c.isEos(cur)) {
            try ref_ids.append(a, cur);
            while (ref_ids.items.len < cs.max_toks) {
                cur = try target.step(cur);
                if (target.c.isEos(cur)) break;
                try ref_ids.append(a, cur);
            }
        }
        Model.use_qmv_1 = prev_qmv;

        // Timed plain c=1 with qmv_1
        target.reset();
        var cur2 = try target.prefill(ids, 128);
        const t_ref0 = nowMs();
        var n_ref: usize = 0;
        if (!target.c.isEos(cur2)) {
            n_ref = 1;
            while (n_ref < cs.max_toks) {
                cur2 = try target.step(cur2);
                if (target.c.isEos(cur2)) break;
                n_ref += 1;
            }
        }
        const ref_ms = nowMs() - t_ref0;
        const ref_tps = @as(f64, @floatFromInt(n_ref)) / (ref_ms / 1e3);

        var exact = (ref_ids.items.len == spec_ids.items.len);
        var match_cnt: usize = 0;
        for (0..@min(ref_ids.items.len, spec_ids.items.len)) |k| {
            if (ref_ids.items[k] == spec_ids.items[k]) match_cnt += 1 else exact = false;
        }
        if (!exact) all_ok = false;

        std.debug.print("  [{s:<16}] CrossDraft: {d:6.1} tok/s ({d:.2} tok/rnd, {d}/{d} acc) vs Plain c=1: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
            cs.name,
            stats.tokPerSec(),
            stats.avgTokensPerRound(),
            stats.drafts_accepted,
            stats.drafts_proposed,
            ref_tps,
            stats.tokPerSec() / ref_tps,
            match_cnt,
            ref_ids.items.len,
            if (exact) "100% BIT-EXACT" else "DIFF",
        });
    }

    // 4. Verify Exact Leviathan/Chen Rejection Sampling Math (200k Monte Carlo TVD) + Live temp=0.7 top_p=0.9 run!
    const tvd = try samp_mod.verifyRejectionExactness(a);
    const samp_prompt = try Tokenizer.formatChatPrompt(a, "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.", false);
    defer a.free(samp_prompt);
    const samp_ids = try tok.encode(a, samp_prompt);
    defer a.free(samp_ids);
    const sp = samp_mod.SamplingParams{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.05, .seed = 42 };
    const s_stats = try dec.generateSampled(samp_ids, 128, true, sp, null, a, null, null);
    std.debug.print("  [rejection_math  ] Leviathan/Chen 200k-draw TVD = {d:.5} ({s})\n", .{ tvd, if (tvd < 0.005) "EXACT PASS" else "FAIL" });
    std.debug.print("  [sampled T=0.7   ] CrossDraft: {d:6.1} tok/s ({d:.2} tok/rnd, {d}/{d} acc, {d} tok)\n", .{
        s_stats.tokPerSec(), s_stats.avgTokensPerRound(), s_stats.drafts_accepted, s_stats.drafts_proposed, s_stats.tokens_generated,
    });
    if (tvd >= 0.005) all_ok = false;

    return if (all_ok) 0 else 1;
}

pub const CliArgResult = enum { unmatched, matched, err };

pub const SelectedBackend = enum {
    ergo_dspark,
    target_only,
    dflash,
    cross_draft,
    vision,

    pub fn label(self: SelectedBackend) []const u8 {
        return switch (self) {
            .ergo_dspark => "ergo-dspark",
            .target_only => "target-only",
            .dflash => "dflash",
            .cross_draft => "cross-draft",
            .vision => "vision",
        };
    }
};

/// Return true when `draft_dir` or `model_dir` routes `--draft` onto Ergo-dspark.
pub fn isErgoDsparkTarget(a: std.mem.Allocator, model_dir: []const u8, draft_dir: ?[]const u8) !bool {
    const ddir = draft_dir orelse return false;
    if (ergo_dspark_mod.DsparkConfig.isDsparkDraftDir(a, ddir)) return true;
    return (try cfg_mod.ModelConfig.load(a, model_dir)).arch == .ergo;
}

pub fn selectGenerateBackend(has_images: bool, has_cross_draft: bool, has_draft: bool, is_dspark_pair: bool, is_greedy: bool) SelectedBackend {
    if (has_images) return .vision;
    if (has_cross_draft) return .cross_draft;
    if (has_draft and is_dspark_pair) return .ergo_dspark;
    if (has_draft and is_greedy) return .dflash;
    return .target_only;
}

pub fn selectServeBackend(has_draft: bool, has_cross_draft: bool, is_dspark_pair: bool) SelectedBackend {
    if (has_draft) return if (is_dspark_pair) .ergo_dspark else .dflash;
    if (has_cross_draft) return .cross_draft;
    return .target_only;
}

pub fn selectBenchBackend(has_draft: bool, is_dspark_pair: bool) SelectedBackend {
    return if (has_draft and is_dspark_pair) .ergo_dspark else .target_only;
}

/// Reject an explicit `--draft-quant` when the selected backend is not Ergo-dspark.
pub fn validateDraftQuantForBackend(opts: ergo_dspark_mod.DsparkDecodeOpts, backend: SelectedBackend) !void {
    if (opts.quant != null and backend != .ergo_dspark) return error.UnsupportedDraftQuantBackend;
}

/// Validate `--draft-quant` against the selected backend, printing an operator diagnostic on failure.
pub fn requireDraftQuantSupported(opts: ergo_dspark_mod.DsparkDecodeOpts, backend: SelectedBackend) bool {
    validateDraftQuantForBackend(opts, backend) catch {
        std.debug.print(
            "Error: --draft-quant '{s}' is only supported with Ergo-dspark (--draft DSPARK); selected backend is {s}\n",
            .{ opts.quant.?.name(), backend.label() },
        );
        return false;
    };
    return true;
}

fn reportDsparkArgError(err: anyerror, args: []const [:0]const u8, idx: usize) void {
    const arg: []const u8 = args[idx];
    switch (err) {
        error.MissingDraftQuant => std.debug.print("Error: --draft-quant requires a value ('bf16' or 'qk4')\n", .{}),
        error.InvalidDraftQuant => {
            const pfx = "--draft-quant=";
            const val: []const u8 = if (std.mem.startsWith(u8, arg, pfx)) arg[pfx.len..] else if (idx + 1 < args.len) args[idx + 1] else "";
            std.debug.print("Error: invalid --draft-quant '{s}' (expected 'bf16' or 'qk4')\n", .{val});
        },
        error.MissingDraftSampleMode => std.debug.print("Error: --draft-sample-mode requires a value ('argmax' or 'crn')\n", .{}),
        error.InvalidDraftSampleMode => {
            const pfx = "--draft-sample-mode=";
            const val: []const u8 = if (std.mem.startsWith(u8, arg, pfx)) arg[pfx.len..] else if (idx + 1 < args.len) args[idx + 1] else "";
            std.debug.print("Error: invalid --draft-sample-mode '{s}' (expected 'argmax' or 'crn')\n", .{val});
        },
        error.InvalidDraftConfThresh => std.debug.print("Error: invalid --draft-conf-thresh (expected finite float in [0.0, 1.0])\n", .{}),
        error.InvalidDraftMaxGamma => std.debug.print("Error: invalid --draft-max-gamma (expected integer in 1..{d})\n", .{ergo_dspark_mod.max_block_size}),
        else => std.debug.print("Error: invalid drafter option '{s}': {}\n", .{ arg, err }),
    }
}

/// Consume an Ergo-dspark CLI option at `args[idx.*]`, reporting invalid values to stderr.
pub fn consumeDsparkCliArg(opts: *ergo_dspark_mod.DsparkDecodeOpts, args: []const [:0]const u8, idx: *usize) CliArgResult {
    const matched = opts.consumeArg(args, idx) catch |err| {
        reportDsparkArgError(err, args, idx.*);
        return .err;
    };
    return if (matched) .matched else .unmatched;
}

pub fn runGenerateErgoDspark(
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    m: *Model,
    tok: *Tokenizer,
    draft_dir: []const u8,
    prompt_ids: []const u32,
    max_tokens: usize,
    max_context: u32,
    sp: samp_mod.SamplingParams,
    draft_opts: ergo_dspark_mod.DsparkDecodeOpts,
    t0: f64,
) !u8 {
    var dr = try ergo_dspark_mod.ErgoDsparkDrafter.initWithOptions(a, ctx, draft_dir, max_context, .{ .quant = draft_opts.resolvedQuant() });
    defer dr.deinit();
    const load_ms = nowMs() - t0;
    var dec = try ergo_dspark_mod.ErgoDsparkDecoder.init(a, m, &dr);
    defer dec.deinit();
    draft_opts.apply(&dec);
    const tp0 = nowMs();
    const stats = try dec.generate(prompt_ids, max_tokens, true, sp, null, a, main_mod.streamTokCb, tok);
    const total_ms = nowMs() - tp0;
    main_mod.writeStdout("\n");
    std.debug.print("==========\nLoad (target+Ergo-dspark): {d:.0} ms | Prompt: {d} tok ({d:.1} tok/s, {d:.2} ms) | Gen: {d} tok ({d:.1} tok/s, rounds={d}, tokens_per_round={d:.2}, drafts_accepted={d}, drafts_proposed={d}, draft_sample_mode={s}, temp={d:.2}, draft_ms={d:.3}, verify_ms={d:.3}, ingest_ms={d:.3}, wall {d:.0} ms)\n", .{
        load_ms,
        prompt_ids.len,
        @as(f64, @floatFromInt(prompt_ids.len)) / @max(dec.last_prefill_ms / 1e3, 1e-6),
        dec.last_prefill_ms,
        stats.tokens_generated,
        stats.tokPerSec(),
        stats.rounds,
        stats.avgTokensPerRound(),
        stats.drafts_accepted,
        stats.drafts_proposed,
        dec.draft_sample_mode.name(),
        sp.temperature,
        dec.last_draft_ms_sum,
        dec.last_verify_ms_sum,
        dec.last_ingest_ms_sum,
        total_ms,
    });
    return 0;
}

pub fn runBenchErgoDspark(
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    m: *Model,
    draft_dir: []const u8,
    prompt: []const u32,
    gen_tokens: usize,
    warmup: usize,
    bench_ctx: u32,
    sp: samp_mod.SamplingParams,
    draft_opts: ergo_dspark_mod.DsparkDecodeOpts,
) !u8 {
    var dr = try ergo_dspark_mod.ErgoDsparkDrafter.initWithOptions(a, ctx, draft_dir, bench_ctx, .{ .quant = draft_opts.resolvedQuant() });
    defer dr.deinit();
    var dec = try ergo_dspark_mod.ErgoDsparkDecoder.init(a, m, &dr);
    defer dec.deinit();
    draft_opts.apply(&dec);

    if (warmup > 0) {
        _ = try dec.generate(prompt, warmup, false, sp, null, a, null, null);
    }
    const stats = try dec.generate(prompt, gen_tokens, false, sp, null, a, null, null);
    std.debug.print("Device : {s} ({d:.1} MiB target + {d:.1} MiB Ergo-dspark {s})\n", .{
        ctx.deviceName(),
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(dr.total_weight_bytes)) / (1024.0 * 1024.0),
        dr.quant.name(),
    });
    std.debug.print("Prefill: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{
        prompt.len, dec.last_prefill_ms, @as(f64, @floatFromInt(prompt.len)) / @max(dec.last_prefill_ms / 1e3, 1e-6),
    });
    std.debug.print("Decode : {d} tok in {d:.2} ms ({d:.1} tok/s, rounds={d}, tokens_per_round={d:.2}, drafts_accepted={d}, drafts_proposed={d}, draft_ms={d:.3}, verify_ms={d:.3}, ingest_ms={d:.3}, draft_sample_mode={s}, temp={d:.2}, conf_thresh={d:.2}, max_gamma={d})\n", .{
        stats.tokens_generated,
        stats.decode_ms,
        stats.tokPerSec(),
        stats.rounds,
        stats.avgTokensPerRound(),
        stats.drafts_accepted,
        stats.drafts_proposed,
        dec.last_draft_ms_sum,
        dec.last_verify_ms_sum,
        dec.last_ingest_ms_sum,
        dec.draft_sample_mode.name(),
        sp.temperature,
        dec.draft_conf_thresh,
        @min(dec.draft_max_gamma, @as(usize, dr.cfg.block_size)),
    });
    return 0;
}

pub fn cmdDsparkCheck(a: std.mem.Allocator, ctx: *mtl.Context, target_dir: []const u8, draft_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var max_toks: usize = 64;
    var max_context: u32 = 4096;
    var draft_opts = ergo_dspark_mod.DsparkDecodeOpts{};

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        switch (consumeDsparkCliArg(&draft_opts, rest, &i)) {
            .matched => continue,
            .err => return 2,
            .unmatched => {},
        }
        if ((std.mem.eql(u8, rest[i], "--max-tokens") or std.mem.eql(u8, rest[i], "-m")) and i + 1 < rest.len) {
            i += 1;
            max_toks = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var target = try Model.init(a, ctx, target_dir, .{ .max_context = max_context, .capture_taps = true });
    defer target.deinit();
    const t_target = nowMs() - t0;

    const td0 = nowMs();
    var drafter = try ergo_dspark_mod.ErgoDsparkDrafter.initWithOptions(a, ctx, draft_dir, max_context, .{ .quant = draft_opts.resolvedQuant() });
    defer drafter.deinit();
    const t_draft = nowMs() - td0;
    std.debug.print("Loaded Ergo ({d:.1} MiB, {d:.0} ms) + Ergo-dspark {s} ({d:.1} MiB, {d:.0} ms, draft_sample_mode={s}) on {s}\n", .{
        @as(f64, @floatFromInt(target.w.total_bytes)) / (1024.0 * 1024.0),
        t_target,
        drafter.quant.name(),
        @as(f64, @floatFromInt(drafter.total_weight_bytes)) / (1024.0 * 1024.0),
        t_draft,
        draft_opts.sample_mode.name(),
        ctx.deviceName(),
    });

    var dec = try ergo_dspark_mod.ErgoDsparkDecoder.init(a, &target, &drafter);
    defer dec.deinit();
    draft_opts.apply(&dec);

    const Case = struct { name: []const u8, prompt: []const u8 };
    const cases = [_]Case{
        .{ .name = "dijkstra_code", .prompt = "Write a clean, self-contained Python implementation of Dijkstra's shortest path algorithm using heapq." },
        .{ .name = "roofline_prose", .prompt = "Explain the roofline model for GPU memory bandwidth versus compute intensity in clear technical terms." },
    };

    var all_ok = true;
    for (cases) |cs| {
        const chat = try tok.formatChat(a, cs.prompt, false);
        defer a.free(chat);
        const ids = try tok.encode(a, chat);
        defer a.free(ids);

        const case_max = @min(max_toks, if (ids.len < target.max_context) @as(usize, target.max_context) - ids.len else 0);
        var spec_ids: std.ArrayList(u32) = .empty;
        defer spec_ids.deinit(a);
        const stats = try dec.generate(ids, case_max, true, .{ .temperature = 0.0 }, &spec_ids, a, null, null);
        const g_phase = dec.lastPhaseTimings();

        target.reset();
        var ref_ids: std.ArrayList(u32) = .empty;
        defer ref_ids.deinit(a);
        var cur = try target.prefill(ids, 128);
        const t_ref0 = nowMs();
        if (case_max > 0 and !target.c.isEos(cur)) {
            try ref_ids.append(a, cur);
            while (ref_ids.items.len < case_max) {
                cur = try target.step(cur);
                if (target.c.isEos(cur)) break;
                try ref_ids.append(a, cur);
            }
        }
        const ref_ms = nowMs() - t_ref0;
        const ref_tps = @as(f64, @floatFromInt(ref_ids.items.len)) / @max(ref_ms / 1e3, 1e-6);

        const cmp = ergo_dspark_verify.compareExactSequence(ref_ids.items, spec_ids.items);
        const status = ergo_dspark_verify.qualifyDsparkCheck(cmp.exact, stats.drafts_proposed);
        if (status != .pass) all_ok = false;

        std.debug.print("  [{s:<14}] Ergo-dspark: {d:6.1} tok/s (rounds={d}, tokens_per_round={d:.2}, drafts_accepted={d}, drafts_proposed={d}, draft_ms={d:.3}, verify_ms={d:.3}, ingest_ms={d:.3}) vs Plain: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
            cs.name,
            stats.tokPerSec(),
            stats.rounds,
            stats.avgTokensPerRound(),
            stats.drafts_accepted,
            stats.drafts_proposed,
            g_phase.draft_ms,
            g_phase.verify_ms,
            g_phase.ingest_ms,
            ref_tps,
            stats.tokPerSec() / @max(ref_tps, 1e-6),
            cmp.matched,
            ref_ids.items.len,
            status.label(),
        });
    }

    const tvd = try samp_mod.verifyRejectionExactness(a);
    const samp_chat = try tok.formatChat(a, cases[1].prompt, false);
    defer a.free(samp_chat);
    const samp_ids = try tok.encode(a, samp_chat);
    defer a.free(samp_ids);
    const samp_max = @min(max_toks, if (samp_ids.len < target.max_context) @as(usize, target.max_context) - samp_ids.len else 0);
    const sp = samp_mod.SamplingParams{ .temperature = 1.0, .top_p = 0.99, .min_p = 0.0, .seed = 42 };
    var spec_samp_ids: std.ArrayList(u32) = .empty;
    defer spec_samp_ids.deinit(a);
    const s_stats = try dec.generate(samp_ids, samp_max, true, sp, &spec_samp_ids, a, null, null);
    const s_phase = dec.lastPhaseTimings();

    target.reset();
    var ref_samp_ids: std.ArrayList(u32) = .empty;
    defer ref_samp_ids.deinit(a);
    var samp_rng = samp_mod.Rng.init(sp.seed);
    _ = try target.prefill(samp_ids, 128);
    var s_cur = try target.sampleRow(0, sp, &samp_rng);
    const ts_ref0 = nowMs();
    if (samp_max > 0 and !target.c.isEos(s_cur)) {
        try ref_samp_ids.append(a, s_cur);
        while (ref_samp_ids.items.len < samp_max) {
            _ = try target.stepWithLogits(s_cur);
            s_cur = try target.sampleRow(0, sp, &samp_rng);
            if (target.c.isEos(s_cur)) break;
            try ref_samp_ids.append(a, s_cur);
        }
    }
    const s_ref_tps = @as(f64, @floatFromInt(ref_samp_ids.items.len)) / @max((nowMs() - ts_ref0) / 1e3, 1e-6);
    const s_cmp = ergo_dspark_verify.compareExactSequence(ref_samp_ids.items, spec_samp_ids.items);
    const s_status = ergo_dspark_verify.qualifyDsparkCheck(s_cmp.exact, s_stats.drafts_proposed);
    if (s_status != .pass) all_ok = false;

    std.debug.print("  [rejection_math] Leviathan/Chen 200k-draw TVD = {d:.5} ({s})\n", .{ tvd, if (tvd < 0.005) "EXACT PASS" else "FAIL" });
    std.debug.print("  [sampled T=1.0 ] Ergo-dspark ({s}): {d:6.1} tok/s (rounds={d}, tokens_per_round={d:.2}, drafts_accepted={d}, drafts_proposed={d}, draft_ms={d:.3}, verify_ms={d:.3}, ingest_ms={d:.3}) vs Plain: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
        dec.draft_sample_mode.name(),
        s_stats.tokPerSec(),
        s_stats.rounds,
        s_stats.avgTokensPerRound(),
        s_stats.drafts_accepted,
        s_stats.drafts_proposed,
        s_phase.draft_ms,
        s_phase.verify_ms,
        s_phase.ingest_ms,
        s_ref_tps,
        s_stats.tokPerSec() / @max(s_ref_tps, 1e-6),
        s_cmp.matched,
        ref_samp_ids.items.len,
        s_status.label(),
    });
    if (tvd >= 0.005) all_ok = false;

    return if (all_ok) 0 else 1;
}
