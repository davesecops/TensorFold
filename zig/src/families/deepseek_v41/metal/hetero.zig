//! TF-13A: Persistent CPU AMX co-execution worker synchronized with Metal GPU via MTLSharedEvent.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const ane_shared = @import("ane_shared.zig");

pub const HostExpertPtrs = weights.HostExpertPtrs;

pub const HostExl3Mat = extern struct {
    trellis: ?[*]const u8,
    su: ?[*]const u16,
    sv: ?[*]const u16,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
};

pub extern "c" fn tf_dsv41_exl3_partition(
    picks_orig: [*]const u32,
    picks_gpu: [*]u32,
    gate_tab: [*]const HostExl3Mat,
    up_tab: [*]const HostExl3Mat,
    down_tab: [*]const HostExl3Mat,
    R: u32,
    K: u32,
    E: u32,
    cpu_pct: u32,
    cpu_experts_out: [*]u32,
) u32;

pub extern "c" fn tf_dsv41_sme_exl3_experts(
    hq2_bf16: [*]const u16,
    picks_orig: [*]const u32,
    wts_f32: [*]const f32,
    gate_tab: [*]const HostExl3Mat,
    up_tab: [*]const HostExl3Mat,
    down_tab: [*]const HostExl3Mat,
    cpu_experts: [*]const u32,
    n_cpu: u32,
    yr_f32: [*]f32,
    R: u32,
    H: u32,
    W: u32,
    K: u32,
    E: u32,
    swiglu_limit: f32,
) c_int;

extern "c" fn tf_dsv41_amx_experts(
    hq2_bf16: [*]const u16,
    wts_f32: [*]const f32,
    slots: [*]const u32,
    pairs: [*]const u32,
    table: [*]const HostExpertPtrs,
    tiles0: [*]const u32,
    eout_bf16: [*]u16,
    H: u32,
    W: u32,
    topk: u32,
    swiglu_limit: f32,
    striped: u32,
) c_int;

pub const Job = struct {
    striped: bool,
    producer: mtl.CommandBuffer = undefined,
    run_experts: bool = false,
    layer: u32 = 0,
    hq2_bf16: [*]const u16 = undefined,
    sout_bf16: [*]u16 = undefined,
    wts_f32: [*]const f32 = undefined,
    slots: [*]const u32 = undefined,
    pairs: [*]const u32 = undefined,
    table: [*]const HostExpertPtrs = undefined,
    tiles0: [*]const u32 = undefined,
    eout_bf16: [*]u16 = undefined,
    R: u32 = 0,
    H: u32 = 0,
    W: u32 = 0,
    topk: u32 = 0,
    swiglu_limit: f32 = 10.0,
};

pub const Worker = struct {
    allocator: std.mem.Allocator,
    event: mtl.SharedEvent,
    /// Percent of routed expert pairs assigned to CPU AMX/SME2 (0..40).
    cpu_pct: u32,
    ane_pool: ?*ane_shared.Pool,
    /// Shared GPU picks buffer with CPU-offloaded experts masked to 0xFFFFFFFFu (INNOV-42).
    picks_gpu: ?mtl.Buffer = null,
    busy: std.atomic.Value(bool) = .init(false),
    calls: u64 = 0,
    published: std.atomic.Value(u64) = .init(0),
    ring: [16]Job = undefined,
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    /// One producer (the model's prompt runner). Prompt chunks drain before returning.
    pub fn create(device: mtl.Device, layers: []const weights.Layer, first: u32, c: *const @import("dsv41").config.Config) !?*Worker {
        return createFor(device, layers, first, c, true);
    }

    /// Variant that allows disabling CPU AMX routed offload (e.g. Hybrid EXL3 mode with native FP8 ANE shared offload).
    pub fn createFor(device: mtl.Device, layers: []const weights.Layer, first: u32, c: *const @import("dsv41").config.Config, allow_amx: bool) !?*Worker {
        const env = @import("sys").environment;
        const cpu_pct = if (allow_amx) try env.read(u32, "TF_DSV41_CPU_AMX", 0) else 0;
        const use_ane = try env.read(bool, "TF_DSV41_ANE_SHARED", false);
        if (cpu_pct == 0 and !use_ane) return null;
        const builtin = @import("builtin");
        if (comptime builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.UnsupportedPromptHost;
        const ex = @import("experts.zig");
        if (c.hidden != ex.hidden or c.expert_width != ex.width or c.topk != ex.topk or c.experts != ex.experts)
            return error.UnsupportedPromptShape;
        const a = std.heap.page_allocator;
        const pool: ?*ane_shared.Pool = if (use_ane) ane_shared.Pool.init(a, device, layers, first, c) catch |err| blk: {
            std.log.warn("dsv41 ANE unavailable ({t}), using GPU shared expert", .{err});
            break :blk null;
        } else null;
        errdefer if (pool) |ap| ap.deinit();
        if (cpu_pct == 0 and pool == null) return null;
        const w = try a.create(Worker);
        errdefer a.destroy(w);
        const ev = try device.sharedEvent();
        errdefer ev.deinit();
        const picks_gpu: ?mtl.Buffer = if (cpu_pct > 0) try device.buffer(256 * 1024, mtl.ResourceOptions.shared) else null;
        errdefer if (picks_gpu) |b| b.deinit();
        w.* = .{
            .allocator = a,
            .event = ev,
            .cpu_pct = @min(cpu_pct, 40),
            .ane_pool = pool,
            .picks_gpu = picks_gpu,
        };
        w.thread = try std.Thread.spawn(.{}, workLoop, .{w});
        std.log.info("dsv41 prompt AMX {d}%, ANE dies {d}", .{ cpu_pct, if (pool) |ap| ap.num_dies else 0 });
        return w;
    }

    pub fn deinit(w: *Worker) void {
        w.stop.store(true, .release);
        if (w.thread) |t| t.join();
        if (w.picks_gpu) |b| b.deinit();
        if (w.ane_pool) |ap| ap.deinit();
        w.event.deinit();
        w.allocator.destroy(w);
    }

    /// The chunk bounds in-flight jobs to fewer than eight. Commit the producer
    /// before publishing so an encode failure cannot strand an unsignalled job.
    pub fn publish(w: *Worker, job: Job, producer: mtl.CommandBuffer) u64 {
        const t = w.calls;
        w.calls += 1;
        const j = &w.ring[t % w.ring.len];
        j.* = job;
        j.producer = producer;
        w.published.store(t + 1, .release);
        return 2 * t + 2;
    }

    fn workLoop(w: *Worker) void {
        var t: u64 = 0;
        while (true) : (t += 1) {
            const go = 2 * t + 1;
            while (w.published.load(.acquire) <= t) {
                if (w.stop.load(.acquire)) return;
                if (w.event.wait(go, 10)) std.atomic.spinLoopHint();
            }
            const j = w.ring[t % w.ring.len];
            // Even a failed GPU producer or CPU job must release the waiting consumer.
            defer w.event.set(go + 1);
            var polls: u32 = 0;
            const max_polls: u32 = 3000; // 60 s bounded watchdog prevents shutdown deadlock on stuck producer
            while (w.event.value() < go and polls < max_polls) : (polls += 1) {
                if (w.event.wait(go, 20)) break;
                const status = j.producer.status();
                if (status == .@"error") break;
                if (status == .completed) {
                    _ = w.event.wait(go, 100);
                    break;
                }
                if (w.stop.load(.acquire)) break;
            }
            if (w.event.value() < go) {
                std.log.err("dsv41 hetero layer {d}: producer status={t} event={d} want={d} polls={d}", .{ j.layer, j.producer.status(), w.event.value(), go, polls });
                w.failed.store(true, .release);
                continue;
            }
            const started = if (w.ane_pool) |ap| ap.start(j.layer, j.hq2_bf16, j.sout_bf16, j.R) else false;
            if (w.ane_pool != null and !started) {
                std.log.err("dsv41 hetero layer {d}: ane start failed (R={d})", .{ j.layer, j.R });
                w.failed.store(true, .release);
            }
            if (j.run_experts) {
                const rc = tf_dsv41_amx_experts(j.hq2_bf16, j.wts_f32, j.slots, j.pairs, j.table, j.tiles0, j.eout_bf16, j.H, j.W, j.topk, j.swiglu_limit, @intFromBool(j.striped));
                if (rc != 0) {
                    std.log.err("dsv41 hetero layer {d}: amx rc={d}", .{ j.layer, rc });
                    w.failed.store(true, .release);
                }
            }
            if (started and w.ane_pool.?.wait()) {
                std.log.err("dsv41 hetero layer {d}: ane wait failed", .{j.layer});
                w.failed.store(true, .release);
            }
        }
    }
};
