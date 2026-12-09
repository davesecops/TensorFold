//! Build script for TensorFold `mlx_tf`:
//! Builds the standalone `mlx_tf` CLI/server binary and `libmlxtf.dylib` C ABI shared library.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });
    const force_simd = b.option(bool, "force-simd", "Force Metal 3.1 SIMD fallback in Ergo-dspark tests") orelse false;
    const test_opts = b.addOptions();
    test_opts.addOption(bool, "force_simd", force_simd);

    const shaders_mod = b.createModule(.{
        .root_source_file = b.path("kernels/embed.zig"),
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    exe_mod.linkSystemLibrary("objc", .{});
    exe_mod.linkFramework("Metal", .{});
    exe_mod.linkFramework("Foundation", .{});
    exe_mod.linkFramework("ImageIO", .{});
    exe_mod.linkFramework("CoreGraphics", .{});
    exe_mod.linkFramework("CoreFoundation", .{});

    const exe = b.addExecutable(.{
        .name = "mlx_tf",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const sweep_mod = b.createModule(.{
        .root_source_file = b.path("src/sweep_worker.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    sweep_mod.linkSystemLibrary("objc", .{});
    sweep_mod.linkFramework("Metal", .{});
    sweep_mod.linkFramework("Foundation", .{});
    sweep_mod.linkFramework("ImageIO", .{});
    sweep_mod.linkFramework("CoreGraphics", .{});
    sweep_mod.linkFramework("CoreFoundation", .{});
    const sweep_exe = b.addExecutable(.{
        .name = "mlx_tf_sweep_worker",
        .root_module = sweep_mod,
    });
    const install_sweep = b.addInstallArtifact(sweep_exe, .{});
    b.step("sweep-worker", "Build the persistent JSONL 4-arm temperature-sweep worker").dependOn(&install_sweep.step);

    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    lib_mod.linkSystemLibrary("objc", .{});
    lib_mod.linkFramework("Metal", .{});
    lib_mod.linkFramework("Foundation", .{});
    lib_mod.linkFramework("ImageIO", .{});
    lib_mod.linkFramework("CoreGraphics", .{});
    lib_mod.linkFramework("CoreFoundation", .{});

    const lib = b.addLibrary(.{
        .name = "mlxtf",
        .linkage = .dynamic,
        .root_module = lib_mod,
    });
    b.installArtifact(lib);

    const test_step = b.step("test", "Run unit tests");
    const ergo_ref = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/ergo_ref_test.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    }) }));
    test_step.dependOn(&ergo_ref.step);
    b.step("test-ergo-ref-host", "Ergo's bf16 roundings in its reference math, without Metal").dependOn(&ergo_ref.step);

    const test_tfq5_mod = b.createModule(.{
        .root_source_file = b.path("src/tfq5.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_tfq5_mod.linkSystemLibrary("objc", .{});
    test_tfq5_mod.linkFramework("Metal", .{});
    test_tfq5_mod.linkFramework("Foundation", .{});
    const test_tfq5 = b.addTest(.{ .root_module = test_tfq5_mod });
    test_step.dependOn(&b.addRunArtifact(test_tfq5).step);

    const test_ergo_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
        },
    });
    test_ergo_mod.linkSystemLibrary("objc", .{});
    test_ergo_mod.linkFramework("Metal", .{});
    test_ergo_mod.linkFramework("Foundation", .{});
    const test_ergo = b.addTest(.{ .root_module = test_ergo_mod });
    test_step.dependOn(&b.addRunArtifact(test_ergo).step);

    const test_dspark_mod = b.createModule(.{
        .root_source_file = b.path("src/ergo_dspark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "shaders", .module = shaders_mod },
            .{ .name = "test_options", .module = test_opts.createModule() },
        },
    });
    test_dspark_mod.linkSystemLibrary("objc", .{});
    test_dspark_mod.linkFramework("Metal", .{});
    test_dspark_mod.linkFramework("Foundation", .{});
    test_dspark_mod.linkFramework("ImageIO", .{});
    test_dspark_mod.linkFramework("CoreGraphics", .{});
    test_dspark_mod.linkFramework("CoreFoundation", .{});
    const test_dspark = b.addTest(.{ .root_module = test_dspark_mod });
    const run_dspark = b.addRunArtifact(test_dspark);
    if (force_simd) run_dspark.has_side_effects = true;
    test_step.dependOn(&run_dspark.step);
    b.step("test-dspark", "Run Ergo-dspark unit, GPU, and QA regression tests").dependOn(&run_dspark.step);
}
