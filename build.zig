const std = @import("std");

/// Compiles a 100% pure-Zig GPU compute kernel directly to Vulkan SPIR-V bytecode using Zig's
/// native SPIR-V backend (`spirv32-vulkan`, zero GLSL / zero external `glslc` compiler!).
fn compileZigShader(b: *std.Build, name: []const u8, src_path: []const u8) std.Build.LazyPath {
    const spirv_target = b.resolveTargetQuery(.{
        .cpu_arch = .spirv32,
        .os_tag = .vulkan,
        .abi = .none,
        .cpu_model = .{ .explicit = &std.Target.spirv.cpu.vulkan_v1_2 },
        .ofmt = .spirv,
    });
    const mod = b.createModule(.{
        .root_source_file = b.path(src_path),
        .target = spirv_target,
        .optimize = .ReleaseFast,
    });
    const obj = b.addObject(.{
        .name = name,
        .root_module = mod,
        .use_llvm = false,
        .use_lld = false,
    });
    return obj.getEmittedBin();
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Internal pure-Zig GPU compute kernels compiled directly to Vulkan SPIR-V
    const gemm_spv = compileZigShader(b, "gemm", "src/gpu/kernels/gemm.zig");
    const gemm_small_spv = compileZigShader(b, "gemm_small", "src/gpu/kernels/gemm_small.zig");
    const elemwise_spv = compileZigShader(b, "elemwise", "src/gpu/kernels/elemwise.zig");
    const dl_ops_spv = compileZigShader(b, "dl_ops", "src/gpu/kernels/dl_ops.zig");
    const optim_spv = compileZigShader(b, "optim", "src/gpu/kernels/optim.zig");

    // Core library module exposed to downstream Zig packages
    const zoro_mod = b.addModule("zoro", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true, // Enables runtime dlopen("libvulkan.so.1") via std.DynLib
    });
    zoro_mod.addAnonymousImport("gemm_spv", .{ .root_source_file = gemm_spv });
    zoro_mod.addAnonymousImport("gemm_small_spv", .{ .root_source_file = gemm_small_spv });
    zoro_mod.addAnonymousImport("elemwise_spv", .{ .root_source_file = elemwise_spv });
    zoro_mod.addAnonymousImport("dl_ops_spv", .{ .root_source_file = dl_ops_spv });
    zoro_mod.addAnonymousImport("optim_spv", .{ .root_source_file = optim_spv });

    // Unit tests (runs both CPU and live pure-Zig Vulkan GPU tests)
    const unit_tests = b.addTest(.{
        .root_module = zoro_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run all zoro unit tests (CPU + pure-Zig GPU)");
    test_step.dependOn(&run_unit_tests.step);

    // Runnable examples
    const examples = [_]struct { name: []const u8, path: []const u8, desc: []const u8 }{
        .{ .name = "ml-demo", .path = "examples/ml_demo.zig", .desc = "Run classical ML showcase" },
        .{ .name = "dl-xor", .path = "examples/dl_xor.zig", .desc = "Run autograd DL XOR demo" },
        .{ .name = "dl-mnist", .path = "examples/dl_mnist.zig", .desc = "Run autograd DL MNIST training (CPU or --gpu)" },
        .{ .name = "dl-transformer", .path = "examples/dl_transformer.zig", .desc = "Run batched 2-block TinyGPT Transformer demo" },
        .{ .name = "gpu-demo", .path = "examples/gpu_demo.zig", .desc = "Run pure-Zig Vulkan GPU compute throughput demo" },
    };

    for (examples) |ex| {
        const mod = b.createModule(.{
            .root_source_file = b.path(ex.path),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zoro", .module = zoro_mod },
            },
        });
        const exe = b.addExecutable(.{
            .name = ex.name,
            .root_module = mod,
        });
        b.installArtifact(exe);

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.addPassthruArgs();
        run_cmd.step.dependOn(b.getInstallStep());

        const step = b.step(ex.name, ex.desc);
        step.dependOn(&run_cmd.step);
    }
}
