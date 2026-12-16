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
    const gemm_med_spv = compileZigShader(b, "gemm_med", "src/gpu/kernels/gemm_med.zig");
    const gemm_large_spv = compileZigShader(b, "gemm_large", "src/gpu/kernels/gemm_large.zig");
    const gemm_f16_spv = compileZigShader(b, "gemm_f16", "src/gpu/kernels/gemm_f16.zig");
    const elemwise_spv = compileZigShader(b, "elemwise", "src/gpu/kernels/elemwise.zig");
    const dl_ops_spv = compileZigShader(b, "dl_ops", "src/gpu/kernels/dl_ops.zig");
    const optim_spv = compileZigShader(b, "optim", "src/gpu/kernels/optim.zig");
    const nn_ops_spv = compileZigShader(b, "nn_ops", "src/gpu/kernels/nn_ops.zig");

    // Core library module exposed to downstream Zig packages
    const zoro_mod = b.addModule("zoro", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true, // Enables runtime dlopen("libvulkan.so.1") via std.DynLib
    });
    zoro_mod.addAnonymousImport("gemm_spv", .{ .root_source_file = gemm_spv });
    zoro_mod.addAnonymousImport("gemm_small_spv", .{ .root_source_file = gemm_small_spv });
    zoro_mod.addAnonymousImport("gemm_med_spv", .{ .root_source_file = gemm_med_spv });
    zoro_mod.addAnonymousImport("gemm_large_spv", .{ .root_source_file = gemm_large_spv });
    zoro_mod.addAnonymousImport("gemm_f16_spv", .{ .root_source_file = gemm_f16_spv });
    zoro_mod.addAnonymousImport("elemwise_spv", .{ .root_source_file = elemwise_spv });
    zoro_mod.addAnonymousImport("dl_ops_spv", .{ .root_source_file = dl_ops_spv });
    zoro_mod.addAnonymousImport("optim_spv", .{ .root_source_file = optim_spv });
    zoro_mod.addAnonymousImport("nn_ops_spv", .{ .root_source_file = nn_ops_spv });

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

    // Extended examples: each is opt-in via `zig build check-<name>` / `zig build run-<name>`
    // (or all at once with `zig build examples`) so `zig build` stays fast.
    const extended_examples = [_]struct { name: []const u8, path: []const u8 }{
        // core + context
        .{ .name = "core-tensor", .path = "examples/core_tensor.zig" },
        .{ .name = "core-concat", .path = "examples/core_concat.zig" },
        .{ .name = "core-gather", .path = "examples/core_gather.zig" },
        .{ .name = "core-narrow", .path = "examples/core_narrow.zig" },
        .{ .name = "core-pad", .path = "examples/core_pad.zig" },
        .{ .name = "core-gemm", .path = "examples/core_gemm.zig" },
        .{ .name = "core-ops", .path = "examples/core_ops.zig" },
        .{ .name = "core-quant", .path = "examples/core_quant.zig" },
        .{ .name = "core-pool", .path = "examples/core_pool.zig" },
        .{ .name = "context-demo", .path = "examples/context_demo.zig" },
        // classical ML
        .{ .name = "ml-regression", .path = "examples/ml_regression.zig" },
        .{ .name = "ml-lasso", .path = "examples/ml_lasso.zig" },
        .{ .name = "ml-classification", .path = "examples/ml_classification.zig" },
        .{ .name = "ml-gaussian-nb", .path = "examples/ml_gaussian_nb.zig" },
        .{ .name = "ml-trees", .path = "examples/ml_trees.zig" },
        .{ .name = "ml-clustering", .path = "examples/ml_clustering.zig" },
        .{ .name = "ml-dbscan", .path = "examples/ml_dbscan.zig" },
        .{ .name = "ml-one-hot", .path = "examples/ml_one_hot.zig" },
        .{ .name = "ml-polynomial", .path = "examples/ml_polynomial.zig" },
        .{ .name = "ml-pipeline-cv", .path = "examples/ml_pipeline_cv.zig" },
        .{ .name = "ml-stratified-kfold", .path = "examples/ml_stratified_kfold.zig" },
        .{ .name = "ml-grid-search", .path = "examples/ml_grid_search.zig" },
        .{ .name = "ml-save-model", .path = "examples/ml_save_model.zig" },
        .{ .name = "ml-csv-metrics", .path = "examples/ml_csv_metrics.zig" },
        // deep learning
        .{ .name = "nn-autograd-basics", .path = "examples/nn_autograd_basics.zig" },
        .{ .name = "nn-layers", .path = "examples/nn_layers.zig" },
        .{ .name = "nn-conv1d", .path = "examples/nn_conv1d.zig" },
        .{ .name = "nn-sequential", .path = "examples/nn_sequential.zig" },
        .{ .name = "nn-positional-encoding", .path = "examples/nn_positional_encoding.zig" },
        .{ .name = "nn-embedding-bag", .path = "examples/nn_embedding_bag.zig" },
        .{ .name = "nn-attention", .path = "examples/nn_attention.zig" },
        .{ .name = "nn-cross-attention", .path = "examples/nn_cross_attention.zig" },
        .{ .name = "nn-rnn", .path = "examples/nn_rnn.zig" },
        .{ .name = "nn-lstm", .path = "examples/nn_lstm.zig" },
        .{ .name = "nn-losses", .path = "examples/nn_losses.zig" },
        .{ .name = "nn-optimizers", .path = "examples/nn_optimizers.zig" },
        .{ .name = "nn-optimizer-state", .path = "examples/nn_optimizer_state.zig" },
        .{ .name = "nn-data-io", .path = "examples/nn_data_io.zig" },
        // GPU
        .{ .name = "gpu-graph-train", .path = "examples/gpu_graph_train.zig" },
        .{ .name = "gpu-arena", .path = "examples/gpu_arena.zig" },
        .{ .name = "gpu-gemm-elemwise", .path = "examples/gpu_gemm_elemwise.zig" },
        .{ .name = "gpu-conv2d", .path = "examples/gpu_conv2d.zig" },
        .{ .name = "gpu-embedding", .path = "examples/gpu_embedding.zig" },
        .{ .name = "gpu-layer-norm", .path = "examples/gpu_layer_norm.zig" },
        // end-to-end
        .{ .name = "e2e-iris", .path = "examples/end_to_end_iris.zig" },
        .{ .name = "e2e-mnist-cnn", .path = "examples/end_to_end_mnist_cnn.zig" },
        .{ .name = "e2e-text", .path = "examples/end_to_end_text.zig" },
    };

    const examples_step = b.step("examples", "Compile every extended example");
    for (extended_examples) |ex| {
        const mod = b.createModule(.{
            .root_source_file = b.path(ex.path),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zoro", .module = zoro_mod },
            },
        });
        const exe = b.addExecutable(.{ .name = ex.name, .root_module = mod });
        examples_step.dependOn(&exe.step);

        const check = b.step(b.fmt("check-{s}", .{ex.name}), b.fmt("Compile example {s}", .{ex.name}));
        check.dependOn(&exe.step);

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.addPassthruArgs();
        const run = b.step(b.fmt("run-{s}", .{ex.name}), b.fmt("Run example {s}", .{ex.name}));
        run.dependOn(&run_cmd.step);
    }
}
