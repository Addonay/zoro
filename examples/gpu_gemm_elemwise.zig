//! Raw Vulkan compute primitives: `vk.gemmDevice` (C = A @ B) and `vk.elemwiseDevice`.
//!
//! Both entry points upload/execute/download through owned `GpuBuffer`s and are validated
//! against the CPU BLIS GEMM (`zoro.core.gemm.gemm`) and plain host loops. Skips cleanly
//! when no Vulkan compute device is available.

const std = @import("std");
const zoro = @import("zoro");

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 42 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s}) - skipping\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    const vk = ctx.gpuPtr().?;
    try out.print("device: {s}\n", .{ctx.deviceName()});

    // ------------------------------------------------------------------
    // GEMM: C[M,N] = A[M,K] @ B[K,N]
    // ------------------------------------------------------------------
    const M = 64;
    const K = 48;
    const N = 40;

    const a = try ctx.randUniform(&.{ M, K }, -0.5, 0.5);
    defer ctx.freeTensor(a);
    const b = try ctx.randUniform(&.{ K, N }, -0.5, 0.5);
    defer ctx.freeTensor(b);

    // CPU reference first.
    const c_cpu = try ctx.zeros(&.{ M, N });
    defer ctx.freeTensor(c_cpu);
    zoro.core.gemm.gemm(f32, c_cpu, a, b, ctx.poolPtr());

    // Device buffers: one VkBuffer per tensor, host-visible so upload/download are memcpy.
    var ga = try vk.allocBuffer(M * K);
    defer vk.freeBuffer(&ga);
    var gb = try vk.allocBuffer(K * N);
    defer vk.freeBuffer(&gb);
    var gc = try vk.allocBuffer(M * N);
    defer vk.freeBuffer(&gc);
    ga.upload(a.data);
    gb.upload(b.data);

    // C = A @ B (row strides K / N / N, column stride 1, no accumulate).
    try vk.gemmDevice(gc, ga, gb, M, N, K, K, 1, N, 1, N, false);

    const c_gpu = try ctx.zeros(&.{ M, N });
    defer ctx.freeTensor(c_gpu);
    gc.download(c_gpu.data);

    const gemm_err = maxAbsDiff(c_cpu.data, c_gpu.data);
    try out.print("gemm {d}x{d}x{d}: max |GPU - CPU| = {e:.3}\n", .{ M, N, K, gemm_err });
    try out.print("  C[0,0] CPU={d:.5} GPU={d:.5}\n", .{ c_cpu.get2(0, 0), c_gpu.get2(0, 0) });

    // ------------------------------------------------------------------
    // Elementwise ops: out[i] = op(a[i], b[i]) for 256 floats.
    // ------------------------------------------------------------------
    const count = 256;
    var host_a: [count]f32 = undefined;
    var host_b: [count]f32 = undefined;
    const rng = ctx.rng();
    for (0..count) |i| {
        host_a[i] = rng.float(f32) * 4.0 - 2.0;
        host_b[i] = rng.float(f32) * 4.0 - 2.0;
    }

    var ea = try vk.allocBuffer(count);
    defer vk.freeBuffer(&ea);
    var eb = try vk.allocBuffer(count);
    defer vk.freeBuffer(&eb);
    var eout = try vk.allocBuffer(count);
    defer vk.freeBuffer(&eout);
    ea.upload(&host_a);
    eb.upload(&host_b);

    var host_out: [count]f32 = undefined;

    // add
    try vk.elemwiseDevice(eout, ea, eb, count, .add, 0.0);
    eout.download(&host_out);
    var expect: [count]f32 = undefined;
    for (0..count) |i| expect[i] = host_a[i] + host_b[i];
    try out.print("elemwise add: max error = {e:.3}\n", .{maxAbsDiff(&expect, &host_out)});

    // mul
    try vk.elemwiseDevice(eout, ea, eb, count, .mul, 0.0);
    eout.download(&host_out);
    for (0..count) |i| expect[i] = host_a[i] * host_b[i];
    try out.print("elemwise mul: max error = {e:.3}\n", .{maxAbsDiff(&expect, &host_out)});

    // relu (uses the `a` buffer only; `b` is ignored by the kernel)
    try vk.elemwiseDevice(eout, ea, eb, count, .relu, 0.0);
    eout.download(&host_out);
    for (0..count) |i| expect[i] = @max(0.0, host_a[i]);
    try out.print("elemwise relu: max error = {e:.3}\n", .{maxAbsDiff(&expect, &host_out)});

    // scale: out = a * alpha
    try vk.elemwiseDevice(eout, ea, eb, count, .scale, 2.5);
    eout.download(&host_out);
    for (0..count) |i| expect[i] = host_a[i] * 2.5;
    try out.print("elemwise scale(2.5): max error = {e:.3}\n", .{maxAbsDiff(&expect, &host_out)});
    try out.flush();
}
