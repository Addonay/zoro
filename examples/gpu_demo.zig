const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 42 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    const vk = ctx.gpuPtr().?;
    try out.print("Vulkan GPU: {s} ({s})\n", .{
        ctx.deviceName(),
        if (vk.is_discrete) "discrete" else "integrated",
    });

    const sizes = [_]usize{ 256, 512, 1024 };
    for (sizes) |n| {
        const a = try ctx.randUniform(&.{ n, n }, -0.5, 0.5);
        defer ctx.freeTensor(a);
        const b = try ctx.randUniform(&.{ n, n }, -0.5, 0.5);
        defer ctx.freeTensor(b);
        const c_cpu = try ctx.zeros(&.{ n, n });
        defer ctx.freeTensor(c_cpu);
        const c_gpu = try ctx.zeros(&.{ n, n });
        defer ctx.freeTensor(c_gpu);

        // CPU BLIS packed 6x16 FMA GEMM (multi-threaded)
        const t0 = std.Io.Clock.awake.now(init.io);
        zoro.core.gemm.gemm(f32, c_cpu, a, b, ctx.poolPtr());
        const cpu_ms = @as(f64, @floatFromInt(t0.untilNow(init.io, .awake).toNanoseconds())) / 1e6;

        // Resident GPU buffers (pure Vulkan SPIR-V FP32 & packed FP16 compute speed)
        var ga = try vk.allocBuffer(n * n);
        defer vk.freeBuffer(&ga);
        var gb = try vk.allocBuffer(n * n);
        defer vk.freeBuffer(&gb);
        var gc = try vk.allocBuffer(n * n);
        defer vk.freeBuffer(&gc);
        ga.upload(a.data);
        gb.upload(b.data);

        var ga16 = try vk.allocBufferBytes(n * n * @sizeOf(f16), .compute);
        defer vk.freeBuffer(&ga16);
        var gb16 = try vk.allocBufferBytes(n * n * @sizeOf(f16), .compute);
        defer vk.freeBuffer(&gb16);
        ga16.uploadF16FromF32(a.data);
        gb16.uploadF16FromF32(b.data);

        // Warmup
        try vk.gemmDevice(gc, ga, gb, n, n, n, n, 1, n, 1, n, false);
        try vk.gemmF16Device(gc, ga16, gb16, n, n, n, n, 1, n, 1, n, false);

        const iters: usize = if (n <= 512) 5 else 3;
        const tg0 = std.Io.Clock.awake.now(init.io);
        for (0..iters) |_| {
            try vk.gemmDevice(gc, ga, gb, n, n, n, n, 1, n, 1, n, false);
        }
        const gpu_ms = (@as(f64, @floatFromInt(tg0.untilNow(init.io, .awake).toNanoseconds())) / 1e6) / @as(f64, @floatFromInt(iters));

        gc.download(c_gpu.data);
        var max_err: f32 = 0;
        for (c_cpu.data, c_gpu.data) |x, y| max_err = @max(max_err, @abs(x - y));

        const tf0 = std.Io.Clock.awake.now(init.io);
        for (0..iters) |_| {
            try vk.gemmF16Device(gc, ga16, gb16, n, n, n, n, 1, n, 1, n, false);
        }
        const f16_ms = (@as(f64, @floatFromInt(tf0.untilNow(init.io, .awake).toNanoseconds())) / 1e6) / @as(f64, @floatFromInt(iters));

        const gflops_total = 2.0 * @as(f64, @floatFromInt(n * n * n)) / 1e9;
        try out.print(
            "{d:4}x{d:<4} GEMM | CPU ({d}T BLIS): {d:5.2}ms ({d:5.1} GF/s) | GPU FP32: {d:5.2}ms ({d:5.1} GF/s) | GPU FP16: {d:5.2}ms ({d:5.1} GF/s) | err={e:.1}\n",
            .{ n, n, ctx.threadCount(), cpu_ms, gflops_total / (cpu_ms / 1e3), gpu_ms, gflops_total / (gpu_ms / 1e3), f16_ms, gflops_total / (f16_ms / 1e3), max_err },
        );
        try out.flush();
    }
}
