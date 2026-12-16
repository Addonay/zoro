//! Resident Vulkan GPU CNN (`zoro.gpu.Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear`) with full GPU backprop.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 14 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    var arena = try zoro.gpu.Arena.init(ctx, 2 << 20, .compute);
    defer arena.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{ .scratch_bytes = 4 << 20 });
    defer g.deinit();

    // GPU-resident small CNN: [1, 1, 28, 28] -> Conv2d(8, 3x3) -> ReLU -> MaxPool2d(4x4) -> [1, 8*7*7] -> Linear(10)
    const GpuCNN = struct {
        conv: zoro.gpu.Conv2d,
        head: zoro.gpu.Linear,

        fn forward(self: *@This(), x: zoro.gpu.Var) zoro.gpu.Var {
            return x.apply(&self.conv).relu().maxPool2d(4, 4).flatten().apply(&self.head);
        }
    };

    var cnn = GpuCNN{
        .conv = try zoro.gpu.Conv2d.init(ctx, &arena, 1, 8, 3, .{ .stride = 1, .padding = 1 }),
        .head = try zoro.gpu.Linear.init(ctx, &arena, 8 * 7 * 7, 10, .{}),
    };
    var opt = try zoro.gpu.AdamW.forModel(ctx, &arena, &cnn, .{ .lr = 1e-2 });
    defer opt.deinit();

    const img = try arena.allocFloats(28 * 28);
    const host_img: [28 * 28]f32 = @splat(0.5);
    img.upload(&host_img);
    const labels = try arena.allocU32(1);
    labels.uploadU32(&[_]u32{3});

    try g.begin();
    g.reset();
    opt.zeroGrad(&g);
    const x = g.input4d(img, 0, 1, 1, 28, 28);
    const loss = cnn.forward(x).crossEntropy(labels, 0);
    try g.backward(loss);
    opt.step(&g);
    try g.flush();

    try out.print("GPU Conv2d CNN forward+backward+AdamW succeeded on {s}\n", .{ctx.deviceName()});
    try out.flush();
}
