//! Resident Vulkan GPU LayerNorm & RMSNorm (`zoro.gpu.LayerNorm`, `zoro.gpu.RMSNorm`) with full GPU backprop.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 16 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    var arena = try zoro.gpu.Arena.init(ctx, 1 << 20, .compute);
    defer arena.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{});
    defer g.deinit();

    const NormNet = struct {
        ln: zoro.gpu.LayerNorm,
        rms: zoro.gpu.RMSNorm,
        head: zoro.gpu.Linear,

        fn forward(self: *@This(), x: zoro.gpu.Var) zoro.gpu.Var {
            return x.apply(&self.ln).apply(&self.rms).apply(&self.head);
        }
    };

    var net = NormNet{
        .ln = try zoro.gpu.LayerNorm.init(ctx, &arena, 16, .{}),
        .rms = try zoro.gpu.RMSNorm.init(ctx, &arena, 16, .{}),
        .head = try zoro.gpu.Linear.init(ctx, &arena, 16, 4, .{}),
    };
    var opt = try zoro.gpu.AdamW.forModel(ctx, &arena, &net, .{ .lr = 1e-2 });
    defer opt.deinit();

    const x_buf = try arena.allocFloats(4 * 16);
    var host_x: [4 * 16]f32 = undefined;
    for (&host_x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1 - 0.2;
    x_buf.upload(&host_x);
    const tgt = try arena.allocFloats(4 * 4);
    const host_tgt: [4 * 4]f32 = @splat(0.0);
    tgt.upload(&host_tgt);

    try g.begin();
    g.reset();
    opt.zeroGrad(&g);
    const loss = net.forward(g.input(x_buf, 0, 4, 16)).mseLoss(tgt);
    try g.backward(loss);
    opt.step(&g);
    try g.flush();

    try out.print("GPU LayerNorm+RMSNorm+Linear forward+backward succeeded on {s}\n", .{ctx.deviceName()});
    try out.flush();
}
