//! GAP DETECTOR: `zoro.gpu.Conv2d` does not exist yet - GPU autograd only has `Linear`.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 14 }) catch |err| {
        std.debug.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        return;
    };
    defer ctx.destroy();

    var arena = try zoro.gpu.Arena.init(ctx, 1 << 20, .compute);
    defer arena.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{});
    defer g.deinit();

    // A GPU-resident small CNN: Conv2d -> relu -> pool -> Linear.
    var conv = try zoro.gpu.Conv2d.init(ctx, &arena, 1, 8, 3, .{ .stride = 1, .padding = 1 });
    var head = try zoro.gpu.Linear.init(ctx, &arena, 8 * 7 * 7, 10, .{});

    const img = try arena.allocFloats(28 * 28);
    img.upload(&[_]f32{0.5} * *(28 * 28));
    const labels = try arena.allocFloats(10);
    labels.upload(&[_]f32{0} * *10);

    try g.begin();
    const x = g.input(img, 0, 28, 28);
    const loss = x.apply(&conv).relu().apply(&head).crossEntropy(labels, 0);
    try g.backward(loss);
    try g.flush();
}
