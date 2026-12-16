//! GAP DETECTOR: `zoro.gpu.LayerNorm` / `RMSNorm` do not exist yet - the resident GPU
//! autograd only implements `Linear`, so transformer blocks cannot run on GPU.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 16 }) catch |err| {
        std.debug.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        return;
    };
    defer ctx.destroy();

    var arena = try zoro.gpu.Arena.init(ctx, 1 << 20, .compute);
    defer arena.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{});
    defer g.deinit();

    var norm = try zoro.gpu.LayerNorm.init(ctx, &arena, 16, .{});
    var head = try zoro.gpu.Linear.init(ctx, &arena, 16, 4, .{});

    const x_buf = try arena.allocFloats(4 * 16);
    x_buf.upload(&[_]f32{0.25} * *(4 * 16));
    const tgt = try arena.allocFloats(4 * 4);
    tgt.upload(&[_]f32{0} * *(4 * 4));

    try g.begin();
    const x = g.input(x_buf, 0, 4, 16);
    const loss = x.apply(&norm).apply(&head).mseLoss(tgt);
    try g.backward(loss);
    try g.flush();
}
