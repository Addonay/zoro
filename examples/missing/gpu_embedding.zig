//! GAP DETECTOR: `zoro.gpu.Embedding` does not exist yet - GPU autograd has no
//! embedding lookup, so transformers cannot train on the GPU path.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 15 }) catch |err| {
        std.debug.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        return;
    };
    defer ctx.destroy();

    var arena = try zoro.gpu.Arena.init(ctx, 1 << 20, .compute);
    defer arena.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{});
    defer g.deinit();

    var emb = try zoro.gpu.Embedding.init(ctx, &arena, 128, 16, .{});

    const ids = try arena.allocU32(8);
    ids.uploadU32(&[_]u32{ 1, 5, 7, 2, 0, 9, 3, 3 });

    try g.begin();
    const h = emb.forward(&g, ids, 8);
    try std.debug.print("embedded dims={d}x{d}\n", .{ h.rows, h.cols });
    try g.flush();
}
