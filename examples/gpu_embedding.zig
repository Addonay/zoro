//! Resident Vulkan GPU Embedding lookup (`zoro.gpu.Embedding`) with race-free GPU backward scatter-add.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 15 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s})\n", .{@errorName(err)});
        try out.flush();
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
    g.reset();
    const h = emb.forward(&g, ids, 8);
    try g.flush();

    try out.print("GPU embedded dims={d}x{d} on {s}\n", .{ h.rows(), h.cols(), ctx.deviceName() });
    try out.flush();
}
