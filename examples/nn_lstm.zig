//! Fused 4-gate sequence LSTM (`zoro.nn.LSTM`) with automatic zero state initialization and full backprop.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 7 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var lstm = try zoro.nn.LSTM.init(ctx, 4, 8, .{});
    defer lstm.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    var x_buf: [3 * 4]f32 = undefined;
    for (&x_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.1 - 0.2;
    const x = tape.input(ctx.tensor(&.{ 3, 4 }, &x_buf));

    const tgt = try ctx.zeros(&.{ 1, 8 });
    defer ctx.freeTensor(tgt);

    // Passing null for (h0, c0) automatically zero-initializes states on the tape.
    const state = lstm.forward(x, null, null);
    const loss = state.h.mseLoss(tgt);
    try tape.backward(loss);

    try out.print("LSTM output={any} final_h={any} loss={d:.4}\n", .{
        state.output.dims(),
        state.h.dims(),
        try loss.item(),
    });
    try out.flush();
}
