//! GAP DETECTOR: `zoro.nn.LSTM` does not exist yet (only the `GRUCell` recurrent layer ships).
//! `zig build missing` asserts this file still fails to compile.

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
    var h_buf = [_]f32{0} * *8;
    var c_buf = [_]f32{0} * *8;

    const x = tape.input(ctx.tensor(&.{ 3, 4 }, &x_buf));
    const h0 = tape.input(ctx.tensor(&.{1}, &h_buf));
    const c0 = tape.input(ctx.tensor(&.{1}, &c_buf));

    const state = lstm.forward(x, h0, c0);
    const loss = state.h.mseLoss(try ctx.zeros(&.{ 1, 8 }));
    try tape.backward(loss);

    try out.print("LSTM final hidden dims={any} loss={d:.4}\n", .{ state.h.dims(), try loss.item() });
    try out.flush();
}
