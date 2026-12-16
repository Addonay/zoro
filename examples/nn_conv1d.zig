//! Differentiable 1D Convolution (`zoro.nn.Conv1d`) with stride, padding, and dilation.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 8 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var conv = try zoro.nn.Conv1d.init(ctx, 1, 8, 3, .{ .stride = 1, .padding = 1 });
    defer conv.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    // [batch=1, channels=1, length=16] audio-like signal.
    var sig_buf: [16]f32 = undefined;
    for (&sig_buf, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.4);
    const sig = tape.input(ctx.tensor(&.{ 1, 1, 16 }, &sig_buf));

    const y = conv.forward(sig);
    try tape.check();
    try out.print("Conv1d out dims={any}\n", .{y.dims()});
    try out.flush();
}
