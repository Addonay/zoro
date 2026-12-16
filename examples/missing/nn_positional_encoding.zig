//! GAP DETECTOR: `zoro.nn.PositionalEncoding` does not exist yet.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 9 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var pos = zoro.nn.PositionalEncoding.init(ctx, .{ .max_len = 64, .dim = 16 });
    defer pos.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    var tok_buf: [5 * 16]f32 = undefined;
    for (&tok_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.05 - 0.1;
    const tokens = tape.input(ctx.tensor(&.{ 5, 16 }, &tok_buf));

    const y = pos.forward(tokens);
    try out.print("positional encoding dims={any} first={d:.3}\n", .{ y.dims(), y.value().get2(0, 0) });
    try out.flush();
}
