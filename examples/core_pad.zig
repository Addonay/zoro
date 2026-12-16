//! Constant N-D tensor padding (`ctx.pad` / `Tensor.pad`).
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const x = try ctx.ones(&.{ 2, 3 });
    defer ctx.freeTensor(x);

    // Zero-pad a [2, 3] matrix by 1 on every side -> [4, 5]
    const padded = try ctx.pad(x, &.{ .{ 1, 1 }, .{ 1, 1 } }, 0.0);
    defer ctx.freeTensor(padded);

    try out.print("padded dims={any}\n{f}", .{ padded.dims(), padded });
    try out.flush();
}
