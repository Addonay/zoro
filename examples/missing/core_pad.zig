//! GAP DETECTOR: `Tensor.pad` does not exist yet - only conv layers have implicit padding.
//! `zig build missing` asserts this file still fails to compile.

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
    const padded = try x.pad(&.{ .{ 1, 1 }, .{ 1, 1 } }, 0.0);
    defer ctx.freeTensor(padded);

    try out.print("padded dims={any}\n", .{padded.dims()});
    try out.flush();
}
