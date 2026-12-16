//! GAP DETECTOR: `Tensor.concat` does not exist yet - there is no way to join tensors.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const a = try ctx.full(&.{ 2, 3 }, 1.0);
    defer ctx.freeTensor(a);
    const b = try ctx.full(&.{ 2, 3 }, 2.0);
    defer ctx.freeTensor(b);

    // Row-wise concatenation -> [4, 3]
    const joined = try zoro.core.tensor.concat(f32, ctx.allocator, &.{ a, b }, 0);
    defer ctx.freeTensor(joined);

    try out.print("concat dims={any}\n", .{joined.dims()});
    try out.flush();
}
