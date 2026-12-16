//! GAP DETECTOR: `Tensor.gather` does not exist yet - fancy indexing is missing.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var data = [_]f32{ 10, 20, 30, 40, 50, 60 };
    var x = try ctx.alloc(&.{ 3, 2 });
    defer ctx.freeTensor(x);
    @memcpy(x.data, &data);

    const idx = [_]usize{ 2, 0, 1 };
    const gathered = try x.gather(&idx, 0);
    defer ctx.freeTensor(gathered);

    try out.print("gathered={any}\n", .{gathered.data});
    try out.flush();
}
