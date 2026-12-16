//! Core tensor gather / index-select along any axis (`ctx.gather` / `Tensor.gather`).
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var data = [_]f32{ 10, 20, 30, 40, 50, 60 };
    const x = ctx.tensor(&.{ 3, 2 }, &data);

    const idx = [_]usize{ 2, 0, 1 };
    const gathered = try ctx.gather(x, &idx, 0);
    defer ctx.freeTensor(gathered);

    try out.print("gathered dims={any} data={any}\n", .{ gathered.dims(), gathered.data });
    try out.flush();
}
