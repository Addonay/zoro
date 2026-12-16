//! Core tensor concatenation & stacking (`ctx.concat`, `ctx.stack`, `zoro.core.tensor.concat`).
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

    // Row-wise concat -> [4, 3], column-wise concat -> [2, 6], stack -> [2, 2, 3]
    const row_joined = try ctx.concat(&.{ a, b }, 0);
    defer ctx.freeTensor(row_joined);
    const col_joined = try ctx.concat(&.{ a, b }, 1);
    defer ctx.freeTensor(col_joined);
    const stacked = try ctx.stack(&.{ a, b }, 0);
    defer ctx.freeTensor(stacked);

    try out.print("concat(axis=0)={any} concat(axis=1)={any} stack(axis=0)={any}\n", .{
        row_joined.dims(),
        col_joined.dims(),
        stacked.dims(),
    });
    try out.flush();
}
