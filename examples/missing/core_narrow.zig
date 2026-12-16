//! GAP DETECTOR: `Tensor.narrow` (range slicing along one axis) does not exist yet -
//! only `sliceRows` for contiguous 2D row ranges ships.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const x = try ctx.alloc(&.{ 6, 4 });
    defer ctx.freeTensor(x);
    for (x.data, 0..) |*v, i| v.* = @floatFromInt(i);

    // Rows 2..5 keeping all columns -> [3, 4]
    const rows = x.narrow(0, 2, 3);
    try out.print("narrow rows dims={any}\n", .{rows.dims()});

    // Columns 1..3 -> [3, 2]
    const cols = rows.narrow(1, 1, 2);
    try out.print("narrow cols dims={any} first={d}\n", .{ cols.dims(), cols.get2(0, 0) });
    try out.flush();
}
