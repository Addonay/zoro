//! GAP DETECTOR: `zoro.ml.OneHotEncoder` does not exist yet.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const labels = [_]u32{ 0, 2, 1, 2, 0 };

    var enc = zoro.ml.OneHotEncoder.init(ctx, .{ .num_categories = 3 });
    defer enc.deinit();

    const onehot = try enc.fitTransform(&labels);
    defer ctx.freeTensor(onehot);

    const decoded = try enc.inverseTransform(onehot);
    defer ctx.free(decoded);

    try out.print("one-hot shape={any} decoded={any}\n", .{ onehot.dims(), decoded });
    try out.flush();
}
