//! GAP DETECTOR: `zoro.ml.PolynomialFeatures` does not exist yet.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var x_data = [_]f32{ 1, 2, 3, 4, -1, 0.5 };
    const x = ctx.tensor(&.{ 3, 2 }, &x_data);

    // [a, b] -> [a, b, a^2, a*b, b^2]
    var poly = zoro.ml.PolynomialFeatures.init(ctx, .{ .degree = 2, .include_bias = false });
    defer poly.deinit();

    const x_poly = try poly.fitTransform(x);
    defer ctx.freeTensor(x_poly);

    try out.print("degree={d} in={d} out={d}\n", .{ poly.degree(), x.cols(), x_poly.cols() });
    try out.flush();
}
