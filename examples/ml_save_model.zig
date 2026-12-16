//! Generic comptime-reflective ML model persistence (`zoro.ml.saveModel` / `zoro.ml.loadModel`).
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 6 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var x_data = [_]f32{ 1, 0, 0, 1, 2, 3, 4, 1, -1, 2 };
    const y = [_]f32{ 8, 3, 5, 15, -2 };
    const x = ctx.tensor(&.{ 5, 2 }, &x_data);

    var lr = zoro.ml.LinearRegression.init(ctx, .{});
    defer lr.deinit();
    try lr.fit(x, &y);

    const path = "/tmp/zoro_linear_regression.zml";
    try zoro.ml.saveModel(init.io, ctx, path, &lr);
    defer std.Io.Dir.cwd().deleteFile(init.io, path) catch {};

    var restored = zoro.ml.LinearRegression.init(ctx, .{});
    defer restored.deinit();
    try zoro.ml.loadModel(init.io, ctx, path, &restored);

    try out.print("original R2={d:.4} restored R2={d:.4}\n", .{
        try lr.score(x, &y),
        try restored.score(x, &y),
    });
    try out.flush();
}
