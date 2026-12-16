//! GAP DETECTOR: `zoro.ml.GaussianNB` does not exist yet.
//! `zig build missing` asserts this file still fails to compile. When Naive Bayes
//! lands, the file compiles, the step fails, and we promote it to a real example.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 1 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // Two well-separated 2D classes.
    var x_data = [_]f32{ 1, 2, 1.5, 1.8, 1.2, 2.2, 8, 9, 8.4, 8.8, 7.8, 9.2 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var nb = zoro.ml.GaussianNB.init(ctx, .{});
    defer nb.deinit();
    try nb.fit(x, &y);

    const preds = try nb.predict(x);
    defer ctx.free(preds);
    try out.print("GaussianNB acc={d:.2} preds={any}\n", .{ try nb.score(x, &y), preds });
    try out.flush();
}
