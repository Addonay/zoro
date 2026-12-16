//! GAP DETECTOR: `zoro.ml.GridSearchCV` does not exist yet.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 2, .seed = 5 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var x_data = [_]f32{ -2, -2, -1.5, -1, -2.5, -0.5, 2, 2, 1.5, 1, 2.5, 0.5 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var search = try zoro.ml.GridSearchCV(zoro.ml.LogisticRegression).init(ctx, .{ .cv = 3 });
    defer search.deinit();

    try search.addCandidate(.{ .lr = 0.1, .epochs = 50 });
    try search.addCandidate(.{ .lr = 0.5, .epochs = 200 });

    try search.fit(x, &y);
    try out.print("best={any} score={d:.3}\n", .{ search.bestParams(), search.bestScore() });
    try out.flush();
}
