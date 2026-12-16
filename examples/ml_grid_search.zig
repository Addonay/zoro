//! Exhaustive CV hyperparameter search (`zoro.ml.GridSearchCV`) with automatic stratification & refit.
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

    var search = zoro.ml.GridSearchCV(zoro.ml.LogisticRegression).init(ctx, .{ .cv = 3 });
    defer search.deinit();

    try search.addCandidate(.{ .lr = 0.01, .epochs = 10 });
    try search.addCandidate(.{ .lr = 0.5, .epochs = 200 });

    try search.fit(x, &y);
    try out.print("best={any} cv_score={d:.3} refit_score={d:.3}\n", .{
        search.bestParams(),
        search.bestScore(),
        try search.score(x, &y),
    });
    try out.flush();
}
