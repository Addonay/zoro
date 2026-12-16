//! GAP DETECTOR: `zoro.ml.Lasso` does not exist yet (LinearRegression is ridge/OLS only).
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 3 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const rng = ctx.rng();
    const n = 64;
    const x = try ctx.alloc(&.{ n, 4 });
    defer ctx.freeTensor(x);
    const y = try ctx.allocator.alloc(f32, n);
    defer ctx.free(y);
    for (0..n) |i| {
        // Only the first two features are informative.
        x.at2(i, 0).* = rng.float(f32) * 2 - 1;
        x.at2(i, 1).* = rng.float(f32) * 2 - 1;
        x.at2(i, 2).* = rng.float(f32) * 2 - 1;
        x.at2(i, 3).* = rng.float(f32) * 2 - 1;
        y[i] = 3.0 * x.get2(i, 0) - 2.0 * x.get2(i, 1) + 0.1 * rng.floatNorm(f32);
    }

    var lasso = try zoro.ml.Lasso.init(ctx, .{ .alpha = 0.01, .max_iter = 500 });
    defer lasso.deinit();
    try lasso.fit(x, y);

    const preds = try lasso.predict(x);
    defer ctx.free(preds);

    // L1 regularization should zero out the two noise features.
    try out.print("Lasso R2={d:.3} weights={any} nonzero={d}\n", .{
        try lasso.score(x, y),
        lasso.weights,
        lasso.nonzeroCount(),
    });
    try out.flush();
}
