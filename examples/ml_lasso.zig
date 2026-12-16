//! L1-regularized Lasso / ElasticNet regression (`zoro.ml.Lasso`) via fast coordinate descent.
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
        for (0..4) |j| x.at2(i, j).* = rng.float(f32) * 2 - 1;
        y[i] = 3.0 * x.get2(i, 0) - 2.0 * x.get2(i, 1) + 0.05 * rng.floatNorm(f32);
    }

    var lasso = zoro.ml.Lasso.init(ctx, .{ .alpha = 0.05, .max_iter = 500 });
    defer lasso.deinit();
    try lasso.fit(x, y);

    try out.print("Lasso R2={d:.3} weights={any} nonzero={d}\n", .{
        try lasso.score(x, y),
        lasso.weights,
        lasso.nonzeroCount(),
    });
    try out.flush();
}
