const std = @import("std");
const zoro = @import("zoro");
const ml = zoro.ml;

/// Prints R2 + error metrics for one regression model's predictions.
fn report(out: *std.Io.Writer, name: []const u8, y_true: []const f32, preds: []const f32) !void {
    try out.print("[{s}] R2={d:.4}  RMSE={d:.4}  MAE={d:.4}\n", .{
        name,
        ml.metrics.r2Score(y_true, preds),
        ml.metrics.rmse(y_true, preds),
        ml.metrics.mae(y_true, preds),
    });
}

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 2, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;
    const rng = ctx.rng();

    // Synthetic linear target: y = 3*x0 - 2*x1 + 0.5*x2 + 7 + gaussian noise
    const n = 240;
    var x_data: [n * 3]f32 = undefined;
    var y_data: [n]f32 = undefined;
    for (0..n) |i| {
        const x0 = rng.float(f32) * 20.0 - 10.0;
        const x1 = rng.float(f32) * 20.0 - 10.0;
        const x2 = rng.float(f32) * 20.0 - 10.0;
        x_data[i * 3 + 0] = x0;
        x_data[i * 3 + 1] = x1;
        x_data[i * 3 + 2] = x2;
        y_data[i] = 3.0 * x0 - 2.0 * x1 + 0.5 * x2 + 7.0 + rng.floatNorm(f32) * 0.5;
    }
    // Non-owning view over the stack arrays: never free `x`.
    const x = ctx.tensor(&.{ n, 3 }, &x_data);

    // 75/25 shuffle split. The returned split owns its four buffers.
    var split = try ml.trainTestSplit(f32, ctx, x, &y_data, 0.25);
    defer split.deinit();

    // Fit the StandardScaler on TRAIN only, then reuse those statistics on test.
    var scaler = ml.StandardScaler.init(ctx);
    defer scaler.deinit();
    const x_train = try scaler.fitTransform(split.x_train);
    defer ctx.freeTensor(x_train);
    const x_test = try scaler.transform(split.x_test);
    defer ctx.freeTensor(x_test);

    try out.print("rows: train={d} test={d} features={d}\n", .{ split.x_train.rows(), split.x_test.rows(), x.cols() });

    // 1) Ordinary least squares (ridge with tiny alpha) on standardized features.
    var lin = ml.LinearRegression.init(ctx, .{ .alpha = 1e-5 });
    defer lin.deinit();
    try lin.fit(x_train, split.y_train);
    const lin_preds = try lin.predict(x_test);
    defer ctx.free(lin_preds);
    try report(out, "LinearRegression", split.y_test, lin_preds);
    try out.print("  score()={d:.4} weights=[{d:.3}, {d:.3}, {d:.3}] intercept={d:.3}\n", .{
        try lin.score(x_test, split.y_test), lin.weights[0], lin.weights[1], lin.weights[2], lin.intercept,
    });

    // 2) K-Nearest Neighbors regression with distance weighting.
    var knn = ml.KNNRegressor.init(ctx, .{ .k = 5, .weights = .distance });
    defer knn.deinit();
    try knn.fit(x_train, split.y_train);
    const knn_preds = try knn.predict(x_test);
    defer ctx.free(knn_preds);
    try report(out, "KNNRegressor(k=5)", split.y_test, knn_preds);

    // 3) Single CART regression tree (nonlinear, piecewise-constant fit).
    var tree = ml.DecisionTreeRegressor.init(ctx, .{ .max_depth = 7, .min_samples_split = 4 });
    defer tree.deinit();
    try tree.fit(x_train, split.y_train);
    const tree_preds = try tree.predict(x_test);
    defer ctx.free(tree_preds);
    try report(out, "DecisionTreeRegressor", split.y_test, tree_preds);

    // 4) Histogram-binned gradient boosted trees; the boosted sum recovers the line.
    var gbdt = ml.GBDTRegressor.init(ctx, .{ .n_estimators = 80, .learning_rate = 0.15, .max_depth = 4 });
    defer gbdt.deinit();
    try gbdt.fit(x_train, split.y_train);
    const gbdt_preds = try gbdt.predict(x_test);
    defer ctx.free(gbdt_preds);
    try report(out, "GBDTRegressor", split.y_test, gbdt_preds);
    try out.print("  GBDT score()={d:.4} over {d} boosting rounds\n", .{
        try gbdt.score(x_test, split.y_test), gbdt.trees.items.len,
    });

    try out.flush();
}
