const std = @import("std");
const zoro = @import("zoro");
const ml = zoro.ml;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 2, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;
    const rng = ctx.rng();

    // Nonlinear toy problem: classify points inside/outside an annulus.
    // Regression target is the saddle surface y = x0^2 - x1^2.
    const n = 200;
    var x_data: [n * 2]f32 = undefined;
    var y_cls: [n]u32 = undefined;
    var y_reg: [n]f32 = undefined;
    for (0..n) |i| {
        const x0 = rng.float(f32) * 4.0 - 2.0;
        const x1 = rng.float(f32) * 4.0 - 2.0;
        x_data[i * 2 + 0] = x0;
        x_data[i * 2 + 1] = x1;
        y_cls[i] = if (x0 * x0 + x1 * x1 > 1.5) 1 else 0;
        y_reg[i] = x0 * x0 - x1 * x1 + rng.floatNorm(f32) * 0.05;
    }
    const x = ctx.tensor(&.{ n, 2 }, &x_data);

    // 1) Single CART classification tree.
    var clf = ml.DecisionTreeClassifier.init(ctx, .{ .max_depth = 8 });
    defer clf.deinit();
    try clf.fit(x, &y_cls);
    try out.print("[DecisionTreeClassifier]  acc={d:.2}%\n", .{try clf.score(x, &y_cls) * 100.0});

    // 2) Single CART regression tree on the saddle surface.
    var reg = ml.DecisionTreeRegressor.init(ctx, .{ .max_depth = 8 });
    defer reg.deinit();
    try reg.fit(x, &y_reg);
    const reg_preds = try reg.predict(x);
    defer ctx.free(reg_preds);
    try out.print("[DecisionTreeRegressor]   R2={d:.4}  RMSE={d:.4}\n", .{
        ml.metrics.r2Score(&y_reg, reg_preds), ml.metrics.rmse(&y_reg, reg_preds),
    });

    // 3) Random forest = bagged decorrelated trees.
    var rf = ml.RandomForestClassifier.init(ctx, .{ .n_estimators = 24, .max_depth = 8 });
    defer rf.deinit();
    try rf.fit(x, &y_cls);
    try out.print("[RandomForestClassifier]  acc={d:.2}%  ({d} trees)\n", .{
        try rf.score(x, &y_cls) * 100.0, rf.trees.len,
    });

    // 4) Histogram GBDT with missing values: sprinkle NaNs into the features.
    //    GBDT learns, per split, whether NaN should default left or right.
    var x_nan_data = x_data;
    var nan_cells: usize = 0;
    for (0..n) |i| {
        if (i % 7 == 0) {
            x_nan_data[i * 2 + 0] = std.math.nan(f32);
            nan_cells += 1;
        }
        if (i % 11 == 0) {
            x_nan_data[i * 2 + 1] = std.math.nan(f32);
            nan_cells += 1;
        }
    }
    const x_nan = ctx.tensor(&.{ n, 2 }, &x_nan_data);
    try out.print("injected {d} NaN feature cells out of {d}\n", .{ nan_cells, n * 2 });

    var gbdt_clf = ml.GBDTClassifier.init(ctx, .{ .n_estimators = 40, .learning_rate = 0.2, .max_depth = 4 });
    defer gbdt_clf.deinit();
    try gbdt_clf.fit(x_nan, &y_cls);
    try out.print("[GBDTClassifier +NaN]     acc={d:.2}%\n", .{try gbdt_clf.score(x_nan, &y_cls) * 100.0});

    var gbdt_reg = ml.GBDTRegressor.init(ctx, .{ .n_estimators = 60, .learning_rate = 0.15, .max_depth = 4 });
    defer gbdt_reg.deinit();
    try gbdt_reg.fit(x_nan, &y_reg);
    const gbdt_reg_preds = try gbdt_reg.predict(x_nan);
    defer ctx.free(gbdt_reg_preds);
    try out.print("[GBDTRegressor +NaN]      R2={d:.4}  RMSE={d:.4}\n", .{
        ml.metrics.r2Score(&y_reg, gbdt_reg_preds), ml.metrics.rmse(&y_reg, gbdt_reg_preds),
    });

    // An all-NaN query row still routes through every learned default branch.
    var nan_query_data = [_]f32{ std.math.nan(f32), std.math.nan(f32) };
    const nan_query = ctx.tensor(&.{ 1, 2 }, &nan_query_data);
    const nan_pred = try gbdt_clf.predict(nan_query);
    defer ctx.free(nan_pred);
    const nan_reg = try gbdt_reg.predict(nan_query);
    defer ctx.free(nan_reg);
    try out.print("all-NaN query -> class {d}, regression {d:.3}\n", .{ nan_pred[0], nan_reg[0] });

    try out.flush();
}
