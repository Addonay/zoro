//! End-to-end classical ML on a synthetic iris-like 3-class dataset.
//!
//! Pipeline: raw features -> `StandardScaler` -> four estimators
//! (`LogisticRegression`, `RandomForestClassifier`, `KNNClassifier`, `GBDTClassifier`),
//! 5-fold cross-validation for logistic regression, confusion matrix + macro F1, and a
//! final summary table. No external dataset files required.

const std = @import("std");
const zoro = @import("zoro");
const ml = zoro.ml;

const num_classes = 3;

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = try zoro.Context.create(init.gpa, .{ .seed = 42 });
    defer ctx.destroy();

    const rng = ctx.rng();

    // ------------------------------------------------------------------
    // Synthetic iris-like data: 4 features, 3 balanced classes, 150 rows.
    // ------------------------------------------------------------------
    const per_class = 50;
    const n = per_class * num_classes;
    const d = 4;
    const centers = [num_classes][d]f32{
        .{ 5.00, 3.40, 1.46, 0.24 }, // setosa-like
        .{ 5.90, 2.80, 4.26, 1.33 }, // versicolor-like
        .{ 6.60, 3.00, 5.55, 2.03 }, // virginica-like
    };

    const x_raw = try ctx.alloc(&.{ n, d });
    defer ctx.freeTensor(x_raw);
    const y = try ctx.allocator.alloc(u32, n);
    defer ctx.free(y);

    for (0..n) |i| {
        const c = i / per_class;
        for (0..d) |j| x_raw.at2(i, j).* = centers[c][j] + rng.floatNorm(f32) * 0.30;
        y[i] = @intCast(c);
    }

    // Standardize features (fit on the whole dataset for a compact demo).
    var scaler = ml.StandardScaler.init(ctx);
    defer scaler.deinit();
    const x = try scaler.fitTransform(x_raw);
    defer ctx.freeTensor(x);

    try out.print("iris-like dataset: {d} samples, {d} features, {d} classes\n", .{ n, d, num_classes });

    // ------------------------------------------------------------------
    // 5-fold cross-validation of LogisticRegression.
    // ------------------------------------------------------------------
    var kf = try ml.KFold.init(ctx, n, 5, true);
    defer kf.deinit();

    var fold_accs: [5]f32 = undefined;
    var fold_count: usize = 0;
    while (try kf.nextFold(u32, x, y)) |fold| {
        defer fold.deinit();
        var model = ml.LogisticRegression.init(ctx, .{ .lr = 0.5, .epochs = 300, .batch_size = 16 });
        defer model.deinit();
        try model.fit(fold.x_train, fold.y_train);
        fold_accs[fold_count] = try model.score(fold.x_val, fold.y_val);
        fold_count += 1;
    }

    var cv_mean: f32 = 0;
    for (fold_accs[0..fold_count]) |acc| cv_mean += acc;
    cv_mean /= @as(f32, @floatFromInt(fold_count));
    var cv_var: f32 = 0;
    for (fold_accs[0..fold_count]) |acc| {
        const diff = acc - cv_mean;
        cv_var += diff * diff;
    }
    const cv_std = @sqrt(cv_var / @as(f32, @floatFromInt(fold_count)));

    try out.print("\n5-fold CV (LogisticRegression): mean acc = {d:.2}% +/- {d:.2}%\n", .{
        cv_mean * 100.0, cv_std * 100.0,
    });
    for (fold_accs[0..fold_count], 0..) |acc, i| {
        try out.print("  fold {d}: {d:.2}%\n", .{ i + 1, acc * 100.0 });
    }

    // ------------------------------------------------------------------
    // Fit all four estimators on the full standardized dataset.
    // ------------------------------------------------------------------
    var log_reg = ml.LogisticRegression.init(ctx, .{ .lr = 0.5, .epochs = 400, .batch_size = 16 });
    defer log_reg.deinit();
    try log_reg.fit(x, y);
    const pred_lr = try log_reg.predict(x);
    defer ctx.free(pred_lr);

    var forest = ml.RandomForestClassifier.init(ctx, .{ .n_estimators = 24, .max_depth = 6 });
    defer forest.deinit();
    try forest.fit(x, y);
    const pred_rf = try forest.predict(x);
    defer ctx.free(pred_rf);

    var knn = ml.KNNClassifier.init(ctx, .{ .k = 5, .weights = .distance });
    defer knn.deinit();
    try knn.fit(x, y);
    const pred_knn = try knn.predict(x);
    defer ctx.free(pred_knn);

    var gbdt = ml.GBDTClassifier.init(ctx, .{ .n_estimators = 40, .learning_rate = 0.2, .max_depth = 3 });
    defer gbdt.deinit();
    try gbdt.fit(x, y);
    const pred_gbdt = try gbdt.predict(x);
    defer ctx.free(pred_gbdt);

    // Confusion matrix + macro F1 for the linear baseline.
    var cm: [num_classes * num_classes]usize = undefined;
    ml.metrics.confusionMatrix(y, pred_lr, num_classes, &cm);

    try out.print("\nconfusion matrix (LogisticRegression, rows=true, cols=pred):\n", .{});
    for (0..num_classes) |r| {
        try out.print("  class {d} | {d:3} {d:3} {d:3}\n", .{
            r, cm[r * num_classes + 0], cm[r * num_classes + 1], cm[r * num_classes + 2],
        });
    }

    // ------------------------------------------------------------------
    // Summary table.
    // ------------------------------------------------------------------
    try out.print("\n{s:<22} {s:>10} {s:>10}\n", .{ "model", "accuracy", "macro F1" });
    try out.print("{s:-<22} {s:->10} {s:->10}\n", .{ "", "", "" });

    const rows = [_]struct { name: []const u8, y_pred: []const u32 }{
        .{ .name = "LogisticRegression", .y_pred = pred_lr },
        .{ .name = "RandomForest", .y_pred = pred_rf },
        .{ .name = "KNN (k=5, distance)", .y_pred = pred_knn },
        .{ .name = "GBDT", .y_pred = pred_gbdt },
    };

    for (rows) |row| {
        const acc = ml.metrics.accuracy(y, row.y_pred);
        const f1 = try ml.metrics.macroF1(ctx.allocator, y, row.y_pred, num_classes);
        try out.print("{s:<22} {d:>9.2}% {d:>10.4}\n", .{ row.name, acc * 100.0, f1 });
    }
    try out.flush();
}
