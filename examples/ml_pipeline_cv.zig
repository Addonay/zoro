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

    // 3-class 4D blobs: centers lie in a 2D subspace spread across all four
    // coordinates, so PCA(2) keeps almost all class-separating variance.
    const n = 120;
    const centers = [3][4]f32{
        .{ -1.5, -1.5, -1.5, -1.5 },
        .{ 1.5, 1.5, 1.5, 1.5 },
        .{ 1.75, -1.75, 1.75, -1.75 },
    };
    var x_data: [n * 4]f32 = undefined;
    var y_data: [n]u32 = undefined;
    for (0..n) |i| {
        const c = i % 3;
        for (0..4) |j| {
            x_data[i * 4 + j] = centers[c][j] + rng.floatNorm(f32) * 0.5;
        }
        y_data[i] = @intCast(c);
    }
    const x = ctx.tensor(&.{ n, 4 }, &x_data);

    // ---------------------------------------------------------------
    // K-Fold CV over Pipeline(StandardScaler -> PCA(2) -> LogisticRegression).
    // Every fold builds a FRESH pipeline: scaling/PCA are re-fit on the
    // training partition only, so no validation information leaks.
    // ---------------------------------------------------------------
    const k = 4;
    var kf = try ml.KFold.init(ctx, n, k, true);
    defer kf.deinit();

    var acc_sum: f32 = 0;
    var fold_idx: usize = 0;
    while (try kf.nextFold(u32, x, &y_data)) |fold| {
        defer fold.deinit(); // fold owns x_train/x_val/y_train/y_val

        var pipe = ml.Pipeline(ml.LogisticRegression).init(ctx, .{
            .scale = true,
            .pca_components = 2,
            .estimator = .{ .lr = 0.1, .epochs = 300, .batch_size = 16, .num_classes = 3 },
        });
        defer pipe.deinit();

        try pipe.fit(fold.x_train, fold.y_train);
        const acc = try pipe.score(fold.x_val, fold.y_val);
        acc_sum += acc;
        try out.print("fold {d}: train={d} val={d}  acc={d:.2}%\n", .{
            fold_idx, fold.x_train.rows(), fold.x_val.rows(), acc * 100.0,
        });
        fold_idx += 1;
    }
    const mean_acc = acc_sum / @as(f32, @floatFromInt(fold_idx));
    try out.print("CV mean accuracy over {d} folds = {d:.2}%\n", .{ fold_idx, mean_acc * 100.0 });

    // ---------------------------------------------------------------
    // Same Pipeline machinery with a LinearSVC head (scale only, no PCA).
    // ---------------------------------------------------------------
    var svc_pipe = ml.Pipeline(ml.LinearSVC).init(ctx, .{
        .scale = true,
        .estimator = .{ .c = 10.0, .epochs = 300, .num_classes = 3 },
    });
    defer svc_pipe.deinit();
    try svc_pipe.fit(x, &y_data);

    const svc_preds = try svc_pipe.predict(x);
    defer ctx.free(svc_preds);
    try out.print("[Pipeline(LinearSVC)] train acc={d:.2}%  macroF1={d:.3}\n", .{
        ml.metrics.accuracy(&y_data, svc_preds) * 100.0,
        try ml.metrics.macroF1(ctx.allocator, &y_data, svc_preds, 3),
    });

    // Predicted vs. true label histogram, to show all classes are recovered.
    var correct = [_]usize{ 0, 0, 0 };
    var total = [_]usize{ 0, 0, 0 };
    for (y_data, svc_preds) |t, p| {
        total[t] += 1;
        if (t == p) correct[t] += 1;
    }
    try out.print("  per-class: {d}/{d}, {d}/{d}, {d}/{d}\n", .{
        correct[0], total[0], correct[1], total[1], correct[2], total[2],
    });

    try out.flush();
}
