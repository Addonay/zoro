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

    // ---------------------------------------------------------------
    // 3-class blobs in 2D: a well-separated multiclass classification task.
    // ---------------------------------------------------------------
    const n = 300;
    const centers = [3][2]f32{ .{ -3.0, -2.0 }, .{ 3.0, -2.0 }, .{ 0.0, 3.5 } };
    var x_data: [n * 2]f32 = undefined;
    var y_data: [n]u32 = undefined;
    for (0..n) |i| {
        const c = i % 3;
        x_data[i * 2 + 0] = centers[c][0] + rng.floatNorm(f32) * 0.7;
        x_data[i * 2 + 1] = centers[c][1] + rng.floatNorm(f32) * 0.7;
        y_data[i] = @intCast(c);
    }
    const x = ctx.tensor(&.{ n, 2 }, &x_data);

    // 1) Multiclass Softmax LogisticRegression + probability output.
    var logreg = ml.LogisticRegression.init(ctx, .{ .lr = 0.3, .epochs = 200, .batch_size = 32, .num_classes = 3 });
    defer logreg.deinit();
    try logreg.fit(x, &y_data);

    const probs = try ctx.allocator.alloc(f32, n * 3);
    defer ctx.free(probs);
    logreg.predictProbaInto(x, probs);

    const log_preds = try logreg.predict(x);
    defer ctx.free(log_preds);
    try out.print("[LogisticRegression]   acc={d:.2}%  logLoss={d:.4}\n", .{
        ml.metrics.accuracy(&y_data, log_preds) * 100.0,
        ml.metrics.logLoss(probs, &y_data, 3),
    });
    try out.print("  sample probs row0=[{d:.2}, {d:.2}, {d:.2}] true={d}\n", .{
        probs[0], probs[1], probs[2], y_data[0],
    });

    // 2) Linear support vector classifier (Pegasos, one-vs-rest).
    var svc = ml.LinearSVC.init(ctx, .{ .c = 5.0, .epochs = 150, .num_classes = 3 });
    defer svc.deinit();
    try svc.fit(x, &y_data);
    try out.print("[LinearSVC]            acc={d:.2}%\n", .{try svc.score(x, &y_data) * 100.0});

    // 3) RBF-kernel SVC on XOR-like data that no linear model can separate.
    const nx = 80;
    var xor_data: [nx * 2]f32 = undefined;
    var xor_y: [nx]u32 = undefined;
    for (0..nx) |i| {
        const x0 = rng.float(f32) * 2.0 - 1.0;
        const x1 = rng.float(f32) * 2.0 - 1.0;
        xor_data[i * 2 + 0] = x0;
        xor_data[i * 2 + 1] = x1;
        // Quadrant parity: label 1 in the top-right / bottom-left quadrants.
        xor_y[i] = if ((x0 >= 0.0) == (x1 >= 0.0)) 1 else 0;
    }
    const xor_x = ctx.tensor(&.{ nx, 2 }, &xor_data);

    var rbf = ml.RbfSVC.init(ctx, .{ .c = 10.0, .gamma = 4.0, .max_iter = 300, .num_classes = 2 });
    defer rbf.deinit();
    try rbf.fit(xor_x, &xor_y);
    try out.print("[RbfSVC XOR]           acc={d:.2}%\n", .{try rbf.score(xor_x, &xor_y) * 100.0});

    // Linear model on the same XOR data should score much worse.
    var xor_lin = ml.LinearSVC.init(ctx, .{ .c = 5.0, .epochs = 100 });
    defer xor_lin.deinit();
    try xor_lin.fit(xor_x, &xor_y);
    try out.print("[LinearSVC XOR]        acc={d:.2}% (expected near chance)\n", .{try xor_lin.score(xor_x, &xor_y) * 100.0});

    // 4) K-Nearest Neighbors with uniform and distance-weighted voting.
    var knn_u = ml.KNNClassifier.init(ctx, .{ .k = 7, .weights = .uniform, .num_classes = 3 });
    defer knn_u.deinit();
    try knn_u.fit(x, &y_data);
    try out.print("[KNN k=7 uniform]      acc={d:.2}%\n", .{try knn_u.score(x, &y_data) * 100.0});

    var knn_d = ml.KNNClassifier.init(ctx, .{ .k = 7, .weights = .distance, .num_classes = 3 });
    defer knn_d.deinit();
    try knn_d.fit(x, &y_data);
    try out.print("[KNN k=7 distance]     acc={d:.2}%\n", .{try knn_d.score(x, &y_data) * 100.0});

    try out.flush();
}
