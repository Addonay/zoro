const std = @import("std");
const zoro = @import("zoro");
const ml = zoro.ml;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .seed = 42 });
    defer ctx.destroy();

    var out_buf: [2048]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;
    const rng = ctx.rng();

    // 1) Regression: y = 2.5*x0 - 1.5*x1 + 4.0 + noise
    const n_reg = 200;
    const x_reg = try ctx.alloc(&.{ n_reg, 2 });
    defer ctx.freeTensor(x_reg);
    const y_reg = try ctx.allocator.alloc(f32, n_reg);
    defer ctx.free(y_reg);

    for (0..n_reg) |i| {
        const x0 = rng.float(f32) * 10.0 - 5.0;
        const x1 = rng.float(f32) * 10.0 - 5.0;
        x_reg.at2(i, 0).* = x0;
        x_reg.at2(i, 1).* = x1;
        y_reg[i] = 2.5 * x0 - 1.5 * x1 + 4.0 + rng.floatNorm(f32) * 0.1;
    }

    var split = try ml.trainTestSplit(f32, ctx, x_reg, y_reg, 0.2);
    defer split.deinit();

    var lin = ml.LinearRegression.init(ctx, .{ .alpha = 1e-4 });
    defer lin.deinit();
    try lin.fit(split.x_train, split.y_train);
    try out.print("[LinearRegression]       R2={d:.5}\n", .{try lin.score(split.x_test, split.y_test)});

    var gbdt_reg = ml.GBDTRegressor.init(ctx, .{ .n_estimators = 80, .learning_rate = 0.1, .max_depth = 4 });
    defer gbdt_reg.deinit();
    try gbdt_reg.fit(split.x_train, split.y_train);
    try out.print("[GBDTRegressor]          R2={d:.5}\n", .{try gbdt_reg.score(split.x_test, split.y_test)});

    // 2) 3-Cluster classification & unsupervised showcase
    const n_cls = 300;
    const x_cls = try ctx.alloc(&.{ n_cls, 2 });
    defer ctx.freeTensor(x_cls);
    const y_cls = try ctx.allocator.alloc(u32, n_cls);
    defer ctx.free(y_cls);

    const centers = [3][2]f32{ .{ -3.0, -2.0 }, .{ 3.0, -2.0 }, .{ 0.0, 3.5 } };
    for (0..n_cls) |i| {
        const c = i % 3;
        x_cls.at2(i, 0).* = centers[c][0] + rng.floatNorm(f32) * 0.7;
        x_cls.at2(i, 1).* = centers[c][1] + rng.floatNorm(f32) * 0.7;
        y_cls[i] = @intCast(c);
    }

    // Pipeline automatically bundles StandardScaler + optional PCA + Estimator
    var log_pipe = ml.Pipeline(ml.LogisticRegression).init(ctx, .{
        .estimator = .{ .lr = 0.2, .epochs = 100, .batch_size = 32 },
    });
    defer log_pipe.deinit();
    try log_pipe.fit(x_cls, y_cls);
    try out.print("[LogisticRegression]     acc={d:.2}%\n", .{try log_pipe.score(x_cls, y_cls) * 100.0});

    var svc_pipe = ml.Pipeline(ml.LinearSVC).init(ctx, .{
        .estimator = .{ .c = 5.0, .epochs = 100 },
    });
    defer svc_pipe.deinit();
    try svc_pipe.fit(x_cls, y_cls);
    try out.print("[LinearSVC]              acc={d:.2}%\n", .{try svc_pipe.score(x_cls, y_cls) * 100.0});

    var knn = ml.KNNClassifier.init(ctx, .{ .k = 5, .weights = .distance });
    defer knn.deinit();
    try knn.fit(x_cls, y_cls);
    try out.print("[KNNClassifier]          acc={d:.2}%\n", .{try knn.score(x_cls, y_cls) * 100.0});

    var rf = ml.RandomForestClassifier.init(ctx, .{ .n_estimators = 32, .max_depth = 6 });
    defer rf.deinit();
    try rf.fit(x_cls, y_cls);
    try out.print("[RandomForestClassifier] acc={d:.2}%\n", .{try rf.score(x_cls, y_cls) * 100.0});

    var gbdt = ml.GBDTClassifier.init(ctx, .{ .n_estimators = 30, .learning_rate = 0.15, .max_depth = 4 });
    defer gbdt.deinit();
    try gbdt.fit(x_cls, y_cls);
    try out.print("[GBDTClassifier]         acc={d:.2}%\n", .{try gbdt.score(x_cls, y_cls) * 100.0});

    var km = ml.KMeans.init(ctx, .{ .k = 3 });
    defer km.deinit();
    try km.fit(x_cls);
    try out.print("[KMeans]                 k=3 inertia={d:.2}\n", .{km.inertia});

    var pca = ml.PCA.init(ctx, .{ .n_components = 1 });
    defer pca.deinit();
    try pca.fit(x_cls);
    try out.print("[PCA]                    PC1 explained variance={d:.2}%\n", .{pca.explained_variance_ratio[0] * 100.0});

    try out.flush();
}
