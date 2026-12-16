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
    // 1) KMeans: recover 3 well-separated blobs without labels.
    // ---------------------------------------------------------------
    const n = 150;
    const centers = [3][2]f32{ .{ -4.0, -3.0 }, .{ 4.0, -3.0 }, .{ 0.0, 4.0 } };
    var x_data: [n * 2]f32 = undefined;
    for (0..n) |i| {
        const c = i % 3;
        x_data[i * 2 + 0] = centers[c][0] + rng.floatNorm(f32) * 0.5;
        x_data[i * 2 + 1] = centers[c][1] + rng.floatNorm(f32) * 0.5;
    }
    const x = ctx.tensor(&.{ n, 2 }, &x_data);

    var km = ml.KMeans.init(ctx, .{ .k = 3, .max_iter = 300, .tol = 1e-4 });
    defer km.deinit();
    try km.fit(x);
    try out.print("[KMeans] k=3 inertia={d:.3}\n", .{km.inertia});

    const labels = try km.predict(x);
    defer ctx.free(labels);

    // Cluster sizes tell us the blobs were found at the expected proportions.
    var sizes = [_]usize{ 0, 0, 0 };
    for (labels) |lbl| sizes[lbl] += 1;
    try out.print("  cluster sizes: {d}, {d}, {d}\n", .{ sizes[0], sizes[1], sizes[2] });
    try out.print("  centroid[0] = [{d:.2}, {d:.2}]\n", .{ km.centroids.get2(0, 0), km.centroids.get2(0, 1) });

    // ---------------------------------------------------------------
    // 2) PCA: 4D data whose variance is concentrated in 2 directions.
    // ---------------------------------------------------------------
    const np = 120;
    var p_data: [np * 4]f32 = undefined;
    for (0..np) |i| {
        const z0 = rng.floatNorm(f32);
        const z1 = rng.floatNorm(f32);
        p_data[i * 4 + 0] = 2.0 * z0 + 0.1 * z1;
        p_data[i * 4 + 1] = 1.5 * z0 - 0.2 * z1;
        p_data[i * 4 + 2] = 0.3 * z1;
        p_data[i * 4 + 3] = 0.05 * rng.floatNorm(f32);
    }
    const p = ctx.tensor(&.{ np, 4 }, &p_data);

    var pca = ml.PCA.init(ctx, .{ .n_components = 2 });
    defer pca.deinit();
    // fitTransform returns an allocator-owned [np, 2] matrix.
    const z = try pca.fitTransform(p);
    defer ctx.freeTensor(z);

    try out.print("[PCA] n_components=2  EVR=[{d:.3}, {d:.3}]  cumulative={d:.3}\n", .{
        pca.explained_variance_ratio[0],
        pca.explained_variance_ratio[1],
        pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1],
    });
    try out.print("  projected shape: [{d}, {d}]\n", .{ z.rows(), z.cols() });

    // Project down and back up: reconstruction error measures lost variance.
    const recon = try pca.inverseTransform(z);
    defer ctx.freeTensor(recon);
    const recon_mse = ml.metrics.mse(p.data, recon.data);
    try out.print("  reconstruction MSE={d:.5}  RMSE={d:.5}\n", .{ recon_mse, @sqrt(recon_mse) });

    // Per-feature error for the discarded direction.
    var max_err: f32 = 0;
    for (p.data, recon.data) |orig, got| max_err = @max(max_err, @abs(orig - got));
    try out.print("  max absolute reconstruction error={d:.5}\n", .{max_err});

    try out.flush();
}
