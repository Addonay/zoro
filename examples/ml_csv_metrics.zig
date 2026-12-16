const std = @import("std");
const zoro = @import("zoro");
const ml = zoro.ml;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 2, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // ---------------------------------------------------------------
    // 1) Inline CSV: ';' delimiter, header row, NA + empty -> NaN,
    //    and target column extracted from the last column.
    // ---------------------------------------------------------------
    const csv_text =
        \\f0;f1;f2;target
        \\1.5;2.5;NA;10.0
        \\-1.0;;3.0;20.0
        \\2.0;0.5;1.0;30.0
        \\0.0;1.0;2.0;40.0
    ;
    const ds = try ml.csv.parse(ctx, csv_text, .{
        .has_header = true,
        .delimiter = ';',
        .target_col = 3,
    });
    defer ds.deinit();

    try out.print("CSV rows={d} features={d} targets={d}\n", .{ ds.x.rows(), ds.x.cols(), ds.y.len });
    try out.print("  row0 = [{d}, {d}, {d}] -> y={d}\n", .{
        ds.x.get2(0, 0), ds.x.get2(0, 1), ds.x.get2(0, 2), ds.y[0],
    });
    try out.print("  missing cells kept as NaN: f2[0]={}  f1[1]={}\n", .{
        std.math.isNan(ds.x.get2(0, 2)), std.math.isNan(ds.x.get2(1, 1)),
    });
    try out.print("  target slice = [{d}, {d}, {d}, {d}]\n", .{ ds.y[0], ds.y[1], ds.y[2], ds.y[3] });

    // ---------------------------------------------------------------
    // 2) Malformed inputs surface typed errors (caught, not ignored).
    // ---------------------------------------------------------------
    const ragged =
        \\a,b,c
        \\1,2,3
        \\4,5
    ;
    if (ml.csv.parse(ctx, ragged, .{ .has_header = true })) |bad| {
        bad.deinit();
        try out.print("unexpected: ragged CSV parsed\n", .{});
    } else |err| switch (err) {
        error.InconsistentCsvColumns => try out.print("ragged CSV -> error.InconsistentCsvColumns\n", .{}),
        else => return err,
    }

    const header_only =
        \\a;b;c
    ;
    if (ml.csv.parse(ctx, header_only, .{ .has_header = true, .delimiter = ';' })) |bad| {
        bad.deinit();
        try out.print("unexpected: empty CSV parsed\n", .{});
    } else |err| switch (err) {
        error.EmptyCsv => try out.print("header-only CSV -> error.EmptyCsv\n", .{}),
        else => return err,
    }

    // ---------------------------------------------------------------
    // 3) Metrics on small hand-checkable arrays.
    // ---------------------------------------------------------------
    const y_true = [_]f32{ 3.0, -0.5, 2.0, 7.0 };
    const y_pred = [_]f32{ 2.5, 0.0, 2.0, 8.0 };
    try out.print("mse={d:.4} rmse={d:.4} mae={d:.4} r2={d:.4}\n", .{
        ml.metrics.mse(&y_true, &y_pred),
        ml.metrics.rmse(&y_true, &y_pred),
        ml.metrics.mae(&y_true, &y_pred),
        ml.metrics.r2Score(&y_true, &y_pred),
    });

    const cls_true = [_]u32{ 0, 1, 2, 2, 1, 0 };
    const cls_pred = [_]u32{ 0, 2, 2, 1, 1, 0 };
    try out.print("accuracy={d:.4}\n", .{ml.metrics.accuracy(&cls_true, &cls_pred)});

    // Confusion matrix layout: out[true * C + pred].
    var cm: [3 * 3]usize = undefined;
    ml.metrics.confusionMatrix(&cls_true, &cls_pred, 3, &cm);
    try out.print("confusion matrix (true rows, pred cols):\n", .{});
    for (0..3) |r| {
        try out.print("  [{d}, {d}, {d}]\n", .{ cm[r * 3 + 0], cm[r * 3 + 1], cm[r * 3 + 2] });
    }
    try out.print("macroF1={d:.4}\n", .{try ml.metrics.macroF1(ctx.allocator, &cls_true, &cls_pred, 3)});

    // Row-major [n, num_classes] probabilities for log-loss.
    const probs = [_]f32{
        0.90, 0.05, 0.05,
        0.10, 0.20, 0.70,
        0.05, 0.10, 0.85,
        0.20, 0.60, 0.20,
        0.15, 0.75, 0.10,
        0.80, 0.15, 0.05,
    };
    try out.print("logLoss={d:.4}\n", .{ml.metrics.logLoss(&probs, &cls_true, 3)});

    try out.flush();
}
