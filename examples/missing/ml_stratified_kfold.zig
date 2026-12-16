//! GAP DETECTOR: `zoro.ml.StratifiedKFold` does not exist yet (only plain KFold ships).
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 4 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // Imbalanced binary labels: stratification must keep the ratio in every fold.
    var x_data: [40]f32 = undefined;
    var y: [20]u32 = undefined;
    for (0..20) |i| {
        x_data[2 * i] = @floatFromInt(i);
        x_data[2 * i + 1] = @as(f32, @floatFromInt(i)) * 0.5;
        y[i] = if (i % 5 == 0) 1 else 0;
    }
    const x = ctx.tensor(&.{ 20, 2 }, &x_data);

    var skf = try zoro.ml.StratifiedKFold.init(ctx, &y, 4, true);
    defer skf.deinit();

    while (try skf.nextFold(u32, x, &y)) |fold| {
        defer fold.deinit();
        var positives: usize = 0;
        for (fold.y_val) |lbl| {
            if (lbl == 1) positives += 1;
        }
        try out.print("fold val={d} positives={d}\n", .{ fold.y_val.len, positives });
    }
    try out.flush();
}
