//! GAP DETECTOR: `zoro.ml.DBSCAN` does not exist yet (only KMeans clustering ships).
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 2 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // Two dense blobs plus one noise point.
    var x_data = [_]f32{
        0, 0, 0.1, 0.2, -0.1, 0.1, 0.2, -0.2,
        5, 5, 5.1, 4.9, 4.8,  5.2, 5.2, 4.8,
        9, 9,
    };
    const x = ctx.tensor(&.{ 9, 2 }, &x_data);

    var db = try zoro.ml.DBSCAN.init(ctx, .{ .eps = 0.5, .min_samples = 3 });
    defer db.deinit();

    const labels = try db.fitPredict(x);
    defer ctx.free(labels);

    // -1 marks noise points.
    try out.print("DBSCAN labels={any} clusters={d}\n", .{ labels, db.numClusters() });
    try out.flush();
}
