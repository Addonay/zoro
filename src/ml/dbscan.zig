//! Density-Based Spatial Clustering of Applications with Noise (`DBSCAN`).

const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");

/// Density-based clustering discovering arbitrarily shaped clusters and tagging outliers as `-1`.
pub const DBSCAN = struct {
    pub const Options = struct {
        eps: f32 = 0.5,
        min_samples: usize = 5,
    };

    ctx: *Context,
    opts: Options,
    cluster_labels: []i32 = &.{},
    n_clusters: usize = 0,

    pub fn init(ctx: *Context, opts: Options) DBSCAN {
        std.debug.assert(opts.eps > 0.0 and opts.min_samples >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *DBSCAN) void {
        if (self.cluster_labels.len > 0) self.ctx.allocator.free(self.cluster_labels);
        self.cluster_labels = &.{};
        self.n_clusters = 0;
    }

    pub fn numClusters(self: DBSCAN) usize {
        return self.n_clusters;
    }

    pub fn labels(self: DBSCAN) []const i32 {
        return self.cluster_labels;
    }

    fn regionQuery(alloc: std.mem.Allocator, x: Mat, idx: usize, eps_sq: f32, out: *std.ArrayList(usize)) !void {
        out.clearRetainingCapacity();
        const row = x.rowSlice(idx);
        for (0..x.rows()) |j| {
            if (ops.sqDist(f32, row, x.rowSlice(j)) <= eps_sq) {
                try out.append(alloc, j);
            }
        }
    }

    pub fn fit(self: *DBSCAN, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous());
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        self.cluster_labels = try alloc.alloc(i32, n);
        // -2 = unvisited, -1 = noise, >= 0 = cluster id
        @memset(self.cluster_labels, -2);
        self.n_clusters = 0;
        if (n == 0) return;

        const eps_sq = self.opts.eps * self.opts.eps;
        const in_queue = try alloc.alloc(bool, n);
        defer alloc.free(in_queue);

        var seed_queue: std.ArrayList(usize) = .empty;
        defer seed_queue.deinit(alloc);
        var neighbors: std.ArrayList(usize) = .empty;
        defer neighbors.deinit(alloc);

        var cluster_id: i32 = 0;
        for (0..n) |i| {
            if (self.cluster_labels[i] != -2) continue;

            try regionQuery(alloc, x, i, eps_sq, &neighbors);
            if (neighbors.items.len < self.opts.min_samples) {
                self.cluster_labels[i] = -1; // noise
                continue;
            }

            self.cluster_labels[i] = cluster_id;
            @memset(in_queue, false);
            seed_queue.clearRetainingCapacity();
            for (neighbors.items) |nb| {
                if (nb != i and !in_queue[nb]) {
                    in_queue[nb] = true;
                    try seed_queue.append(alloc, nb);
                }
            }

            var head: usize = 0;
            while (head < seed_queue.items.len) : (head += 1) {
                const q = seed_queue.items[head];
                if (self.cluster_labels[q] == -1) {
                    self.cluster_labels[q] = cluster_id; // border point
                }
                if (self.cluster_labels[q] != -2) continue;

                self.cluster_labels[q] = cluster_id;
                try regionQuery(alloc, x, q, eps_sq, &neighbors);
                if (neighbors.items.len >= self.opts.min_samples) {
                    for (neighbors.items) |nb| {
                        if (!in_queue[nb] and (self.cluster_labels[nb] == -2 or self.cluster_labels[nb] == -1)) {
                            in_queue[nb] = true;
                            try seed_queue.append(alloc, nb);
                        }
                    }
                }
            }
            cluster_id += 1;
        }
        self.n_clusters = @intCast(cluster_id);
    }

    /// Fits DBSCAN and returns a newly allocated slice of labels (`-1` = noise, `0..k-1` = cluster id).
    pub fn fitPredict(self: *DBSCAN, x: Mat) ![]i32 {
        try self.fit(x);
        return self.ctx.allocator.dupe(i32, self.cluster_labels);
    }
};

test "DBSCAN finds two dense blobs and labels outlier as noise (-1)" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{
        0, 0, 0.1, 0.2, -0.1, 0.1, 0.2, -0.2,
        5, 5, 5.1, 4.9, 4.8,  5.2, 5.2, 4.8,
        9, 9,
    };
    const x = ctx.tensor(&.{ 9, 2 }, &x_data);

    var db = DBSCAN.init(ctx, .{ .eps = 0.5, .min_samples = 3 });
    defer db.deinit();

    const lbls = try db.fitPredict(x);
    defer ctx.free(lbls);

    try std.testing.expectEqual(@as(usize, 2), db.numClusters());
    try std.testing.expectEqual(@as(i32, 0), lbls[0]);
    try std.testing.expectEqual(@as(i32, 0), lbls[3]);
    try std.testing.expectEqual(@as(i32, 1), lbls[4]);
    try std.testing.expectEqual(@as(i32, 1), lbls[7]);
    try std.testing.expectEqual(@as(i32, -1), lbls[8]);
}
