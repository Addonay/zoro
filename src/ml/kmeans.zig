const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");

/// K-Means clustering with k-means++ seeding and SIMD squared Euclidean distance.
pub const KMeans = struct {
    pub const Options = struct {
        k: usize = 3,
        max_iter: usize = 300,
        tol: f32 = 1e-4,
    };

    ctx: *Context,
    opts: Options,
    centroids: Mat = Mat.empty,
    has_centroids: bool = false,
    inertia: f32 = 0,

    pub fn init(ctx: *Context, opts: Options) KMeans {
        std.debug.assert(opts.k >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *KMeans) void {
        if (self.has_centroids) {
            self.centroids.deinit(self.ctx.allocator);
            self.has_centroids = false;
        }
    }

    pub fn fit(self: *KMeans, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() >= self.opts.k);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const k = self.opts.k;

        self.centroids = try Mat.zeros(alloc, &.{ k, d });
        self.has_centroids = true;
        const rng = self.ctx.rng();

        // k-means++ initialization
        const min_dists = try alloc.alloc(f32, n);
        defer alloc.free(min_dists);
        @memset(min_dists, std.math.inf(f32));

        @memcpy(self.centroids.rowSlice(0), x.rowSlice(rng.uintLessThan(usize, n)));
        for (1..k) |c| {
            var total_dist: f32 = 0;
            const prev_c = self.centroids.rowSlice(c - 1);
            for (0..n) |i| {
                const dist = ops.sqDist(f32, x.rowSlice(i), prev_c);
                if (dist < min_dists[i]) min_dists[i] = dist;
                total_dist += min_dists[i];
            }
            var chosen: usize = rng.uintLessThan(usize, n);
            if (total_dist > 0) {
                var target = rng.float(f32) * total_dist;
                for (0..n) |i| {
                    target -= min_dists[i];
                    if (target <= 0) {
                        chosen = i;
                        break;
                    }
                }
            }
            @memcpy(self.centroids.rowSlice(c), x.rowSlice(chosen));
        }

        const counts = try alloc.alloc(usize, k);
        defer alloc.free(counts);
        var new_centroids = try Mat.zeros(alloc, &.{ k, d });
        defer new_centroids.deinit(alloc);

        for (0..self.opts.max_iter) |_| {
            new_centroids.fill(0);
            @memset(counts, 0);
            var total_inertia: f32 = 0;

            for (0..n) |i| {
                const row = x.rowSlice(i);
                var best_c: usize = 0;
                var best_dist: f32 = std.math.inf(f32);
                for (0..k) |c| {
                    const dist = ops.sqDist(f32, row, self.centroids.rowSlice(c));
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                counts[best_c] += 1;
                total_inertia += best_dist;
                ops.axpy(f32, 1.0, row, new_centroids.rowSlice(best_c));
            }
            self.inertia = total_inertia;

            var max_shift: f32 = 0;
            for (0..k) |c| {
                const dst = new_centroids.rowSlice(c);
                if (counts[c] > 0) {
                    ops.scaleSlice(f32, dst, dst, 1.0 / @as(f32, @floatFromInt(counts[c])));
                } else {
                    @memcpy(dst, x.rowSlice(rng.uintLessThan(usize, n)));
                }
                max_shift = @max(max_shift, ops.sqDist(f32, self.centroids.rowSlice(c), dst));
            }

            self.centroids.copyFrom(new_centroids);
            if (max_shift <= self.opts.tol * self.opts.tol) break;
        }
    }

    pub fn predictInto(self: KMeans, x: Mat, out_labels: []u32) void {
        std.debug.assert(self.has_centroids and x.rows() == out_labels.len and x.cols() == self.centroids.cols());
        const k = self.opts.k;
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_dist: f32 = std.math.inf(f32);
            for (0..k) |c| {
                const dist = ops.sqDist(f32, row, self.centroids.rowSlice(c));
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            out_labels[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: KMeans, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }
};

test "KMeans Context API separates 2 clusters" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 7 });
    defer ctx.destroy();

    var x_data = [_]f32{ 0, 0, 0.2, -0.1, -0.1, 0.2, 10, 10, 10.2, 9.9, 9.8, 10.1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var km = KMeans.init(ctx, .{ .k = 2 });
    defer km.deinit();
    try km.fit(x);

    const labels = try km.predict(x);
    defer ctx.free(labels);
    try std.testing.expectEqual(labels[0], labels[1]);
    try std.testing.expectEqual(labels[3], labels[4]);
    try std.testing.expect(labels[0] != labels[3]);
}

test "KMeans exposes centroids and finite inertia after convergence" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 21 });
    defer ctx.destroy();

    var x_data = [_]f32{ 0, 0, 0.1, 0.1, 10, 10, 10.1, 9.9, 20, 0, 20.1, 0.1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var km = KMeans.init(ctx, .{ .k = 3, .max_iter = 50 });
    defer km.deinit();
    try km.fit(x);

    try std.testing.expectEqual(@as(usize, 3), km.centroids.rows());
    try std.testing.expectEqual(@as(usize, 2), km.centroids.cols());
    try std.testing.expect(std.math.isFinite(km.inertia) and km.inertia >= 0.0);

    const labels = try km.predict(x);
    defer ctx.free(labels);
    try std.testing.expectEqual(labels[0], labels[1]);
    try std.testing.expectEqual(labels[2], labels[3]);
    try std.testing.expectEqual(labels[4], labels[5]);
    try std.testing.expect(labels[0] != labels[2]);
}
