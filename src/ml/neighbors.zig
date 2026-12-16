const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

pub const WeightMode = enum { uniform, distance };

/// K-Nearest Neighbors Classifier with SIMD squared Euclidean distance and automatic SpinPool batching.
pub const KNNClassifier = struct {
    pub const Options = struct {
        k: usize = 5,
        weights: WeightMode = .uniform,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    x_train: Mat = undefined,
    y_train: []u32 = &.{},
    num_classes: usize = 0,
    fitted: bool = false,

    pub fn init(ctx: *Context, opts: Options) KNNClassifier {
        std.debug.assert(opts.k >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *KNNClassifier) void {
        if (self.fitted) {
            self.x_train.deinit(self.ctx.allocator);
            self.ctx.allocator.free(self.y_train);
            self.fitted = false;
        }
    }

    pub fn fit(self: *KNNClassifier, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and x.rows() >= self.opts.k);
        self.deinit();
        const alloc = self.ctx.allocator;
        self.x_train = try x.clone(alloc);
        errdefer self.x_train.deinit(alloc);
        self.y_train = try alloc.dupe(u32, y);
        self.num_classes = inferClasses(y, self.opts.num_classes);
        self.fitted = true;
    }

    fn predictOne(self: KNNClassifier, query: []const f32, top_d: []f32, top_l: []u32, votes: []f32) u32 {
        const k = self.opts.k;
        @memset(top_d, std.math.inf(f32));
        @memset(top_l, 0);

        for (0..self.x_train.rows()) |i| {
            const d = ops.sqDist(f32, query, self.x_train.rowSlice(i));
            if (d < top_d[k - 1]) {
                var pos: usize = k - 1;
                while (pos > 0 and d < top_d[pos - 1]) : (pos -= 1) {
                    top_d[pos] = top_d[pos - 1];
                    top_l[pos] = top_l[pos - 1];
                }
                top_d[pos] = d;
                top_l[pos] = self.y_train[i];
            }
        }

        @memset(votes, 0);
        for (0..k) |j| {
            const w: f32 = switch (self.opts.weights) {
                .uniform => 1.0,
                .distance => 1.0 / (@sqrt(top_d[j]) + 1e-6),
            };
            votes[top_l[j]] += w;
        }
        return @intCast(ops.argmaxSlice(f32, votes));
    }

    pub fn predict(self: KNNClassifier, x: Mat) ![]u32 {
        std.debug.assert(self.fitted and x.cols() == self.x_train.cols());
        const alloc = self.ctx.allocator;
        const out = try alloc.alloc(u32, x.rows());
        errdefer alloc.free(out);

        if (self.ctx.poolPtr()) |p| {
            if (x.rows() >= 32 and self.opts.k <= 64 and self.num_classes <= 64) {
                const Ctx = struct { self: KNNClassifier, x: Mat, out: []u32 };
                const ctx = Ctx{ .self = self, .x = x, .out = out };
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        var td: [64]f32 = undefined;
                        var tl: [64]u32 = undefined;
                        var vt: [64]f32 = undefined;
                        for (start..end) |i| {
                            c.out[i] = c.self.predictOne(c.x.rowSlice(i), td[0..c.self.opts.k], tl[0..c.self.opts.k], vt[0..c.self.num_classes]);
                        }
                    }
                }.run;
                p.parallelFor(x.rows(), 4, &ctx, worker);
                return out;
            }
        }

        const top_d = try alloc.alloc(f32, self.opts.k);
        defer alloc.free(top_d);
        const top_l = try alloc.alloc(u32, self.opts.k);
        defer alloc.free(top_l);
        const votes = try alloc.alloc(f32, self.num_classes);
        defer alloc.free(votes);

        for (0..x.rows()) |i| out[i] = self.predictOne(x.rowSlice(i), top_d, top_l, votes);
        return out;
    }

    pub fn score(self: KNNClassifier, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

/// K-Nearest Neighbors Regressor with SIMD squared Euclidean distance.
pub const KNNRegressor = struct {
    pub const Options = struct {
        k: usize = 5,
        weights: WeightMode = .uniform,
    };

    ctx: *Context,
    opts: Options,
    x_train: Mat = undefined,
    y_train: []f32 = &.{},
    fitted: bool = false,

    pub fn init(ctx: *Context, opts: Options) KNNRegressor {
        std.debug.assert(opts.k >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *KNNRegressor) void {
        if (self.fitted) {
            self.x_train.deinit(self.ctx.allocator);
            self.ctx.allocator.free(self.y_train);
            self.fitted = false;
        }
    }

    pub fn fit(self: *KNNRegressor, x: Mat, y: []const f32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and x.rows() >= self.opts.k);
        self.deinit();
        const alloc = self.ctx.allocator;
        self.x_train = try x.clone(alloc);
        errdefer self.x_train.deinit(alloc);
        self.y_train = try alloc.dupe(f32, y);
        self.fitted = true;
    }

    pub fn predict(self: KNNRegressor, x: Mat) ![]f32 {
        std.debug.assert(self.fitted and x.cols() == self.x_train.cols());
        const alloc = self.ctx.allocator;
        const k = self.opts.k;
        const out = try alloc.alloc(f32, x.rows());
        errdefer alloc.free(out);
        const top_d = try alloc.alloc(f32, k);
        defer alloc.free(top_d);
        const top_v = try alloc.alloc(f32, k);
        defer alloc.free(top_v);

        for (0..x.rows()) |i| {
            const q = x.rowSlice(i);
            @memset(top_d, std.math.inf(f32));
            @memset(top_v, 0);
            for (0..self.x_train.rows()) |j| {
                const d = ops.sqDist(f32, q, self.x_train.rowSlice(j));
                if (d < top_d[k - 1]) {
                    var pos: usize = k - 1;
                    while (pos > 0 and d < top_d[pos - 1]) : (pos -= 1) {
                        top_d[pos] = top_d[pos - 1];
                        top_v[pos] = top_v[pos - 1];
                    }
                    top_d[pos] = d;
                    top_v[pos] = self.y_train[j];
                }
            }
            var num: f32 = 0;
            var den: f32 = 0;
            for (0..k) |j| {
                const w: f32 = switch (self.opts.weights) {
                    .uniform => 1.0,
                    .distance => 1.0 / (@sqrt(top_d[j]) + 1e-6),
                };
                num += w * top_v[j];
                den += w;
            }
            out[i] = num / den;
        }
        return out;
    }

    pub fn score(self: KNNRegressor, x: Mat, y: []const f32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.r2Score(y, preds);
    }
};

test "KNNClassifier Context API" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 0, 0, 0.1, 0.2, 5, 5, 5.2, 4.9 };
    const y = [_]u32{ 0, 0, 1, 1 };
    const x = ctx.tensor(&.{ 4, 2 }, &x_data);

    var knn = KNNClassifier.init(ctx, .{ .k = 2, .weights = .distance });
    defer knn.deinit();
    try knn.fit(x, &y);

    var q_data = [_]f32{ 0.05, 0.05, 5.1, 5.1 };
    const q = ctx.tensor(&.{ 2, 2 }, &q_data);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try knn.score(q, &[_]u32{ 0, 1 }), 1e-6);
}

test "KNNRegressor interpolates with k=1 and averages with k=3" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 0, 1, 2, 3, 4, 5 };
    var y_data = [_]f32{ 0, 2, 4, 6, 8, 10 };
    const x = ctx.tensor(&.{ 6, 1 }, &x_data);

    var knn1 = KNNRegressor.init(ctx, .{ .k = 1 });
    defer knn1.deinit();
    try knn1.fit(x, &y_data);
    const p1 = try knn1.predict(x);
    defer ctx.free(p1);
    for (p1, y_data) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try knn1.score(x, &y_data), 1e-5);

    var knn3 = KNNRegressor.init(ctx, .{ .k = 3, .weights = .distance });
    defer knn3.deinit();
    try knn3.fit(x, &y_data);
    const p3 = try knn3.predict(x);
    defer ctx.free(p3);
    // middle point has neighbours {1,2,3} -> distance-weighted mean of {2,4,6} == 4
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), p3[2], 1e-4);
}

test "KNNClassifier SpinPool predict path matches exact training labels" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 2, .seed = 9 });
    defer ctx.destroy();

    const n = 40;
    var x_data: [n * 2]f32 = undefined;
    var y_data: [n]u32 = undefined;
    for (0..n) |i| {
        const cls: u32 = @intCast(i % 2);
        x_data[2 * i] = if (cls == 0) -1.0 - @as(f32, @floatFromInt(i % 5)) * 0.01 else 1.0 + @as(f32, @floatFromInt(i % 5)) * 0.01;
        x_data[2 * i + 1] = @as(f32, @floatFromInt(i % 7)) * 0.1;
        y_data[i] = cls;
    }
    const x = ctx.tensor(&.{ n, 2 }, &x_data);

    var knn = KNNClassifier.init(ctx, .{ .k = 1 });
    defer knn.deinit();
    try knn.fit(x, &y_data);

    const preds = try knn.predict(x); // rows >= 32 -> parallel worker path
    defer ctx.free(preds);
    try std.testing.expectEqualSlices(u32, &y_data, preds);
}
