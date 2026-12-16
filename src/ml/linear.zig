const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

/// Ordinary Least Squares / Ridge Regression (`min ||Xw + b - y||^2 + alpha * ||w||^2`).
/// Solved via exact f64 Cholesky factorization.
pub const LinearRegression = struct {
    pub const Options = struct {
        alpha: f32 = 1e-6,
        fit_intercept: bool = true,
    };

    ctx: *Context,
    opts: Options,
    weights: []f32 = &.{},
    intercept: f32 = 0,

    pub fn init(ctx: *Context, opts: Options) LinearRegression {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *LinearRegression) void {
        if (self.weights.len > 0) self.ctx.allocator.free(self.weights);
        self.weights = &.{};
    }

    pub fn fit(self: *LinearRegression, x: Mat, y: []const f32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and x.rows() > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const p = if (self.opts.fit_intercept) d + 1 else d;

        const a = try alloc.alloc(f64, p * p);
        defer alloc.free(a);
        const rhs = try alloc.alloc(f64, p);
        defer alloc.free(rhs);
        @memset(a, 0);
        @memset(rhs, 0);

        for (0..n) |row_i| {
            const row = x.rowSlice(row_i);
            const yi: f64 = y[row_i];
            for (0..d) |j| {
                const xj: f64 = row[j];
                rhs[j] += xj * yi;
                for (j..d) |k| a[j * p + k] += xj * @as(f64, row[k]);
                if (self.opts.fit_intercept) a[j * p + d] += xj;
            }
            if (self.opts.fit_intercept) {
                rhs[d] += yi;
                a[d * p + d] += 1.0;
            }
        }

        for (0..p) |j| {
            for (0..j) |k| a[j * p + k] = a[k * p + j];
            a[j * p + j] += if (j < d) @as(f64, self.opts.alpha) else 1e-12;
        }

        const l = try alloc.alloc(f64, p * p);
        defer alloc.free(l);
        @memset(l, 0);

        for (0..p) |i| {
            for (0..i + 1) |j| {
                var sum: f64 = a[i * p + j];
                for (0..j) |k| sum -= l[i * p + k] * l[j * p + k];
                if (i == j) {
                    if (sum <= 0.0) return error.SingularMatrix;
                    l[i * p + j] = @sqrt(sum);
                } else {
                    l[i * p + j] = sum / l[j * p + j];
                }
            }
        }

        const z = try alloc.alloc(f64, p);
        defer alloc.free(z);
        for (0..p) |i| {
            var sum: f64 = rhs[i];
            for (0..i) |k| sum -= l[i * p + k] * z[k];
            z[i] = sum / l[i * p + i];
        }

        const sol = try alloc.alloc(f64, p);
        defer alloc.free(sol);
        var i: usize = p;
        while (i > 0) {
            i -= 1;
            var sum: f64 = z[i];
            for (i + 1..p) |k| sum -= l[k * p + i] * sol[k];
            sol[i] = sum / l[i * p + i];
        }

        self.weights = try alloc.alloc(f32, d);
        for (0..d) |j| self.weights[j] = @floatCast(sol[j]);
        self.intercept = if (self.opts.fit_intercept) @floatCast(sol[d]) else 0.0;
    }

    pub fn predictInto(self: LinearRegression, x: Mat, out: []f32) void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == out.len and x.cols() == self.weights.len);
        for (0..x.rows()) |i| out[i] = ops.dot(f32, x.rowSlice(i), self.weights) + self.intercept;
    }

    pub fn predict(self: LinearRegression, x: Mat) ![]f32 {
        const out = try self.ctx.allocator.alloc(f32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    /// Returns coefficient of determination (R²).
    pub fn score(self: LinearRegression, x: Mat, y: []const f32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.r2Score(y, preds);
    }
};

/// Multiclass (and binary) Softmax Logistic Regression trained via mini-batch SGD with L2 regularization.
pub const LogisticRegression = struct {
    pub const Options = struct {
        lr: f32 = 0.1,
        l2: f32 = 1e-4,
        epochs: usize = 200,
        batch_size: usize = 32,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    num_classes: usize = 0,
    num_features: usize = 0,
    weights: []f32 = &.{},
    biases: []f32 = &.{},

    pub fn init(ctx: *Context, opts: Options) LogisticRegression {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *LogisticRegression) void {
        if (self.weights.len > 0) self.ctx.allocator.free(self.weights);
        if (self.biases.len > 0) self.ctx.allocator.free(self.biases);
        self.weights = &.{};
        self.biases = &.{};
    }

    pub fn fit(self: *LogisticRegression, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const num_classes = inferClasses(y, self.opts.num_classes);
        self.num_classes = num_classes;
        self.num_features = d;

        self.weights = try alloc.alloc(f32, num_classes * d);
        self.biases = try alloc.alloc(f32, num_classes);
        @memset(self.weights, 0);
        @memset(self.biases, 0);

        const grad_w = try alloc.alloc(f32, num_classes * d);
        defer alloc.free(grad_w);
        const grad_b = try alloc.alloc(f32, num_classes);
        defer alloc.free(grad_b);
        const probs = try alloc.alloc(f32, num_classes);
        defer alloc.free(probs);
        const order = try alloc.alloc(usize, n);
        defer alloc.free(order);
        for (order, 0..) |*slot, i| slot.* = i;

        const rng = self.ctx.rng();
        const bs = @min(self.opts.batch_size, n);

        for (0..self.opts.epochs) |_| {
            rng.shuffle(usize, order);
            var start: usize = 0;
            while (start < n) : (start += bs) {
                const end = @min(start + bs, n);
                const cur_bs: f32 = @floatFromInt(end - start);
                @memset(grad_w, 0);
                @memset(grad_b, 0);

                for (order[start..end]) |idx| {
                    const row = x.rowSlice(idx);
                    var max_z: f32 = -std.math.inf(f32);
                    for (0..num_classes) |c| {
                        const z = ops.dot(f32, row, self.weights[c * d .. (c + 1) * d]) + self.biases[c];
                        probs[c] = z;
                        max_z = @max(max_z, z);
                    }
                    var sum_exp: f32 = 0;
                    for (0..num_classes) |c| {
                        probs[c] = @exp(probs[c] - max_z);
                        sum_exp += probs[c];
                    }
                    const inv_sum = 1.0 / sum_exp;
                    for (0..num_classes) |c| {
                        var err = probs[c] * inv_sum;
                        if (c == y[idx]) err -= 1.0;
                        grad_b[c] += err;
                        ops.axpy(f32, err, row, grad_w[c * d .. (c + 1) * d]);
                    }
                }

                const step = self.opts.lr / cur_bs;
                const decay = self.opts.lr * self.opts.l2;
                for (0..num_classes * d) |k| self.weights[k] -= step * grad_w[k] + decay * self.weights[k];
                for (0..num_classes) |c| self.biases[c] -= step * grad_b[c];
            }
        }
    }

    pub fn predictProbaInto(self: LogisticRegression, x: Mat, out_probs: []f32) void {
        std.debug.assert(x.rows() * self.num_classes == out_probs.len and x.cols() == self.num_features);
        const d = self.num_features;
        const k = self.num_classes;
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            const dst = out_probs[i * k .. (i + 1) * k];
            for (0..k) |c| dst[c] = ops.dot(f32, row, self.weights[c * d .. (c + 1) * d]) + self.biases[c];
            ops.softmaxRow(f32, dst, dst);
        }
    }

    pub fn predictInto(self: LogisticRegression, x: Mat, out_labels: []u32) void {
        std.debug.assert(x.rows() == out_labels.len and x.cols() == self.num_features);
        const d = self.num_features;
        const k = self.num_classes;
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_z: f32 = -std.math.inf(f32);
            for (0..k) |c| {
                const z = ops.dot(f32, row, self.weights[c * d .. (c + 1) * d]) + self.biases[c];
                if (z > best_z) {
                    best_z = z;
                    best_c = c;
                }
            }
            out_labels[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: LogisticRegression, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    /// Returns classification accuracy in `[0, 1]`.
    pub fn score(self: LogisticRegression, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

/// L1-regularized Lasso (and ElasticNet when `l1_ratio < 1.0`) linear regression solved
/// via fast cyclic Coordinate Descent with O(N) incremental residual updates:
/// `min (1 / 2N) ||Xw + b - y||^2 + alpha * (l1_ratio * ||w||_1 + 0.5 * (1 - l1_ratio) * ||w||_2^2)`.
pub const Lasso = struct {
    pub const Options = struct {
        alpha: f32 = 0.01,
        /// `1.0` = pure Lasso (L1), `< 1.0` = ElasticNet (L1 + L2).
        l1_ratio: f32 = 1.0,
        max_iter: usize = 1000,
        tol: f32 = 1e-4,
        fit_intercept: bool = true,
    };

    ctx: *Context,
    opts: Options,
    weights: []f32 = &.{},
    intercept: f32 = 0,

    pub fn init(ctx: *Context, opts: Options) Lasso {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *Lasso) void {
        if (self.weights.len > 0) self.ctx.allocator.free(self.weights);
        self.weights = &.{};
        self.intercept = 0;
    }

    fn softThreshold(z: f32, gamma: f32) f32 {
        if (z > gamma) return z - gamma;
        if (z < -gamma) return z + gamma;
        return 0.0;
    }

    pub fn fit(self: *Lasso, x: Mat, y: []const f32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and x.rows() > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const nf: f32 = @floatFromInt(n);

        // Store column-major copy of X (centered if fit_intercept) for contiguous SIMD inner loops!
        const x_cols = try alloc.alloc(f32, d * n);
        defer alloc.free(x_cols);
        const x_means = try alloc.alloc(f32, d);
        defer alloc.free(x_means);
        const col_sq = try alloc.alloc(f32, d);
        defer alloc.free(col_sq);
        const residuals = try alloc.alloc(f32, n);
        defer alloc.free(residuals);

        var y_mean: f32 = 0;
        if (self.opts.fit_intercept) {
            y_mean = ops.sumSlice(f32, y) / nf;
        }
        for (0..n) |i| residuals[i] = y[i] - y_mean;

        for (0..d) |j| {
            const col = x_cols[j * n .. (j + 1) * n];
            var mean_j: f32 = 0;
            for (0..n) |i| {
                const v = x.get2(i, j);
                col[i] = v;
                mean_j += v;
            }
            if (self.opts.fit_intercept) {
                mean_j /= nf;
                for (col) |*v| v.* -= mean_j;
            } else {
                mean_j = 0;
            }
            x_means[j] = mean_j;
            col_sq[j] = ops.dot(f32, col, col) / nf;
        }

        self.weights = try alloc.alloc(f32, d);
        @memset(self.weights, 0);

        const l1 = self.opts.alpha * self.opts.l1_ratio;
        const l2 = self.opts.alpha * (1.0 - self.opts.l1_ratio);

        for (0..self.opts.max_iter) |_| {
            var max_change: f32 = 0;
            for (0..d) |j| {
                const denom = col_sq[j] + l2;
                if (denom <= 1e-12) continue;

                const col = x_cols[j * n .. (j + 1) * n];
                const old_w = self.weights[j];
                // rho = (1/N) * col^T (residuals + old_w * col) = (1/N) * col^T r + old_w * col_sq[j]
                const rho = ops.dot(f32, col, residuals) / nf + old_w * col_sq[j];
                const new_w = softThreshold(rho, l1) / denom;
                const delta = new_w - old_w;
                if (delta != 0.0) {
                    self.weights[j] = new_w;
                    ops.axpy(f32, -delta, col, residuals);
                    max_change = @max(max_change, @abs(delta));
                }
            }
            if (max_change < self.opts.tol) break;
        }

        self.intercept = if (self.opts.fit_intercept) y_mean - ops.dot(f32, x_means, self.weights) else 0.0;
    }

    pub fn nonzeroCount(self: Lasso) usize {
        var count: usize = 0;
        for (self.weights) |w| {
            if (@abs(w) > 1e-6) count += 1;
        }
        return count;
    }

    pub fn predictInto(self: Lasso, x: Mat, out: []f32) void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == out.len and x.cols() == self.weights.len);
        for (0..x.rows()) |i| out[i] = ops.dot(f32, x.rowSlice(i), self.weights) + self.intercept;
    }

    pub fn predict(self: Lasso, x: Mat) ![]f32 {
        const out = try self.ctx.allocator.alloc(f32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: Lasso, x: Mat, y: []const f32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.r2Score(y, preds);
    }
};

test "LinearRegression and LogisticRegression Context API" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 1, 0, 0, 1, 2, 3, 4, 1, -1, 2 };
    const y = [_]f32{ 8, 3, 5, 15, -2 };
    const x = ctx.tensor(&.{ 5, 2 }, &x_data);

    var lr = LinearRegression.init(ctx, .{});
    defer lr.deinit();
    try lr.fit(x, &y);
    try std.testing.expect((try lr.score(x, &y)) > 0.9999);

    var xc_data = [_]f32{ -2, -2, -1.5, -1, -2.5, -0.5, 2, 2, 1.5, 1, 2.5, 0.5 };
    const yc = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const xc = ctx.tensor(&.{ 6, 2 }, &xc_data);

    var clf = LogisticRegression.init(ctx, .{ .lr = 0.2, .epochs = 100 });
    defer clf.deinit();
    try clf.fit(xc, &yc);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try clf.score(xc, &yc), 1e-6);
}

test "LinearRegression: ridge shrinkage, no-intercept fit, predictInto" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 1, 2, 3, 4 };
    const y = [_]f32{ 3, 5, 7, 9 }; // exact y = 2x + 1
    const x = ctx.tensor(&.{ 4, 1 }, &x_data);

    var ols = LinearRegression.init(ctx, .{ .alpha = 0.0 });
    defer ols.deinit();
    try ols.fit(x, &y);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), ols.weights[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ols.intercept, 1e-3);

    var ridge = LinearRegression.init(ctx, .{ .alpha = 1e6 });
    defer ridge.deinit();
    try ridge.fit(x, &y);
    try std.testing.expect(@abs(ridge.weights[0]) < @abs(ols.weights[0]));

    var no_int = LinearRegression.init(ctx, .{ .alpha = 0.0, .fit_intercept = false });
    defer no_int.deinit();
    try no_int.fit(x, &y);
    try std.testing.expectEqual(@as(f32, 0.0), no_int.intercept);

    var out: [4]f32 = undefined;
    ols.predictInto(x, &out);
    for (out, y) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-3);
}

test "LogisticRegression multiclass probabilities are normalized and labeled" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 5 });
    defer ctx.destroy();

    var x_data = [_]f32{
        0,  0, 0.2,  0.1, 0.1,  0.2,
        5,  5, 5.1,  4.9, 4.8,  5.2,
        -5, 5, -5.1, 4.9, -4.9, 5.2,
    };
    const y = [_]u32{ 0, 1, 2, 0, 0, 1, 1, 2, 2 };
    const x = ctx.tensor(&.{ 9, 2 }, &x_data);

    var clf = LogisticRegression.init(ctx, .{ .lr = 0.3, .epochs = 120, .num_classes = 3 });
    defer clf.deinit();
    try clf.fit(x, &y);
    try std.testing.expectEqual(@as(usize, 3), clf.num_classes);

    const probs = try ctx.allocator.alloc(f32, 9 * 3);
    defer ctx.free(probs);
    clf.predictProbaInto(x, probs);
    for (0..9) |i| {
        var sum: f32 = 0;
        for (0..3) |c| {
            const p = probs[i * 3 + c];
            try std.testing.expect(p >= 0.0 and p <= 1.0);
            sum += p;
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
    }

    const labels = try clf.predict(x);
    defer ctx.free(labels);
    for (labels) |lbl| try std.testing.expect(lbl < 3);
}

test "Lasso coordinate descent recovers sparse signal and zeros out noise features" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 3 });
    defer ctx.destroy();
    const rng = ctx.rng();

    const n = 96;
    const x = try ctx.alloc(&.{ n, 4 });
    defer ctx.freeTensor(x);
    const y = try ctx.allocator.alloc(f32, n);
    defer ctx.free(y);
    for (0..n) |i| {
        for (0..4) |j| x.at2(i, j).* = rng.float(f32) * 2.0 - 1.0;
        y[i] = 3.0 * x.get2(i, 0) - 2.0 * x.get2(i, 1) + 0.05 * rng.floatNorm(f32);
    }

    var lasso = Lasso.init(ctx, .{ .alpha = 0.05, .max_iter = 500 });
    defer lasso.deinit();
    try lasso.fit(x, y);

    try std.testing.expect((try lasso.score(x, y)) > 0.98);
    try std.testing.expectEqual(@as(usize, 2), lasso.nonzeroCount());
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), lasso.weights[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), lasso.weights[3], 1e-6);
}
