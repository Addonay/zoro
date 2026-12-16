//! Naive Bayes classifiers for `zoro.ml`.

const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

/// Gaussian Naive Bayes classifier (`P(x_j | y=c) = N(mu_{c,j}, var_{c,j} + eps)`).
/// Uses log-domain likelihoods and log-sum-exp probability normalization for numerical stability.
pub const GaussianNB = struct {
    pub const Options = struct {
        var_smoothing: f32 = 1e-9,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    num_classes: usize = 0,
    num_features: usize = 0,
    log_priors: []f32 = &.{}, // [C]
    means: []f32 = &.{}, // [C * D]
    vars: []f32 = &.{}, // [C * D]

    pub fn init(ctx: *Context, opts: Options) GaussianNB {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *GaussianNB) void {
        const alloc = self.ctx.allocator;
        if (self.log_priors.len > 0) alloc.free(self.log_priors);
        if (self.means.len > 0) alloc.free(self.means);
        if (self.vars.len > 0) alloc.free(self.vars);
        self.log_priors = &.{};
        self.means = &.{};
        self.vars = &.{};
    }

    pub fn fit(self: *GaussianNB, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const k = inferClasses(y, self.opts.num_classes);
        self.num_classes = k;
        self.num_features = d;

        self.log_priors = try alloc.alloc(f32, k);
        errdefer {
            alloc.free(self.log_priors);
            self.log_priors = &.{};
        }
        self.means = try alloc.alloc(f32, k * d);
        errdefer {
            alloc.free(self.means);
            self.means = &.{};
        }
        self.vars = try alloc.alloc(f32, k * d);
        @memset(self.means, 0);
        @memset(self.vars, 0);

        const counts = try alloc.alloc(usize, k);
        defer alloc.free(counts);
        @memset(counts, 0);

        for (0..n) |i| {
            const c = y[i];
            std.debug.assert(c < k);
            counts[c] += 1;
            const row = x.rowSlice(i);
            const m_row = self.means[c * d .. (c + 1) * d];
            for (0..d) |j| m_row[j] += row[j];
        }

        const n_f: f32 = @floatFromInt(n);
        for (0..k) |c| {
            if (counts[c] > 0) {
                const cf: f32 = @floatFromInt(counts[c]);
                self.log_priors[c] = @log(cf / n_f);
                const m_row = self.means[c * d .. (c + 1) * d];
                for (m_row) |*v| v.* /= cf;
            } else {
                self.log_priors[c] = -1e30;
            }
        }

        // Compute per-class variance and global max variance for sklearn-style var_smoothing
        var max_var: f32 = 0;
        for (0..n) |i| {
            const c = y[i];
            const row = x.rowSlice(i);
            const m_row = self.means[c * d .. (c + 1) * d];
            const v_row = self.vars[c * d .. (c + 1) * d];
            for (0..d) |j| {
                const diff = row[j] - m_row[j];
                v_row[j] += diff * diff;
            }
        }
        for (0..k) |c| {
            if (counts[c] > 0) {
                const cf: f32 = @floatFromInt(counts[c]);
                const v_row = self.vars[c * d .. (c + 1) * d];
                for (v_row) |*v| {
                    v.* /= cf;
                    max_var = @max(max_var, v.*);
                }
            }
        }
        const eps = self.opts.var_smoothing * @max(max_var, 1.0);
        for (self.vars) |*v| v.* += eps;
    }

    fn jointLogLikelihood(self: GaussianNB, row: []const f32, out_ll: []f32) void {
        const d = self.num_features;
        const log_2pi: f32 = @log(2.0 * std.math.pi);
        for (0..self.num_classes) |c| {
            var ll = self.log_priors[c];
            const m_row = self.means[c * d .. (c + 1) * d];
            const v_row = self.vars[c * d .. (c + 1) * d];
            for (0..d) |j| {
                const diff = row[j] - m_row[j];
                ll -= 0.5 * (log_2pi + @log(v_row[j]) + (diff * diff) / v_row[j]);
            }
            out_ll[c] = ll;
        }
    }

    pub fn predictProbaInto(self: GaussianNB, x: Mat, out_probs: []f32) void {
        std.debug.assert(x.rank == 2 and x.rows() * self.num_classes == out_probs.len and x.cols() == self.num_features);
        const k = self.num_classes;
        for (0..x.rows()) |i| {
            const dst = out_probs[i * k .. (i + 1) * k];
            self.jointLogLikelihood(x.rowSlice(i), dst);
            ops.softmaxRow(f32, dst, dst);
        }
    }

    pub fn predictProba(self: GaussianNB, x: Mat) !Mat {
        const out = try Mat.alloc(self.ctx.allocator, &.{ x.rows(), self.num_classes });
        self.predictProbaInto(x, out.data);
        return out;
    }

    pub fn predictInto(self: GaussianNB, x: Mat, out_labels: []u32) void {
        std.debug.assert(x.rank == 2 and x.rows() == out_labels.len and x.cols() == self.num_features);
        const d = self.num_features;
        const log_2pi: f32 = @log(2.0 * std.math.pi);
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_ll: f32 = -std.math.inf(f32);
            for (0..self.num_classes) |c| {
                var ll = self.log_priors[c];
                const m_row = self.means[c * d .. (c + 1) * d];
                const v_row = self.vars[c * d .. (c + 1) * d];
                for (0..d) |j| {
                    const diff = row[j] - m_row[j];
                    ll -= 0.5 * (log_2pi + @log(v_row[j]) + (diff * diff) / v_row[j]);
                }
                if (ll > best_ll) {
                    best_ll = ll;
                    best_c = c;
                }
            }
            out_labels[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: GaussianNB, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: GaussianNB, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

test "GaussianNB classifies separated Gaussian clusters with calibrated probabilities" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 1, 2, 1.5, 1.8, 1.2, 2.2, 8, 9, 8.4, 8.8, 7.8, 9.2 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var nb = GaussianNB.init(ctx, .{});
    defer nb.deinit();
    try nb.fit(x, &y);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try nb.score(x, &y), 1e-6);
    const probs = try nb.predictProba(x);
    defer ctx.freeTensor(probs);
    try std.testing.expect(probs.get2(0, 0) > 0.99);
    try std.testing.expect(probs.get2(5, 1) > 0.99);
}
