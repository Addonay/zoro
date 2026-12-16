const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const ops = @import("../core/ops.zig");
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

/// Linear Support Vector Classifier trained via Pegasos (L2-regularized hinge loss SGD, OvR multiclass).
pub const LinearSVC = struct {
    pub const Options = struct {
        c: f32 = 1.0,
        epochs: usize = 200,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    num_classes: usize = 0,
    num_features: usize = 0,
    weights: []f32 = &.{},
    biases: []f32 = &.{},

    pub fn init(ctx: *Context, opts: Options) LinearSVC {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *LinearSVC) void {
        if (self.weights.len > 0) self.ctx.allocator.free(self.weights);
        if (self.biases.len > 0) self.ctx.allocator.free(self.biases);
        self.weights = &.{};
        self.biases = &.{};
    }

    pub fn fit(self: *LinearSVC, x: Mat, y: []const u32) !void {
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

        const order = try alloc.alloc(usize, n);
        defer alloc.free(order);
        for (order, 0..) |*slot, i| slot.* = i;

        const rng = self.ctx.rng();
        const lambda = 1.0 / (self.opts.c * @as(f32, @floatFromInt(n)));

        for (0..num_classes) |cls| {
            const w = self.weights[cls * d .. (cls + 1) * d];
            var b: f32 = 0;
            var step: usize = 0;

            for (0..self.opts.epochs) |_| {
                rng.shuffle(usize, order);
                for (order) |idx| {
                    step += 1;
                    const eta = 1.0 / (lambda * @as(f32, @floatFromInt(step)));
                    const row = x.rowSlice(idx);
                    const yi: f32 = if (y[idx] == cls) 1.0 else -1.0;
                    const margin = yi * (ops.dot(f32, w, row) + b);

                    ops.scaleSlice(f32, w, w, 1.0 - eta * lambda);
                    if (margin < 1.0) {
                        ops.axpy(f32, eta * yi, row, w);
                        b += eta * yi;
                    }
                }
            }
            self.biases[cls] = b;
        }
    }

    pub fn predictInto(self: LinearSVC, x: Mat, out: []u32) void {
        std.debug.assert(x.rows() == out.len and x.cols() == self.num_features);
        const d = self.num_features;
        const k = self.num_classes;
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..k) |c| {
                const s = ops.dot(f32, row, self.weights[c * d .. (c + 1) * d]) + self.biases[c];
                if (s > best_s) {
                    best_s = s;
                    best_c = c;
                }
            }
            out[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: LinearSVC, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: LinearSVC, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

/// Non-linear RBF Kernel Support Vector Classifier (`K(x, y) = exp(-gamma * ||x - y||^2)`) via SMO.
pub const RbfSVC = struct {
    pub const Options = struct {
        c: f32 = 1.0,
        gamma: f32 = 0.0,
        max_iter: usize = 200,
        tol: f32 = 1e-3,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    gamma: f32 = 0,
    num_classes: usize = 0,
    support_x: Mat = undefined,
    alphas_y: []f32 = &.{},
    biases: []f32 = &.{},
    fitted: bool = false,

    pub fn init(ctx: *Context, opts: Options) RbfSVC {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *RbfSVC) void {
        if (self.fitted) {
            const alloc = self.ctx.allocator;
            self.support_x.deinit(alloc);
            alloc.free(self.alphas_y);
            alloc.free(self.biases);
            self.fitted = false;
        }
    }

    pub fn fit(self: *RbfSVC, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const num_classes = inferClasses(y, self.opts.num_classes);
        self.num_classes = num_classes;
        self.gamma = if (self.opts.gamma > 0) self.opts.gamma else 1.0 / @as(f32, @floatFromInt(d));
        self.support_x = try x.clone(alloc);
        errdefer self.support_x.deinit(alloc);
        self.alphas_y = try alloc.alloc(f32, num_classes * n);
        errdefer alloc.free(self.alphas_y);
        self.biases = try alloc.alloc(f32, num_classes);
        @memset(self.alphas_y, 0);
        @memset(self.biases, 0);

        const gram = try alloc.alloc(f32, n * n);
        defer alloc.free(gram);
        for (0..n) |i| {
            gram[i * n + i] = 1.0;
            for (i + 1..n) |j| {
                const k_ij = @exp(-self.gamma * ops.sqDist(f32, x.rowSlice(i), x.rowSlice(j)));
                gram[i * n + j] = k_ij;
                gram[j * n + i] = k_ij;
            }
        }

        const alphas = try alloc.alloc(f32, n);
        defer alloc.free(alphas);
        const y_bin = try alloc.alloc(f32, n);
        defer alloc.free(y_bin);

        for (0..num_classes) |cls| {
            @memset(alphas, 0);
            for (0..n) |i| y_bin[i] = if (y[i] == cls) 1.0 else -1.0;
            var b: f32 = 0;

            for (0..self.opts.max_iter) |_| {
                var num_changed: usize = 0;
                for (0..n) |i| {
                    var fi: f32 = b;
                    for (0..n) |k| fi += alphas[k] * y_bin[k] * gram[i * n + k];
                    const ei = fi - y_bin[i];

                    if ((y_bin[i] * ei < -self.opts.tol and alphas[i] < self.opts.c) or
                        (y_bin[i] * ei > self.opts.tol and alphas[i] > 0.0))
                    {
                        var best_j: usize = (i + 1) % n;
                        var best_diff: f32 = -1.0;
                        var best_ej: f32 = 0;
                        for (0..n) |j| {
                            if (j == i) continue;
                            var fj: f32 = b;
                            for (0..n) |k| fj += alphas[k] * y_bin[k] * gram[j * n + k];
                            const ej = fj - y_bin[j];
                            const diff = @abs(ei - ej);
                            if (diff > best_diff) {
                                best_diff = diff;
                                best_j = j;
                                best_ej = ej;
                            }
                        }
                        const j = best_j;
                        const ej = best_ej;

                        const ai_old = alphas[i];
                        const aj_old = alphas[j];
                        const l_bound = if (y_bin[i] != y_bin[j]) @max(0.0, aj_old - ai_old) else @max(0.0, ai_old + aj_old - self.opts.c);
                        const h_bound = if (y_bin[i] != y_bin[j]) @min(self.opts.c, self.opts.c + aj_old - ai_old) else @min(self.opts.c, ai_old + aj_old);
                        if (l_bound >= h_bound) continue;

                        const eta = 2.0 * gram[i * n + j] - gram[i * n + i] - gram[j * n + j];
                        if (eta >= 0.0) continue;

                        const aj_new = std.math.clamp(aj_old - y_bin[j] * (ei - ej) / eta, l_bound, h_bound);
                        if (@abs(aj_new - aj_old) < 1e-5) continue;

                        const ai_new = ai_old + y_bin[i] * y_bin[j] * (aj_old - aj_new);
                        const b1 = b - ei - y_bin[i] * (ai_new - ai_old) * gram[i * n + i] - y_bin[j] * (aj_new - aj_old) * gram[i * n + j];
                        const b2 = b - ej - y_bin[i] * (ai_new - ai_old) * gram[i * n + j] - y_bin[j] * (aj_new - aj_old) * gram[j * n + j];
                        b = if (ai_new > 0.0 and ai_new < self.opts.c) b1 else if (aj_new > 0.0 and aj_new < self.opts.c) b2 else 0.5 * (b1 + b2);
                        alphas[i] = ai_new;
                        alphas[j] = aj_new;
                        num_changed += 1;
                    }
                }
                if (num_changed == 0) break;
            }
            for (0..n) |i| self.alphas_y[cls * n + i] = alphas[i] * y_bin[i];
            self.biases[cls] = b;
        }
        self.fitted = true;
    }

    pub fn predictInto(self: RbfSVC, x: Mat, out: []u32) void {
        std.debug.assert(self.fitted and x.rows() == out.len and x.cols() == self.support_x.cols());
        const n_sv = self.support_x.rows();
        const k = self.num_classes;
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..k) |cls| {
                var s: f32 = self.biases[cls];
                const ay = self.alphas_y[cls * n_sv .. (cls + 1) * n_sv];
                for (0..n_sv) |sv| {
                    if (ay[sv] != 0.0) s += ay[sv] * @exp(-self.gamma * ops.sqDist(f32, row, self.support_x.rowSlice(sv)));
                }
                if (s > best_s) {
                    best_s = s;
                    best_c = cls;
                }
            }
            out[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: RbfSVC, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: RbfSVC, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

test "LinearSVC & RbfSVC Context API" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var data = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    const y = [_]u32{ 0, 1, 1, 0 };
    const x = ctx.tensor(&.{ 4, 2 }, &data);

    var svc = RbfSVC.init(ctx, .{ .c = 10.0, .gamma = 2.0 });
    defer svc.deinit();
    try svc.fit(x, &y);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try svc.score(x, &y), 1e-6);
}

test "LinearSVC fits linearly separable data and supports predictInto" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 2 });
    defer ctx.destroy();

    var x_data = [_]f32{ -2, 0, -1.5, 0.5, -1, -0.5, 2, 0, 1.5, 0.5, 1, -0.5 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var svc = LinearSVC.init(ctx, .{ .c = 10.0, .epochs = 100 });
    defer svc.deinit();
    try svc.fit(x, &y);

    var out: [6]u32 = undefined;
    svc.predictInto(x, &out);
    try std.testing.expectEqualSlices(u32, &y, &out);

    const preds = try svc.predict(x);
    defer ctx.free(preds);
    try std.testing.expectEqualSlices(u32, &y, preds);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try svc.score(x, &y), 1e-6);

    // Three-class OvR with explicit class count.
    var x3 = [_]f32{ -4, 0, -4.2, 0.3, 4, 0, 4.2, -0.3, 0, 4, 0.3, 4.2 };
    const y3 = [_]u32{ 0, 0, 1, 1, 2, 2 };
    const xm = ctx.tensor(&.{ 6, 2 }, &x3);
    var svc3 = LinearSVC.init(ctx, .{ .c = 10.0, .epochs = 80, .num_classes = 3 });
    defer svc3.deinit();
    try svc3.fit(xm, &y3);
    const p3 = try svc3.predict(xm);
    defer ctx.free(p3);
    for (p3) |lbl| try std.testing.expect(lbl < 3);
}
