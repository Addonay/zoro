//! Comptime-typed ML `Pipeline` chaining `StandardScaler` -> optional `PCA` -> any Classifier
//! with identical `fit` / `predict` / `score` / `deinit` ergonomics and zero train/test leakage!

const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const StandardScaler = @import("preprocessing.zig").StandardScaler;
const PCA = @import("decomp.zig").PCA;
const metrics = @import("metrics.zig");

pub fn Pipeline(comptime EstimatorT: type) type {
    return struct {
        pub const Options = struct {
            scale: bool = true,
            pca_components: ?usize = null,
            estimator: EstimatorT.Options = .{},
        };

        ctx: *Context,
        use_scaler: bool,
        scaler: StandardScaler,
        pca: ?PCA,
        estimator: EstimatorT,

        const Self = @This();

        pub fn init(ctx: *Context, opts: Options) Self {
            return .{
                .ctx = ctx,
                .use_scaler = opts.scale,
                .scaler = StandardScaler.init(ctx),
                .pca = if (opts.pca_components) |k| PCA.init(ctx, .{ .n_components = k }) else null,
                .estimator = EstimatorT.init(ctx, opts.estimator),
            };
        }

        pub fn deinit(self: *Self) void {
            self.scaler.deinit();
            if (self.pca) |*p| p.deinit();
            self.estimator.deinit();
        }

        pub fn fit(self: *Self, x: Mat, y: anytype) !void {
            var cur = x;
            var owned_scaled: ?Mat = null;
            defer if (owned_scaled) |m| self.ctx.freeTensor(m);

            if (self.use_scaler) {
                owned_scaled = try self.scaler.fitTransform(cur);
                cur = owned_scaled.?;
            }

            if (self.pca) |*p| {
                const x_pca = try p.fitTransform(cur);
                defer self.ctx.freeTensor(x_pca);
                try self.estimator.fit(x_pca, y);
            } else {
                try self.estimator.fit(cur, y);
            }
        }

        pub fn predict(self: Self, x: Mat) @TypeOf(self.estimator.predict(x)) {
            var cur = x;
            var owned_scaled: ?Mat = null;
            defer if (owned_scaled) |m| self.ctx.freeTensor(m);

            if (self.use_scaler) {
                owned_scaled = try self.scaler.transform(cur);
                cur = owned_scaled.?;
            }

            if (self.pca) |p| {
                const x_pca = try p.transform(cur);
                defer self.ctx.freeTensor(x_pca);
                return self.estimator.predict(x_pca);
            }
            return self.estimator.predict(cur);
        }

        pub fn score(self: Self, x: Mat, y: anytype) !f32 {
            var cur = x;
            var owned_scaled: ?Mat = null;
            defer if (owned_scaled) |m| self.ctx.freeTensor(m);

            if (self.use_scaler) {
                owned_scaled = try self.scaler.transform(cur);
                cur = owned_scaled.?;
            }

            if (self.pca) |p| {
                const x_pca = try p.transform(cur);
                defer self.ctx.freeTensor(x_pca);
                return self.estimator.score(x_pca, y);
            }
            return self.estimator.score(cur, y);
        }
    };
}

test "Pipeline chains StandardScaler -> PCA -> LogisticRegression seamlessly" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();
    const LogisticRegression = @import("linear.zig").LogisticRegression;

    var data = [_]f32{ -100, -100, 0.01, -90, -95, -0.02, -110, -105, 0, 100, 100, -0.01, 90, 95, 0.02, 110, 105, 0 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 3 }, &data);

    var pipe = Pipeline(LogisticRegression).init(ctx, .{
        .pca_components = 2,
        .estimator = .{ .lr = 0.2, .epochs = 100 },
    });
    defer pipe.deinit();

    try pipe.fit(x, &y);
    const preds = try pipe.predict(x);
    defer ctx.free(preds);
    try std.testing.expectEqualSlices(u32, &y, preds);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try pipe.score(x, &y), 1e-6);
}

test "Pipeline(LinearRegression) standardizes features and predicts" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 6 });
    defer ctx.destroy();
    const LinearRegression = @import("linear.zig").LinearRegression;

    var data: [16]f32 = undefined;
    var y: [8]f32 = undefined;
    for (0..8) |i| {
        const f = @as(f32, @floatFromInt(i));
        data[2 * i] = f * 3.0 + 100.0; // large offset stresses the scaler
        data[2 * i + 1] = f - 4.0;
        y[i] = 2.0 * data[2 * i] - 3.0 * data[2 * i + 1] + 1.0;
    }
    const x = ctx.tensor(&.{ 8, 2 }, &data);

    var pipe = Pipeline(LinearRegression).init(ctx, .{ .estimator = .{ .alpha = 1e-4 } });
    defer pipe.deinit();
    try pipe.fit(x, &y);
    try std.testing.expect((try pipe.score(x, &y)) > 0.999);

    const preds = try pipe.predict(x);
    defer ctx.free(preds);
    try std.testing.expectEqual(@as(usize, 8), preds.len);
    for (preds, y) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-1);
}
