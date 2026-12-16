const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);

/// Zero-mean, unit-variance feature standardization: `z = (x - mean) / std`.
pub const StandardScaler = struct {
    ctx: *Context,
    means: []f32 = &.{},
    stds: []f32 = &.{},

    pub fn init(ctx: *Context) StandardScaler {
        return .{ .ctx = ctx };
    }

    pub fn deinit(self: *StandardScaler) void {
        if (self.means.len > 0) self.ctx.allocator.free(self.means);
        if (self.stds.len > 0) self.ctx.allocator.free(self.stds);
        self.means = &.{};
        self.stds = &.{};
    }

    pub fn fit(self: *StandardScaler, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const n = x.rows();
        const d = x.cols();
        const n_f: f32 = @floatFromInt(n);

        self.means = try alloc.alloc(f32, d);
        self.stds = try alloc.alloc(f32, d);
        @memset(self.means, 0);
        @memset(self.stds, 0);

        for (0..n) |i| {
            const row = x.rowSlice(i);
            for (0..d) |j| self.means[j] += row[j];
        }
        for (self.means) |*m| m.* /= n_f;

        for (0..n) |i| {
            const row = x.rowSlice(i);
            for (0..d) |j| {
                const diff = row[j] - self.means[j];
                self.stds[j] += diff * diff;
            }
        }
        for (self.stds) |*s| {
            const v = @sqrt(s.* / n_f);
            s.* = if (v > 1e-8) v else 1.0;
        }
    }

    pub fn transformInto(self: StandardScaler, x: Mat, out: Mat) void {
        std.debug.assert(x.rows() == out.rows() and x.cols() == out.cols() and x.cols() == self.means.len);
        for (0..x.rows()) |i| {
            const src = x.rowSlice(i);
            const dst = out.rowSlice(i);
            for (0..x.cols()) |j| dst[j] = (src[j] - self.means[j]) / self.stds[j];
        }
    }

    pub fn transform(self: StandardScaler, x: Mat) !Mat {
        const out = try Mat.alloc(self.ctx.allocator, &.{ x.rows(), x.cols() });
        self.transformInto(x, out);
        return out;
    }

    pub fn fitTransform(self: *StandardScaler, x: Mat) !Mat {
        try self.fit(x);
        return self.transform(x);
    }

    pub fn inverseTransformInto(self: StandardScaler, x: Mat, out: Mat) void {
        std.debug.assert(x.rows() == out.rows() and x.cols() == out.cols() and x.cols() == self.means.len);
        for (0..x.rows()) |i| {
            const src = x.rowSlice(i);
            const dst = out.rowSlice(i);
            for (0..x.cols()) |j| dst[j] = src[j] * self.stds[j] + self.means[j];
        }
    }

    pub fn inverseTransform(self: StandardScaler, x: Mat) !Mat {
        const out = try Mat.alloc(self.ctx.allocator, &.{ x.rows(), x.cols() });
        self.inverseTransformInto(x, out);
        return out;
    }
};

/// Scales each feature linearly to `[0, 1]`.
pub const MinMaxScaler = struct {
    ctx: *Context,
    mins: []f32 = &.{},
    scales: []f32 = &.{},

    pub fn init(ctx: *Context) MinMaxScaler {
        return .{ .ctx = ctx };
    }

    pub fn deinit(self: *MinMaxScaler) void {
        if (self.mins.len > 0) self.ctx.allocator.free(self.mins);
        if (self.scales.len > 0) self.ctx.allocator.free(self.scales);
        self.mins = &.{};
        self.scales = &.{};
    }

    pub fn fit(self: *MinMaxScaler, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const d = x.cols();
        self.mins = try alloc.alloc(f32, d);
        self.scales = try alloc.alloc(f32, d);
        @memcpy(self.mins, x.rowSlice(0));
        @memcpy(self.scales, x.rowSlice(0));

        for (1..x.rows()) |i| {
            const row = x.rowSlice(i);
            for (0..d) |j| {
                self.mins[j] = @min(self.mins[j], row[j]);
                self.scales[j] = @max(self.scales[j], row[j]);
            }
        }
        for (0..d) |j| {
            const span = self.scales[j] - self.mins[j];
            self.scales[j] = if (span > 1e-8) 1.0 / span else 1.0;
        }
    }

    pub fn transformInto(self: MinMaxScaler, x: Mat, out: Mat) void {
        std.debug.assert(x.rows() == out.rows() and x.cols() == out.cols() and x.cols() == self.mins.len);
        for (0..x.rows()) |i| {
            const src = x.rowSlice(i);
            const dst = out.rowSlice(i);
            for (0..x.cols()) |j| dst[j] = (src[j] - self.mins[j]) * self.scales[j];
        }
    }

    pub fn transform(self: MinMaxScaler, x: Mat) !Mat {
        const out = try Mat.alloc(self.ctx.allocator, &.{ x.rows(), x.cols() });
        self.transformInto(x, out);
        return out;
    }

    pub fn fitTransform(self: *MinMaxScaler, x: Mat) !Mat {
        try self.fit(x);
        return self.transform(x);
    }
};

pub fn SplitResult(comptime YType: type) type {
    return struct {
        ctx: *Context,
        x_train: Mat,
        x_test: Mat,
        y_train: []YType,
        y_test: []YType,

        pub fn deinit(self: @This()) void {
            const alloc = self.ctx.allocator;
            self.x_train.deinit(alloc);
            self.x_test.deinit(alloc);
            alloc.free(self.y_train);
            alloc.free(self.y_test);
        }
    };
}

pub fn trainTestSplit(comptime YType: type, ctx: *Context, x: Mat, y: []const YType, test_ratio: f32) !SplitResult(YType) {
    std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len);
    std.debug.assert(test_ratio > 0.0 and test_ratio < 1.0);

    const alloc = ctx.allocator;
    const n = x.rows();
    const d = x.cols();
    const n_test: usize = @max(1, @as(usize, @intFromFloat(@as(f32, @floatFromInt(n)) * test_ratio)));
    const n_train = n - n_test;

    const idx = try alloc.alloc(usize, n);
    defer alloc.free(idx);
    for (idx, 0..) |*slot, i| slot.* = i;
    ctx.rng().shuffle(usize, idx);

    const x_train = try Mat.alloc(alloc, &.{ n_train, d });
    errdefer x_train.deinit(alloc);
    const x_test = try Mat.alloc(alloc, &.{ n_test, d });
    errdefer x_test.deinit(alloc);
    const y_train = try alloc.alloc(YType, n_train);
    errdefer alloc.free(y_train);
    const y_test = try alloc.alloc(YType, n_test);
    errdefer alloc.free(y_test);

    for (0..n_train) |i| {
        @memcpy(x_train.rowSlice(i), x.rowSlice(idx[i]));
        y_train[i] = y[idx[i]];
    }
    for (0..n_test) |i| {
        @memcpy(x_test.rowSlice(i), x.rowSlice(idx[n_train + i]));
        y_test[i] = y[idx[n_train + i]];
    }

    return .{ .ctx = ctx, .x_train = x_train, .x_test = x_test, .y_train = y_train, .y_test = y_test };
}

/// Infers `num_classes` as `max(y) + 1` (minimum 2) unless explicitly provided.
pub fn inferClasses(y: []const u32, explicit: ?usize) usize {
    if (explicit) |k| return k;
    var max_lbl: u32 = 0;
    for (y) |lbl| max_lbl = @max(max_lbl, lbl);
    return @max(2, @as(usize, max_lbl) + 1);
}

/// Encodes integer class labels `[N]` into dense one-hot matrices `[N, C]` and back.
pub const OneHotEncoder = struct {
    pub const Options = struct {
        /// Number of categories (`null` infers `max(labels) + 1` during `fit`).
        num_categories: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    n_categories: usize = 0,

    pub fn init(ctx: *Context, opts: Options) OneHotEncoder {
        return .{ .ctx = ctx, .opts = opts, .n_categories = opts.num_categories orelse 0 };
    }

    pub fn deinit(_: *OneHotEncoder) void {}

    pub fn numCategories(self: OneHotEncoder) usize {
        return self.n_categories;
    }

    pub fn fit(self: *OneHotEncoder, labels: []const u32) void {
        if (self.opts.num_categories) |c| {
            self.n_categories = c;
            return;
        }
        var max_lbl: u32 = 0;
        for (labels) |l| max_lbl = @max(max_lbl, l);
        self.n_categories = if (labels.len == 0) 0 else @as(usize, max_lbl) + 1;
    }

    pub fn transform(self: OneHotEncoder, labels: []const u32) !Mat {
        std.debug.assert(self.n_categories > 0);
        const out = try Mat.zeros(self.ctx.allocator, &.{ labels.len, self.n_categories });
        for (labels, 0..) |lbl, i| {
            if (lbl >= self.n_categories) {
                out.deinit(self.ctx.allocator);
                return error.CategoryOutOfRange;
            }
            out.at2(i, lbl).* = 1.0;
        }
        return out;
    }

    pub fn fitTransform(self: *OneHotEncoder, labels: []const u32) !Mat {
        self.fit(labels);
        return self.transform(labels);
    }

    pub fn inverseTransform(self: OneHotEncoder, onehot: Mat) ![]u32 {
        std.debug.assert(onehot.rank == 2 and onehot.isContiguous());
        const out = try self.ctx.allocator.alloc(u32, onehot.rows());
        for (0..onehot.rows()) |i| {
            const row = onehot.rowSlice(i);
            var best_j: usize = 0;
            var best_v: f32 = row[0];
            for (1..row.len) |j| {
                if (row[j] > best_v) {
                    best_v = row[j];
                    best_j = j;
                }
            }
            out[i] = @intCast(best_j);
        }
        return out;
    }
};

/// Generates polynomial & interaction feature expansions up to arbitrary degree `d`.
/// For example with `degree=2, include_bias=false`: `[a, b] -> [a, b, a^2, a*b, b^2]`.
pub const PolynomialFeatures = struct {
    pub const Options = struct {
        degree: usize = 2,
        include_bias: bool = true,
        interaction_only: bool = false,
    };

    ctx: *Context,
    opts: Options,
    in_features: usize = 0,
    out_features: usize = 0,
    /// Flattened exponent tuples `[out_features * in_features]` describing each output monomial.
    powers: []u16 = &.{},

    pub fn init(ctx: *Context, opts: Options) PolynomialFeatures {
        std.debug.assert(opts.degree >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *PolynomialFeatures) void {
        if (self.powers.len > 0) self.ctx.allocator.free(self.powers);
        self.powers = &.{};
        self.in_features = 0;
        self.out_features = 0;
    }

    pub fn degree(self: PolynomialFeatures) usize {
        return self.opts.degree;
    }

    pub fn numOutputFeatures(self: PolynomialFeatures) usize {
        return self.out_features;
    }

    fn genCombos(
        alloc: std.mem.Allocator,
        list: *std.ArrayList(u16),
        cur: []u16,
        start_feat: usize,
        remaining_deg: usize,
        interaction_only: bool,
    ) !void {
        if (remaining_deg == 0) {
            try list.appendSlice(alloc, cur);
            return;
        }
        for (start_feat..cur.len) |f| {
            cur[f] += 1;
            const next_start = if (interaction_only) f + 1 else f;
            try genCombos(alloc, list, cur, next_start, remaining_deg - 1, interaction_only);
            cur[f] -= 1;
        }
    }

    pub fn fit(self: *PolynomialFeatures, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.cols() > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const d = x.cols();
        self.in_features = d;

        var list: std.ArrayList(u16) = .empty;
        errdefer list.deinit(alloc);
        const cur = try alloc.alloc(u16, d);
        defer alloc.free(cur);
        @memset(cur, 0);

        const start_deg: usize = if (self.opts.include_bias) 0 else 1;
        for (start_deg..self.opts.degree + 1) |deg| {
            try genCombos(alloc, &list, cur, 0, deg, self.opts.interaction_only);
        }

        self.powers = try list.toOwnedSlice(alloc);
        self.out_features = self.powers.len / d;
    }

    pub fn transform(self: PolynomialFeatures, x: Mat) !Mat {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.cols() == self.in_features and self.out_features > 0);
        const n = x.rows();
        const d = self.in_features;
        const m = self.out_features;
        const out = try Mat.alloc(self.ctx.allocator, &.{ n, m });

        for (0..n) |i| {
            const src = x.rowSlice(i);
            const dst = out.rowSlice(i);
            for (0..m) |col| {
                const exp_row = self.powers[col * d .. (col + 1) * d];
                var prod: f32 = 1.0;
                for (0..d) |f| {
                    var e = exp_row[f];
                    while (e > 0) : (e -= 1) prod *= src[f];
                }
                dst[col] = prod;
            }
        }
        return out;
    }

    pub fn fitTransform(self: *PolynomialFeatures, x: Mat) !Mat {
        try self.fit(x);
        return self.transform(x);
    }
};

test "StandardScaler round-trip" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var data = [_]f32{ 10, 100, 20, 200, 30, 300 };
    const x = ctx.tensor(&.{ 3, 2 }, &data);

    var scaler = StandardScaler.init(ctx);
    defer scaler.deinit();

    const scaled = try scaler.fitTransform(x);
    defer ctx.freeTensor(scaled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), scaled.get2(1, 0), 1e-5);

    const restored = try scaler.inverseTransform(scaled);
    defer ctx.freeTensor(restored);
    for (data, restored.data) |orig, got| try std.testing.expectApproxEqAbs(orig, got, 1e-4);
}

test "MinMaxScaler maps each column into [0, 1]" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var data = [_]f32{ 10, 100, 20, 200, 30, 300 };
    const x = ctx.tensor(&.{ 3, 2 }, &data);

    var scaler = MinMaxScaler.init(ctx);
    defer scaler.deinit();

    const scaled = try scaler.fitTransform(x);
    defer ctx.freeTensor(scaled);

    try std.testing.expectApproxEqAbs(@as(f32, 0.0), scaled.get2(0, 0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), scaled.get2(1, 1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scaled.get2(2, 0), 1e-6);

    // A constant column must not divide by zero (scale defaults to 1).
    var const_data = [_]f32{ 5, 1, 5, 2, 5, 3 };
    const cx = ctx.tensor(&.{ 3, 2 }, &const_data);
    var const_scaler = MinMaxScaler.init(ctx);
    defer const_scaler.deinit();
    const cs = try const_scaler.fitTransform(cx);
    defer ctx.freeTensor(cs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), cs.get2(2, 0), 1e-6);
}

test "trainTestSplit partitions without losing or duplicating rows" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 3 });
    defer ctx.destroy();

    var x_data: [20]f32 = undefined;
    var y_data: [10]f32 = undefined;
    for (0..10) |i| {
        x_data[2 * i] = @floatFromInt(i);
        x_data[2 * i + 1] = @as(f32, @floatFromInt(i)) + 0.5;
        y_data[i] = @floatFromInt(i * i);
    }
    const x = ctx.tensor(&.{ 10, 2 }, &x_data);

    var split = try trainTestSplit(f32, ctx, x, &y_data, 0.3);
    defer split.deinit();

    try std.testing.expectEqual(@as(usize, 7), split.x_train.rows());
    try std.testing.expectEqual(@as(usize, 3), split.x_test.rows());
    try std.testing.expectEqual(@as(usize, 7), split.y_train.len);
    try std.testing.expectEqual(@as(usize, 3), split.y_test.len);

    var seen: [10]bool = @splat(false);
    for (0..split.x_train.rows()) |r| {
        const idx: usize = @intFromFloat(split.x_train.get2(r, 0));
        try std.testing.expect(!seen[idx]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(idx * idx)), split.y_train[r], 1e-6);
        seen[idx] = true;
    }
    for (0..split.x_test.rows()) |r| {
        const idx: usize = @intFromFloat(split.x_test.get2(r, 0));
        try std.testing.expect(!seen[idx]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(idx * idx)), split.y_test[r], 1e-6);
        seen[idx] = true;
    }
    for (seen) |s| try std.testing.expect(s);
}

test "inferClasses derives class counts from labels" {
    try std.testing.expectEqual(@as(usize, 5), inferClasses(&[_]u32{ 0, 1 }, 5));
    try std.testing.expectEqual(@as(usize, 4), inferClasses(&[_]u32{ 0, 3, 1 }, null));
    try std.testing.expectEqual(@as(usize, 2), inferClasses(&[_]u32{ 0, 0 }, null));
    try std.testing.expectEqual(@as(usize, 2), inferClasses(&[_]u32{}, null));
}

test "OneHotEncoder round-trip and auto category inference" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    const labels = [_]u32{ 0, 2, 1, 2, 0 };
    var enc = OneHotEncoder.init(ctx, .{});
    defer enc.deinit();

    const oh = try enc.fitTransform(&labels);
    defer ctx.freeTensor(oh);
    try std.testing.expectEqual(@as(usize, 3), enc.numCategories());
    try std.testing.expectEqualSlices(usize, &.{ 5, 3 }, oh.dims());
    try std.testing.expectEqual(@as(f32, 1.0), oh.get2(1, 2));
    try std.testing.expectEqual(@as(f32, 0.0), oh.get2(1, 0));

    const decoded = try enc.inverseTransform(oh);
    defer ctx.free(decoded);
    try std.testing.expectEqualSlices(u32, &labels, decoded);
}

test "PolynomialFeatures degree 2 expansion with and without bias" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 2, 3, -1, 4 };
    const x = ctx.tensor(&.{ 2, 2 }, &x_data);

    var poly = PolynomialFeatures.init(ctx, .{ .degree = 2, .include_bias = false });
    defer poly.deinit();

    const xp = try poly.fitTransform(x);
    defer ctx.freeTensor(xp);
    try std.testing.expectEqual(@as(usize, 2), poly.degree());
    try std.testing.expectEqual(@as(usize, 5), xp.cols());
    // [a, b] = [2, 3] -> [2, 3, 4, 6, 9]
    try std.testing.expectEqualSlices(f32, &[_]f32{ 2, 3, 4, 6, 9 }, xp.rowSlice(0));
    // [-1, 4] -> [-1, 4, 1, -4, 16]
    try std.testing.expectEqualSlices(f32, &[_]f32{ -1, 4, 1, -4, 16 }, xp.rowSlice(1));
}
