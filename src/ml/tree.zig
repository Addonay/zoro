const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

/// CART Decision Tree Classifier (Gini impurity).
pub const DecisionTreeClassifier = struct {
    pub const Options = struct {
        max_depth: usize = 8,
        min_samples_split: usize = 2,
        num_classes: ?usize = null,
    };

    const Node = struct {
        is_leaf: bool,
        feature: usize = 0,
        threshold: f32 = 0,
        left: usize = 0,
        right: usize = 0,
        label: u32 = 0,
    };

    ctx: *Context,
    opts: Options,
    nodes: std.ArrayList(Node) = .empty,
    num_classes: usize = 0,

    pub fn init(ctx: *Context, opts: Options) DecisionTreeClassifier {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *DecisionTreeClassifier) void {
        self.nodes.deinit(self.ctx.allocator);
    }

    pub fn fit(self: *DecisionTreeClassifier, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        const alloc = self.ctx.allocator;
        const num_classes = inferClasses(y, self.opts.num_classes);
        self.nodes.clearRetainingCapacity();
        self.num_classes = num_classes;

        const indices = try alloc.alloc(usize, x.rows());
        defer alloc.free(indices);
        for (indices, 0..) |*slot, i| slot.* = i;

        const counts = try alloc.alloc(usize, num_classes);
        defer alloc.free(counts);
        const lc = try alloc.alloc(usize, num_classes);
        defer alloc.free(lc);
        const rc = try alloc.alloc(usize, num_classes);
        defer alloc.free(rc);

        _ = try self.buildNode(x, y, indices, 0, counts, lc, rc);
    }

    fn giniFromCounts(counts: []const usize, total: usize) f32 {
        if (total == 0) return 0;
        const tf: f32 = @floatFromInt(total);
        var sum_sq: f32 = 0;
        for (counts) |c| {
            const p = @as(f32, @floatFromInt(c)) / tf;
            sum_sq += p * p;
        }
        return 1.0 - sum_sq;
    }

    fn buildNode(self: *DecisionTreeClassifier, x: Mat, y: []const u32, indices: []usize, depth: usize, counts: []usize, lc: []usize, rc: []usize) !usize {
        const alloc = self.ctx.allocator;
        @memset(counts, 0);
        for (indices) |idx| counts[y[idx]] += 1;

        var majority: u32 = 0;
        var max_c: usize = 0;
        for (counts, 0..) |c, cls| {
            if (c > max_c) {
                max_c = c;
                majority = @intCast(cls);
            }
        }

        const parent_gini = giniFromCounts(counts, indices.len);
        const node_id = self.nodes.items.len;
        try self.nodes.append(alloc, .{ .is_leaf = true, .label = majority });

        if (depth >= self.opts.max_depth or indices.len < self.opts.min_samples_split or parent_gini <= 1e-7) return node_id;

        const nf: f32 = @floatFromInt(indices.len);
        var best_gain: f32 = 0;
        var best_feat: usize = 0;
        var best_thresh: f32 = 0;

        const SortCtx = struct { x: Mat, feat: usize };
        for (0..x.cols()) |feat| {
            const ctx = SortCtx{ .x = x, .feat = feat };
            std.mem.sort(usize, indices, ctx, struct {
                fn lt(c: SortCtx, a: usize, b: usize) bool {
                    return c.x.get2(a, c.feat) < c.x.get2(b, c.feat);
                }
            }.lt);

            @memset(lc, 0);
            @memcpy(rc, counts);
            for (0..indices.len - 1) |pos| {
                const idx = indices[pos];
                lc[y[idx]] += 1;
                rc[y[idx]] -= 1;
                const v0 = x.get2(idx, feat);
                const v1 = x.get2(indices[pos + 1], feat);
                if (v0 == v1) continue;
                const nl = pos + 1;
                const nr = indices.len - nl;
                const gain = parent_gini - (@as(f32, @floatFromInt(nl)) * giniFromCounts(lc, nl) + @as(f32, @floatFromInt(nr)) * giniFromCounts(rc, nr)) / nf;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_feat = feat;
                    best_thresh = 0.5 * (v0 + v1);
                }
            }
        }
        if (best_gain <= 1e-7) return node_id;

        var split_pos: usize = 0;
        for (0..indices.len) |i| {
            if (x.get2(indices[i], best_feat) <= best_thresh) {
                std.mem.swap(usize, &indices[split_pos], &indices[i]);
                split_pos += 1;
            }
        }
        if (split_pos == 0 or split_pos == indices.len) return node_id;

        const left_id = try self.buildNode(x, y, indices[0..split_pos], depth + 1, counts, lc, rc);
        const right_id = try self.buildNode(x, y, indices[split_pos..], depth + 1, counts, lc, rc);
        self.nodes.items[node_id] = .{ .is_leaf = false, .feature = best_feat, .threshold = best_thresh, .left = left_id, .right = right_id, .label = majority };
        return node_id;
    }

    pub fn predictOne(self: DecisionTreeClassifier, row: []const f32) u32 {
        var cur: usize = 0;
        while (true) {
            const node = self.nodes.items[cur];
            if (node.is_leaf) return node.label;
            cur = if (row[node.feature] <= node.threshold) node.left else node.right;
        }
    }

    pub fn predictInto(self: DecisionTreeClassifier, x: Mat, out: []u32) void {
        std.debug.assert(x.rows() == out.len);
        for (0..x.rows()) |i| out[i] = self.predictOne(x.rowSlice(i));
    }

    pub fn predict(self: DecisionTreeClassifier, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: DecisionTreeClassifier, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

/// CART Decision Tree Regressor (MSE variance reduction).
pub const DecisionTreeRegressor = struct {
    pub const Options = struct {
        max_depth: usize = 8,
        min_samples_split: usize = 2,
    };

    const Node = struct {
        is_leaf: bool,
        feature: usize = 0,
        threshold: f32 = 0,
        left: usize = 0,
        right: usize = 0,
        value: f32 = 0,
    };

    ctx: *Context,
    opts: Options,
    nodes: std.ArrayList(Node) = .empty,

    pub fn init(ctx: *Context, opts: Options) DecisionTreeRegressor {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *DecisionTreeRegressor) void {
        self.nodes.deinit(self.ctx.allocator);
    }

    pub fn fit(self: *DecisionTreeRegressor, x: Mat, y: []const f32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and x.rows() > 0);
        const alloc = self.ctx.allocator;
        self.nodes.clearRetainingCapacity();

        const indices = try alloc.alloc(usize, x.rows());
        defer alloc.free(indices);
        for (indices, 0..) |*slot, i| slot.* = i;
        _ = try self.buildNode(x, y, indices, 0);
    }

    fn buildNode(self: *DecisionTreeRegressor, x: Mat, y: []const f32, indices: []usize, depth: usize) !usize {
        const alloc = self.ctx.allocator;
        var sum_y: f64 = 0;
        var sum_sq: f64 = 0;
        for (indices) |idx| {
            const v: f64 = y[idx];
            sum_y += v;
            sum_sq += v * v;
        }
        const nf: f64 = @floatFromInt(indices.len);
        const mean_y = sum_y / nf;
        const parent_sse = @max(0.0, sum_sq - (sum_y * sum_y) / nf);

        const node_id = self.nodes.items.len;
        try self.nodes.append(alloc, .{ .is_leaf = true, .value = @floatCast(mean_y) });
        if (depth >= self.opts.max_depth or indices.len < self.opts.min_samples_split or parent_sse <= 1e-9) return node_id;

        var best_reduction: f64 = 0;
        var best_feat: usize = 0;
        var best_thresh: f32 = 0;

        const SortCtx = struct { x: Mat, feat: usize };
        for (0..x.cols()) |feat| {
            const ctx = SortCtx{ .x = x, .feat = feat };
            std.mem.sort(usize, indices, ctx, struct {
                fn lt(c: SortCtx, a: usize, b: usize) bool {
                    return c.x.get2(a, c.feat) < c.x.get2(b, c.feat);
                }
            }.lt);

            var l_sum: f64 = 0;
            var l_sq: f64 = 0;
            for (0..indices.len - 1) |pos| {
                const idx = indices[pos];
                const v: f64 = y[idx];
                l_sum += v;
                l_sq += v * v;
                const v0 = x.get2(idx, feat);
                const v1 = x.get2(indices[pos + 1], feat);
                if (v0 == v1) continue;

                const nl: f64 = @floatFromInt(pos + 1);
                const nr: f64 = nf - nl;
                const r_sum = sum_y - l_sum;
                const r_sq = sum_sq - l_sq;
                const reduction = parent_sse - (@max(0.0, l_sq - (l_sum * l_sum) / nl) + @max(0.0, r_sq - (r_sum * r_sum) / nr));
                if (reduction > best_reduction) {
                    best_reduction = reduction;
                    best_feat = feat;
                    best_thresh = 0.5 * (v0 + v1);
                }
            }
        }
        if (best_reduction <= 1e-9) return node_id;

        var split_pos: usize = 0;
        for (0..indices.len) |i| {
            if (x.get2(indices[i], best_feat) <= best_thresh) {
                std.mem.swap(usize, &indices[split_pos], &indices[i]);
                split_pos += 1;
            }
        }
        if (split_pos == 0 or split_pos == indices.len) return node_id;

        const left_id = try self.buildNode(x, y, indices[0..split_pos], depth + 1);
        const right_id = try self.buildNode(x, y, indices[split_pos..], depth + 1);
        self.nodes.items[node_id] = .{ .is_leaf = false, .feature = best_feat, .threshold = best_thresh, .left = left_id, .right = right_id, .value = @floatCast(mean_y) };
        return node_id;
    }

    pub fn predictOne(self: DecisionTreeRegressor, row: []const f32) f32 {
        var cur: usize = 0;
        while (true) {
            const node = self.nodes.items[cur];
            if (node.is_leaf) return node.value;
            cur = if (row[node.feature] <= node.threshold) node.left else node.right;
        }
    }

    pub fn predictInto(self: DecisionTreeRegressor, x: Mat, out: []f32) void {
        std.debug.assert(x.rows() == out.len);
        for (0..x.rows()) |i| out[i] = self.predictOne(x.rowSlice(i));
    }

    pub fn predict(self: DecisionTreeRegressor, x: Mat) ![]f32 {
        const out = try self.ctx.allocator.alloc(f32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: DecisionTreeRegressor, x: Mat, y: []const f32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.r2Score(y, preds);
    }
};

test "DecisionTreeClassifier & Regressor Context API" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ -2, 0.5, 3, 0.5, 0.5, -2, 0.5, 3, 0.2, 0.2, 0.8, 0.8, 0.2, 0.8, 0.8, 0.2 };
    const y = [_]u32{ 0, 0, 0, 0, 1, 1, 1, 1 };
    const x = ctx.tensor(&.{ 8, 2 }, &x_data);

    var clf = DecisionTreeClassifier.init(ctx, .{ .max_depth = 5 });
    defer clf.deinit();
    try clf.fit(x, &y);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try clf.score(x, &y), 1e-6);

    var xr_data = [_]f32{ 1, 2, 3, 10, 11, 12 };
    const yr = [_]f32{ 1, 1, 1, 9, 9, 9 };
    const xr = ctx.tensor(&.{ 6, 1 }, &xr_data);

    var reg = DecisionTreeRegressor.init(ctx, .{ .max_depth = 2 });
    defer reg.deinit();
    try reg.fit(xr, &yr);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try reg.score(xr, &yr), 1e-6);
}

test "DecisionTree depth limits and predictInto" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const y = [_]u32{ 0, 0, 0, 0, 1, 1, 1, 1 };
    const x = ctx.tensor(&.{ 8, 1 }, &x_data);

    // A depth-0 stump can only predict one class -> not perfect.
    var stump = DecisionTreeClassifier.init(ctx, .{ .max_depth = 0 });
    defer stump.deinit();
    try stump.fit(x, &y);
    try std.testing.expect((try stump.score(x, &y)) <= 0.5);

    var full = DecisionTreeClassifier.init(ctx, .{ .max_depth = 8 });
    defer full.deinit();
    try full.fit(x, &y);
    var out: [8]u32 = undefined;
    full.predictInto(x, &out);
    try std.testing.expectEqualSlices(u32, &y, &out);

    // Regressor on a step function.
    var xr_data = [_]f32{ 0, 0.1, 0.2, 5, 5.1, 5.2 };
    const yr = [_]f32{ -1, -1, -1, 1, 1, 1 };
    const xr = ctx.tensor(&.{ 6, 1 }, &xr_data);
    var reg = DecisionTreeRegressor.init(ctx, .{ .max_depth = 3 });
    defer reg.deinit();
    try reg.fit(xr, &yr);
    const preds = try reg.predict(xr);
    defer ctx.free(preds);
    for (preds, yr) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-6);
}
