const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const inferClasses = @import("preprocessing.zig").inferClasses;

pub fn Fold(comptime YType: type) type {
    return struct {
        ctx: *Context,
        x_train: Mat,
        x_val: Mat,
        y_train: []YType,
        y_val: []YType,

        pub fn deinit(self: @This()) void {
            const alloc = self.ctx.allocator;
            self.x_train.deinit(alloc);
            self.x_val.deinit(alloc);
            alloc.free(self.y_train);
            alloc.free(self.y_val);
        }
    };
}

/// K-Fold Cross-Validation splitter returning materialized train/validation folds.
pub const KFold = struct {
    ctx: *Context,
    k: usize,
    indices: []usize,
    cur_fold: usize = 0,

    pub const FoldType = Fold;

    pub fn init(ctx: *Context, n_samples: usize, k: usize, shuffle: bool) !KFold {
        std.debug.assert(k >= 2 and k <= n_samples);
        const indices = try ctx.allocator.alloc(usize, n_samples);
        for (indices, 0..) |*slot, i| slot.* = i;
        if (shuffle) ctx.rng().shuffle(usize, indices);
        return .{ .ctx = ctx, .k = k, .indices = indices };
    }

    pub fn deinit(self: *KFold) void {
        self.ctx.allocator.free(self.indices);
    }

    pub fn reset(self: *KFold) void {
        self.cur_fold = 0;
    }

    pub fn nextFold(self: *KFold, comptime YType: type, x: Mat, y: []const YType) !?Fold(YType) {
        if (self.cur_fold >= self.k) return null;
        const alloc = self.ctx.allocator;
        const n = self.indices.len;
        const d = x.cols();
        const val_start = (self.cur_fold * n) / self.k;
        const val_end = ((self.cur_fold + 1) * n) / self.k;
        const n_val = val_end - val_start;
        const n_train = n - n_val;
        self.cur_fold += 1;

        const x_train = try Mat.alloc(alloc, &.{ n_train, d });
        errdefer x_train.deinit(alloc);
        const x_val = try Mat.alloc(alloc, &.{ n_val, d });
        errdefer x_val.deinit(alloc);
        const y_train = try alloc.alloc(YType, n_train);
        errdefer alloc.free(y_train);
        const y_val = try alloc.alloc(YType, n_val);
        errdefer alloc.free(y_val);

        var tr_i: usize = 0;
        var va_i: usize = 0;
        for (self.indices, 0..) |orig_idx, pos| {
            if (pos >= val_start and pos < val_end) {
                @memcpy(x_val.rowSlice(va_i), x.rowSlice(orig_idx));
                y_val[va_i] = y[orig_idx];
                va_i += 1;
            } else {
                @memcpy(x_train.rowSlice(tr_i), x.rowSlice(orig_idx));
                y_train[tr_i] = y[orig_idx];
                tr_i += 1;
            }
        }
        return .{ .ctx = self.ctx, .x_train = x_train, .x_val = x_val, .y_train = y_train, .y_val = y_val };
    }
};

/// Stratified K-Fold Cross-Validation splitter preserving exact class proportions in every fold.
pub const StratifiedKFold = struct {
    ctx: *Context,
    k: usize,
    /// Per-sample fold assignment (`0..k-1`).
    fold_ids: []usize,
    cur_fold: usize = 0,

    pub fn init(ctx: *Context, labels: []const u32, k: usize, shuffle: bool) !StratifiedKFold {
        std.debug.assert(k >= 2 and k <= labels.len);
        const alloc = ctx.allocator;
        const n = labels.len;
        const n_classes = inferClasses(labels, null);

        const fold_ids = try alloc.alloc(usize, n);
        errdefer alloc.free(fold_ids);

        // Group sample indices by class
        const class_counts = try alloc.alloc(usize, n_classes);
        defer alloc.free(class_counts);
        @memset(class_counts, 0);
        for (labels) |lbl| class_counts[lbl] += 1;

        const offsets = try alloc.alloc(usize, n_classes + 1);
        defer alloc.free(offsets);
        offsets[0] = 0;
        for (0..n_classes) |c| offsets[c + 1] = offsets[c] + class_counts[c];

        const grouped = try alloc.alloc(usize, n);
        defer alloc.free(grouped);
        const cursors = try alloc.dupe(usize, offsets[0..n_classes]);
        defer alloc.free(cursors);
        for (labels, 0..) |lbl, i| {
            grouped[cursors[lbl]] = i;
            cursors[lbl] += 1;
        }

        // Optionally shuffle within each class and deal round-robin across folds
        const rng = ctx.rng();
        var rr: usize = 0;
        for (0..n_classes) |c| {
            const slice = grouped[offsets[c]..offsets[c + 1]];
            if (shuffle and slice.len > 1) rng.shuffle(usize, slice);
            for (slice) |sample_idx| {
                fold_ids[sample_idx] = rr % k;
                rr += 1;
            }
        }

        return .{ .ctx = ctx, .k = k, .fold_ids = fold_ids };
    }

    pub fn deinit(self: *StratifiedKFold) void {
        self.ctx.allocator.free(self.fold_ids);
    }

    pub fn reset(self: *StratifiedKFold) void {
        self.cur_fold = 0;
    }

    pub fn nextFold(self: *StratifiedKFold, comptime YType: type, x: Mat, y: []const YType) !?Fold(YType) {
        if (self.cur_fold >= self.k) return null;
        const alloc = self.ctx.allocator;
        const n = self.fold_ids.len;
        const d = x.cols();
        const target_fold = self.cur_fold;
        self.cur_fold += 1;

        var n_val: usize = 0;
        for (self.fold_ids) |fid| {
            if (fid == target_fold) n_val += 1;
        }
        const n_train = n - n_val;

        const x_train = try Mat.alloc(alloc, &.{ n_train, d });
        errdefer x_train.deinit(alloc);
        const x_val = try Mat.alloc(alloc, &.{ n_val, d });
        errdefer x_val.deinit(alloc);
        const y_train = try alloc.alloc(YType, n_train);
        errdefer alloc.free(y_train);
        const y_val = try alloc.alloc(YType, n_val);
        errdefer alloc.free(y_val);

        var tr_i: usize = 0;
        var va_i: usize = 0;
        for (0..n) |i| {
            if (self.fold_ids[i] == target_fold) {
                @memcpy(x_val.rowSlice(va_i), x.rowSlice(i));
                y_val[va_i] = y[i];
                va_i += 1;
            } else {
                @memcpy(x_train.rowSlice(tr_i), x.rowSlice(i));
                y_train[tr_i] = y[i];
                tr_i += 1;
            }
        }
        return .{ .ctx = self.ctx, .x_train = x_train, .x_val = x_val, .y_train = y_train, .y_val = y_val };
    }
};

/// Exhaustive hyperparameter search over any `zoro.ml` estimator or `Pipeline` using K-Fold
/// (or automatic `StratifiedKFold` for classification `u32` labels), with optional automatic refit
/// of the best estimator on the full training set.
pub fn GridSearchCV(comptime EstimatorT: type) type {
    return struct {
        pub const Options = struct {
            cv: usize = 5,
            shuffle: bool = true,
            refit: bool = true,
        };

        ctx: *Context,
        opts: Options,
        candidates: std.ArrayList(EstimatorT.Options) = .empty,
        scores: []f32 = &.{},
        best_idx: usize = 0,
        best_score: f32 = -std.math.inf(f32),
        best_estimator: ?EstimatorT = null,

        const Self = @This();

        pub fn init(ctx: *Context, opts: Options) Self {
            std.debug.assert(opts.cv >= 2);
            return .{ .ctx = ctx, .opts = opts };
        }

        pub fn deinit(self: *Self) void {
            self.candidates.deinit(self.ctx.allocator);
            if (self.scores.len > 0) self.ctx.allocator.free(self.scores);
            self.scores = &.{};
            if (self.best_estimator) |*est| est.deinit();
            self.best_estimator = null;
        }

        pub fn addCandidate(self: *Self, candidate: EstimatorT.Options) !void {
            try self.candidates.append(self.ctx.allocator, candidate);
        }

        pub fn addCandidates(self: *Self, list: []const EstimatorT.Options) !void {
            try self.candidates.appendSlice(self.ctx.allocator, list);
        }

        pub fn fit(self: *Self, x: Mat, y: anytype) !void {
            const YSliceT = @TypeOf(y);
            const YElemT = std.meta.Elem(YSliceT);
            const y_slice: []const YElemT = y;
            if (self.candidates.items.len == 0) return error.NoCandidates;
            std.debug.assert(x.rank == 2 and x.rows() == y_slice.len and y_slice.len >= self.opts.cv);

            if (self.scores.len > 0) {
                self.ctx.allocator.free(self.scores);
                self.scores = &.{};
            }
            if (self.best_estimator) |*est| {
                est.deinit();
                self.best_estimator = null;
            }

            const n_cand = self.candidates.items.len;
            self.scores = try self.ctx.allocator.alloc(f32, n_cand);
            @memset(self.scores, 0);

            if (YElemT == u32) {
                var skf = try StratifiedKFold.init(self.ctx, y_slice, self.opts.cv, self.opts.shuffle);
                defer skf.deinit();
                try self.evalSplitter(&skf, YElemT, x, y_slice);
            } else {
                var kf = try KFold.init(self.ctx, y_slice.len, self.opts.cv, self.opts.shuffle);
                defer kf.deinit();
                try self.evalSplitter(&kf, YElemT, x, y_slice);
            }

            self.best_idx = 0;
            self.best_score = self.scores[0];
            for (self.scores[1..], 1..) |s, i| {
                if (s > self.best_score) {
                    self.best_score = s;
                    self.best_idx = i;
                }
            }

            if (self.opts.refit) {
                var est = EstimatorT.init(self.ctx, self.candidates.items[self.best_idx]);
                errdefer est.deinit();
                try est.fit(x, y_slice);
                self.best_estimator = est;
            }
        }

        fn evalSplitter(self: *Self, splitter: anytype, comptime YElemT: type, x: Mat, y_slice: []const YElemT) !void {
            var fold_count: usize = 0;
            while (try splitter.nextFold(YElemT, x, y_slice)) |fold| {
                defer fold.deinit();
                for (self.candidates.items, 0..) |cand, ci| {
                    var est = EstimatorT.init(self.ctx, cand);
                    defer est.deinit();
                    try est.fit(fold.x_train, fold.y_train);
                    self.scores[ci] += try est.score(fold.x_val, fold.y_val);
                }
                fold_count += 1;
            }
            const fc: f32 = @floatFromInt(fold_count);
            for (self.scores) |*s| s.* /= fc;
        }

        pub fn bestParams(self: Self) EstimatorT.Options {
            return self.candidates.items[self.best_idx];
        }

        pub fn bestScore(self: Self) f32 {
            return self.best_score;
        }

        pub fn cvScores(self: Self) []const f32 {
            return self.scores;
        }

        pub fn bestEstimator(self: *Self) *EstimatorT {
            return &self.best_estimator.?;
        }

        pub fn predict(self: Self, x: Mat) @TypeOf(self.best_estimator.?.predict(x)) {
            return self.best_estimator.?.predict(x);
        }

        pub fn score(self: Self, x: Mat, y: anytype) !f32 {
            return self.best_estimator.?.score(x, y);
        }
    };
}

test "KFold Context API partitions every sample once" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const y = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const x = ctx.tensor(&.{ 10, 1 }, &data);

    var kf = try KFold.init(ctx, 10, 5, false);
    defer kf.deinit();

    var seen: [10]bool = @splat(false);
    var folds: usize = 0;
    while (try kf.nextFold(u32, x, &y)) |fold| {
        defer fold.deinit();
        for (fold.y_val) |lbl| seen[lbl] = true;
        folds += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), folds);
    for (seen) |s| try std.testing.expect(s);
}

test "KFold uneven folds cover every sample exactly once" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 8 });
    defer ctx.destroy();

    var data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var y = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const x = ctx.tensor(&.{ 10, 1 }, &data);

    var kf = try KFold.init(ctx, 10, 3, true);
    defer kf.deinit();

    var val_count: [10]usize = @splat(0);
    var folds: usize = 0;
    var val_sizes: [3]usize = undefined;
    while (try kf.nextFold(u32, x, &y)) |fold| {
        defer fold.deinit();
        try std.testing.expectEqual(@as(usize, 10), fold.x_train.rows() + fold.x_val.rows());
        try std.testing.expectEqual(@as(usize, 10), fold.y_train.len + fold.y_val.len);
        for (fold.y_val) |lbl| val_count[lbl] += 1;
        val_sizes[folds] = fold.y_val.len;
        folds += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), folds);
    for (val_count) |c| try std.testing.expectEqual(@as(usize, 1), c);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 3, 3, 4 }, &val_sizes);
}

test "StratifiedKFold preserves imbalanced class ratio in every fold" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 4 });
    defer ctx.destroy();

    var x_data: [40]f32 = undefined;
    var y: [20]u32 = undefined;
    for (0..20) |i| {
        x_data[2 * i] = @floatFromInt(i);
        x_data[2 * i + 1] = @as(f32, @floatFromInt(i)) * 0.5;
        y[i] = if (i % 5 == 0) 1 else 0; // exactly 4 positives, 16 negatives
    }
    const x = ctx.tensor(&.{ 20, 2 }, &x_data);

    var skf = try StratifiedKFold.init(ctx, &y, 4, true);
    defer skf.deinit();

    var folds: usize = 0;
    while (try skf.nextFold(u32, x, &y)) |fold| {
        defer fold.deinit();
        try std.testing.expectEqual(@as(usize, 5), fold.y_val.len);
        var pos: usize = 0;
        for (fold.y_val) |lbl| {
            if (lbl == 1) pos += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), pos);
        folds += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), folds);
}

test "GridSearchCV selects best candidate and refits estimator" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 5 });
    defer ctx.destroy();
    const LogisticRegression = @import("linear.zig").LogisticRegression;

    var x_data = [_]f32{ -2, -2, -1.5, -1, -2.5, -0.5, 2, 2, 1.5, 1, 2.5, 0.5 };
    const y = [_]u32{ 0, 0, 0, 1, 1, 1 };
    const x = ctx.tensor(&.{ 6, 2 }, &x_data);

    var search = GridSearchCV(LogisticRegression).init(ctx, .{ .cv = 3 });
    defer search.deinit();

    try search.addCandidate(.{ .lr = 0.001, .epochs = 2 });
    try search.addCandidate(.{ .lr = 0.5, .epochs = 150 });
    try search.fit(x, &y);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), search.bestScore(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try search.score(x, &y), 1e-6);
}
