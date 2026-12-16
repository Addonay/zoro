const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);

/// K-Fold Cross-Validation splitter returning materialized train/validation folds.
pub const KFold = struct {
    ctx: *Context,
    k: usize,
    indices: []usize,
    cur_fold: usize = 0,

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
