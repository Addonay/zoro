const std = @import("std");
const Mat = @import("../core/tensor.zig").Tensor(f32);
const Context = @import("../context.zig").Context;

/// Shuffling mini-batch loader that reuses a single batch buffer across all steps.
pub fn DataLoader(comptime LabelT: type) type {
    return struct {
        pub const Options = struct {
            batch_size: usize = 32,
            drop_last: bool = false,
        };

        pub const Batch = struct {
            x: Mat,
            y: []LabelT,
        };

        ctx: *Context,
        features: Mat, // [N, D]
        labels: []const LabelT, // [N]
        batch_size: usize,
        indices: []usize,
        x_batch: Mat,
        y_batch: []LabelT,
        cursor: usize = 0,
        drop_last: bool,

        const Self = @This();

        pub fn init(ctx: *Context, features: Mat, labels: []const LabelT, opts: Options) !Self {
            std.debug.assert(features.rank == 2 and features.isContiguous() and features.rows() == labels.len);
            const n = features.rows();
            const indices = try ctx.allocator.alloc(usize, n);
            errdefer ctx.allocator.free(indices);
            for (indices, 0..) |*slot, i| slot.* = i;

            const x_batch = try Mat.alloc(ctx.allocator, &.{ opts.batch_size, features.cols() });
            errdefer x_batch.deinit(ctx.allocator);
            const y_batch = try ctx.allocator.alloc(LabelT, opts.batch_size);

            return .{
                .ctx = ctx,
                .features = features,
                .labels = labels,
                .batch_size = opts.batch_size,
                .indices = indices,
                .x_batch = x_batch,
                .y_batch = y_batch,
                .drop_last = opts.drop_last,
            };
        }

        pub fn deinit(self: *Self) void {
            self.ctx.allocator.free(self.indices);
            self.x_batch.deinit(self.ctx.allocator);
            self.ctx.allocator.free(self.y_batch);
        }

        pub fn reset(self: *Self, shuffle: bool) void {
            self.cursor = 0;
            if (shuffle) self.ctx.rng().shuffle(usize, self.indices);
        }

        pub fn numBatches(self: Self) usize {
            const n = self.indices.len;
            return if (self.drop_last) n / self.batch_size else (n + self.batch_size - 1) / self.batch_size;
        }

        pub fn next(self: *Self) ?Batch {
            const n = self.indices.len;
            if (self.cursor >= n) return null;
            const remaining = n - self.cursor;
            if (self.drop_last and remaining < self.batch_size) return null;

            const cur_bs = @min(self.batch_size, remaining);
            for (0..cur_bs) |i| {
                const src_i = self.indices[self.cursor + i];
                @memcpy(self.x_batch.rowSlice(i), self.features.rowSlice(src_i));
                self.y_batch[i] = self.labels[src_i];
            }
            self.cursor += cur_bs;

            return .{
                .x = self.x_batch.sliceRows(0, cur_bs),
                .y = self.y_batch[0..cur_bs],
            };
        }
    };
}

test "DataLoader batch sizes, drop_last, and shuffle coverage" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 4 });
    defer ctx.destroy();

    var x_data: [10 * 2]f32 = undefined;
    var y: [10]u32 = undefined;
    for (0..10) |i| {
        x_data[2 * i] = @floatFromInt(i);
        x_data[2 * i + 1] = @as(f32, @floatFromInt(i)) + 0.5;
        y[i] = @intCast(i);
    }
    const features = ctx.tensor(&.{ 10, 2 }, &x_data);

    var dl = try DataLoader(u32).init(ctx, features, &y, .{ .batch_size = 4 });
    defer dl.deinit();
    try std.testing.expectEqual(@as(usize, 3), dl.numBatches());

    dl.reset(false);
    var sizes: [3]usize = undefined;
    var bi: usize = 0;
    var total: usize = 0;
    while (dl.next()) |batch| {
        sizes[bi] = batch.y.len;
        try std.testing.expectEqual(@as(usize, batch.y.len), batch.x.rows());
        // Labels align with the feature rows in the reused batch buffer.
        for (0..batch.y.len) |r| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(batch.y[r])), batch.x.get2(r, 0), 1e-6);
        }
        total += batch.y.len;
        bi += 1;
    }
    try std.testing.expectEqualSlices(usize, &[_]usize{ 4, 4, 2 }, &sizes);
    try std.testing.expectEqual(@as(usize, 10), total);

    var dl_drop = try DataLoader(u32).init(ctx, features, &y, .{ .batch_size = 4, .drop_last = true });
    defer dl_drop.deinit();
    try std.testing.expectEqual(@as(usize, 2), dl_drop.numBatches());
    dl_drop.reset(false);
    var batches: usize = 0;
    while (dl_drop.next()) |_| batches += 1;
    try std.testing.expectEqual(@as(usize, 2), batches);

    // Shuffled epoch still visits every sample exactly once.
    dl.reset(true);
    var seen: [10]bool = @splat(false);
    while (dl.next()) |batch| {
        for (batch.y) |lbl| {
            try std.testing.expect(!seen[lbl]);
            seen[lbl] = true;
        }
    }
    for (seen) |s| try std.testing.expect(s);
}
