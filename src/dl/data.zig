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
