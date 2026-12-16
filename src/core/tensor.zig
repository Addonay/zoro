const std = @import("std");

pub const max_rank = 6;

/// N-dimensional strided tensor view (rank 1..6) with inline metadata,
/// NumPy/PyTorch-style broadcasting, zero-copy `transpose2d`/`permute`/`slice`,
/// and explicit allocator ownership.
pub fn Tensor(comptime T: type) type {
    comptime {
        if (@typeInfo(T) != .float) {
            @compileError("Tensor element type must be a floating-point type");
        }
    }

    return struct {
        rank: usize,
        shape: [max_rank]usize,
        strides: [max_rank]usize,
        data: []T,

        const Self = @This();
        pub const Scalar = T;

        pub fn fromSlice(shape_in: []const usize, data: []T) Self {
            std.debug.assert(shape_in.len >= 1 and shape_in.len <= max_rank);
            var shape: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };
            var strides: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };

            var total: usize = 1;
            var d: usize = shape_in.len;
            while (d > 0) {
                d -= 1;
                shape[d] = shape_in[d];
                strides[d] = total;
                total *= shape_in[d];
            }
            std.debug.assert(data.len >= total);

            return .{
                .rank = shape_in.len,
                .shape = shape,
                .strides = strides,
                .data = data,
            };
        }

        pub fn alloc(allocator: std.mem.Allocator, shape_in: []const usize) !Self {
            var total: usize = 1;
            for (shape_in) |dim| total *= dim;
            const data = try allocator.alloc(T, total);
            return fromSlice(shape_in, data);
        }

        pub fn zeros(allocator: std.mem.Allocator, shape_in: []const usize) !Self {
            const t = try alloc(allocator, shape_in);
            @memset(t.data, 0);
            return t;
        }

        pub fn ones(allocator: std.mem.Allocator, shape_in: []const usize) !Self {
            const t = try alloc(allocator, shape_in);
            @memset(t.data, 1);
            return t;
        }

        pub fn full(allocator: std.mem.Allocator, shape_in: []const usize, value: T) !Self {
            const t = try alloc(allocator, shape_in);
            @memset(t.data, value);
            return t;
        }

        pub fn randUniform(allocator: std.mem.Allocator, shape_in: []const usize, rng: std.Random, low: T, high: T) !Self {
            const t = try alloc(allocator, shape_in);
            const span = high - low;
            for (t.data) |*v| v.* = low + rng.float(T) * span;
            return t;
        }

        pub fn randNormal(allocator: std.mem.Allocator, shape_in: []const usize, rng: std.Random, mean_val: T, std_val: T) !Self {
            const t = try alloc(allocator, shape_in);
            for (t.data) |*v| v.* = mean_val + rng.floatNorm(T) * std_val;
            return t;
        }

        pub fn clone(self: Self, allocator: std.mem.Allocator) !Self {
            const out = try alloc(allocator, self.dims());
            out.copyFrom(self);
            return out;
        }

        /// Materializes any non-contiguous (permuted / transposed / broadcast) view into a fresh contiguous tensor.
        pub fn contiguous(self: Self, allocator: std.mem.Allocator) !Self {
            const out = try alloc(allocator, self.dims());
            out.copyFrom(self);
            return out;
        }

        pub fn deinit(self: Self, allocator: std.mem.Allocator) void {
            allocator.free(self.data);
        }

        pub inline fn dims(self: *const Self) []const usize {
            return self.shape[0..self.rank];
        }

        pub inline fn numel(self: Self) usize {
            var n: usize = 1;
            for (0..self.rank) |d| n *= self.shape[d];
            return n;
        }

        pub inline fn rows(self: Self) usize {
            std.debug.assert(self.rank == 2);
            return self.shape[0];
        }

        pub inline fn cols(self: Self) usize {
            std.debug.assert(self.rank == 2);
            return self.shape[1];
        }

        pub inline fn rowStride(self: Self) usize {
            std.debug.assert(self.rank == 2);
            return self.strides[0];
        }

        pub inline fn colStride(self: Self) usize {
            std.debug.assert(self.rank == 2);
            return self.strides[1];
        }

        pub fn isContiguous(self: Self) bool {
            var expected: usize = 1;
            var d: usize = self.rank;
            while (d > 0) {
                d -= 1;
                if (self.shape[d] > 1 and self.strides[d] != expected) return false;
                expected *= self.shape[d];
            }
            return true;
        }

        pub fn sameShape(self: Self, other: Self) bool {
            if (self.rank != other.rank) return false;
            for (0..self.rank) |d| {
                if (self.shape[d] != other.shape[d]) return false;
            }
            return true;
        }

        pub inline fn offsetOf(self: Self, coords: []const usize) usize {
            std.debug.assert(coords.len == self.rank);
            var off: usize = 0;
            for (0..self.rank) |d| {
                std.debug.assert(coords[d] < self.shape[d]);
                off += coords[d] * self.strides[d];
            }
            return off;
        }

        pub inline fn at1(self: Self, i: usize) *T {
            std.debug.assert(self.rank == 1 and i < self.shape[0]);
            return &self.data[i * self.strides[0]];
        }

        pub inline fn get1(self: Self, i: usize) T {
            std.debug.assert(self.rank == 1 and i < self.shape[0]);
            return self.data[i * self.strides[0]];
        }

        pub inline fn at2(self: Self, i: usize, j: usize) *T {
            std.debug.assert(self.rank == 2 and i < self.shape[0] and j < self.shape[1]);
            return &self.data[i * self.strides[0] + j * self.strides[1]];
        }

        pub inline fn get2(self: Self, i: usize, j: usize) T {
            std.debug.assert(self.rank == 2 and i < self.shape[0] and j < self.shape[1]);
            return self.data[i * self.strides[0] + j * self.strides[1]];
        }

        pub inline fn at3(self: Self, i: usize, j: usize, k: usize) *T {
            std.debug.assert(self.rank == 3 and i < self.shape[0] and j < self.shape[1] and k < self.shape[2]);
            return &self.data[i * self.strides[0] + j * self.strides[1] + k * self.strides[2]];
        }

        pub inline fn get3(self: Self, i: usize, j: usize, k: usize) T {
            std.debug.assert(self.rank == 3 and i < self.shape[0] and j < self.shape[1] and k < self.shape[2]);
            return self.data[i * self.strides[0] + j * self.strides[1] + k * self.strides[2]];
        }

        pub inline fn at4(self: Self, n: usize, c: usize, h: usize, w: usize) *T {
            std.debug.assert(self.rank == 4 and n < self.shape[0] and c < self.shape[1] and h < self.shape[2] and w < self.shape[3]);
            return &self.data[n * self.strides[0] + c * self.strides[1] + h * self.strides[2] + w * self.strides[3]];
        }

        pub inline fn get4(self: Self, n: usize, c: usize, h: usize, w: usize) T {
            std.debug.assert(self.rank == 4 and n < self.shape[0] and c < self.shape[1] and h < self.shape[2] and w < self.shape[3]);
            return self.data[n * self.strides[0] + c * self.strides[1] + h * self.strides[2] + w * self.strides[3]];
        }

        /// Zero-copy 2D transpose view.
        pub fn transpose2d(self: Self) Self {
            std.debug.assert(self.rank == 2);
            return self.permute(&.{ 1, 0 });
        }

        /// Zero-copy arbitrary axis permutation (e.g. `permute(&.{ 0, 2, 1, 3 })`).
        pub fn permute(self: Self, order: []const usize) Self {
            std.debug.assert(order.len == self.rank);
            var out = self;
            for (order, 0..) |src_axis, dst_axis| {
                std.debug.assert(src_axis < self.rank);
                out.shape[dst_axis] = self.shape[src_axis];
                out.strides[dst_axis] = self.strides[src_axis];
            }
            return out;
        }

        /// Zero-copy NumPy/PyTorch-style broadcast view to `target_shape` (uses stride 0 on broadcast axes).
        pub fn broadcastTo(self: Self, target_shape: []const usize) !Self {
            if (target_shape.len < self.rank or target_shape.len > max_rank) return error.IncompatibleBroadcastShape;
            var out = Self{
                .rank = target_shape.len,
                .shape = .{ 1, 1, 1, 1, 1, 1 },
                .strides = .{ 0, 0, 0, 0, 0, 0 },
                .data = self.data,
            };
            const lead = target_shape.len - self.rank;
            for (0..lead) |d| {
                out.shape[d] = target_shape[d];
                out.strides[d] = 0;
            }
            for (0..self.rank) |i| {
                const td = target_shape[lead + i];
                const sd = self.shape[i];
                if (sd == td) {
                    out.shape[lead + i] = td;
                    out.strides[lead + i] = self.strides[i];
                } else if (sd == 1) {
                    out.shape[lead + i] = td;
                    out.strides[lead + i] = 0;
                } else {
                    return error.IncompatibleBroadcastShape;
                }
            }
            return out;
        }

        /// Computes the broadcasted output shape of two shapes, returning `rank` and `shape` array.
        pub fn broadcastShape(a_dims: []const usize, b_dims: []const usize) !struct { rank: usize, shape: [max_rank]usize } {
            const out_rank = @max(a_dims.len, b_dims.len);
            if (out_rank > max_rank) return error.IncompatibleBroadcastShape;
            var out_shape: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (0..out_rank) |i| {
                const a_d = if (i < a_dims.len) a_dims[a_dims.len - 1 - i] else 1;
                const b_d = if (i < b_dims.len) b_dims[b_dims.len - 1 - i] else 1;
                if (a_d != b_d and a_d != 1 and b_d != 1) return error.IncompatibleBroadcastShape;
                out_shape[out_rank - 1 - i] = @max(a_d, b_d);
            }
            return .{ .rank = out_rank, .shape = out_shape };
        }

        /// Zero-copy contiguous row slice `[start, end)` for a 2D tensor.
        pub fn sliceRows(self: Self, start: usize, end: usize) Self {
            std.debug.assert(self.rank == 2 and self.isContiguous());
            std.debug.assert(start <= end and end <= self.shape[0]);
            const cols_n = self.shape[1];
            return fromSlice(&.{ end - start, cols_n }, self.data[start * cols_n .. end * cols_n]);
        }

        /// Zero-copy single row slice `[]T` for row-major 2D tensors.
        pub inline fn rowSlice(self: Self, i: usize) []T {
            std.debug.assert(self.rank == 2 and self.strides[1] == 1 and i < self.shape[0]);
            const off = i * self.strides[0];
            return self.data[off .. off + self.shape[1]];
        }

        pub fn reshape(self: Self, new_shape: []const usize) Self {
            std.debug.assert(self.isContiguous());
            var total: usize = 1;
            for (new_shape) |d| total *= d;
            std.debug.assert(total == self.numel());
            return fromSlice(new_shape, self.data[0..total]);
        }

        pub fn fill(self: Self, value: T) void {
            if (self.isContiguous()) {
                @memset(self.data[0..self.numel()], value);
                return;
            }
            var coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            const total = self.numel();
            for (0..total) |_| {
                self.data[self.offsetOf(coords[0..self.rank])] = value;
                advanceCoords(self.dims(), coords[0..self.rank]);
            }
        }

        pub fn copyFrom(self: Self, src: Self) void {
            std.debug.assert(self.sameShape(src));
            if (self.isContiguous() and src.isContiguous()) {
                @memcpy(self.data[0..self.numel()], src.data[0..src.numel()]);
                return;
            }
            var coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            const total = self.numel();
            for (0..total) |_| {
                const c = coords[0..self.rank];
                self.data[self.offsetOf(c)] = src.data[src.offsetOf(c)];
                advanceCoords(self.dims(), c);
            }
        }

        pub fn advanceCoords(shape: []const usize, coords: []usize) void {
            var d: usize = shape.len;
            while (d > 0) {
                d -= 1;
                coords[d] += 1;
                if (coords[d] < shape[d]) return;
                coords[d] = 0;
            }
        }

        pub fn format(self: Self, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            if (self.rank == 1) {
                try writer.writeAll("[");
                for (0..self.shape[0]) |i| try writer.print("  {d:6.2}", .{self.get1(i)});
                try writer.writeAll("  ]\n");
                return;
            }
            if (self.rank == 2) {
                const inner_spaces = self.shape[1] * 8;
                try writer.writeAll("┌─");
                try writer.splatByteAll(' ', inner_spaces);
                try writer.writeAll("─┐\n");

                for (0..self.shape[0]) |i| {
                    try writer.writeAll("│");
                    for (0..self.shape[1]) |j| try writer.print("  {d:6.2}", .{self.get2(i, j)});
                    try writer.writeAll("  │\n");
                }

                try writer.writeAll("└─");
                try writer.splatByteAll(' ', inner_spaces);
                try writer.writeAll("─┘\n");
                return;
            }
            try writer.print("Tensor(shape={any}, numel={d})\n", .{ self.dims(), self.numel() });
        }
    };
}

test "Tensor N-D permute, contiguous, and broadcasting" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    // 4D permute [1, 2, 3, 2] -> [1, 3, 2, 2]
    var x = try T.alloc(allocator, &.{ 1, 2, 3, 2 });
    defer x.deinit(allocator);
    for (x.data, 0..) |*v, i| v.* = @floatFromInt(i);

    const p = x.permute(&.{ 0, 2, 1, 3 });
    try std.testing.expectEqual(@as(f32, x.get4(0, 1, 2, 1)), p.get4(0, 2, 1, 1));

    var c = try p.contiguous(allocator);
    defer c.deinit(allocator);
    try std.testing.expect(c.isContiguous());
    try std.testing.expectEqual(p.get4(0, 2, 1, 1), c.get4(0, 2, 1, 1));

    // Broadcast [3, 1] and [1, 4] -> [3, 4]
    const bshape = try T.broadcastShape(&.{ 3, 1 }, &.{ 1, 4 });
    try std.testing.expectEqual(@as(usize, 2), bshape.rank);
    try std.testing.expectEqual(@as(usize, 3), bshape.shape[0]);
    try std.testing.expectEqual(@as(usize, 4), bshape.shape[1]);

    var col = try T.alloc(allocator, &.{ 3, 1 });
    defer col.deinit(allocator);
    @memcpy(col.data, &[_]f32{ 10, 20, 30 });
    const bc = try col.broadcastTo(bshape.shape[0..bshape.rank]);
    try std.testing.expectEqual(@as(f32, 20), bc.get2(1, 3));
}
