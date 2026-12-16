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
        pub const empty: Self = .{
            .rank = 0,
            .shape = .{ 0, 0, 0, 0, 0, 0 },
            .strides = .{ 0, 0, 0, 0, 0, 0 },
            .data = &.{},
        };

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

        /// Zero-copy range view along `axis` covering `[start, start + length)`.
        /// Works for any rank (1..6) and preserves all strides, so chained `narrow` calls never allocate.
        pub fn narrow(self: Self, axis: usize, start: usize, length: usize) Self {
            std.debug.assert(axis < self.rank);
            std.debug.assert(start + length <= self.shape[axis]);
            var out = self;
            out.shape[axis] = length;
            out.data = self.data[start * self.strides[axis] ..];
            return out;
        }

        /// Index-select along `axis`: replaces dimension `axis` with `indices.len` slices
        /// selected from `self` at `indices[k]`. Works for any rank (1..6) and strided views.
        pub fn gather(self: Self, allocator: std.mem.Allocator, indices: []const usize, axis: usize) !Self {
            if (axis >= self.rank) return error.InvalidAxis;
            if (indices.len == 0) return error.EmptyIndices;
            for (indices) |idx| {
                if (idx >= self.shape[axis]) return error.IndexOutOfBounds;
            }

            var out_shape: [max_rank]usize = self.shape;
            out_shape[axis] = indices.len;
            const out = try alloc(allocator, out_shape[0..self.rank]);

            // Fast contiguous row-gather path for axis == 0
            if (axis == 0 and self.isContiguous()) {
                const row_elems = if (self.rank == 1) 1 else self.strides[0];
                for (indices, 0..) |src_idx, dst_idx| {
                    const src_off = src_idx * row_elems;
                    const dst_off = dst_idx * row_elems;
                    @memcpy(out.data[dst_off .. dst_off + row_elems], self.data[src_off .. src_off + row_elems]);
                }
                return out;
            }

            var coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            var src_coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            const total = out.numel();
            for (0..total) |_| {
                const c = coords[0..self.rank];
                @memcpy(src_coords[0..self.rank], c);
                src_coords[axis] = indices[c[axis]];
                out.data[out.offsetOf(c)] = self.data[self.offsetOf(src_coords[0..self.rank])];
                advanceCoords(out.dims(), c);
            }
            return out;
        }

        /// Constant-pads each axis `d` with `pads[d][0]` leading and `pads[d][1]` trailing elements of `pad_val`.
        pub fn pad(self: Self, allocator: std.mem.Allocator, pads: []const [2]usize, pad_val: T) !Self {
            if (pads.len != self.rank) return error.InvalidPadding;
            var out_shape: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (0..self.rank) |d| {
                out_shape[d] = self.shape[d] + pads[d][0] + pads[d][1];
            }
            const out = try full(allocator, out_shape[0..self.rank], pad_val);

            var coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            var dst_coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
            const total = self.numel();
            for (0..total) |_| {
                const c = coords[0..self.rank];
                for (0..self.rank) |d| dst_coords[d] = c[d] + pads[d][0];
                out.data[out.offsetOf(dst_coords[0..self.rank])] = self.data[self.offsetOf(c)];
                advanceCoords(self.dims(), c);
            }
            return out;
        }

        /// Concatenates `tensors` along `axis`. All inputs must share the same rank and non-concat dimensions.
        pub fn concat(allocator: std.mem.Allocator, tensors: []const Self, axis: usize) !Self {
            if (tensors.len == 0) return error.EmptyTensorList;
            const rank = tensors[0].rank;
            if (axis >= rank) return error.InvalidAxis;

            var out_shape: [max_rank]usize = tensors[0].shape;
            out_shape[axis] = 0;
            for (tensors) |t| {
                if (t.rank != rank) return error.ShapeMismatch;
                for (0..rank) |d| {
                    if (d != axis and t.shape[d] != out_shape[d]) return error.ShapeMismatch;
                }
                out_shape[axis] += t.shape[axis];
            }

            const out = try alloc(allocator, out_shape[0..rank]);
            var axis_off: usize = 0;
            for (tensors) |t| {
                if (axis == 0 and t.isContiguous()) {
                    const elem_off = axis_off * out.strides[0];
                    const n = t.numel();
                    @memcpy(out.data[elem_off .. elem_off + n], t.data[0..n]);
                } else {
                    const dst_view = out.narrow(axis, axis_off, t.shape[axis]);
                    dst_view.copyFrom(t);
                }
                axis_off += t.shape[axis];
            }
            return out;
        }

        /// Stacks equal-shape `tensors` along a new dimension inserted at `axis` (`0..rank`).
        pub fn stack(allocator: std.mem.Allocator, tensors: []const Self, axis: usize) !Self {
            if (tensors.len == 0) return error.EmptyTensorList;
            const src_rank = tensors[0].rank;
            if (src_rank >= max_rank or axis > src_rank) return error.InvalidAxis;
            for (tensors[1..]) |t| {
                if (!t.sameShape(tensors[0])) return error.ShapeMismatch;
            }

            var out_shape: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (0..axis) |d| out_shape[d] = tensors[0].shape[d];
            out_shape[axis] = tensors.len;
            for (axis..src_rank) |d| out_shape[d + 1] = tensors[0].shape[d];

            const out = try alloc(allocator, out_shape[0 .. src_rank + 1]);
            for (tensors, 0..) |t, ti| {
                var dst_coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
                var src_coords: [max_rank]usize = .{ 0, 0, 0, 0, 0, 0 };
                dst_coords[axis] = ti;
                const total = t.numel();
                for (0..total) |_| {
                    const sc = src_coords[0..src_rank];
                    for (0..axis) |d| dst_coords[d] = sc[d];
                    for (axis..src_rank) |d| dst_coords[d + 1] = sc[d];
                    out.data[out.offsetOf(dst_coords[0 .. src_rank + 1])] = t.data[t.offsetOf(sc)];
                    advanceCoords(t.dims(), sc);
                }
            }
            return out;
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

/// Top-level helper for concatenating tensors along `axis`.
pub fn concat(comptime T: type, allocator: std.mem.Allocator, tensors: []const Tensor(T), axis: usize) !Tensor(T) {
    return Tensor(T).concat(allocator, tensors, axis);
}

/// Top-level helper for stacking equal-shape tensors along a new `axis`.
pub fn stack(comptime T: type, allocator: std.mem.Allocator, tensors: []const Tensor(T), axis: usize) !Tensor(T) {
    return Tensor(T).stack(allocator, tensors, axis);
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

test "Tensor factories, clone, contiguous and reshape" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    const z = try T.zeros(allocator, &.{ 2, 3 });
    defer z.deinit(allocator);
    for (z.data) |v| try std.testing.expectEqual(@as(f32, 0), v);

    const o = try T.ones(allocator, &.{4});
    defer o.deinit(allocator);
    for (o.data) |v| try std.testing.expectEqual(@as(f32, 1), v);
    try std.testing.expectEqual(@as(usize, 4), o.numel());

    const f = try T.full(allocator, &.{ 3, 2 }, 7.5);
    defer f.deinit(allocator);
    for (f.data) |v| try std.testing.expectEqual(@as(f32, 7.5), v);

    var prng = std.Random.DefaultPrng.init(3);
    const ru = try T.randUniform(allocator, &.{32}, prng.random(), -1.0, 1.0);
    defer ru.deinit(allocator);
    for (ru.data) |v| try std.testing.expect(v >= -1.0 and v <= 1.0);

    const rn = try T.randNormal(allocator, &.{ 8, 8 }, prng.random(), 0.0, 1.0);
    defer rn.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 64), rn.numel());

    const src = try T.alloc(allocator, &.{ 2, 2 });
    defer src.deinit(allocator);
    @memcpy(src.data, &[_]f32{ 1, 2, 3, 4 });

    const cloned = try src.clone(allocator);
    defer cloned.deinit(allocator);
    try std.testing.expect(cloned.sameShape(src));
    try std.testing.expectEqualSlices(f32, src.data, cloned.data);

    const view = src.transpose2d();
    try std.testing.expect(!view.isContiguous());
    const mat = try view.contiguous(allocator);
    defer mat.deinit(allocator);
    try std.testing.expect(mat.isContiguous());
    try std.testing.expectEqual(@as(f32, 3), mat.get2(0, 1));
    try std.testing.expectEqual(@as(f32, 2), mat.get2(1, 0));

    const reshaped = src.reshape(&.{4});
    try std.testing.expectEqual(@as(usize, 1), reshaped.rank);
    try std.testing.expectEqual(@as(f32, 4), reshaped.get1(3));
}

test "Tensor rank 1..6 accessors and coordinate helpers" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    var t1 = try T.alloc(allocator, &.{5});
    defer t1.deinit(allocator);
    for (t1.data, 0..) |*v, i| v.* = @floatFromInt(i);
    try std.testing.expectEqual(@as(f32, 3), t1.get1(3));
    t1.at1(3).* = 33;
    try std.testing.expectEqual(@as(f32, 33), t1.get1(3));

    var t3 = try T.alloc(allocator, &.{ 2, 3, 4 });
    defer t3.deinit(allocator);
    for (t3.data, 0..) |*v, i| v.* = @floatFromInt(i);
    try std.testing.expectEqual(@as(f32, t3.data[1 * 12 + 2 * 4 + 3]), t3.get3(1, 2, 3));
    t3.at3(1, 2, 3).* = -1;
    try std.testing.expectEqual(@as(f32, -1), t3.get3(1, 2, 3));

    var t4 = try T.alloc(allocator, &.{ 2, 2, 2, 2 });
    defer t4.deinit(allocator);
    for (t4.data, 0..) |*v, i| v.* = @floatFromInt(i);
    try std.testing.expectEqual(@as(f32, t4.data[1 * 8 + 0 * 4 + 1 * 2 + 1]), t4.get4(1, 0, 1, 1));
    t4.at4(0, 1, 0, 1).* = 99;
    try std.testing.expectEqual(@as(f32, 99), t4.get4(0, 1, 0, 1));

    // Rank 5 and rank 6 merely need to construct and address correctly.
    var t6 = try T.alloc(allocator, &.{ 2, 1, 3, 1, 2, 2 });
    defer t6.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 6), t6.rank);
    try std.testing.expectEqual(@as(usize, 24), t6.numel());
    const coords = [_]usize{ 1, 0, 2, 0, 1, 1 };
    const off = t6.offsetOf(&coords);
    try std.testing.expectEqual(@as(usize, ((((1 * 1 + 0) * 3 + 2) * 1 + 0) * 2 + 1) * 2 + 1), off);

    var c = [_]usize{ 0, 0, 0 };
    T.advanceCoords(&.{ 2, 3, 2 }, &c);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 0, 0, 1 }, &c);
    for (0..5) |_| T.advanceCoords(&.{ 2, 3, 2 }, &c);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 0, 0 }, &c);
}

test "Tensor slicing, non-contiguous fill/copy, and broadcast errors" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    var x = try T.alloc(allocator, &.{ 4, 3 });
    defer x.deinit(allocator);
    for (x.data, 0..) |*v, i| v.* = @floatFromInt(i);

    const rows = x.sliceRows(1, 3);
    try std.testing.expectEqual(@as(usize, 2), rows.rows());
    try std.testing.expectEqual(@as(f32, 3), rows.get2(0, 0));

    const row = x.rowSlice(2);
    try std.testing.expectEqual(@as(f32, 6), row[0]);
    try std.testing.expectEqual(@as(f32, 8), row[2]);

    // fill() through a transposed (non-contiguous) view writes the underlying storage.
    const tr = x.transpose2d();
    tr.fill(-7.0);
    for (x.data) |v| try std.testing.expectEqual(@as(f32, -7.0), v);

    var dst = try T.zeros(allocator, &.{ 3, 4 });
    defer dst.deinit(allocator);
    dst.copyFrom(tr);
    try std.testing.expectEqual(@as(f32, -7.0), dst.get2(0, 0));

    try std.testing.expectError(error.IncompatibleBroadcastShape, x.broadcastTo(&.{ 5, 3 }));
    try std.testing.expectError(error.IncompatibleBroadcastShape, T.broadcastShape(&.{ 2, 3 }, &.{ 4, 3 }));
}

test "Tensor formatting for rank 1, rank 2, and higher ranks" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    const v = T.fromSlice(&.{3}, try allocator.alloc(f32, 3));
    defer v.deinit(allocator);
    @memcpy(v.data, &[_]f32{ 1.5, -2.0, 0.25 });
    const v_str = try std.fmt.allocPrint(allocator, "{f}", .{v});
    defer allocator.free(v_str);
    try std.testing.expect(std.mem.indexOf(u8, v_str, "1.50") != null);

    const m = try T.zeros(allocator, &.{ 2, 2 });
    defer m.deinit(allocator);
    const m_str = try std.fmt.allocPrint(allocator, "{f}", .{m});
    defer allocator.free(m_str);
    try std.testing.expect(std.mem.indexOf(u8, m_str, "┌─") != null);
    try std.testing.expect(std.mem.indexOf(u8, m_str, "└─") != null);

    const h = try T.zeros(allocator, &.{ 2, 2, 2 });
    defer h.deinit(allocator);
    const h_str = try std.fmt.allocPrint(allocator, "{f}", .{h});
    defer allocator.free(h_str);
    try std.testing.expect(std.mem.indexOf(u8, h_str, "Tensor(shape=") != null);
}

test "rank-1 tensor broadcasts up to rank 6 with zero strides" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    const v = try T.alloc(allocator, &.{3});
    defer v.deinit(allocator);
    @memcpy(v.data, &[_]f32{ 4, 5, 6 });

    const bc = try v.broadcastTo(&.{ 2, 1, 3, 1, 3 });
    try std.testing.expectEqual(@as(usize, 5), bc.rank);
    for (0..bc.rank) |d| {
        if (bc.shape[d] > 1 and d != 4) try std.testing.expectEqual(@as(usize, 0), bc.strides[d]);
    }
    try std.testing.expectEqual(@as(usize, 1), bc.strides[4]);
    try std.testing.expectEqual(@as(f32, 6), bc.data[bc.offsetOf(&.{ 1, 0, 2, 0, 2 })]);

    // Rank-6 target shape is still supported; rank 7 is rejected.
    const bc6 = try v.broadcastTo(&.{ 2, 1, 3, 1, 2, 3 });
    try std.testing.expectEqual(@as(usize, 6), bc6.rank);
    try std.testing.expectError(error.IncompatibleBroadcastShape, v.broadcastTo(&.{ 2, 1, 3, 1, 2, 4 }));
}

test "Tensor narrow, concat, stack, gather, and pad" {
    const allocator = std.testing.allocator;
    const T = Tensor(f32);

    // narrow (chained zero-copy views)
    const x = try T.alloc(allocator, &.{ 6, 4 });
    defer x.deinit(allocator);
    for (x.data, 0..) |*v, i| v.* = @floatFromInt(i);
    const sub = x.narrow(0, 2, 3).narrow(1, 1, 2);
    try std.testing.expectEqualSlices(usize, &.{ 3, 2 }, sub.dims());
    try std.testing.expectEqual(@as(f32, 9), sub.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 18), sub.get2(2, 1));

    // concat along axis 0 and axis 1
    const a = try T.full(allocator, &.{ 2, 3 }, 1.0);
    defer a.deinit(allocator);
    const b = try T.full(allocator, &.{ 2, 3 }, 2.0);
    defer b.deinit(allocator);
    const c0 = try concat(f32, allocator, &.{ a, b }, 0);
    defer c0.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 4, 3 }, c0.dims());
    try std.testing.expectEqual(@as(f32, 1.0), c0.get2(1, 2));
    try std.testing.expectEqual(@as(f32, 2.0), c0.get2(2, 0));

    const c1 = try concat(f32, allocator, &.{ a, b }, 1);
    defer c1.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 2, 6 }, c1.dims());
    try std.testing.expectEqual(@as(f32, 1.0), c1.get2(0, 2));
    try std.testing.expectEqual(@as(f32, 2.0), c1.get2(0, 3));

    // stack along new axis
    const st = try stack(f32, allocator, &.{ a, b }, 1);
    defer st.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 2, 2, 3 }, st.dims());
    try std.testing.expectEqual(@as(f32, 1.0), st.get3(0, 0, 0));
    try std.testing.expectEqual(@as(f32, 2.0), st.get3(0, 1, 0));

    // gather along axis 0 and axis 1
    const g0 = try x.gather(allocator, &.{ 5, 0, 2 }, 0);
    defer g0.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 3, 4 }, g0.dims());
    try std.testing.expectEqual(@as(f32, 20), g0.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 0), g0.get2(1, 0));
    try std.testing.expectEqual(@as(f32, 8), g0.get2(2, 0));

    const g1 = try x.gather(allocator, &.{ 3, 1 }, 1);
    defer g1.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 6, 2 }, g1.dims());
    try std.testing.expectEqual(@as(f32, 3), g1.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 5), g1.get2(1, 1));

    // pad
    const p = try a.pad(allocator, &.{ .{ 1, 1 }, .{ 2, 1 } }, -1.0);
    defer p.deinit(allocator);
    try std.testing.expectEqualSlices(usize, &.{ 4, 6 }, p.dims());
    try std.testing.expectEqual(@as(f32, -1.0), p.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 1.0), p.get2(1, 2));
    try std.testing.expectEqual(@as(f32, 1.0), p.get2(2, 4));
    try std.testing.expectEqual(@as(f32, -1.0), p.get2(2, 5));
}
