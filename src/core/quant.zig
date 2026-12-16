//! Mixed precision (`f16`) and group-quantized `int8` (`Q8_0`) inference primitives.
//! Enables 2x-4x memory reduction and fast SIMD quantized matmul for LLM & edge deployment.

const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;
const ops = @import("ops.zig");

/// Group-quantized 8-bit signed tensor (`Q8_0`): every block of `group_size` floats shares one `f32` scale.
pub const QuantizedQ8 = struct {
    pub const group_size: usize = 32;

    rows: usize,
    cols: usize,
    scales: []f32, // [rows * groups_per_row]
    quants: []i8, // [rows * padded_cols]
    groups_per_row: usize,

    pub fn quantize2d(allocator: std.mem.Allocator, src: Tensor(f32)) !QuantizedQ8 {
        std.debug.assert(src.rank == 2 and src.isContiguous());
        const r = src.rows();
        const c = src.cols();
        const gpr = (c + group_size - 1) / group_size;

        const scales = try allocator.alloc(f32, r * gpr);
        errdefer allocator.free(scales);
        const quants = try allocator.alloc(i8, r * gpr * group_size);
        @memset(quants, 0);

        for (0..r) |i| {
            const row = src.rowSlice(i);
            for (0..gpr) |g| {
                const start = g * group_size;
                const end = @min(start + group_size, c);
                var max_abs: f32 = 0;
                for (start..end) |j| max_abs = @max(max_abs, @abs(row[j]));

                const scale = if (max_abs > 0) max_abs / 127.0 else 0.0;
                const inv_scale = if (scale > 0) 1.0 / scale else 0.0;
                scales[i * gpr + g] = scale;

                const q_dst = quants[(i * gpr + g) * group_size ..];
                for (start..end) |j| {
                    const q = std.math.clamp(@round(row[j] * inv_scale), -127.0, 127.0);
                    q_dst[j - start] = @intFromFloat(q);
                }
            }
        }

        return .{
            .rows = r,
            .cols = c,
            .scales = scales,
            .quants = quants,
            .groups_per_row = gpr,
        };
    }

    pub fn deinit(self: QuantizedQ8, allocator: std.mem.Allocator) void {
        allocator.free(self.scales);
        allocator.free(self.quants);
    }

    pub fn dequantize(self: QuantizedQ8, allocator: std.mem.Allocator) !Tensor(f32) {
        const out = try Tensor(f32).alloc(allocator, &.{ self.rows, self.cols });
        for (0..self.rows) |i| {
            const dst = out.rowSlice(i);
            for (0..self.groups_per_row) |g| {
                const scale = self.scales[i * self.groups_per_row + g];
                const q_src = self.quants[(i * self.groups_per_row + g) * group_size ..];
                const start = g * group_size;
                const end = @min(start + group_size, self.cols);
                for (start..end) |j| {
                    dst[j] = @as(f32, @floatFromInt(q_src[j - start])) * scale;
                }
            }
        }
        return out;
    }

    /// Quantized matrix-vector / matrix-matrix multiply: `dest [M, N] = x [M, K] @ W_q8^T [K, N]`
    /// where `W_q8` is stored as `[N, K]` (typical Linear weight layout for quantized LLM inference).
    pub fn matmulRightTransposed(self: QuantizedQ8, dest: Tensor(f32), x: Tensor(f32)) void {
        std.debug.assert(dest.rank == 2 and x.rank == 2 and dest.isContiguous() and x.isContiguous());
        std.debug.assert(dest.rows() == x.rows() and dest.cols() == self.rows and x.cols() == self.cols);

        const Vec = @Vector(8, f32);
        const IVec = @Vector(8, i8);

        for (0..x.rows()) |m| {
            const x_row = x.rowSlice(m);
            const d_row = dest.rowSlice(m);
            for (0..self.rows) |n| {
                var sum: f32 = 0;
                for (0..self.groups_per_row) |g| {
                    const scale = self.scales[n * self.groups_per_row + g];
                    const q_blk = self.quants[(n * self.groups_per_row + g) * group_size ..];
                    const base = g * group_size;
                    const rem = self.cols - base;

                    var acc: Vec = @splat(0);
                    if (rem >= group_size) {
                        inline for (0..4) |chunk| {
                            const off = chunk * 8;
                            const qv: IVec = q_blk[off..][0..8].*;
                            const qf: Vec = @floatFromInt(qv);
                            const xv: Vec = x_row[base + off ..][0..8].*;
                            acc = @mulAdd(Vec, qf, xv, acc);
                        }
                        sum += @reduce(.Add, acc) * scale;
                    } else {
                        var s_blk: f32 = 0;
                        for (0..rem) |k| s_blk += @as(f32, @floatFromInt(q_blk[k])) * x_row[base + k];
                        sum += s_blk * scale;
                    }
                }
                d_row[n] = sum;
            }
        }
    }
};

/// Convert f32 slice to IEEE-754 f16 slice (2x memory savings).
pub fn toF16(allocator: std.mem.Allocator, src: []const f32) ![]f16 {
    const out = try allocator.alloc(f16, src.len);
    for (src, out) |v, *d| d.* = @floatCast(v);
    return out;
}

pub fn fromF16(allocator: std.mem.Allocator, src: []const f16) ![]f32 {
    const out = try allocator.alloc(f32, src.len);
    for (src, out) |v, *d| d.* = @floatCast(v);
    return out;
}

test "QuantizedQ8 round-trip and matmul match f32 within quantization tolerance" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);

    var prng = std.Random.DefaultPrng.init(77);
    const rng = prng.random();

    var w = try Mat.randUniform(allocator, &.{ 16, 67 }, rng, -1.0, 1.0);
    defer w.deinit(allocator);
    var x = try Mat.randUniform(allocator, &.{ 4, 67 }, rng, -1.0, 1.0);
    defer x.deinit(allocator);

    const q = try QuantizedQ8.quantize2d(allocator, w);
    defer q.deinit(allocator);

    var w_deq = try q.dequantize(allocator);
    defer w_deq.deinit(allocator);
    for (w.data, w_deq.data) |orig, got| {
        try std.testing.expectApproxEqAbs(orig, got, 0.02);
    }

    var ref = try Mat.zeros(allocator, &.{ 4, 16 });
    defer ref.deinit(allocator);
    for (0..4) |i| {
        for (0..16) |j| ref.at2(i, j).* = ops.dot(f32, x.rowSlice(i), w.rowSlice(j));
    }

    var q_out = try Mat.zeros(allocator, &.{ 4, 16 });
    defer q_out.deinit(allocator);
    q.matmulRightTransposed(q_out, x);

    for (ref.data, q_out.data) |exp, got| {
        try std.testing.expectApproxEqAbs(exp, got, 0.15);
    }
}

test "f16 conversion round-trips exactly representable values" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ 0, 1, -1, 0.5, -0.25, 2, 1024, -2048 };
    const half = try toF16(allocator, &src);
    defer allocator.free(half);
    const back = try fromF16(allocator, half);
    defer allocator.free(back);
    try std.testing.expectEqualSlices(f32, &src, back);

    const empty_h = try toF16(allocator, &[_]f32{});
    defer allocator.free(empty_h);
    try std.testing.expectEqual(@as(usize, 0), empty_h.len);
}

test "QuantizedQ8 handles all-zero rows and ragged group tails" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);

    var w = try Mat.zeros(allocator, &.{ 3, 40 }); // group_size=32 -> groups [0..32) and [32..40)
    defer w.deinit(allocator);
    w.rowSlice(1)[0] = 1e-3;
    w.rowSlice(1)[1] = -2e-3;
    w.rowSlice(2)[0] = 5;
    w.rowSlice(2)[1] = -5;
    w.rowSlice(2)[2] = 5;
    w.rowSlice(2)[3] = -5;

    const q = try QuantizedQ8.quantize2d(allocator, w);
    defer q.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), q.groups_per_row);
    try std.testing.expectEqual(@as(f32, 0.0), q.scales[0]); // all-zero row -> zero scale

    const deq = try q.dequantize(allocator);
    defer deq.deinit(allocator);
    for (w.data, deq.data) |orig, got| try std.testing.expectApproxEqAbs(orig, got, 0.05);

    // matmulRightTransposed with a 40-wide K and 2 query rows.
    var x = try Mat.alloc(allocator, &.{ 2, 40 });
    defer x.deinit(allocator);
    for (x.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3.0;
    var out = try Mat.zeros(allocator, &.{ 2, 3 });
    defer out.deinit(allocator);
    q.matmulRightTransposed(out, x);

    for (0..2) |i| {
        for (0..3) |j| {
            const expected = ops.dot(f32, x.rowSlice(i), deq.rowSlice(j));
            try std.testing.expectApproxEqAbs(expected, out.get2(i, j), 0.1);
        }
    }
}
