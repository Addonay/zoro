//! Mixed precision (`f16`) and group-quantized `int8` (`Q8_0`) / `int4` (`Q4_0`) inference primitives.
//! Enables 2x-7x memory reduction and 4-way SIMD + multi-threaded quantized matmul for LLM & edge deployment.

const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;
const SpinPool = @import("pool.zig").SpinPool;
const ops = @import("ops.zig");

/// Group-quantized 8-bit signed tensor (`Q8_0`): every block of 32 floats shares one `f32` scale (~3.5x smaller).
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

    /// Quantized matmul `dest [M, N] = x [M, K] @ W_q8^T [K, N]` using 4-way N-blocked SIMD FMA
    /// (loads each activation vector once and reuses it across 4 output columns).
    pub fn matmulRightTransposed(self: QuantizedQ8, dest: Tensor(f32), x: Tensor(f32)) void {
        self.matmulRightTransposedPool(dest, x, null);
    }

    /// Multi-threaded 4-way SIMD quantized matmul using `SpinPool`.
    pub fn matmulRightTransposedPool(self: QuantizedQ8, dest: Tensor(f32), x: Tensor(f32), pool: ?*SpinPool) void {
        std.debug.assert(dest.rank == 2 and x.rank == 2 and dest.isContiguous() and x.isContiguous());
        std.debug.assert(dest.rows() == x.rows() and dest.cols() == self.rows and x.cols() == self.cols);

        if (pool) |p| {
            if (p.num_workers > 0 and self.rows >= 16 and x.rows() * self.rows * self.cols >= 65_536) {
                const Ctx = struct { q: QuantizedQ8, dest: Tensor(f32), x: Tensor(f32) };
                const ctx = Ctx{ .q = self, .dest = dest, .x = x };
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        c.q.matmulColsRange(c.dest, c.x, start, end);
                    }
                }.run;
                p.parallelFor(self.rows, 4, &ctx, worker);
                return;
            }
        }
        self.matmulColsRange(dest, x, 0, self.rows);
    }

    fn matmulColsRange(self: QuantizedQ8, dest: Tensor(f32), x: Tensor(f32), n_start: usize, n_end: usize) void {
        const Vec = @Vector(8, f32);
        const IVec = @Vector(8, i8);
        const gpr = self.groups_per_row;
        const full_groups = self.cols / group_size;
        const tail = self.cols - full_groups * group_size;

        for (0..x.rows()) |m| {
            const x_row = x.rowSlice(m);
            const d_row = dest.rowSlice(m);

            var n: usize = n_start;
            while (n + 4 <= n_end) : (n += 4) {
                var sum0: f32 = 0;
                var sum1: f32 = 0;
                var sum2: f32 = 0;
                var sum3: f32 = 0;

                for (0..full_groups) |g| {
                    const base = g * group_size;
                    const q0 = self.quants[((n + 0) * gpr + g) * group_size ..];
                    const q1 = self.quants[((n + 1) * gpr + g) * group_size ..];
                    const q2 = self.quants[((n + 2) * gpr + g) * group_size ..];
                    const q3 = self.quants[((n + 3) * gpr + g) * group_size ..];

                    var a0: Vec = @splat(0);
                    var a1: Vec = @splat(0);
                    var a2: Vec = @splat(0);
                    var a3: Vec = @splat(0);

                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const xv: Vec = x_row[base + off ..][0..8].*;
                        a0 = @mulAdd(Vec, @as(Vec, @floatFromInt(@as(IVec, q0[off..][0..8].*))), xv, a0);
                        a1 = @mulAdd(Vec, @as(Vec, @floatFromInt(@as(IVec, q1[off..][0..8].*))), xv, a1);
                        a2 = @mulAdd(Vec, @as(Vec, @floatFromInt(@as(IVec, q2[off..][0..8].*))), xv, a2);
                        a3 = @mulAdd(Vec, @as(Vec, @floatFromInt(@as(IVec, q3[off..][0..8].*))), xv, a3);
                    }
                    sum0 += @reduce(.Add, a0) * self.scales[(n + 0) * gpr + g];
                    sum1 += @reduce(.Add, a1) * self.scales[(n + 1) * gpr + g];
                    sum2 += @reduce(.Add, a2) * self.scales[(n + 2) * gpr + g];
                    sum3 += @reduce(.Add, a3) * self.scales[(n + 3) * gpr + g];
                }
                if (tail > 0) {
                    const g = full_groups;
                    const base = g * group_size;
                    inline for (0..4) |dn| {
                        const q_blk = self.quants[((n + dn) * gpr + g) * group_size ..];
                        var s: f32 = 0;
                        for (0..tail) |k| s += @as(f32, @floatFromInt(q_blk[k])) * x_row[base + k];
                        const scaled = s * self.scales[(n + dn) * gpr + g];
                        switch (dn) {
                            0 => sum0 += scaled,
                            1 => sum1 += scaled,
                            2 => sum2 += scaled,
                            3 => sum3 += scaled,
                            else => unreachable,
                        }
                    }
                }
                d_row[n + 0] = sum0;
                d_row[n + 1] = sum1;
                d_row[n + 2] = sum2;
                d_row[n + 3] = sum3;
            }
            while (n < n_end) : (n += 1) {
                var sum: f32 = 0;
                for (0..full_groups) |g| {
                    const base = g * group_size;
                    const q_blk = self.quants[(n * gpr + g) * group_size ..];
                    var acc: Vec = @splat(0);
                    inline for (0..4) |chunk| {
                        const off = chunk * 8;
                        const qv: IVec = q_blk[off..][0..8].*;
                        acc = @mulAdd(Vec, @as(Vec, @floatFromInt(qv)), x_row[base + off ..][0..8].*, acc);
                    }
                    sum += @reduce(.Add, acc) * self.scales[n * gpr + g];
                }
                if (tail > 0) {
                    const g = full_groups;
                    const base = g * group_size;
                    const q_blk = self.quants[(n * gpr + g) * group_size ..];
                    var s: f32 = 0;
                    for (0..tail) |k| s += @as(f32, @floatFromInt(q_blk[k])) * x_row[base + k];
                    sum += s * self.scales[n * gpr + g];
                }
                d_row[n] = sum;
            }
        }
    }
};

/// Group-quantized 4-bit symmetric tensor (`Q4_0`): 2 weights packed per byte (group size 32 -> ~6.4x memory reduction!).
/// Stored as unsigned nibbles `0..15` representing signed values `-8..+7` (`q_signed = nibble - 8`).
pub const QuantizedQ4 = struct {
    pub const group_size: usize = 32;
    pub const bytes_per_group: usize = group_size / 2;

    rows: usize,
    cols: usize,
    scales: []f32, // [rows * groups_per_row]
    packed_nibbles: []u8, // [rows * groups_per_row * 16]
    groups_per_row: usize,

    pub fn quantize2d(allocator: std.mem.Allocator, src: Tensor(f32)) !QuantizedQ4 {
        std.debug.assert(src.rank == 2 and src.isContiguous());
        const r = src.rows();
        const c = src.cols();
        const gpr = (c + group_size - 1) / group_size;

        const scales = try allocator.alloc(f32, r * gpr);
        errdefer allocator.free(scales);
        const packed_nibbles = try allocator.alloc(u8, r * gpr * bytes_per_group);
        @memset(packed_nibbles, 0x88); // nibble 8 -> zero after subtracting 8

        for (0..r) |i| {
            const row = src.rowSlice(i);
            for (0..gpr) |g| {
                const start = g * group_size;
                const end = @min(start + group_size, c);
                var max_abs: f32 = 0;
                for (start..end) |j| max_abs = @max(max_abs, @abs(row[j]));

                const scale = if (max_abs > 0) max_abs / 7.0 else 0.0;
                const inv_scale = if (scale > 0) 1.0 / scale else 0.0;
                scales[i * gpr + g] = scale;

                const dst = packed_nibbles[(i * gpr + g) * bytes_per_group ..];
                for (0..bytes_per_group) |bi| {
                    const idx_lo = start + bi;
                    const idx_hi = start + bi + bytes_per_group;
                    const q_lo: u8 = if (idx_lo < end)
                        @intCast(@as(i32, @intFromFloat(std.math.clamp(@round(row[idx_lo] * inv_scale), -8.0, 7.0))) + 8)
                    else
                        8;
                    const q_hi: u8 = if (idx_hi < end)
                        @intCast(@as(i32, @intFromFloat(std.math.clamp(@round(row[idx_hi] * inv_scale), -8.0, 7.0))) + 8)
                    else
                        8;
                    dst[bi] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                }
            }
        }

        return .{
            .rows = r,
            .cols = c,
            .scales = scales,
            .packed_nibbles = packed_nibbles,
            .groups_per_row = gpr,
        };
    }

    pub fn deinit(self: QuantizedQ4, allocator: std.mem.Allocator) void {
        allocator.free(self.scales);
        allocator.free(self.packed_nibbles);
    }

    pub fn dequantize(self: QuantizedQ4, allocator: std.mem.Allocator) !Tensor(f32) {
        const out = try Tensor(f32).alloc(allocator, &.{ self.rows, self.cols });
        for (0..self.rows) |i| {
            const dst = out.rowSlice(i);
            for (0..self.groups_per_row) |g| {
                const scale = self.scales[i * self.groups_per_row + g];
                const src = self.packed_nibbles[(i * self.groups_per_row + g) * bytes_per_group ..];
                const start = g * group_size;
                for (0..bytes_per_group) |bi| {
                    const byte = src[bi];
                    const lo: i32 = @as(i32, byte & 0x0F) - 8;
                    const hi: i32 = @as(i32, byte >> 4) - 8;
                    if (start + bi < self.cols) dst[start + bi] = @as(f32, @floatFromInt(lo)) * scale;
                    if (start + bi + bytes_per_group < self.cols) dst[start + bi + bytes_per_group] = @as(f32, @floatFromInt(hi)) * scale;
                }
            }
        }
        return out;
    }

    /// SIMD 4-bit quantized matmul `dest [M, N] = x [M, K] @ W_q4^T [K, N]` with optional `SpinPool`.
    pub fn matmulRightTransposed(self: QuantizedQ4, dest: Tensor(f32), x: Tensor(f32), pool: ?*SpinPool) void {
        std.debug.assert(dest.rank == 2 and x.rank == 2 and dest.isContiguous() and x.isContiguous());
        std.debug.assert(dest.rows() == x.rows() and dest.cols() == self.rows and x.cols() == self.cols);

        if (pool) |p| {
            if (p.num_workers > 0 and self.rows >= 16 and x.rows() * self.rows * self.cols >= 65_536) {
                const Ctx = struct { q: QuantizedQ4, dest: Tensor(f32), x: Tensor(f32) };
                const ctx = Ctx{ .q = self, .dest = dest, .x = x };
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        c.q.matmulColsRange(c.dest, c.x, start, end);
                    }
                }.run;
                p.parallelFor(self.rows, 4, &ctx, worker);
                return;
            }
        }
        self.matmulColsRange(dest, x, 0, self.rows);
    }

    fn matmulColsRange(self: QuantizedQ4, dest: Tensor(f32), x: Tensor(f32), n_start: usize, n_end: usize) void {
        const Vec = @Vector(8, f32);
        const U8Vec = @Vector(8, u8);
        const I16Vec = @Vector(8, i16);
        const mask_lo: U8Vec = @splat(0x0F);
        const bias_8: I16Vec = @splat(8);

        const gpr = self.groups_per_row;
        const full_groups = self.cols / group_size;

        for (0..x.rows()) |m| {
            const x_row = x.rowSlice(m);
            const d_row = dest.rowSlice(m);
            for (n_start..n_end) |n| {
                var sum: f32 = 0;
                for (0..full_groups) |g| {
                    const base = g * group_size;
                    const p_blk = self.packed_nibbles[(n * gpr + g) * bytes_per_group ..];
                    var acc: Vec = @splat(0);
                    inline for (0..2) |half| {
                        const off = half * 8;
                        const raw: U8Vec = p_blk[off..][0..8].*;
                        const lo_i: I16Vec = @as(I16Vec, @intCast(raw & mask_lo)) - bias_8;
                        const hi_i: I16Vec = @as(I16Vec, @intCast(raw >> @splat(4))) - bias_8;
                        acc = @mulAdd(Vec, @as(Vec, @floatFromInt(lo_i)), x_row[base + off ..][0..8].*, acc);
                        acc = @mulAdd(Vec, @as(Vec, @floatFromInt(hi_i)), x_row[base + bytes_per_group + off ..][0..8].*, acc);
                    }
                    sum += @reduce(.Add, acc) * self.scales[n * gpr + g];
                }
                if (full_groups < gpr) {
                    const g = full_groups;
                    const base = g * group_size;
                    const p_blk = self.packed_nibbles[(n * gpr + g) * bytes_per_group ..];
                    var s: f32 = 0;
                    for (0..bytes_per_group) |bi| {
                        const byte = p_blk[bi];
                        const lo: f32 = @floatFromInt(@as(i32, byte & 0x0F) - 8);
                        const hi: f32 = @floatFromInt(@as(i32, byte >> 4) - 8);
                        if (base + bi < self.cols) s += lo * x_row[base + bi];
                        if (base + bytes_per_group + bi < self.cols) s += hi * x_row[base + bytes_per_group + bi];
                    }
                    sum += s * self.scales[n * gpr + g];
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

test "QuantizedQ8 and QuantizedQ4 round-trip and SIMD matmul match f32 within quantization tolerance" {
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
    const q4 = try QuantizedQ4.quantize2d(allocator, w);
    defer q4.deinit(allocator);

    var w_deq = try q.dequantize(allocator);
    defer w_deq.deinit(allocator);
    for (w.data, w_deq.data) |orig, got| {
        try std.testing.expectApproxEqAbs(orig, got, 0.02);
    }

    var w4_deq = try q4.dequantize(allocator);
    defer w4_deq.deinit(allocator);
    for (w.data, w4_deq.data) |orig, got| {
        try std.testing.expectApproxEqAbs(orig, got, 0.16);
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

    var q4_out = try Mat.zeros(allocator, &.{ 4, 16 });
    defer q4_out.deinit(allocator);
    q4.matmulRightTransposed(q4_out, x, null);
    for (ref.data, q4_out.data) |exp, got| {
        try std.testing.expectApproxEqAbs(exp, got, 1.2);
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

    var w = try Mat.zeros(allocator, &.{ 3, 40 });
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
    try std.testing.expectEqual(@as(f32, 0.0), q.scales[0]);

    const deq = try q.dequantize(allocator);
    defer deq.deinit(allocator);
    for (w.data, deq.data) |orig, got| try std.testing.expectApproxEqAbs(orig, got, 0.05);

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
