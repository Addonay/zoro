const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;

/// SIMD dot product of two equal-length slices.
pub fn dot(comptime T: type, a: []const T, b: []const T) T {
    std.debug.assert(a.len == b.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);

    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + V <= a.len) : (i += V) {
        const av: Vec = a[i..][0..V].*;
        const bv: Vec = b[i..][0..V].*;
        acc = @mulAdd(Vec, av, bv, acc);
    }
    var total: T = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        total += a[i] * b[i];
    }
    return total;
}

/// SIMD squared Euclidean distance `sum_i (a[i] - b[i])^2`.
pub fn sqDist(comptime T: type, a: []const T, b: []const T) T {
    std.debug.assert(a.len == b.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);

    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + V <= a.len) : (i += V) {
        const av: Vec = a[i..][0..V].*;
        const bv: Vec = b[i..][0..V].*;
        const d = av - bv;
        acc = @mulAdd(Vec, d, d, acc);
    }
    var total: T = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) {
        const d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

/// SIMD `y[i] += alpha * x[i]`.
pub fn axpy(comptime T: type, alpha: T, x: []const T, y: []T) void {
    std.debug.assert(x.len == y.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    const av: Vec = @splat(alpha);

    var i: usize = 0;
    while (i + V <= x.len) : (i += V) {
        const xv: Vec = x[i..][0..V].*;
        const yv: Vec = y[i..][0..V].*;
        y[i..][0..V].* = @mulAdd(Vec, av, xv, yv);
    }
    while (i < x.len) : (i += 1) {
        y[i] += alpha * x[i];
    }
}

pub fn addSlice(comptime T: type, dest: []T, a: []const T, b: []const T) void {
    std.debug.assert(dest.len == a.len and dest.len == b.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    var i: usize = 0;
    while (i + V <= dest.len) : (i += V) {
        const av: Vec = a[i..][0..V].*;
        const bv: Vec = b[i..][0..V].*;
        dest[i..][0..V].* = av + bv;
    }
    while (i < dest.len) : (i += 1) dest[i] = a[i] + b[i];
}

pub fn subSlice(comptime T: type, dest: []T, a: []const T, b: []const T) void {
    std.debug.assert(dest.len == a.len and dest.len == b.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    var i: usize = 0;
    while (i + V <= dest.len) : (i += V) {
        const av: Vec = a[i..][0..V].*;
        const bv: Vec = b[i..][0..V].*;
        dest[i..][0..V].* = av - bv;
    }
    while (i < dest.len) : (i += 1) dest[i] = a[i] - b[i];
}

pub fn mulSlice(comptime T: type, dest: []T, a: []const T, b: []const T) void {
    std.debug.assert(dest.len == a.len and dest.len == b.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    var i: usize = 0;
    while (i + V <= dest.len) : (i += V) {
        const av: Vec = a[i..][0..V].*;
        const bv: Vec = b[i..][0..V].*;
        dest[i..][0..V].* = av * bv;
    }
    while (i < dest.len) : (i += 1) dest[i] = a[i] * b[i];
}

pub fn scaleSlice(comptime T: type, dest: []T, src: []const T, factor: T) void {
    std.debug.assert(dest.len == src.len);
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    const fv: Vec = @splat(factor);
    var i: usize = 0;
    while (i + V <= dest.len) : (i += V) {
        const sv: Vec = src[i..][0..V].*;
        dest[i..][0..V].* = sv * fv;
    }
    while (i < dest.len) : (i += 1) dest[i] = src[i] * factor;
}

pub fn sumSlice(comptime T: type, s: []const T) T {
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + V <= s.len) : (i += V) {
        const sv: Vec = s[i..][0..V].*;
        acc += sv;
    }
    var total: T = @reduce(.Add, acc);
    while (i < s.len) : (i += 1) total += s[i];
    return total;
}

pub fn meanSlice(comptime T: type, s: []const T) T {
    return sumSlice(T, s) / @as(T, @floatFromInt(s.len));
}

pub fn addBias2d(comptime T: type, dest: Tensor(T), x: Tensor(T), bias: Tensor(T)) void {
    std.debug.assert(dest.rank == 2 and x.rank == 2 and bias.rank == 1);
    std.debug.assert(dest.rows() == x.rows() and dest.cols() == x.cols() and bias.shape[0] == x.cols());
    std.debug.assert(dest.isContiguous() and x.isContiguous() and bias.isContiguous());
    for (0..x.rows()) |i| {
        addSlice(T, dest.rowSlice(i), x.rowSlice(i), bias.data[0..bias.shape[0]]);
    }
}

pub fn argmaxSlice(comptime T: type, s: []const T) usize {
    std.debug.assert(s.len > 0);
    var best_i: usize = 0;
    var best_v: T = s[0];
    for (1..s.len) |i| {
        if (s[i] > best_v) {
            best_v = s[i];
            best_i = i;
        }
    }
    return best_i;
}

pub fn normL2(comptime T: type, s: []const T) T {
    return @sqrt(dot(T, s, s));
}

pub fn clipSlice(comptime T: type, s: []T, lo: T, hi: T) void {
    for (s) |*v| v.* = std.math.clamp(v.*, lo, hi);
}

pub fn softmaxRow(comptime T: type, dest: []T, src: []const T) void {
    std.debug.assert(dest.len == src.len and src.len > 0);
    var max_v = src[0];
    for (src[1..]) |v| max_v = @max(max_v, v);
    var sum_exp: T = 0;
    for (src, dest) |v, *o| {
        const e = @exp(v - max_v);
        o.* = e;
        sum_exp += e;
    }
    const inv = 1.0 / sum_exp;
    for (dest) |*o| o.* *= inv;
}

pub const BinaryOp = enum { add, sub, mul, div };

/// General NumPy/PyTorch-style N-D broadcasted binary op on arbitrary rank 1..6 tensors.
pub fn broadcastBinary(comptime T: type, op: BinaryOp, dest: Tensor(T), a: Tensor(T), b: Tensor(T)) !void {
    const a_bc = try a.broadcastTo(dest.dims());
    const b_bc = try b.broadcastTo(dest.dims());
    const total = dest.numel();

    if (dest.isContiguous() and a.sameShape(dest) and b.sameShape(dest) and a.isContiguous() and b.isContiguous()) {
        switch (op) {
            .add => addSlice(T, dest.data[0..total], a.data[0..total], b.data[0..total]),
            .sub => subSlice(T, dest.data[0..total], a.data[0..total], b.data[0..total]),
            .mul => mulSlice(T, dest.data[0..total], a.data[0..total], b.data[0..total]),
            .div => for (dest.data[0..total], a.data[0..total], b.data[0..total]) |*o, av, bv| {
                o.* = av / bv;
            },
        }
        return;
    }

    var coords = [_]usize{ 0, 0, 0, 0, 0, 0 };
    const c = coords[0..dest.rank];
    for (0..total) |_| {
        const av = a_bc.data[a_bc.offsetOf(c)];
        const bv = b_bc.data[b_bc.offsetOf(c)];
        dest.data[dest.offsetOf(c)] = switch (op) {
            .add => av + bv,
            .sub => av - bv,
            .mul => av * bv,
            .div => av / bv,
        };
        Tensor(T).advanceCoords(dest.dims(), c);
    }
}

test "ops dot, sqDist, axpy" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const b = [_]f32{ 2, 2, 2, 2, 2, 2, 2, 2, 2 };
    try std.testing.expectApproxEqAbs(@as(f32, 90), dot(f32, &a, &b), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 141), sqDist(f32, &a, &b), 1e-5);

    var y = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    axpy(f32, 2.0, &a, &y);
    try std.testing.expectApproxEqAbs(@as(f32, 19), y[8], 1e-5);
}

test "broadcastBinary N-D add/mul" {
    const allocator = std.testing.allocator;
    const M = Tensor(f32);
    var a = try M.alloc(allocator, &.{ 2, 1, 3 });
    defer a.deinit(allocator);
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 10, 20, 30 });
    var b = try M.alloc(allocator, &.{ 1, 2, 3 });
    defer b.deinit(allocator);
    @memcpy(b.data, &[_]f32{ 100, 100, 100, 200, 200, 200 });
    var out = try M.zeros(allocator, &.{ 2, 2, 3 });
    defer out.deinit(allocator);

    try broadcastBinary(f32, .add, out, a, b);
    try std.testing.expectEqual(@as(f32, 101), out.get3(0, 0, 0));
    try std.testing.expectEqual(@as(f32, 203), out.get3(0, 1, 2));
    try std.testing.expectEqual(@as(f32, 230), out.get3(1, 1, 2));
}

test "ops slice kernels agree with scalar loops (f32 and f64)" {
    const a = [_]f32{ 1, -2, 3.5, 4, -5, 6 };
    const b = [_]f32{ 0.5, 2, -1, 4, 5, -6 };
    var dest: [6]f32 = undefined;

    addSlice(f32, &dest, &a, &b);
    for (dest, a, b) |d, av, bv| try std.testing.expectApproxEqAbs(av + bv, d, 1e-6);

    subSlice(f32, &dest, &a, &b);
    for (dest, a, b) |d, av, bv| try std.testing.expectApproxEqAbs(av - bv, d, 1e-6);

    mulSlice(f32, &dest, &a, &b);
    for (dest, a, b) |d, av, bv| try std.testing.expectApproxEqAbs(av * bv, d, 1e-6);

    scaleSlice(f32, &dest, &a, 2.5);
    for (dest, a) |d, av| try std.testing.expectApproxEqAbs(av * 2.5, d, 1e-6);

    try std.testing.expectApproxEqAbs(@as(f32, 7.5), sumSlice(f32, &a), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), meanSlice(f32, &a), 1e-5);

    const ad = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const bd = [_]f64{ 9, 8, 7, 6, 5, 4, 3, 2, 1 };
    try std.testing.expectApproxEqAbs(@as(f64, 165), dot(f64, &ad, &bd), 1e-10);
    var yd = [_]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    axpy(f64, 0.5, &ad, &yd);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), yd[8], 1e-10);
}

test "ops addBias2d, argmaxSlice, normL2, clipSlice, softmaxRow" {
    const allocator = std.testing.allocator;
    const M = Tensor(f32);

    var x = try M.alloc(allocator, &.{ 2, 3 });
    defer x.deinit(allocator);
    @memcpy(x.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    var bias = try M.alloc(allocator, &.{3});
    defer bias.deinit(allocator);
    @memcpy(bias.data, &[_]f32{ 10, 20, 30 });
    var out = try M.zeros(allocator, &.{ 2, 3 });
    defer out.deinit(allocator);

    addBias2d(f32, out, x, bias);
    try std.testing.expectEqual(@as(f32, 11), out.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 36), out.get2(1, 2));

    try std.testing.expectEqual(@as(usize, 1), argmaxSlice(f32, &[_]f32{ -1, 5, 3 }));
    try std.testing.expectEqual(@as(usize, 0), argmaxSlice(f32, &[_]f32{9}));
    try std.testing.expectApproxEqAbs(@as(f32, 5), normL2(f32, &[_]f32{ 3, 4 }), 1e-6);

    var clip = [_]f32{ -10, -1, 0, 1, 10 };
    clipSlice(f32, &clip, -2, 2);
    try std.testing.expectEqualSlices(f32, &[_]f32{ -2, -1, 0, 1, 2 }, &clip);

    var probs: [4]f32 = undefined;
    softmaxRow(f32, &probs, &[_]f32{ 1, 2, 3, 4 });
    var sum: f32 = 0;
    for (probs) |p| sum += p;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
    try std.testing.expect(probs[3] > probs[2] and probs[2] > probs[1] and probs[1] > probs[0]);
}

test "broadcastBinary sub/mul/div across ranks and non-contiguous inputs" {
    const allocator = std.testing.allocator;
    const M = Tensor(f32);

    var a = try M.alloc(allocator, &.{ 2, 3 });
    defer a.deinit(allocator);
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    var b = try M.alloc(allocator, &.{3});
    defer b.deinit(allocator);
    @memcpy(b.data, &[_]f32{ 2, 4, 8 });
    var out = try M.zeros(allocator, &.{ 2, 3 });
    defer out.deinit(allocator);

    try broadcastBinary(f32, .sub, out, a, b);
    try std.testing.expectEqual(@as(f32, -1), out.get2(0, 0));
    try std.testing.expectEqual(@as(f32, -2), out.get2(1, 2));

    try broadcastBinary(f32, .mul, out, a, b);
    try std.testing.expectEqual(@as(f32, 2), out.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 48), out.get2(1, 2));

    try broadcastBinary(f32, .div, out, a, b);
    try std.testing.expectEqual(@as(f32, 0.5), out.get2(0, 0));
    try std.testing.expectEqual(@as(f32, 0.75), out.get2(1, 2));

    // Non-contiguous 3D input via permute.
    var c = try M.alloc(allocator, &.{ 2, 1, 3 });
    defer c.deinit(allocator);
    @memcpy(c.data, &[_]f32{ 1, 2, 3, 10, 20, 30 });
    const cp = c.permute(&.{ 1, 2, 0 }); // [1, 3, 2]
    var d = try M.full(allocator, &.{ 1, 3, 2 }, 2.0);
    defer d.deinit(allocator);
    var r = try M.zeros(allocator, &.{ 1, 3, 2 });
    defer r.deinit(allocator);
    try broadcastBinary(f32, .add, r, cp, d);
    try std.testing.expectEqual(@as(f32, 12), r.get3(0, 0, 1));
    try std.testing.expectEqual(@as(f32, 32), r.get3(0, 2, 1));

    // Incompatible shapes surface the broadcast error.
    var bad = try M.zeros(allocator, &.{ 2, 2 });
    defer bad.deinit(allocator);
    try std.testing.expectError(error.IncompatibleBroadcastShape, broadcastBinary(f32, .add, bad, a, b));
}
