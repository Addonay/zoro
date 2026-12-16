const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const gemm = @import("../core/gemm.zig");
const ops = @import("../core/ops.zig");

/// Principal Component Analysis (PCA) using covariance BLIS GEMM + deflated power iteration.
pub const PCA = struct {
    pub const Options = struct {
        n_components: usize = 2,
        max_iter: usize = 200,
        tol: f32 = 1e-6,
    };

    ctx: *Context,
    opts: Options,
    mean: []f32 = &.{},
    components: Mat = undefined,
    explained_variance: []f32 = &.{},
    explained_variance_ratio: []f32 = &.{},
    fitted: bool = false,

    pub fn init(ctx: *Context, opts: Options) PCA {
        std.debug.assert(opts.n_components >= 1);
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *PCA) void {
        if (self.fitted) {
            const alloc = self.ctx.allocator;
            alloc.free(self.mean);
            self.components.deinit(alloc);
            alloc.free(self.explained_variance);
            alloc.free(self.explained_variance_ratio);
            self.fitted = false;
        }
    }

    pub fn fit(self: *PCA, x: Mat) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() >= 2);
        self.deinit();

        const alloc = self.ctx.allocator;
        const pool = self.ctx.poolPtr();
        const n = x.rows();
        const d = x.cols();
        const k = @min(self.opts.n_components, d);

        self.mean = try alloc.alloc(f32, d);
        errdefer alloc.free(self.mean);
        @memset(self.mean, 0);
        for (0..n) |i| ops.axpy(f32, 1.0, x.rowSlice(i), self.mean);
        ops.scaleSlice(f32, self.mean, self.mean, 1.0 / @as(f32, @floatFromInt(n)));

        var xc = try Mat.alloc(alloc, &.{ n, d });
        defer xc.deinit(alloc);
        for (0..n) |i| ops.subSlice(f32, xc.rowSlice(i), x.rowSlice(i), self.mean);

        var cov = try Mat.zeros(alloc, &.{ d, d });
        defer cov.deinit(alloc);
        gemm.gemm(f32, cov, xc.transpose2d(), xc, pool);
        ops.scaleSlice(f32, cov.data, cov.data, 1.0 / @as(f32, @floatFromInt(n - 1)));

        var total_var: f32 = 0;
        for (0..d) |j| total_var += cov.get2(j, j);

        self.components = try Mat.zeros(alloc, &.{ k, d });
        errdefer self.components.deinit(alloc);
        self.explained_variance = try alloc.alloc(f32, k);
        errdefer alloc.free(self.explained_variance);
        self.explained_variance_ratio = try alloc.alloc(f32, k);
        errdefer alloc.free(self.explained_variance_ratio);

        const rng = self.ctx.rng();
        const v = try alloc.alloc(f32, d);
        defer alloc.free(v);
        const next_v = try alloc.alloc(f32, d);
        defer alloc.free(next_v);

        for (0..k) |comp| {
            for (v) |*slot| slot.* = rng.floatNorm(f32);
            normalize(v);

            for (0..self.opts.max_iter) |_| {
                for (0..d) |i| next_v[i] = ops.dot(f32, cov.rowSlice(i), v);
                for (0..comp) |prev| {
                    const pv = self.components.rowSlice(prev);
                    ops.axpy(f32, -ops.dot(f32, next_v, pv), pv, next_v);
                }
                const new_norm = ops.normL2(f32, next_v);
                if (new_norm <= 1e-12) break;
                ops.scaleSlice(f32, next_v, next_v, 1.0 / new_norm);
                const diff = ops.sqDist(f32, v, next_v);
                @memcpy(v, next_v);
                if (diff < self.opts.tol * self.opts.tol) break;
            }

            for (0..d) |i| next_v[i] = ops.dot(f32, cov.rowSlice(i), v);
            const eigval = @max(0.0, ops.dot(f32, v, next_v));

            @memcpy(self.components.rowSlice(comp), v);
            self.explained_variance[comp] = eigval;
            self.explained_variance_ratio[comp] = if (total_var > 0) eigval / total_var else 0;
            for (0..d) |i| ops.axpy(f32, -eigval * v[i], v, cov.rowSlice(i));
        }
        self.fitted = true;
    }

    pub fn transform(self: PCA, x: Mat) !Mat {
        std.debug.assert(self.fitted and x.cols() == self.mean.len);
        const alloc = self.ctx.allocator;
        var xc = try Mat.alloc(alloc, &.{ x.rows(), x.cols() });
        defer xc.deinit(alloc);
        for (0..x.rows()) |i| ops.subSlice(f32, xc.rowSlice(i), x.rowSlice(i), self.mean);

        const out = try Mat.alloc(alloc, &.{ x.rows(), self.components.rows() });
        gemm.gemm(f32, out, xc, self.components.transpose2d(), self.ctx.poolPtr());
        return out;
    }

    pub fn fitTransform(self: *PCA, x: Mat) !Mat {
        try self.fit(x);
        return self.transform(x);
    }

    pub fn inverseTransform(self: PCA, z: Mat) !Mat {
        std.debug.assert(self.fitted and z.cols() == self.components.rows());
        const out = try Mat.alloc(self.ctx.allocator, &.{ z.rows(), self.mean.len });
        gemm.gemm(f32, out, z, self.components, self.ctx.poolPtr());
        for (0..z.rows()) |i| ops.axpy(f32, 1.0, self.mean, out.rowSlice(i));
        return out;
    }

    fn normalize(v: []f32) void {
        const norm = ops.normL2(f32, v);
        if (norm > 1e-12) ops.scaleSlice(f32, v, v, 1.0 / norm);
    }
};

test "PCA Context API captures dominant axis" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var data = [_]f32{ -3, -3, -2, -2, -1, -1, 1, 1, 2, 2, 3, 3 };
    const x = ctx.tensor(&.{ 6, 2 }, &data);

    var pca = PCA.init(ctx, .{ .n_components = 1 });
    defer pca.deinit();
    const z = try pca.fitTransform(x);
    defer ctx.freeTensor(z);
    try std.testing.expect(pca.explained_variance_ratio[0] > 0.99);

    const recon = try pca.inverseTransform(z);
    defer ctx.freeTensor(recon);
    for (x.data, recon.data) |orig, got| try std.testing.expectApproxEqAbs(orig, got, 1e-3);
}

test "PCA two components reconstructs rank-2 data embedded in 3D" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 12 });
    defer ctx.destroy();

    const n = 12;
    var data: [n * 3]f32 = undefined;
    for (0..n) |i| {
        const u = @as(f32, @floatFromInt(i)) - 6.0;
        const v = @as(f32, @floatFromInt((i * 5) % 7)) - 3.0;
        data[i * 3 + 0] = u;
        data[i * 3 + 1] = 0.5 * u + v;
        data[i * 3 + 2] = -u + 2.0 * v;
    }
    const x = ctx.tensor(&.{ n, 3 }, &data);

    var pca = PCA.init(ctx, .{ .n_components = 2 });
    defer pca.deinit();
    const z = try pca.fitTransform(x);
    defer ctx.freeTensor(z);
    try std.testing.expectEqual(@as(usize, 2), z.cols());
    try std.testing.expectEqual(@as(usize, n), z.rows());

    var ratio: f32 = 0;
    for (pca.explained_variance_ratio) |r| ratio += r;
    try std.testing.expect(ratio > 0.999);

    const recon = try pca.inverseTransform(z);
    defer ctx.freeTensor(recon);
    var max_err: f32 = 0;
    for (data, recon.data) |orig, got| max_err = @max(max_err, @abs(orig - got));
    try std.testing.expect(max_err < 1e-2);
}
