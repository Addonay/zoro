const std = @import("std");
const ag = @import("autograd.zig");
const mod = @import("module.zig");
const Context = @import("../context.zig").Context;

/// Stochastic Gradient Descent with optional momentum and weight decay.
pub const SGD = struct {
    pub const Options = struct {
        lr: f32 = 0.01,
        momentum: f32 = 0.0,
        weight_decay: f32 = 0.0,
    };

    opts: Options,
    params: []*ag.Param,
    velocities: [][]f32,
    allocator: std.mem.Allocator,

    /// Auto-discovers every trainable `Param` inside any model struct via comptime reflection.
    pub fn forModel(ctx: *Context, model_ptr: anytype, opts: Options) !SGD {
        const params = try mod.collectParams(ctx, model_ptr);
        errdefer ctx.allocator.free(params);
        return initOwned(ctx.allocator, params, opts);
    }

    pub fn init(ctx: *Context, params: []const *ag.Param, opts: Options) !SGD {
        const owned_params = try ctx.allocator.dupe(*ag.Param, params);
        errdefer ctx.allocator.free(owned_params);
        return initOwned(ctx.allocator, owned_params, opts);
    }

    fn initOwned(allocator: std.mem.Allocator, owned_params: []*ag.Param, opts: Options) !SGD {
        var velocities: [][]f32 = &.{};
        if (opts.momentum != 0.0) {
            velocities = try allocator.alloc([]f32, owned_params.len);
            var allocated: usize = 0;
            errdefer {
                for (velocities[0..allocated]) |v| allocator.free(v);
                allocator.free(velocities);
            }
            for (owned_params, 0..) |p, i| {
                velocities[i] = try allocator.alloc(f32, p.data.numel());
                @memset(velocities[i], 0);
                allocated += 1;
            }
        }

        return .{
            .opts = opts,
            .params = owned_params,
            .velocities = velocities,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *SGD) void {
        for (self.velocities) |v| self.allocator.free(v);
        if (self.velocities.len > 0) self.allocator.free(self.velocities);
        self.allocator.free(self.params);
    }

    pub fn setLr(self: *SGD, lr: f32) void {
        self.opts.lr = lr;
    }

    pub fn zeroGrad(self: *SGD) void {
        for (self.params) |p| p.zeroGrad();
    }

    pub fn clipGradNorm(self: *SGD, max_norm: f32) f32 {
        return clipGradNormSlice(self.params, max_norm);
    }

    pub fn step(self: *SGD) void {
        const lr = self.opts.lr;
        const mom = self.opts.momentum;
        const wd = self.opts.weight_decay;

        for (self.params, 0..) |p, idx| {
            const w = p.data.data;
            const g = p.grad.data;
            if (mom != 0.0) {
                const v = self.velocities[idx];
                for (w, g, v) |*wi, gi, *vi| {
                    const grad = gi + wd * wi.*;
                    vi.* = mom * vi.* + grad;
                    wi.* -= lr * vi.*;
                }
            } else if (wd != 0.0) {
                for (w, g) |*wi, gi| wi.* -= lr * (gi + wd * wi.*);
            } else {
                for (w, g) |*wi, gi| wi.* -= lr * gi;
            }
        }
    }
};

/// AdamW optimizer (decoupled weight decay + bias-corrected first & second moments).
pub const AdamW = struct {
    pub const Options = struct {
        lr: f32 = 1e-3,
        beta1: f32 = 0.9,
        beta2: f32 = 0.999,
        eps: f32 = 1e-8,
        weight_decay: f32 = 0.01,
    };

    opts: Options,
    params: []*ag.Param,
    m: [][]f32,
    v: [][]f32,
    t: usize = 0,
    allocator: std.mem.Allocator,

    /// Auto-discovers every trainable `Param` inside any model struct via comptime reflection.
    pub fn forModel(ctx: *Context, model_ptr: anytype, opts: Options) !AdamW {
        const params = try mod.collectParams(ctx, model_ptr);
        errdefer ctx.allocator.free(params);
        return initOwned(ctx.allocator, params, opts);
    }

    pub fn init(ctx: *Context, params: []const *ag.Param, opts: Options) !AdamW {
        const owned_params = try ctx.allocator.dupe(*ag.Param, params);
        errdefer ctx.allocator.free(owned_params);
        return initOwned(ctx.allocator, owned_params, opts);
    }

    fn initOwned(allocator: std.mem.Allocator, owned_params: []*ag.Param, opts: Options) !AdamW {
        const m = try allocator.alloc([]f32, owned_params.len);
        errdefer allocator.free(m);
        const v = try allocator.alloc([]f32, owned_params.len);
        errdefer allocator.free(v);

        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |i| {
                allocator.free(m[i]);
                allocator.free(v[i]);
            }
        }

        for (owned_params, 0..) |p, i| {
            m[i] = try allocator.alloc(f32, p.data.numel());
            errdefer allocator.free(m[i]);
            v[i] = try allocator.alloc(f32, p.data.numel());
            @memset(m[i], 0);
            @memset(v[i], 0);
            allocated += 1;
        }

        return .{
            .opts = opts,
            .params = owned_params,
            .m = m,
            .v = v,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *AdamW) void {
        for (0..self.params.len) |i| {
            self.allocator.free(self.m[i]);
            self.allocator.free(self.v[i]);
        }
        self.allocator.free(self.m);
        self.allocator.free(self.v);
        self.allocator.free(self.params);
    }

    pub fn setLr(self: *AdamW, lr: f32) void {
        self.opts.lr = lr;
    }

    pub fn zeroGrad(self: *AdamW) void {
        for (self.params) |p| p.zeroGrad();
    }

    pub fn clipGradNorm(self: *AdamW, max_norm: f32) f32 {
        return clipGradNormSlice(self.params, max_norm);
    }

    pub fn step(self: *AdamW) void {
        self.t += 1;
        const tf: f32 = @floatFromInt(self.t);
        const b1 = self.opts.beta1;
        const b2 = self.opts.beta2;
        const corr1 = 1.0 - std.math.pow(f32, b1, tf);
        const corr2 = 1.0 - std.math.pow(f32, b2, tf);
        const step_size = self.opts.lr / corr1;
        const decay = 1.0 - self.opts.lr * self.opts.weight_decay;

        for (self.params, 0..) |p, idx| {
            const w = p.data.data;
            const g = p.grad.data;
            const m = self.m[idx];
            const v = self.v[idx];

            for (w, g, m, v) |*wi, gi, *mi, *vi| {
                wi.* *= decay;
                mi.* = b1 * mi.* + (1.0 - b1) * gi;
                vi.* = b2 * vi.* + (1.0 - b2) * gi * gi;
                const v_hat = vi.* / corr2;
                wi.* -= step_size * mi.* / (@sqrt(v_hat) + self.opts.eps);
            }
        }
    }
};

/// Clips the global L2 norm of all parameter gradients in-place to `max_norm`.
/// Returns the original total gradient norm before clipping.
pub fn clipGradNorm(params: []const *ag.Param, max_norm: f32) f32 {
    return clipGradNormSlice(params, max_norm);
}

fn clipGradNormSlice(params: []const *ag.Param, max_norm: f32) f32 {
    var total_sq: f32 = 0;
    for (params) |p| {
        for (p.grad.data) |g| total_sq += g * g;
    }
    const norm = @sqrt(total_sq);
    if (norm > max_norm and norm > 0.0) {
        const s = max_norm / norm;
        for (params) |p| {
            for (p.grad.data) |*g| g.* *= s;
        }
    }
    return norm;
}

/// Cosine Annealing LR scheduler with optional linear warmup.
pub const CosineAnnealingLR = struct {
    max_lr: f32,
    min_lr: f32 = 0.0,
    warmup_steps: usize = 0,
    total_steps: usize,

    pub fn lrAt(self: CosineAnnealingLR, step: usize) f32 {
        if (step < self.warmup_steps and self.warmup_steps > 0) {
            return self.max_lr * @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(self.warmup_steps));
        }
        if (step >= self.total_steps) return self.min_lr;
        const progress = @as(f32, @floatFromInt(step - self.warmup_steps)) /
            @as(f32, @floatFromInt(@max(1, self.total_steps - self.warmup_steps)));
        return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + @cos(std.math.pi * progress));
    }
};

/// Step decay LR scheduler (`lr = base_lr * gamma^(step / step_size)`).
pub const StepLR = struct {
    base_lr: f32,
    step_size: usize,
    gamma: f32 = 0.1,

    pub fn lrAt(self: StepLR, step: usize) f32 {
        const decays = step / self.step_size;
        return self.base_lr * std.math.pow(f32, self.gamma, @floatFromInt(decays));
    }
};

test "AdamW minimizes quadratic objective" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var p = try ag.Param.init(ctx, &.{2});
    defer p.deinit();
    @memcpy(p.data.data, &[_]f32{ 5.0, -3.0 });

    var opt = try AdamW.init(ctx, &.{&p}, .{ .lr = 0.2, .weight_decay = 0.0 });
    defer opt.deinit();

    // Minimize (x0 - 1)^2 + (x1 + 2)^2
    for (0..200) |_| {
        opt.zeroGrad();
        p.grad.data[0] = 2.0 * (p.data.data[0] - 1.0);
        p.grad.data[1] = 2.0 * (p.data.data[1] + 2.0);
        opt.step();
    }

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), p.data.data[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), p.data.data[1], 1e-2);
}

test "SGD momentum converges and setLr updates the step size" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var p = try ag.Param.init(ctx, &.{2});
    defer p.deinit();
    @memcpy(p.data.data, &[_]f32{ 5.0, -3.0 });

    var opt = try SGD.init(ctx, &.{&p}, .{ .lr = 0.05, .momentum = 0.9 });
    defer opt.deinit();

    for (0..300) |_| {
        opt.zeroGrad();
        p.grad.data[0] = 2.0 * (p.data.data[0] - 1.0);
        p.grad.data[1] = 2.0 * (p.data.data[1] + 2.0);
        opt.step();
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), p.data.data[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), p.data.data[1], 1e-2);

    opt.setLr(0.001);
    const before = p.data.data[0];
    opt.zeroGrad();
    p.grad.data[0] = 1.0;
    p.grad.data[1] = 0.0;
    opt.step();
    try std.testing.expect(@abs(p.data.data[0] - before) < 0.01);
}

test "clipGradNorm rescales gradients and returns the pre-clip norm" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var p = try ag.Param.init(ctx, &.{2});
    defer p.deinit();
    @memcpy(p.grad.data, &[_]f32{ 3, 4 });

    const norm = clipGradNorm(&.{&p}, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), norm, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), p.grad.data[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), p.grad.data[1], 1e-6);

    // Already below the cap: gradients untouched.
    @memcpy(p.grad.data, &[_]f32{ 0.3, 0.4 });
    const small_norm = clipGradNorm(&.{&p}, 1.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), small_norm, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), p.grad.data[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), p.grad.data[1], 1e-6);
}

test "LR schedulers follow their closed forms" {
    const cos = CosineAnnealingLR{ .max_lr = 1.0, .min_lr = 0.0, .total_steps = 10 };
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos.lrAt(0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), cos.lrAt(5), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), cos.lrAt(10), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), cos.lrAt(100), 1e-6);

    const warm = CosineAnnealingLR{ .max_lr = 1.0, .warmup_steps = 4, .total_steps = 12 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), warm.lrAt(0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), warm.lrAt(3), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), warm.lrAt(4), 1e-6);
    try std.testing.expect(warm.lrAt(8) < warm.lrAt(6));

    const step = StepLR{ .base_lr = 1.0, .step_size = 3, .gamma = 0.5 };
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), step.lrAt(2), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), step.lrAt(3), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.125), step.lrAt(9), 1e-6);
}
