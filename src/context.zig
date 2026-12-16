//! Unified `zoro.Context` runtime handle: owns allocator, deterministic PRNG,
//! lock-free `SpinPool`, and optional Vulkan GPU backend so every `zoro.ml`, `zoro.nn`,
//! `zoro.optim`, and `zoro.gpu` API stays clean, consistent, and boilerplate-free.

const std = @import("std");
const Tensor = @import("core/tensor.zig").Tensor;
const SpinPool = @import("core/pool.zig").SpinPool;
const gemm = @import("core/gemm.zig");
const VulkanBackend = @import("gpu/vulkan.zig").VulkanBackend;

pub const Mat = Tensor(f32);

pub const DevicePreference = enum {
    /// CPU BLIS 6x16 SIMD/FMA + SpinPool (zero GPU initialization latency).
    cpu,
    /// Require a physical Vulkan compute GPU (returns error if unavailable).
    gpu,
    /// Use Vulkan GPU if available, otherwise fall back transparently to CPU.
    auto,
};

pub const ActiveDevice = enum { cpu, gpu };

pub const Context = struct {
    pub const Options = struct {
        device: DevicePreference = .cpu,
        /// Number of CPU worker threads: `0` = auto (capped at 8), `1` = single-threaded (no threads spawned).
        threads: usize = 0,
        seed: u64 = 42,
    };

    allocator: std.mem.Allocator,
    prng: std.Random.DefaultPrng,
    pool: SpinPool = .{},
    gpu: ?VulkanBackend = null,
    active_device: ActiveDevice = .cpu,

    /// Heap-allocates a pinned `Context` or initializes one in-place via `initInPlace`.
    /// Prefer `var ctx: zoro.Context = undefined; try ctx.initInPlace(allocator, .{}); defer ctx.deinit();`
    /// OR `const ctx = try zoro.Context.create(allocator, .{}); defer ctx.destroy();`
    /// because `SpinPool` worker threads hold a pointer to `&ctx.pool`!
    pub fn initInPlace(self: *Context, allocator: std.mem.Allocator, opts: Options) !void {
        self.* = .{
            .allocator = allocator,
            .prng = std.Random.DefaultPrng.init(opts.seed),
            .pool = .{},
            .gpu = null,
            .active_device = .cpu,
        };

        if (opts.threads == 0) {
            try self.pool.initAuto(8);
        } else if (opts.threads > 1) {
            try self.pool.init(opts.threads);
        }
        errdefer self.pool.deinit();

        switch (opts.device) {
            .cpu => {},
            .gpu => {
                self.gpu = try VulkanBackend.init(false);
                self.active_device = .gpu;
            },
            .auto => {
                if (VulkanBackend.init(false)) |vk| {
                    self.gpu = vk;
                    self.active_device = .gpu;
                } else |_| {
                    self.active_device = .cpu;
                }
            },
        }
    }

    /// Convenience heap-allocated pinned `Context` (safe to pass anywhere without worrying about moves).
    pub fn create(allocator: std.mem.Allocator, opts: Options) !*Context {
        const self = try allocator.create(Context);
        errdefer allocator.destroy(self);
        try self.initInPlace(allocator, opts);
        return self;
    }

    pub fn deinit(self: *Context) void {
        if (self.gpu) |*vk| vk.deinit();
        self.gpu = null;
        self.pool.deinit();
    }

    pub fn destroy(self: *Context) void {
        const a = self.allocator;
        self.deinit();
        a.destroy(self);
    }

    pub fn rng(self: *Context) std.Random {
        return self.prng.random();
    }

    pub fn poolPtr(self: *Context) ?*SpinPool {
        return if (self.pool.num_workers > 0) &self.pool else null;
    }

    pub fn gpuPtr(self: *Context) ?*VulkanBackend {
        return if (self.gpu != null) &self.gpu.? else null;
    }

    pub fn threadCount(self: *const Context) usize {
        return self.pool.threadCount();
    }

    pub fn deviceName(self: *const Context) []const u8 {
        if (self.gpu) |*vk| return vk.deviceName();
        return "CPU (BLIS SIMD)";
    }

    // ------------------------------------------------------------------------
    // Ergonomic Tensor & Memory Factories
    // ------------------------------------------------------------------------

    pub fn alloc(self: *Context, shape: []const usize) !Mat {
        return Mat.alloc(self.allocator, shape);
    }

    pub fn zeros(self: *Context, shape: []const usize) !Mat {
        return Mat.zeros(self.allocator, shape);
    }

    pub fn ones(self: *Context, shape: []const usize) !Mat {
        return Mat.ones(self.allocator, shape);
    }

    pub fn full(self: *Context, shape: []const usize, val: f32) !Mat {
        return Mat.full(self.allocator, shape, val);
    }

    pub fn randUniform(self: *Context, shape: []const usize, lo: f32, hi: f32) !Mat {
        return Mat.randUniform(self.allocator, shape, self.rng(), lo, hi);
    }

    pub fn randNormal(self: *Context, shape: []const usize, mean_val: f32, std_val: f32) !Mat {
        return Mat.randNormal(self.allocator, shape, self.rng(), mean_val, std_val);
    }

    pub fn tensor(_: *Context, shape: []const usize, data: []f32) Mat {
        return Mat.fromSlice(shape, data);
    }

    pub fn concat(self: *Context, tensors: []const Mat, axis: usize) !Mat {
        return Mat.concat(self.allocator, tensors, axis);
    }

    pub fn stack(self: *Context, tensors: []const Mat, axis: usize) !Mat {
        return Mat.stack(self.allocator, tensors, axis);
    }

    pub fn gather(self: *Context, t: Mat, indices: []const usize, axis: usize) !Mat {
        return t.gather(self.allocator, indices, axis);
    }

    pub fn pad(self: *Context, t: Mat, pads: []const [2]usize, pad_val: f32) !Mat {
        return t.pad(self.allocator, pads, pad_val);
    }

    pub fn free(self: *Context, slice: anytype) void {
        self.allocator.free(slice);
    }

    pub fn freeTensor(self: *Context, t: Mat) void {
        t.deinit(self.allocator);
    }

    /// Dispatches `dest = a @ b` to GPU (when active and large enough) or multi-threaded BLIS CPU GEMM.
    pub fn matmul(self: *Context, dest: Mat, a: Mat, b: Mat) void {
        if (self.gpu) |*vk| {
            if (self.active_device == .gpu and dest.rows() * dest.cols() * a.cols() >= vk.min_gpu_flops and dest.colStride() == 1) {
                vk.gemmHost(dest, a, b, false) catch {
                    gemm.gemm(f32, dest, a, b, self.poolPtr());
                };
                return;
            }
        }
        gemm.gemm(f32, dest, a, b, self.poolPtr());
    }
};

test "Context lifecycle and tensor helpers" {
    const ctx = try Context.create(std.testing.allocator, .{ .device = .cpu, .threads = 2, .seed = 7 });
    defer ctx.destroy();

    const a = try ctx.ones(&.{ 4, 8 });
    defer ctx.freeTensor(a);
    const b = try ctx.full(&.{ 8, 4 }, 2.0);
    defer ctx.freeTensor(b);
    const c = try ctx.zeros(&.{ 4, 4 });
    defer ctx.freeTensor(c);

    ctx.matmul(c, a, b);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), c.get2(0, 0), 1e-5);
}

test "Context tensor factories produce the requested values and shapes" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 123 });
    defer ctx.destroy();

    const z = try ctx.zeros(&.{ 2, 3 });
    defer ctx.freeTensor(z);
    try std.testing.expectEqual(@as(usize, 2), z.rank);
    try std.testing.expectEqual(@as(usize, 6), z.numel());
    for (z.data) |v| try std.testing.expectEqual(@as(f32, 0), v);

    const o = try ctx.ones(&.{3});
    defer ctx.freeTensor(o);
    try std.testing.expectEqual(@as(usize, 1), o.rank);
    for (o.data) |v| try std.testing.expectEqual(@as(f32, 1), v);

    const f = try ctx.full(&.{ 2, 2 }, -3.5);
    defer ctx.freeTensor(f);
    for (f.data) |v| try std.testing.expectEqual(@as(f32, -3.5), v);

    const ru = try ctx.randUniform(&.{100}, -2.0, 5.0);
    defer ctx.freeTensor(ru);
    for (ru.data) |v| {
        try std.testing.expect(v >= -2.0 and v <= 5.0);
    }

    const rn = try ctx.randNormal(&.{ 64, 2 }, 1.0, 0.5);
    defer ctx.freeTensor(rn);
    try std.testing.expectEqual(@as(usize, 2), rn.rank);
    try std.testing.expectEqual(@as(usize, 128), rn.numel());

    const allocated = try ctx.alloc(&.{ 3, 4 });
    defer ctx.freeTensor(allocated);
    try std.testing.expectEqual(@as(usize, 12), allocated.numel());

    var stack = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const view = ctx.tensor(&.{ 2, 3 }, &stack);
    try std.testing.expectEqual(@as(f32, 5), view.get2(1, 1));
}

test "Context rng is deterministic for identical seeds and diverges otherwise" {
    const ctx_a = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 99 });
    defer ctx_a.destroy();
    const ctx_b = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 99 });
    defer ctx_b.destroy();
    const ctx_c = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 100 });
    defer ctx_c.destroy();

    const a = [_]u64{ ctx_a.rng().int(u64), ctx_a.rng().int(u64), ctx_a.rng().int(u64) };
    const b = [_]u64{ ctx_b.rng().int(u64), ctx_b.rng().int(u64), ctx_b.rng().int(u64) };
    const c = [_]u64{ ctx_c.rng().int(u64), ctx_c.rng().int(u64), ctx_c.rng().int(u64) };

    try std.testing.expectEqualSlices(u64, &a, &b);
    try std.testing.expect(!std.mem.eql(u64, &a, &c));
}

test "Context device reporting and in-place initialization" {
    var ctx: Context = undefined;
    try ctx.initInPlace(std.testing.allocator, .{ .device = .cpu, .threads = 1, .seed = 5 });
    defer ctx.deinit();

    try std.testing.expectEqual(@as(usize, 1), ctx.threadCount());
    try std.testing.expectEqual(ActiveDevice.cpu, ctx.active_device);
    try std.testing.expect(ctx.gpuPtr() == null);
    try std.testing.expect(ctx.poolPtr() == null); // single-threaded: no worker threads
    try std.testing.expectEqualStrings("CPU (BLIS SIMD)", ctx.deviceName());

    const a = try ctx.full(&.{ 2, 2 }, 3.0);
    defer ctx.freeTensor(a);
    const b = try ctx.full(&.{ 2, 2 }, 4.0);
    defer ctx.freeTensor(b);
    const dst = try ctx.zeros(&.{ 2, 2 });
    defer ctx.freeTensor(dst);
    ctx.matmul(dst, a, b);
    try std.testing.expectApproxEqAbs(@as(f32, 24.0), dst.get2(1, 1), 1e-5);
}

test "Context matmul matches a naive reference for rectangular shapes" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 2, .seed = 11 });
    defer ctx.destroy();

    const M = 7;
    const K = 9;
    const N = 5;
    const a = try ctx.randUniform(&.{ M, K }, -1.0, 1.0);
    defer ctx.freeTensor(a);
    const b = try ctx.randUniform(&.{ K, N }, -1.0, 1.0);
    defer ctx.freeTensor(b);
    const c = try ctx.zeros(&.{ M, N });
    defer ctx.freeTensor(c);

    ctx.matmul(c, a, b);

    for (0..M) |i| {
        for (0..N) |j| {
            var expected: f32 = 0;
            for (0..K) |k| expected += a.get2(i, k) * b.get2(k, j);
            try std.testing.expectApproxEqAbs(expected, c.get2(i, j), 1e-4);
        }
    }
}
