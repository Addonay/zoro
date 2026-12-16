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
