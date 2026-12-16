const std = @import("std");

/// Lock-free spin-barrier thread pool optimized for short, frequent parallel loops
/// (e.g., GEMM rows, tree splits, batch reductions) where OS mutex wakeups would
/// cost more than the computation itself.
pub const SpinPool = struct {
    pub const max_workers = 15;
    pub const WorkFn = *const fn (ctx: *const anyopaque, start: usize, end: usize) void;

    const Job = struct {
        ctx: *const anyopaque,
        func: WorkFn,
        total_items: usize,
        align_step: usize,
    };

    threads: [max_workers]std.Thread = undefined,
    num_workers: usize = 0,
    job: Job = undefined,
    gen: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    done: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(self: *SpinPool, total_threads: usize) !void {
        const workers = @min(if (total_threads > 1) total_threads - 1 else 0, max_workers);
        self.num_workers = workers;
        for (0..workers) |idx| {
            self.threads[idx] = try std.Thread.spawn(.{}, workerLoop, .{ self, idx + 1 });
        }
    }

    pub fn initAuto(self: *SpinPool, max_threads: usize) !void {
        const cpus = std.Thread.getCpuCount() catch 4;
        try self.init(@min(cpus, max_threads));
    }

    pub fn deinit(self: *SpinPool) void {
        if (self.num_workers == 0) return;
        self.stop.store(true, .release);
        _ = self.gen.fetchAdd(1, .release);
        for (0..self.num_workers) |idx| {
            self.threads[idx].join();
        }
        self.num_workers = 0;
    }

    pub fn threadCount(self: *const SpinPool) usize {
        return self.num_workers + 1;
    }

    fn sliceFor(total_items: usize, tid: usize, total_threads: usize, align_step: usize) struct { start: usize, end: usize } {
        if (align_step <= 1) {
            return .{
                .start = (total_items * tid) / total_threads,
                .end = (total_items * (tid + 1)) / total_threads,
            };
        }
        const blocks = (total_items + align_step - 1) / align_step;
        const b_start = (blocks * tid) / total_threads;
        const b_end = (blocks * (tid + 1)) / total_threads;
        return .{
            .start = @min(b_start * align_step, total_items),
            .end = @min(b_end * align_step, total_items),
        };
    }

    fn workerLoop(self: *SpinPool, tid: usize) void {
        var last_gen: u64 = 0;
        const total = self.num_workers + 1;
        while (true) {
            var cur = self.gen.load(.acquire);
            while (cur == last_gen) {
                std.atomic.spinLoopHint();
                cur = self.gen.load(.acquire);
            }
            if (self.stop.load(.acquire)) return;
            last_gen = cur;

            const j = self.job;
            const range = sliceFor(j.total_items, tid, total, j.align_step);
            if (range.start < range.end) {
                j.func(j.ctx, range.start, range.end);
            }
            _ = self.done.fetchAdd(1, .release);
        }
    }

    /// Splits `[0, total_items)` across worker threads + the calling thread.
    /// `align_step` rounds chunk boundaries (e.g. 4 for a 4-row GEMM microkernel).
    pub fn parallelFor(
        self: *SpinPool,
        total_items: usize,
        align_step: usize,
        ctx: *const anyopaque,
        func: WorkFn,
    ) void {
        if (self.num_workers == 0 or total_items <= align_step) {
            if (total_items > 0) func(ctx, 0, total_items);
            return;
        }

        self.job = .{
            .ctx = ctx,
            .func = func,
            .total_items = total_items,
            .align_step = align_step,
        };
        self.done.store(0, .monotonic);
        _ = self.gen.fetchAdd(1, .release);

        const total = self.num_workers + 1;
        const range = sliceFor(total_items, 0, total, align_step);
        if (range.start < range.end) {
            func(ctx, range.start, range.end);
        }

        while (self.done.load(.acquire) < self.num_workers) {
            std.atomic.spinLoopHint();
        }
    }
};

test "SpinPool parallelFor sums correctly" {
    var pool: SpinPool = .{};
    try pool.init(4);
    defer pool.deinit();

    var out: [100]usize = undefined;
    const Ctx = struct { buf: []usize };
    const ctx = Ctx{ .buf = &out };

    const worker = struct {
        fn run(raw: *const anyopaque, start: usize, end: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            for (start..end) |i| c.buf[i] = i * 2 + 1;
        }
    }.run;

    pool.parallelFor(out.len, 4, &ctx, worker);
    for (out, 0..) |v, i| {
        try std.testing.expectEqual(i * 2 + 1, v);
    }
}
