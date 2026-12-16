//! `zoro.core.pool` tour: the lock-free `SpinPool` used by every CPU kernel
//! (GEMM row blocks, tree splits, batch reductions).
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // 1) Explicit pool: init(4) spawns 3 workers; the calling thread is the 4th.
    var pool: zoro.SpinPool = .{};
    try pool.init(4);
    defer pool.deinit();
    try out.print("[SpinPool] init(4) -> num_workers={d} threadCount={d}\n", .{
        pool.num_workers, pool.threadCount(),
    });

    // 2) parallelFor splits [0, 64) across all threads and writes results.
    var squares: [64]usize = undefined;
    const Ctx = struct { buf: []usize };
    const c = Ctx{ .buf = &squares };
    const worker = struct {
        fn run(raw: *const anyopaque, start: usize, end: usize) void {
            const cc: *const Ctx = @ptrCast(@alignCast(raw));
            for (start..end) |i| cc.buf[i] = i * i;
        }
    }.run;

    pool.parallelFor(squares.len, 4, &c, worker); // align_step = 4 rows per block

    var sum: usize = 0;
    var ok = true;
    for (squares, 0..) |v, i| {
        sum += v;
        if (v != i * i) ok = false;
    }
    try out.print("[parallelFor] 64 items, align=4 -> ok={} sum(i^2)={d}\n", .{ ok, sum });
    try out.print("[parallelFor] squares[0..8]={any}\n", .{squares[0..8]});

    // 3) align_step = 1 for fine-grained work items.
    var flags: [32]bool = undefined;
    @memset(&flags, false);
    const FCtx = struct { buf: []bool };
    const fc = FCtx{ .buf = &flags };
    const flag_worker = struct {
        fn run(raw: *const anyopaque, start: usize, end: usize) void {
            const cc: *const FCtx = @ptrCast(@alignCast(raw));
            for (start..end) |i| cc.buf[i] = (i % 2 == 0);
        }
    }.run;
    pool.parallelFor(flags.len, 1, &fc, flag_worker);

    var even: usize = 0;
    for (flags, 0..) |f, i| {
        if (f) even += 1;
        if (f != (i % 2 == 0)) ok = false;
    }
    try out.print("[parallelFor] 32 flags, align=1 -> {d} even, ok={}\n", .{ even, ok });

    // 4) initAuto caps at the host CPU count.
    var auto_pool: zoro.SpinPool = .{};
    try auto_pool.initAuto(8);
    defer auto_pool.deinit();
    try out.print("[SpinPool] initAuto(8) -> num_workers={d} threadCount={d}\n", .{
        auto_pool.num_workers, auto_pool.threadCount(),
    });

    var hits: [16]u32 = undefined;
    @memset(&hits, 0);
    const HCtx = struct { buf: []u32 };
    const hc = HCtx{ .buf = &hits };
    const hit_worker = struct {
        fn run(raw: *const anyopaque, start: usize, end: usize) void {
            const cc: *const HCtx = @ptrCast(@alignCast(raw));
            for (start..end) |i| cc.buf[i] = @intCast(i + 1);
        }
    }.run;
    auto_pool.parallelFor(hits.len, 1, &hc, hit_worker);
    try out.print("[initAuto] hits={any}\n", .{hits});

    try out.flush();
}
