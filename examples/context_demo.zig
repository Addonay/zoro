//! `zoro.Context` tour: options, seeded PRNG determinism, runtime queries
//! (deviceName/threadCount/poolPtr/gpuPtr), tensor factories, `ctx.matmul`
//! dispatch, and the `initInPlace` variant.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // 1) Runtime info for a single-threaded CPU context.
    try out.print("[ctx] deviceName=\"{s}\" active={s} threadCount={d}\n", .{
        ctx.deviceName(), @tagName(ctx.active_device), ctx.threadCount(),
    });
    try out.print("[ctx] poolPtr set={} gpuPtr set={}\n", .{
        ctx.poolPtr() != null, ctx.gpuPtr() != null,
    });

    // 2) A context with a worker pool: threads=4 => 3 workers + caller.
    const ctx_pool = try zoro.Context.create(init.gpa, .{ .threads = 4, .seed = 7 });
    defer ctx_pool.destroy();
    try out.print("[ctx_pool] threadCount={d} poolPtr set={}\n", .{
        ctx_pool.threadCount(), ctx_pool.poolPtr() != null,
    });

    // 3) Seed determinism: two contexts created with the same seed produce
    //    identical random draws.
    const ctx_a = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 1234 });
    defer ctx_a.destroy();
    const ctx_b = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 1234 });
    defer ctx_b.destroy();
    const ra = ctx_a.rng();
    const rb = ctx_b.rng();
    var same = true;
    var first_a: f32 = 0;
    var first_b: f32 = 0;
    for (0..5) |draw| {
        const va = ra.float(f32);
        const vb = rb.float(f32);
        if (draw == 0) {
            first_a = va;
            first_b = vb;
        }
        if (va != vb) same = false;
    }
    try out.print("[rng] same seed -> identical sequence: {}\n", .{same});
    try out.print("[rng] first draws a={d:.6} b={d:.6}\n", .{ first_a, first_b });

    // 4) Tensor factories on the Context.
    const zeros = try ctx.zeros(&.{ 2, 2 });
    defer ctx.freeTensor(zeros);
    const ones = try ctx.ones(&.{2});
    defer ctx.freeTensor(ones);
    const full = try ctx.full(&.{ 2, 3 }, 3.0);
    defer ctx.freeTensor(full);
    const uni = try ctx.randUniform(&.{3}, 0.0, 1.0);
    defer ctx.freeTensor(uni);
    const nrm = try ctx.randNormal(&.{3}, 5.0, 0.1);
    defer ctx.freeTensor(nrm);
    try out.print("[factories] zeros={d:.1} ones[0]={d:.1} full[0,0]={d:.1}\n", .{
        zeros.get2(0, 0), ones.get1(0), full.get2(0, 0),
    });
    try out.print("[factories] uni={any} nrm={any}\n", .{
        uni.data, nrm.data,
    });

    // 5) ctx.matmul dispatches to GPU when active/large enough, else BLIS CPU.
    const a = try ctx.randUniform(&.{ 3, 4 }, -1.0, 1.0);
    defer ctx.freeTensor(a);
    const b = try ctx.randUniform(&.{ 4, 2 }, -1.0, 1.0);
    defer ctx.freeTensor(b);
    const c = try ctx.zeros(&.{ 3, 2 });
    defer ctx.freeTensor(c);
    ctx.matmul(c, a, b);

    var max_err: f32 = 0;
    for (0..3) |i| {
        for (0..2) |j| {
            var acc: f32 = 0;
            for (0..4) |k| acc += a.get2(i, k) * b.get2(k, j);
            max_err = @max(max_err, @abs(acc - c.get2(i, j)));
        }
    }
    try out.print("[matmul] 3x4 @ 4x2 max|err| vs naive = {e:.3}\n", .{max_err});

    // 6) initInPlace variant: stack-allocated Context, no heap pinning needed.
    var inplace: zoro.Context = undefined;
    try inplace.initInPlace(init.gpa, .{ .threads = 2, .seed = 99 });
    defer inplace.deinit();
    try out.print("[initInPlace] seed=99 threadCount={d} first rng={d:.6}\n", .{
        inplace.threadCount(), inplace.rng().float(f32),
    });

    try out.flush();
}
