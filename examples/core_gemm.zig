//! `zoro.core.gemm` tour: 2D gemm vs. a naive reference, gemmAccum,
//! batched 3D/4D gemm with batch broadcasting, and f64 gemm.
const std = @import("std");
const zoro = @import("zoro");

const Mat = zoro.Mat;
const Mat64 = zoro.core.Tensor(f64);
const gemm = zoro.core.gemm;

/// Naive triple-loop reference used to validate the SIMD/BLIS kernels.
fn naiveGemm(dest: Mat, a: Mat, b: Mat) void {
    for (0..dest.rows()) |i| {
        for (0..dest.cols()) |j| {
            var acc: f32 = 0;
            for (0..a.cols()) |k| acc += a.get2(i, k) * b.get2(k, j);
            dest.at2(i, j).* = acc;
        }
    }
}

fn maxAbsDiff(x: Mat, y: Mat) f32 {
    var m: f32 = 0;
    for (x.data, y.data) |xr, yr| m = @max(m, @abs(xr - yr));
    return m;
}

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // 1) Small 2D gemm vs. naive reference: dest = a @ b.
    const M = 5;
    const K = 7;
    const N = 4;
    const a = try ctx.randUniform(&.{ M, K }, -1.0, 1.0);
    defer ctx.freeTensor(a);
    const b = try ctx.randUniform(&.{ K, N }, -1.0, 1.0);
    defer ctx.freeTensor(b);
    const c = try ctx.zeros(&.{ M, N });
    defer ctx.freeTensor(c);
    const ref = try ctx.zeros(&.{ M, N });
    defer ctx.freeTensor(ref);

    naiveGemm(ref, a, b);
    gemm.gemm(f32, c, a, b, null);
    try out.print("[gemm] {d}x{d} @ {d}x{d} max|err| = {e:.3}\n", .{ M, K, K, N, maxAbsDiff(c, ref) });
    try out.print("[gemm] c[0,0]={d:.4} ref[0,0]={d:.4}\n", .{ c.get2(0, 0), ref.get2(0, 0) });

    // 2) gemmAccum accumulates into the existing destination: dest += a @ b.
    const before = c.get2(0, 0);
    gemm.gemmAccum(f32, c, a, b, null);
    try out.print("[gemmAccum] doubled: c[0,0]={d:.4} (was {d:.4}) err={e:.3}\n", .{
        c.get2(0, 0), before, @abs(c.get2(0, 0) - 2.0 * ref.get2(0, 0)),
    });

    // 3) Batched 3D gemm: [B, M, K] @ [B, K, N] -> [B, M, N].
    const B = 3;
    const a3 = try ctx.randUniform(&.{ B, M, K }, -1.0, 1.0);
    defer ctx.freeTensor(a3);
    const b3 = try ctx.randUniform(&.{ B, K, N }, -1.0, 1.0);
    defer ctx.freeTensor(b3);
    const d3 = try ctx.zeros(&.{ B, M, N });
    defer ctx.freeTensor(d3);
    gemm.batchedGemm(f32, false, d3, a3, b3, ctx.poolPtr());

    var err3: f32 = 0;
    for (0..B) |bi| {
        for (0..M) |i| {
            for (0..N) |j| {
                var acc: f32 = 0;
                for (0..K) |k| acc += a3.get3(bi, i, k) * b3.get3(bi, k, j);
                err3 = @max(err3, @abs(acc - d3.get3(bi, i, j)));
            }
        }
    }
    try out.print("[batchedGemm 3D] {d} batches, max|err| = {e:.3}\n", .{ B, err3 });

    // 4) Batched 4D gemm (attention-style heads): [B, H, M, K] @ [B, H, K, N].
    const H = 2;
    const a4 = try ctx.randUniform(&.{ B, H, M, K }, -1.0, 1.0);
    defer ctx.freeTensor(a4);
    const b4 = try ctx.randUniform(&.{ B, H, K, N }, -1.0, 1.0);
    defer ctx.freeTensor(b4);
    const d4 = try ctx.zeros(&.{ B, H, M, N });
    defer ctx.freeTensor(d4);
    gemm.batchedGemm(f32, false, d4, a4, b4, null);

    var err4: f32 = 0;
    for (0..B) |bi| {
        for (0..H) |hi| {
            for (0..M) |i| {
                for (0..N) |j| {
                    var acc: f32 = 0;
                    for (0..K) |k| acc += a4.get4(bi, hi, i, k) * b4.get4(bi, hi, k, j);
                    err4 = @max(err4, @abs(acc - d4.get4(bi, hi, i, j)));
                }
            }
        }
    }
    try out.print("[batchedGemm 4D] {d}x{d} heads, max|err| = {e:.3}\n", .{ B, H, err4 });

    // 5) Broadcast batch dimension: a has batch 1, expanded across B outputs.
    const a_shared = try ctx.randUniform(&.{ 1, M, K }, -1.0, 1.0);
    defer ctx.freeTensor(a_shared);
    const d_bc = try ctx.zeros(&.{ B, M, N });
    defer ctx.freeTensor(d_bc);
    gemm.batchedGemm(f32, false, d_bc, a_shared, b3, null);

    var err_bc: f32 = 0;
    for (0..B) |bi| {
        for (0..M) |i| {
            for (0..N) |j| {
                var acc: f32 = 0;
                for (0..K) |k| acc += a_shared.get3(0, i, k) * b3.get3(bi, k, j);
                err_bc = @max(err_bc, @abs(acc - d_bc.get3(bi, i, j)));
            }
        }
    }
    try out.print("[batchedGemm broadcast] a batch=1 -> {d} batches, max|err| = {e:.3}\n", .{ B, err_bc });

    // 6) f64 gemm shares the same API via Tensor(f64).
    const a64 = try Mat64.alloc(ctx.allocator, &.{ 2, 3 });
    defer a64.deinit(ctx.allocator);
    const b64 = try Mat64.alloc(ctx.allocator, &.{ 3, 2 });
    defer b64.deinit(ctx.allocator);
    const c64 = try Mat64.zeros(ctx.allocator, &.{ 2, 2 });
    defer c64.deinit(ctx.allocator);
    for (a64.data, 0..) |*v, i| v.* = @floatFromInt(i + 1); // 1..6
    for (b64.data, 0..) |*v, i| v.* = @floatFromInt(i + 1); // 1..6
    gemm.gemm(f64, c64, a64, b64, null);
    try out.print("[gemm f64] c64[0,0]={d:.2} c64[1,1]={d:.2}\n", .{ c64.get2(0, 0), c64.get2(1, 1) });

    try out.flush();
}
