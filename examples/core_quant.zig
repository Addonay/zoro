//! `zoro.core.quant` tour: Q8_0 group quantization round-trip, quantized
//! `x @ W^T` matmul vs. an f32 reference, and f32 <-> f16 conversion.
const std = @import("std");
const zoro = @import("zoro");

const Mat = zoro.Mat;
const ops = zoro.core.ops;
const QuantizedQ8 = zoro.core.QuantizedQ8;
const quant = zoro.core.quant;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // 1) Q8_0 round-trip. 40 cols => 2 groups per row (32 + 8), exercising the
    //    ragged final group.
    const wts = try ctx.randUniform(&.{ 8, 40 }, -1.0, 1.0);
    defer ctx.freeTensor(wts);
    try out.print("[quantize2d] src {d}x{d}, group_size={d}\n", .{
        wts.rows(), wts.cols(), QuantizedQ8.group_size,
    });

    const q = try QuantizedQ8.quantize2d(ctx.allocator, wts);
    defer q.deinit(ctx.allocator);
    try out.print("[quantize2d] groups_per_row={d} scales={d} quants={d} (i8)\n", .{
        q.groups_per_row, q.scales.len, q.quants.len,
    });

    const deq = try q.dequantize(ctx.allocator);
    defer ctx.freeTensor(deq);

    var max_err: f32 = 0;
    var max_abs: f32 = 0;
    for (wts.data, deq.data) |orig, got| {
        max_err = @max(max_err, @abs(orig - got));
        max_abs = @max(max_abs, @abs(orig));
    }
    try out.print("[dequantize] max|err|={e:.4} (range +-{d:.2}, step ~{e:.4})\n", .{
        max_err, max_abs, max_abs / 127.0,
    });

    // 2) Quantized matmul: dest[M, N] = x[M, K] @ W_q8^T, W stored as [N, K].
    const M = 4;
    const x = try ctx.randUniform(&.{ M, wts.cols() }, -1.0, 1.0);
    defer ctx.freeTensor(x);

    const ref = try ctx.zeros(&.{ M, wts.rows() });
    defer ctx.freeTensor(ref);
    for (0..M) |i| {
        for (0..wts.rows()) |j| {
            ref.at2(i, j).* = ops.dot(f32, x.rowSlice(i), wts.rowSlice(j));
        }
    }

    const got = try ctx.zeros(&.{ M, wts.rows() });
    defer ctx.freeTensor(got);
    q.matmulRightTransposed(got, x);

    var mat_err: f32 = 0;
    for (ref.data, got.data) |r, g| mat_err = @max(mat_err, @abs(r - g));
    try out.print("[matmulRightTransposed] {d}x{d} @ {d}x{d}^T max|err|={e:.4}\n", .{
        M, x.cols(), wts.rows(), wts.cols(), mat_err,
    });
    try out.print("[matmulRightTransposed] got[0,0]={d:.4} ref[0,0]={d:.4}\n", .{
        got.get2(0, 0), ref.get2(0, 0),
    });

    // 3) f16 conversion: 2x memory, ~1e-3 relative precision for small values.
    const f32_vals = [_]f32{ 0.5, -1.25, 3.14159, 100.0, -0.0001 };
    const h = try quant.toF16(ctx.allocator, &f32_vals);
    defer ctx.free(h);
    const back = try quant.fromF16(ctx.allocator, h);
    defer ctx.free(back);

    try out.print("[f16] f32 bytes={d} -> f16 bytes={d}\n", .{ f32_vals.len * 4, h.len * 2 });
    for (f32_vals, back) |orig, rt| {
        try out.print("      {d:.5} -> {d:.5} (err {e:.2})\n", .{ orig, rt, @abs(orig - rt) });
    }

    try out.flush();
}
