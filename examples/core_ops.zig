//! `zoro.core.ops` tour: SIMD slice kernels (dot, sqDist, axpy, add/sub/mul/
//! scale, sum/mean), 2D bias add, argmax/norm/clip/softmax, and N-D broadcast
//! binary ops.
const std = @import("std");
const zoro = @import("zoro");

const Mat = zoro.Mat;
const ops = zoro.core.ops;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const b = [_]f32{ 2, 2, 2, 2, 2, 2, 2, 2, 2 };

    // 1) Reductions / distances over plain slices.
    try out.print("[dot]    {d:.1}\n", .{ops.dot(f32, &a, &b)});
    try out.print("[sqDist] {d:.1}\n", .{ops.sqDist(f32, &a, &b)});
    try out.print("[normL2] {d:.4}\n", .{ops.normL2(f32, &a)});

    // 2) axpy: y += alpha * x (in place).
    var y = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    ops.axpy(f32, 2.0, &a, &y);
    try out.print("[axpy]   y[0]={d:.1} y[8]={d:.1}\n", .{ y[0], y[8] });

    // 3) Elementwise slice kernels into a destination slice.
    var dst: [9]f32 = undefined;
    ops.addSlice(f32, &dst, &a, &b);
    try out.print("[addSlice] dst[3]={d:.1}\n", .{dst[3]});
    ops.subSlice(f32, &dst, &a, &b);
    try out.print("[subSlice] dst[3]={d:.1}\n", .{dst[3]});
    ops.mulSlice(f32, &dst, &a, &b);
    try out.print("[mulSlice] dst[3]={d:.1}\n", .{dst[3]});
    ops.scaleSlice(f32, &dst, &a, 0.5);
    try out.print("[scaleSlice] dst[8]={d:.2}\n", .{dst[8]});

    // 4) sum / mean reductions.
    try out.print("[sumSlice]  {d:.1}  [meanSlice] {d:.4}\n", .{
        ops.sumSlice(f32, &a), ops.meanSlice(f32, &a),
    });

    // 5) 2D bias add: dest[i, :] = x[i, :] + bias.
    const x = try ctx.alloc(&.{ 2, 3 });
    defer ctx.freeTensor(x);
    @memcpy(x.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    const bias = try ctx.alloc(&.{3});
    defer ctx.freeTensor(bias);
    @memcpy(bias.data, &[_]f32{ 10, 20, 30 });
    const biased = try ctx.zeros(&.{ 2, 3 });
    defer ctx.freeTensor(biased);
    ops.addBias2d(f32, biased, x, bias);
    try out.print("[addBias2d] row0={any} row1={any}\n", .{ biased.rowSlice(0), biased.rowSlice(1) });

    // 6) argmax / clip / softmax over rows.
    try out.print("[argmaxSlice] argmax{any} = {d}\n", .{ a, ops.argmaxSlice(f32, &a) });

    var clipped = [_]f32{ -3, -0.5, 0.25, 2, 7 };
    ops.clipSlice(f32, &clipped, -1.0, 1.0);
    try out.print("[clipSlice] {any}\n", .{clipped});

    const logits = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var probs: [4]f32 = undefined;
    ops.softmaxRow(f32, &probs, &logits);
    try out.print("[softmaxRow] probs={any} sum={d:.4}\n", .{ probs, ops.sumSlice(f32, &probs) });

    // 7) N-D broadcastBinary: [2,1,3] (op) [1,2,3] -> [2,2,3].
    const ba = try ctx.alloc(&.{ 2, 1, 3 });
    defer ctx.freeTensor(ba);
    @memcpy(ba.data, &[_]f32{ 1, 2, 3, 10, 20, 30 });
    const bb = try ctx.alloc(&.{ 1, 2, 3 });
    defer ctx.freeTensor(bb);
    @memcpy(bb.data, &[_]f32{ 100, 100, 100, 200, 200, 200 });

    const bo = try ctx.zeros(&.{ 2, 2, 3 });
    defer ctx.freeTensor(bo);

    try ops.broadcastBinary(f32, .add, bo, ba, bb);
    try out.print("[bcast add] bo[0,1,2]={d:.1} bo[1,1,2]={d:.1}\n", .{ bo.get3(0, 1, 2), bo.get3(1, 1, 2) });
    try ops.broadcastBinary(f32, .sub, bo, ba, bb);
    try out.print("[bcast sub] bo[0,0,0]={d:.1}\n", .{bo.get3(0, 0, 0)});
    try ops.broadcastBinary(f32, .mul, bo, ba, bb);
    try out.print("[bcast mul] bo[0,0,0]={d:.1}\n", .{bo.get3(0, 0, 0)});
    try ops.broadcastBinary(f32, .div, bo, ba, bb);
    try out.print("[bcast div] bo[0,0,0]={d:.4}\n", .{bo.get3(0, 0, 0)});

    try out.flush();
}
