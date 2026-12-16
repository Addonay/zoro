//! `zoro.core.tensor` tour: views vs. owned memory, factories, zero-copy
//! transpose/permute/broadcast/slice views, reshape, fill and materialization.
const std = @import("std");
const zoro = @import("zoro");

const Mat = zoro.Mat;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // 1) fromSlice / ctx.tensor are NON-OWNING views over caller memory.
    var buf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const view = Mat.fromSlice(&.{ 2, 3 }, &buf);
    try out.print("[view] shape=({d},{d}) numel={d} contiguous={}\n", .{
        view.rows(), view.cols(), view.numel(), view.isContiguous(),
    });
    view.at2(1, 2).* = 99.0; // writes straight through into `buf`
    try out.print("[view] buf[5] after write-through = {d:.1}\n", .{buf[5]});

    const via_ctx = ctx.tensor(&.{ 2, 3 }, &buf); // same memory, still a view
    try out.print("[view] ctx.tensor sees it too: {d:.1}\n", .{via_ctx.get2(1, 2)});
    // NOTE: never ctx.freeTensor(view) — the memory belongs to `buf`.

    // 2) Allocator-owned factories (these DO need ctx.freeTensor).
    const zeros = try ctx.zeros(&.{ 2, 3 });
    defer ctx.freeTensor(zeros);
    const ones = try ctx.ones(&.{3});
    defer ctx.freeTensor(ones);
    const full = try ctx.full(&.{ 2, 2 }, 7.5);
    defer ctx.freeTensor(full);
    const uni = try ctx.randUniform(&.{4}, -1.0, 1.0);
    defer ctx.freeTensor(uni);
    const nrm = try ctx.randNormal(&.{4}, 0.0, 1.0);
    defer ctx.freeTensor(nrm);
    try out.print("[factories] zeros numel={d} ones[0]={d:.1} full[1,1]={d:.1}\n", .{
        zeros.numel(), ones.get1(0), full.get2(1, 1),
    });
    try out.print("[factories] randUniform = {d:.3} {d:.3} {d:.3} {d:.3}\n", .{
        uni.get1(0), uni.get1(1), uni.get1(2), uni.get1(3),
    });
    try out.print("[factories] randNormal  = {d:.3} {d:.3} {d:.3} {d:.3}\n", .{
        nrm.get1(0), nrm.get1(1), nrm.get1(2), nrm.get1(3),
    });

    // 3) Zero-copy 2D transpose view.
    const m = try ctx.alloc(&.{ 2, 3 });
    defer ctx.freeTensor(m);
    for (0..2) |i| {
        for (0..3) |j| m.at2(i, j).* = @floatFromInt(i * 3 + j);
    }
    const mt = m.transpose2d();
    try out.print("[transpose2d] {d}x{d} -> {d}x{d}; mt[2,1] == m[1,2] == {d:.1}\n", .{
        m.rows(), m.cols(), mt.rows(), mt.cols(), mt.get2(2, 1),
    });

    // 4) 4D permute (NCHW -> NHWC-style axis shuffle), still zero-copy.
    const x4 = try ctx.alloc(&.{ 1, 2, 3, 2 });
    defer ctx.freeTensor(x4);
    for (x4.data, 0..) |*v, i| v.* = @floatFromInt(i);
    const p = x4.permute(&.{ 0, 2, 1, 3 });
    try out.print("[permute] {any} -> {any}; p[0,2,1,1]=={d:.1} x4[0,1,2,1]=={d:.1}\n", .{
        x4.dims(), p.dims(), p.get4(0, 2, 1, 1), x4.get4(0, 1, 2, 1),
    });

    // 5) Broadcast shape inference + stride-0 broadcast view.
    const bs = try Mat.broadcastShape(&.{ 3, 1 }, &.{ 1, 4 });
    try out.print("[broadcastShape] (3,1) x (1,4) -> rank {d} shape {any}\n", .{
        bs.rank, bs.shape[0..bs.rank],
    });
    const col = try ctx.alloc(&.{ 3, 1 });
    defer ctx.freeTensor(col);
    @memcpy(col.data, &[_]f32{ 10, 20, 30 });
    const bc = try col.broadcastTo(bs.shape[0..bs.rank]);
    try out.print("[broadcastTo] bc[0,3]={d:.1} bc[1,0]={d:.1} bc[2,3]={d:.1} (stride 0)\n", .{
        bc.get2(0, 3), bc.get2(1, 0), bc.get2(2, 3),
    });

    // 6) Contiguous row slices.
    const rows = m.sliceRows(1, 2);
    try out.print("[sliceRows] rows 1..2 -> {any} rowSlice(0) -> {any}\n", .{
        rows.data, m.rowSlice(0),
    });

    // 7) reshape / copyFrom / fill / contiguous / clone.
    const r = m.reshape(&.{ 3, 2 });
    try out.print("[reshape] {any} -> {any}\n", .{ m.dims(), r.dims() });

    const dst = try ctx.zeros(&.{ 2, 3 });
    defer ctx.freeTensor(dst);
    dst.copyFrom(m);
    dst.fill(0.5);
    try out.print("[copyFrom+fill] dst[0,0]={d:.1} dst[1,2]={d:.1}\n", .{ dst.get2(0, 0), dst.get2(1, 2) });

    const dense = try mt.contiguous(ctx.allocator);
    defer ctx.freeTensor(dense);
    try out.print("[contiguous] {any} contiguous={} [0,1]={d:.1}\n", .{
        dense.dims(), dense.isContiguous(), dense.get2(0, 1),
    });

    const cl = try m.clone(ctx.allocator);
    defer ctx.freeTensor(cl);
    cl.at2(0, 0).* = -1.0;
    try out.print("[clone] clone[0,0]={d:.1} original[0,0]={d:.1} (independent)\n", .{
        cl.get2(0, 0), m.get2(0, 0),
    });

    try out.flush();
}
