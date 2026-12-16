const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // Leaf inputs are stack arrays wrapped by non-owning `ctx.tensor()` views.
    var a_data = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var b_data = [_]f32{ 0.5, -0.5, 1.0, -1.0, 0.25, -0.25 };
    const a_mat = ctx.tensor(&.{ 2, 3 }, &a_data);
    const b_mat = ctx.tensor(&.{ 2, 3 }, &b_data);

    // Trainable parameter [3, 2] with its own gradient buffer.
    var weight = try nn.Param.init(ctx, &.{ 3, 2 });
    defer weight.deinit();
    for (weight.data.data, 0..) |*v, i| v.* = 0.1 * @as(f32, @floatFromInt(i + 1));

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    const a = tape.input(a_mat);
    const b = tape.input(b_mat);
    const wp = tape.param(&weight);

    // --- Elementwise arithmetic with broadcasting ---
    const sum = a.add(b);
    const diff = a.sub(b);
    const scaled = diff.scale(0.5);
    const prod = a.mul(b);
    try tape.check();
    try out.print("add   dims={any} first={d:.3}\n", .{ sum.dims(), sum.value().data[0] });
    try out.print("sub   dims={any} first={d:.3}\n", .{ diff.dims(), diff.value().data[0] });
    try out.print("scale dims={any} first={d:.3}\n", .{ scaled.dims(), scaled.value().data[0] });
    try out.print("mul   dims={any} first={d:.3}\n", .{ prod.dims(), prod.value().data[0] });

    // --- Structural ops: reshape + permute ---
    const reshaped = prod.reshape(&.{ 3, 2 });
    const permuted = reshaped.permute(&.{ 1, 0 });
    try tape.check();
    try out.print("reshape  dims={any}\n", .{reshaped.dims()});
    try out.print("permute  dims={any} first={d:.3}\n", .{ permuted.dims(), permuted.value().data[0] });

    // --- Activation functions ---
    const r = scaled.relu();
    const g = a.gelu();
    const s = a.silu();
    const sig = a.sigmoid();
    const th = a.tanh();
    const sm = a.softmax();
    const dr = a.dropout(0.5, true);
    try tape.check();
    try out.print("relu    first={d:.3}\n", .{r.value().data[0]});
    try out.print("gelu    first={d:.4}\n", .{g.value().data[0]});
    try out.print("silu    first={d:.4}\n", .{s.value().data[0]});
    try out.print("sigmoid first={d:.4}\n", .{sig.value().data[0]});
    try out.print("tanh    first={d:.4}\n", .{th.value().data[0]});
    try out.print("softmax row0 sum={d:.4}\n", .{sm.value().get2(0, 0) + sm.value().get2(0, 1) + sm.value().get2(0, 2)});
    var zeros: usize = 0;
    for (dr.value().data) |v| {
        if (v == 0.0) zeros += 1;
    }
    try out.print("dropout p=0.5 zeros={d}/{d}\n", .{ zeros, dr.value().numel() });

    // --- Matmul + MSE loss + reverse-mode backprop ---
    const logits = a.matmul(wp);
    var tgt_data = [_]f32{ 0.0, 1.0, 1.0, 0.0 };
    const tgt = ctx.tensor(&.{ 2, 2 }, &tgt_data);
    const loss = logits.mseLoss(tgt);
    try tape.check();
    try out.print("matmul dims={any} logits[0,0]={d:.4}\n", .{ logits.dims(), logits.value().get2(0, 0) });
    const loss_val = try loss.item();
    try out.print("mse loss = {d:.6} (loss dims={any})\n", .{ loss_val, loss.dims() });

    try tape.backward(loss);
    try out.print("dL/dW dims={any} grad[0,0]={d:.6} grad[2,1]={d:.6}\n", .{
        weight.grad.dims(),
        weight.grad.data[0],
        weight.grad.data[5],
    });
    try out.print("scalar grad = {d:.1}\n", .{loss.grad().data[0]});

    // --- Deferred error handling: errors captured by fluent chaining ---
    tape.reset();
    const bad = tape.wrap(@as(anyerror!nn.NodeId, error.SyntheticFailure));
    _ = bad;
    if (tape.check()) |_| {
        try out.print("unexpected: no deferred error\n", .{});
    } else |err| {
        try out.print("deferred error surfaced by check(): {s}\n", .{@errorName(err)});
    }
    // `reset()` clears the deferred error state and reclaims tape intermediates.
    tape.reset();
    try tape.check();
    try out.print("tape reset cleared deferred error\n", .{});

    try out.flush();
}
