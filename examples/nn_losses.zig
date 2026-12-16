const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

fn printVec(out: *std.Io.Writer, label: []const u8, values: []const f32) !void {
    try out.print("{s}", .{label});
    for (values, 0..) |v, i| {
        if (i > 0) try out.writeAll(", ");
        try out.print("{d:.5}", .{v});
    }
    try out.writeAll("\n");
}

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    // Shared regression target for MSE and Huber.
    var tgt2_data = [_]f32{ 0.0, 1.0, 1.0, 0.0 };
    const tgt2 = ctx.tensor(&.{ 2, 2 }, &tgt2_data);

    // --- 1) mseLoss ---
    var p_mse = try nn.Param.init(ctx, &.{ 2, 2 });
    defer p_mse.deinit();
    @memcpy(p_mse.data.data, &[_]f32{ 0.2, -0.4, 0.6, 0.8 });
    const mse = tape.param(&p_mse).mseLoss(tgt2);
    const mse_val = try mse.item();
    try tape.backward(mse);
    try out.print("mseLoss       pred=[0.2,-0.4,0.6,0.8] target=[0,1,1,0] loss={d:.6}\n", .{mse_val});
    try printVec(out, "  dL/dpred = ", p_mse.grad.data);

    // --- 2) huberLoss with delta = 0.5 ---
    tape.reset();
    var p_hub = try nn.Param.init(ctx, &.{ 2, 2 });
    defer p_hub.deinit();
    @memcpy(p_hub.data.data, &[_]f32{ 0.2, -0.4, 0.6, 0.8 });
    const huber = tape.param(&p_hub).huberLoss(tgt2, 0.5);
    const huber_val = try huber.item();
    try tape.backward(huber);
    try out.print("huberLoss d=.5 pred=[0.2,-0.4,0.6,0.8] target=[0,1,1,0] loss={d:.6}\n", .{huber_val});
    try printVec(out, "  dL/dpred = ", p_hub.grad.data);

    // --- 3) bceWithLogits ---
    tape.reset();
    var logits_bce_data = [_]f32{ 0.0, 1.5, -1.0, 0.5 };
    var tgt_bce_data = [_]f32{ 0.0, 1.0, 0.0, 1.0 };
    const tgt_bce = ctx.tensor(&.{4}, &tgt_bce_data);
    var p_bce = try nn.Param.init(ctx, &.{4});
    defer p_bce.deinit();
    @memcpy(p_bce.data.data, &logits_bce_data);
    const bce = tape.param(&p_bce).bceWithLogits(tgt_bce);
    const bce_val = try bce.item();
    try tape.backward(bce);
    try out.print("bceWithLogits logits=[0,1.5,-1,0.5] target=[0,1,0,1] loss={d:.6}\n", .{bce_val});
    try printVec(out, "  dL/dlogits = ", p_bce.grad.data);

    // --- 4) crossEntropy with []const u8 labels ---
    tape.reset();
    var logits_ce_data = [_]f32{
        1.0,  0.5,  0.2, -0.3,
        -0.2, 0.4,  1.5, 0.1,
        0.3,  -0.5, 0.2, 0.9,
    };
    const labels = [_]u8{ 0, 2, 1 };
    var p_ce = try nn.Param.init(ctx, &.{ 3, 4 });
    defer p_ce.deinit();
    @memcpy(p_ce.data.data, &logits_ce_data);
    const ce = tape.param(&p_ce).crossEntropy(&labels);
    const ce_val = try ce.item();
    try tape.backward(ce);
    try out.print("crossEntropy  [3,4] labels=[0,2,1] loss={d:.6}\n", .{ce_val});
    try printVec(out, "  dL/dlogits = ", p_ce.grad.data);

    try out.flush();
}
