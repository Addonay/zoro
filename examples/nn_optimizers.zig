const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const Net = struct {
    fc1: nn.Linear,
    fc2: nn.Linear,

    fn init(ctx: *zoro.Context) !Net {
        return .{
            .fc1 = try nn.Linear.init(ctx, 3, 8, .{ .init = .he_uniform }),
            .fc2 = try nn.Linear.init(ctx, 8, 2, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *Net, x: nn.Var) nn.Var {
        return x.layer(&self.fc1).gelu().layer(&self.fc2);
    }
};

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    // --- 1) SGD with momentum + weight decay on a quadratic ---
    var q = try nn.Param.init(ctx, &.{2});
    defer q.deinit();
    @memcpy(q.data.data, &[_]f32{ 5.0, -3.0 });
    var tgt_data = [_]f32{ 1.0, -2.0 };
    const tgt = ctx.tensor(&.{2}, &tgt_data);

    var sgd = try zoro.optim.SGD.init(ctx, &.{&q}, .{ .lr = 0.1, .momentum = 0.9, .weight_decay = 0.01 });
    defer sgd.deinit();

    try out.print("SGD (lr=0.1, momentum=0.9, wd=0.01) minimizing ||p - [1,-2]||^2\n", .{});
    for (0..80) |step| {
        tape.reset();
        sgd.zeroGrad();
        const loss = tape.param(&q).mseLoss(tgt);
        const val = try loss.item();
        try tape.backward(loss);
        sgd.step();
        if (step % 20 == 0) {
            try out.print("  step {d:2}: loss={d:.6} p=[{d:.4}, {d:.4}]\n", .{
                step, val, q.data.data[0], q.data.data[1],
            });
        }
    }
    try out.print("  final p = [{d:.4}, {d:.4}]\n", .{ q.data.data[0], q.data.data[1] });

    // --- 2) AdamW on a model + clipGradNorm + setLr ---
    var net = try Net.init(ctx);
    defer nn.deinitModel(&net);
    var opt = try zoro.optim.AdamW.forModel(ctx, &net, .{ .lr = 0.02, .weight_decay = 0.01 });
    defer opt.deinit();

    const xb = try ctx.randUniform(&.{ 4, 3 }, -1, 1);
    defer ctx.freeTensor(xb);
    const yb = try ctx.zeros(&.{ 4, 2 });
    defer ctx.freeTensor(yb);

    try out.print("\nAdamW on Net (params={d}):\n", .{nn.paramCount(&net)});
    for (0..60) |step| {
        tape.reset();
        opt.zeroGrad();
        const loss = net.forward(tape.input(xb)).mseLoss(yb);
        const val = try loss.item();
        try tape.backward(loss);
        const grad_norm = opt.clipGradNorm(1.0);
        opt.setLr(if (step < 30) 0.02 else 0.005);
        opt.step();
        if (step == 0 or step == 29 or step == 30 or step == 59) {
            try out.print("  step {d:2}: loss={d:.6} grad_norm={d:.4} lr={d:.4}\n", .{
                step, val, grad_norm, opt.opts.lr,
            });
        }
    }

    // --- 3) LR scheduler trajectories ---
    const cosine = zoro.optim.CosineAnnealingLR{
        .max_lr = 0.01,
        .min_lr = 0.0001,
        .warmup_steps = 5,
        .total_steps = 40,
    };
    const step_lr = zoro.optim.StepLR{ .base_lr = 0.01, .step_size = 10, .gamma = 0.5 };

    try out.print("\nLR schedules:\n  step |  cosine  |  stepLR\n", .{});
    for (0..41) |step| {
        if (step % 5 == 0) {
            try out.print("  {d:4} | {d:.6} | {d:.6}\n", .{ step, cosine.lrAt(step), step_lr.lrAt(step) });
        }
    }

    try out.flush();
}
