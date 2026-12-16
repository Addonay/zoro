const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const batch = 2;
    const input_dim = 4;
    const hidden_dim = 8;
    const seq_len = 5;

    var gru = try nn.GRUCell.init(ctx, input_dim, hidden_dim);
    defer gru.deinit();
    try out.print("GRUCell input={d} hidden={d} params={d}\n", .{ input_dim, hidden_dim, nn.paramCount(&gru) });

    // Synthetic sequence: 5 random [2,4] input frames and a fixed target state.
    var xs: [seq_len]zoro.Mat = undefined;
    for (&xs) |*x| x.* = try ctx.randUniform(&.{ batch, input_dim }, -1, 1);
    defer {
        for (&xs) |x| ctx.freeTensor(x);
    }
    const h0 = try ctx.zeros(&.{ batch, hidden_dim });
    defer ctx.freeTensor(h0);
    const target = try ctx.ones(&.{ batch, hidden_dim });
    defer ctx.freeTensor(target);

    var opt = try zoro.optim.AdamW.forModel(ctx, &gru, .{ .lr = 0.05, .weight_decay = 0.0 });
    defer opt.deinit();

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    // Rollout a short sequence and backprop through every step (BPTT).
    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..30) |step| {
        tape.reset();
        opt.zeroGrad();

        var h = tape.input(h0);
        for (0..seq_len) |t| h = gru.step(tape.input(xs[t]), h);

        const loss = h.mseLoss(target);
        const val = try loss.item();
        if (step == 0) first_loss = val;
        last_loss = val;
        try tape.backward(loss);
        opt.step();

        if (step % 10 == 0 or step == 29) {
            try out.print("  step {d:2}: BPTT loss = {d:.6}\n", .{ step, val });
        }
    }
    try out.print("GRU loss before={d:.6} after={d:.6}\n", .{ first_loss, last_loss });

    // Final rollout with the trained cell.
    tape.reset();
    var h = tape.input(h0);
    for (0..seq_len) |t| h = gru.step(tape.input(xs[t]), h);
    try tape.check();
    try out.print("final hidden state {any}:\n", .{h.dims()});
    for (0..batch) |b| {
        try out.print("  row {d}: {d:.4} {d:.4} {d:.4} ...\n", .{
            b,
            h.value().get2(b, 0),
            h.value().get2(b, 1),
            h.value().get2(b, 2),
        });
    }

    try out.flush();
}
