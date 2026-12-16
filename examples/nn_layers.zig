const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const ToyNet = struct {
    fc1: nn.Linear,
    norm: nn.LayerNorm,
    fc2: nn.Linear,
    drop: nn.Dropout,

    fn init(ctx: *zoro.Context) !ToyNet {
        return .{
            .fc1 = try nn.Linear.init(ctx, 6, 8, .{ .init = .he_uniform }),
            .norm = try nn.LayerNorm.init(ctx, 8, .{}),
            .fc2 = try nn.Linear.init(ctx, 8, 3, .{ .init = .xavier_uniform }),
            .drop = nn.Dropout.init(0.1),
        };
    }

    fn forward(self: *ToyNet, x: nn.Var) nn.Var {
        return x.layer(&self.fc1).layer(&self.norm).gelu().layer(&self.drop).layer(&self.fc2);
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

    // --- Linear on 2D [N, D] and 3D [B, T, D] inputs ---
    var lin = try nn.Linear.init(ctx, 6, 5, .{});
    defer lin.deinit();

    var x2_data: [4 * 6]f32 = undefined;
    for (&x2_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1;
    const x2 = ctx.tensor(&.{ 4, 6 }, &x2_data);

    var x3_data: [2 * 3 * 6]f32 = undefined;
    for (&x3_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.2 - 0.4;
    const x3 = ctx.tensor(&.{ 2, 3, 6 }, &x3_data);

    const y2 = lin.forward(tape.input(x2));
    const y3 = lin.forward(tape.input(x3));
    try tape.check();
    try out.print("Linear 2D: [4,6] -> {any}\n", .{y2.dims()});
    try out.print("Linear 3D: [2,3,6] -> {any}\n", .{y3.dims()});

    // --- LayerNorm and RMSNorm on 2D and 3D ---
    var ln = try nn.LayerNorm.init(ctx, 6, .{});
    defer ln.deinit();
    var rms = try nn.RMSNorm.init(ctx, 6, .{});
    defer rms.deinit();
    const ln2 = ln.forward(tape.input(x2));
    const ln3 = ln.forward(tape.input(x3));
    const rms2 = rms.forward(tape.input(x2));
    const rms3 = rms.forward(tape.input(x3));
    try tape.check();
    try out.print("LayerNorm 2D -> {any}, 3D -> {any}\n", .{ ln2.dims(), ln3.dims() });
    try out.print("RMSNorm   2D -> {any}, 3D -> {any}\n", .{ rms2.dims(), rms3.dims() });

    // --- Embedding: 1D ids and batched ids ---
    var emb = try nn.Embedding.init(ctx, 10, 4, .{});
    defer emb.deinit();
    const e1 = emb.forward(&tape, &.{ 1, 3, 5 });
    var flat_ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const e2 = emb.forwardBatched(&tape, 2, 3, &flat_ids);
    try tape.check();
    try out.print("Embedding 1D [3] -> {any}, batched [2,3] -> {any}\n", .{ e1.dims(), e2.dims() });

    // --- Dropout train vs eval toggled via nn.train / nn.eval ---
    var ones_data: [32]f32 = @splat(1.0);
    const ones_mat = ctx.tensor(&.{ 1, 32 }, &ones_data);
    var drop = nn.Dropout.init(0.5);
    nn.train(&drop);
    const d_train = tape.input(ones_mat).apply(&drop);
    nn.eval(&drop);
    const d_eval = tape.input(ones_mat).apply(&drop);
    try tape.check();
    var train_zeros: usize = 0;
    for (d_train.value().data) |v| {
        if (v == 0.0) train_zeros += 1;
    }
    var eval_zeros: usize = 0;
    for (d_eval.value().data) |v| {
        if (v == 0.0) eval_zeros += 1;
    }
    try out.print("Dropout train zeros={d}, eval zeros={d}\n", .{ train_zeros, eval_zeros });

    // --- Conv2d + pooling + BatchNorm2d on a small 4D input ---
    var conv = try nn.Conv2d.init(ctx, 3, 4, 3, .{ .padding = 1 });
    defer conv.deinit();
    const img = try ctx.randUniform(&.{ 1, 3, 8, 8 }, -1, 1);
    defer ctx.freeTensor(img);
    const conv_out = conv.forward(tape.input(img));
    const max_p = conv_out.maxPool2d(2, 2);
    const avg_p = conv_out.avgPool2d(2, 2);
    try tape.check();
    try out.print("Conv2d [1,3,8,8] -> {any}\n", .{conv_out.dims()});
    try out.print("maxPool2d(2,2) -> {any}, avgPool2d(2,2) -> {any}\n", .{ max_p.dims(), avg_p.dims() });

    var bn = try nn.BatchNorm2d.init(ctx, 4, .{});
    defer bn.deinit();
    const bn_out = bn.forward(conv_out);
    try tape.check();
    try out.print("BatchNorm2d -> {any}, running_mean[0]={d:.5}\n", .{ bn_out.dims(), bn.running_mean[0] });

    // --- Toy forward/backward training loop with AdamW ---
    var net = try ToyNet.init(ctx);
    defer nn.deinitModel(&net);
    var opt = try zoro.optim.AdamW.forModel(ctx, &net, .{ .lr = 0.02, .weight_decay = 0.01 });
    defer opt.deinit();
    try out.print("ToyNet params = {d}\n", .{nn.paramCount(&net)});

    const xb = try ctx.randUniform(&.{ 4, 6 }, -1, 1);
    defer ctx.freeTensor(xb);
    const yb = try ctx.zeros(&.{ 4, 3 });
    defer ctx.freeTensor(yb);

    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..40) |step| {
        tape.reset();
        opt.zeroGrad();
        const loss = net.forward(tape.input(xb)).mseLoss(yb);
        const val = try loss.item();
        if (step == 0) first_loss = val;
        last_loss = val;
        try tape.backward(loss);
        opt.step();
        if (step % 10 == 0) {
            try out.print("  step {d:2}: loss = {d:.6}\n", .{ step, val });
        }
    }
    try out.print("ToyNet loss before={d:.6} after={d:.6}\n", .{ first_loss, last_loss });

    try out.flush();
}
