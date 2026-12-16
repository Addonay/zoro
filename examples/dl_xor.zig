const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const XorNet = struct {
    fc1: nn.Linear,
    fc2: nn.Linear,

    fn init(ctx: *zoro.Context) !XorNet {
        return .{
            .fc1 = try nn.Linear.init(ctx, 2, 8, .{ .init = .xavier_uniform }),
            .fc2 = try nn.Linear.init(ctx, 8, 1, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *XorNet, x: nn.Var) nn.Var {
        return x.layer(&self.fc1).tanh().layer(&self.fc2).sigmoid();
    }
};

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var x_data = [_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 };
    var y_data = [_]f32{ 0, 1, 1, 0 };
    const x_mat = ctx.tensor(&.{ 4, 2 }, &x_data);
    const y_mat = ctx.tensor(&.{ 4, 1 }, &y_data);

    var net = try XorNet.init(ctx);
    defer nn.deinitModel(&net);

    var opt = try zoro.optim.AdamW.forModel(ctx, &net, .{ .lr = 0.05, .weight_decay = 0.0 });
    defer opt.deinit();

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    for (0..600) |epoch| {
        tape.reset();
        opt.zeroGrad();

        const loss = net.forward(tape.input(x_mat)).mseLoss(y_mat);
        try tape.backward(loss);
        opt.step();

        if (epoch % 150 == 0 or epoch == 599) {
            try out.print("epoch {d:3}: loss = {d:.6}\n", .{ epoch, try loss.item() });
        }
    }

    tape.reset();
    const pred = net.forward(tape.input(x_mat));
    try tape.check();
    try out.print("\nXOR predictions:\n{f}\n", .{pred.value()});
    try out.flush();
}
