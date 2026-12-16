//! Dynamic heterogeneous `zoro.nn.Sequential` container with full comptime `forModel`/`paramCount`/`eval` reflection.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 10 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var model = zoro.nn.Sequential.init(ctx);
    defer model.deinit();

    try model.add(try zoro.nn.Linear.init(ctx, 4, 8, .{}));
    try model.addAct(.relu);
    try model.add(zoro.nn.Dropout.init(0.1));
    try model.add(try zoro.nn.Linear.init(ctx, 8, 2, .{}));

    var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 0.01 });
    defer opt.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    var x_buf: [3 * 4]f32 = undefined;
    for (&x_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1;
    const y = model.forward(tape.input(ctx.tensor(&.{ 3, 4 }, &x_buf)));
    try tape.check();

    try out.print("Sequential layers={d} params={d} out dims={any}\n", .{
        model.len(),
        zoro.nn.paramCount(&model),
        y.dims(),
    });
    try out.flush();
}
