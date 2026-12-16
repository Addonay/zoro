//! Optimizer state checkpointing (`zoro.optim.saveState` / `loadState`) for exact training resumption.
const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 12 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var p = try zoro.nn.Param.init(ctx, &.{ 4, 4 });
    defer p.deinit();
    p.data.fill(1.0);

    var opt = try zoro.optim.AdamW.init(ctx, &.{&p}, .{ .lr = 1e-3 });
    defer opt.deinit();

    // Run 3 steps so step counter and first/second moments are populated
    for (0..3) |_| {
        opt.zeroGrad();
        p.grad.fill(0.5);
        opt.step();
    }

    const path = "/tmp/zoro_adamw.state";
    try zoro.optim.saveState(init.io, ctx, path, &opt);
    defer std.Io.Dir.cwd().deleteFile(init.io, path) catch {};

    var resumed = try zoro.optim.AdamW.init(ctx, &.{&p}, .{ .lr = 1e-3 });
    defer resumed.deinit();
    try zoro.optim.loadState(init.io, ctx, path, &resumed);

    try out.print("saved step={d} resumed step={d}\n", .{ opt.t, resumed.t });
    try out.flush();
}
