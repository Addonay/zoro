//! GAP DETECTOR: `zoro.optim.saveState` / `loadState` do not exist yet - optimizer
//! moments cannot be checkpointed, so training cannot resume exactly.
//! `zig build missing` asserts this file still fails to compile.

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

    var opt = try zoro.optim.AdamW.init(ctx, &.{&p}, .{ .lr = 1e-3 });
    defer opt.deinit();

    // ... train for a while ...
    const path = "/tmp/opencode/adamw.state";
    try zoro.optim.saveState(init.io, ctx, path, &opt);

    // ... later, resume with identical moments and step count ...
    try zoro.optim.loadState(init.io, ctx, path, &opt);
    try out.print("resumed AdamW at step {d}\n", .{opt.t});
    try out.flush();
}
