//! GAP DETECTOR: `zoro.nn.EmbeddingBag` does not exist yet.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 13 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var bag = try zoro.nn.EmbeddingBag.init(ctx, 100, 16, .{ .mode = .mean });
    defer bag.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    // Variable-length documents concatenated: 3 bags of 2, 3 and 1 tokens.
    const ids = [_]u32{ 4, 7, 1, 2, 3, 9, 0 };
    const offsets = [_]u32{ 0, 2, 5 };

    const out2d = bag.forward(&tape, &ids, &offsets);
    try out.print("EmbeddingBag dims={any}\n", .{out2d.dims()});
    try out.flush();
}
