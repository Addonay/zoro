//! GAP DETECTOR: `zoro.nn.CrossAttention` does not exist yet - `MultiHeadAttention`
//! only does self-attention, there is no decoder cross-attention layer.
//! `zig build missing` asserts this file still fails to compile.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 11 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var xattn = try zoro.nn.CrossAttention.init(ctx, 8, 2, .{});
    defer xattn.deinit();

    var tape = zoro.nn.Tape.init(ctx);
    defer tape.deinit();

    var dec_buf: [3 * 8]f32 = undefined;
    var enc_buf: [5 * 8]f32 = undefined;
    for (&dec_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.1;
    for (&enc_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.05;

    const dec = tape.input(ctx.tensor(&.{ 3, 8 }, &dec_buf));
    const enc = tape.input(ctx.tensor(&.{ 5, 8 }, &enc_buf));

    // Queries from the decoder, keys/values from the encoder.
    const y = xattn.forward(dec, enc);
    try out.print("cross-attention dims={any}\n", .{y.dims()});
    try out.flush();
}
