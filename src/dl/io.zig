const std = @import("std");
const ag = @import("autograd.zig");
const mod = @import("module.zig");
const Context = @import("../context.zig").Context;

const magic = "ZORO";
const format_version: u32 = 1;

/// Serializes any model struct directly to a compact binary checkpoint (`ZORO` header + little-endian f32 data).
pub fn saveModel(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const params = try mod.collectParams(ctx, model_ptr);
    defer ctx.free(params);
    try saveParams(io, ctx, path, params);
}

/// Loads parameters from a binary checkpoint directly into any matching model struct.
pub fn loadModel(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const params = try mod.collectParams(ctx, model_ptr);
    defer ctx.free(params);
    try loadParams(io, ctx, path, params);
}

/// Serializes explicit parameter pointers to a compact binary checkpoint.
pub fn saveParams(io: std.Io, ctx: *Context, path: []const u8, params: []const *ag.Param) !void {
    const allocator = ctx.allocator;
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(allocator);

    try bytes.appendSlice(allocator, magic);
    try appendInt(&bytes, allocator, u32, format_version);
    try appendInt(&bytes, allocator, u32, @intCast(params.len));

    for (params) |p| {
        const numel: u64 = p.data.numel();
        try appendInt(&bytes, allocator, u64, numel);
        const raw = std.mem.sliceAsBytes(p.data.data[0..p.data.numel()]);
        try bytes.appendSlice(allocator, raw);
    }

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes.items });
}

/// Loads parameters from a binary checkpoint, validating header, count, and tensor sizes.
pub fn loadParams(io: std.Io, ctx: *Context, path: []const u8, params: []const *ag.Param) !void {
    const allocator = ctx.allocator;
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(data);

    if (data.len < 12 or !std.mem.eql(u8, data[0..4], magic)) return error.InvalidCheckpoint;
    const version = std.mem.readInt(u32, data[4..8], .little);
    if (version != format_version) return error.UnsupportedCheckpointVersion;
    const count = std.mem.readInt(u32, data[8..12], .little);
    if (count != params.len) return error.ParameterCountMismatch;

    var pos: usize = 12;
    for (params) |p| {
        if (pos + 8 > data.len) return error.TruncatedCheckpoint;
        const numel = std.mem.readInt(u64, data[pos..][0..8], .little);
        pos += 8;
        if (numel != p.data.numel()) return error.ShapeMismatch;

        const byte_len = p.data.numel() * @sizeOf(f32);
        if (pos + byte_len > data.len) return error.TruncatedCheckpoint;
        @memcpy(std.mem.sliceAsBytes(p.data.data[0..p.data.numel()]), data[pos .. pos + byte_len]);
        pos += byte_len;
    }
}

fn appendInt(list: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, value: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &buf, value, .little);
    try list.appendSlice(allocator, &buf);
}

test "binary checkpoint round-trip, count/size mismatches, and corrupt headers" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(ctx.allocator, ".zig-cache/tmp/{s}/params.bin", .{tmp.sub_path});
    defer ctx.allocator.free(path);

    var p1 = try ag.Param.init(ctx, &.{ 2, 3 });
    defer p1.deinit();
    var p2 = try ag.Param.init(ctx, &.{4});
    defer p2.deinit();
    for (p1.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 1.0;
    @memcpy(p2.data.data, &[_]f32{ 9, -8, 7, -6 });

    try saveParams(io, ctx, path, &.{ &p1, &p2 });

    const p1_before = try ctx.allocator.dupe(f32, p1.data.data);
    defer ctx.allocator.free(p1_before);
    p1.data.fill(0);
    p2.data.fill(0);
    try loadParams(io, ctx, path, &.{ &p1, &p2 });
    try std.testing.expectEqualSlices(f32, p1_before, p1.data.data);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 9, -8, 7, -6 }, p2.data.data);

    // Wrong parameter count.
    try std.testing.expectError(error.ParameterCountMismatch, loadParams(io, ctx, path, &.{&p1}));

    // Wrong tensor size.
    var p3 = try ag.Param.init(ctx, &.{7});
    defer p3.deinit();
    try std.testing.expectError(error.ShapeMismatch, loadParams(io, ctx, path, &.{ &p3, &p2 }));

    // Not a checkpoint at all.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "nope" });
    try std.testing.expectError(error.InvalidCheckpoint, loadParams(io, ctx, path, &.{ &p1, &p2 }));

    // Correct magic but unsupported format version.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(ctx.allocator);
        try buf.appendSlice(ctx.allocator, "ZORO");
        try appendInt(&buf, ctx.allocator, u32, 99);
        try appendInt(&buf, ctx.allocator, u32, 2);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
        try std.testing.expectError(error.UnsupportedCheckpointVersion, loadParams(io, ctx, path, &.{ &p1, &p2 }));
    }

    // Valid header but missing tensor payload.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(ctx.allocator);
        try buf.appendSlice(ctx.allocator, "ZORO");
        try appendInt(&buf, ctx.allocator, u32, 1);
        try appendInt(&buf, ctx.allocator, u32, 2);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
        try std.testing.expectError(error.TruncatedCheckpoint, loadParams(io, ctx, path, &.{ &p1, &p2 }));
    }
}

test "saveModel/loadModel round-trip through comptime reflection" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 9 });
    defer ctx.destroy();
    const io = std.testing.io;
    const nn = @import("nn.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(ctx.allocator, ".zig-cache/tmp/{s}/model.bin", .{tmp.sub_path});
    defer ctx.allocator.free(path);

    const Model = struct { fc: nn.Linear, norm: nn.RMSNorm };
    var model = Model{
        .fc = try nn.Linear.init(ctx, 3, 2, .{}),
        .norm = try nn.RMSNorm.init(ctx, 2, .{}),
    };
    defer model.fc.deinit();
    defer model.norm.deinit();

    const w_before = try ctx.allocator.dupe(f32, model.fc.w.data.data);
    defer ctx.allocator.free(w_before);
    const gamma_before = try ctx.allocator.dupe(f32, model.norm.gamma.data.data);
    defer ctx.allocator.free(gamma_before);

    try saveModel(io, ctx, path, &model);
    model.fc.w.data.fill(0);
    model.norm.gamma.data.fill(0);
    try loadModel(io, ctx, path, &model);

    try std.testing.expectEqualSlices(f32, w_before, model.fc.w.data.data);
    try std.testing.expectEqualSlices(f32, gamma_before, model.norm.gamma.data.data);
}
