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
