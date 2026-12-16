const std = @import("std");
const Mat = @import("../core/tensor.zig").Tensor(f32);

/// Named tensor entry for HuggingFace `.safetensors` serialization/deserialization.
pub const NamedTensor = struct {
    name: []const u8,
    tensor: Mat,
};

/// Serializes tensors to standard HuggingFace `.safetensors` binary format:
/// `[u64_le header_len][JSON header][raw contiguous f32 data]`.
pub fn encode(allocator: std.mem.Allocator, tensors: []const NamedTensor) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(allocator);

    try header.append(allocator, '{');
    var data_offset: usize = 0;

    for (tensors, 0..) |entry, idx| {
        std.debug.assert(entry.tensor.isContiguous());
        if (idx > 0) try header.append(allocator, ',');
        const byte_len = entry.tensor.numel() * @sizeOf(f32);
        const end_offset = data_offset + byte_len;

        // `"name":{"dtype":"F32","shape":[...],"data_offsets":[start,end]}`
        try header.append(allocator, '"');
        try header.appendSlice(allocator, entry.name);
        try header.appendSlice(allocator, "\":{\"dtype\":\"F32\",\"shape\":[");
        for (entry.tensor.dims(), 0..) |dim, di| {
            if (di > 0) try header.append(allocator, ',');
            var num_buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&num_buf, "{d}", .{dim});
            try header.appendSlice(allocator, s);
        }
        var off_buf: [64]u8 = undefined;
        const off_s = try std.fmt.bufPrint(&off_buf, "],\"data_offsets\":[{d},{d}]}}", .{ data_offset, end_offset });
        try header.appendSlice(allocator, off_s);
        data_offset = end_offset;
    }
    try header.append(allocator, '}');

    // Pad header with spaces to 8-byte alignment per safetensors best practices
    while (header.items.len % 8 != 0) try header.append(allocator, ' ');

    const total_len = 8 + header.items.len + data_offset;
    const out = try allocator.alloc(u8, total_len);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8 .. 8 + header.items.len], header.items);

    var pos: usize = 8 + header.items.len;
    for (tensors) |entry| {
        const raw = std.mem.sliceAsBytes(entry.tensor.data[0..entry.tensor.numel()]);
        @memcpy(out[pos .. pos + raw.len], raw);
        pos += raw.len;
    }
    return out;
}

/// Loads matching named F32 tensors from a `.safetensors` byte buffer into caller-owned tensors.
pub fn decodeInto(allocator: std.mem.Allocator, bytes: []const u8, targets: []const NamedTensor) !void {
    if (bytes.len < 8) return error.InvalidSafetensors;
    const header_len = std.mem.readInt(u64, bytes[0..8], .little);
    if (8 + header_len > bytes.len) return error.InvalidSafetensors;

    const header_json = bytes[8 .. 8 + header_len];
    const body = bytes[8 + header_len ..];

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidSafetensors;
    const root_obj = parsed.value.object;

    for (targets) |entry| {
        const val = root_obj.get(entry.name) orelse return error.MissingTensor;
        if (val != .object) return error.InvalidSafetensors;
        const obj = val.object;

        const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
        if (dtype_val != .string or !std.mem.eql(u8, dtype_val.string, "F32")) return error.UnsupportedDtype;

        const offsets_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
        if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidSafetensors;
        const start: usize = @intCast(offsets_val.array.items[0].integer);
        const end: usize = @intCast(offsets_val.array.items[1].integer);

        const expected_bytes = entry.tensor.numel() * @sizeOf(f32);
        if (end < start or (end - start) != expected_bytes or end > body.len) return error.ShapeMismatch;

        @memcpy(std.mem.sliceAsBytes(entry.tensor.data[0..entry.tensor.numel()]), body[start..end]);
    }
}

pub fn saveFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, tensors: []const NamedTensor) !void {
    const encoded = try encode(allocator, tensors);
    defer allocator.free(encoded);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = encoded });
}

pub fn loadFileInto(io: std.Io, allocator: std.mem.Allocator, path: []const u8, targets: []const NamedTensor) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);
    try decodeInto(allocator, bytes, targets);
}

test "safetensors encode and decodeInto round-trip" {
    const allocator = std.testing.allocator;
    var w1 = try Mat.alloc(allocator, &.{ 2, 3 });
    defer w1.deinit(allocator);
    @memcpy(w1.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });

    var b1 = try Mat.alloc(allocator, &.{3});
    defer b1.deinit(allocator);
    @memcpy(b1.data, &[_]f32{ -0.5, 0.25, 1.5 });

    const blob = try encode(allocator, &.{
        .{ .name = "fc1.weight", .tensor = w1 },
        .{ .name = "fc1.bias", .tensor = b1 },
    });
    defer allocator.free(blob);

    var w1_out = try Mat.zeros(allocator, &.{ 2, 3 });
    defer w1_out.deinit(allocator);
    var b1_out = try Mat.zeros(allocator, &.{3});
    defer b1_out.deinit(allocator);

    try decodeInto(allocator, blob, &.{
        .{ .name = "fc1.weight", .tensor = w1_out },
        .{ .name = "fc1.bias", .tensor = b1_out },
    });

    try std.testing.expectEqualSlices(f32, w1.data, w1_out.data);
    try std.testing.expectEqualSlices(f32, b1.data, b1_out.data);
}

test "safetensors decodes a subset and rejects malformed inputs" {
    const allocator = std.testing.allocator;

    var a = try Mat.alloc(allocator, &.{ 2, 2 });
    defer a.deinit(allocator);
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 4 });
    var b = try Mat.alloc(allocator, &.{3});
    defer b.deinit(allocator);
    @memcpy(b.data, &[_]f32{ 5, 6, 7 });

    const blob = try encode(allocator, &.{
        .{ .name = "a", .tensor = a },
        .{ .name = "b", .tensor = b },
    });
    defer allocator.free(blob);

    // Decode only the second tensor.
    var b_out = try Mat.zeros(allocator, &.{3});
    defer b_out.deinit(allocator);
    try decodeInto(allocator, blob, &.{.{ .name = "b", .tensor = b_out }});
    try std.testing.expectEqualSlices(f32, b.data, b_out.data);

    // Unknown tensor name.
    try std.testing.expectError(error.MissingTensor, decodeInto(allocator, blob, &.{.{ .name = "nope", .tensor = b_out }}));

    // Target has too many elements for the stored payload.
    var big = try Mat.zeros(allocator, &.{ 4, 4 });
    defer big.deinit(allocator);
    try std.testing.expectError(error.ShapeMismatch, decodeInto(allocator, blob, &.{.{ .name = "a", .tensor = big }}));

    // Truncated buffers.
    try std.testing.expectError(error.InvalidSafetensors, decodeInto(allocator, blob[0..4], &.{}));
    try std.testing.expectError(error.ShapeMismatch, decodeInto(allocator, blob[0 .. blob.len - 1], &.{.{ .name = "b", .tensor = b_out }}));

    // Unsupported dtype header.
    {
        const header = "{\"x\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
        const buf = try allocator.alloc(u8, 8 + header.len + 2);
        defer allocator.free(buf);
        std.mem.writeInt(u64, buf[0..8], header.len, .little);
        @memcpy(buf[8 .. 8 + header.len], header);
        buf[8 + header.len] = 0;
        buf[8 + header.len + 1] = 0;
        var one = [_]f32{0};
        const target = Mat.fromSlice(&.{1}, &one);
        try std.testing.expectError(error.UnsupportedDtype, decodeInto(allocator, buf, &.{.{ .name = "x", .tensor = target }}));
    }
}
