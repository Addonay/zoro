//! Generic comptime-reflective binary persistence for ANY `zoro.ml` estimator, transformer, or `Pipeline`.
//! Automatically serializes scalars, enums, optionals, fixed arrays, heap slices, nested structs,
//! and `Mat` tensors while skipping runtime handles (`*Context`, `Allocator`) and validating type identity.

const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);

const magic = "ZML1";
const format_version: u32 = 1;

fn typeFingerprint(comptime T: type) u64 {
    return std.hash.Wyhash.hash(0, @typeName(T));
}

/// Encodes any fitted `zoro.ml` model into a newly allocated binary buffer (`ctx.free(buf)`).
pub fn encodeModel(ctx: *Context, model_ptr: anytype) ![]u8 {
    const T = std.meta.Child(@TypeOf(model_ptr));
    const alloc = ctx.allocator;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);

    try buf.appendSlice(alloc, magic);
    try writeInt(&buf, alloc, u32, format_version);
    try writeInt(&buf, alloc, u64, typeFingerprint(T));
    try writeValue(&buf, alloc, model_ptr.*);
    return buf.toOwnedSlice(alloc);
}

/// Decodes a binary buffer back into `model_ptr`, freeing any previous state first and binding `ctx`.
pub fn decodeModel(ctx: *Context, bytes: []const u8, model_ptr: anytype) !void {
    const T = std.meta.Child(@TypeOf(model_ptr));
    if (bytes.len < 16 or !std.mem.eql(u8, bytes[0..4], magic)) return error.InvalidModelFile;
    const ver = std.mem.readInt(u32, bytes[4..8], .little);
    if (ver != format_version) return error.UnsupportedModelVersion;
    const fp = std.mem.readInt(u64, bytes[8..16], .little);
    if (fp != typeFingerprint(T)) return error.ModelTypeMismatch;

    if (@hasDecl(T, "deinit")) model_ptr.deinit();

    var cursor: usize = 16;
    const restored = try readValue(T, ctx, bytes, &cursor);
    model_ptr.* = restored;
}

/// Saves ANY `zoro.ml` estimator, scaler, transformer, or `Pipeline` to disk.
pub fn saveModel(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const bytes = try encodeModel(ctx, model_ptr);
    defer ctx.free(bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
}

/// Loads a previously saved `zoro.ml` model from disk into `model_ptr`.
pub fn loadModel(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, ctx.allocator, .unlimited);
    defer ctx.free(bytes);
    try decodeModel(ctx, bytes, model_ptr);
}

fn writeInt(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, comptime I: type, val: I) !void {
    var tmp: [@sizeOf(I)]u8 = undefined;
    std.mem.writeInt(I, &tmp, val, .little);
    try buf.appendSlice(alloc, &tmp);
}

fn readInt(comptime I: type, bytes: []const u8, cursor: *usize) !I {
    if (cursor.* + @sizeOf(I) > bytes.len) return error.TruncatedModelFile;
    const v = std.mem.readInt(I, bytes[cursor.*..][0..@sizeOf(I)], .little);
    cursor.* += @sizeOf(I);
    return v;
}

fn writeValue(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, val: anytype) !void {
    const T = @TypeOf(val);
    if (T == *Context or T == std.mem.Allocator) return;

    if (T == Mat) {
        try writeInt(buf, alloc, u64, val.rank);
        for (val.shape) |s| try writeInt(buf, alloc, u64, s);
        for (val.strides) |s| try writeInt(buf, alloc, u64, s);
        const len: u64 = if (val.rank == 0) 0 else val.data.len;
        try writeInt(buf, alloc, u64, len);
        if (len > 0) {
            try buf.appendSlice(alloc, std.mem.sliceAsBytes(val.data));
        }
        return;
    }

    switch (@typeInfo(T)) {
        .bool => try writeInt(buf, alloc, u8, if (val) 1 else 0),
        .int => {
            if (T == usize) {
                try writeInt(buf, alloc, u64, val);
            } else if (T == isize) {
                try writeInt(buf, alloc, i64, val);
            } else {
                try writeInt(buf, alloc, T, val);
            }
        },
        .float => {
            const Bits = switch (T) {
                f16 => u16,
                f32 => u32,
                f64 => u64,
                else => @compileError("Unsupported float type: " ++ @typeName(T)),
            };
            try writeInt(buf, alloc, Bits, @bitCast(val));
        },
        .@"enum" => |e| {
            try writeInt(buf, alloc, e.tag_type, @intFromEnum(val));
        },
        .optional => {
            if (val) |inner| {
                try writeInt(buf, alloc, u8, 1);
                try writeValue(buf, alloc, inner);
            } else {
                try writeInt(buf, alloc, u8, 0);
            }
        },
        .array => {
            for (val) |elem| try writeValue(buf, alloc, elem);
        },
        .pointer => |p| {
            if (p.size == .slice) {
                try writeInt(buf, alloc, u64, val.len);
                if (val.len > 0) {
                    const elem_info = @typeInfo(p.child);
                    if (elem_info == .float or elem_info == .int or elem_info == .bool) {
                        if (p.child != usize and p.child != isize) {
                            try buf.appendSlice(alloc, std.mem.sliceAsBytes(val));
                            return;
                        }
                    }
                    for (val) |elem| try writeValue(buf, alloc, elem);
                }
            }
        },
        .@"struct" => |info| {
            // Handle std.ArrayList(E) cleanly so deserialized capacity always matches allocated slice length!
            if (comptime @hasField(T, "items") and @hasField(T, "capacity") and @hasDecl(T, "allocatedSlice")) {
                try writeValue(buf, alloc, val.items);
                return;
            }
            inline for (info.field_names, info.field_attrs) |fname, fattr| {
                if (!fattr.@"comptime") {
                    try writeValue(buf, alloc, @field(val, fname));
                }
            }
        },
        else => @compileError("Unsupported field type in zoro.ml.saveModel: " ++ @typeName(T)),
    }
}

fn readValue(comptime T: type, ctx: *Context, bytes: []const u8, cursor: *usize) !T {
    if (T == *Context) return ctx;
    if (T == std.mem.Allocator) return ctx.allocator;

    if (T == Mat) {
        const rank: usize = @intCast(try readInt(u64, bytes, cursor));
        var shape: [6]usize = undefined;
        var strides: [6]usize = undefined;
        for (&shape) |*s| s.* = @intCast(try readInt(u64, bytes, cursor));
        for (&strides) |*s| s.* = @intCast(try readInt(u64, bytes, cursor));
        const len: usize = @intCast(try readInt(u64, bytes, cursor));
        if (len == 0) return Mat.empty;

        const byte_len = len * @sizeOf(f32);
        if (cursor.* + byte_len > bytes.len) return error.TruncatedModelFile;
        const data = try ctx.allocator.alloc(f32, len);
        @memcpy(std.mem.sliceAsBytes(data), bytes[cursor.* .. cursor.* + byte_len]);
        cursor.* += byte_len;
        return .{ .rank = rank, .shape = shape, .strides = strides, .data = data };
    }

    switch (@typeInfo(T)) {
        .bool => return (try readInt(u8, bytes, cursor)) != 0,
        .int => {
            if (T == usize) return @intCast(try readInt(u64, bytes, cursor));
            if (T == isize) return @intCast(try readInt(i64, bytes, cursor));
            return readInt(T, bytes, cursor);
        },
        .float => {
            const Bits = switch (T) {
                f16 => u16,
                f32 => u32,
                f64 => u64,
                else => @compileError("Unsupported float type: " ++ @typeName(T)),
            };
            return @bitCast(try readInt(Bits, bytes, cursor));
        },
        .@"enum" => |e| return @enumFromInt(try readInt(e.tag_type, bytes, cursor)),
        .optional => |o| {
            const present = try readInt(u8, bytes, cursor);
            if (present == 0) return null;
            return try readValue(o.child, ctx, bytes, cursor);
        },
        .array => |a| {
            var arr: T = undefined;
            for (&arr) |*elem| elem.* = try readValue(a.child, ctx, bytes, cursor);
            return arr;
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const len: usize = @intCast(try readInt(u64, bytes, cursor));
                if (len == 0) return &.{};
                const slice = try ctx.allocator.alloc(p.child, len);
                errdefer ctx.allocator.free(slice);
                const elem_info = @typeInfo(p.child);
                if (elem_info == .float or elem_info == .int or elem_info == .bool) {
                    if (p.child != usize and p.child != isize) {
                        const byte_len = len * @sizeOf(p.child);
                        if (cursor.* + byte_len > bytes.len) return error.TruncatedModelFile;
                        @memcpy(std.mem.sliceAsBytes(slice), bytes[cursor.* .. cursor.* + byte_len]);
                        cursor.* += byte_len;
                        return slice;
                    }
                }
                for (slice) |*elem| elem.* = try readValue(p.child, ctx, bytes, cursor);
                return slice;
            }
            @compileError("Unsupported pointer type in zoro.ml.loadModel: " ++ @typeName(T));
        },
        .@"struct" => |info| {
            if (comptime @hasField(T, "items") and @hasField(T, "capacity") and @hasDecl(T, "fromOwnedSlice")) {
                const ItemsT = @FieldType(T, "items");
                const items = try readValue(ItemsT, ctx, bytes, cursor);
                return T.fromOwnedSlice(items);
            }
            var out: T = undefined;
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime") {
                    @field(out, fname) = try readValue(FType, ctx, bytes, cursor);
                }
            }
            return out;
        },
        else => @compileError("Unsupported field type in zoro.ml.loadModel: " ++ @typeName(T)),
    }
}

test "encodeModel/decodeModel round-trips LinearRegression, Pipeline, and RandomForest seamlessly" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 6 });
    defer ctx.destroy();
    const LinearRegression = @import("linear.zig").LinearRegression;
    const LogisticRegression = @import("linear.zig").LogisticRegression;
    const Pipeline = @import("pipeline.zig").Pipeline;
    const RandomForestClassifier = @import("ensemble.zig").RandomForestClassifier;

    // 1) LinearRegression
    {
        var x_data = [_]f32{ 1, 0, 0, 1, 2, 3, 4, 1, -1, 2 };
        const y = [_]f32{ 8, 3, 5, 15, -2 };
        const x = ctx.tensor(&.{ 5, 2 }, &x_data);

        var lr = LinearRegression.init(ctx, .{});
        defer lr.deinit();
        try lr.fit(x, &y);

        const blob = try encodeModel(ctx, &lr);
        defer ctx.free(blob);

        var restored = LinearRegression.init(ctx, .{});
        defer restored.deinit();
        try decodeModel(ctx, blob, &restored);

        try std.testing.expectApproxEqAbs(try lr.score(x, &y), try restored.score(x, &y), 1e-6);
    }

    // 2) Pipeline(LogisticRegression) with StandardScaler + PCA + estimator
    {
        var data = [_]f32{ -10, -10, 0.1, -9, -9.5, -0.1, 10, 10, -0.1, 9, 9.5, 0.1 };
        const y = [_]u32{ 0, 0, 1, 1 };
        const x = ctx.tensor(&.{ 4, 3 }, &data);

        var pipe = Pipeline(LogisticRegression).init(ctx, .{
            .pca_components = 2,
            .estimator = .{ .lr = 0.2, .epochs = 80 },
        });
        defer pipe.deinit();
        try pipe.fit(x, &y);

        const blob = try encodeModel(ctx, &pipe);
        defer ctx.free(blob);

        var restored = Pipeline(LogisticRegression).init(ctx, .{});
        defer restored.deinit();
        try decodeModel(ctx, blob, &restored);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), try restored.score(x, &y), 1e-6);
    }

    // 3) RandomForestClassifier (nested slice of DecisionTreeClassifier each holding *Context + nodes slice!)
    {
        var data = [_]f32{ 0, 0, 0.2, 0.1, 5, 5, 5.2, 4.9 };
        const y = [_]u32{ 0, 0, 1, 1 };
        const x = ctx.tensor(&.{ 4, 2 }, &data);

        var rf = RandomForestClassifier.init(ctx, .{ .n_estimators = 5, .max_depth = 3 });
        defer rf.deinit();
        try rf.fit(x, &y);

        const blob = try encodeModel(ctx, &rf);
        defer ctx.free(blob);

        var restored = RandomForestClassifier.init(ctx, .{});
        defer restored.deinit();
        try decodeModel(ctx, blob, &restored);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), try restored.score(x, &y), 1e-6);
    }
}
