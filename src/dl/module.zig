//! Comptime Module Reflection for `zoro.nn`.
//! Define any plain Zig struct (or dynamic `Sequential` container) containing layers, nested blocks,
//! optionals, tagged unions, or arrays/slices of layers, and `zoro` automatically discovers every `Param`,
//! cleans up all memory, toggles train/eval mode, counts parameters, and saves/loads HuggingFace `.safetensors`!

const std = @import("std");
const ag = @import("autograd.zig");
const safetensors = @import("safetensors.zig");
const Context = @import("../context.zig").Context;

fn isIgnoredType(comptime T: type) bool {
    return T == std.mem.Allocator or T == Context;
}

fn isWalkableType(comptime T: type) bool {
    if (isIgnoredType(T)) return false;
    return switch (@typeInfo(T)) {
        .@"struct", .array, .optional => true,
        .@"union" => |u| u.tag_type != null,
        .pointer => |p| p.size == .slice and !p.attrs.@"const" and isWalkableType(p.child),
        else => false,
    };
}

/// Recursively collects pointers to every `ag.Param` inside any Zig model struct, array, or `Sequential`.
pub fn collectParams(ctx: *Context, model_ptr: anytype) ![]*ag.Param {
    return collectParamsAlloc(ctx.allocator, model_ptr);
}

pub fn collectParamsAlloc(allocator: std.mem.Allocator, model_ptr: anytype) ![]*ag.Param {
    var list: std.ArrayList(*ag.Param) = .empty;
    errdefer list.deinit(allocator);
    try walkParams(allocator, &list, model_ptr);
    return list.toOwnedSlice(allocator);
}

fn walkParams(allocator: std.mem.Allocator, list: *std.ArrayList(*ag.Param), ptr: anytype) !void {
    const ChildT = std.meta.Child(@TypeOf(ptr));
    if (comptime isIgnoredType(ChildT)) return;
    if (ChildT == ag.Param) {
        try list.append(allocator, ptr);
        return;
    }

    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and comptime isWalkableType(FType)) {
                    try walkParams(allocator, list, &@field(ptr, fname));
                }
            }
        },
        .array => for (ptr) |*elem| try walkParams(allocator, list, elem),
        .optional => {
            if (ptr.*) |*inner| try walkParams(allocator, list, inner);
        },
        .@"union" => |u| {
            if (u.tag_type != null) {
                switch (ptr.*) {
                    inline else => |*payload| {
                        const PT = @TypeOf(payload.*);
                        if (comptime isWalkableType(PT)) {
                            try walkParams(allocator, list, payload);
                        }
                    },
                }
            }
        },
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and comptime isWalkableType(pinfo.child)) {
                for (ptr.*) |*elem| try walkParams(allocator, list, elem);
            }
        },
        else => {},
    }
}

/// Counts total trainable scalar parameters inside any model struct or `Sequential`.
pub fn paramCount(model_ptr: anytype) usize {
    const ChildT = std.meta.Child(@TypeOf(model_ptr));
    if (comptime isIgnoredType(ChildT)) return 0;
    if (ChildT == ag.Param) return model_ptr.data.numel();

    var total: usize = 0;
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and comptime isWalkableType(FType)) {
                    total += paramCount(&@field(model_ptr, fname));
                }
            }
        },
        .array => for (model_ptr) |*elem| {
            total += paramCount(elem);
        },
        .optional => {
            if (model_ptr.*) |*inner| total += paramCount(inner);
        },
        .@"union" => |u| {
            if (u.tag_type != null) {
                switch (model_ptr.*) {
                    inline else => |*payload| {
                        const PT = @TypeOf(payload.*);
                        if (comptime isWalkableType(PT)) {
                            total += paramCount(payload);
                        }
                    },
                }
            }
        },
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and comptime isWalkableType(pinfo.child)) {
                for (model_ptr.*) |*elem| total += paramCount(elem);
            }
        },
        else => {},
    }
    return total;
}

/// Recursively calls `.deinit()` on every layer/param inside any plain model struct or array.
pub fn deinitModel(model_ptr: anytype) void {
    const ChildT = std.meta.Child(@TypeOf(model_ptr));
    if (comptime isIgnoredType(ChildT)) return;
    if (ChildT == ag.Param) {
        model_ptr.deinit();
        return;
    }
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            if (@hasDecl(ChildT, "deinit")) {
                model_ptr.deinit();
                return;
            }
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    const ft = @typeInfo(FType);
                    if (ft == .@"struct" or ft == .array or ft == .optional) {
                        deinitModel(&@field(model_ptr, fname));
                    }
                }
            }
        },
        .array => for (model_ptr) |*elem| deinitModel(elem),
        .optional => {
            if (model_ptr.*) |*inner| deinitModel(inner);
        },
        else => {},
    }
}

/// Recursively toggles `.training` on all layers (`BatchNorm2d`, `Dropout`, etc.) inside any model struct or `Sequential`.
pub fn setTraining(model_ptr: anytype, is_training: bool) void {
    const ChildT = std.meta.Child(@TypeOf(model_ptr));
    if (comptime isIgnoredType(ChildT)) return;
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    if (comptime std.mem.eql(u8, fname, "training") and FType == bool) {
                        @field(model_ptr, "training") = is_training;
                    } else if (comptime isWalkableType(FType)) {
                        setTraining(&@field(model_ptr, fname), is_training);
                    }
                }
            }
        },
        .array => for (model_ptr) |*elem| setTraining(elem, is_training),
        .optional => {
            if (model_ptr.*) |*inner| setTraining(inner, is_training);
        },
        .@"union" => |u| {
            if (u.tag_type != null) {
                switch (model_ptr.*) {
                    inline else => |*payload| {
                        const PT = @TypeOf(payload.*);
                        if (comptime isWalkableType(PT)) {
                            setTraining(payload, is_training);
                        }
                    },
                }
            }
        },
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and comptime isWalkableType(pinfo.child)) {
                for (model_ptr.*) |*elem| setTraining(elem, is_training);
            }
        },
        else => {},
    }
}

/// Sets all stateful layers (`BatchNorm2d`, `Dropout`) inside `model_ptr` to training mode.
pub fn train(model_ptr: anytype) void {
    setTraining(model_ptr, true);
}

/// Sets all stateful layers (`BatchNorm2d`, `Dropout`) inside `model_ptr` to evaluation mode.
pub fn eval(model_ptr: anytype) void {
    setTraining(model_ptr, false);
}

/// Saves ANY model struct directly to a HuggingFace `.safetensors` file using comptime-derived
/// hierarchical parameter names (e.g. `"blocks.0.attn.q_proj.w"`).
pub fn saveSafetensors(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const allocator = ctx.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var list: std.ArrayList(safetensors.NamedTensor) = .empty;
    try walkNamed(arena.allocator(), &list, "", model_ptr);
    try safetensors.saveFile(io, allocator, path, list.items);
}

/// Loads weights from a HuggingFace `.safetensors` file directly into ANY matching Zig model struct.
pub fn loadSafetensors(io: std.Io, ctx: *Context, path: []const u8, model_ptr: anytype) !void {
    const allocator = ctx.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var list: std.ArrayList(safetensors.NamedTensor) = .empty;
    try walkNamed(arena.allocator(), &list, "", model_ptr);
    try safetensors.loadFileInto(io, allocator, path, list.items);
}

fn walkNamed(arena: std.mem.Allocator, list: *std.ArrayList(safetensors.NamedTensor), prefix: []const u8, ptr: anytype) !void {
    const ChildT = std.meta.Child(@TypeOf(ptr));
    if (comptime isIgnoredType(ChildT)) return;
    if (ChildT == ag.Param) {
        try list.append(arena, .{ .name = prefix, .tensor = ptr.data });
        return;
    }
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and comptime isWalkableType(FType)) {
                    const next_name = if (prefix.len == 0)
                        fname
                    else
                        try std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, fname });
                    try walkNamed(arena, list, next_name, &@field(ptr, fname));
                }
            }
        },
        .array => {
            for (ptr, 0..) |*elem, idx| {
                const next_name = try std.fmt.allocPrint(arena, "{s}.{d}", .{ prefix, idx });
                try walkNamed(arena, list, next_name, elem);
            }
        },
        .optional => {
            if (ptr.*) |*inner| try walkNamed(arena, list, prefix, inner);
        },
        .@"union" => |u| {
            if (u.tag_type != null) {
                switch (ptr.*) {
                    inline else => |*payload| {
                        const PT = @TypeOf(payload.*);
                        if (comptime isWalkableType(PT)) {
                            try walkNamed(arena, list, prefix, payload);
                        }
                    },
                }
            }
        },
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and comptime isWalkableType(pinfo.child)) {
                for (ptr.*, 0..) |*elem, idx| {
                    const next_name = if (prefix.len == 0)
                        try std.fmt.allocPrint(arena, "{d}", .{idx})
                    else
                        try std.fmt.allocPrint(arena, "{s}.{d}", .{ prefix, idx });
                    try walkNamed(arena, list, next_name, elem);
                }
            }
        },
        else => {},
    }
}

test "comptime collectParams, paramCount, deinitModel, and safetensors reflection" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();
    const nn = @import("nn.zig");

    const TinyNet = struct {
        layers: [2]nn.Linear,
        norm: nn.RMSNorm,
    };

    var net = TinyNet{
        .layers = .{
            try nn.Linear.init(ctx, 4, 8, .{ .init = .he_uniform }),
            try nn.Linear.init(ctx, 8, 2, .{ .init = .xavier_uniform }),
        },
        .norm = try nn.RMSNorm.init(ctx, 8, .{}),
    };
    defer deinitModel(&net);

    const params = try collectParams(ctx, &net);
    defer ctx.free(params);
    try std.testing.expectEqual(@as(usize, 5), params.len);
    // 4*8 + 8 + 8*2 + 2 + 8 = 66
    try std.testing.expectEqual(@as(usize, 66), paramCount(&net));

    var arena = std.heap.ArenaAllocator.init(ctx.allocator);
    defer arena.deinit();
    var named: std.ArrayList(safetensors.NamedTensor) = .empty;
    try walkNamed(arena.allocator(), &named, "", &net);
    try std.testing.expectEqualStrings("layers.0.w", named.items[0].name);
    try std.testing.expectEqualStrings("norm.gamma", named.items[4].name);

    const blob = try safetensors.encode(ctx.allocator, named.items);
    defer ctx.free(blob);
    net.layers[0].w.data.fill(0);
    try safetensors.decodeInto(ctx.allocator, blob, named.items);
    try std.testing.expect(net.layers[0].w.data.data[0] != 0.0);
}
