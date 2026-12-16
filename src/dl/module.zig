//! Comptime Module Reflection for `zoro.nn`.
//! Define any plain Zig struct containing layers, nested blocks, or arrays of layers, and
//! `zoro` automatically discovers every `Param`, cleans up all memory, toggles train/eval mode,
//! counts parameters, and saves/loads HuggingFace `.safetensors` with hierarchical tensor names!

const std = @import("std");
const ag = @import("autograd.zig");
const safetensors = @import("safetensors.zig");
const Context = @import("../context.zig").Context;

fn isIgnoredType(comptime T: type) bool {
    return T == std.mem.Allocator or T == Context;
}

/// Recursively collects pointers to every `ag.Param` inside any Zig model struct or array.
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
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    const ft = @typeInfo(FType);
                    if (ft == .@"struct" or ft == .array or ft == .pointer) {
                        try walkFieldParams(allocator, list, &@field(ptr, fname));
                    }
                }
            }
        },
        .array => for (ptr) |*elem| try walkParams(allocator, list, elem),
        else => {},
    }
}

fn walkFieldParams(allocator: std.mem.Allocator, list: *std.ArrayList(*ag.Param), field_ptr: anytype) !void {
    const ChildT = std.meta.Child(@TypeOf(field_ptr));
    if (comptime isIgnoredType(ChildT)) return;
    if (ChildT == ag.Param) {
        try list.append(allocator, field_ptr);
        return;
    }
    switch (@typeInfo(ChildT)) {
        .@"struct" => try walkParams(allocator, list, field_ptr),
        .array => for (field_ptr) |*elem| try walkFieldParams(allocator, list, elem),
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and !comptime isIgnoredType(pinfo.child)) {
                const elem_info = @typeInfo(pinfo.child);
                if (pinfo.child == ag.Param or elem_info == .@"struct" or elem_info == .array) {
                    for (field_ptr.*) |*elem| try walkFieldParams(allocator, list, elem);
                }
            }
        },
        else => {},
    }
}

/// Counts total trainable scalar parameters inside any model struct.
pub fn paramCount(model_ptr: anytype) usize {
    const ChildT = std.meta.Child(@TypeOf(model_ptr));
    if (comptime isIgnoredType(ChildT)) return 0;
    if (ChildT == ag.Param) return model_ptr.data.numel();

    var total: usize = 0;
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    const ft = @typeInfo(FType);
                    if (ft == .@"struct" or ft == .array or ft == .pointer) {
                        total += countField(&@field(model_ptr, fname));
                    }
                }
            }
        },
        .array => for (model_ptr) |*elem| {
            total += paramCount(elem);
        },
        else => {},
    }
    return total;
}

fn countField(field_ptr: anytype) usize {
    const ChildT = std.meta.Child(@TypeOf(field_ptr));
    if (comptime isIgnoredType(ChildT)) return 0;
    if (ChildT == ag.Param) return field_ptr.data.numel();
    switch (@typeInfo(ChildT)) {
        .@"struct" => return paramCount(field_ptr),
        .array => {
            var s: usize = 0;
            for (field_ptr) |*elem| s += countField(elem);
            return s;
        },
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and !comptime isIgnoredType(pinfo.child)) {
                const ei = @typeInfo(pinfo.child);
                if (pinfo.child == ag.Param or ei == .@"struct" or ei == .array) {
                    var s: usize = 0;
                    for (field_ptr.*) |*elem| s += countField(elem);
                    return s;
                }
            }
            return 0;
        },
        else => return 0,
    }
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
                    if (ft == .@"struct" or ft == .array) {
                        deinitModel(&@field(model_ptr, fname));
                    }
                }
            }
        },
        .array => for (model_ptr) |*elem| deinitModel(elem),
        else => {},
    }
}

/// Recursively toggles `.training` on all layers (`BatchNorm2d`, `Dropout`, etc.) inside any model struct.
pub fn setTraining(model_ptr: anytype, is_training: bool) void {
    const ChildT = std.meta.Child(@TypeOf(model_ptr));
    if (comptime isIgnoredType(ChildT)) return;
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    if (comptime std.mem.eql(u8, fname, "training") and FType == bool) {
                        @field(model_ptr, "training") = is_training;
                    } else {
                        const ft = @typeInfo(FType);
                        if (ft == .@"struct" or ft == .array) {
                            setTraining(&@field(model_ptr, fname), is_training);
                        }
                    }
                }
            }
        },
        .array => for (model_ptr) |*elem| setTraining(elem, is_training),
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
                if (!fattr.@"comptime" and !comptime isIgnoredType(FType)) {
                    const ft = @typeInfo(FType);
                    if (ft == .@"struct" or ft == .array) {
                        const next_name = if (prefix.len == 0)
                            fname
                        else
                            try std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, fname });
                        try walkNamed(arena, list, next_name, &@field(ptr, fname));
                    }
                }
            }
        },
        .array => {
            for (ptr, 0..) |*elem, idx| {
                const next_name = try std.fmt.allocPrint(arena, "{s}.{d}", .{ prefix, idx });
                try walkNamed(arena, list, next_name, elem);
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

test "reflection walks slices of layers for params and counts" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();
    const nn = @import("nn.zig");

    const Model = struct {
        layers: []nn.Linear,
        head: nn.Linear,
    };

    const layers = try ctx.allocator.alloc(nn.Linear, 2);
    layers[0] = try nn.Linear.init(ctx, 2, 4, .{});
    layers[1] = try nn.Linear.init(ctx, 4, 3, .{});
    var model = Model{
        .layers = layers,
        .head = try nn.Linear.init(ctx, 3, 1, .{}),
    };
    defer {
        for (layers) |*l| l.deinit();
        ctx.allocator.free(layers);
        model.head.deinit();
    }

    // 2*(2*4+4) is not the formula: (2*4+4) + (4*3+3) + (3*1+1) = 12 + 15 + 4
    try std.testing.expectEqual(@as(usize, 31), paramCount(&model));

    const params = try collectParams(ctx, &model);
    defer ctx.free(params);
    try std.testing.expectEqual(@as(usize, 6), params.len);
    try std.testing.expectEqual(@as(usize, 8), params[0].data.numel());
    try std.testing.expectEqual(@as(usize, 1), params[5].data.numel());
}

test "setTraining toggles nested Dropout and BatchNorm2d state" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();
    const nn = @import("nn.zig");

    const Inner = struct {
        drop: nn.Dropout,
        bn: nn.BatchNorm2d,
    };
    const Model = struct {
        inner: Inner,
        blocks: [2]nn.Dropout,
    };

    var model = Model{
        .inner = .{
            .drop = nn.Dropout.init(0.2),
            .bn = try nn.BatchNorm2d.init(ctx, 3, .{}),
        },
        .blocks = .{ nn.Dropout.init(0.1), nn.Dropout.init(0.3) },
    };
    defer model.inner.bn.deinit();

    eval(&model);
    try std.testing.expect(!model.inner.drop.training);
    try std.testing.expect(!model.inner.bn.training);
    for (model.blocks) |d| try std.testing.expect(!d.training);

    train(&model);
    try std.testing.expect(model.inner.drop.training);
    try std.testing.expect(model.inner.bn.training);
    for (model.blocks) |d| try std.testing.expect(d.training);
}

test "deinitModel calls a layer's own deinit and frees arrays" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();
    const nn = @import("nn.zig");

    const Model = struct {
        a: nn.Linear,
        b: [2]nn.Linear,
    };
    var model = Model{
        .a = try nn.Linear.init(ctx, 3, 4, .{}),
        .b = .{
            try nn.Linear.init(ctx, 4, 2, .{}),
            try nn.Linear.init(ctx, 2, 1, .{}),
        },
    };
    // No manual frees: the testing allocator will report leaks if deinitModel misses any.
    deinitModel(&model);
}

test "safetensors save/load through a model struct on disk" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 2 });
    defer ctx.destroy();
    const nn = @import("nn.zig");

    const Tiny = struct { fc: nn.Linear, norm: nn.RMSNorm };
    var model = Tiny{
        .fc = try nn.Linear.init(ctx, 3, 2, .{}),
        .norm = try nn.RMSNorm.init(ctx, 2, .{}),
    };
    defer deinitModel(&model);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(ctx.allocator, ".zig-cache/tmp/{s}/model.safetensors", .{tmp.sub_path});
    defer ctx.allocator.free(path);

    const before = try ctx.allocator.dupe(f32, model.fc.w.data.data);
    defer ctx.allocator.free(before);

    try saveSafetensors(std.testing.io, ctx, path, &model);
    model.fc.w.data.fill(0);
    model.norm.gamma.data.fill(0);
    try loadSafetensors(std.testing.io, ctx, path, &model);

    try std.testing.expectEqualSlices(f32, before, model.fc.w.data.data);
    for (model.norm.gamma.data.data) |g| try std.testing.expectEqual(@as(f32, 1.0), g);
}
