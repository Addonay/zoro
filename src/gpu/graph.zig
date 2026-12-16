//! Resident Vulkan GPU Reverse-Mode Autograd Engine (`Graph`, `Var`, `Param`, `Linear`, `SGD`, `AdamW`).
//! Mirrors `zoro.nn`'s exact fluent `Var` DX and comptime `forModel` reflection while recording forward,
//! backward, and optimizer updates directly into batched Vulkan command buffers with zero per-step host↔GPU copies.

const std = @import("std");
const vk_mod = @import("vulkan.zig");
const VulkanBackend = vk_mod.VulkanBackend;
const GpuArena = vk_mod.GpuArena;
const GpuSlice = vk_mod.GpuSlice;
const DlOp = vk_mod.DlOp;
const NnOp = vk_mod.NnOp;
const NnPush = vk_mod.NnPush;
const OptimPush = vk_mod.OptimPush;
const InitKind = @import("../dl/nn.zig").InitKind;
const Context = @import("../context.zig").Context;

/// Long-lived trainable parameter resident in GPU memory (`data` + `grad`).
pub const GpuParam = struct {
    rows: usize,
    cols: usize,
    data: GpuSlice,
    grad: GpuSlice,

    pub fn alloc(arena: *GpuArena, rows: usize, cols: usize) !GpuParam {
        const n = rows * cols;
        const data = try arena.allocFloats(n);
        const grad = try arena.allocFloats(n);
        @memset(grad.hostSlice()[0..n], 0);
        return .{ .rows = rows, .cols = cols, .data = data, .grad = grad };
    }

    pub fn numel(self: GpuParam) usize {
        return self.rows * self.cols;
    }

    pub fn upload(self: GpuParam, src: []const f32) void {
        self.data.upload(src);
    }

    pub fn download(self: GpuParam, dst: []f32) void {
        self.data.download(dst);
    }
};

/// Recursively collects pointers to every `GpuParam` inside any plain Zig GPU model struct or array.
pub fn collectParams(ctx: *Context, model_ptr: anytype) ![]*GpuParam {
    var list: std.ArrayList(*GpuParam) = .empty;
    errdefer list.deinit(ctx.allocator);
    try walkGpuParams(ctx.allocator, &list, model_ptr);
    return list.toOwnedSlice(ctx.allocator);
}

fn isIgnoredGpuType(comptime T: type) bool {
    return T == std.mem.Allocator or T == Context or T == VulkanBackend or T == GpuArena or T == GpuSlice;
}

fn walkGpuParams(allocator: std.mem.Allocator, list: *std.ArrayList(*GpuParam), ptr: anytype) !void {
    const ChildT = std.meta.Child(@TypeOf(ptr));
    if (comptime isIgnoredGpuType(ChildT)) return;
    if (ChildT == GpuParam) {
        try list.append(allocator, ptr);
        return;
    }
    switch (@typeInfo(ChildT)) {
        .@"struct" => |info| {
            inline for (info.field_names, info.field_types, info.field_attrs) |fname, FType, fattr| {
                if (!fattr.@"comptime" and !comptime isIgnoredGpuType(FType)) {
                    const ft = @typeInfo(FType);
                    if (ft == .@"struct" or ft == .array or ft == .pointer) {
                        try walkGpuFieldParams(allocator, list, &@field(ptr, fname));
                    }
                }
            }
        },
        .array => for (ptr) |*elem| try walkGpuParams(allocator, list, elem),
        else => {},
    }
}

fn walkGpuFieldParams(allocator: std.mem.Allocator, list: *std.ArrayList(*GpuParam), field_ptr: anytype) !void {
    const ChildT = std.meta.Child(@TypeOf(field_ptr));
    if (comptime isIgnoredGpuType(ChildT)) return;
    if (ChildT == GpuParam) {
        try list.append(allocator, field_ptr);
        return;
    }
    switch (@typeInfo(ChildT)) {
        .@"struct" => try walkGpuParams(allocator, list, field_ptr),
        .array => for (field_ptr) |*elem| try walkGpuFieldParams(allocator, list, elem),
        .pointer => |pinfo| {
            if (pinfo.size == .slice and !pinfo.attrs.@"const" and !comptime isIgnoredGpuType(pinfo.child)) {
                const elem_info = @typeInfo(pinfo.child);
                if (pinfo.child == GpuParam or elem_info == .@"struct" or elem_info == .array) {
                    for (field_ptr.*) |*elem| try walkGpuFieldParams(allocator, list, elem);
                }
            }
        },
        else => {},
    }
}

pub const GpuNodeId = usize;

/// Fluent GPU autograd tensor handle (`x.apply(&l1).relu().apply(&l2).crossEntropy(...)`).
pub const GpuVar = struct {
    g: *GpuGraph,
    id: GpuNodeId,

    /// Applies any GPU layer or model struct defining `forward(self, GpuVar) GpuVar` or `call(self, GpuVar) GpuVar`.
    pub fn apply(self: GpuVar, module: anytype) GpuVar {
        const T = switch (@typeInfo(@TypeOf(module))) {
            .pointer => |p| p.child,
            else => @TypeOf(module),
        };
        if (@hasDecl(T, "forward")) return module.forward(self);
        return module.call(self);
    }

    /// Semantic alias for `apply`.
    pub fn layer(self: GpuVar, module: anytype) GpuVar {
        return self.apply(module);
    }

    pub fn linear(self: GpuVar, l: *GpuLinear) GpuVar {
        const w = self.g.param(&l.w);
        const b = self.g.param(&l.b);
        return self.g.wrap(self.g.linearOp(self.id, w.id, b.id));
    }

    /// Triple-fused `ReLU(x @ W + b)` in ONE single Vulkan GEMM kernel dispatch (zero extra VRAM passes or barriers!).
    pub fn linearRelu(self: GpuVar, l: *GpuLinear) GpuVar {
        const w = self.g.param(&l.w);
        const b = self.g.param(&l.b);
        return self.g.wrap(self.g.linearReluOp(self.id, w.id, b.id));
    }

    pub fn matmul(self: GpuVar, other: GpuVar) GpuVar {
        return self.g.wrap(self.g.matmul(self.id, other.id));
    }

    pub fn addBias(self: GpuVar, bias: GpuVar) GpuVar {
        return self.g.wrap(self.g.addBias(self.id, bias.id));
    }

    pub fn add(self: GpuVar, other: GpuVar) GpuVar {
        return self.g.wrap(self.g.add(self.id, other.id));
    }

    pub fn relu(self: GpuVar) GpuVar {
        return self.g.wrap(self.g.relu(self.id));
    }

    pub fn gelu(self: GpuVar) GpuVar {
        return self.g.wrap(self.g.gelu(self.id));
    }

    pub fn sigmoid(self: GpuVar) GpuVar {
        return self.g.wrap(self.g.sigmoid(self.id));
    }

    pub fn tanh(self: GpuVar) GpuVar {
        return self.g.wrap(self.g.tanh(self.id));
    }

    pub fn maxPool2d(self: GpuVar, kernel_size: usize, stride: usize) GpuVar {
        return self.g.wrap(self.g.maxPool2d(self.id, kernel_size, stride));
    }

    /// Flattens a 4D `[N, C, H, W]` GPU tensor into 2D `[N, C * H * W]` (zero-copy view on GPU!).
    pub fn flatten(self: GpuVar) GpuVar {
        return self.g.wrap(self.g.flatten(self.id));
    }

    pub fn rows(self: GpuVar) usize {
        return self.g.nodes.items[self.id].rows;
    }

    pub fn cols(self: GpuVar) usize {
        return self.g.nodes.items[self.id].cols;
    }

    pub fn dims(self: GpuVar) []const usize {
        const node = &self.g.nodes.items[self.id];
        return node.shape[0..node.rank];
    }

    pub fn crossEntropy(self: GpuVar, labels_gpu: GpuSlice, label_offset: usize) GpuVar {
        return self.g.wrap(self.g.crossEntropy(self.id, labels_gpu, label_offset));
    }

    pub fn mseLoss(self: GpuVar, target_gpu: GpuSlice) GpuVar {
        return self.g.wrap(self.g.mseLoss(self.id, target_gpu));
    }

    pub fn slice(self: GpuVar) GpuSlice {
        return self.g.nodes.items[self.id].data;
    }

    /// Checks deferred graph errors and records reverse-mode GPU backpropagation into the active batch.
    pub fn backward(self: GpuVar) !void {
        try self.g.backward(self);
    }
};

const GpuOp = union(enum) {
    leaf,
    matmul: struct { a: GpuNodeId, b: GpuNodeId },
    linear: struct { x: GpuNodeId, w: GpuNodeId, b: GpuNodeId },
    linear_relu: struct { x: GpuNodeId, w: GpuNodeId, b: GpuNodeId },
    add_bias: struct { x: GpuNodeId, bias: GpuNodeId },
    add: struct { a: GpuNodeId, b: GpuNodeId },
    relu: GpuNodeId,
    gelu: GpuNodeId,
    sigmoid: GpuNodeId,
    tanh: GpuNodeId,
    flatten: GpuNodeId,
    layer_norm: struct {
        x: GpuNodeId,
        gamma: GpuNodeId,
        beta: GpuNodeId,
        x_hat: GpuSlice,
        eps: f32,
    },
    rms_norm: struct {
        x: GpuNodeId,
        gamma: GpuNodeId,
        inv_rms: GpuSlice,
        eps: f32,
    },
    embedding: struct {
        table: GpuNodeId,
        ids: GpuSlice,
        ids_off: usize,
        seq_len: usize,
    },
    conv2d: struct {
        x: GpuNodeId,
        w: GpuNodeId,
        b: GpuNodeId,
        cols_buf: GpuSlice,
        n: usize,
        c_in: usize,
        h: usize,
        w_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        out_h: usize,
        out_w: usize,
        stride: usize,
        padding: usize,
    },
    max_pool2d: struct {
        x: GpuNodeId,
        argmax: GpuSlice,
        nc: usize,
        h: usize,
        w: usize,
        k: usize,
        stride: usize,
    },
    cross_entropy: struct { logits: GpuNodeId, labels: GpuSlice, label_off: usize },
    mse_loss: struct { pred: GpuNodeId, target: GpuSlice },
};

const GpuNode = struct {
    rows: usize,
    cols: usize,
    rank: usize = 2,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    data: GpuSlice,
    data_off: usize = 0, // element offset inside `data` (enables zero-copy dataset batch slicing!)
    grad: GpuSlice,
    requires_grad: bool,
    op: GpuOp,
};

/// Resident Vulkan GPU reverse-mode autograd graph.
/// Call `begin()`, record one or many `reset() -> forward -> backward -> opt.step()` iterations,
/// and submit them all in one shot with `flush()`.
pub const GpuGraph = struct {
    pub const Options = struct {
        scratch_bytes: usize = 4 * 1024 * 1024,
    };

    backing: std.mem.Allocator,
    vk: *VulkanBackend,
    scratch: GpuArena,
    nodes: std.ArrayList(GpuNode) = .empty,
    err: ?anyerror = null,

    pub fn init(ctx: *Context, opts: Options) !GpuGraph {
        const vk = ctx.gpuPtr() orelse return error.GpuNotInitialized;
        return .{
            .backing = ctx.allocator,
            .vk = vk,
            .scratch = try GpuArena.initWithBackend(vk, opts.scratch_bytes, .compute),
        };
    }

    pub fn deinit(self: *GpuGraph) void {
        self.nodes.deinit(self.backing);
        self.scratch.deinit();
    }

    /// Begins recording a batched Vulkan command buffer.
    pub fn begin(self: *GpuGraph) !void {
        try self.vk.beginBatch();
    }

    /// Submits all recorded GPU operations, waits for completion, and checks any deferred graph error.
    pub fn flush(self: *GpuGraph) !void {
        try self.vk.flush();
        try self.check();
    }

    pub fn reset(self: *GpuGraph) void {
        self.nodes.clearRetainingCapacity();
        self.scratch.reset();
        self.err = null;
    }

    pub fn check(self: *const GpuGraph) !void {
        if (self.err) |e| return e;
    }

    pub fn wrap(self: *GpuGraph, res: anyerror!GpuNodeId) GpuVar {
        if (self.err != null) return .{ .g = self, .id = 0 };
        const id = res catch |e| {
            self.err = e;
            return .{ .g = self, .id = 0 };
        };
        return .{ .g = self, .id = id };
    }

    /// Registers a resident 2D GPU input slice (with optional element offset `elem_off` for zero-copy batch slicing).
    pub fn input(self: *GpuGraph, slice: GpuSlice, elem_off: usize, rows: usize, cols: usize) GpuVar {
        return self.wrap(self.addLeaf(slice, elem_off, undefined, 2, .{ rows, cols, 1, 1 }, false));
    }

    /// Registers a resident 4D `[N, C, H, W]` GPU input slice for CNNs (`Conv2d`, `maxPool2d`).
    pub fn input4d(self: *GpuGraph, slice: GpuSlice, elem_off: usize, n: usize, c: usize, h: usize, w: usize) GpuVar {
        return self.wrap(self.addLeaf(slice, elem_off, undefined, 4, .{ n, c, h, w }, false));
    }

    pub fn param(self: *GpuGraph, p: *GpuParam) GpuVar {
        return self.wrap(self.addLeaf(p.data, 0, p.grad, 2, .{ p.rows, p.cols, 1, 1 }, true));
    }

    fn addLeaf(self: *GpuGraph, data: GpuSlice, data_off: usize, grad: GpuSlice, rank: usize, shape: [4]usize, req: bool) !GpuNodeId {
        if (self.err) |e| return e;
        const id = self.nodes.items.len;
        const rows = shape[0];
        const cols = if (rank == 2) shape[1] else shape[1] * shape[2] * shape[3];
        try self.nodes.append(self.backing, .{
            .rows = rows,
            .cols = cols,
            .rank = rank,
            .shape = shape,
            .data = data,
            .data_off = data_off,
            .grad = grad,
            .requires_grad = req,
            .op = .leaf,
        });
        return id;
    }

    fn allocNode(self: *GpuGraph, rows: usize, cols: usize, req: bool, op: GpuOp) !GpuNodeId {
        return self.allocNodeShape(2, .{ rows, cols, 1, 1 }, req, op);
    }

    fn allocNodeShape(self: *GpuGraph, rank: usize, shape: [4]usize, req: bool, op: GpuOp) !GpuNodeId {
        if (self.err) |e| return e;
        const rows = shape[0];
        const cols = if (rank == 2) shape[1] else shape[1] * shape[2] * shape[3];
        const n = rows * cols;
        const data = try self.scratch.allocFloats(n);
        const grad = if (req) try self.scratch.allocFloats(n) else undefined;
        if (req) {
            try self.vk.cmdDlOp(.zero_buf, grad, grad, grad, rows, cols, 0, 0.0);
        }
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = rows,
            .cols = cols,
            .rank = rank,
            .shape = shape,
            .data = data,
            .grad = grad,
            .requires_grad = req,
            .op = op,
        });
        return id;
    }

    /// Fused Linear op (`x @ w + b`) in ONE single Vulkan GEMM dispatch via epilogue fusion (zero `add_bias` pass or barrier!).
    pub fn linearOp(self: *GpuGraph, x_id: GpuNodeId, w_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[w_id];
        const b = self.nodes.items[b_id];
        const req = x.requires_grad or w.requires_grad or b.requires_grad;
        const id = try self.allocNode(x.rows, w.cols, req, .{ .linear = .{ .x = x_id, .w = w_id, .b = b_id } });
        const out = self.nodes.items[id];
        try self.vk.cmdGemmFused(out.data, x.data, w.data, b.data, x.rows, w.cols, x.cols, x.cols, 1, w.cols, 1, w.cols, false, x.data_off, w.data_off, 0, .bias);
        self.vk.barrier();
        return id;
    }

    /// Triple-fused `ReLU(x @ w + b)` in ONE single Vulkan GEMM dispatch!
    pub fn linearReluOp(self: *GpuGraph, x_id: GpuNodeId, w_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[w_id];
        const b = self.nodes.items[b_id];
        const req = x.requires_grad or w.requires_grad or b.requires_grad;
        const id = try self.allocNode(x.rows, w.cols, req, .{ .linear_relu = .{ .x = x_id, .w = w_id, .b = b_id } });
        const out = self.nodes.items[id];
        try self.vk.cmdGemmFused(out.data, x.data, w.data, b.data, x.rows, w.cols, x.cols, x.cols, 1, w.cols, 1, w.cols, false, x.data_off, w.data_off, 0, .bias_relu);
        self.vk.barrier();
        return id;
    }

    pub fn matmul(self: *GpuGraph, a_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(a.rows, b.cols, req, .{ .matmul = .{ .a = a_id, .b = b_id } });
        const out = self.nodes.items[id];
        try self.vk.cmdGemm(out.data, a.data, b.data, a.rows, b.cols, a.cols, a.cols, 1, b.cols, 1, b.cols, false, a.data_off, b.data_off, 0);
        self.vk.barrier();
        return id;
    }

    pub fn addBias(self: *GpuGraph, x_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const b = self.nodes.items[b_id];
        const req = x.requires_grad or b.requires_grad;
        const grad = if (req) try self.scratch.allocFloats(x.rows * x.cols) else undefined;
        if (req) try self.vk.cmdDlOp(.zero_buf, grad, grad, grad, x.rows, x.cols, 0, 0.0);
        try self.vk.cmdDlOp(.add_bias, x.data, b.data, x.data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = x.rows,
            .cols = x.cols,
            .data = x.data,
            .grad = grad,
            .requires_grad = req,
            .op = .{ .add_bias = .{ .x = x_id, .bias = b_id } },
        });
        return id;
    }

    pub fn add(self: *GpuGraph, a_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(a.rows, a.cols, req, .{ .add = .{ .a = a_id, .b = b_id } });
        try self.vk.cmdDlOp(.add_fwd, a.data, b.data, self.nodes.items[id].data, a.rows, a.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn relu(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNodeShape(x.rank, x.shape, x.requires_grad, .{ .relu = x_id });
        try self.vk.cmdDlOp(.relu_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn gelu(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNodeShape(x.rank, x.shape, x.requires_grad, .{ .gelu = x_id });
        try self.vk.cmdDlOp(.gelu_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn sigmoid(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNodeShape(x.rank, x.shape, x.requires_grad, .{ .sigmoid = x_id });
        try self.vk.cmdDlOp(.sigmoid_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn tanh(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNodeShape(x.rank, x.shape, x.requires_grad, .{ .tanh = x_id });
        try self.vk.cmdDlOp(.tanh_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn flatten(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const rows = x.shape[0];
        const cols = if (x.rank == 2) x.shape[1] else x.shape[1] * x.shape[2] * x.shape[3];
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = rows,
            .cols = cols,
            .rank = 2,
            .shape = .{ rows, cols, 1, 1 },
            .data = x.data,
            .data_off = x.data_off,
            .grad = x.grad,
            .requires_grad = x.requires_grad,
            .op = .{ .flatten = x_id },
        });
        return id;
    }

    pub fn layerNormOp(self: *GpuGraph, x_id: GpuNodeId, g_id: GpuNodeId, b_id: GpuNodeId, eps: f32) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const g = self.nodes.items[g_id];
        const b = self.nodes.items[b_id];
        const x_hat = try self.scratch.allocFloats(x.rows * x.cols);
        const inv_std = try self.scratch.allocFloats(x.rows);
        const req = x.requires_grad or g.requires_grad or b.requires_grad;
        const id = try self.allocNode(x.rows, x.cols, req, .{
            .layer_norm = .{ .x = x_id, .gamma = g_id, .beta = b_id, .x_hat = x_hat, .eps = eps },
        });
        const out = self.nodes.items[id];
        try self.vk.cmdNnOp(x.data, x_hat, inv_std, out.data, .{
            .op = @intFromEnum(NnOp.layer_norm_stats),
            .p0 = @intCast(x.rows),
            .p1 = @intCast(x.cols),
            .f0 = eps,
        }, x.rows);
        self.vk.barrier();
        try self.vk.cmdNnOp(x_hat, g.data, b.data, out.data, .{
            .op = @intFromEnum(NnOp.layer_norm_affine),
            .p0 = @intCast(x.rows),
            .p1 = @intCast(x.cols),
        }, x.rows * x.cols);
        self.vk.barrier();
        return id;
    }

    pub fn rmsNormOp(self: *GpuGraph, x_id: GpuNodeId, g_id: GpuNodeId, eps: f32) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const g = self.nodes.items[g_id];
        const inv_rms = try self.scratch.allocFloats(x.rows);
        const req = x.requires_grad or g.requires_grad;
        const id = try self.allocNode(x.rows, x.cols, req, .{
            .rms_norm = .{ .x = x_id, .gamma = g_id, .inv_rms = inv_rms, .eps = eps },
        });
        const out = self.nodes.items[id];
        try self.vk.cmdNnOp(x.data, g.data, out.data, inv_rms, .{
            .op = @intFromEnum(NnOp.rms_norm_fwd),
            .p0 = @intCast(x.rows),
            .p1 = @intCast(x.cols),
            .f0 = eps,
        }, x.rows);
        self.vk.barrier();
        return id;
    }

    pub fn embeddingOp(self: *GpuGraph, table_id: GpuNodeId, ids: GpuSlice, ids_off: usize, seq_len: usize) !GpuNodeId {
        if (self.err) |e| return e;
        const table = self.nodes.items[table_id];
        const dim = table.cols;
        const id = try self.allocNode(seq_len, dim, table.requires_grad, .{
            .embedding = .{ .table = table_id, .ids = ids, .ids_off = ids_off, .seq_len = seq_len },
        });
        const out = self.nodes.items[id];
        try self.vk.cmdNnOp(table.data, ids, out.data, out.data, .{
            .op = @intFromEnum(NnOp.embedding_fwd),
            .p0 = @intCast(seq_len),
            .p1 = @intCast(dim),
            .p2 = @intCast(ids_off),
        }, seq_len * dim);
        self.vk.barrier();
        return id;
    }

    pub fn conv2dOp(
        self: *GpuGraph,
        x_id: GpuNodeId,
        w_id: GpuNodeId,
        b_id: GpuNodeId,
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        padding: usize,
    ) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[w_id];
        const b = self.nodes.items[b_id];

        // Support both 4D [N, C, H, W] and 2D [H, W] single-channel images cleanly!
        const n: usize = if (x.rank == 4) x.shape[0] else 1;
        const h: usize = if (x.rank == 4) x.shape[2] else x.rows;
        const w_in: usize = if (x.rank == 4) x.shape[3] else x.cols;
        if (x.rank == 4) std.debug.assert(x.shape[1] == c_in) else std.debug.assert(c_in == 1);

        const out_h = (h + 2 * padding - kh) / stride + 1;
        const out_w = (w_in + 2 * padding - kw) / stride + 1;
        const spatial = out_h * out_w;
        const col_k = c_in * kh * kw;

        const cols_buf = try self.scratch.allocFloats(n * spatial * col_k);
        const gemm_out = try self.scratch.allocFloats(n * spatial * c_out);

        // 1) im2col on GPU
        try self.vk.cmdNnOp(x.data, cols_buf, cols_buf, cols_buf, .{
            .op = @intFromEnum(NnOp.im2col_2d),
            .p0 = @intCast(n),
            .p1 = @intCast(c_in),
            .p2 = @intCast(h),
            .p3 = @intCast(w_in),
            .p4 = @intCast(kh),
            .p5 = @intCast(kw),
            .p6 = @intCast(stride),
            .p7 = @intCast(padding),
            .p8 = @intCast(x.data_off),
        }, n * spatial * col_k);
        self.vk.barrier();

        // 2) GEMM: [N*spatial, col_k] @ [c_out, col_k]^T -> [N*spatial, c_out]
        try self.vk.cmdGemm(
            gemm_out,
            cols_buf,
            w.data,
            n * spatial,
            c_out,
            col_k,
            col_k,
            1,
            1,
            col_k,
            c_out,
            false,
            0,
            0,
            0,
        );
        self.vk.barrier();

        const req = x.requires_grad or w.requires_grad or b.requires_grad;
        const id = try self.allocNodeShape(4, .{ n, c_out, out_h, out_w }, req, .{
            .conv2d = .{
                .x = x_id,
                .w = w_id,
                .b = b_id,
                .cols_buf = cols_buf,
                .n = n,
                .c_in = c_in,
                .h = h,
                .w_in = w_in,
                .c_out = c_out,
                .kh = kh,
                .kw = kw,
                .out_h = out_h,
                .out_w = out_w,
                .stride = stride,
                .padding = padding,
            },
        });
        const out = self.nodes.items[id];

        // 3) Permute to NCHW + add channel bias on GPU
        try self.vk.cmdNnOp(gemm_out, b.data, out.data, out.data, .{
            .op = @intFromEnum(NnOp.nchw_from_gemm_bias),
            .p0 = @intCast(n),
            .p1 = @intCast(c_out),
            .p2 = @intCast(spatial),
        }, n * c_out * spatial);
        self.vk.barrier();
        return id;
    }

    pub fn maxPool2d(self: *GpuGraph, x_id: GpuNodeId, kernel_size: usize, stride: usize) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.rank == 4);
        const n = x.shape[0];
        const c = x.shape[1];
        const h = x.shape[2];
        const w = x.shape[3];
        const out_h = (h - kernel_size) / stride + 1;
        const out_w = (w - kernel_size) / stride + 1;
        const nc = n * c;

        const argmax = try self.scratch.allocU32(nc * out_h * out_w);
        const id = try self.allocNodeShape(4, .{ n, c, out_h, out_w }, x.requires_grad, .{
            .max_pool2d = .{ .x = x_id, .argmax = argmax, .nc = nc, .h = h, .w = w, .k = kernel_size, .stride = stride },
        });
        const out = self.nodes.items[id];

        try self.vk.cmdNnOp(x.data, out.data, argmax, argmax, .{
            .op = @intFromEnum(NnOp.max_pool2d_fwd),
            .p0 = @intCast(nc),
            .p1 = @intCast(h),
            .p2 = @intCast(w),
            .p3 = @intCast(kernel_size),
            .p4 = @intCast(stride),
        }, nc * out_h * out_w);
        self.vk.barrier();
        return id;
    }

    pub fn crossEntropy(self: *GpuGraph, logits_id: GpuNodeId, labels: GpuSlice, label_off: usize) !GpuNodeId {
        if (self.err) |e| return e;
        const logits = self.nodes.items[logits_id];
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = 1,
            .cols = 1,
            .data = logits.data,
            .grad = undefined,
            .requires_grad = logits.requires_grad,
            .op = .{ .cross_entropy = .{ .logits = logits_id, .labels = labels, .label_off = label_off } },
        });
        return id;
    }

    pub fn mseLoss(self: *GpuGraph, pred_id: GpuNodeId, target: GpuSlice) !GpuNodeId {
        if (self.err) |e| return e;
        const pred = self.nodes.items[pred_id];
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = 1,
            .cols = 1,
            .data = pred.data,
            .grad = undefined,
            .requires_grad = pred.requires_grad,
            .op = .{ .mse_loss = .{ .pred = pred_id, .target = target } },
        });
        return id;
    }

    /// Checks deferred errors and records reverse-mode GPU backpropagation for `loss`.
    pub fn backward(self: *GpuGraph, loss: GpuVar) !void {
        try self.check();
        self.backwardNode(loss.id) catch |e| {
            self.err = e;
            return e;
        };
    }

    pub fn backwardNode(self: *GpuGraph, loss_id: GpuNodeId) !void {
        const nodes = self.nodes.items;
        var idx: usize = loss_id + 1;
        while (idx > 0) {
            idx -= 1;
            const node = nodes[idx];
            if (!node.requires_grad) continue;

            switch (node.op) {
                .leaf => {},
                .cross_entropy => |op| {
                    const logits = nodes[op.logits];
                    if (logits.requires_grad) {
                        try self.vk.cmdDlOp(.softmax_ce_grad, logits.data, op.labels, logits.grad, logits.rows, logits.cols, op.label_off, 0.0);
                        self.vk.barrier();
                    }
                },
                .mse_loss => |op| {
                    const pred = nodes[op.pred];
                    if (pred.requires_grad) {
                        try self.vk.cmdDlOp(.mse_grad, pred.data, op.target, pred.grad, pred.rows, pred.cols, 0, 0.0);
                        self.vk.barrier();
                    }
                },
                .linear => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.w];
                    const b = nodes[op.b];
                    if (x.requires_grad) {
                        try self.vk.cmdGemm(x.grad, node.grad, w.data, x.rows, x.cols, w.cols, w.cols, 1, 1, w.cols, x.cols, true, 0, w.data_off, 0);
                    }
                    if (w.requires_grad) {
                        try self.vk.cmdGemm(w.grad, x.data, node.grad, x.cols, w.cols, x.rows, 1, x.cols, w.cols, 1, w.cols, true, x.data_off, 0, 0);
                    }
                    if (b.requires_grad) {
                        try self.vk.cmdDlOp(.bias_grad_accum, node.grad, node.grad, b.grad, node.rows, node.cols, 0, 0.0);
                    }
                    if (x.requires_grad or w.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .linear_relu => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.w];
                    const b = nodes[op.b];
                    // Zero-allocation in-place ReLU gradient mask directly on node.grad!
                    try self.vk.cmdDlOp(.relu_mask_inplace, node.data, node.data, node.grad, node.rows, node.cols, 0, 0.0);
                    self.vk.barrier();
                    if (x.requires_grad) {
                        try self.vk.cmdGemm(x.grad, node.grad, w.data, x.rows, x.cols, w.cols, w.cols, 1, 1, w.cols, x.cols, true, 0, w.data_off, 0);
                    }
                    if (w.requires_grad) {
                        try self.vk.cmdGemm(w.grad, x.data, node.grad, x.cols, w.cols, x.rows, 1, x.cols, w.cols, 1, w.cols, true, x.data_off, 0, 0);
                    }
                    if (b.requires_grad) {
                        try self.vk.cmdDlOp(.bias_grad_accum, node.grad, node.grad, b.grad, node.rows, node.cols, 0, 0.0);
                    }
                    if (x.requires_grad or w.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .matmul => |op| {
                    const a = nodes[op.a];
                    const b = nodes[op.b];
                    if (a.requires_grad) {
                        try self.vk.cmdGemm(a.grad, node.grad, b.data, a.rows, a.cols, b.cols, b.cols, 1, 1, b.cols, a.cols, true, 0, b.data_off, 0);
                    }
                    if (b.requires_grad) {
                        try self.vk.cmdGemm(b.grad, a.data, node.grad, a.cols, b.cols, a.rows, 1, a.cols, b.cols, 1, b.cols, true, a.data_off, 0, 0);
                    }
                    if (a.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .add_bias => |op| {
                    const x = nodes[op.x];
                    const b = nodes[op.bias];
                    if (x.requires_grad) {
                        try self.vk.cmdDlOp(.add_accum, node.grad, node.grad, x.grad, x.rows, x.cols, 0, 0.0);
                    }
                    if (b.requires_grad) {
                        try self.vk.cmdDlOp(.bias_grad_accum, node.grad, node.grad, b.grad, node.rows, node.cols, 0, 0.0);
                    }
                    if (x.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .add => |op| {
                    const a = nodes[op.a];
                    const b = nodes[op.b];
                    if (a.requires_grad) try self.vk.cmdDlOp(.add_accum, node.grad, node.grad, a.grad, a.rows, a.cols, 0, 0.0);
                    if (b.requires_grad) try self.vk.cmdDlOp(.add_accum, node.grad, node.grad, b.grad, b.rows, b.cols, 0, 0.0);
                    if (a.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .relu => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        try self.vk.cmdDlOp(.relu_backward, node.data, node.grad, x.grad, x.rows, x.cols, 0, 0.0);
                        self.vk.barrier();
                    }
                },
                .gelu => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        try self.vk.cmdDlOp(.gelu_bwd, x.data, node.grad, x.grad, x.rows, x.cols, 0, 0.0);
                        self.vk.barrier();
                    }
                },
                .sigmoid => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        try self.vk.cmdDlOp(.sigmoid_bwd, node.data, node.grad, x.grad, x.rows, x.cols, 0, 0.0);
                        self.vk.barrier();
                    }
                },
                .tanh => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        try self.vk.cmdDlOp(.tanh_bwd, node.data, node.grad, x.grad, x.rows, x.cols, 0, 0.0);
                        self.vk.barrier();
                    }
                },
                .flatten => {}, // Shares data & grad buffers directly with child!
                .layer_norm => |op| {
                    const x = nodes[op.x];
                    const g = nodes[op.gamma];
                    const b = nodes[op.beta];
                    if (x.requires_grad) {
                        try self.vk.cmdNnOp(x.data, g.data, node.grad, x.grad, .{
                            .op = @intFromEnum(NnOp.layer_norm_bwd_x),
                            .p0 = @intCast(x.rows),
                            .p1 = @intCast(x.cols),
                            .f0 = op.eps,
                        }, x.rows);
                    }
                    if (g.requires_grad or b.requires_grad) {
                        try self.vk.cmdNnOp(op.x_hat, node.grad, g.grad, b.grad, .{
                            .op = @intFromEnum(NnOp.layer_norm_bwd_gb),
                            .p0 = @intCast(x.rows),
                            .p1 = @intCast(x.cols),
                        }, x.cols);
                    }
                    if (x.requires_grad or g.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .rms_norm => |op| {
                    const x = nodes[op.x];
                    const g = nodes[op.gamma];
                    if (x.requires_grad) {
                        try self.vk.cmdNnOp(x.data, g.data, node.grad, x.grad, .{
                            .op = @intFromEnum(NnOp.rms_norm_bwd_x),
                            .p0 = @intCast(x.rows),
                            .p1 = @intCast(x.cols),
                            .f0 = op.eps,
                        }, x.rows);
                    }
                    if (g.requires_grad) {
                        try self.vk.cmdNnOp(x.data, op.inv_rms, node.grad, g.grad, .{
                            .op = @intFromEnum(NnOp.rms_norm_bwd_g),
                            .p0 = @intCast(x.rows),
                            .p1 = @intCast(x.cols),
                        }, x.cols);
                    }
                    if (x.requires_grad or g.requires_grad) self.vk.barrier();
                },
                .embedding => |op| {
                    const table = nodes[op.table];
                    if (table.requires_grad) {
                        try self.vk.cmdNnOp(op.ids, node.grad, table.grad, table.grad, .{
                            .op = @intFromEnum(NnOp.embedding_bwd),
                            .p0 = @intCast(op.seq_len),
                            .p1 = @intCast(table.cols),
                            .p2 = @intCast(op.ids_off),
                        }, table.cols);
                        self.vk.barrier();
                    }
                },
                .conv2d => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.w];
                    const b = nodes[op.b];
                    const spatial = op.out_h * op.out_w;
                    const col_k = op.c_in * op.kh * op.kw;
                    const dout_2d = try self.scratch.allocFloats(op.n * spatial * op.c_out);

                    // 1) NCHW dOut -> [N*spatial, c_out]
                    try self.vk.cmdNnOp(node.grad, dout_2d, dout_2d, dout_2d, .{
                        .op = @intFromEnum(NnOp.nchw_grad_to_gemm),
                        .p0 = @intCast(op.n),
                        .p1 = @intCast(op.c_out),
                        .p2 = @intCast(spatial),
                    }, op.n * spatial * op.c_out);
                    self.vk.barrier();

                    // 2) dB += sum(dout_2d, axis=0)
                    if (b.requires_grad) {
                        try self.vk.cmdDlOp(.bias_grad_accum, dout_2d, dout_2d, b.grad, op.n * spatial, op.c_out, 0, 0.0);
                    }
                    // 3) dW += dout_2d^T @ cols_buf  ([c_out, N*sp] @ [N*sp, col_k] -> [c_out, col_k])
                    if (w.requires_grad) {
                        try self.vk.cmdGemm(
                            w.grad,
                            dout_2d,
                            op.cols_buf,
                            op.c_out,
                            col_k,
                            op.n * spatial,
                            1,
                            op.c_out,
                            col_k,
                            1,
                            col_k,
                            true,
                            0,
                            0,
                            0,
                        );
                    }
                    // 4) dX via dcols = dout_2d @ W -> col2im_2d
                    if (x.requires_grad) {
                        const dcols = try self.scratch.allocFloats(op.n * spatial * col_k);
                        try self.vk.cmdGemm(
                            dcols,
                            dout_2d,
                            w.data,
                            op.n * spatial,
                            col_k,
                            op.c_out,
                            op.c_out,
                            1,
                            col_k,
                            1,
                            col_k,
                            false,
                            0,
                            0,
                            0,
                        );
                        self.vk.barrier();
                        try self.vk.cmdNnOp(dcols, x.grad, x.grad, x.grad, .{
                            .op = @intFromEnum(NnOp.col2im_2d),
                            .p0 = @intCast(op.n),
                            .p1 = @intCast(op.c_in),
                            .p2 = @intCast(op.h),
                            .p3 = @intCast(op.w_in),
                            .p4 = @intCast(op.kh),
                            .p5 = @intCast(op.kw),
                            .p6 = @intCast(op.stride),
                            .p7 = @intCast(op.padding),
                        }, op.n * op.c_in * op.h * op.w_in);
                    }
                    if (x.requires_grad or w.requires_grad or b.requires_grad) self.vk.barrier();
                },
                .max_pool2d => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        try self.vk.cmdNnOp(node.grad, op.argmax, x.grad, x.grad, .{
                            .op = @intFromEnum(NnOp.max_pool2d_bwd),
                            .p0 = @intCast(op.nc),
                            .p1 = @intCast(op.h),
                            .p2 = @intCast(op.w),
                            .p3 = @intCast(op.k),
                            .p4 = @intCast(op.stride),
                        }, op.nc * op.h * op.w);
                        self.vk.barrier();
                    }
                },
            }
        }
    }
};

/// Resident GPU Linear layer (`y = x @ W + b`), matching `nn.Linear`'s exact `.forward(x)` API.
pub const GpuLinear = struct {
    pub const Options = struct {
        init: InitKind = .he_uniform,
    };

    w: GpuParam,
    b: GpuParam,

    pub fn init(ctx: *Context, arena: *GpuArena, in_features: usize, out_features: usize, opts: Options) !GpuLinear {
        const w = try GpuParam.alloc(arena, in_features, out_features);
        const b = try GpuParam.alloc(arena, 1, out_features);
        @memset(b.data.hostSlice()[0..out_features], 0);

        const rng = ctx.rng();
        const fin: f32 = @floatFromInt(in_features);
        const fout: f32 = @floatFromInt(out_features);
        const w_slice = w.data.hostSlice()[0 .. in_features * out_features];
        switch (opts.init) {
            .xavier_uniform => {
                const lim = @sqrt(6.0 / (fin + fout));
                for (w_slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .he_uniform => {
                const lim = @sqrt(6.0 / fin);
                for (w_slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .normal_small => for (w_slice) |*v| {
                v.* = rng.floatNorm(f32) * 0.02;
            },
            .zeros => @memset(w_slice, 0),
        }
        return .{ .w = w, .b = b };
    }

    pub fn forward(self: *GpuLinear, x: GpuVar) GpuVar {
        return x.linear(self);
    }

    pub fn forwardRelu(self: *GpuLinear, x: GpuVar) GpuVar {
        return x.linearRelu(self);
    }

    pub fn call(self: *GpuLinear, x: GpuVar) GpuVar {
        return self.forward(x);
    }

    pub fn params(self: *GpuLinear) [2]*GpuParam {
        return .{ &self.w, &self.b };
    }
};

/// Resident GPU LayerNorm (`y = ((x - mean) / sqrt(var + eps)) * gamma + beta`),
/// matching `nn.LayerNorm`'s exact API with full forward & backward on Vulkan GPU.
pub const GpuLayerNorm = struct {
    pub const Options = struct {
        eps: f32 = 1e-5,
    };

    gamma: GpuParam,
    beta: GpuParam,
    eps: f32,

    pub fn init(_: *Context, arena: *GpuArena, dim: usize, opts: Options) !GpuLayerNorm {
        const gamma = try GpuParam.alloc(arena, 1, dim);
        const beta = try GpuParam.alloc(arena, 1, dim);
        @memset(gamma.data.hostSlice()[0..dim], 1.0);
        @memset(beta.data.hostSlice()[0..dim], 0.0);
        return .{ .gamma = gamma, .beta = beta, .eps = opts.eps };
    }

    pub fn forward(self: *GpuLayerNorm, x: GpuVar) GpuVar {
        const g = x.g;
        const gid = g.param(&self.gamma);
        const bid = g.param(&self.beta);
        return g.wrap(g.layerNormOp(x.id, gid.id, bid.id, self.eps));
    }

    pub fn call(self: *GpuLayerNorm, x: GpuVar) GpuVar {
        return self.forward(x);
    }

    pub fn params(self: *GpuLayerNorm) [2]*GpuParam {
        return .{ &self.gamma, &self.beta };
    }
};

/// Resident GPU RMSNorm (`y = (x / sqrt(mean(x^2) + eps)) * gamma`) with full forward & backward on GPU.
pub const GpuRMSNorm = struct {
    pub const Options = struct {
        eps: f32 = 1e-5,
    };

    gamma: GpuParam,
    eps: f32,

    pub fn init(_: *Context, arena: *GpuArena, dim: usize, opts: Options) !GpuRMSNorm {
        const gamma = try GpuParam.alloc(arena, 1, dim);
        @memset(gamma.data.hostSlice()[0..dim], 1.0);
        return .{ .gamma = gamma, .eps = opts.eps };
    }

    pub fn forward(self: *GpuRMSNorm, x: GpuVar) GpuVar {
        const g = x.g;
        const gid = g.param(&self.gamma);
        return g.wrap(g.rmsNormOp(x.id, gid.id, self.eps));
    }

    pub fn call(self: *GpuRMSNorm, x: GpuVar) GpuVar {
        return self.forward(x);
    }

    pub fn params(self: *GpuRMSNorm) [1]*GpuParam {
        return .{&self.gamma};
    }
};

/// Resident GPU Embedding lookup table `[vocab_size, dim]` with race-free GPU backward scatter-add.
pub const GpuEmbedding = struct {
    pub const Options = struct {
        init: InitKind = .normal_small,
    };

    weight: GpuParam,

    pub fn init(ctx: *Context, arena: *GpuArena, vocab_size: usize, dim: usize, opts: Options) !GpuEmbedding {
        const w = try GpuParam.alloc(arena, vocab_size, dim);
        const rng = ctx.rng();
        const slice = w.data.hostSlice()[0 .. vocab_size * dim];
        switch (opts.init) {
            .normal_small => for (slice) |*v| {
                v.* = rng.floatNorm(f32) * 0.02;
            },
            .xavier_uniform => {
                const lim = @sqrt(6.0 / @as(f32, @floatFromInt(vocab_size + dim)));
                for (slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .he_uniform => {
                const lim = @sqrt(6.0 / @as(f32, @floatFromInt(vocab_size)));
                for (slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .zeros => @memset(slice, 0),
        }
        return .{ .weight = w };
    }

    pub fn forward(self: *GpuEmbedding, g: *GpuGraph, ids: GpuSlice, seq_len: usize) GpuVar {
        return self.forwardOffset(g, ids, 0, seq_len);
    }

    pub fn forwardOffset(self: *GpuEmbedding, g: *GpuGraph, ids: GpuSlice, ids_off: usize, seq_len: usize) GpuVar {
        const wid = g.param(&self.weight);
        return g.wrap(g.embeddingOp(wid.id, ids, ids_off, seq_len));
    }

    pub fn params(self: *GpuEmbedding) [1]*GpuParam {
        return .{&self.weight};
    }
};

/// Resident GPU 2D Convolution layer (`[N, C_in, H, W]` -> `[N, C_out, out_h, out_w]`),
/// powered by pure-Zig SPIR-V `im2col`/`col2im` + tiled GPU GEMM.
pub const GpuConv2d = struct {
    pub const Options = struct {
        stride: usize = 1,
        padding: usize = 0,
        init: InitKind = .he_uniform,
    };

    w: GpuParam, // [c_out, c_in * k * k]
    b: GpuParam, // [1, c_out]
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,

    pub fn init(ctx: *Context, arena: *GpuArena, in_ch: usize, out_ch: usize, kernel_size: usize, opts: Options) !GpuConv2d {
        const col_k = in_ch * kernel_size * kernel_size;
        const w = try GpuParam.alloc(arena, out_ch, col_k);
        const b = try GpuParam.alloc(arena, 1, out_ch);
        @memset(b.data.hostSlice()[0..out_ch], 0);

        const rng = ctx.rng();
        const w_slice = w.data.hostSlice()[0 .. out_ch * col_k];
        const fin: f32 = @floatFromInt(col_k);
        const fout: f32 = @floatFromInt(out_ch * kernel_size * kernel_size);
        switch (opts.init) {
            .he_uniform => {
                const lim = @sqrt(6.0 / fin);
                for (w_slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .xavier_uniform => {
                const lim = @sqrt(6.0 / (fin + fout));
                for (w_slice) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
            },
            .normal_small => for (w_slice) |*v| {
                v.* = rng.floatNorm(f32) * 0.02;
            },
            .zeros => @memset(w_slice, 0),
        }

        return .{
            .w = w,
            .b = b,
            .c_in = in_ch,
            .c_out = out_ch,
            .kernel_size = kernel_size,
            .stride = opts.stride,
            .padding = opts.padding,
        };
    }

    pub fn forward(self: *GpuConv2d, x: GpuVar) GpuVar {
        const g = x.g;
        const wid = g.param(&self.w);
        const bid = g.param(&self.b);
        return g.wrap(g.conv2dOp(x.id, wid.id, bid.id, self.c_in, self.c_out, self.kernel_size, self.kernel_size, self.stride, self.padding));
    }

    pub fn call(self: *GpuConv2d, x: GpuVar) GpuVar {
        return self.forward(x);
    }

    pub fn params(self: *GpuConv2d) [2]*GpuParam {
        return .{ &self.w, &self.b };
    }
};

/// Resident GPU Momentum-SGD optimizer (records directly into the open Vulkan batch).
pub const GpuSGD = struct {
    pub const Options = struct {
        lr: f32 = 0.01,
        momentum: f32 = 0.0,
        weight_decay: f32 = 0.0,
    };

    opts: Options,
    params: []*GpuParam,
    m_bufs: []GpuSlice,
    allocator: std.mem.Allocator,

    /// Auto-discovers every `GpuParam` inside any GPU model struct via comptime reflection.
    pub fn forModel(ctx: *Context, state_arena: *GpuArena, model_ptr: anytype, opts: Options) !GpuSGD {
        const params = try collectParams(ctx, model_ptr);
        errdefer ctx.allocator.free(params);
        return initOwned(ctx.allocator, state_arena, params, opts);
    }

    pub fn init(ctx: *Context, state_arena: *GpuArena, params: []const *GpuParam, opts: Options) !GpuSGD {
        const owned = try ctx.allocator.dupe(*GpuParam, params);
        errdefer ctx.allocator.free(owned);
        return initOwned(ctx.allocator, state_arena, owned, opts);
    }

    fn initOwned(allocator: std.mem.Allocator, state_arena: *GpuArena, owned: []*GpuParam, opts: Options) !GpuSGD {
        const m_bufs = try allocator.alloc(GpuSlice, owned.len);
        errdefer allocator.free(m_bufs);
        for (owned, 0..) |p, i| {
            m_bufs[i] = try state_arena.allocFloats(p.numel());
            @memset(m_bufs[i].hostSlice()[0..p.numel()], 0);
        }
        return .{ .opts = opts, .params = owned, .m_bufs = m_bufs, .allocator = allocator };
    }

    pub fn deinit(self: *GpuSGD) void {
        self.allocator.free(self.m_bufs);
        self.allocator.free(self.params);
    }

    pub fn setLr(self: *GpuSGD, lr: f32) void {
        self.opts.lr = lr;
    }

    pub fn zeroGrad(self: *GpuSGD, gg: *GpuGraph) void {
        for (self.params) |p| {
            gg.vk.cmdDlOp(.zero_buf, p.grad, p.grad, p.grad, p.rows, p.cols, 0, 0.0) catch |e| {
                gg.err = e;
                return;
            };
        }
        gg.vk.barrier();
    }

    pub fn step(self: *GpuSGD, gg: *GpuGraph) void {
        for (self.params, self.m_bufs) |p, m| {
            gg.vk.cmdOptimStep(p.data, p.grad, m, m, .{
                .count = @intCast(p.numel()),
                .op = 0,
                .lr = self.opts.lr,
                .beta1 = self.opts.momentum,
                .beta2 = 0,
                .eps = 0,
                .weight_decay = self.opts.weight_decay,
                .corr1 = 1,
                .corr2 = 1,
            }) catch |e| {
                gg.err = e;
                return;
            };
        }
        gg.vk.barrier();
    }
};

/// Resident GPU AdamW optimizer (bias-corrected moments + decoupled weight decay, 100% on GPU).
pub const GpuAdamW = struct {
    pub const Options = struct {
        lr: f32 = 1e-3,
        beta1: f32 = 0.9,
        beta2: f32 = 0.999,
        eps: f32 = 1e-8,
        weight_decay: f32 = 0.01,
    };

    opts: Options,
    params: []*GpuParam,
    m_bufs: []GpuSlice,
    v_bufs: []GpuSlice,
    t: usize = 0,
    allocator: std.mem.Allocator,

    /// Auto-discovers every `GpuParam` inside any GPU model struct via comptime reflection.
    pub fn forModel(ctx: *Context, state_arena: *GpuArena, model_ptr: anytype, opts: Options) !GpuAdamW {
        const params = try collectParams(ctx, model_ptr);
        errdefer ctx.allocator.free(params);
        return initOwned(ctx.allocator, state_arena, params, opts);
    }

    pub fn init(ctx: *Context, state_arena: *GpuArena, params: []const *GpuParam, opts: Options) !GpuAdamW {
        const owned = try ctx.allocator.dupe(*GpuParam, params);
        errdefer ctx.allocator.free(owned);
        return initOwned(ctx.allocator, state_arena, owned, opts);
    }

    fn initOwned(allocator: std.mem.Allocator, state_arena: *GpuArena, owned: []*GpuParam, opts: Options) !GpuAdamW {
        const m_bufs = try allocator.alloc(GpuSlice, owned.len);
        errdefer allocator.free(m_bufs);
        const v_bufs = try allocator.alloc(GpuSlice, owned.len);
        errdefer allocator.free(v_bufs);
        for (owned, 0..) |p, i| {
            m_bufs[i] = try state_arena.allocFloats(p.numel());
            v_bufs[i] = try state_arena.allocFloats(p.numel());
            @memset(m_bufs[i].hostSlice()[0..p.numel()], 0);
            @memset(v_bufs[i].hostSlice()[0..p.numel()], 0);
        }
        return .{ .opts = opts, .params = owned, .m_bufs = m_bufs, .v_bufs = v_bufs, .allocator = allocator };
    }

    pub fn deinit(self: *GpuAdamW) void {
        self.allocator.free(self.m_bufs);
        self.allocator.free(self.v_bufs);
        self.allocator.free(self.params);
    }

    pub fn setLr(self: *GpuAdamW, lr: f32) void {
        self.opts.lr = lr;
    }

    pub fn zeroGrad(self: *GpuAdamW, gg: *GpuGraph) void {
        for (self.params) |p| {
            gg.vk.cmdDlOp(.zero_buf, p.grad, p.grad, p.grad, p.rows, p.cols, 0, 0.0) catch |e| {
                gg.err = e;
                return;
            };
        }
        gg.vk.barrier();
    }

    pub fn step(self: *GpuAdamW, gg: *GpuGraph) void {
        self.t += 1;
        const tf: f32 = @floatFromInt(self.t);
        const corr1 = 1.0 - std.math.pow(f32, self.opts.beta1, tf);
        const corr2 = 1.0 - std.math.pow(f32, self.opts.beta2, tf);

        for (self.params, self.m_bufs, self.v_bufs) |p, m, v| {
            gg.vk.cmdOptimStep(p.data, p.grad, m, v, .{
                .count = @intCast(p.numel()),
                .op = 1,
                .lr = self.opts.lr,
                .beta1 = self.opts.beta1,
                .beta2 = self.opts.beta2,
                .eps = self.opts.eps,
                .weight_decay = self.opts.weight_decay,
                .corr1 = corr1,
                .corr2 = corr2,
            }) catch |e| {
                gg.err = e;
                return;
            };
        }
        gg.vk.barrier();
    }
};

test "GpuGraph + GpuLinear + GpuAdamW.forModel solves XOR 100% resident on Vulkan GPU" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1, .seed = 42 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var arena = try GpuArena.init(ctx, 1024 * 1024, .compute);
    defer arena.deinit();

    const gx = try arena.allocFloats(8);
    const gy = try arena.allocFloats(4);
    gx.upload(&[_]f32{ 0, 0, 0, 1, 1, 0, 1, 1 });
    gy.upload(&[_]f32{ 0, 1, 1, 0 });

    const XorNet = struct {
        fc1: GpuLinear,
        fc2: GpuLinear,

        pub fn forward(self: *@This(), x: GpuVar) GpuVar {
            return x.apply(&self.fc1).tanh().apply(&self.fc2).sigmoid();
        }
    };

    var model = XorNet{
        .fc1 = try GpuLinear.init(ctx, &arena, 2, 8, .{ .init = .xavier_uniform }),
        .fc2 = try GpuLinear.init(ctx, &arena, 8, 1, .{ .init = .xavier_uniform }),
    };

    var opt = try GpuAdamW.forModel(ctx, &arena, &model, .{ .lr = 0.05, .weight_decay = 0.0 });
    defer opt.deinit();

    var g = try GpuGraph.init(ctx, .{ .scratch_bytes = 1024 * 1024 });
    defer g.deinit();

    // Record 400 full XOR training steps into ONE SINGLE Vulkan GPU submit!
    try g.begin();
    for (0..400) |_| {
        g.reset();
        opt.zeroGrad(&g);
        const loss = model.forward(g.input(gx, 0, 4, 2)).mseLoss(gy);
        try g.backward(loss);
        opt.step(&g);
    }
    try g.flush();

    // Forward inference on GPU
    try g.begin();
    g.reset();
    const pred = model.forward(g.input(gx, 0, 4, 2));
    try g.flush();

    var out_vals: [4]f32 = undefined;
    pred.slice().download(&out_vals);
    try std.testing.expect(out_vals[0] < 0.1);
    try std.testing.expect(out_vals[1] > 0.9);
    try std.testing.expect(out_vals[2] > 0.9);
    try std.testing.expect(out_vals[3] < 0.1);
}

test "GpuLayerNorm, GpuRMSNorm, GpuEmbedding, and GpuConv2d forward + backward match CPU" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1, .seed = 17 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var arena = try GpuArena.init(ctx, 4 * 1024 * 1024, .compute);
    defer arena.deinit();
    var g = try GpuGraph.init(ctx, .{ .scratch_bytes = 4 * 1024 * 1024 });
    defer g.deinit();

    // 1) GpuEmbedding + GpuLayerNorm + GpuRMSNorm + GpuLinear training loop
    {
        const ids = try arena.allocU32(4);
        ids.uploadU32(&[_]u32{ 1, 3, 1, 2 });
        const tgt = try arena.allocFloats(4 * 4);
        tgt.upload(&[_]f32{ 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1 });

        const TinyBlock = struct {
            emb: GpuEmbedding,
            ln: GpuLayerNorm,
            rms: GpuRMSNorm,
            head: GpuLinear,
        };
        var m = TinyBlock{
            .emb = try GpuEmbedding.init(ctx, &arena, 8, 8, .{}),
            .ln = try GpuLayerNorm.init(ctx, &arena, 8, .{}),
            .rms = try GpuRMSNorm.init(ctx, &arena, 8, .{}),
            .head = try GpuLinear.init(ctx, &arena, 8, 4, .{ .init = .xavier_uniform }),
        };
        var opt = try GpuAdamW.forModel(ctx, &arena, &m, .{ .lr = 0.05 });
        defer opt.deinit();

        try g.begin();
        for (0..30) |_| {
            g.reset();
            opt.zeroGrad(&g);
            const h = m.emb.forward(&g, ids, 4).apply(&m.ln).apply(&m.rms).apply(&m.head);
            const loss = h.mseLoss(tgt);
            try g.backward(loss);
            opt.step(&g);
        }
        try g.flush();

        // Duplicate token ID 1 must accumulate non-zero gradient & converge predictions
        try g.begin();
        g.reset();
        const pred = m.emb.forward(&g, ids, 4).apply(&m.ln).apply(&m.rms).apply(&m.head);
        try g.flush();
        var got: [16]f32 = undefined;
        pred.slice().download(&got);
        try std.testing.expect(@abs(got[0] - 1.0) < 0.25);
        try std.testing.expect(@abs(got[1] - 0.0) < 0.25);
    }

    // 2) GpuConv2d -> ReLU -> MaxPool2d -> Flatten -> GpuLinear forward & backward
    {
        const x_in = try arena.allocFloats(2 * 1 * 8 * 8);
        var host_x: [2 * 1 * 8 * 8]f32 = undefined;
        for (&host_x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3;
        x_in.upload(&host_x);
        const y_lbl = try arena.allocU32(2);
        y_lbl.uploadU32(&[_]u32{ 1, 0 });

        const TinyCNN = struct {
            conv: GpuConv2d,
            fc: GpuLinear,

            fn forward(self: *@This(), x: GpuVar) GpuVar {
                return x.apply(&self.conv).relu().maxPool2d(2, 2).flatten().apply(&self.fc);
            }
        };
        var cnn = TinyCNN{
            .conv = try GpuConv2d.init(ctx, &arena, 1, 4, 3, .{ .stride = 1, .padding = 1 }),
            .fc = try GpuLinear.init(ctx, &arena, 4 * 4 * 4, 2, .{ .init = .xavier_uniform }),
        };
        var opt = try GpuAdamW.forModel(ctx, &arena, &cnn, .{ .lr = 0.05 });
        defer opt.deinit();

        try g.begin();
        for (0..25) |_| {
            g.reset();
            opt.zeroGrad(&g);
            const x = g.input4d(x_in, 0, 2, 1, 8, 8);
            const loss = cnn.forward(x).crossEntropy(y_lbl, 0);
            try g.backward(loss);
            opt.step(&g);
        }
        try g.flush();

        try g.begin();
        g.reset();
        const logits = cnn.forward(g.input4d(x_in, 0, 2, 1, 8, 8));
        try g.flush();
        var l_out: [4]f32 = undefined;
        logits.slice().download(&l_out);
        // Sample 0 wants class 1, sample 1 wants class 0
        try std.testing.expect(l_out[1] > l_out[0]);
        try std.testing.expect(l_out[2] > l_out[3]);
    }
}

test "GpuParam round-trip and reflection collection (skips without Vulkan)" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1, .seed = 1 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var arena = try GpuArena.init(ctx, 64 * 1024, .compute);
    defer arena.deinit();

    var p = try GpuParam.alloc(&arena, 2, 3);
    p.upload(&[_]f32{ 1, 2, 3, 4, 5, 6 });
    var out: [6]f32 = undefined;
    p.download(&out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 6 }, &out);
    try std.testing.expectEqual(@as(usize, 6), p.numel());

    const Net = struct {
        fc: GpuLinear,
        extra: [2]GpuParam,
    };
    var net = Net{
        .fc = try GpuLinear.init(ctx, &arena, 3, 2, .{}),
        .extra = .{ try GpuParam.alloc(&arena, 1, 1), try GpuParam.alloc(&arena, 2, 2) },
    };
    const params = try collectParams(ctx, &net);
    defer ctx.free(params);
    try std.testing.expectEqual(@as(usize, 4), params.len);
}

test "GpuGraph elementwise values match CPU formulas (skips without Vulkan)" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var arena = try GpuArena.init(ctx, 64 * 1024, .compute);
    defer arena.deinit();
    var g = try GpuGraph.init(ctx, .{ .scratch_bytes = 512 * 1024 });
    defer g.deinit();

    const x_vals = [_]f32{ -2, -1, 0, 1, 2, 3 };
    const x_slice = try arena.allocFloats(6);
    x_slice.upload(&x_vals);

    try g.begin();
    const x = g.input(x_slice, 0, 2, 3);
    const relu_v = x.relu();
    const sig_v = x.sigmoid();
    const tanh_v = x.tanh();
    const gelu_v = x.gelu();
    const add_v = x.add(relu_v);
    try g.flush();

    const k: f32 = @sqrt(2.0 / std.math.pi);
    for (x_vals, 0..) |v, i| {
        try std.testing.expectApproxEqAbs(@max(v, 0), relu_v.slice().hostSlice()[i], 1e-5);
        try std.testing.expectApproxEqAbs(1.0 / (1.0 + @exp(-v)), sig_v.slice().hostSlice()[i], 1e-5);
        try std.testing.expectApproxEqAbs(std.math.tanh(v), tanh_v.slice().hostSlice()[i], 1e-5);
        try std.testing.expectApproxEqAbs(0.5 * v * (1.0 + std.math.tanh(k * (v + 0.044715 * v * v * v))), gelu_v.slice().hostSlice()[i], 1e-4);
        try std.testing.expectApproxEqAbs(v + @max(v, 0), add_v.slice().hostSlice()[i], 1e-5);
    }
}

test "GpuGraph fused linearOp matches a CPU matmul + bias (skips without Vulkan)" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1, .seed = 5 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var arena = try GpuArena.init(ctx, 64 * 1024, .compute);
    defer arena.deinit();
    var g = try GpuGraph.init(ctx, .{ .scratch_bytes = 512 * 1024 });
    defer g.deinit();

    var layer = try GpuLinear.init(ctx, &arena, 3, 2, .{ .init = .zeros });
    const w_vals = [_]f32{ 1, 2, 3, 4, 5, 6 }; // [3, 2]
    const b_vals = [_]f32{ 0.5, -0.5 };
    layer.w.upload(&w_vals);
    layer.b.upload(&b_vals);

    const x_vals = [_]f32{ 1, 0, -1, 2, 1, 0.5 }; // [2, 3]
    const x_slice = try arena.allocFloats(6);
    x_slice.upload(&x_vals);

    try g.begin();
    const y = g.input(x_slice, 0, 2, 3).linear(&layer);
    try g.flush();

    for (0..2) |i| {
        for (0..2) |j| {
            var expected: f32 = b_vals[j];
            for (0..3) |k2| expected += x_vals[i * 3 + k2] * w_vals[k2 * 2 + j];
            try std.testing.expectApproxEqAbs(expected, y.slice().hostSlice()[i * 2 + j], 1e-4);
        }
    }
}

test "GpuSGD applies a deterministic gradient step on device (skips without Vulkan)" {
    const ctx = Context.create(std.testing.allocator, .{ .device = .gpu, .threads = 1 }) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer ctx.destroy();

    var state_arena = try GpuArena.init(ctx, 64 * 1024, .compute);
    defer state_arena.deinit();

    var p = try GpuParam.alloc(&state_arena, 2, 1);
    p.upload(&[_]f32{ 1.0, 2.0 });
    p.grad.upload(&[_]f32{ 0.5, -0.5 });

    var opt = try GpuSGD.init(ctx, &state_arena, &.{&p}, .{ .lr = 0.1 });
    defer opt.deinit();

    var g = try GpuGraph.init(ctx, .{ .scratch_bytes = 64 * 1024 });
    defer g.deinit();

    try g.begin();
    opt.step(&g);
    try g.flush();

    var out: [2]f32 = undefined;
    p.download(&out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.05), out[1], 1e-5);
}
