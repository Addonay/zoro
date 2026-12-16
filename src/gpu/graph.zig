//! Resident Vulkan GPU Reverse-Mode Autograd Engine (`Graph`, `Var`, `Param`, `Linear`, `SGD`, `AdamW`).
//! Mirrors `zoro.nn`'s exact fluent `Var` DX and comptime `forModel` reflection while recording forward,
//! backward, and optimizer updates directly into batched Vulkan command buffers with zero per-step host↔GPU copies.

const std = @import("std");
const vk_mod = @import("vulkan.zig");
const VulkanBackend = vk_mod.VulkanBackend;
const GpuArena = vk_mod.GpuArena;
const GpuSlice = vk_mod.GpuSlice;
const DlOp = vk_mod.DlOp;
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
    add_bias: struct { x: GpuNodeId, bias: GpuNodeId },
    add: struct { a: GpuNodeId, b: GpuNodeId },
    relu: GpuNodeId,
    gelu: GpuNodeId,
    sigmoid: GpuNodeId,
    tanh: GpuNodeId,
    cross_entropy: struct { logits: GpuNodeId, labels: GpuSlice, label_off: usize },
    mse_loss: struct { pred: GpuNodeId, target: GpuSlice },
};

const GpuNode = struct {
    rows: usize,
    cols: usize,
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

    /// Registers a resident GPU input slice (with optional element offset `elem_off` for zero-copy batch slicing).
    pub fn input(self: *GpuGraph, slice: GpuSlice, elem_off: usize, rows: usize, cols: usize) GpuVar {
        return self.wrap(self.addLeaf(slice, elem_off, undefined, rows, cols, false));
    }

    pub fn param(self: *GpuGraph, p: *GpuParam) GpuVar {
        return self.wrap(self.addLeaf(p.data, 0, p.grad, p.rows, p.cols, true));
    }

    fn addLeaf(self: *GpuGraph, data: GpuSlice, data_off: usize, grad: GpuSlice, rows: usize, cols: usize, req: bool) !GpuNodeId {
        if (self.err) |e| return e;
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .rows = rows,
            .cols = cols,
            .data = data,
            .data_off = data_off,
            .grad = grad,
            .requires_grad = req,
            .op = .leaf,
        });
        return id;
    }

    fn allocNode(self: *GpuGraph, rows: usize, cols: usize, req: bool, op: GpuOp) !GpuNodeId {
        if (self.err) |e| return e;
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
            .data = data,
            .grad = grad,
            .requires_grad = req,
            .op = op,
        });
        return id;
    }

    /// Fused Linear op (`x @ w + b`) as a single autograd node (saves 1 grad buffer, 1 zero_buf, and 2 GPU barriers per layer).
    pub fn linearOp(self: *GpuGraph, x_id: GpuNodeId, w_id: GpuNodeId, b_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[w_id];
        const b = self.nodes.items[b_id];
        const req = x.requires_grad or w.requires_grad or b.requires_grad;
        const id = try self.allocNode(x.rows, w.cols, req, .{ .linear = .{ .x = x_id, .w = w_id, .b = b_id } });
        const out = self.nodes.items[id];
        try self.vk.cmdGemm(out.data, x.data, w.data, x.rows, w.cols, x.cols, x.cols, 1, w.cols, 1, w.cols, false, x.data_off, w.data_off, 0);
        self.vk.barrier();
        try self.vk.cmdDlOp(.add_bias, out.data, b.data, out.data, x.rows, w.cols, 0, 0.0);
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
        const id = try self.allocNode(x.rows, x.cols, x.requires_grad, .{ .relu = x_id });
        try self.vk.cmdDlOp(.relu_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn gelu(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.rows, x.cols, x.requires_grad, .{ .gelu = x_id });
        try self.vk.cmdDlOp(.gelu_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn sigmoid(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.rows, x.cols, x.requires_grad, .{ .sigmoid = x_id });
        try self.vk.cmdDlOp(.sigmoid_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
        self.vk.barrier();
        return id;
    }

    pub fn tanh(self: *GpuGraph, x_id: GpuNodeId) !GpuNodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.rows, x.cols, x.requires_grad, .{ .tanh = x_id });
        try self.vk.cmdDlOp(.tanh_fwd, x.data, x.data, self.nodes.items[id].data, x.rows, x.cols, 0, 0.0);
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

    pub fn call(self: *GpuLinear, x: GpuVar) GpuVar {
        return self.forward(x);
    }

    pub fn params(self: *GpuLinear) [2]*GpuParam {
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
