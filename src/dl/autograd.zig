const std = @import("std");
const Mat = @import("../core/tensor.zig").Tensor(f32);
const max_rank = @import("../core/tensor.zig").max_rank;
const gemm = @import("../core/gemm.zig");
const winograd = @import("../core/winograd.zig");
const ops = @import("../core/ops.zig");
const SpinPool = @import("../core/pool.zig").SpinPool;
const Context = @import("../context.zig").Context;

/// Long-lived trainable parameter tensor paired with its gradient buffer.
pub const Param = struct {
    allocator: std.mem.Allocator,
    data: Mat,
    grad: Mat,

    pub fn init(ctx: *Context, shape: []const usize) !Param {
        return alloc(ctx.allocator, shape);
    }

    pub fn alloc(allocator: std.mem.Allocator, shape: []const usize) !Param {
        const data = try Mat.alloc(allocator, shape);
        errdefer data.deinit(allocator);
        const grad = try Mat.zeros(allocator, shape);
        return .{ .allocator = allocator, .data = data, .grad = grad };
    }

    pub fn deinit(self: *Param) void {
        self.data.deinit(self.allocator);
        self.grad.deinit(self.allocator);
    }

    pub fn zeroGrad(self: *Param) void {
        self.grad.fill(0);
    }
};

pub const NodeId = usize;

pub const BagMode = enum { sum, mean, max };

/// Optional external GEMM dispatch hook (e.g., Vulkan GPU backend).
pub const GemmHook = struct {
    ctx: *anyopaque,
    gemm_fn: *const fn (ctx: *anyopaque, dest: Mat, a: Mat, b: Mat, accumulate: bool) bool,
};

/// Fluent autograd tensor handle: enables clean PyTorch-style chaining in Zig without `try` pyramids:
/// ```zig
/// const loss = tape.input(x).apply(&m.fc1).gelu().apply(&m.fc2).crossEntropy(labels);
/// try tape.backward(loss); // Checks deferred errors and runs backprop!
/// ```
pub const Var = struct {
    g: *Tape,
    id: NodeId,

    pub fn value(self: Var) Mat {
        return self.g.value(self.id);
    }

    pub fn grad(self: Var) Mat {
        return self.g.gradOf(self.id);
    }

    /// Checks deferred tape errors and returns the scalar float value of a 1-element `Var`.
    pub fn item(self: Var) !f32 {
        try self.g.check();
        return self.g.scalar(self.id);
    }

    pub fn scalar(self: Var) f32 {
        return self.g.scalar(self.id);
    }

    pub fn dims(self: Var) []const usize {
        return self.g.nodes.items[self.id].data.dims();
    }

    /// Checks deferred tape errors and runs reverse-mode backpropagation from this scalar loss.
    pub fn backward(self: Var) !void {
        try self.g.backward(self);
    }

    /// Applies any layer or user model struct defining `forward(self, Var) Var` or `call(self, Var) Var`.
    pub fn apply(self: Var, module: anytype) Var {
        const T = switch (@typeInfo(@TypeOf(module))) {
            .pointer => |p| p.child,
            else => @TypeOf(module),
        };
        if (@hasDecl(T, "forward")) return module.forward(self);
        return module.call(self);
    }

    /// Semantic alias for `apply`.
    pub fn layer(self: Var, module: anytype) Var {
        return self.apply(module);
    }

    pub fn matmul(self: Var, other: Var) Var {
        return self.g.wrap(self.g.matmul(self.id, other.id));
    }

    pub fn bmm(self: Var, other: Var) Var {
        return self.g.wrap(self.g.batchedMatmul(self.id, other.id));
    }

    pub fn add(self: Var, other: Var) Var {
        return self.g.wrap(self.g.add(self.id, other.id));
    }

    pub fn sub(self: Var, other: Var) Var {
        return self.g.wrap(self.g.sub(self.id, other.id));
    }

    pub fn mul(self: Var, other: Var) Var {
        return self.g.wrap(self.g.mul(self.id, other.id));
    }

    pub fn scale(self: Var, factor: f32) Var {
        return self.g.wrap(self.g.scale(self.id, factor));
    }

    pub fn addBias(self: Var, bias: Var) Var {
        return self.g.wrap(self.g.addBias(self.id, bias.id));
    }

    pub fn reshape(self: Var, new_shape: []const usize) Var {
        return self.g.wrap(self.g.reshape(self.id, new_shape));
    }

    pub fn permute(self: Var, order: []const usize) Var {
        return self.g.wrap(self.g.permute(self.id, order));
    }

    /// Slices columns `[start, start + len)` of a 2D `[N, D]` Var (differentiable).
    pub fn sliceCols(self: Var, start: usize, len: usize) Var {
        return self.g.wrap(self.g.sliceCols(self.id, start, len));
    }

    /// Slices axis 0 `[start, start + len)` of a contiguous Var (differentiable).
    pub fn sliceAxis0(self: Var, start: usize, len: usize) Var {
        return self.g.wrap(self.g.sliceAxis0(self.id, start, len));
    }

    /// Flattens `[N, d1, d2, ...]` -> `[N, d1 * d2 * ...]`.
    pub fn flatten(self: Var) Var {
        if (self.g.err != null) return self;
        const t = self.value();
        if (t.rank <= 2) return self;
        const n = t.shape[0];
        return self.reshape(&.{ n, t.numel() / n });
    }

    pub fn relu(self: Var) Var {
        return self.g.wrap(self.g.relu(self.id));
    }

    pub fn leakyRelu(self: Var, alpha: f32) Var {
        return self.g.wrap(self.g.leakyRelu(self.id, alpha));
    }

    pub fn gelu(self: Var) Var {
        return self.g.wrap(self.g.gelu(self.id));
    }

    pub fn silu(self: Var) Var {
        return self.g.wrap(self.g.silu(self.id));
    }

    pub fn sigmoid(self: Var) Var {
        return self.g.wrap(self.g.sigmoid(self.id));
    }

    pub fn tanh(self: Var) Var {
        return self.g.wrap(self.g.tanh(self.id));
    }

    pub fn softmax(self: Var) Var {
        return self.g.wrap(self.g.softmax(self.id));
    }

    pub fn dropout(self: Var, p: f32, training: bool) Var {
        if (!training or p <= 0.0) return self;
        const ctx = self.g.ctx orelse {
            self.g.err = error.MissingContextRng;
            return self;
        };
        return self.g.wrap(self.g.dropout(self.id, p, training, ctx.rng()));
    }

    pub fn dropoutWithRng(self: Var, p: f32, training: bool, rng: std.Random) Var {
        return self.g.wrap(self.g.dropout(self.id, p, training, rng));
    }

    pub fn maxPool2d(self: Var, kernel_size: usize, stride: usize) Var {
        return self.g.wrap(self.g.maxPool2d(self.id, kernel_size, stride));
    }

    pub fn avgPool2d(self: Var, kernel_size: usize, stride: usize) Var {
        return self.g.wrap(self.g.avgPool2d(self.id, kernel_size, stride));
    }

    pub fn sdpa(self: Var, k: Var, v: Var, causal: bool) Var {
        return self.g.wrap(self.g.scaledDotProductAttention(self.id, k.id, v.id, causal));
    }

    pub fn mseLoss(self: Var, target: Mat) Var {
        return self.g.wrap(self.g.mseLoss(self.id, target));
    }

    pub fn huberLoss(self: Var, target: Mat, delta: f32) Var {
        return self.g.wrap(self.g.huberLoss(self.id, target, delta));
    }

    pub fn bceWithLogits(self: Var, target: Mat) Var {
        return self.g.wrap(self.g.bceWithLogitsLoss(self.id, target));
    }

    pub fn crossEntropy(self: Var, labels: []const u8) Var {
        return self.g.wrap(self.g.crossEntropyLoss(self.id, labels));
    }
};

const Op = union(enum) {
    leaf,
    matmul: struct { a: NodeId, b: NodeId },
    bmm: struct { a: NodeId, b: NodeId },
    add_bias: struct { x: NodeId, bias: NodeId },
    add: struct { a: NodeId, b: NodeId },
    sub: struct { a: NodeId, b: NodeId },
    mul: struct { a: NodeId, b: NodeId },
    scale: struct { x: NodeId, factor: f32 },
    reshape: NodeId,
    permute: struct { x: NodeId, order: [max_rank]usize, rank: usize },
    slice_cols: struct { x: NodeId, start: usize, len: usize },
    slice_axis0: struct { x: NodeId, start: usize, len: usize },
    stack_vars: struct { xs: []const NodeId },
    relu: NodeId,
    leaky_relu: struct { x: NodeId, alpha: f32 },
    gelu: NodeId,
    silu: NodeId,
    sigmoid: NodeId,
    tanh: NodeId,
    softmax: NodeId,
    dropout: struct { x: NodeId, mask: []f32, inv_keep: f32 },
    layer_norm: struct {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_hat: Mat,
        inv_std: []f32,
    },
    rms_norm: struct {
        x: NodeId,
        gamma: NodeId,
        inv_rms: []f32,
    },
    batch_norm2d: struct {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_hat: Mat,
        inv_std: []f32,
        training: bool,
    },
    embedding: struct {
        table: NodeId,
        ids: []const u32,
    },
    embedding_bag: struct {
        table: NodeId,
        ids: []const u32,
        offsets: []const u32,
        mode: BagMode,
        argmax: []u32, // Used only when mode == .max
    },
    conv1d: struct {
        x: NodeId,
        weight: NodeId,
        bias: ?NodeId,
        cols: Mat,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    },
    conv2d: struct {
        x: NodeId,
        weight: NodeId,
        bias: ?NodeId,
        cols: Mat,
        kh: usize,
        kw: usize,
        stride: usize,
        padding: usize,
    },
    conv_transpose2d: struct {
        x: NodeId,
        weight: NodeId,
        bias: ?NodeId,
        kh: usize,
        kw: usize,
        stride: usize,
        padding: usize,
    },
    max_pool2d: struct {
        x: NodeId,
        argmax: []usize,
    },
    avg_pool2d: struct {
        x: NodeId,
        kernel_size: usize,
        stride: usize,
    },
    sdpa: struct {
        q: NodeId,
        k: NodeId,
        v: NodeId,
        probs: Mat, // [total_heads, seq, seq]
        scale_val: f32,
    },
    mse_loss: struct { pred: NodeId, target: Mat },
    huber_loss: struct { pred: NodeId, target: Mat, delta: f32 },
    bce_with_logits: struct { logits: NodeId, target: Mat },
    cross_entropy: struct { logits: NodeId, labels: []const u8, probs: Mat },
};

const Node = struct {
    data: Mat,
    grad: Mat,
    has_grad: bool,
    requires_grad: bool,
    op: Op,
};

/// Arena-backed reverse-mode Tensor autograd tape supporting MLPs, CNNs, RNNs, and Batched Transformers.
/// Call `reset()` between training steps to reclaim all intermediate buffers in O(1).
pub const Tape = struct {
    backing: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    nodes: std.ArrayList(Node) = .empty,
    pool: ?*SpinPool,
    ctx: ?*Context = null,
    gpu_hook: ?GemmHook = null,
    err: ?anyerror = null,

    pub fn init(ctx: *Context) Tape {
        var t = Tape{
            .backing = ctx.allocator,
            .arena = std.heap.ArenaAllocator.init(ctx.allocator),
            .pool = ctx.poolPtr(),
            .ctx = ctx,
        };
        if (ctx.active_device == .gpu) {
            if (ctx.gpuPtr()) |vk| t.gpu_hook = vk.asGemmHook();
        }
        return t;
    }

    pub fn initRaw(backing: std.mem.Allocator, pool: ?*SpinPool) Tape {
        return .{
            .backing = backing,
            .arena = std.heap.ArenaAllocator.init(backing),
            .pool = pool,
        };
    }

    pub fn setGpuHook(self: *Tape, hook: ?GemmHook) void {
        self.gpu_hook = hook;
    }

    pub fn deinit(self: *Tape) void {
        self.nodes.deinit(self.backing);
        self.arena.deinit();
    }

    pub fn reset(self: *Tape) void {
        self.nodes.clearRetainingCapacity();
        _ = self.arena.reset(.retain_capacity);
        self.err = null;
    }

    /// Returns any deferred error captured during fluent `Var` chaining.
    pub fn check(self: *const Tape) !void {
        if (self.err) |e| return e;
    }

    pub fn wrap(self: *Tape, res: anyerror!NodeId) Var {
        if (self.err != null) return .{ .g = self, .id = 0 };
        const id = res catch |e| {
            self.err = e;
            return .{ .g = self, .id = 0 };
        };
        return .{ .g = self, .id = id };
    }

    /// Fluent input constructor returning `Var`.
    pub fn input(self: *Tape, data: Mat) Var {
        return self.wrap(self.inputNode(data));
    }

    /// Fluent parameter constructor returning `Var`.
    pub fn param(self: *Tape, p: *Param) Var {
        return self.wrap(self.paramNode(p));
    }

    /// Allocates an arena-backed zero constant leaf `Var` (reclaimed automatically on `reset()`).
    pub fn zeros(self: *Tape, shape: []const usize) Var {
        const res = blk: {
            if (self.err) |e| break :blk @as(anyerror!NodeId, e);
            const m = Mat.zeros(self.arena.allocator(), shape) catch |e| break :blk @as(anyerror!NodeId, e);
            break :blk self.inputNode(m);
        };
        return self.wrap(res);
    }

    /// Stacks a slice of equal-shape `Var`s along a new leading axis `0` (`[T, ...]`).
    pub fn stack(self: *Tape, vars: []const Var) Var {
        return self.wrap(self.stackNodes(vars));
    }

    pub fn value(self: *const Tape, id: NodeId) Mat {
        return self.nodes.items[id].data;
    }

    pub fn gradOf(self: *const Tape, id: NodeId) Mat {
        return self.nodes.items[id].grad;
    }

    pub fn scalar(self: *const Tape, id: NodeId) f32 {
        return self.nodes.items[id].data.data[0];
    }

    fn dispatchGemm(self: *Tape, dest: Mat, a: Mat, b: Mat, accumulate: bool) void {
        if (self.gpu_hook) |hook| {
            if (hook.gemm_fn(hook.ctx, dest, a, b, accumulate)) return;
        }
        if (accumulate) {
            gemm.gemmAccum(f32, dest, a, b, self.pool);
        } else {
            gemm.gemm(f32, dest, a, b, self.pool);
        }
    }

    pub fn inputNode(self: *Tape, data: Mat) !NodeId {
        if (self.err) |e| return e;
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .data = data,
            .grad = undefined,
            .has_grad = false,
            .requires_grad = false,
            .op = .leaf,
        });
        return id;
    }

    pub fn paramNode(self: *Tape, p: *Param) !NodeId {
        if (self.err) |e| return e;
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .data = p.data,
            .grad = p.grad,
            .has_grad = true,
            .requires_grad = true,
            .op = .leaf,
        });
        return id;
    }

    fn allocNode(self: *Tape, shape: []const usize, requires_grad: bool, op: Op) !NodeId {
        if (self.err) |e| return e;
        const a = self.arena.allocator();
        const data = try Mat.alloc(a, shape);
        const grad = if (requires_grad) try Mat.zeros(a, shape) else undefined;
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .data = data,
            .grad = grad,
            .has_grad = requires_grad,
            .requires_grad = requires_grad,
            .op = op,
        });
        return id;
    }

    // ------------------------------------------------------------------------
    // Linear algebra, broadcasting, and structural ops
    // ------------------------------------------------------------------------

    pub fn matmul(self: *Tape, a_id: NodeId, b_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(&.{ a.data.rows(), b.data.cols() }, req, .{ .matmul = .{ .a = a_id, .b = b_id } });
        self.dispatchGemm(self.nodes.items[id].data, a.data, b.data, false);
        return id;
    }

    /// Batched 3D (`[B, M, K] @ [B, K, N]`) or 4D (`[B, H, M, K] @ [B, H, K, N]`) matmul.
    pub fn batchedMatmul(self: *Tape, a_id: NodeId, b_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        std.debug.assert(a.data.rank == b.data.rank and a.data.rank >= 2 and a.data.rank <= 4);
        if (a.data.rank == 2) return self.matmul(a_id, b_id);

        var out_shape: [4]usize = undefined;
        const r = a.data.rank;
        for (0..r - 2) |d| out_shape[d] = @max(a.data.shape[d], b.data.shape[d]);
        out_shape[r - 2] = a.data.shape[r - 2];
        out_shape[r - 1] = b.data.shape[r - 1];

        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(out_shape[0..r], req, .{ .bmm = .{ .a = a_id, .b = b_id } });
        gemm.batchedGemm(f32, false, self.nodes.items[id].data, a.data, b.data, self.pool);
        return id;
    }

    pub fn addBias(self: *Tape, x_id: NodeId, bias_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const b = self.nodes.items[bias_id];
        const req = x.requires_grad or b.requires_grad;
        const id = try self.allocNode(x.data.dims(), req, .{ .add_bias = .{ .x = x_id, .bias = bias_id } });
        ops.addBias2d(f32, self.nodes.items[id].data, x.data, b.data);
        return id;
    }

    /// N-D broadcasted elementwise addition.
    pub fn add(self: *Tape, a_id: NodeId, b_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const bs = try Mat.broadcastShape(a.data.dims(), b.data.dims());
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(bs.shape[0..bs.rank], req, .{ .add = .{ .a = a_id, .b = b_id } });
        try ops.broadcastBinary(f32, .add, self.nodes.items[id].data, a.data, b.data);
        return id;
    }

    /// N-D broadcasted elementwise subtraction.
    pub fn sub(self: *Tape, a_id: NodeId, b_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const bs = try Mat.broadcastShape(a.data.dims(), b.data.dims());
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(bs.shape[0..bs.rank], req, .{ .sub = .{ .a = a_id, .b = b_id } });
        try ops.broadcastBinary(f32, .sub, self.nodes.items[id].data, a.data, b.data);
        return id;
    }

    /// N-D broadcasted elementwise multiplication.
    pub fn mul(self: *Tape, a_id: NodeId, b_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const a = self.nodes.items[a_id];
        const b = self.nodes.items[b_id];
        const bs = try Mat.broadcastShape(a.data.dims(), b.data.dims());
        const req = a.requires_grad or b.requires_grad;
        const id = try self.allocNode(bs.shape[0..bs.rank], req, .{ .mul = .{ .a = a_id, .b = b_id } });
        try ops.broadcastBinary(f32, .mul, self.nodes.items[id].data, a.data, b.data);
        return id;
    }

    pub fn scale(self: *Tape, x_id: NodeId, factor: f32) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .scale = .{ .x = x_id, .factor = factor } });
        ops.scaleSlice(f32, self.nodes.items[id].data.data, x.data.data, factor);
        return id;
    }

    pub fn reshape(self: *Tape, x_id: NodeId, new_shape: []const usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const reshaped = x.data.reshape(new_shape);
        const grad = if (x.requires_grad) try Mat.zeros(self.arena.allocator(), new_shape) else undefined;
        const id = self.nodes.items.len;
        try self.nodes.append(self.backing, .{
            .data = reshaped,
            .grad = grad,
            .has_grad = x.requires_grad,
            .requires_grad = x.requires_grad,
            .op = .{ .reshape = x_id },
        });
        return id;
    }

    /// Differentiable axis permutation (materializes a contiguous tensor so downstream ops stay fast).
    pub fn permute(self: *Tape, x_id: NodeId, order: []const usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const view = x.data.permute(order);
        var ord_arr: [max_rank]usize = .{ 0, 1, 2, 3, 4, 5 };
        for (order, 0..) |ax, i| ord_arr[i] = ax;
        const id = try self.allocNode(view.dims(), x.requires_grad, .{
            .permute = .{ .x = x_id, .order = ord_arr, .rank = order.len },
        });
        self.nodes.items[id].data.copyFrom(view);
        return id;
    }

    pub fn sliceCols(self: *Tape, x_id: NodeId, start: usize, len: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.data.rank == 2 and x.data.isContiguous() and start + len <= x.data.cols());
        const n = x.data.rows();
        const id = try self.allocNode(&.{ n, len }, x.requires_grad, .{
            .slice_cols = .{ .x = x_id, .start = start, .len = len },
        });
        const out = self.nodes.items[id].data;
        for (0..n) |i| @memcpy(out.rowSlice(i), x.data.rowSlice(i)[start .. start + len]);
        return id;
    }

    pub fn sliceAxis0(self: *Tape, x_id: NodeId, start: usize, len: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.data.isContiguous() and start + len <= x.data.shape[0]);
        var out_shape = x.data.shape;
        out_shape[0] = len;
        const stride0 = x.data.strides[0];
        const id = try self.allocNode(out_shape[0..x.data.rank], x.requires_grad, .{
            .slice_axis0 = .{ .x = x_id, .start = start, .len = len },
        });
        const out = self.nodes.items[id].data;
        @memcpy(out.data, x.data.data[start * stride0 .. (start + len) * stride0]);
        return id;
    }

    pub fn stackNodes(self: *Tape, vars: []const Var) !NodeId {
        if (self.err) |e| return e;
        std.debug.assert(vars.len > 0);
        const first = self.nodes.items[vars[0].id];
        std.debug.assert(first.data.rank < max_rank and first.data.isContiguous());
        const elem_n = first.data.numel();
        var out_shape: [max_rank]usize = .{ 1, 1, 1, 1, 1, 1 };
        out_shape[0] = vars.len;
        for (0..first.data.rank) |d| out_shape[d + 1] = first.data.shape[d];

        const xs = try self.arena.allocator().alloc(NodeId, vars.len);
        var req = false;
        for (vars, 0..) |v, i| {
            xs[i] = v.id;
            if (self.nodes.items[v.id].requires_grad) req = true;
        }
        const id = try self.allocNode(out_shape[0 .. first.data.rank + 1], req, .{
            .stack_vars = .{ .xs = xs },
        });
        const out = self.nodes.items[id].data;
        for (xs, 0..) |nid, i| {
            @memcpy(out.data[i * elem_n .. (i + 1) * elem_n], self.nodes.items[nid].data.data[0..elem_n]);
        }
        return id;
    }

    // ------------------------------------------------------------------------
    // Activations & Regularization
    // ------------------------------------------------------------------------

    pub fn relu(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .relu = x_id });
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| o.* = @max(0.0, v);
        return id;
    }

    pub fn leakyRelu(self: *Tape, x_id: NodeId, alpha: f32) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .leaky_relu = .{ .x = x_id, .alpha = alpha } });
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| o.* = if (v > 0.0) v else alpha * v;
        return id;
    }

    pub fn gelu(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .gelu = x_id });
        const k: f32 = @sqrt(2.0 / std.math.pi);
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| {
            o.* = 0.5 * v * (1.0 + std.math.tanh(k * (v + 0.044715 * v * v * v)));
        }
        return id;
    }

    pub fn silu(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .silu = x_id });
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| {
            o.* = v / (1.0 + @exp(-v));
        }
        return id;
    }

    pub fn sigmoid(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .sigmoid = x_id });
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| o.* = 1.0 / (1.0 + @exp(-v));
        return id;
    }

    pub fn tanh(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .tanh = x_id });
        for (x.data.data, self.nodes.items[id].data.data) |v, *o| o.* = std.math.tanh(v);
        return id;
    }

    pub fn softmax(self: *Tape, x_id: NodeId) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.data.rank == 2 and x.data.isContiguous());
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .softmax = x_id });
        const out = self.nodes.items[id].data;
        for (0..x.data.rows()) |i| ops.softmaxRow(f32, out.rowSlice(i), x.data.rowSlice(i));
        return id;
    }

    pub fn dropout(self: *Tape, x_id: NodeId, p: f32, training: bool, rng: std.Random) !NodeId {
        if (self.err) |e| return e;
        if (!training or p <= 0.0) return x_id;
        std.debug.assert(p < 1.0);
        const x = self.nodes.items[x_id];
        const mask = try self.arena.allocator().alloc(f32, x.data.numel());
        const inv_keep = 1.0 / (1.0 - p);
        const id = try self.allocNode(x.data.dims(), x.requires_grad, .{ .dropout = .{ .x = x_id, .mask = mask, .inv_keep = inv_keep } });
        for (x.data.data, mask, self.nodes.items[id].data.data) |v, *m, *o| {
            const keep: f32 = if (rng.float(f32) >= p) 1.0 else 0.0;
            m.* = keep;
            o.* = v * keep * inv_keep;
        }
        return id;
    }

    // ------------------------------------------------------------------------
    // Normalization & Embeddings
    // ------------------------------------------------------------------------

    pub fn layerNorm(self: *Tape, x_id: NodeId, gamma_id: NodeId, beta_id: NodeId, eps: f32) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const g = self.nodes.items[gamma_id];
        const b = self.nodes.items[beta_id];
        std.debug.assert(x.data.rank == 2 and g.data.rank == 1 and b.data.rank == 1);
        const n = x.data.rows();
        const d = x.data.cols();

        const a = self.arena.allocator();
        const x_hat = try Mat.alloc(a, &.{ n, d });
        const inv_std = try a.alloc(f32, n);

        const req = x.requires_grad or g.requires_grad or b.requires_grad;
        const id = try self.allocNode(&.{ n, d }, req, .{
            .layer_norm = .{ .x = x_id, .gamma = gamma_id, .beta = beta_id, .x_hat = x_hat, .inv_std = inv_std },
        });
        const out = self.nodes.items[id].data;
        const df: f32 = @floatFromInt(d);

        for (0..n) |i| {
            const row = x.data.rowSlice(i);
            const mean_v = ops.sumSlice(f32, row) / df;
            var var_sum: f32 = 0;
            for (row) |v| {
                const diff = v - mean_v;
                var_sum += diff * diff;
            }
            const istd = 1.0 / @sqrt(var_sum / df + eps);
            inv_std[i] = istd;
            const xh_row = x_hat.rowSlice(i);
            const o_row = out.rowSlice(i);
            for (0..d) |j| {
                const xh = (row[j] - mean_v) * istd;
                xh_row[j] = xh;
                o_row[j] = xh * g.data.data[j] + b.data.data[j];
            }
        }
        return id;
    }

    pub fn rmsNorm(self: *Tape, x_id: NodeId, gamma_id: NodeId, eps: f32) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const g = self.nodes.items[gamma_id];
        std.debug.assert(x.data.rank == 2 and g.data.rank == 1 and g.data.shape[0] == x.data.cols());

        const n = x.data.rows();
        const d = x.data.cols();
        const inv_rms = try self.arena.allocator().alloc(f32, n);
        const req = x.requires_grad or g.requires_grad;
        const id = try self.allocNode(&.{ n, d }, req, .{
            .rms_norm = .{ .x = x_id, .gamma = gamma_id, .inv_rms = inv_rms },
        });
        const out = self.nodes.items[id].data;
        const df: f32 = @floatFromInt(d);

        for (0..n) |i| {
            const row = x.data.rowSlice(i);
            const irms = 1.0 / @sqrt(ops.dot(f32, row, row) / df + eps);
            inv_rms[i] = irms;
            const o_row = out.rowSlice(i);
            for (0..d) |j| o_row[j] = row[j] * irms * g.data.data[j];
        }
        return id;
    }

    /// 2D Batch Normalization over `[N, C, H, W]` with running statistics update during training.
    pub fn batchNorm2d(
        self: *Tape,
        x_id: NodeId,
        gamma_id: NodeId,
        beta_id: NodeId,
        running_mean: []f32,
        running_var: []f32,
        eps: f32,
        momentum: f32,
        training: bool,
    ) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const g = self.nodes.items[gamma_id];
        const b = self.nodes.items[beta_id];
        std.debug.assert(x.data.rank == 4);
        const n = x.data.shape[0];
        const c = x.data.shape[1];
        const h = x.data.shape[2];
        const w = x.data.shape[3];
        const m_f: f32 = @floatFromInt(n * h * w);

        const a = self.arena.allocator();
        const x_hat = try Mat.alloc(a, &.{ n, c, h, w });
        const inv_std = try a.alloc(f32, c);

        const req = x.requires_grad or g.requires_grad or b.requires_grad;
        const id = try self.allocNode(&.{ n, c, h, w }, req, .{
            .batch_norm2d = .{ .x = x_id, .gamma = gamma_id, .beta = beta_id, .x_hat = x_hat, .inv_std = inv_std, .training = training },
        });
        const out = self.nodes.items[id].data;

        for (0..c) |ci| {
            var mean_c: f32 = running_mean[ci];
            var var_c: f32 = running_var[ci];
            if (training) {
                var sum: f32 = 0;
                for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                    sum += x.data.get4(ni, ci, hi, wi);
                };
                mean_c = sum / m_f;
                var vs: f32 = 0;
                for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                    const diff = x.data.get4(ni, ci, hi, wi) - mean_c;
                    vs += diff * diff;
                };
                var_c = vs / m_f;
                running_mean[ci] = (1.0 - momentum) * running_mean[ci] + momentum * mean_c;
                running_var[ci] = (1.0 - momentum) * running_var[ci] + momentum * var_c;
            }
            const istd = 1.0 / @sqrt(var_c + eps);
            inv_std[ci] = istd;
            const gc = g.data.data[ci];
            const bc = b.data.data[ci];
            for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                const xh = (x.data.get4(ni, ci, hi, wi) - mean_c) * istd;
                x_hat.at4(ni, ci, hi, wi).* = xh;
                out.at4(ni, ci, hi, wi).* = xh * gc + bc;
            };
        }
        return id;
    }

    pub fn embedding(self: *Tape, table_id: NodeId, ids: []const u32) !NodeId {
        if (self.err) |e| return e;
        const table = self.nodes.items[table_id];
        std.debug.assert(table.data.rank == 2 and table.data.isContiguous());
        const d = table.data.cols();
        const id = try self.allocNode(&.{ ids.len, d }, table.requires_grad, .{
            .embedding = .{ .table = table_id, .ids = ids },
        });
        const out = self.nodes.items[id].data;
        for (ids, 0..) |tok, i| @memcpy(out.rowSlice(i), table.data.rowSlice(tok));
        return id;
    }

    /// Variable-length pooled embedding lookup (`sum`, `mean`, or `max`) over `(ids, offsets)` -> `[offsets.len, D]`.
    pub fn embeddingBag(self: *Tape, table_id: NodeId, ids: []const u32, offsets: []const u32, mode: BagMode) !NodeId {
        if (self.err) |e| return e;
        const table = self.nodes.items[table_id];
        std.debug.assert(table.data.rank == 2 and table.data.isContiguous() and offsets.len > 0);
        const d = table.data.cols();
        const num_bags = offsets.len;

        const argmax: []u32 = if (mode == .max)
            try self.arena.allocator().alloc(u32, num_bags * d)
        else
            &.{};

        const id = try self.allocNode(&.{ num_bags, d }, table.requires_grad, .{
            .embedding_bag = .{ .table = table_id, .ids = ids, .offsets = offsets, .mode = mode, .argmax = argmax },
        });
        const out = self.nodes.items[id].data;

        for (0..num_bags) |b| {
            const start: usize = offsets[b];
            const end: usize = if (b + 1 < num_bags) offsets[b + 1] else ids.len;
            const dst = out.rowSlice(b);
            if (start >= end) {
                @memset(dst, 0);
                continue;
            }
            switch (mode) {
                .sum, .mean => {
                    @memset(dst, 0);
                    for (start..end) |pos| ops.axpy(f32, 1.0, table.data.rowSlice(ids[pos]), dst);
                    if (mode == .mean) {
                        const inv: f32 = 1.0 / @as(f32, @floatFromInt(end - start));
                        ops.scaleSlice(f32, dst, dst, inv);
                    }
                },
                .max => {
                    const first_tok = ids[start];
                    @memcpy(dst, table.data.rowSlice(first_tok));
                    for (0..d) |j| argmax[b * d + j] = first_tok;
                    for (start + 1..end) |pos| {
                        const tok = ids[pos];
                        const src = table.data.rowSlice(tok);
                        for (0..d) |j| {
                            if (src[j] > dst[j]) {
                                dst[j] = src[j];
                                argmax[b * d + j] = tok;
                            }
                        }
                    }
                },
            }
        }
        return id;
    }

    // ------------------------------------------------------------------------
    // CNNs: Conv1d, Conv2d, ConvTranspose2d, MaxPool2d, AvgPool2d
    // ------------------------------------------------------------------------

    /// 1D Convolution over `[N, C_in, L]` with weight `[C_out, C_in, K]`, optional `bias: [C_out]`,
    /// supporting arbitrary `stride`, `padding`, and `dilation` via GEMM-backed 1D im2col.
    pub fn conv1d(self: *Tape, x_id: NodeId, weight_id: NodeId, bias_id: ?NodeId, stride: usize, padding: usize, dilation: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[weight_id];
        std.debug.assert(x.data.rank == 3 and w.data.rank == 3);
        const n = x.data.shape[0];
        const c_in = x.data.shape[1];
        const len_in = x.data.shape[2];
        const c_out = w.data.shape[0];
        const k = w.data.shape[2];
        const eff_k = dilation * (k - 1) + 1;
        const out_l = (len_in + 2 * padding - eff_k) / stride + 1;
        const col_k = c_in * k;

        const cols = try Mat.zeros(self.arena.allocator(), &.{ n * out_l, col_k });
        for (0..n) |ni| {
            for (0..out_l) |ol| {
                const row = cols.rowSlice(ni * out_l + ol);
                var col_i: usize = 0;
                for (0..c_in) |ci| {
                    for (0..k) |fk| {
                        const il_s: isize = @as(isize, @intCast(ol * stride + fk * dilation)) - @as(isize, @intCast(padding));
                        if (il_s >= 0 and il_s < @as(isize, @intCast(len_in))) {
                            row[col_i] = x.data.get3(ni, ci, @intCast(il_s));
                        }
                        col_i += 1;
                    }
                }
            }
        }

        const gemm_out = try Mat.alloc(self.arena.allocator(), &.{ n * out_l, c_out });
        const w_2d = w.data.reshape(&.{ c_out, col_k });
        self.dispatchGemm(gemm_out, cols, w_2d.transpose2d(), false);

        const req = x.requires_grad or w.requires_grad or (if (bias_id) |bid| self.nodes.items[bid].requires_grad else false);
        const id = try self.allocNode(&.{ n, c_out, out_l }, req, .{
            .conv1d = .{ .x = x_id, .weight = weight_id, .bias = bias_id, .cols = cols, .k = k, .stride = stride, .padding = padding, .dilation = dilation },
        });
        const out = self.nodes.items[id].data;
        const b_data = if (bias_id) |bid| self.nodes.items[bid].data.data else null;

        for (0..n) |ni| for (0..out_l) |ol| {
            const src = gemm_out.rowSlice(ni * out_l + ol);
            for (0..c_out) |co| {
                out.at3(ni, co, ol).* = src[co] + (if (b_data) |bd| bd[co] else 0.0);
            }
        };
        return id;
    }

    pub fn conv2d(self: *Tape, x_id: NodeId, weight_id: NodeId, bias_id: ?NodeId, stride: usize, padding: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[weight_id];
        std.debug.assert(x.data.rank == 4 and w.data.rank == 4);
        const n = x.data.shape[0];
        const c_in = x.data.shape[1];
        const h = x.data.shape[2];
        const w_in = x.data.shape[3];
        const c_out = w.data.shape[0];
        const kh = w.data.shape[2];
        const kw = w.data.shape[3];

        const out_h = (h + 2 * padding - kh) / stride + 1;
        const out_w = (w_in + 2 * padding - kw) / stride + 1;
        const req = x.requires_grad or w.requires_grad or (if (bias_id) |bid| self.nodes.items[bid].requires_grad else false);

        // Winograd F(2x2, 3x3) fast path (2.25x fewer FLOPs!) for inference stride-1 3x3 convolutions
        if (!req and kh == 3 and kw == 3 and stride == 1 and out_h >= 4 and out_w >= 4 and c_in * c_out >= 16) {
            const id = try self.allocNode(&.{ n, c_out, out_h, out_w }, false, .leaf);
            const b_data = if (bias_id) |bid| self.nodes.items[bid].data.data else null;
            try winograd.conv2d3x3(self.arena.allocator(), self.nodes.items[id].data, x.data, w.data, b_data, padding, self.pool);
            return id;
        }

        const col_k = c_in * kh * kw;
        const spatial = out_h * out_w;

        const cols = try Mat.zeros(self.arena.allocator(), &.{ n * spatial, col_k });
        for (0..n) |ni| {
            for (0..out_h) |oh| {
                for (0..out_w) |ow| {
                    const row = cols.rowSlice(ni * spatial + oh * out_w + ow);
                    var col_i: usize = 0;
                    for (0..c_in) |ci| {
                        for (0..kh) |fh| {
                            const ih_s: isize = @as(isize, @intCast(oh * stride + fh)) - @as(isize, @intCast(padding));
                            for (0..kw) |fw| {
                                const iw_s: isize = @as(isize, @intCast(ow * stride + fw)) - @as(isize, @intCast(padding));
                                if (ih_s >= 0 and ih_s < @as(isize, @intCast(h)) and iw_s >= 0 and iw_s < @as(isize, @intCast(w_in))) {
                                    row[col_i] = x.data.get4(ni, ci, @intCast(ih_s), @intCast(iw_s));
                                }
                                col_i += 1;
                            }
                        }
                    }
                }
            }
        }

        const gemm_out = try Mat.alloc(self.arena.allocator(), &.{ n * spatial, c_out });
        const w_2d = w.data.reshape(&.{ c_out, col_k });
        self.dispatchGemm(gemm_out, cols, w_2d.transpose2d(), false);

        const id = try self.allocNode(&.{ n, c_out, out_h, out_w }, req, .{
            .conv2d = .{ .x = x_id, .weight = weight_id, .bias = bias_id, .cols = cols, .kh = kh, .kw = kw, .stride = stride, .padding = padding },
        });
        const out = self.nodes.items[id].data;
        const b_data = if (bias_id) |bid| self.nodes.items[bid].data.data else null;

        for (0..n) |ni| for (0..out_h) |oh| for (0..out_w) |ow| {
            const src = gemm_out.rowSlice(ni * spatial + oh * out_w + ow);
            for (0..c_out) |co| {
                out.at4(ni, co, oh, ow).* = src[co] + (if (b_data) |bd| bd[co] else 0.0);
            }
        };
        return id;
    }

    /// 2D Transposed Convolution (upsampling / decoder):
    /// `x: [N, C_in, H, W]`, `weight: [C_in, C_out, kH, kW]`, optional `bias: [C_out]`.
    pub fn convTranspose2d(self: *Tape, x_id: NodeId, weight_id: NodeId, bias_id: ?NodeId, stride: usize, padding: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        const w = self.nodes.items[weight_id];
        std.debug.assert(x.data.rank == 4 and w.data.rank == 4);
        const n = x.data.shape[0];
        const c_in = x.data.shape[1];
        const h = x.data.shape[2];
        const w_in = x.data.shape[3];
        std.debug.assert(w.data.shape[0] == c_in);
        const c_out = w.data.shape[1];
        const kh = w.data.shape[2];
        const kw = w.data.shape[3];

        const out_h = (h - 1) * stride + kh - 2 * padding;
        const out_w = (w_in - 1) * stride + kw - 2 * padding;

        const req = x.requires_grad or w.requires_grad or (if (bias_id) |bid| self.nodes.items[bid].requires_grad else false);
        const id = try self.allocNode(&.{ n, c_out, out_h, out_w }, req, .{
            .conv_transpose2d = .{ .x = x_id, .weight = weight_id, .bias = bias_id, .kh = kh, .kw = kw, .stride = stride, .padding = padding },
        });
        const out = self.nodes.items[id].data;
        out.fill(0);

        if (bias_id) |bid| {
            const bd = self.nodes.items[bid].data.data;
            for (0..n) |ni| for (0..c_out) |co| for (0..out_h) |oh| for (0..out_w) |ow| {
                out.at4(ni, co, oh, ow).* = bd[co];
            };
        }

        for (0..n) |ni| for (0..c_in) |ci| for (0..h) |ih| for (0..w_in) |iw| {
            const xv = x.data.get4(ni, ci, ih, iw);
            for (0..c_out) |co| for (0..kh) |fh| {
                const oh_s: isize = @as(isize, @intCast(ih * stride + fh)) - @as(isize, @intCast(padding));
                if (oh_s < 0 or oh_s >= @as(isize, @intCast(out_h))) continue;
                for (0..kw) |fw| {
                    const ow_s: isize = @as(isize, @intCast(iw * stride + fw)) - @as(isize, @intCast(padding));
                    if (ow_s < 0 or ow_s >= @as(isize, @intCast(out_w))) continue;
                    out.at4(ni, co, @intCast(oh_s), @intCast(ow_s)).* += xv * w.data.get4(ci, co, fh, fw);
                }
            };
        };
        return id;
    }

    pub fn maxPool2d(self: *Tape, x_id: NodeId, kernel_size: usize, stride: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.data.rank == 4);
        const n = x.data.shape[0];
        const c = x.data.shape[1];
        const h = x.data.shape[2];
        const w = x.data.shape[3];
        const out_h = (h - kernel_size) / stride + 1;
        const out_w = (w - kernel_size) / stride + 1;

        const argmax = try self.arena.allocator().alloc(usize, n * c * out_h * out_w);
        const id = try self.allocNode(&.{ n, c, out_h, out_w }, x.requires_grad, .{
            .max_pool2d = .{ .x = x_id, .argmax = argmax },
        });
        const out = self.nodes.items[id].data;

        var out_flat: usize = 0;
        for (0..n) |ni| for (0..c) |ci| for (0..out_h) |oh| for (0..out_w) |ow| {
            var best_v: f32 = -std.math.inf(f32);
            var best_idx: usize = 0;
            for (0..kernel_size) |kh| for (0..kernel_size) |kw| {
                const flat_in = ((ni * c + ci) * h + (oh * stride + kh)) * w + (ow * stride + kw);
                const v = x.data.data[flat_in];
                if (v > best_v) {
                    best_v = v;
                    best_idx = flat_in;
                }
            };
            out.data[out_flat] = best_v;
            argmax[out_flat] = best_idx;
            out_flat += 1;
        };
        return id;
    }

    pub fn avgPool2d(self: *Tape, x_id: NodeId, kernel_size: usize, stride: usize) !NodeId {
        if (self.err) |e| return e;
        const x = self.nodes.items[x_id];
        std.debug.assert(x.data.rank == 4);
        const n = x.data.shape[0];
        const c = x.data.shape[1];
        const h = x.data.shape[2];
        const w = x.data.shape[3];
        const out_h = (h - kernel_size) / stride + 1;
        const out_w = (w - kernel_size) / stride + 1;
        const inv_area: f32 = 1.0 / @as(f32, @floatFromInt(kernel_size * kernel_size));

        const id = try self.allocNode(&.{ n, c, out_h, out_w }, x.requires_grad, .{
            .avg_pool2d = .{ .x = x_id, .kernel_size = kernel_size, .stride = stride },
        });
        const out = self.nodes.items[id].data;

        for (0..n) |ni| for (0..c) |ci| for (0..out_h) |oh| for (0..out_w) |ow| {
            var sum: f32 = 0;
            for (0..kernel_size) |kh| for (0..kernel_size) |kw| {
                sum += x.data.get4(ni, ci, oh * stride + kh, ow * stride + kw);
            };
            out.at4(ni, ci, oh, ow).* = sum * inv_area;
        };
        return id;
    }

    // ------------------------------------------------------------------------
    // Transformers: Batched 3D `[H, T, D]` or 4D `[B, H, T, D]` Scaled Dot-Product Attention
    // ------------------------------------------------------------------------

    pub fn scaledDotProductAttention(self: *Tape, q_id: NodeId, k_id: NodeId, v_id: NodeId, causal: bool) !NodeId {
        if (self.err) |e| return e;
        const q = self.nodes.items[q_id];
        const k = self.nodes.items[k_id];
        const v = self.nodes.items[v_id];
        const r = q.data.rank;
        std.debug.assert((r == 3 or r == 4) and k.data.rank == r and v.data.rank == r);

        const total_heads: usize = if (r == 3) q.data.shape[0] else q.data.shape[0] * q.data.shape[1];
        const seq_q = q.data.shape[r - 2];
        const seq_kv = k.data.shape[r - 2];
        const dk = q.data.shape[r - 1];
        const dv = v.data.shape[r - 1];
        std.debug.assert(k.data.shape[r - 1] == dk and v.data.shape[r - 2] == seq_kv);

        var out_shape = q.data.shape;
        out_shape[r - 1] = dv;

        const a = self.arena.allocator();
        const probs = try Mat.alloc(a, &.{ total_heads, seq_q, seq_kv });
        const scale_val: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));

        const req = q.requires_grad or k.requires_grad or v.requires_grad;
        const id = try self.allocNode(out_shape[0..r], req, .{
            .sdpa = .{ .q = q_id, .k = k_id, .v = v_id, .probs = probs, .scale_val = scale_val },
        });
        const out = self.nodes.items[id].data;

        for (0..total_heads) |h| {
            const q_h = Mat.fromSlice(&.{ seq_q, dk }, q.data.data[h * seq_q * dk .. (h + 1) * seq_q * dk]);
            const k_h = Mat.fromSlice(&.{ seq_kv, dk }, k.data.data[h * seq_kv * dk .. (h + 1) * seq_kv * dk]);
            const v_h = Mat.fromSlice(&.{ seq_kv, dv }, v.data.data[h * seq_kv * dv .. (h + 1) * seq_kv * dv]);
            const p_h = Mat.fromSlice(&.{ seq_q, seq_kv }, probs.data[h * seq_q * seq_kv .. (h + 1) * seq_q * seq_kv]);
            const o_h = Mat.fromSlice(&.{ seq_q, dv }, out.data[h * seq_q * dv .. (h + 1) * seq_q * dv]);

            self.dispatchGemm(p_h, q_h, k_h.transpose2d(), false);
            for (0..seq_q) |i| {
                const row = p_h.rowSlice(i);
                for (0..seq_kv) |j| row[j] = if (causal and j > i) -1e9 else row[j] * scale_val;
                ops.softmaxRow(f32, row, row);
            }
            self.dispatchGemm(o_h, p_h, v_h, false);
        }
        return id;
    }

    // ------------------------------------------------------------------------
    // Losses
    // ------------------------------------------------------------------------

    pub fn mseLoss(self: *Tape, pred_id: NodeId, target: Mat) !NodeId {
        if (self.err) |e| return e;
        const pred = self.nodes.items[pred_id];
        std.debug.assert(pred.data.numel() == target.numel());
        const id = try self.allocNode(&.{1}, pred.requires_grad, .{ .mse_loss = .{ .pred = pred_id, .target = target } });
        self.nodes.items[id].data.data[0] = ops.sqDist(f32, pred.data.data, target.data) / @as(f32, @floatFromInt(pred.data.numel()));
        return id;
    }

    pub fn huberLoss(self: *Tape, pred_id: NodeId, target: Mat, delta: f32) !NodeId {
        if (self.err) |e| return e;
        const pred = self.nodes.items[pred_id];
        std.debug.assert(pred.data.numel() == target.numel());
        const id = try self.allocNode(&.{1}, pred.requires_grad, .{ .huber_loss = .{ .pred = pred_id, .target = target, .delta = delta } });
        var total: f32 = 0;
        for (pred.data.data, target.data) |pv, tv| {
            const diff = @abs(pv - tv);
            total += if (diff <= delta) 0.5 * diff * diff else delta * (diff - 0.5 * delta);
        }
        self.nodes.items[id].data.data[0] = total / @as(f32, @floatFromInt(pred.data.numel()));
        return id;
    }

    pub fn bceWithLogitsLoss(self: *Tape, logits_id: NodeId, target: Mat) !NodeId {
        if (self.err) |e| return e;
        const logits = self.nodes.items[logits_id];
        std.debug.assert(logits.data.numel() == target.numel());
        const id = try self.allocNode(&.{1}, logits.requires_grad, .{ .bce_with_logits = .{ .logits = logits_id, .target = target } });
        var total: f32 = 0;
        for (logits.data.data, target.data) |z, y| total += @max(z, 0.0) - z * y + @log(1.0 + @exp(-@abs(z)));
        self.nodes.items[id].data.data[0] = total / @as(f32, @floatFromInt(logits.data.numel()));
        return id;
    }

    pub fn crossEntropyLoss(self: *Tape, logits_id: NodeId, labels: []const u8) !NodeId {
        if (self.err) |e| return e;
        const logits = self.nodes.items[logits_id];
        std.debug.assert(logits.data.rank == 2 and logits.data.rows() == labels.len);
        const batch = logits.data.rows();
        const classes = logits.data.cols();
        const probs = try Mat.alloc(self.arena.allocator(), &.{ batch, classes });

        var total_loss: f32 = 0;
        for (0..batch) |i| {
            ops.softmaxRow(f32, probs.rowSlice(i), logits.data.rowSlice(i));
            total_loss += -@log(@max(probs.rowSlice(i)[labels[i]], 1e-7));
        }

        const id = try self.allocNode(&.{1}, logits.requires_grad, .{
            .cross_entropy = .{ .logits = logits_id, .labels = labels, .probs = probs },
        });
        self.nodes.items[id].data.data[0] = total_loss / @as(f32, @floatFromInt(batch));
        return id;
    }

    // ------------------------------------------------------------------------
    // Un-broadcasting gradient helper & Reverse-Mode Backpropagation
    // ------------------------------------------------------------------------

    fn accumBroadcastGrad(dst_grad: Mat, src_grad: Mat, scale_sign: f32) void {
        if (dst_grad.sameShape(src_grad) and dst_grad.isContiguous() and src_grad.isContiguous()) {
            ops.axpy(f32, scale_sign, src_grad.data, dst_grad.data);
            return;
        }
        const bc = dst_grad.broadcastTo(src_grad.dims()) catch unreachable;
        var coords = [_]usize{ 0, 0, 0, 0, 0, 0 };
        const c = coords[0..src_grad.rank];
        for (0..src_grad.numel()) |_| {
            dst_grad.data[bc.offsetOf(c)] += scale_sign * src_grad.data[src_grad.offsetOf(c)];
            Mat.advanceCoords(src_grad.dims(), c);
        }
    }

    fn accumBroadcastMulGrad(dst_grad: Mat, out_grad: Mat, other_data: Mat) void {
        if (dst_grad.sameShape(out_grad) and other_data.sameShape(out_grad) and dst_grad.isContiguous()) {
            for (dst_grad.data, out_grad.data, other_data.data) |*dg, og, ov| dg.* += og * ov;
            return;
        }
        const dst_bc = dst_grad.broadcastTo(out_grad.dims()) catch unreachable;
        const oth_bc = other_data.broadcastTo(out_grad.dims()) catch unreachable;
        var coords = [_]usize{ 0, 0, 0, 0, 0, 0 };
        const c = coords[0..out_grad.rank];
        for (0..out_grad.numel()) |_| {
            dst_grad.data[dst_bc.offsetOf(c)] += out_grad.data[out_grad.offsetOf(c)] * other_data.data[oth_bc.offsetOf(c)];
            Mat.advanceCoords(out_grad.dims(), c);
        }
    }

    /// Checks deferred tape errors and runs reverse-mode backpropagation from scalar `loss`.
    pub fn backward(self: *Tape, loss: Var) !void {
        try self.check();
        self.backwardNode(loss.id);
    }

    pub fn backwardNode(self: *Tape, loss_id: NodeId) void {
        const nodes = self.nodes.items;
        std.debug.assert(nodes[loss_id].requires_grad and nodes[loss_id].data.numel() == 1);
        nodes[loss_id].grad.data[0] = 1.0;

        var idx: usize = loss_id + 1;
        while (idx > 0) {
            idx -= 1;
            const node = nodes[idx];
            if (!node.requires_grad) continue;

            switch (node.op) {
                .leaf => {},
                .matmul => |op| {
                    const a = nodes[op.a];
                    const b = nodes[op.b];
                    if (a.requires_grad) self.dispatchGemm(a.grad, node.grad, b.data.transpose2d(), true);
                    if (b.requires_grad) self.dispatchGemm(b.grad, a.data.transpose2d(), node.grad, true);
                },
                .bmm => |op| {
                    const a = nodes[op.a];
                    const b = nodes[op.b];
                    const r = node.data.rank;
                    var swap_last: [4]usize = .{ 0, 1, 2, 3 };
                    swap_last[r - 2] = r - 1;
                    swap_last[r - 1] = r - 2;
                    if (a.requires_grad) gemm.batchedGemm(f32, true, a.grad, node.grad, b.data.permute(swap_last[0..r]), self.pool);
                    if (b.requires_grad) gemm.batchedGemm(f32, true, b.grad, a.data.permute(swap_last[0..r]), node.grad, self.pool);
                },
                .add_bias => |op| {
                    const x = nodes[op.x];
                    const b = nodes[op.bias];
                    if (x.requires_grad) ops.axpy(f32, 1.0, node.grad.data, x.grad.data);
                    if (b.requires_grad) {
                        for (0..node.grad.rows()) |i| ops.axpy(f32, 1.0, node.grad.rowSlice(i), b.grad.data);
                    }
                },
                .add => |op| {
                    if (nodes[op.a].requires_grad) accumBroadcastGrad(nodes[op.a].grad, node.grad, 1.0);
                    if (nodes[op.b].requires_grad) accumBroadcastGrad(nodes[op.b].grad, node.grad, 1.0);
                },
                .sub => |op| {
                    if (nodes[op.a].requires_grad) accumBroadcastGrad(nodes[op.a].grad, node.grad, 1.0);
                    if (nodes[op.b].requires_grad) accumBroadcastGrad(nodes[op.b].grad, node.grad, -1.0);
                },
                .mul => |op| {
                    const a = nodes[op.a];
                    const b = nodes[op.b];
                    if (a.requires_grad) accumBroadcastMulGrad(a.grad, node.grad, b.data);
                    if (b.requires_grad) accumBroadcastMulGrad(b.grad, node.grad, a.data);
                },
                .scale => |op| {
                    if (nodes[op.x].requires_grad) ops.axpy(f32, op.factor, node.grad.data, nodes[op.x].grad.data);
                },
                .reshape => |x_id| {
                    if (nodes[x_id].requires_grad) ops.axpy(f32, 1.0, node.grad.data, nodes[x_id].grad.data);
                },
                .permute => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        var inv: [max_rank]usize = .{ 0, 1, 2, 3, 4, 5 };
                        for (0..op.rank) |i| inv[op.order[i]] = i;
                        const view = node.grad.permute(inv[0..op.rank]);
                        var coords = [_]usize{ 0, 0, 0, 0, 0, 0 };
                        const c = coords[0..op.rank];
                        for (0..x.grad.numel()) |_| {
                            x.grad.data[x.grad.offsetOf(c)] += view.data[view.offsetOf(c)];
                            Mat.advanceCoords(x.grad.dims(), c);
                        }
                    }
                },
                .slice_cols => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        for (0..x.data.rows()) |i| {
                            ops.axpy(f32, 1.0, node.grad.rowSlice(i), x.grad.rowSlice(i)[op.start .. op.start + op.len]);
                        }
                    }
                },
                .slice_axis0 => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        const stride0 = x.data.strides[0];
                        ops.axpy(f32, 1.0, node.grad.data, x.grad.data[op.start * stride0 .. (op.start + op.len) * stride0]);
                    }
                },
                .stack_vars => |op| {
                    const elem_n = node.data.numel() / op.xs.len;
                    for (op.xs, 0..) |nid, i| {
                        if (nodes[nid].requires_grad) {
                            ops.axpy(f32, 1.0, node.grad.data[i * elem_n .. (i + 1) * elem_n], nodes[nid].grad.data[0..elem_n]);
                        }
                    }
                },
                .relu => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, node.data.data) |*gx, go, y| {
                            if (y > 0.0) gx.* += go;
                        }
                    }
                },
                .leaky_relu => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, x.data.data) |*gx, go, xv| {
                            gx.* += if (xv > 0.0) go else op.alpha * go;
                        }
                    }
                },
                .gelu => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        const k: f32 = @sqrt(2.0 / std.math.pi);
                        for (x.grad.data, node.grad.data, x.data.data) |*gx, go, xv| {
                            const x2 = xv * xv;
                            const t = std.math.tanh(k * (xv + 0.044715 * x2 * xv));
                            const deriv = 0.5 * (1.0 + t) + 0.5 * xv * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x2);
                            gx.* += go * deriv;
                        }
                    }
                },
                .silu => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, x.data.data) |*gx, go, xv| {
                            const s = 1.0 / (1.0 + @exp(-xv));
                            gx.* += go * s * (1.0 + xv * (1.0 - s));
                        }
                    }
                },
                .sigmoid => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, node.data.data) |*gx, go, y| gx.* += go * y * (1.0 - y);
                    }
                },
                .tanh => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, node.data.data) |*gx, go, y| gx.* += go * (1.0 - y * y);
                    }
                },
                .softmax => |x_id| {
                    const x = nodes[x_id];
                    if (x.requires_grad) {
                        for (0..node.data.rows()) |i| {
                            const y_row = node.data.rowSlice(i);
                            const dy_row = node.grad.rowSlice(i);
                            const dx_row = x.grad.rowSlice(i);
                            const d = ops.dot(f32, y_row, dy_row);
                            for (0..y_row.len) |j| dx_row[j] += y_row[j] * (dy_row[j] - d);
                        }
                    }
                },
                .dropout => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        for (x.grad.data, node.grad.data, op.mask) |*gx, go, m| gx.* += go * m * op.inv_keep;
                    }
                },
                .layer_norm => |op| {
                    const x = nodes[op.x];
                    const g = nodes[op.gamma];
                    const b = nodes[op.beta];
                    const n = x.data.rows();
                    const d = x.data.cols();
                    const df: f32 = @floatFromInt(d);
                    for (0..n) |i| {
                        const dy = node.grad.rowSlice(i);
                        const xh = op.x_hat.rowSlice(i);
                        const istd = op.inv_std[i];
                        if (g.requires_grad) for (0..d) |j| {
                            g.grad.data[j] += dy[j] * xh[j];
                        };
                        if (b.requires_grad) for (0..d) |j| {
                            b.grad.data[j] += dy[j];
                        };
                        if (x.requires_grad) {
                            var s1: f32 = 0;
                            var s2: f32 = 0;
                            for (0..d) |j| {
                                const dyg = dy[j] * g.data.data[j];
                                s1 += dyg;
                                s2 += dyg * xh[j];
                            }
                            const dx = x.grad.rowSlice(i);
                            for (0..d) |j| dx[j] += (istd / df) * (df * dy[j] * g.data.data[j] - s1 - xh[j] * s2);
                        }
                    }
                },
                .rms_norm => |op| {
                    const x = nodes[op.x];
                    const g = nodes[op.gamma];
                    const n = x.data.rows();
                    const d = x.data.cols();
                    const df: f32 = @floatFromInt(d);
                    for (0..n) |i| {
                        const dy = node.grad.rowSlice(i);
                        const xr = x.data.rowSlice(i);
                        const irms = op.inv_rms[i];
                        if (g.requires_grad) for (0..d) |j| {
                            g.grad.data[j] += dy[j] * xr[j] * irms;
                        };
                        if (x.requires_grad) {
                            var dv: f32 = 0;
                            for (0..d) |j| dv += dy[j] * g.data.data[j] * xr[j];
                            const coeff = (irms * irms * irms) * dv / df;
                            const dx = x.grad.rowSlice(i);
                            for (0..d) |j| dx[j] += dy[j] * g.data.data[j] * irms - xr[j] * coeff;
                        }
                    }
                },
                .batch_norm2d => |op| {
                    const x = nodes[op.x];
                    const g = nodes[op.gamma];
                    const b = nodes[op.beta];
                    const n = x.data.shape[0];
                    const c = x.data.shape[1];
                    const h = x.data.shape[2];
                    const w = x.data.shape[3];
                    const m_f: f32 = @floatFromInt(n * h * w);

                    for (0..c) |ci| {
                        var sum_dy: f32 = 0;
                        var sum_dy_xh: f32 = 0;
                        for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                            const dy = node.grad.get4(ni, ci, hi, wi);
                            sum_dy += dy;
                            sum_dy_xh += dy * op.x_hat.get4(ni, ci, hi, wi);
                        };
                        if (g.requires_grad) g.grad.data[ci] += sum_dy_xh;
                        if (b.requires_grad) b.grad.data[ci] += sum_dy;

                        if (x.requires_grad) {
                            const gc = g.data.data[ci];
                            const istd = op.inv_std[ci];
                            if (op.training) {
                                const scale_c = gc * istd / m_f;
                                for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                                    const dy = node.grad.get4(ni, ci, hi, wi);
                                    const xh = op.x_hat.get4(ni, ci, hi, wi);
                                    x.grad.at4(ni, ci, hi, wi).* += scale_c * (m_f * dy - sum_dy - xh * sum_dy_xh);
                                };
                            } else {
                                for (0..n) |ni| for (0..h) |hi| for (0..w) |wi| {
                                    x.grad.at4(ni, ci, hi, wi).* += node.grad.get4(ni, ci, hi, wi) * gc * istd;
                                };
                            }
                        }
                    }
                },
                .embedding => |op| {
                    const table = nodes[op.table];
                    if (table.requires_grad) {
                        for (op.ids, 0..) |tok, i| ops.axpy(f32, 1.0, node.grad.rowSlice(i), table.grad.rowSlice(tok));
                    }
                },
                .embedding_bag => |op| {
                    const table = nodes[op.table];
                    if (table.requires_grad) {
                        const d = table.data.cols();
                        const num_bags = op.offsets.len;
                        for (0..num_bags) |b| {
                            const start: usize = op.offsets[b];
                            const end: usize = if (b + 1 < num_bags) op.offsets[b + 1] else op.ids.len;
                            if (start >= end) continue;
                            const g_row = node.grad.rowSlice(b);
                            switch (op.mode) {
                                .sum => {
                                    for (start..end) |pos| ops.axpy(f32, 1.0, g_row, table.grad.rowSlice(op.ids[pos]));
                                },
                                .mean => {
                                    const inv: f32 = 1.0 / @as(f32, @floatFromInt(end - start));
                                    for (start..end) |pos| ops.axpy(f32, inv, g_row, table.grad.rowSlice(op.ids[pos]));
                                },
                                .max => {
                                    for (0..d) |j| {
                                        const tok = op.argmax[b * d + j];
                                        table.grad.rowSlice(tok)[j] += g_row[j];
                                    }
                                },
                            }
                        }
                    }
                },
                .conv1d => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.weight];
                    const n = x.data.shape[0];
                    const c_in = x.data.shape[1];
                    const len_in = x.data.shape[2];
                    const c_out = w.data.shape[0];
                    const out_l = node.data.shape[2];
                    const col_k = c_in * op.k;

                    const dout_2d = Mat.alloc(self.arena.allocator(), &.{ n * out_l, c_out }) catch unreachable;
                    for (0..n) |ni| for (0..out_l) |ol| {
                        const dst = dout_2d.rowSlice(ni * out_l + ol);
                        for (0..c_out) |co| dst[co] = node.grad.get3(ni, co, ol);
                    };

                    if (op.bias) |bid| {
                        const b = nodes[bid];
                        if (b.requires_grad) for (0..n * out_l) |r| ops.axpy(f32, 1.0, dout_2d.rowSlice(r), b.grad.data);
                    }
                    if (w.requires_grad) {
                        self.dispatchGemm(w.grad.reshape(&.{ c_out, col_k }), dout_2d.transpose2d(), op.cols, true);
                    }
                    if (x.requires_grad) {
                        const dcols = Mat.alloc(self.arena.allocator(), &.{ n * out_l, col_k }) catch unreachable;
                        self.dispatchGemm(dcols, dout_2d, w.data.reshape(&.{ c_out, col_k }), false);
                        for (0..n) |ni| for (0..out_l) |ol| {
                            const row = dcols.rowSlice(ni * out_l + ol);
                            var col_i: usize = 0;
                            for (0..c_in) |ci| for (0..op.k) |fk| {
                                const il_s: isize = @as(isize, @intCast(ol * op.stride + fk * op.dilation)) - @as(isize, @intCast(op.padding));
                                if (il_s >= 0 and il_s < @as(isize, @intCast(len_in))) {
                                    x.grad.at3(ni, ci, @intCast(il_s)).* += row[col_i];
                                }
                                col_i += 1;
                            };
                        };
                    }
                },
                .conv2d => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.weight];
                    const n = x.data.shape[0];
                    const c_in = x.data.shape[1];
                    const h = x.data.shape[2];
                    const w_in = x.data.shape[3];
                    const c_out = w.data.shape[0];
                    const out_h = node.data.shape[2];
                    const out_w = node.data.shape[3];
                    const spatial = out_h * out_w;
                    const col_k = c_in * op.kh * op.kw;

                    const dout_2d = Mat.alloc(self.arena.allocator(), &.{ n * spatial, c_out }) catch unreachable;
                    for (0..n) |ni| for (0..out_h) |oh| for (0..out_w) |ow| {
                        const dst = dout_2d.rowSlice(ni * spatial + oh * out_w + ow);
                        for (0..c_out) |co| dst[co] = node.grad.get4(ni, co, oh, ow);
                    };

                    if (op.bias) |bid| {
                        const b = nodes[bid];
                        if (b.requires_grad) for (0..n * spatial) |r| ops.axpy(f32, 1.0, dout_2d.rowSlice(r), b.grad.data);
                    }
                    if (w.requires_grad) {
                        self.dispatchGemm(w.grad.reshape(&.{ c_out, col_k }), dout_2d.transpose2d(), op.cols, true);
                    }
                    if (x.requires_grad) {
                        const dcols = Mat.alloc(self.arena.allocator(), &.{ n * spatial, col_k }) catch unreachable;
                        self.dispatchGemm(dcols, dout_2d, w.data.reshape(&.{ c_out, col_k }), false);
                        for (0..n) |ni| for (0..out_h) |oh| for (0..out_w) |ow| {
                            const row = dcols.rowSlice(ni * spatial + oh * out_w + ow);
                            var col_i: usize = 0;
                            for (0..c_in) |ci| for (0..op.kh) |fh| {
                                const ih_s: isize = @as(isize, @intCast(oh * op.stride + fh)) - @as(isize, @intCast(op.padding));
                                for (0..op.kw) |fw| {
                                    const iw_s: isize = @as(isize, @intCast(ow * op.stride + fw)) - @as(isize, @intCast(op.padding));
                                    if (ih_s >= 0 and ih_s < @as(isize, @intCast(h)) and iw_s >= 0 and iw_s < @as(isize, @intCast(w_in))) {
                                        x.grad.at4(ni, ci, @intCast(ih_s), @intCast(iw_s)).* += row[col_i];
                                    }
                                    col_i += 1;
                                }
                            };
                        };
                    }
                },
                .conv_transpose2d => |op| {
                    const x = nodes[op.x];
                    const w = nodes[op.weight];
                    const n = x.data.shape[0];
                    const c_in = x.data.shape[1];
                    const h = x.data.shape[2];
                    const w_in = x.data.shape[3];
                    const c_out = w.data.shape[1];
                    const out_h = node.data.shape[2];
                    const out_w = node.data.shape[3];

                    if (op.bias) |bid| {
                        const b = nodes[bid];
                        if (b.requires_grad) {
                            for (0..n) |ni| for (0..c_out) |co| for (0..out_h) |oh| for (0..out_w) |ow| {
                                b.grad.data[co] += node.grad.get4(ni, co, oh, ow);
                            };
                        }
                    }
                    for (0..n) |ni| for (0..c_in) |ci| for (0..h) |ih| for (0..w_in) |iw| {
                        const xv = x.data.get4(ni, ci, ih, iw);
                        var dx_acc: f32 = 0;
                        for (0..c_out) |co| for (0..op.kh) |fh| {
                            const oh_s: isize = @as(isize, @intCast(ih * op.stride + fh)) - @as(isize, @intCast(op.padding));
                            if (oh_s < 0 or oh_s >= @as(isize, @intCast(out_h))) continue;
                            for (0..op.kw) |fw| {
                                const ow_s: isize = @as(isize, @intCast(iw * op.stride + fw)) - @as(isize, @intCast(op.padding));
                                if (ow_s < 0 or ow_s >= @as(isize, @intCast(out_w))) continue;
                                const dy = node.grad.get4(ni, co, @intCast(oh_s), @intCast(ow_s));
                                if (x.requires_grad) dx_acc += dy * w.data.get4(ci, co, fh, fw);
                                if (w.requires_grad) w.grad.at4(ci, co, fh, fw).* += dy * xv;
                            }
                        };
                        if (x.requires_grad) x.grad.at4(ni, ci, ih, iw).* += dx_acc;
                    };
                },
                .max_pool2d => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        for (op.argmax, node.grad.data) |in_idx, go| x.grad.data[in_idx] += go;
                    }
                },
                .avg_pool2d => |op| {
                    const x = nodes[op.x];
                    if (x.requires_grad) {
                        const n = node.data.shape[0];
                        const c = node.data.shape[1];
                        const out_h = node.data.shape[2];
                        const out_w = node.data.shape[3];
                        const inv_area: f32 = 1.0 / @as(f32, @floatFromInt(op.kernel_size * op.kernel_size));
                        for (0..n) |ni| for (0..c) |ci| for (0..out_h) |oh| for (0..out_w) |ow| {
                            const g_val = node.grad.get4(ni, ci, oh, ow) * inv_area;
                            for (0..op.kernel_size) |kh| for (0..op.kernel_size) |kw| {
                                x.grad.at4(ni, ci, oh * op.stride + kh, ow * op.stride + kw).* += g_val;
                            };
                        };
                    }
                },
                .sdpa => |op| {
                    const q = nodes[op.q];
                    const k = nodes[op.k];
                    const v = nodes[op.v];
                    const r = q.data.rank;
                    const total_heads: usize = if (r == 3) q.data.shape[0] else q.data.shape[0] * q.data.shape[1];
                    const seq_q = q.data.shape[r - 2];
                    const seq_kv = k.data.shape[r - 2];
                    const dk = q.data.shape[r - 1];
                    const dv = v.data.shape[r - 1];

                    const dp_buf = Mat.alloc(self.arena.allocator(), &.{ seq_q, seq_kv }) catch unreachable;
                    const ds_buf = Mat.alloc(self.arena.allocator(), &.{ seq_q, seq_kv }) catch unreachable;

                    for (0..total_heads) |h| {
                        const q_h = Mat.fromSlice(&.{ seq_q, dk }, q.data.data[h * seq_q * dk .. (h + 1) * seq_q * dk]);
                        const k_h = Mat.fromSlice(&.{ seq_kv, dk }, k.data.data[h * seq_kv * dk .. (h + 1) * seq_kv * dk]);
                        const v_h = Mat.fromSlice(&.{ seq_kv, dv }, v.data.data[h * seq_kv * dv .. (h + 1) * seq_kv * dv]);
                        const p_h = Mat.fromSlice(&.{ seq_q, seq_kv }, op.probs.data[h * seq_q * seq_kv .. (h + 1) * seq_q * seq_kv]);
                        const do_h = Mat.fromSlice(&.{ seq_q, dv }, node.grad.data[h * seq_q * dv .. (h + 1) * seq_q * dv]);

                        if (v.requires_grad) {
                            const dv_h = Mat.fromSlice(&.{ seq_kv, dv }, v.grad.data[h * seq_kv * dv .. (h + 1) * seq_kv * dv]);
                            self.dispatchGemm(dv_h, p_h.transpose2d(), do_h, true);
                        }
                        if (q.requires_grad or k.requires_grad) {
                            self.dispatchGemm(dp_buf, do_h, v_h.transpose2d(), false);
                            for (0..seq_q) |i| {
                                const pr = p_h.rowSlice(i);
                                const dpr = dp_buf.rowSlice(i);
                                const dsr = ds_buf.rowSlice(i);
                                const d_dot = ops.dot(f32, pr, dpr);
                                for (0..seq_kv) |j| dsr[j] = op.scale_val * pr[j] * (dpr[j] - d_dot);
                            }
                            if (q.requires_grad) {
                                const dq_h = Mat.fromSlice(&.{ seq_q, dk }, q.grad.data[h * seq_q * dk .. (h + 1) * seq_q * dk]);
                                self.dispatchGemm(dq_h, ds_buf, k_h, true);
                            }
                            if (k.requires_grad) {
                                const dk_h = Mat.fromSlice(&.{ seq_kv, dk }, k.grad.data[h * seq_kv * dk .. (h + 1) * seq_kv * dk]);
                                self.dispatchGemm(dk_h, ds_buf.transpose2d(), q_h, true);
                            }
                        }
                    }
                },
                .mse_loss => |op| {
                    const pred = nodes[op.pred];
                    if (pred.requires_grad) {
                        const s = node.grad.data[0] * (2.0 / @as(f32, @floatFromInt(pred.data.numel())));
                        for (pred.grad.data, pred.data.data, op.target.data) |*gp, pv, tv| gp.* += s * (pv - tv);
                    }
                },
                .huber_loss => |op| {
                    const pred = nodes[op.pred];
                    if (pred.requires_grad) {
                        const s = node.grad.data[0] / @as(f32, @floatFromInt(pred.data.numel()));
                        for (pred.grad.data, pred.data.data, op.target.data) |*gp, pv, tv| {
                            const diff = pv - tv;
                            const d = if (@abs(diff) <= op.delta) diff else op.delta * std.math.sign(diff);
                            gp.* += s * d;
                        }
                    }
                },
                .bce_with_logits => |op| {
                    const logits = nodes[op.logits];
                    if (logits.requires_grad) {
                        const s = node.grad.data[0] / @as(f32, @floatFromInt(logits.data.numel()));
                        for (logits.grad.data, logits.data.data, op.target.data) |*gl, z, y| {
                            gl.* += s * ((1.0 / (1.0 + @exp(-z))) - y);
                        }
                    }
                },
                .cross_entropy => |op| {
                    const logits = nodes[op.logits];
                    if (logits.requires_grad) {
                        const batch = logits.data.rows();
                        const s = node.grad.data[0] / @as(f32, @floatFromInt(batch));
                        for (0..batch) |i| {
                            const g_row = logits.grad.rowSlice(i);
                            ops.axpy(f32, s, op.probs.rowSlice(i), g_row);
                            g_row[op.labels[i]] -= s;
                        }
                    }
                },
            }
        }
    }
};

pub const Graph = Tape;

test "fluent Tape/Var API + BatchNorm2d + ConvTranspose2d + Broadcast + 4D SDPA numerical gradients" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 13 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;
    const rng = ctx.rng();

    // 1) BatchNorm2d finite-difference gradient check
    {
        var x_p = try Param.init(ctx, &.{ 2, 2, 2, 2 });
        defer x_p.deinit();
        var gm = try Param.init(ctx, &.{2});
        defer gm.deinit();
        var bt = try Param.init(ctx, &.{2});
        defer bt.deinit();
        for (x_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
        @memcpy(gm.data.data, &[_]f32{ 1.2, 0.8 });
        @memcpy(bt.data.data, &[_]f32{ 0.1, -0.2 });

        var rm = [_]f32{ 0, 0 };
        var rv = [_]f32{ 1, 1 };
        var tgt_buf: [16]f32 = undefined;
        for (&tgt_buf) |*v| v.* = rng.float(f32) - 0.5;
        const tgt = Mat.fromSlice(&.{ 2, 2, 2, 2 }, &tgt_buf);

        var tape = Tape.init(ctx);
        defer tape.deinit();

        const loss = tape.wrap(tape.batchNorm2d(try tape.paramNode(&x_p), try tape.paramNode(&gm), try tape.paramNode(&bt), &rm, &rv, 1e-5, 0.1, true)).mseLoss(tgt);
        try tape.backward(loss);

        for (0..6) |i| {
            const orig = x_p.data.data[i];
            var rm_tmp = [_]f32{ 0, 0 };
            var rv_tmp = [_]f32{ 1, 1 };
            x_p.data.data[i] = orig + eps;
            tape.reset();
            const lp = try tape.wrap(tape.batchNorm2d(try tape.paramNode(&x_p), try tape.paramNode(&gm), try tape.paramNode(&bt), &rm_tmp, &rv_tmp, 1e-5, 0.1, true)).mseLoss(tgt).item();
            x_p.data.data[i] = orig - eps;
            tape.reset();
            const lm = try tape.wrap(tape.batchNorm2d(try tape.paramNode(&x_p), try tape.paramNode(&gm), try tape.paramNode(&bt), &rm_tmp, &rv_tmp, 1e-5, 0.1, true)).mseLoss(tgt).item();
            x_p.data.data[i] = orig;
            try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), x_p.grad.data[i], 2e-3);
        }
    }

    // 2) Broadcast add/mul + Permute + 4D Batched SDPA gradient check
    {
        var q_p = try Param.init(ctx, &.{ 2, 3, 2, 4 }); // [B=2, T=3, H=2, D=4]
        defer q_p.deinit();
        var bias_p = try Param.init(ctx, &.{ 1, 1, 2, 4 }); // Broadcast over B and T!
        defer bias_p.deinit();
        for (q_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
        for (bias_p.data.data) |*v| v.* = rng.float(f32) - 0.5;

        var tgt_buf: [2 * 2 * 3 * 4]f32 = undefined;
        for (&tgt_buf) |*v| v.* = rng.float(f32) - 0.5;
        const tgt = Mat.fromSlice(&.{ 2, 2, 3, 4 }, &tgt_buf);

        var tape = Tape.init(ctx);
        defer tape.deinit();

        const run = struct {
            fn f(t: *Tape, qp: *Param, bp: *Param, tgt_m: Mat) Var {
                const q = t.param(qp).add(t.param(bp)).permute(&.{ 0, 2, 1, 3 });
                return q.sdpa(q, q, true).mseLoss(tgt_m);
            }
        }.f;

        const loss = run(&tape, &q_p, &bias_p, tgt);
        try loss.backward();

        for (0..bias_p.data.data.len) |i| {
            const orig = bias_p.data.data[i];
            bias_p.data.data[i] = orig + eps;
            tape.reset();
            const lp = try run(&tape, &q_p, &bias_p, tgt).item();
            bias_p.data.data[i] = orig - eps;
            tape.reset();
            const lm = try run(&tape, &q_p, &bias_p, tgt).item();
            bias_p.data.data[i] = orig;
            try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), bias_p.grad.data[i], 3e-3);
        }
    }

    // 3) ConvTranspose2d gradient check
    {
        var x_p = try Param.init(ctx, &.{ 1, 2, 2, 2 });
        defer x_p.deinit();
        var w_p = try Param.init(ctx, &.{ 2, 1, 2, 2 });
        defer w_p.deinit();
        for (x_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
        for (w_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
        var tgt_buf = [_]f32{ 0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, 0.2, 0.1, -0.4, 0.3, 0.0, 0.2, -0.1, 0.4 };
        const tgt = Mat.fromSlice(&.{ 1, 1, 4, 4 }, &tgt_buf);

        var tape = Tape.init(ctx);
        defer tape.deinit();

        const loss = tape.wrap(tape.convTranspose2d(try tape.paramNode(&x_p), try tape.paramNode(&w_p), null, 2, 0)).mseLoss(tgt);
        try tape.backward(loss);

        for (0..w_p.data.data.len) |i| {
            const orig = w_p.data.data[i];
            w_p.data.data[i] = orig + eps;
            tape.reset();
            const lp = try tape.wrap(tape.convTranspose2d(try tape.paramNode(&x_p), try tape.paramNode(&w_p), null, 2, 0)).mseLoss(tgt).item();
            w_p.data.data[i] = orig - eps;
            tape.reset();
            const lm = try tape.wrap(tape.convTranspose2d(try tape.paramNode(&x_p), try tape.paramNode(&w_p), null, 2, 0)).mseLoss(tgt).item();
            w_p.data.data[i] = orig;
            try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), w_p.grad.data[i], 2e-3);
        }
    }
}

/// Central finite-difference gradient check: `run` builds a scalar loss from
/// `(tape, param, target, extra)` and `p.grad` must match the numerical gradient.
fn gradCheck(
    tape: *Tape,
    p: *Param,
    tgt: Mat,
    comptime run: fn (*Tape, *Param, Mat, *anyopaque) Var,
    extra: *anyopaque,
    eps: f32,
    tol: f32,
) !void {
    p.zeroGrad();
    const loss = run(tape, p, tgt, extra);
    try tape.backward(loss);

    const analytic = try std.testing.allocator.dupe(f32, p.grad.data);
    defer std.testing.allocator.free(analytic);

    for (0..p.data.data.len) |i| {
        const orig = p.data.data[i];
        p.data.data[i] = orig + eps;
        tape.reset();
        const lp = try run(tape, p, tgt, extra).item();
        p.data.data[i] = orig - eps;
        tape.reset();
        const lm = try run(tape, p, tgt, extra).item();
        p.data.data[i] = orig;
        try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), analytic[i], tol);
    }
}

test "activation op gradients match finite differences" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 17 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;

    var p = try Param.init(ctx, &.{ 2, 3 });
    defer p.deinit();
    @memcpy(p.data.data, &[_]f32{ -1.3, -0.4, 0.7, 1.1, -2.0, 0.2 });
    var tgt_buf = [_]f32{ 0.3, -0.2, 0.5, -0.6, 0.1, 0.9 };
    const tgt = Mat.fromSlice(&.{ 2, 3 }, &tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const Kind = enum { relu, leaky, gelu, silu, sigmoid, tanh, softmax };
    const Extra = struct { kind: Kind };
    const run = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            const x = t.param(pp);
            const y = switch (e.kind) {
                .relu => x.relu(),
                .leaky => x.leakyRelu(0.1),
                .gelu => x.gelu(),
                .silu => x.silu(),
                .sigmoid => x.sigmoid(),
                .tanh => x.tanh(),
                .softmax => x.softmax(),
            };
            return y.mseLoss(tgt_m);
        }
    }.f;

    for ([_]Kind{ .relu, .leaky, .gelu, .silu, .sigmoid, .tanh, .softmax }) |kind| {
        var extra = Extra{ .kind = kind };
        try gradCheck(&tape, &p, tgt, run, &extra, eps, 2e-2);
    }
}

test "matmul/addBias/scale/reshape/permute and broadcast add/sub/mul gradients" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 23 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;

    var a = try Param.init(ctx, &.{ 2, 3 });
    defer a.deinit();
    @memcpy(a.data.data, &[_]f32{ 0.5, -1.0, 2.0, -0.3, 0.8, 1.5 });
    var w = try Param.init(ctx, &.{ 3, 2 });
    defer w.deinit();
    @memcpy(w.data.data, &[_]f32{ 1.0, -0.5, 0.25, 2.0, -1.5, 0.75 });
    var bias = try Param.init(ctx, &.{2});
    defer bias.deinit();
    @memcpy(bias.data.data, &[_]f32{ 0.1, -0.2 });
    var offset = try Param.init(ctx, &.{ 1, 3 });
    defer offset.deinit();
    @memcpy(offset.data.data, &[_]f32{ 0.3, -0.4, 0.2 });

    var tgt_buf = [_]f32{ 1.0, -1.0, 0.5, 0.25 };
    const tgt = Mat.fromSlice(&.{ 2, 2 }, &tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const LinExtra = struct { a_param: *Param, w: *Param, bias: *Param };
    var lin_extra = LinExtra{ .a_param = &a, .w = &w, .bias = &bias };
    const run_a = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const LinExtra = @ptrCast(@alignCast(raw));
            return t.param(pp)
                .matmul(t.param(e.w))
                .addBias(t.param(e.bias))
                .scale(0.5)
                .reshape(&.{4})
                .permute(&.{0})
                .mseLoss(tgt_m);
        }
    }.f;
    const run_w = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const LinExtra = @ptrCast(@alignCast(raw));
            return t.param(e.a_param)
                .matmul(t.param(pp))
                .addBias(t.param(e.bias))
                .scale(0.5)
                .reshape(&.{4})
                .permute(&.{0})
                .mseLoss(tgt_m);
        }
    }.f;
    const run_bias = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const LinExtra = @ptrCast(@alignCast(raw));
            return t.param(e.a_param)
                .matmul(t.param(e.w))
                .addBias(t.param(pp))
                .scale(0.5)
                .reshape(&.{4})
                .permute(&.{0})
                .mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &a, tgt, run_a, &lin_extra, eps, 1e-2);
    try gradCheck(&tape, &w, tgt, run_w, &lin_extra, eps, 1e-2);
    try gradCheck(&tape, &bias, tgt, run_bias, &lin_extra, eps, 1e-2);

    const ElemExtra = struct { offset: *Param };
    var elem_extra = ElemExtra{ .offset = &offset };
    var elem_tgt_buf = [_]f32{ 0.5, -0.5, 0.25, -0.25, 0.75, -0.75 };
    const elem_tgt = Mat.fromSlice(&.{ 2, 3 }, &elem_tgt_buf);
    const run_elem = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const ElemExtra = @ptrCast(@alignCast(raw));
            const x = t.param(pp);
            const o = t.param(e.offset);
            return x.add(o).sub(x.mul(o)).mul(x).mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &a, elem_tgt, run_elem, &elem_extra, eps, 2e-2);
}

test "loss op gradients (mse, huber, bce-with-logits, cross entropy) match finite differences" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 31 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;

    var p = try Param.init(ctx, &.{ 3, 2 });
    defer p.deinit();
    @memcpy(p.data.data, &[_]f32{ 0.4, -0.7, 1.2, 0.3, -1.5, 0.9 });

    var tgt_buf = [_]f32{ 0.2, -0.1, 0.7, 0.4, -0.8, 0.6 };
    const tgt = Mat.fromSlice(&.{ 3, 2 }, &tgt_buf);
    var prob_tgt_buf = [_]f32{ 0.0, 1.0, 1.0, 0.0, 0.0, 1.0 };
    const prob_tgt = Mat.fromSlice(&.{ 3, 2 }, &prob_tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const LossKind = enum { mse, huber, bce, cross_entropy };
    const Extra = struct { kind: LossKind };
    const run = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            const x = t.param(pp);
            return switch (e.kind) {
                .mse => x.mseLoss(tgt_m),
                .huber => x.huberLoss(tgt_m, 0.5),
                .bce => x.bceWithLogits(tgt_m),
                .cross_entropy => x.crossEntropy(&[_]u8{ 0, 1, 0 }),
            };
        }
    }.f;

    for ([_]LossKind{ .mse, .huber }) |kind| {
        var extra = Extra{ .kind = kind };
        try gradCheck(&tape, &p, tgt, run, &extra, eps, 1e-2);
    }
    var bce_extra = Extra{ .kind = .bce };
    try gradCheck(&tape, &p, prob_tgt, run, &bce_extra, eps, 1e-2);
    var ce_extra = Extra{ .kind = .cross_entropy };
    try gradCheck(&tape, &p, tgt, run, &ce_extra, eps, 2e-2);
}

test "batchedMatmul (bmm) gradients match finite differences" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 41 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;

    var a_param = try Param.init(ctx, &.{ 2, 2, 3 });
    defer a_param.deinit();
    for (a_param.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) * 0.4 - 0.5;
    var b_param = try Param.init(ctx, &.{ 2, 3, 2 });
    defer b_param.deinit();
    for (b_param.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.3 - 0.6;

    var tgt_buf: [8]f32 = undefined;
    for (&tgt_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1 - 0.4;
    const tgt = Mat.fromSlice(&.{ 2, 2, 2 }, &tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const Extra = struct { a: *Param };
    var extra = Extra{ .a = &a_param };
    const run = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            return t.param(e.a).bmm(t.param(pp)).mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &b_param, tgt, run, &extra, eps, 1e-2);
}

test "conv2d, maxPool2d and avgPool2d gradients match finite differences" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 53 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;
    var prng = std.Random.DefaultPrng.init(5);
    const rng = prng.random();

    var x_p = try Param.init(ctx, &.{ 1, 1, 3, 3 });
    defer x_p.deinit();
    for (x_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
    var w_p = try Param.init(ctx, &.{ 2, 1, 2, 2 });
    defer w_p.deinit();
    for (w_p.data.data) |*v| v.* = rng.float(f32) - 0.5;
    var conv_tgt_buf: [2 * 2 * 2]f32 = undefined;
    for (&conv_tgt_buf) |*v| v.* = rng.float(f32) - 0.5;
    const conv_tgt = Mat.fromSlice(&.{ 1, 2, 2, 2 }, &conv_tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const ConvExtra = struct { x: *Param };
    var conv_extra = ConvExtra{ .x = &x_p };
    const run_conv = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const ConvExtra = @ptrCast(@alignCast(raw));
            return t.wrap(t.conv2d(t.param(e.x).id, t.param(pp).id, null, 1, 0)).mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &w_p, conv_tgt, run_conv, &conv_extra, eps, 2e-2);

    // MaxPool2d with strictly increasing inputs (no argmax ties).
    {
        var mp_x = try Param.init(ctx, &.{ 1, 1, 4, 4 });
        defer mp_x.deinit();
        for (mp_x.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.37 - 2.0;
        var pool_tgt_buf: [4]f32 = undefined;
        for (&pool_tgt_buf) |*v| v.* = rng.float(f32) - 0.5;
        const pool_tgt = Mat.fromSlice(&.{ 1, 1, 2, 2 }, &pool_tgt_buf);

        const run_max = struct {
            fn f(t: *Tape, pp: *Param, tgt_m: Mat, _: *anyopaque) Var {
                return t.param(pp).maxPool2d(2, 2).mseLoss(tgt_m);
            }
        }.f;
        try gradCheck(&tape, &mp_x, pool_tgt, run_max, &tape, eps, 1e-2);
    }

    // AvgPool2d.
    {
        var ap_x = try Param.init(ctx, &.{ 1, 2, 4, 4 });
        defer ap_x.deinit();
        for (ap_x.data.data) |*v| v.* = rng.float(f32) - 0.5;
        var ap_tgt_buf: [8]f32 = undefined;
        for (&ap_tgt_buf) |*v| v.* = rng.float(f32) - 0.5;
        const ap_tgt = Mat.fromSlice(&.{ 1, 2, 2, 2 }, &ap_tgt_buf);

        const run_avg = struct {
            fn f(t: *Tape, pp: *Param, tgt_m: Mat, _: *anyopaque) Var {
                return t.param(pp).avgPool2d(2, 2).mseLoss(tgt_m);
            }
        }.f;
        try gradCheck(&tape, &ap_x, ap_tgt, run_avg, &tape, eps, 1e-2);
    }
}

test "layerNorm, rmsNorm and embedding gradients match finite differences" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 61 });
    defer ctx.destroy();
    const eps: f32 = 1e-3;

    var x_p = try Param.init(ctx, &.{ 3, 4 });
    defer x_p.deinit();
    for (x_p.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.21 - 0.9;
    var gamma = try Param.init(ctx, &.{4});
    defer gamma.deinit();
    @memcpy(gamma.data.data, &[_]f32{ 1.0, 0.5, -0.7, 1.3 });
    var beta = try Param.init(ctx, &.{4});
    defer beta.deinit();
    @memcpy(beta.data.data, &[_]f32{ 0.1, -0.2, 0.3, 0.0 });
    var tgt_buf: [12]f32 = undefined;
    for (&tgt_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1 - 0.5;
    const tgt = Mat.fromSlice(&.{ 3, 4 }, &tgt_buf);

    var tape = Tape.init(ctx);
    defer tape.deinit();

    const Extra = struct { gamma: *Param, beta: *Param, x: *Param };
    var extra = Extra{ .gamma = &gamma, .beta = &beta, .x = &x_p };
    const run_ln_x = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            return t.wrap(t.layerNorm(t.param(pp).id, t.param(e.gamma).id, t.param(e.beta).id, 1e-5)).mseLoss(tgt_m);
        }
    }.f;
    const run_ln_gamma = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            return t.wrap(t.layerNorm(t.param(e.x).id, t.param(pp).id, t.param(e.beta).id, 1e-5)).mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &x_p, tgt, run_ln_x, &extra, eps, 2e-2);
    try gradCheck(&tape, &gamma, tgt, run_ln_gamma, &extra, eps, 2e-2);

    const run_rms_x = struct {
        fn f(t: *Tape, pp: *Param, tgt_m: Mat, raw: *anyopaque) Var {
            const e: *const Extra = @ptrCast(@alignCast(raw));
            return t.wrap(t.rmsNorm(t.param(pp).id, t.param(e.gamma).id, 1e-5)).mseLoss(tgt_m);
        }
    }.f;
    try gradCheck(&tape, &x_p, tgt, run_rms_x, &extra, eps, 2e-2);

    // Embedding: repeated ids accumulate their gradient twice.
    var table = try Param.init(ctx, &.{ 4, 2 });
    defer table.deinit();
    for (table.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25;
    const ids = [_]u32{ 1, 1, 3 };
    var etgt_buf = [_]f32{ 0.1, -0.1, 0.2, -0.2, 0.3, -0.3 };
    const etgt = Mat.fromSlice(&.{ 3, 2 }, &etgt_buf);

    table.zeroGrad();
    tape.reset();
    const eid = try tape.embedding(try tape.paramNode(&table), &ids);
    try tape.backward(tape.wrap(tape.mseLoss(eid, etgt)));

    const numel: f32 = @floatFromInt(etgt.numel());
    const expected_row1 = (2.0 * (table.data.get2(1, 0) - etgt.get2(0, 0)) + 2.0 * (table.data.get2(1, 0) - etgt.get2(1, 0))) / numel;
    try std.testing.expectApproxEqAbs(expected_row1, table.grad.get2(1, 0), 1e-4);
    try std.testing.expectApproxEqAbs((table.data.get2(3, 0) - etgt.get2(2, 0)) * 2.0 / numel, table.grad.get2(3, 0), 1e-4);
}

test "dropout masks, scales, and back-propagates in training mode" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var x_p = try Param.init(ctx, &.{64});
    defer x_p.deinit();
    for (x_p.data.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) + 1.0;

    var tape = Tape.init(ctx);
    defer tape.deinit();

    var prng = std.Random.DefaultPrng.init(7);
    const p: f32 = 0.5;
    const x = tape.param(&x_p);
    const y = x.dropoutWithRng(p, true, prng.random());
    const out = y.value();
    var kept: usize = 0;
    for (x_p.data.data, out.data) |orig, got| {
        if (got == 0.0) continue;
        kept += 1;
        try std.testing.expectApproxEqAbs(orig / (1.0 - p), got, 1e-5);
    }
    try std.testing.expect(kept > 0);

    const tgt = try ctx.zeros(&.{64});
    defer ctx.freeTensor(tgt);
    try tape.backward(y.mseLoss(tgt));
    for (out.data, x_p.grad.data) |o, grad| {
        if (o == 0.0) try std.testing.expectEqual(@as(f32, 0.0), grad);
    }

    // Evaluation mode is the identity.
    tape.reset();
    const eval_id = try tape.dropout(try tape.paramNode(&x_p), p, false, prng.random());
    try std.testing.expectEqual(tape.nodes.items[eval_id].data.data[0], x_p.data.data[0]);
}

test "tape deferred errors, reset, and node bookkeeping" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var tape = Tape.init(ctx);
    defer tape.deinit();

    var a_buf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var b_buf = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const a = tape.input(ctx.tensor(&.{ 2, 3 }, &a_buf));
    const b = tape.input(ctx.tensor(&.{ 2, 3 }, &b_buf));
    _ = a.add(b);
    _ = a.mul(b);
    try std.testing.expect(tape.nodes.items.len >= 4);

    tape.reset();
    try std.testing.expectEqual(@as(usize, 0), tape.nodes.items.len);
    try tape.check();

    // An incompatible broadcast records a deferred error instead of panicking.
    var wide_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const a2 = tape.input(ctx.tensor(&.{ 2, 3 }, &a_buf));
    const wide = tape.input(ctx.tensor(&.{ 2, 4 }, &wide_buf));
    const bad = a2.add(wide);
    try std.testing.expectError(error.IncompatibleBroadcastShape, tape.check());
    try std.testing.expectError(error.IncompatibleBroadcastShape, bad.item());

    tape.reset();
    try tape.check();
    try std.testing.expectEqual(@as(usize, 0), tape.nodes.items.len);
}
