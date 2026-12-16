const std = @import("std");
const ag = @import("autograd.zig");
const Mat = @import("../core/tensor.zig").Tensor(f32);
const Context = @import("../context.zig").Context;

pub const InitKind = enum {
    xavier_uniform,
    he_uniform,
    normal_small,
    zeros,
};

fn initWeights(data: []f32, fan_in: usize, fan_out: usize, kind: InitKind, rng: std.Random) void {
    const fin: f32 = @floatFromInt(fan_in);
    const fout: f32 = @floatFromInt(fan_out);
    switch (kind) {
        .xavier_uniform => {
            const lim = @sqrt(6.0 / (fin + fout));
            for (data) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
        },
        .he_uniform => {
            const lim = @sqrt(6.0 / fin);
            for (data) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * lim;
        },
        .normal_small => {
            for (data) |*v| v.* = rng.floatNorm(f32) * 0.02;
        },
        .zeros => @memset(data, 0),
    }
}

/// Fully-connected linear layer (`y = x @ W + b`).
/// Supports both 2D `[N, D_in]` AND batched 3D `[B, T, D_in]` inputs seamlessly.
pub const Linear = struct {
    pub const Options = struct {
        init: InitKind = .he_uniform,
    };

    w: ag.Param,
    b: ag.Param,

    pub fn init(ctx: *Context, in_features: usize, out_features: usize, opts: Options) !Linear {
        var w = try ag.Param.init(ctx, &.{ in_features, out_features });
        errdefer w.deinit();
        const b = try ag.Param.init(ctx, &.{out_features});
        b.data.fill(0);
        initWeights(w.data.data, in_features, out_features, opts.init, ctx.rng());
        return .{ .w = w, .b = b };
    }

    pub fn deinit(self: *Linear) void {
        self.w.deinit();
        self.b.deinit();
    }

    pub fn forward(self: *Linear, x: ag.Var) ag.Var {
        const g = x.g;
        if (g.err != null) return x;
        const t = x.value(); // Copy metadata by value so g.nodes reallocation cannot invalidate it
        const rank = t.rank;
        var out_shape = t.shape;
        const in_dim = out_shape[rank - 1];
        const out_dim = self.b.data.shape[0];
        if (rank == 2) {
            return x.matmul(g.param(&self.w)).addBias(g.param(&self.b));
        }
        const m = t.numel() / in_dim;
        const y2d = x.reshape(&.{ m, in_dim }).matmul(g.param(&self.w)).addBias(g.param(&self.b));
        out_shape[rank - 1] = out_dim;
        return y2d.reshape(out_shape[0..rank]);
    }

    pub fn call(self: *Linear, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *Linear) [2]*ag.Param {
        return .{ &self.w, &self.b };
    }
};

/// 1D Convolution layer (`[N, C_in, L]` -> `[N, C_out, out_L]`) supporting stride, padding, and dilation.
pub const Conv1d = struct {
    pub const Options = struct {
        stride: usize = 1,
        padding: usize = 0,
        dilation: usize = 1,
        init: InitKind = .he_uniform,
    };

    w: ag.Param,
    b: ag.Param,
    stride: usize,
    padding: usize,
    dilation: usize,

    pub fn init(ctx: *Context, in_ch: usize, out_ch: usize, kernel_size: usize, opts: Options) !Conv1d {
        var w = try ag.Param.init(ctx, &.{ out_ch, in_ch, kernel_size });
        errdefer w.deinit();
        const b = try ag.Param.init(ctx, &.{out_ch});
        b.data.fill(0);
        initWeights(w.data.data, in_ch * kernel_size, out_ch * kernel_size, opts.init, ctx.rng());
        return .{ .w = w, .b = b, .stride = opts.stride, .padding = opts.padding, .dilation = opts.dilation };
    }

    pub fn deinit(self: *Conv1d) void {
        self.w.deinit();
        self.b.deinit();
    }

    pub fn forward(self: *Conv1d, x: ag.Var) ag.Var {
        const g = x.g;
        const wid = g.param(&self.w);
        const bid = g.param(&self.b);
        return g.wrap(g.conv1d(x.id, wid.id, bid.id, self.stride, self.padding, self.dilation));
    }

    pub fn call(self: *Conv1d, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *Conv1d) [2]*ag.Param {
        return .{ &self.w, &self.b };
    }
};

/// 2D Convolution layer (`[N, C_in, H, W]` -> `[N, C_out, out_h, out_w]`).
pub const Conv2d = struct {
    pub const Options = struct {
        stride: usize = 1,
        padding: usize = 0,
        init: InitKind = .he_uniform,
    };

    w: ag.Param,
    b: ag.Param,
    stride: usize,
    padding: usize,

    pub fn init(ctx: *Context, in_ch: usize, out_ch: usize, kernel_size: usize, opts: Options) !Conv2d {
        var w = try ag.Param.init(ctx, &.{ out_ch, in_ch, kernel_size, kernel_size });
        errdefer w.deinit();
        const b = try ag.Param.init(ctx, &.{out_ch});
        b.data.fill(0);
        initWeights(w.data.data, in_ch * kernel_size * kernel_size, out_ch * kernel_size * kernel_size, opts.init, ctx.rng());
        return .{ .w = w, .b = b, .stride = opts.stride, .padding = opts.padding };
    }

    pub fn deinit(self: *Conv2d) void {
        self.w.deinit();
        self.b.deinit();
    }

    pub fn forward(self: *Conv2d, x: ag.Var) ag.Var {
        const g = x.g;
        const wid = g.param(&self.w);
        const bid = g.param(&self.b);
        return g.wrap(g.conv2d(x.id, wid.id, bid.id, self.stride, self.padding));
    }

    pub fn call(self: *Conv2d, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *Conv2d) [2]*ag.Param {
        return .{ &self.w, &self.b };
    }
};

/// 2D Transposed Convolution layer (upsampling / decoder CNNs).
pub const ConvTranspose2d = struct {
    pub const Options = struct {
        stride: usize = 1,
        padding: usize = 0,
        init: InitKind = .he_uniform,
    };

    w: ag.Param,
    b: ag.Param,
    stride: usize,
    padding: usize,

    pub fn init(ctx: *Context, in_ch: usize, out_ch: usize, kernel_size: usize, opts: Options) !ConvTranspose2d {
        var w = try ag.Param.init(ctx, &.{ in_ch, out_ch, kernel_size, kernel_size });
        errdefer w.deinit();
        const b = try ag.Param.init(ctx, &.{out_ch});
        b.data.fill(0);
        initWeights(w.data.data, in_ch * kernel_size * kernel_size, out_ch * kernel_size * kernel_size, opts.init, ctx.rng());
        return .{ .w = w, .b = b, .stride = opts.stride, .padding = opts.padding };
    }

    pub fn deinit(self: *ConvTranspose2d) void {
        self.w.deinit();
        self.b.deinit();
    }

    pub fn forward(self: *ConvTranspose2d, x: ag.Var) ag.Var {
        const g = x.g;
        const wid = g.param(&self.w);
        const bid = g.param(&self.b);
        return g.wrap(g.convTranspose2d(x.id, wid.id, bid.id, self.stride, self.padding));
    }

    pub fn call(self: *ConvTranspose2d, x: ag.Var) ag.Var {
        return self.forward(x);
    }
};

/// 2D Batch Normalization with running mean/variance and `training` toggle (works with `nn.train`/`nn.eval`).
pub const BatchNorm2d = struct {
    pub const Options = struct {
        eps: f32 = 1e-5,
        momentum: f32 = 0.1,
    };

    allocator: std.mem.Allocator,
    gamma: ag.Param,
    beta: ag.Param,
    running_mean: []f32,
    running_var: []f32,
    eps: f32,
    momentum: f32,
    training: bool = true,

    pub fn init(ctx: *Context, num_channels: usize, opts: Options) !BatchNorm2d {
        var gamma = try ag.Param.init(ctx, &.{num_channels});
        errdefer gamma.deinit();
        var beta = try ag.Param.init(ctx, &.{num_channels});
        errdefer beta.deinit();
        const rm = try ctx.allocator.alloc(f32, num_channels);
        errdefer ctx.allocator.free(rm);
        const rv = try ctx.allocator.alloc(f32, num_channels);

        gamma.data.fill(1.0);
        beta.data.fill(0.0);
        @memset(rm, 0.0);
        @memset(rv, 1.0);

        return .{
            .allocator = ctx.allocator,
            .gamma = gamma,
            .beta = beta,
            .running_mean = rm,
            .running_var = rv,
            .eps = opts.eps,
            .momentum = opts.momentum,
        };
    }

    pub fn deinit(self: *BatchNorm2d) void {
        self.gamma.deinit();
        self.beta.deinit();
        self.allocator.free(self.running_mean);
        self.allocator.free(self.running_var);
    }

    pub fn forward(self: *BatchNorm2d, x: ag.Var) ag.Var {
        const g = x.g;
        const gid = g.param(&self.gamma);
        const bid = g.param(&self.beta);
        return g.wrap(g.batchNorm2d(x.id, gid.id, bid.id, self.running_mean, self.running_var, self.eps, self.momentum, self.training));
    }

    pub fn call(self: *BatchNorm2d, x: ag.Var) ag.Var {
        return self.forward(x);
    }
};

/// Learnable LayerNorm over the last dimension of 2D `[N, D]` or 3D `[B, T, D]`.
pub const LayerNorm = struct {
    pub const Options = struct {
        eps: f32 = 1e-5,
    };

    gamma: ag.Param,
    beta: ag.Param,
    eps: f32,

    pub fn init(ctx: *Context, dim: usize, opts: Options) !LayerNorm {
        var gamma = try ag.Param.init(ctx, &.{dim});
        errdefer gamma.deinit();
        const beta = try ag.Param.init(ctx, &.{dim});
        gamma.data.fill(1.0);
        beta.data.fill(0.0);
        return .{ .gamma = gamma, .beta = beta, .eps = opts.eps };
    }

    pub fn deinit(self: *LayerNorm) void {
        self.gamma.deinit();
        self.beta.deinit();
    }

    pub fn forward(self: *LayerNorm, x: ag.Var) ag.Var {
        const g = x.g;
        if (g.err != null) return x;
        const t = x.value();
        const rank = t.rank;
        const orig_shape = t.shape;
        const gid = g.param(&self.gamma);
        const bid = g.param(&self.beta);
        if (rank == 2) return g.wrap(g.layerNorm(x.id, gid.id, bid.id, self.eps));
        const last = orig_shape[rank - 1];
        const m = t.numel() / last;
        const y2d = g.wrap(g.layerNorm(x.reshape(&.{ m, last }).id, gid.id, bid.id, self.eps));
        return y2d.reshape(orig_shape[0..rank]);
    }

    pub fn call(self: *LayerNorm, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *LayerNorm) [2]*ag.Param {
        return .{ &self.gamma, &self.beta };
    }
};

/// Learnable RMSNorm (LLaMA-style) over the last dimension of 2D `[N, D]` or 3D `[B, T, D]`.
pub const RMSNorm = struct {
    pub const Options = struct {
        eps: f32 = 1e-5,
    };

    gamma: ag.Param,
    eps: f32,

    pub fn init(ctx: *Context, dim: usize, opts: Options) !RMSNorm {
        const gamma = try ag.Param.init(ctx, &.{dim});
        gamma.data.fill(1.0);
        return .{ .gamma = gamma, .eps = opts.eps };
    }

    pub fn deinit(self: *RMSNorm) void {
        self.gamma.deinit();
    }

    pub fn forward(self: *RMSNorm, x: ag.Var) ag.Var {
        const g = x.g;
        if (g.err != null) return x;
        const t = x.value();
        const rank = t.rank;
        const orig_shape = t.shape;
        const gid = g.param(&self.gamma);
        if (rank == 2) return g.wrap(g.rmsNorm(x.id, gid.id, self.eps));
        const last = orig_shape[rank - 1];
        const m = t.numel() / last;
        const y2d = g.wrap(g.rmsNorm(x.reshape(&.{ m, last }).id, gid.id, self.eps));
        return y2d.reshape(orig_shape[0..rank]);
    }

    pub fn call(self: *RMSNorm, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *RMSNorm) [1]*ag.Param {
        return .{&self.gamma};
    }
};

/// Token / positional embedding lookup table `[vocab_size, dim]`.
/// Supports 1D `[T]` -> `[T, D]` or batched 2D `[B, T]` -> `[B, T, D]`.
pub const Embedding = struct {
    pub const Options = struct {
        init: InitKind = .normal_small,
    };

    weight: ag.Param,

    pub fn init(ctx: *Context, vocab_size: usize, dim: usize, opts: Options) !Embedding {
        const w = try ag.Param.init(ctx, &.{ vocab_size, dim });
        initWeights(w.data.data, vocab_size, dim, opts.init, ctx.rng());
        return .{ .weight = w };
    }

    pub fn deinit(self: *Embedding) void {
        self.weight.deinit();
    }

    pub fn forward(self: *Embedding, tape: *ag.Tape, ids: []const u32) ag.Var {
        const wid = tape.param(&self.weight);
        return tape.wrap(tape.embedding(wid.id, ids));
    }

    pub fn forwardBatched(self: *Embedding, tape: *ag.Tape, batch: usize, seq_len: usize, flat_ids: []const u32) ag.Var {
        std.debug.assert(flat_ids.len == batch * seq_len);
        return self.forward(tape, flat_ids).reshape(&.{ batch, seq_len, self.weight.data.cols() });
    }

    pub fn call(self: *Embedding, tape: *ag.Tape, ids: []const u32) ag.Var {
        return self.forward(tape, ids);
    }

    pub fn callBatched(self: *Embedding, tape: *ag.Tape, batch: usize, seq_len: usize, flat_ids: []const u32) ag.Var {
        return self.forwardBatched(tape, batch, seq_len, flat_ids);
    }

    pub fn params(self: *Embedding) [1]*ag.Param {
        return .{&self.weight};
    }
};

/// Variable-length pooled embedding lookup (`sum`, `mean`, or `max`) over `(ids, offsets)` -> `[offsets.len, dim]`.
/// Ideal for text classification, recommendation systems, and sparse feature bags without materializing intermediate token tensors.
pub const EmbeddingBag = struct {
    pub const Mode = ag.BagMode;
    pub const Options = struct {
        mode: Mode = .mean,
        init: InitKind = .normal_small,
    };

    weight: ag.Param,
    mode: Mode,

    pub fn init(ctx: *Context, vocab_size: usize, dim: usize, opts: Options) !EmbeddingBag {
        const w = try ag.Param.init(ctx, &.{ vocab_size, dim });
        initWeights(w.data.data, vocab_size, dim, opts.init, ctx.rng());
        return .{ .weight = w, .mode = opts.mode };
    }

    pub fn deinit(self: *EmbeddingBag) void {
        self.weight.deinit();
    }

    pub fn forward(self: *EmbeddingBag, tape: *ag.Tape, ids: []const u32, offsets: []const u32) ag.Var {
        const wid = tape.param(&self.weight);
        return tape.wrap(tape.embeddingBag(wid.id, ids, offsets, self.mode));
    }

    pub fn call(self: *EmbeddingBag, tape: *ag.Tape, ids: []const u32, offsets: []const u32) ag.Var {
        return self.forward(tape, ids, offsets);
    }

    pub fn params(self: *EmbeddingBag) [1]*ag.Param {
        return .{&self.weight};
    }
};

/// Sinusoidal (fixed Vaswani et al.) or learnable Positional Encoding supporting 2D `[T, D]` and 3D `[B, T, D]`.
pub const PositionalEncoding = struct {
    pub const Mode = enum { sinusoidal, learned };
    pub const Options = struct {
        max_len: usize = 512,
        dim: usize,
        mode: Mode = .sinusoidal,
        dropout: f32 = 0.0,
    };

    allocator: std.mem.Allocator,
    max_len: usize,
    dim: usize,
    mode: Mode,
    drop: Dropout,
    table: Mat,
    learned: ?ag.Param,

    pub fn init(ctx: *Context, opts: Options) !PositionalEncoding {
        std.debug.assert(opts.max_len > 0 and opts.dim > 0);
        var table = Mat.empty;
        var learned: ?ag.Param = null;

        switch (opts.mode) {
            .sinusoidal => {
                table = try Mat.zeros(ctx.allocator, &.{ opts.max_len, opts.dim });
                const d_f: f32 = @floatFromInt(opts.dim);
                for (0..opts.max_len) |pos| {
                    const pos_f: f32 = @floatFromInt(pos);
                    const row = table.rowSlice(pos);
                    var i: usize = 0;
                    while (i < opts.dim) : (i += 2) {
                        const div = std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(i)) / d_f);
                        const angle = pos_f / div;
                        row[i] = @sin(angle);
                        if (i + 1 < opts.dim) row[i + 1] = @cos(angle);
                    }
                }
            },
            .learned => {
                const p = try ag.Param.init(ctx, &.{ opts.max_len, opts.dim });
                initWeights(p.data.data, opts.max_len, opts.dim, .normal_small, ctx.rng());
                learned = p;
            },
        }

        return .{
            .allocator = ctx.allocator,
            .max_len = opts.max_len,
            .dim = opts.dim,
            .mode = opts.mode,
            .drop = Dropout.init(opts.dropout),
            .table = table,
            .learned = learned,
        };
    }

    pub fn deinit(self: *PositionalEncoding) void {
        if (self.table.data.len > 0) self.table.deinit(self.allocator);
        self.table = Mat.empty;
        if (self.learned) |*p| p.deinit();
        self.learned = null;
    }

    pub fn forward(self: *PositionalEncoding, x: ag.Var) ag.Var {
        const g = x.g;
        if (g.err != null) return x;
        const t = x.value();
        const rank = t.rank;
        std.debug.assert(rank == 2 or rank == 3);
        const seq_len = if (rank == 2) t.shape[0] else t.shape[1];
        std.debug.assert(seq_len <= self.max_len and t.shape[rank - 1] == self.dim);

        const pe_2d = switch (self.mode) {
            .sinusoidal => g.input(self.table.sliceRows(0, seq_len)),
            .learned => g.param(&self.learned.?).sliceAxis0(0, seq_len),
        };
        const pe = if (rank == 3) pe_2d.reshape(&.{ 1, seq_len, self.dim }) else pe_2d;
        const out = x.add(pe);
        return if (self.drop.p > 0.0) self.drop.forward(out) else out;
    }

    pub fn call(self: *PositionalEncoding, x: ag.Var) ag.Var {
        return self.forward(x);
    }
};

/// Stateful Dropout layer (toggled automatically by `nn.train` / `nn.eval`).
pub const Dropout = struct {
    p: f32 = 0.1,
    training: bool = true,

    pub fn init(p: f32) Dropout {
        return .{ .p = p, .training = true };
    }

    pub fn forward(self: Dropout, x: ag.Var) ag.Var {
        return x.dropout(self.p, self.training);
    }

    pub fn call(self: Dropout, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn callWithRng(self: Dropout, x: ag.Var, rng: std.Random) ag.Var {
        return x.dropoutWithRng(self.p, self.training, rng);
    }
};

/// True Multi-Head Self-Attention supporting both unbatched `[T, D]` AND batched `[B, T, D]` inputs
/// using `[B, T, H, Dh] -> permute(0, 2, 1, 3) -> [B, H, T, Dh]` 4D SDPA.
pub const MultiHeadAttention = struct {
    pub const Options = struct {
        causal: bool = false,
    };

    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    causal: bool,

    pub fn init(ctx: *Context, embed_dim: usize, num_heads: usize, opts: Options) !MultiHeadAttention {
        std.debug.assert(embed_dim % num_heads == 0);
        var q = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer q.deinit();
        var k = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer k.deinit();
        var v = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer v.deinit();
        const o = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        return .{
            .q_proj = q,
            .k_proj = k,
            .v_proj = v,
            .o_proj = o,
            .num_heads = num_heads,
            .head_dim = embed_dim / num_heads,
            .causal = opts.causal,
        };
    }

    pub fn deinit(self: *MultiHeadAttention) void {
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
    }

    pub fn forward(self: *MultiHeadAttention, x: ag.Var) ag.Var {
        if (x.g.err != null) return x;
        const t = x.value();
        const rank = t.rank;
        const s0 = t.shape[0];
        const s1 = t.shape[1];
        const embed = self.num_heads * self.head_dim;

        if (rank == 2) {
            const seq = s0;
            const q = self.q_proj.forward(x).reshape(&.{ seq, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const k = self.k_proj.forward(x).reshape(&.{ seq, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const v = self.v_proj.forward(x).reshape(&.{ seq, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const attn = q.sdpa(k, v, self.causal).permute(&.{ 1, 0, 2 }).reshape(&.{ seq, embed });
            return self.o_proj.forward(attn);
        }

        // Batched 3D: [B, T, D]
        std.debug.assert(rank == 3);
        const batch = s0;
        const seq = s1;
        const q = self.q_proj.forward(x).reshape(&.{ batch, seq, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const k = self.k_proj.forward(x).reshape(&.{ batch, seq, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const v = self.v_proj.forward(x).reshape(&.{ batch, seq, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const attn = q.sdpa(k, v, self.causal).permute(&.{ 0, 2, 1, 3 }).reshape(&.{ batch, seq, embed });
        return self.o_proj.forward(attn);
    }

    pub fn call(self: *MultiHeadAttention, x: ag.Var) ag.Var {
        return self.forward(x);
    }

    pub fn params(self: *MultiHeadAttention) [8]*ag.Param {
        return self.q_proj.params() ++ self.k_proj.params() ++ self.v_proj.params() ++ self.o_proj.params();
    }
};

/// Multi-Head Cross-Attention: queries from decoder (`[T_q, D]` or `[B, T_q, D]`),
/// keys & values from encoder (`[T_kv, D_kv]` or `[B, T_kv, D_kv]`), supporting arbitrary `T_q != T_kv`.
pub const CrossAttention = struct {
    pub const Options = struct {
        /// Encoder feature dimension (`0` defaults to `embed_dim`).
        kv_dim: usize = 0,
        causal: bool = false,
    };

    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    causal: bool,

    pub fn init(ctx: *Context, embed_dim: usize, num_heads: usize, opts: Options) !CrossAttention {
        std.debug.assert(embed_dim % num_heads == 0);
        const kv_dim = if (opts.kv_dim == 0) embed_dim else opts.kv_dim;
        var q = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer q.deinit();
        var k = try Linear.init(ctx, kv_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer k.deinit();
        var v = try Linear.init(ctx, kv_dim, embed_dim, .{ .init = .xavier_uniform });
        errdefer v.deinit();
        const o = try Linear.init(ctx, embed_dim, embed_dim, .{ .init = .xavier_uniform });
        return .{
            .q_proj = q,
            .k_proj = k,
            .v_proj = v,
            .o_proj = o,
            .num_heads = num_heads,
            .head_dim = embed_dim / num_heads,
            .causal = opts.causal,
        };
    }

    pub fn deinit(self: *CrossAttention) void {
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
    }

    pub fn forward(self: *CrossAttention, q_in: ag.Var, kv_in: ag.Var) ag.Var {
        if (q_in.g.err != null) return q_in;
        const qt = q_in.value();
        const kvt = kv_in.value();
        const rank = qt.rank;
        std.debug.assert(rank == kvt.rank and (rank == 2 or rank == 3));
        const embed = self.num_heads * self.head_dim;

        if (rank == 2) {
            const seq_q = qt.shape[0];
            const seq_kv = kvt.shape[0];
            const q = self.q_proj.forward(q_in).reshape(&.{ seq_q, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const k = self.k_proj.forward(kv_in).reshape(&.{ seq_kv, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const v = self.v_proj.forward(kv_in).reshape(&.{ seq_kv, self.num_heads, self.head_dim }).permute(&.{ 1, 0, 2 });
            const attn = q.sdpa(k, v, self.causal).permute(&.{ 1, 0, 2 }).reshape(&.{ seq_q, embed });
            return self.o_proj.forward(attn);
        }

        // Batched 3D: q=[B, T_q, D], kv=[B, T_kv, D_kv]
        const batch = qt.shape[0];
        const seq_q = qt.shape[1];
        const seq_kv = kvt.shape[1];
        std.debug.assert(kvt.shape[0] == batch);
        const q = self.q_proj.forward(q_in).reshape(&.{ batch, seq_q, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const k = self.k_proj.forward(kv_in).reshape(&.{ batch, seq_kv, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const v = self.v_proj.forward(kv_in).reshape(&.{ batch, seq_kv, self.num_heads, self.head_dim }).permute(&.{ 0, 2, 1, 3 });
        const attn = q.sdpa(k, v, self.causal).permute(&.{ 0, 2, 1, 3 }).reshape(&.{ batch, seq_q, embed });
        return self.o_proj.forward(attn);
    }

    pub fn call(self: *CrossAttention, q_in: ag.Var, kv_in: ag.Var) ag.Var {
        return self.forward(q_in, kv_in);
    }

    pub fn params(self: *CrossAttention) [8]*ag.Param {
        return self.q_proj.params() ++ self.k_proj.params() ++ self.v_proj.params() ++ self.o_proj.params();
    }
};

/// Complete Pre-Norm Transformer Block (`RMSNorm -> MultiHeadAttention + Res -> RMSNorm -> GELU FFN + Res`).
/// Works seamlessly on both `[T, D]` and batched `[B, T, D]` tensors.
pub const TransformerBlock = struct {
    pub const Options = struct {
        /// Hidden FFN dimension (`0` defaults to `4 * embed_dim`).
        mlp_hidden: usize = 0,
        causal: bool = false,
        eps: f32 = 1e-5,
    };

    norm1: RMSNorm,
    attn: MultiHeadAttention,
    norm2: RMSNorm,
    ff1: Linear,
    ff2: Linear,

    pub fn init(ctx: *Context, embed_dim: usize, num_heads: usize, opts: Options) !TransformerBlock {
        const hidden = if (opts.mlp_hidden == 0) embed_dim * 4 else opts.mlp_hidden;
        var norm1 = try RMSNorm.init(ctx, embed_dim, .{ .eps = opts.eps });
        errdefer norm1.deinit();
        var attn = try MultiHeadAttention.init(ctx, embed_dim, num_heads, .{ .causal = opts.causal });
        errdefer attn.deinit();
        var norm2 = try RMSNorm.init(ctx, embed_dim, .{ .eps = opts.eps });
        errdefer norm2.deinit();
        var ff1 = try Linear.init(ctx, embed_dim, hidden, .{ .init = .he_uniform });
        errdefer ff1.deinit();
        const ff2 = try Linear.init(ctx, hidden, embed_dim, .{ .init = .xavier_uniform });
        return .{ .norm1 = norm1, .attn = attn, .norm2 = norm2, .ff1 = ff1, .ff2 = ff2 };
    }

    pub fn deinit(self: *TransformerBlock) void {
        self.norm1.deinit();
        self.attn.deinit();
        self.norm2.deinit();
        self.ff1.deinit();
        self.ff2.deinit();
    }

    pub fn forward(self: *TransformerBlock, x: ag.Var) ag.Var {
        const h1 = x.add(x.apply(&self.norm1).apply(&self.attn));
        const mlp = h1.apply(&self.norm2).apply(&self.ff1).gelu().apply(&self.ff2);
        return h1.add(mlp);
    }

    pub fn call(self: *TransformerBlock, x: ag.Var) ag.Var {
        return self.forward(x);
    }
};

/// Recurrent GRU Cell: `h_next = (1 - z) * n + z * h_prev`.
pub const GRUCell = struct {
    w_xr: Linear,
    w_hr: Linear,
    w_xz: Linear,
    w_hz: Linear,
    w_xn: Linear,
    w_hn: Linear,

    pub fn init(ctx: *Context, input_dim: usize, hidden_dim: usize) !GRUCell {
        var w_xr = try Linear.init(ctx, input_dim, hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_xr.deinit();
        var w_hr = try Linear.init(ctx, hidden_dim, hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_hr.deinit();
        var w_xz = try Linear.init(ctx, input_dim, hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_xz.deinit();
        var w_hz = try Linear.init(ctx, hidden_dim, hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_hz.deinit();
        var w_xn = try Linear.init(ctx, input_dim, hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_xn.deinit();
        const w_hn = try Linear.init(ctx, hidden_dim, hidden_dim, .{ .init = .xavier_uniform });
        return .{ .w_xr = w_xr, .w_hr = w_hr, .w_xz = w_xz, .w_hz = w_hz, .w_xn = w_xn, .w_hn = w_hn };
    }

    pub fn deinit(self: *GRUCell) void {
        self.w_xr.deinit();
        self.w_hr.deinit();
        self.w_xz.deinit();
        self.w_hz.deinit();
        self.w_xn.deinit();
        self.w_hn.deinit();
    }

    pub fn step(self: *GRUCell, x: ag.Var, h_prev: ag.Var) ag.Var {
        const r = self.w_xr.forward(x).add(self.w_hr.forward(h_prev)).sigmoid();
        const z = self.w_xz.forward(x).add(self.w_hz.forward(h_prev)).sigmoid();
        const n = self.w_xn.forward(x).add(r.mul(self.w_hn.forward(h_prev))).tanh();
        // h_next = n + z * (h_prev - n) == (1 - z) * n + z * h_prev
        return n.add(z.mul(h_prev.sub(n)));
    }
};

/// Fused 4-gate Recurrent LSTM Cell (`i, f, g, o = split(W_ih x + W_hh h_prev)`).
/// Uses 2 fused Linear projections instead of 8 separate ones for 4x fewer GEMM calls.
pub const LSTMCell = struct {
    pub const State = struct {
        h: ag.Var,
        c: ag.Var,
    };

    w_ih: Linear, // [input_dim -> 4 * hidden_dim]
    w_hh: Linear, // [hidden_dim -> 4 * hidden_dim]
    hidden_dim: usize,

    pub fn init(ctx: *Context, input_dim: usize, hidden_dim: usize) !LSTMCell {
        var w_ih = try Linear.init(ctx, input_dim, 4 * hidden_dim, .{ .init = .xavier_uniform });
        errdefer w_ih.deinit();
        const w_hh = try Linear.init(ctx, hidden_dim, 4 * hidden_dim, .{ .init = .xavier_uniform });
        // Initialize forget gate bias to +1.0 (classic Jozefowicz et al. trick for stable long sequences)
        @memset(w_ih.b.data.data[hidden_dim .. 2 * hidden_dim], 1.0);
        return .{ .w_ih = w_ih, .w_hh = w_hh, .hidden_dim = hidden_dim };
    }

    pub fn deinit(self: *LSTMCell) void {
        self.w_ih.deinit();
        self.w_hh.deinit();
    }

    pub fn step(self: *LSTMCell, x: ag.Var, state: State) State {
        const h_dim = self.hidden_dim;
        const gates = self.w_ih.forward(x).add(self.w_hh.forward(state.h));
        const i_gate = gates.sliceCols(0, h_dim).sigmoid();
        const f_gate = gates.sliceCols(h_dim, h_dim).sigmoid();
        const g_gate = gates.sliceCols(2 * h_dim, h_dim).tanh();
        const o_gate = gates.sliceCols(3 * h_dim, h_dim).sigmoid();

        const c_next = f_gate.mul(state.c).add(i_gate.mul(g_gate));
        const h_next = o_gate.mul(c_next.tanh());
        return .{ .h = h_next, .c = c_next };
    }
};

/// Full sequence LSTM layer unrolling over unbatched `[T, D]` or batched `[B, T, D]` sequences.
/// Returns the full sequence `output` plus final `(h, c)` state. Optional `(h0, c0)` default to zeros!
pub const LSTM = struct {
    pub const Options = struct {};

    pub const Output = struct {
        output: ag.Var, // [T, H] for 2D input, [B, T, H] for 3D input
        h: ag.Var, // [1, H] for 2D input, [B, H] for 3D input
        c: ag.Var, // [1, H] for 2D input, [B, H] for 3D input
    };

    cell: LSTMCell,
    input_dim: usize,
    hidden_dim: usize,

    pub fn init(ctx: *Context, input_dim: usize, hidden_dim: usize, _: Options) !LSTM {
        return .{
            .cell = try LSTMCell.init(ctx, input_dim, hidden_dim),
            .input_dim = input_dim,
            .hidden_dim = hidden_dim,
        };
    }

    pub fn deinit(self: *LSTM) void {
        self.cell.deinit();
    }

    pub fn forward(self: *LSTM, x: ag.Var, h0_opt: ?ag.Var, c0_opt: ?ag.Var) Output {
        const g = x.g;
        if (g.err != null) return .{ .output = x, .h = x, .c = x };
        const t_meta = x.value();
        const rank = t_meta.rank;
        std.debug.assert(rank == 2 or rank == 3);

        const is_batched = (rank == 3);
        const batch: usize = if (is_batched) t_meta.shape[0] else 1;
        const seq_len: usize = if (is_batched) t_meta.shape[1] else t_meta.shape[0];
        const in_d: usize = t_meta.shape[rank - 1];
        std.debug.assert(in_d == self.input_dim);

        const h_init = if (h0_opt) |h0|
            (if (h0.value().rank == 1) h0.reshape(&.{ batch, self.hidden_dim }) else h0)
        else
            g.zeros(&.{ batch, self.hidden_dim });
        const c_init = if (c0_opt) |c0|
            (if (c0.value().rank == 1) c0.reshape(&.{ batch, self.hidden_dim }) else c0)
        else
            g.zeros(&.{ batch, self.hidden_dim });

        // For 3D [B, T, D], permute to [T, B, D] so each timestep sliceAxis0 is contiguous [B, D]
        const seq_x = if (is_batched) x.permute(&.{ 1, 0, 2 }) else x;

        const step_outs = g.arena.allocator().alloc(ag.Var, seq_len) catch |e| {
            g.err = e;
            return .{ .output = x, .h = x, .c = x };
        };

        var state = LSTMCell.State{ .h = h_init, .c = c_init };
        for (0..seq_len) |t_idx| {
            const xt = seq_x.sliceAxis0(t_idx, 1).reshape(&.{ batch, in_d });
            state = self.cell.step(xt, state);
            step_outs[t_idx] = state.h;
        }

        const stacked = g.stack(step_outs); // [T, B, H]
        const output = if (is_batched)
            stacked.permute(&.{ 1, 0, 2 }) // [B, T, H]
        else
            stacked.reshape(&.{ seq_len, self.hidden_dim }); // [T, H]

        return .{ .output = output, .h = state.h, .c = state.c };
    }
};

/// Built-in stateless activation tags for `Sequential` containers.
pub const Activation = enum {
    relu,
    gelu,
    silu,
    sigmoid,
    tanh,
    softmax,
};

/// Dynamic heterogeneous layer container supporting any mix of `zoro.nn` layers, activations,
/// pooling, and flattening — with full comptime `module` reflection (`AdamW.forModel`,
/// `nn.paramCount`, `nn.train`/`nn.eval`, and `io.saveSafetensors` all work automatically!).
pub const Sequential = struct {
    pub const Layer = union(enum) {
        linear: Linear,
        conv1d: Conv1d,
        conv2d: Conv2d,
        conv_transpose2d: ConvTranspose2d,
        batch_norm2d: BatchNorm2d,
        layer_norm: LayerNorm,
        rms_norm: RMSNorm,
        dropout: Dropout,
        mha: MultiHeadAttention,
        transformer_block: TransformerBlock,
        pos_enc: PositionalEncoding,
        activation: Activation,
        leaky_relu: f32,
        max_pool2d: struct { kernel: usize, stride: usize },
        avg_pool2d: struct { kernel: usize, stride: usize },
        flatten,

        pub fn deinit(self: *Layer) void {
            switch (self.*) {
                .linear => |*l| l.deinit(),
                .conv1d => |*l| l.deinit(),
                .conv2d => |*l| l.deinit(),
                .conv_transpose2d => |*l| l.deinit(),
                .batch_norm2d => |*l| l.deinit(),
                .layer_norm => |*l| l.deinit(),
                .rms_norm => |*l| l.deinit(),
                .mha => |*l| l.deinit(),
                .transformer_block => |*l| l.deinit(),
                .pos_enc => |*l| l.deinit(),
                else => {},
            }
        }
    };

    allocator: std.mem.Allocator,
    layers: std.ArrayList(Layer) = .empty,

    pub fn init(ctx: *Context) Sequential {
        return .{ .allocator = ctx.allocator };
    }

    pub fn deinit(self: *Sequential) void {
        for (self.layers.items) |*l| l.deinit();
        self.layers.deinit(self.allocator);
    }

    pub fn len(self: Sequential) usize {
        return self.layers.items.len;
    }

    /// Appends any `zoro.nn` layer (`Linear`, `Conv1d`, `Conv2d`, `Dropout`, `LayerNorm`, `RMSNorm`,
    /// `BatchNorm2d`, `MultiHeadAttention`, `TransformerBlock`, `PositionalEncoding`), `Activation`,
    /// or `Sequential.Layer` to the container (taking ownership of heap resources).
    pub fn add(self: *Sequential, item: anytype) !void {
        const T = @TypeOf(item);
        const wrapped: Layer = switch (T) {
            Layer => item,
            Linear => .{ .linear = item },
            Conv1d => .{ .conv1d = item },
            Conv2d => .{ .conv2d = item },
            ConvTranspose2d => .{ .conv_transpose2d = item },
            BatchNorm2d => .{ .batch_norm2d = item },
            LayerNorm => .{ .layer_norm = item },
            RMSNorm => .{ .rms_norm = item },
            Dropout => .{ .dropout = item },
            MultiHeadAttention => .{ .mha = item },
            TransformerBlock => .{ .transformer_block = item },
            PositionalEncoding => .{ .pos_enc = item },
            Activation => .{ .activation = item },
            else => @compileError("Unsupported layer type passed to Sequential.add: " ++ @typeName(T)),
        };
        try self.layers.append(self.allocator, wrapped);
    }

    /// Convenience helper to append a stateless activation (e.g. `try model.addAct(.relu)`).
    pub fn addAct(self: *Sequential, act: Activation) !void {
        try self.layers.append(self.allocator, .{ .activation = act });
    }

    pub fn addLayer(self: *Sequential, l: Layer) !void {
        try self.layers.append(self.allocator, l);
    }

    pub fn forward(self: *Sequential, x: ag.Var) ag.Var {
        var cur = x;
        for (self.layers.items) |*l| {
            cur = switch (l.*) {
                .linear => |*m| m.forward(cur),
                .conv1d => |*m| m.forward(cur),
                .conv2d => |*m| m.forward(cur),
                .conv_transpose2d => |*m| m.forward(cur),
                .batch_norm2d => |*m| m.forward(cur),
                .layer_norm => |*m| m.forward(cur),
                .rms_norm => |*m| m.forward(cur),
                .dropout => |m| m.forward(cur),
                .mha => |*m| m.forward(cur),
                .transformer_block => |*m| m.forward(cur),
                .pos_enc => |*m| m.forward(cur),
                .activation => |act| switch (act) {
                    .relu => cur.relu(),
                    .gelu => cur.gelu(),
                    .silu => cur.silu(),
                    .sigmoid => cur.sigmoid(),
                    .tanh => cur.tanh(),
                    .softmax => cur.softmax(),
                },
                .leaky_relu => |alpha| cur.leakyRelu(alpha),
                .max_pool2d => |p| cur.maxPool2d(p.kernel, p.stride),
                .avg_pool2d => |p| cur.avgPool2d(p.kernel, p.stride),
                .flatten => cur.flatten(),
            };
        }
        return cur;
    }

    pub fn call(self: *Sequential, x: ag.Var) ag.Var {
        return self.forward(x);
    }
};

test "Batched TransformerBlock and GRUCell forward + backward converge" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();
    const optim = @import("optim.zig");

    // 1) Batched 3D TransformerBlock [B=2, T=4, D=8]
    {
        var blk = try TransformerBlock.init(ctx, 8, 2, .{ .mlp_hidden = 16, .causal = true });
        defer blk.deinit();
        var opt = try optim.AdamW.forModel(ctx, &blk, .{ .lr = 0.05 });
        defer opt.deinit();

        const x_t = try ctx.randUniform(&.{ 2, 4, 8 }, -1, 1);
        defer ctx.freeTensor(x_t);
        const y_t = try ctx.zeros(&.{ 2, 4, 8 });
        defer ctx.freeTensor(y_t);

        var tape = ag.Tape.init(ctx);
        defer tape.deinit();

        var first_loss: f32 = 0;
        var last_loss: f32 = 0;
        for (0..10) |step| {
            tape.reset();
            opt.zeroGrad();
            const loss = tape.input(x_t).apply(&blk).mseLoss(y_t);
            const val = try loss.item();
            if (step == 0) first_loss = val;
            last_loss = val;
            try tape.backward(loss);
            opt.step();
        }
        try std.testing.expect(last_loss < first_loss * 0.5);
    }

    // 2) GRUCell sequence step
    {
        var gru = try GRUCell.init(ctx, 4, 6);
        defer gru.deinit();
        var opt = try optim.AdamW.forModel(ctx, &gru, .{ .lr = 0.05 });
        defer opt.deinit();

        const x0 = try ctx.randUniform(&.{ 2, 4 }, -1, 1);
        defer ctx.freeTensor(x0);
        const h0 = try ctx.zeros(&.{ 2, 6 });
        defer ctx.freeTensor(h0);
        const tgt = try ctx.ones(&.{ 2, 6 });
        defer ctx.freeTensor(tgt);

        var tape = ag.Tape.init(ctx);
        defer tape.deinit();

        var l0: f32 = 0;
        var l1: f32 = 0;
        for (0..15) |s| {
            tape.reset();
            opt.zeroGrad();
            const h1 = gru.step(tape.input(x0), tape.input(h0));
            const h2 = gru.step(tape.input(x0), h1);
            const loss = h2.mseLoss(tgt);
            const val = try loss.item();
            if (s == 0) l0 = val;
            l1 = val;
            try loss.backward();
            opt.step();
        }
        try std.testing.expect(l1 < l0 * 0.5);
    }
}

test "Conv1d, EmbeddingBag, PositionalEncoding, CrossAttention, LSTM, and Sequential forward + backward" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 99 });
    defer ctx.destroy();
    const optim = @import("optim.zig");
    const mod = @import("module.zig");
    const eps: f32 = 1e-3;

    // 1) Conv1d finite-difference gradient check (with padding=1, dilation=2)
    {
        var conv = try Conv1d.init(ctx, 2, 3, 3, .{ .stride = 1, .padding = 1, .dilation = 2 });
        defer conv.deinit();
        const x_in = try ctx.randUniform(&.{ 1, 2, 8 }, -1, 1);
        defer ctx.freeTensor(x_in);
        const tgt = try ctx.zeros(&.{ 1, 3, 6 });
        defer ctx.freeTensor(tgt);

        var tape = ag.Tape.init(ctx);
        defer tape.deinit();
        const loss = conv.forward(tape.input(x_in)).mseLoss(tgt);
        try tape.backward(loss);

        for (0..6) |i| {
            const orig = conv.w.data.data[i];
            conv.w.data.data[i] = orig + eps;
            tape.reset();
            const lp = try conv.forward(tape.input(x_in)).mseLoss(tgt).item();
            conv.w.data.data[i] = orig - eps;
            tape.reset();
            const lm = try conv.forward(tape.input(x_in)).mseLoss(tgt).item();
            conv.w.data.data[i] = orig;
            try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), conv.w.grad.data[i], 2e-3);
        }
    }

    // 2) EmbeddingBag (mean, sum, max) finite-difference gradient check
    {
        const ids = [_]u32{ 1, 3, 2, 0, 1, 4 };
        const offsets = [_]u32{ 0, 2, 5 };
        const tgt = try ctx.ones(&.{ 3, 4 });
        defer ctx.freeTensor(tgt);

        inline for ([_]EmbeddingBag.Mode{ .sum, .mean, .max }) |mode| {
            var bag = try EmbeddingBag.init(ctx, 5, 4, .{ .mode = mode });
            defer bag.deinit();
            var tape = ag.Tape.init(ctx);
            defer tape.deinit();
            const loss = bag.forward(&tape, &ids, &offsets).mseLoss(tgt);
            try tape.backward(loss);

            for (0..bag.weight.data.data.len) |i| {
                const orig = bag.weight.data.data[i];
                bag.weight.data.data[i] = orig + eps;
                tape.reset();
                const lp = try bag.forward(&tape, &ids, &offsets).mseLoss(tgt).item();
                bag.weight.data.data[i] = orig - eps;
                tape.reset();
                const lm = try bag.forward(&tape, &ids, &offsets).mseLoss(tgt).item();
                bag.weight.data.data[i] = orig;
                try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), bag.weight.grad.data[i], 3e-3);
            }
        }
    }

    // 3) CrossAttention (different seq lengths T_q=3, T_kv=5) gradient check
    {
        var xattn = try CrossAttention.init(ctx, 8, 2, .{});
        defer xattn.deinit();
        const dec = try ctx.randUniform(&.{ 3, 8 }, -0.5, 0.5);
        defer ctx.freeTensor(dec);
        const enc = try ctx.randUniform(&.{ 5, 8 }, -0.5, 0.5);
        defer ctx.freeTensor(enc);
        const tgt = try ctx.zeros(&.{ 3, 8 });
        defer ctx.freeTensor(tgt);

        var tape = ag.Tape.init(ctx);
        defer tape.deinit();
        const loss = xattn.forward(tape.input(dec), tape.input(enc)).mseLoss(tgt);
        try tape.backward(loss);

        for (0..6) |i| {
            const orig = xattn.k_proj.w.data.data[i];
            xattn.k_proj.w.data.data[i] = orig + eps;
            tape.reset();
            const lp = try xattn.forward(tape.input(dec), tape.input(enc)).mseLoss(tgt).item();
            xattn.k_proj.w.data.data[i] = orig - eps;
            tape.reset();
            const lm = try xattn.forward(tape.input(dec), tape.input(enc)).mseLoss(tgt).item();
            xattn.k_proj.w.data.data[i] = orig;
            try std.testing.expectApproxEqAbs((lp - lm) / (2 * eps), xattn.k_proj.w.grad.data[i], 3e-3);
        }
    }

    // 4) LSTM sequence convergence (both 2D [T, D] and 3D [B, T, D])
    {
        var lstm = try LSTM.init(ctx, 4, 6, .{});
        defer lstm.deinit();
        var opt = try optim.AdamW.forModel(ctx, &lstm, .{ .lr = 0.05 });
        defer opt.deinit();

        const seq_x = try ctx.randUniform(&.{ 2, 3, 4 }, -1, 1);
        defer ctx.freeTensor(seq_x);
        const tgt = try ctx.ones(&.{ 2, 6 });
        defer ctx.freeTensor(tgt);

        var tape = ag.Tape.init(ctx);
        defer tape.deinit();

        var l0: f32 = 0;
        var l1: f32 = 0;
        for (0..15) |s| {
            tape.reset();
            opt.zeroGrad();
            const out = lstm.forward(tape.input(seq_x), null, null);
            try std.testing.expectEqualSlices(usize, &.{ 2, 3, 6 }, out.output.dims());
            const loss = out.h.mseLoss(tgt);
            const v = try loss.item();
            if (s == 0) l0 = v;
            l1 = v;
            try tape.backward(loss);
            opt.step();
        }
        try std.testing.expect(l1 < l0 * 0.5);
    }

    // 5) Sequential + PositionalEncoding + AdamW.forModel + nn.eval reflection!
    {
        var seq_net = Sequential.init(ctx);
        defer seq_net.deinit();
        try seq_net.add(try PositionalEncoding.init(ctx, .{ .max_len = 16, .dim = 4, .mode = .sinusoidal }));
        try seq_net.add(try Linear.init(ctx, 4, 8, .{}));
        try seq_net.addAct(.relu);
        try seq_net.add(Dropout.init(0.2));
        try seq_net.add(try Linear.init(ctx, 8, 2, .{}));

        try std.testing.expectEqual(@as(usize, 4 * 8 + 8 + 8 * 2 + 2), mod.paramCount(&seq_net));
        var opt = try optim.AdamW.forModel(ctx, &seq_net, .{ .lr = 0.05 });
        defer opt.deinit();

        const x_seq = try ctx.randUniform(&.{ 3, 4 }, -1, 1);
        defer ctx.freeTensor(x_seq);
        const y_seq = try ctx.zeros(&.{ 3, 2 });
        defer ctx.freeTensor(y_seq);

        mod.eval(&seq_net); // Disables Dropout inside Sequential automatically!
        var tape = ag.Tape.init(ctx);
        defer tape.deinit();
        var f_loss: f32 = 0;
        var e_loss: f32 = 0;
        for (0..20) |s| {
            tape.reset();
            opt.zeroGrad();
            const loss = seq_net.forward(tape.input(x_seq)).mseLoss(y_seq);
            const v = try loss.item();
            if (s == 0) f_loss = v;
            e_loss = v;
            try tape.backward(loss);
            opt.step();
        }
        try std.testing.expect(e_loss < f_loss * 0.3);
    }
}

test "layer forward shapes for 2D and batched 3D inputs" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 3 });
    defer ctx.destroy();

    var linear = try Linear.init(ctx, 4, 6, .{ .init = .xavier_uniform });
    defer linear.deinit();
    var norm = try LayerNorm.init(ctx, 6, .{});
    defer norm.deinit();
    var rms = try RMSNorm.init(ctx, 6, .{});
    defer rms.deinit();
    var emb = try Embedding.init(ctx, 10, 6, .{});
    defer emb.deinit();

    var tape = ag.Tape.init(ctx);
    defer tape.deinit();

    var x2_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const x2 = tape.input(ctx.tensor(&.{ 2, 4 }, &x2_buf));
    const y2 = linear.forward(x2);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 6 }, y2.dims());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 6 }, norm.forward(y2).dims());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 6 }, rms.forward(y2).dims());

    var x3_buf: [2 * 3 * 4]f32 = undefined;
    for (&x3_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) - 2.0;
    const x3 = tape.input(ctx.tensor(&.{ 2, 3, 4 }, &x3_buf));
    const y3 = linear.forward(x3);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3, 6 }, y3.dims());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3, 6 }, norm.forward(y3).dims());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3, 6 }, rms.forward(y3).dims());

    const ids = [_]u32{ 1, 5, 9 };
    try std.testing.expectEqualSlices(usize, &[_]usize{ 3, 6 }, emb.forward(&tape, &ids).dims());
    const batched_ids = [_]u32{ 0, 1, 2, 3, 4, 5 };
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3, 6 }, emb.forwardBatched(&tape, 2, 3, &batched_ids).dims());
}

test "conv2d, pooling and batchnorm forward shapes" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var conv = try Conv2d.init(ctx, 1, 4, 3, .{ .stride = 2, .padding = 1 });
    defer conv.deinit();
    var bn = try BatchNorm2d.init(ctx, 4, .{});
    defer bn.deinit();

    var tape = ag.Tape.init(ctx);
    defer tape.deinit();

    var img_buf: [6 * 6]f32 = undefined;
    for (&img_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 9)) / 9.0;
    const img = tape.input(ctx.tensor(&.{ 1, 1, 6, 6 }, &img_buf));

    const conv_out = conv.forward(img);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 3, 3 }, conv_out.dims());

    const bn_out = bn.forward(conv_out);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 3, 3 }, bn_out.dims());

    const mp = bn_out.maxPool2d(2, 1);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 2, 2 }, mp.dims());
    const ap = bn_out.avgPool2d(2, 1);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 2, 2 }, ap.dims());

    // BatchNorm running stats update in training mode but not in eval mode.
    const module = @import("module.zig");
    const rm_before = try ctx.allocator.dupe(f32, bn.running_mean);
    defer ctx.allocator.free(rm_before);
    _ = bn.forward(conv.forward(img));
    try std.testing.expect(!std.mem.eql(f32, rm_before, bn.running_mean));

    module.eval(&bn);
    const rm_eval = try ctx.allocator.dupe(f32, bn.running_mean);
    defer ctx.allocator.free(rm_eval);
    _ = bn.forward(conv.forward(img));
    try std.testing.expectEqualSlices(f32, rm_eval, bn.running_mean);
}

test "MultiHeadAttention preserves [T,D] and [B,T,D] shapes" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1, .seed = 8 });
    defer ctx.destroy();

    var mha = try MultiHeadAttention.init(ctx, 8, 2, .{ .causal = true });
    defer mha.deinit();

    var tape = ag.Tape.init(ctx);
    defer tape.deinit();

    var x_buf: [4 * 8]f32 = undefined;
    for (&x_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3;
    const x = tape.input(ctx.tensor(&.{ 4, 8 }, &x_buf));
    try std.testing.expectEqualSlices(usize, &[_]usize{ 4, 8 }, mha.forward(x).dims());

    var xb_buf: [2 * 4 * 8]f32 = undefined;
    for (&xb_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.2 - 0.4;
    const xb = tape.input(ctx.tensor(&.{ 2, 4, 8 }, &xb_buf));
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 4, 8 }, mha.forward(xb).dims());

    // Direct 3D SDPA on [H, T, D] tensors.
    var q_buf: [2 * 3 * 2]f32 = undefined;
    for (&q_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 3)) - 1.0;
    const q = tape.input(ctx.tensor(&.{ 2, 3, 2 }, &q_buf));
    const attn = q.sdpa(q, q, true);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3, 2 }, attn.dims());
}

test "Dropout layer honors train/eval mode" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    var tape = ag.Tape.init(ctx);
    defer tape.deinit();

    var x_buf = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const x = tape.input(ctx.tensor(&.{ 8, 1 }, &x_buf));

    var drop = Dropout.init(0.5);
    const train_out = drop.forward(x).value();
    var zeros: usize = 0;
    for (train_out.data) |v| {
        if (v == 0.0) zeros += 1;
    }
    try std.testing.expect(zeros > 0);

    drop.training = false;
    const eval_out = drop.forward(x).value();
    try std.testing.expectEqualSlices(f32, x_buf[0..], eval_out.data[0..8]);
}
