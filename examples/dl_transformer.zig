const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

/// Showcases `zoro.nn`'s immaculate DX:
/// - Plain Zig struct model -> 1-line `nn.deinitModel` & `optim.AdamW.forModel`
/// - Fluent `Var` chaining (`x.layer(&blk).layer(&m.lm_head).crossEntropy(...)`)
/// - True batched `[B=2, T=8, D=16]` causal Transformer with `CosineAnnealingLR` + `AdamW`
const TinyGPT = struct {
    tok_emb: nn.Embedding,
    blocks: [2]nn.TransformerBlock,
    final_norm: nn.RMSNorm,
    lm_head: nn.Linear,

    fn init(ctx: *zoro.Context, vocab: usize, dim: usize, heads: usize) !TinyGPT {
        return .{
            .tok_emb = try nn.Embedding.init(ctx, vocab, dim, .{}),
            .blocks = .{
                try nn.TransformerBlock.init(ctx, dim, heads, .{ .mlp_hidden = dim * 2, .causal = true }),
                try nn.TransformerBlock.init(ctx, dim, heads, .{ .mlp_hidden = dim * 2, .causal = true }),
            },
            .final_norm = try nn.RMSNorm.init(ctx, dim, .{}),
            .lm_head = try nn.Linear.init(ctx, dim, vocab, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *TinyGPT, tape: *nn.Tape, batch: usize, seq: usize, ids: []const u32) nn.Var {
        var h = self.tok_emb.forwardBatched(tape, batch, seq, ids);
        for (&self.blocks) |*blk| h = h.layer(blk);
        return h.layer(&self.final_norm).layer(&self.lm_head);
    }
};

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const vocab = 8;
    const batch = 2;
    const seq = 8;

    // 2 sequences in parallel: ascending (0..7) and descending (7..0)
    const inputs = [_]u32{
        0, 1, 2, 3, 4, 5, 6, 7,
        7, 6, 5, 4, 3, 2, 1, 0,
    };
    const targets = [_]u8{
        1, 2, 3, 4, 5, 6, 7, 0,
        6, 5, 4, 3, 2, 1, 0, 7,
    };

    var model = try TinyGPT.init(ctx, vocab, 16, 2);
    defer nn.deinitModel(&model);
    try out.print("TinyGPT (2 blocks, batched [B=2, T=8]) | params = {d}\n", .{nn.paramCount(&model)});

    var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 0.02, .weight_decay = 0.01 });
    defer opt.deinit();
    const sched = zoro.optim.CosineAnnealingLR{ .max_lr = 0.02, .min_lr = 0.001, .warmup_steps = 20, .total_steps = 200 };

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    for (0..200) |step| {
        tape.reset();
        opt.zeroGrad();
        opt.setLr(sched.lrAt(step));

        const loss = model.forward(&tape, batch, seq, &inputs)
            .reshape(&.{ batch * seq, vocab })
            .crossEntropy(&targets);
        try tape.backward(loss);
        _ = opt.clipGradNorm(1.0);
        opt.step();

        if (step % 50 == 0 or step == 199) {
            try out.print("step {d:3}: loss = {d:.5}\n", .{ step, try loss.item() });
        }
    }

    tape.reset();
    const logits = model.forward(&tape, batch, seq, &inputs).reshape(&.{ batch * seq, vocab });
    try tape.check();

    var correct: usize = 0;
    for (0..batch * seq) |i| {
        if (zoro.core.ops.argmaxSlice(f32, logits.value().rowSlice(i)) == targets[i]) correct += 1;
    }
    try out.print("Exact next-token accuracy: {d}/{d}\n", .{ correct, batch * seq });
    try out.flush();
}
