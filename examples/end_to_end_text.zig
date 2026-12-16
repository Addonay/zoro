//! End-to-end character-level tiny language model.
//!
//! Architecture: `Embedding(V, D)` -> causal `TransformerBlock` -> `Linear(D, V)` lm_head.
//! A small hardcoded corpus is tokenized at the character level; mini-batches of random
//! substrings of length T teach next-character prediction with `AdamW` +
//! `CosineAnnealingLR`, followed by greedy sampling from a prompt.

const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const CharLM = struct {
    emb: nn.Embedding,
    block: nn.TransformerBlock,
    head: nn.Linear,
    vocab: usize,
    dim: usize,

    fn init(ctx: *zoro.Context, vocab: usize, dim: usize, heads: usize) !CharLM {
        return .{
            .emb = try nn.Embedding.init(ctx, vocab, dim, .{}),
            .block = try nn.TransformerBlock.init(ctx, dim, heads, .{ .mlp_hidden = dim * 2, .causal = true }),
            .head = try nn.Linear.init(ctx, dim, vocab, .{ .init = .xavier_uniform }),
            .vocab = vocab,
            .dim = dim,
        };
    }

    /// Batched training forward: `[B, T]` ids -> `[B * T, vocab]` logits.
    fn forwardBatched(self: *CharLM, tape: *nn.Tape, batch: usize, seq: usize, ids: []const u32) nn.Var {
        var h = self.emb.forwardBatched(tape, batch, seq, ids);
        h = h.layer(&self.block);
        return h.reshape(&.{ batch * seq, self.dim }).apply(&self.head);
    }

    /// Single-sequence inference forward: `[T]` ids -> `[T, vocab]` logits.
    fn forwardSeq(self: *CharLM, tape: *nn.Tape, ids: []const u32) nn.Var {
        var h = self.emb.forward(tape, ids);
        h = h.layer(&self.block);
        return h.layer(&self.head);
    }
};

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = try zoro.Context.create(init.gpa, .{ .seed = 42 });
    defer ctx.destroy();

    // ------------------------------------------------------------------
    // Hardcoded corpus + character vocabulary (order of first appearance).
    // ------------------------------------------------------------------
    const corpus =
        "the quick brown fox jumps over the lazy dog. " ++
        "the quick brown fox jumps over the lazy dog. " ++
        "the quick brown fox jumps over the lazy dog. " ++
        "the quick brown fox jumps over the lazy dog. ";

    var vocab_buf: [96]u8 = undefined;
    var vocab_len: usize = 0;
    for (corpus) |ch| {
        if (std.mem.indexOfScalar(u8, vocab_buf[0..vocab_len], ch) == null) {
            vocab_buf[vocab_len] = ch;
            vocab_len += 1;
        }
    }
    const vocab = vocab_buf[0..vocab_len];

    const ids = try ctx.allocator.alloc(u32, corpus.len);
    defer ctx.free(ids);
    for (corpus, 0..) |ch, i| {
        ids[i] = @intCast(std.mem.indexOfScalar(u8, vocab, ch).?);
    }

    const dim = 24;
    const heads = 2;
    const seq_len = 16;
    const batch_size = 8;
    const steps = 120;

    var model = try CharLM.init(ctx, vocab_len, dim, heads);
    defer nn.deinitModel(&model);
    try out.print("CharLM: vocab={d}, dim={d}, heads={d}, params={d}\n", .{
        vocab_len, dim, heads, nn.paramCount(&model),
    });

    var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 0.01, .weight_decay = 0.01 });
    defer opt.deinit();
    const sched = zoro.optim.CosineAnnealingLR{
        .max_lr = 0.01,
        .min_lr = 0.0005,
        .warmup_steps = 10,
        .total_steps = steps,
    };

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    // ------------------------------------------------------------------
    // Training on random substrings of the corpus (manual mini-batches).
    // ------------------------------------------------------------------
    const rng = ctx.rng();
    const max_start = corpus.len - seq_len - 1;

    var ids_batch: [batch_size * seq_len]u32 = undefined;
    var tgt_batch: [batch_size * seq_len]u8 = undefined;

    for (0..steps) |step| {
        for (0..batch_size) |bi| {
            const start = rng.intRangeAtMost(usize, 0, max_start);
            for (0..seq_len) |ti| {
                ids_batch[bi * seq_len + ti] = ids[start + ti];
                tgt_batch[bi * seq_len + ti] = @intCast(ids[start + ti + 1]);
            }
        }

        tape.reset();
        opt.zeroGrad();
        opt.setLr(sched.lrAt(step));

        const logits = model.forwardBatched(&tape, batch_size, seq_len, &ids_batch);
        const loss = logits.crossEntropy(&tgt_batch);
        const loss_value = try loss.item();
        try tape.backward(loss);
        _ = opt.clipGradNorm(1.0);
        opt.step();

        if (step % 20 == 0 or step == steps - 1) {
            try out.print("step {d:3}: lr={d:.5} loss={d:.4}\n", .{ step, sched.lrAt(step), loss_value });
            try out.flush();
        }
    }

    // ------------------------------------------------------------------
    // Greedy sampling from the prompt "the ".
    // ------------------------------------------------------------------
    const prompt = "the ";
    var gen_ids: [160]u32 = undefined;
    var gen_len: usize = 0;
    var text_buf: [200]u8 = undefined;
    var text_len: usize = 0;
    for (prompt) |ch| {
        gen_ids[gen_len] = @intCast(std.mem.indexOfScalar(u8, vocab, ch).?);
        gen_len += 1;
        text_buf[text_len] = ch;
        text_len += 1;
    }

    const gen_chars = 32;
    for (0..gen_chars) |_| {
        tape.reset();
        const logits = model.forwardSeq(&tape, gen_ids[0..gen_len]);
        try tape.check();
        const row = logits.value().rowSlice(gen_len - 1);
        const next = zoro.core.ops.argmaxSlice(f32, row);
        gen_ids[gen_len] = @intCast(next);
        gen_len += 1;
        text_buf[text_len] = vocab[next];
        text_len += 1;
    }

    try out.print("\ngreedy sample ({d} chars from \"{s}\"):\n{s}\n", .{ gen_chars, prompt, text_buf[0..text_len] });
    try out.flush();
}
