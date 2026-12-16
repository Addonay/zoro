//! End-to-end CNN on synthetic 8x8 grayscale "digit" images (no external dataset).
//!
//! Three separable pattern classes are generated in code (vertical bar, horizontal bar,
//! diagonal cross) with pixel noise. The model is a tiny CNN:
//!   Conv2d(1->4, k=3) -> BatchNorm2d(4) -> ReLU -> MaxPool2d(2) -> reshape -> Linear(36->3)
//! trained with `zoro.nn.Tape` + `AdamW` and softmax cross-entropy, then evaluated for
//! accuracy in eval mode (BatchNorm running statistics).

const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const Cnn = struct {
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    fc: nn.Linear,

    fn init(ctx: *zoro.Context) !Cnn {
        return .{
            .conv = try nn.Conv2d.init(ctx, 1, 4, 3, .{ .stride = 1, .padding = 0 }),
            .bn = try nn.BatchNorm2d.init(ctx, 4, .{}),
            .fc = try nn.Linear.init(ctx, 4 * 3 * 3, 3, .{ .init = .xavier_uniform }),
        };
    }

    /// x: `[B, 1, 8, 8]` -> logits `[B, 3]`.
    fn forward(self: *Cnn, x: nn.Var) nn.Var {
        const h = x.apply(&self.conv).apply(&self.bn).relu().maxPool2d(2, 2);
        const batch = h.value().shape[0];
        return h.reshape(&.{ batch, 4 * 3 * 3 }).apply(&self.fc);
    }
};

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = try zoro.Context.create(init.gpa, .{ .seed = 7 });
    defer ctx.destroy();

    const rng = ctx.rng();

    // ------------------------------------------------------------------
    // Synthetic dataset: 120 images (40 per class), flattened to [N, 64].
    // ------------------------------------------------------------------
    const per_class = 40;
    const n = per_class * 3;
    const side = 8;
    const pixels = side * side;

    const images = try ctx.zeros(&.{ n, pixels });
    defer ctx.freeTensor(images);
    const labels = try ctx.allocator.alloc(u8, n);
    defer ctx.free(labels);

    for (0..n) |i| {
        const cls = i % 3;
        for (0..pixels) |p| {
            const row = p / side;
            const col = p % side;
            var v: f32 = 0.05; // dark background
            switch (cls) {
                0 => v = if (col >= 3 and col <= 4) 1.0 else v, // vertical bar
                1 => v = if (row >= 3 and row <= 4) 1.0 else v, // horizontal bar
                else => v = if (row == col or row + col == side - 1) 1.0 else v, // X
            }
            images.at2(i, p).* = v + (rng.float(f32) - 0.5) * 0.10;
        }
        labels[i] = @intCast(cls);
    }

    var model = try Cnn.init(ctx);
    defer nn.deinitModel(&model);

    var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 0.01, .weight_decay = 0.01 });
    defer opt.deinit();

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    try out.print("CNN: {d} params | images: {d}x{d} ({d} classes, {d} samples)\n", .{
        nn.paramCount(&model), side, side, 3, n,
    });

    // ------------------------------------------------------------------
    // Training.
    // ------------------------------------------------------------------
    const batch_size = 16;
    const epochs = 20;

    const x_batch = try ctx.zeros(&.{ batch_size, pixels });
    defer ctx.freeTensor(x_batch);
    const y_batch = try ctx.allocator.alloc(u8, batch_size);
    defer ctx.free(y_batch);
    const order = try ctx.allocator.alloc(usize, n);
    defer ctx.free(order);
    for (order, 0..) |*slot, i| slot.* = i;

    var step: usize = 0;
    var last_loss: f32 = 0;
    for (0..epochs) |epoch| {
        rng.shuffle(usize, order);
        var start: usize = 0;
        while (start < n) : (start += batch_size) {
            const cur = @min(batch_size, n - start);
            for (0..cur) |i| {
                @memcpy(x_batch.rowSlice(i), images.rowSlice(order[start + i]));
                y_batch[i] = labels[order[start + i]];
            }

            // [cur, 64] -> [cur, 1, 8, 8]
            const xb4 = x_batch.sliceRows(0, cur).reshape(&.{ cur, 1, side, side });

            tape.reset();
            opt.zeroGrad();
            const loss = model.forward(tape.input(xb4)).crossEntropy(y_batch[0..cur]);
            const loss_value = try loss.item();
            try tape.backward(loss);
            opt.step();

            last_loss = loss_value;
            if (step % 20 == 0) {
                try out.print("epoch {d:2} step {d:3}: loss = {d:.4}\n", .{ epoch + 1, step, loss_value });
                try out.flush();
            }
            step += 1;
        }
    }
    try out.print("final step loss = {d:.4}\n", .{last_loss});

    // ------------------------------------------------------------------
    // Evaluation in eval mode (BatchNorm uses running mean/var).
    // ------------------------------------------------------------------
    nn.eval(&model);
    defer nn.train(&model);

    var correct: usize = 0;
    var idx: usize = 0;
    while (idx < n) : (idx += 32) {
        const cur = @min(32, n - idx);
        const xb4 = images.sliceRows(idx, idx + cur).reshape(&.{ cur, 1, side, side });
        tape.reset();
        const logits = model.forward(tape.input(xb4));
        try tape.check();
        const values = logits.value();
        for (0..cur) |i| {
            if (zoro.core.ops.argmaxSlice(f32, values.rowSlice(i)) == labels[idx + i]) correct += 1;
        }
    }

    const acc = @as(f32, @floatFromInt(correct)) / @as(f32, @floatFromInt(n));
    try out.print("eval accuracy: {d}/{d} = {d:.2}%\n", .{ correct, n, acc * 100.0 });
    try out.flush();
}
