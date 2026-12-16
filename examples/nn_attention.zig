const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const AttnModel = struct {
    attn: nn.MultiHeadAttention,
    head: nn.Linear,

    fn init(ctx: *zoro.Context) !AttnModel {
        return .{
            .attn = try nn.MultiHeadAttention.init(ctx, 8, 2, .{ .causal = true }),
            .head = try nn.Linear.init(ctx, 8, 8, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *AttnModel, x: nn.Var) nn.Var {
        return x.layer(&self.attn).layer(&self.head);
    }
};

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    // --- Direct 3D scaled dot-product attention [heads, seq, head_dim] ---
    const q = try ctx.randUniform(&.{ 2, 4, 3 }, -1, 1);
    defer ctx.freeTensor(q);
    const k = try ctx.randUniform(&.{ 2, 4, 3 }, -1, 1);
    defer ctx.freeTensor(k);
    const v = try ctx.randUniform(&.{ 2, 4, 3 }, -1, 1);
    defer ctx.freeTensor(v);
    const sdpa_out = tape.input(q).sdpa(tape.input(k), tape.input(v), true);
    try tape.check();
    try out.print("sdpa 3D [2,4,3] -> {any}, first={d:.4}\n", .{ sdpa_out.dims(), sdpa_out.value().data[0] });

    var model = try AttnModel.init(ctx);
    defer nn.deinitModel(&model);
    try out.print("AttnModel params = {d}\n", .{nn.paramCount(&model)});

    // --- Forward on unbatched [T, D] and batched [B, T, D] ---
    const x_t = try ctx.randUniform(&.{ 5, 8 }, -1, 1);
    defer ctx.freeTensor(x_t);
    const y_t = model.forward(tape.input(x_t));
    try tape.check();
    try out.print("MHA unbatched [5,8] -> {any}\n", .{y_t.dims()});

    const x_b = try ctx.randUniform(&.{ 2, 5, 8 }, -1, 1);
    defer ctx.freeTensor(x_b);
    const y_b = model.forward(tape.input(x_b));
    try tape.check();
    try out.print("MHA batched   [2,5,8] -> {any}\n", .{y_b.dims()});

    // --- Backward + a few AdamW steps reducing MSE loss ---
    var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 0.02, .weight_decay = 0.01 });
    defer opt.deinit();

    const xb = try ctx.randUniform(&.{ 4, 8 }, -1, 1);
    defer ctx.freeTensor(xb);
    const yb = try ctx.zeros(&.{ 4, 8 });
    defer ctx.freeTensor(yb);

    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    for (0..30) |step| {
        tape.reset();
        opt.zeroGrad();
        const loss = model.forward(tape.input(xb)).mseLoss(yb);
        const val = try loss.item();
        if (step == 0) first_loss = val;
        last_loss = val;
        try tape.backward(loss);
        _ = opt.clipGradNorm(1.0);
        opt.step();
        if (step % 5 == 0 or step == 29) {
            try out.print("  step {d:2}: loss = {d:.6}\n", .{ step, val });
        }
    }
    try out.print("causal MHA loss before={d:.6} after={d:.6}\n", .{ first_loss, last_loss });

    // --- Batched backward pass ---
    const yb_batched = try ctx.zeros(&.{ 2, 5, 8 });
    defer ctx.freeTensor(yb_batched);
    tape.reset();
    const batched_loss = model.forward(tape.input(x_b)).mseLoss(yb_batched);
    try tape.check();
    try tape.backward(batched_loss);
    try out.print("batched backward loss={d:.6}, q_proj grad[0,0]={d:.6}\n", .{
        try batched_loss.item(),
        model.attn.q_proj.w.grad.data[0],
    });

    try out.flush();
}
