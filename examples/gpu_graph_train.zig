//! Resident Vulkan GPU MLP training: `zoro.gpu.Graph` + `zoro.gpu.Linear` + `GpuAdamW`.
//!
//! Everything (parameters, activations, gradients, optimizer state) stays in GPU memory:
//! one `begin()/flush()` pair records a full forward + backward + AdamW step. Only the
//! tiny logits tensor is read back (through persistently mapped host memory) to print the
//! per-step loss. Degrades gracefully on machines without a Vulkan compute device.

const std = @import("std");
const zoro = @import("zoro");

/// CPU-side softmax cross-entropy used only to display the GPU-computed loss.
fn cpuCrossEntropy(logits: []const f32, labels: []const u32, classes: usize) f32 {
    var total: f32 = 0;
    for (labels, 0..) |label, i| {
        const row = logits[i * classes .. (i + 1) * classes];
        var max_z: f32 = -std.math.inf(f32);
        for (row) |z| max_z = @max(max_z, z);
        var sum_exp: f32 = 0;
        for (row) |z| sum_exp += @exp(z - max_z);
        total += -(row[label] - max_z) + @log(sum_exp);
    }
    return total / @as(f32, @floatFromInt(labels.len));
}

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 42 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s}) - skipping\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    try out.print("device: {s}\n", .{ctx.deviceName()});

    // ------------------------------------------------------------------
    // Tiny 3-class, 2-feature dataset (24 samples, balanced classes).
    // ------------------------------------------------------------------
    const n = 24;
    const classes = 3;
    const centers = [classes][2]f32{ .{ -1.2, -0.4 }, .{ 1.4, -0.6 }, .{ 0.1, 1.6 } };

    const rng = ctx.rng();
    var xs: [n * 2]f32 = undefined;
    var ys: [n]u32 = undefined;
    for (0..n) |i| {
        const c = i % classes;
        xs[i * 2 + 0] = centers[c][0] + rng.floatNorm(f32) * 0.28;
        xs[i * 2 + 1] = centers[c][1] + rng.floatNorm(f32) * 0.28;
        ys[i] = @intCast(c);
    }

    // Resident GPU arena: model weights + AdamW moments all live here.
    var arena = try zoro.gpu.Arena.init(ctx, 1024 * 1024, .compute);
    defer arena.deinit();

    const gx = try arena.allocFloats(n * 2);
    gx.upload(&xs);
    const gy = try arena.allocU32(n);
    gy.uploadU32(&ys);

    const Net = struct {
        fc1: zoro.gpu.Linear,
        fc2: zoro.gpu.Linear,

        pub fn forward(self: *@This(), x: zoro.gpu.Var) zoro.gpu.Var {
            return x.apply(&self.fc1).relu().apply(&self.fc2);
        }
    };

    var model = Net{
        .fc1 = try zoro.gpu.Linear.init(ctx, &arena, 2, 16, .{ .init = .he_uniform }),
        .fc2 = try zoro.gpu.Linear.init(ctx, &arena, 16, classes, .{ .init = .xavier_uniform }),
    };

    var opt = try zoro.gpu.AdamW.forModel(ctx, &arena, &model, .{ .lr = 0.05, .weight_decay = 0.0 });
    defer opt.deinit();

    var g = try zoro.gpu.Graph.init(ctx, .{ .scratch_bytes = 256 * 1024 });
    defer g.deinit();

    // ------------------------------------------------------------------
    // Train: every step is one recorded batch (zero per-step host<->GPU copies).
    // ------------------------------------------------------------------
    const steps = 80;
    var logits_buf: [n * classes]f32 = undefined;

    for (0..steps) |step| {
        try g.begin();
        g.reset();
        opt.zeroGrad(&g);

        const logits = model.forward(g.input(gx, 0, n, 2));
        const loss = logits.crossEntropy(gy, 0);
        try g.backward(loss);
        opt.step(&g);
        try g.flush();

        // Logits are read straight out of the persistently mapped scratch arena.
        logits.slice().download(&logits_buf);
        const ce = cpuCrossEntropy(&logits_buf, &ys, classes);
        if (step % 10 == 0 or step == steps - 1) {
            try out.print("step {d:3}: loss = {d:.4}\n", .{ step, ce });
            try out.flush();
        }
    }

    // ------------------------------------------------------------------
    // Final inference: download the [n, classes] logits and predict on the host.
    // ------------------------------------------------------------------
    try g.begin();
    g.reset();
    const final_logits = model.forward(g.input(gx, 0, n, 2));
    try g.flush();
    final_logits.slice().download(&logits_buf);

    var correct: usize = 0;
    for (0..n) |i| {
        const pred = zoro.core.ops.argmaxSlice(f32, logits_buf[i * classes .. (i + 1) * classes]);
        if (pred == ys[i]) correct += 1;
    }

    try out.print("\nfinal predictions (downloaded from GPU):\n", .{});
    for (0..n) |i| {
        const row = logits_buf[i * classes .. (i + 1) * classes];
        const pred = zoro.core.ops.argmaxSlice(f32, row);
        try out.print("  sample {d:2}: true={d} pred={d} logits=[{d:.2}, {d:.2}, {d:.2}]\n", .{
            i, ys[i], pred, row[0], row[1], row[2],
        });
    }
    try out.print("accuracy: {d}/{d}\n", .{ correct, n });
    try out.flush();
}
