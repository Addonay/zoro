const std = @import("std");
const zoro = @import("zoro");
const Mat = zoro.Mat;
const nn = zoro.nn;
const gpu = zoro.gpu;

const MnistSplit = struct {
    ctx: *zoro.Context,
    images: Mat,
    labels: []u8,

    fn deinit(self: MnistSplit) void {
        self.ctx.freeTensor(self.images);
        self.ctx.free(self.labels);
    }
};

fn loadMnist(io: std.Io, ctx: *zoro.Context, dir: []const u8, img_name: []const u8, lbl_name: []const u8) !MnistSplit {
    const img_path = try std.fmt.allocPrint(ctx.allocator, "{s}/{s}", .{ dir, img_name });
    defer ctx.free(img_path);
    const lbl_path = try std.fmt.allocPrint(ctx.allocator, "{s}/{s}", .{ dir, lbl_name });
    defer ctx.free(lbl_path);

    const cwd = std.Io.Dir.cwd();
    const img_bytes = try cwd.readFileAlloc(io, img_path, ctx.allocator, .unlimited);
    defer ctx.free(img_bytes);
    const lbl_bytes = try cwd.readFileAlloc(io, lbl_path, ctx.allocator, .unlimited);
    defer ctx.free(lbl_bytes);

    const count: usize = std.mem.readInt(u32, img_bytes[4..8], .big);
    const images = try ctx.alloc(&.{ count, 784 });
    errdefer ctx.freeTensor(images);
    for (img_bytes[16..], images.data) |b, *f| f.* = @as(f32, @floatFromInt(b)) / 255.0;

    const labels = try ctx.allocator.dupe(u8, lbl_bytes[8..]);
    return .{ .ctx = ctx, .images = images, .labels = labels };
}

const CpuMLP = struct {
    fc1: nn.Linear,
    fc2: nn.Linear,

    fn init(ctx: *zoro.Context) !CpuMLP {
        return .{
            .fc1 = try nn.Linear.init(ctx, 784, 128, .{ .init = .he_uniform }),
            .fc2 = try nn.Linear.init(ctx, 128, 10, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *CpuMLP, x: nn.Var) nn.Var {
        return x.layer(&self.fc1).relu().layer(&self.fc2);
    }
};

const GpuMLP = struct {
    fc1: gpu.Linear,
    fc2: gpu.Linear,

    fn init(ctx: *zoro.Context, arena: *gpu.Arena) !GpuMLP {
        return .{
            .fc1 = try gpu.Linear.init(ctx, arena, 784, 128, .{ .init = .he_uniform }),
            .fc2 = try gpu.Linear.init(ctx, arena, 128, 10, .{ .init = .xavier_uniform }),
        };
    }

    fn forward(self: *GpuMLP, x: gpu.Var) gpu.Var {
        return x.layer(&self.fc1).relu().layer(&self.fc2);
    }
};

fn runResidentGpu(io: std.Io, ctx: *zoro.Context, out: *std.Io.Writer, train: MnistSplit, test_data: MnistSplit) !void {
    const vk = ctx.gpuPtr().?;
    try out.print("Resident Vulkan GPU (zoro.gpu.Graph): {s}\n", .{ctx.deviceName()});

    const batch_size: usize = 64;
    const epochs: usize = 5;
    const num_batches = train.images.rows() / batch_size;

    // Upload dataset once into GPU memory
    var gpu_train_x = try vk.allocBuffer(train.images.data.len);
    defer vk.freeBuffer(&gpu_train_x);
    gpu_train_x.upload(train.images.data);
    const x_all = gpu_train_x.asSlice(train.images.data.len);

    const labels_u32 = try ctx.allocator.alloc(u32, train.labels.len);
    defer ctx.free(labels_u32);
    for (train.labels, labels_u32) |l, *dst| dst.* = l;
    var gpu_train_y = try vk.allocBuffer(labels_u32.len);
    defer vk.freeBuffer(&gpu_train_y);
    gpu_train_y.uploadU32(labels_u32);
    const y_all = gpu_train_y.asSlice(labels_u32.len);

    var arena = try gpu.Arena.init(ctx, 8 * 1024 * 1024, .compute);
    defer arena.deinit();

    var model = try GpuMLP.init(ctx, &arena);
    var opt = try gpu.SGD.forModel(ctx, &arena, &model, .{ .lr = 0.1 });
    defer opt.deinit();

    var g = try gpu.Graph.init(ctx, .{ .scratch_bytes = 4 * 1024 * 1024 });
    defer g.deinit();

    const start_time = std.Io.Clock.awake.now(io);

    // Same fluent autograd API as CPU — recorded as 1 single Vulkan batch per epoch!
    for (0..epochs) |_| {
        try g.begin();
        for (0..num_batches) |b| {
            g.reset();
            opt.zeroGrad(&g);

            const loss = model.forward(g.input(x_all, b * batch_size * 784, batch_size, 784))
                .crossEntropy(y_all, b * batch_size);
            try g.backward(loss);
            opt.step(&g);
        }
        try g.flush();
    }

    const elapsed_ns = start_time.untilNow(io, .awake).toNanoseconds();
    const elapsed_s = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;

    // Evaluate directly from persistently mapped GPU weights
    const w1_cpu = Mat.fromSlice(&.{ 784, 128 }, model.fc1.w.data.hostSlice());
    const b1_cpu = model.fc1.b.data.hostSlice();
    const w2_cpu = Mat.fromSlice(&.{ 128, 10 }, model.fc2.w.data.hostSlice());
    const b2_cpu = model.fc2.b.data.hostSlice();

    const h_eval = try ctx.alloc(&.{ batch_size, 128 });
    defer ctx.freeTensor(h_eval);
    const log_eval = try ctx.alloc(&.{ batch_size, 10 });
    defer ctx.freeTensor(log_eval);

    var correct: usize = 0;
    const test_batches = test_data.images.rows() / batch_size;
    for (0..test_batches) |b| {
        const s = b * batch_size;
        zoro.core.gemm.gemm(f32, h_eval, test_data.images.sliceRows(s, s + batch_size), w1_cpu, null);
        for (0..batch_size) |i| {
            const row = h_eval.rowSlice(i);
            for (0..128) |j| row[j] = @max(0.0, row[j] + b1_cpu[j]);
        }
        zoro.core.gemm.gemm(f32, log_eval, h_eval, w2_cpu, null);
        for (0..batch_size) |i| {
            const row = log_eval.rowSlice(i);
            for (0..10) |j| row[j] += b2_cpu[j];
            if (zoro.core.ops.argmaxSlice(f32, row) == test_data.labels[s + i]) correct += 1;
        }
    }
    const acc = @as(f32, @floatFromInt(correct)) / @as(f32, @floatFromInt(test_batches * batch_size)) * 100.0;
    try out.print("[zoro.gpu Vulkan] train time: {d:.3}s | test accuracy: {d:.2}%\n", .{ elapsed_s, acc });
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    var out_buf: [1024]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.next();
    var mnist_dir: []const u8 = "data/mnist";
    var use_gpu = false;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--gpu")) use_gpu = true else mnist_dir = arg;
    }

    const ctx = try zoro.Context.create(init.gpa, .{
        .device = if (use_gpu) .gpu else .cpu,
        .seed = 42,
    });
    defer ctx.destroy();

    const train = try loadMnist(init.io, ctx, mnist_dir, "train-images-idx3-ubyte", "train-labels-idx1-ubyte");
    defer train.deinit();
    const test_data = try loadMnist(init.io, ctx, mnist_dir, "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte");
    defer test_data.deinit();

    if (use_gpu) {
        try runResidentGpu(init.io, ctx, out, train, test_data);
        return;
    }

    var model = try CpuMLP.init(ctx);
    defer nn.deinitModel(&model);

    var opt = try zoro.optim.SGD.forModel(ctx, &model, .{ .lr = 0.1 });
    defer opt.deinit();

    var tape = nn.Tape.init(ctx);
    defer tape.deinit();

    const batch_size: usize = 64;
    const epochs: usize = 5;
    const num_batches = train.images.rows() / batch_size;

    const start_time = std.Io.Clock.awake.now(init.io);

    for (0..epochs) |epoch| {
        var epoch_loss: f32 = 0;
        for (0..num_batches) |b| {
            const s = b * batch_size;
            const e = s + batch_size;
            tape.reset();
            opt.zeroGrad();

            const loss = model.forward(tape.input(train.images.sliceRows(s, e)))
                .crossEntropy(train.labels[s..e]);
            try tape.backward(loss);
            opt.step();
            epoch_loss += loss.scalar();
        }
        try out.print("epoch {d}: loss = {d:.4}\n", .{ epoch + 1, epoch_loss / @as(f32, @floatFromInt(num_batches)) });
        try out.flush();
    }

    const elapsed_ns = start_time.untilNow(init.io, .awake).toNanoseconds();
    const elapsed_s = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;

    var correct: usize = 0;
    const test_batches = test_data.images.rows() / batch_size;
    for (0..test_batches) |b| {
        const s = b * batch_size;
        tape.reset();
        const logits = model.forward(tape.input(test_data.images.sliceRows(s, s + batch_size)));
        try tape.check();
        for (0..batch_size) |i| {
            if (zoro.core.ops.argmaxSlice(f32, logits.value().rowSlice(i)) == test_data.labels[s + i]) correct += 1;
        }
    }
    const acc = @as(f32, @floatFromInt(correct)) / @as(f32, @floatFromInt(test_batches * batch_size)) * 100.0;
    try out.print("\n[zoro.nn CPU ({d} threads)] train time: {d:.3}s | test accuracy: {d:.2}%\n", .{ ctx.threadCount(), elapsed_s, acc });
    try out.flush();
}
