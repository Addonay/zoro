const std = @import("std");
const zoro = @import("zoro");
const nn = zoro.nn;

const TinyNet = struct {
    fc1: nn.Linear,
    fc2: nn.Linear,

    fn init(ctx: *zoro.Context) !TinyNet {
        return .{
            .fc1 = try nn.Linear.init(ctx, 3, 4, .{ .init = .he_uniform }),
            .fc2 = try nn.Linear.init(ctx, 4, 2, .{ .init = .xavier_uniform }),
        };
    }
};

pub fn main(init: std.process.Init) !void {
    const ctx = try zoro.Context.create(init.gpa, .{ .threads = 1, .seed = 42 });
    defer ctx.destroy();

    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    // --- DataLoader(u32) over a synthetic dataset ---
    const n_samples = 12;
    const dim = 3;
    const features = try ctx.randUniform(&.{ n_samples, dim }, -1, 1);
    defer ctx.freeTensor(features);
    const labels = try ctx.allocator.alloc(u32, n_samples);
    defer ctx.free(labels);
    for (labels, 0..) |*l, i| l.* = @intCast(i % 3);

    var loader = try zoro.data.DataLoader(u32).init(ctx, features, labels, .{ .batch_size = 4 });
    defer loader.deinit();

    try out.print("DataLoader: N={d} D={d} batch_size=4 numBatches={d}\n", .{ n_samples, dim, loader.numBatches() });
    for (0..2) |epoch| {
        loader.reset(true);
        var count: usize = 0;
        while (loader.next()) |batch| {
            count += batch.x.rows();
            try out.print("  epoch {d}: batch [{d}x{d}] label[0]={d}\n", .{
                epoch, batch.x.rows(), batch.x.cols(), batch.y[0],
            });
        }
        try out.print("  epoch {d}: saw {d} samples\n", .{ epoch, count });
    }

    // --- Model save/load round-trip (compact binary checkpoint) ---
    const tmp_dir = "/tmp/opencode";
    const model_path = "/tmp/opencode/zoro_nn_demo.model";
    const st_path = "/tmp/opencode/zoro_nn_demo.safetensors";
    std.Io.Dir.cwd().createDirPath(init.io, tmp_dir) catch {};

    var net = try TinyNet.init(ctx);
    defer nn.deinitModel(&net);
    try out.print("\nTinyNet params = {d}\n", .{nn.paramCount(&net)});

    try zoro.io.saveModel(init.io, ctx, model_path, &net);
    const saved_fc1_w = try ctx.allocator.dupe(f32, net.fc1.w.data.data);
    defer ctx.free(saved_fc1_w);
    net.fc1.w.data.fill(0);
    net.fc1.b.data.fill(0);
    try zoro.io.loadModel(init.io, ctx, model_path, &net);
    const model_ok = std.mem.eql(f32, saved_fc1_w, net.fc1.w.data.data);
    try out.print("saveModel/loadModel restored weights: {}\n", .{model_ok});

    // --- Safetensors save/load round-trip ---
    try zoro.io.saveSafetensors(init.io, ctx, st_path, &net);
    const saved_fc2_w = try ctx.allocator.dupe(f32, net.fc2.w.data.data);
    defer ctx.free(saved_fc2_w);
    // Clear every parameter to ensure loadSafetensors genuinely restores data.
    net.fc1.w.data.fill(0);
    net.fc1.b.data.fill(0);
    net.fc2.w.data.fill(0);
    net.fc2.b.data.fill(0);
    try zoro.io.loadSafetensors(init.io, ctx, st_path, &net);
    const st_ok = std.mem.eql(f32, saved_fc2_w, net.fc2.w.data.data) and
        std.mem.eql(f32, saved_fc1_w, net.fc1.w.data.data);
    try out.print("saveSafetensors/loadSafetensors restored weights: {}\n", .{st_ok});

    // --- Clean up temp files ---
    std.Io.Dir.cwd().deleteFile(init.io, model_path) catch {};
    std.Io.Dir.cwd().deleteFile(init.io, st_path) catch {};
    try out.print("cleaned up temporary checkpoint files\n", .{});

    try out.flush();
}
