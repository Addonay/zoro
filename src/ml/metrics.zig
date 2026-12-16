const std = @import("std");
const ops = @import("../core/ops.zig");

pub fn mse(y_true: []const f32, y_pred: []const f32) f32 {
    std.debug.assert(y_true.len == y_pred.len and y_true.len > 0);
    return ops.sqDist(f32, y_true, y_pred) / @as(f32, @floatFromInt(y_true.len));
}

pub fn rmse(y_true: []const f32, y_pred: []const f32) f32 {
    return @sqrt(mse(y_true, y_pred));
}

pub fn mae(y_true: []const f32, y_pred: []const f32) f32 {
    std.debug.assert(y_true.len == y_pred.len and y_true.len > 0);
    var total: f32 = 0;
    for (y_true, y_pred) |t, p| total += @abs(t - p);
    return total / @as(f32, @floatFromInt(y_true.len));
}

pub fn r2Score(y_true: []const f32, y_pred: []const f32) f32 {
    std.debug.assert(y_true.len == y_pred.len and y_true.len > 0);
    const mean_y = ops.meanSlice(f32, y_true);
    var ss_res: f32 = 0;
    var ss_tot: f32 = 0;
    for (y_true, y_pred) |t, p| {
        const err = t - p;
        const dev = t - mean_y;
        ss_res += err * err;
        ss_tot += dev * dev;
    }
    if (ss_tot == 0) return if (ss_res == 0) 1.0 else 0.0;
    return 1.0 - ss_res / ss_tot;
}

pub fn accuracy(y_true: []const u32, y_pred: []const u32) f32 {
    std.debug.assert(y_true.len == y_pred.len and y_true.len > 0);
    var correct: usize = 0;
    for (y_true, y_pred) |t, p| {
        if (t == p) correct += 1;
    }
    return @as(f32, @floatFromInt(correct)) / @as(f32, @floatFromInt(y_true.len));
}

/// Cross-entropy / log-loss given probabilities `[n * num_classes]` and integer labels `[n]`.
pub fn logLoss(probs: []const f32, y_true: []const u32, num_classes: usize) f32 {
    std.debug.assert(probs.len == y_true.len * num_classes and y_true.len > 0);
    var total: f32 = 0;
    for (y_true, 0..) |lbl, i| {
        const p = @max(probs[i * num_classes + lbl], 1e-7);
        total += -@log(p);
    }
    return total / @as(f32, @floatFromInt(y_true.len));
}

/// Computes `num_classes x num_classes` confusion matrix (`out[true * C + pred]`).
pub fn confusionMatrix(y_true: []const u32, y_pred: []const u32, num_classes: usize, out: []usize) void {
    std.debug.assert(y_true.len == y_pred.len and out.len == num_classes * num_classes);
    @memset(out, 0);
    for (y_true, y_pred) |t, p| {
        out[@as(usize, t) * num_classes + @as(usize, p)] += 1;
    }
}

/// Macro-averaged F1 score across `num_classes`.
pub fn macroF1(allocator: std.mem.Allocator, y_true: []const u32, y_pred: []const u32, num_classes: usize) !f32 {
    const cm = try allocator.alloc(usize, num_classes * num_classes);
    defer allocator.free(cm);
    confusionMatrix(y_true, y_pred, num_classes, cm);

    var f1_sum: f32 = 0;
    for (0..num_classes) |c| {
        const tp: f32 = @floatFromInt(cm[c * num_classes + c]);
        var fp: f32 = 0;
        var fn_cnt: f32 = 0;
        for (0..num_classes) |other| {
            if (other != c) {
                fp += @floatFromInt(cm[other * num_classes + c]);
                fn_cnt += @floatFromInt(cm[c * num_classes + other]);
            }
        }
        const denom = 2.0 * tp + fp + fn_cnt;
        if (denom > 0) f1_sum += (2.0 * tp) / denom;
    }
    return f1_sum / @as(f32, @floatFromInt(num_classes));
}

test "ml metrics" {
    const yt = [_]f32{ 1, 2, 3, 4 };
    const yp = [_]f32{ 1, 2, 3, 4 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mse(&yt, &yp), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), r2Score(&yt, &yp), 1e-6);

    const ct = [_]u32{ 0, 1, 2, 1 };
    const cp = [_]u32{ 0, 1, 1, 1 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), accuracy(&ct, &cp), 1e-6);
}
