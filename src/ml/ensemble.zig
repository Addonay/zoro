const std = @import("std");
const Context = @import("../context.zig").Context;
const Mat = @import("../core/tensor.zig").Tensor(f32);
const SpinPool = @import("../core/pool.zig").SpinPool;
const metrics = @import("metrics.zig");
const inferClasses = @import("preprocessing.zig").inferClasses;

// ============================================================================
// Histogram-Binned GBDT (LightGBM/XGBoost-style):
// - Column-major u8 quantile bins + dedicated NaN bin with learned default direction
// - LightGBM histogram subtraction trick (build smaller child, subtract from parent)
// - Optional SpinPool feature-parallel histogram accumulation
// ============================================================================

const HistTree = struct {
    const Node = struct {
        is_leaf: bool,
        feature: usize = 0,
        bin_thresh: u8 = 0,
        threshold: f32 = 0,
        missing_go_left: bool = true,
        left: usize = 0,
        right: usize = 0,
        value: f32 = 0,
    };

    nodes: std.ArrayList(Node) = .empty,

    fn deinit(self: *HistTree, allocator: std.mem.Allocator) void {
        self.nodes.deinit(allocator);
    }

    fn predictOne(self: HistTree, row: []const f32) f32 {
        var cur: usize = 0;
        while (true) {
            const node = self.nodes.items[cur];
            if (node.is_leaf) return node.value;
            const v = row[node.feature];
            const go_left = if (std.math.isNan(v)) node.missing_go_left else (v <= node.threshold);
            cur = if (go_left) node.left else node.right;
        }
    }
};

const Binner = struct {
    max_bins: usize, // Regular bins: 0..max_bins-1; missing (NaN) bin: missing_bin = max_bins
    missing_bin: u8,
    bins_per_feat: usize, // max_bins + 1
    num_features: usize,
    bin_edges: []f32, // [num_features * max_bins]
    num_edges: []usize, // [num_features]
    binned_cols: []u8, // column-major [num_features * n]

    fn fitAndBin(allocator: std.mem.Allocator, x: Mat, max_bins: usize) !Binner {
        const n = x.rows();
        const d = x.cols();
        const mb = @min(@max(max_bins, 2), 254); // reserve 255 for NaN
        const missing_bin: u8 = @intCast(mb);

        const bin_edges = try allocator.alloc(f32, d * mb);
        errdefer allocator.free(bin_edges);
        const num_edges = try allocator.alloc(usize, d);
        errdefer allocator.free(num_edges);
        const binned_cols = try allocator.alloc(u8, d * n);
        errdefer allocator.free(binned_cols);

        const col_vals = try allocator.alloc(f32, n);
        defer allocator.free(col_vals);

        for (0..d) |feat| {
            var valid_n: usize = 0;
            for (0..n) |i| {
                const v = x.get2(i, feat);
                if (!std.math.isNan(v)) {
                    col_vals[valid_n] = v;
                    valid_n += 1;
                }
            }
            const valid_slice = col_vals[0..valid_n];
            std.mem.sort(f32, valid_slice, {}, std.sort.asc(f32));

            const edges = bin_edges[feat * mb .. (feat + 1) * mb];
            var count: usize = 0;
            if (valid_n > 0) {
                for (1..mb) |b| {
                    const q_idx = (b * valid_n) / mb;
                    if (q_idx >= valid_n) break;
                    const v = valid_slice[q_idx];
                    if (count == 0 or v > edges[count - 1]) {
                        edges[count] = v;
                        count += 1;
                    }
                }
            }
            num_edges[feat] = count;

            const dst_col = binned_cols[feat * n .. (feat + 1) * n];
            const active_edges = edges[0..count];
            for (0..n) |i| {
                const v = x.get2(i, feat);
                if (std.math.isNan(v)) {
                    dst_col[i] = missing_bin;
                    continue;
                }
                var lo: usize = 0;
                var hi: usize = active_edges.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (v <= active_edges[mid]) hi = mid else lo = mid + 1;
                }
                dst_col[i] = @intCast(lo);
            }
        }

        return .{
            .max_bins = mb,
            .missing_bin = missing_bin,
            .bins_per_feat = mb + 1,
            .num_features = d,
            .bin_edges = bin_edges,
            .num_edges = num_edges,
            .binned_cols = binned_cols,
        };
    }

    fn deinit(self: Binner, allocator: std.mem.Allocator) void {
        allocator.free(self.bin_edges);
        allocator.free(self.num_edges);
        allocator.free(self.binned_cols);
    }
};

const HistEntry = struct { g: f64 = 0, h: f64 = 0 };

const HistTreeConfig = struct {
    max_depth: usize = 6,
    min_child_weight: f32 = 1.0,
    lambda: f32 = 1.0,
    gamma: f32 = 0.0,
};

fn buildHistogram(
    binner: Binner,
    n: usize,
    grads: []const f32,
    hess: []const f32,
    indices: []const usize,
    out_hist: []HistEntry,
    pool: ?*SpinPool,
) void {
    const d = binner.num_features;
    const bpf = binner.bins_per_feat;

    const Ctx = struct {
        binner: Binner,
        n: usize,
        grads: []const f32,
        hess: []const f32,
        indices: []const usize,
        out_hist: []HistEntry,
    };
    const ctx = Ctx{ .binner = binner, .n = n, .grads = grads, .hess = hess, .indices = indices, .out_hist = out_hist };

    const worker = struct {
        fn run(raw: *const anyopaque, f_start: usize, f_end: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            const stride = c.binner.bins_per_feat;
            for (f_start..f_end) |feat| {
                const hist = c.out_hist[feat * stride .. (feat + 1) * stride];
                @memset(hist, .{});
                const col = c.binner.binned_cols[feat * c.n .. (feat + 1) * c.n];
                for (c.indices) |idx| {
                    const b = col[idx];
                    hist[b].g += c.grads[idx];
                    hist[b].h += c.hess[idx];
                }
            }
        }
    }.run;

    if (pool) |p| {
        if (p.num_workers > 0 and d >= 4 and indices.len >= 256) {
            p.parallelFor(d, 1, &ctx, worker);
            return;
        }
    }
    _ = bpf;
    worker(&ctx, 0, d);
}

fn subtractHistogram(parent: []const HistEntry, smaller: []const HistEntry, larger_out: []HistEntry) void {
    for (parent, smaller, larger_out) |p, s, *l| {
        l.g = p.g - s.g;
        l.h = p.h - s.h;
    }
}

fn buildHistTree(
    allocator: std.mem.Allocator,
    binner: Binner,
    n: usize,
    grads: []const f32,
    hess: []const f32,
    cfg: HistTreeConfig,
    pool: ?*SpinPool,
) !HistTree {
    var tree: HistTree = .{};
    errdefer tree.deinit(allocator);

    const indices = try allocator.alloc(usize, n);
    defer allocator.free(indices);
    for (indices, 0..) |*slot, i| slot.* = i;

    // Pre-allocate depth-indexed histogram slots (2 per depth level) for zero-alloc histogram subtraction!
    const hist_size = binner.num_features * binner.bins_per_feat;
    const max_slots = (cfg.max_depth + 2) * 2;
    const hist_pool = try allocator.alloc(HistEntry, max_slots * hist_size);
    defer allocator.free(hist_pool);

    const root_hist = hist_pool[0..hist_size];
    buildHistogram(binner, n, grads, hess, indices, root_hist, pool);

    var total_g: f64 = 0;
    var total_h: f64 = 0;
    for (0..n) |i| {
        total_g += grads[i];
        total_h += hess[i];
    }

    _ = try buildHistNode(allocator, &tree, binner, n, grads, hess, indices, 0, total_g, total_h, cfg, root_hist, hist_pool, hist_size, pool);
    return tree;
}

fn buildHistNode(
    allocator: std.mem.Allocator,
    tree: *HistTree,
    binner: Binner,
    n: usize,
    grads: []const f32,
    hess: []const f32,
    indices: []usize,
    depth: usize,
    total_g: f64,
    total_h: f64,
    cfg: HistTreeConfig,
    node_hist: []const HistEntry,
    hist_pool: []HistEntry,
    hist_size: usize,
    pool: ?*SpinPool,
) !usize {
    const lam: f64 = cfg.lambda;
    const leaf_val: f32 = @floatCast(-total_g / (total_h + lam));
    const node_id = tree.nodes.items.len;
    try tree.nodes.append(allocator, .{ .is_leaf = true, .value = leaf_val });

    if (depth >= cfg.max_depth or indices.len < 2 or total_h < cfg.min_child_weight * 2.0) {
        return node_id;
    }

    const d = binner.num_features;
    const bpf = binner.bins_per_feat;
    const miss_idx: usize = binner.missing_bin;
    const parent_score = (total_g * total_g) / (total_h + lam);

    var best_gain: f64 = cfg.gamma;
    var best_feat: usize = 0;
    var best_bin: usize = 0;
    var best_miss_left: bool = true;
    var best_lg: f64 = 0;
    var best_lh: f64 = 0;

    for (0..d) |feat| {
        const num_edges = binner.num_edges[feat];
        if (num_edges == 0) continue;
        const hist = node_hist[feat * bpf .. (feat + 1) * bpf];
        const miss_g = hist[miss_idx].g;
        const miss_h = hist[miss_idx].h;

        var lg_base: f64 = 0;
        var lh_base: f64 = 0;
        for (0..num_edges) |b| {
            lg_base += hist[b].g;
            lh_base += hist[b].h;

            // Option A: route missing (NaN) values to RIGHT child
            {
                const lg = lg_base;
                const lh = lh_base;
                const rh = total_h - lh;
                if (lh >= cfg.min_child_weight and rh >= cfg.min_child_weight) {
                    const rg = total_g - lg;
                    const gain = 0.5 * ((lg * lg) / (lh + lam) + (rg * rg) / (rh + lam) - parent_score);
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_feat = feat;
                        best_bin = b;
                        best_miss_left = false;
                        best_lg = lg;
                        best_lh = lh;
                    }
                }
            }
            // Option B: route missing (NaN) values to LEFT child (only distinct if miss_h > 0)
            if (miss_h > 0.0) {
                const lg = lg_base + miss_g;
                const lh = lh_base + miss_h;
                const rh = total_h - lh;
                if (lh >= cfg.min_child_weight and rh >= cfg.min_child_weight) {
                    const rg = total_g - lg;
                    const gain = 0.5 * ((lg * lg) / (lh + lam) + (rg * rg) / (rh + lam) - parent_score);
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_feat = feat;
                        best_bin = b;
                        best_miss_left = true;
                        best_lg = lg;
                        best_lh = lh;
                    }
                }
            }
        }
    }

    if (best_gain <= cfg.gamma + 1e-9) return node_id;

    // Partition indices in-place using learned missing-value routing
    const col = binner.binned_cols[best_feat * n .. (best_feat + 1) * n];
    var split_pos: usize = 0;
    for (0..indices.len) |i| {
        const b = col[indices[i]];
        const go_left = if (b == binner.missing_bin) best_miss_left else (b <= best_bin);
        if (go_left) {
            std.mem.swap(usize, &indices[split_pos], &indices[i]);
            split_pos += 1;
        }
    }
    if (split_pos == 0 or split_pos == indices.len) return node_id;

    const left_indices = indices[0..split_pos];
    const right_indices = indices[split_pos..];

    // LightGBM Histogram Subtraction Trick:
    // Build histogram ONLY for the smaller child; subtract from `node_hist` to get the larger child!
    const slot_base = (depth + 1) * 2 * hist_size;
    const left_hist = hist_pool[slot_base .. slot_base + hist_size];
    const right_hist = hist_pool[slot_base + hist_size .. slot_base + 2 * hist_size];

    if (left_indices.len <= right_indices.len) {
        buildHistogram(binner, n, grads, hess, left_indices, left_hist, pool);
        subtractHistogram(node_hist, left_hist, right_hist);
    } else {
        buildHistogram(binner, n, grads, hess, right_indices, right_hist, pool);
        subtractHistogram(node_hist, right_hist, left_hist);
    }

    const thresh = binner.bin_edges[best_feat * binner.max_bins + best_bin];
    const left_id = try buildHistNode(allocator, tree, binner, n, grads, hess, left_indices, depth + 1, best_lg, best_lh, cfg, left_hist, hist_pool, hist_size, pool);
    const right_id = try buildHistNode(allocator, tree, binner, n, grads, hess, right_indices, depth + 1, total_g - best_lg, total_h - best_lh, cfg, right_hist, hist_pool, hist_size, pool);

    tree.nodes.items[node_id] = .{
        .is_leaf = false,
        .feature = best_feat,
        .bin_thresh = @intCast(best_bin),
        .threshold = thresh,
        .missing_go_left = best_miss_left,
        .left = left_id,
        .right = right_id,
        .value = leaf_val,
    };
    return node_id;
}

/// Histogram-Binned GBDT Regressor with native `NaN` routing, histogram subtraction, and automatic SpinPool parallelism.
pub const GBDTRegressor = struct {
    pub const Options = struct {
        n_estimators: usize = 100,
        learning_rate: f32 = 0.1,
        max_depth: usize = 5,
        max_bins: usize = 64,
        lambda: f32 = 1.0,
        gamma: f32 = 0.0,
        min_child_weight: f32 = 1.0,
    };

    ctx: *Context,
    opts: Options,
    base_score: f32 = 0,
    trees: std.ArrayList(HistTree) = .empty,

    pub fn init(ctx: *Context, opts: Options) GBDTRegressor {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *GBDTRegressor) void {
        const alloc = self.ctx.allocator;
        for (self.trees.items) |*t| t.deinit(alloc);
        self.trees.deinit(alloc);
    }

    pub fn fit(self: *GBDTRegressor, x: Mat, y: []const f32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        const alloc = self.ctx.allocator;
        const pool = self.ctx.poolPtr();
        for (self.trees.items) |*t| t.deinit(alloc);
        self.trees.clearRetainingCapacity();

        const n = x.rows();
        var sum_y: f64 = 0;
        for (y) |v| sum_y += v;
        self.base_score = @floatCast(sum_y / @as(f64, @floatFromInt(n)));

        const binner = try Binner.fitAndBin(alloc, x, self.opts.max_bins);
        defer binner.deinit(alloc);

        const preds = try alloc.alloc(f32, n);
        defer alloc.free(preds);
        @memset(preds, self.base_score);

        const grads = try alloc.alloc(f32, n);
        defer alloc.free(grads);
        const hess = try alloc.alloc(f32, n);
        defer alloc.free(hess);
        @memset(hess, 1.0);

        const cfg = HistTreeConfig{
            .max_depth = self.opts.max_depth,
            .min_child_weight = self.opts.min_child_weight,
            .lambda = self.opts.lambda,
            .gamma = self.opts.gamma,
        };

        for (0..self.opts.n_estimators) |_| {
            for (0..n) |i| grads[i] = preds[i] - y[i];
            const tree = try buildHistTree(alloc, binner, n, grads, hess, cfg, pool);
            try self.trees.append(alloc, tree);
            for (0..n) |i| preds[i] += self.opts.learning_rate * tree.predictOne(x.rowSlice(i));
        }
    }

    pub fn predictInto(self: GBDTRegressor, x: Mat, out: []f32) void {
        std.debug.assert(x.rows() == out.len);
        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var sum: f32 = self.base_score;
            for (self.trees.items) |t| sum += self.opts.learning_rate * t.predictOne(row);
            out[i] = sum;
        }
    }

    pub fn predict(self: GBDTRegressor, x: Mat) ![]f32 {
        const out = try self.ctx.allocator.alloc(f32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: GBDTRegressor, x: Mat, y: []const f32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.r2Score(y, preds);
    }
};

/// Histogram-Binned GBDT Classifier (Multiclass Softmax Newton boosting, native `NaN` routing, histogram subtraction).
pub const GBDTClassifier = struct {
    pub const Options = struct {
        n_estimators: usize = 50,
        learning_rate: f32 = 0.1,
        max_depth: usize = 5,
        max_bins: usize = 64,
        lambda: f32 = 1.0,
        gamma: f32 = 0.0,
        min_child_weight: f32 = 1.0,
        num_classes: ?usize = null,
    };

    ctx: *Context,
    opts: Options,
    num_classes: usize = 0,
    trees: std.ArrayList(HistTree) = .empty,

    pub fn init(ctx: *Context, opts: Options) GBDTClassifier {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *GBDTClassifier) void {
        const alloc = self.ctx.allocator;
        for (self.trees.items) |*t| t.deinit(alloc);
        self.trees.deinit(alloc);
    }

    pub fn fit(self: *GBDTClassifier, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        const alloc = self.ctx.allocator;
        const pool = self.ctx.poolPtr();
        for (self.trees.items) |*t| t.deinit(alloc);
        self.trees.clearRetainingCapacity();

        const k = inferClasses(y, self.opts.num_classes);
        self.num_classes = k;
        const n = x.rows();

        const binner = try Binner.fitAndBin(alloc, x, self.opts.max_bins);
        defer binner.deinit(alloc);

        const raw_scores = try alloc.alloc(f32, n * k);
        defer alloc.free(raw_scores);
        @memset(raw_scores, 0);

        const probs = try alloc.alloc(f32, n * k);
        defer alloc.free(probs);
        const grads = try alloc.alloc(f32, n);
        defer alloc.free(grads);
        const hess = try alloc.alloc(f32, n);
        defer alloc.free(hess);

        const cfg = HistTreeConfig{
            .max_depth = self.opts.max_depth,
            .min_child_weight = self.opts.min_child_weight,
            .lambda = self.opts.lambda,
            .gamma = self.opts.gamma,
        };

        for (0..self.opts.n_estimators) |_| {
            for (0..n) |i| {
                const s = raw_scores[i * k .. (i + 1) * k];
                const p = probs[i * k .. (i + 1) * k];
                var max_v = s[0];
                for (1..k) |c| max_v = @max(max_v, s[c]);
                var sum_e: f32 = 0;
                for (0..k) |c| {
                    p[c] = @exp(s[c] - max_v);
                    sum_e += p[c];
                }
                for (0..k) |c| p[c] /= sum_e;
            }

            for (0..k) |c| {
                for (0..n) |i| {
                    const p_ic = probs[i * k + c];
                    const y_ic: f32 = if (y[i] == c) 1.0 else 0.0;
                    grads[i] = p_ic - y_ic;
                    hess[i] = @max(p_ic * (1.0 - p_ic), 1e-6);
                }
                const tree = try buildHistTree(alloc, binner, n, grads, hess, cfg, pool);
                try self.trees.append(alloc, tree);
                for (0..n) |i| raw_scores[i * k + c] += self.opts.learning_rate * tree.predictOne(x.rowSlice(i));
            }
        }
    }

    pub fn predictInto(self: GBDTClassifier, x: Mat, out: []u32) void {
        std.debug.assert(x.rows() == out.len and self.num_classes >= 2);
        const k = self.num_classes;
        const n_rounds = self.trees.items.len / k;

        for (0..x.rows()) |i| {
            const row = x.rowSlice(i);
            var best_c: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..k) |c| {
                var score_c: f32 = 0;
                for (0..n_rounds) |r| score_c += self.opts.learning_rate * self.trees.items[r * k + c].predictOne(row);
                if (score_c > best_s) {
                    best_s = score_c;
                    best_c = c;
                }
            }
            out[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: GBDTClassifier, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        self.predictInto(x, out);
        return out;
    }

    pub fn score(self: GBDTClassifier, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

// ============================================================================
// Parallel Random Forest Classifier
// ============================================================================

pub const RandomForestClassifier = struct {
    pub const Options = struct {
        n_estimators: usize = 32,
        max_depth: usize = 10,
        min_samples_split: usize = 2,
        max_features: usize = 0,
        num_classes: ?usize = null,
    };

    const Node = struct {
        is_leaf: bool,
        feature: usize = 0,
        threshold: f32 = 0,
        left: usize = 0,
        right: usize = 0,
        label: u32 = 0,
    };

    const Tree = struct {
        nodes: std.ArrayList(Node) = .empty,

        fn deinit(self: *Tree, allocator: std.mem.Allocator) void {
            self.nodes.deinit(allocator);
        }

        fn predictOne(self: Tree, row: []const f32) u32 {
            var cur: usize = 0;
            while (true) {
                const node = self.nodes.items[cur];
                if (node.is_leaf) return node.label;
                cur = if (row[node.feature] <= node.threshold) node.left else node.right;
            }
        }
    };

    ctx: *Context,
    opts: Options,
    num_classes: usize = 0,
    trees: []Tree = &.{},

    pub fn init(ctx: *Context, opts: Options) RandomForestClassifier {
        return .{ .ctx = ctx, .opts = opts };
    }

    pub fn deinit(self: *RandomForestClassifier) void {
        const alloc = self.ctx.allocator;
        for (self.trees) |*t| t.deinit(alloc);
        if (self.trees.len > 0) alloc.free(self.trees);
        self.trees = &.{};
    }

    pub fn fit(self: *RandomForestClassifier, x: Mat, y: []const u32) !void {
        std.debug.assert(x.rank == 2 and x.isContiguous() and x.rows() == y.len and y.len > 0);
        self.deinit();

        const alloc = self.ctx.allocator;
        const pool = self.ctx.poolPtr();
        const num_classes = inferClasses(y, self.opts.num_classes);
        self.num_classes = num_classes;

        const n_trees = self.opts.n_estimators;
        self.trees = try alloc.alloc(Tree, n_trees);
        for (self.trees) |*t| t.* = .{};

        const d = x.cols();
        const max_feat = if (self.opts.max_features > 0)
            @min(self.opts.max_features, d)
        else
            @max(1, @as(usize, @intFromFloat(@sqrt(@as(f32, @floatFromInt(d))))));

        const base_seed = self.ctx.rng().int(u64);

        if (pool) |p| {
            if (p.num_workers > 0 and n_trees >= 4) {
                const ParCtx = struct {
                    tmp_nodes: [][]Node,
                    x: Mat,
                    y: []const u32,
                    num_classes: usize,
                    max_depth: usize,
                    min_split: usize,
                    max_feat: usize,
                    base_seed: u64,
                };
                const tmp_nodes = try alloc.alloc([]Node, n_trees);
                defer {
                    for (tmp_nodes) |s| if (s.len > 0) std.heap.page_allocator.free(s);
                    alloc.free(tmp_nodes);
                }
                @memset(tmp_nodes, &.{});

                const pctx = ParCtx{
                    .tmp_nodes = tmp_nodes,
                    .x = x,
                    .y = y,
                    .num_classes = num_classes,
                    .max_depth = self.opts.max_depth,
                    .min_split = self.opts.min_samples_split,
                    .max_feat = max_feat,
                    .base_seed = base_seed,
                };
                const parWorker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const ParCtx = @ptrCast(@alignCast(raw));
                        for (start..end) |t_idx| {
                            var tree: Tree = .{};
                            fitSingleTree(std.heap.page_allocator, &tree, c.x, c.y, c.num_classes, c.max_depth, c.min_split, c.max_feat, c.base_seed +% t_idx *% 0x9e3779b97f4a7c15) catch {};
                            c.tmp_nodes[t_idx] = tree.nodes.toOwnedSlice(std.heap.page_allocator) catch &.{};
                        }
                    }
                }.run;

                p.parallelFor(n_trees, 1, &pctx, parWorker);
                for (0..n_trees) |t_idx| try self.trees[t_idx].nodes.appendSlice(alloc, tmp_nodes[t_idx]);
                return;
            }
        }

        for (0..n_trees) |t_idx| {
            try fitSingleTree(alloc, &self.trees[t_idx], x, y, num_classes, self.opts.max_depth, self.opts.min_samples_split, max_feat, base_seed +% t_idx *% 0x9e3779b97f4a7c15);
        }
    }

    fn gini(counts: []const usize, total: usize) f32 {
        if (total == 0) return 0;
        const tf: f32 = @floatFromInt(total);
        var s: f32 = 0;
        for (counts) |c| {
            const p = @as(f32, @floatFromInt(c)) / tf;
            s += p * p;
        }
        return 1.0 - s;
    }

    fn fitSingleTree(allocator: std.mem.Allocator, tree: *Tree, x: Mat, y: []const u32, num_classes: usize, max_depth: usize, min_split: usize, max_feat: usize, seed: u64) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = x.rows();
        const d = x.cols();

        const indices = try allocator.alloc(usize, n);
        defer allocator.free(indices);
        for (indices) |*slot| slot.* = rng.uintLessThan(usize, n);

        const feat_perm = try allocator.alloc(usize, d);
        defer allocator.free(feat_perm);
        for (feat_perm, 0..) |*slot, i| slot.* = i;

        const counts = try allocator.alloc(usize, num_classes);
        defer allocator.free(counts);
        const lc = try allocator.alloc(usize, num_classes);
        defer allocator.free(lc);
        const rc = try allocator.alloc(usize, num_classes);
        defer allocator.free(rc);

        _ = try buildRFNode(allocator, tree, x, y, indices, 0, max_depth, min_split, max_feat, feat_perm, counts, lc, rc, rng);
    }

    fn buildRFNode(
        allocator: std.mem.Allocator,
        tree: *Tree,
        x: Mat,
        y: []const u32,
        indices: []usize,
        depth: usize,
        max_depth: usize,
        min_split: usize,
        max_feat: usize,
        feat_perm: []usize,
        counts: []usize,
        lc: []usize,
        rc: []usize,
        rng: std.Random,
    ) !usize {
        @memset(counts, 0);
        for (indices) |idx| counts[y[idx]] += 1;

        var maj: u32 = 0;
        var max_c: usize = 0;
        for (counts, 0..) |c, cls| {
            if (c > max_c) {
                max_c = c;
                maj = @intCast(cls);
            }
        }

        const parent_gini = gini(counts, indices.len);
        const node_id = tree.nodes.items.len;
        try tree.nodes.append(allocator, .{ .is_leaf = true, .label = maj });
        if (depth >= max_depth or indices.len < min_split or parent_gini <= 1e-7) return node_id;

        rng.shuffle(usize, feat_perm);
        const nf: f32 = @floatFromInt(indices.len);
        var best_gain: f32 = 0;
        var best_feat: usize = 0;
        var best_thresh: f32 = 0;

        const SortCtx = struct { x: Mat, feat: usize };
        for (feat_perm[0..max_feat]) |feat| {
            const ctx = SortCtx{ .x = x, .feat = feat };
            std.mem.sort(usize, indices, ctx, struct {
                fn lt(c: SortCtx, a: usize, b: usize) bool {
                    return c.x.get2(a, c.feat) < c.x.get2(b, c.feat);
                }
            }.lt);

            @memset(lc, 0);
            @memcpy(rc, counts);
            for (0..indices.len - 1) |pos| {
                const idx = indices[pos];
                lc[y[idx]] += 1;
                rc[y[idx]] -= 1;
                const v0 = x.get2(idx, feat);
                const v1 = x.get2(indices[pos + 1], feat);
                if (v0 == v1) continue;
                const nl = pos + 1;
                const nr = indices.len - nl;
                const gain = parent_gini - (@as(f32, @floatFromInt(nl)) * gini(lc, nl) + @as(f32, @floatFromInt(nr)) * gini(rc, nr)) / nf;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_feat = feat;
                    best_thresh = 0.5 * (v0 + v1);
                }
            }
        }
        if (best_gain <= 1e-7) return node_id;

        var split_pos: usize = 0;
        for (0..indices.len) |i| {
            if (x.get2(indices[i], best_feat) <= best_thresh) {
                std.mem.swap(usize, &indices[split_pos], &indices[i]);
                split_pos += 1;
            }
        }
        if (split_pos == 0 or split_pos == indices.len) return node_id;

        const l_id = try buildRFNode(allocator, tree, x, y, indices[0..split_pos], depth + 1, max_depth, min_split, max_feat, feat_perm, counts, lc, rc, rng);
        const r_id = try buildRFNode(allocator, tree, x, y, indices[split_pos..], depth + 1, max_depth, min_split, max_feat, feat_perm, counts, lc, rc, rng);

        tree.nodes.items[node_id] = .{ .is_leaf = false, .feature = best_feat, .threshold = best_thresh, .left = l_id, .right = r_id, .label = maj };
        return node_id;
    }

    pub fn predictInto(self: RandomForestClassifier, x: Mat, out: []u32) !void {
        std.debug.assert(x.rows() == out.len and self.num_classes >= 2);
        const votes = try self.ctx.allocator.alloc(usize, self.num_classes);
        defer self.ctx.allocator.free(votes);
        for (0..x.rows()) |i| {
            @memset(votes, 0);
            const row = x.rowSlice(i);
            for (self.trees) |t| votes[t.predictOne(row)] += 1;
            var best_c: usize = 0;
            var best_v: usize = 0;
            for (votes, 0..) |v, c| {
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            out[i] = @intCast(best_c);
        }
    }

    pub fn predict(self: RandomForestClassifier, x: Mat) ![]u32 {
        const out = try self.ctx.allocator.alloc(u32, x.rows());
        errdefer self.ctx.allocator.free(out);
        try self.predictInto(x, out);
        return out;
    }

    pub fn score(self: RandomForestClassifier, x: Mat, y: []const u32) !f32 {
        const preds = try self.predict(x);
        defer self.ctx.free(preds);
        return metrics.accuracy(y, preds);
    }
};

test "GBDT handles missing (NaN) values + RandomForest Context API" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 2 });
    defer ctx.destroy();

    const nan = std.math.nan(f32);
    var x_data = [_]f32{ 1, 0, 2, 0, 3, 0, 4, 0, 7, 0, 8, 0, nan, 0, nan, 0 };
    const y = [_]u32{ 0, 0, 0, 0, 1, 1, 1, 1 };
    const x = ctx.tensor(&.{ 8, 2 }, &x_data);

    var gbdt = GBDTClassifier.init(ctx, .{ .n_estimators = 15, .learning_rate = 0.3, .max_depth = 3 });
    defer gbdt.deinit();
    try gbdt.fit(x, &y);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), try gbdt.score(x, &y), 1e-6);

    var xf_data = [_]f32{ 1, 0, 2, 0, 3, 0, 4, 0, 7, 0, 8, 0, 9, 0, 10, 0 };
    const xf = ctx.tensor(&.{ 8, 2 }, &xf_data);
    var rf = RandomForestClassifier.init(ctx, .{ .n_estimators = 12, .max_depth = 4 });
    defer rf.deinit();
    try rf.fit(xf, &y);
    try std.testing.expect((try rf.score(xf, &y)) >= 0.875);
}

test "GBDTRegressor fits a smooth nonlinear target" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 2, .seed = 4 });
    defer ctx.destroy();

    const n = 120;
    const x = try ctx.alloc(&.{ n, 2 });
    defer ctx.freeTensor(x);
    const y = try ctx.allocator.alloc(f32, n);
    defer ctx.free(y);

    for (0..n) |i| {
        const a = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n)) * 6.0 - 3.0;
        const b = @as(f32, @floatFromInt((i * 7) % 13)) / 13.0 - 0.5;
        x.at2(i, 0).* = a;
        x.at2(i, 1).* = b;
        y[i] = 2.0 * a * a - a + 0.5 * b;
    }

    var gbdt = GBDTRegressor.init(ctx, .{ .n_estimators = 40, .learning_rate = 0.2, .max_depth = 4 });
    defer gbdt.deinit();
    try gbdt.fit(x, y);

    const r2 = try gbdt.score(x, y);
    try std.testing.expect(r2 > 0.85);

    const preds = try gbdt.predict(x);
    defer ctx.free(preds);
    try std.testing.expectEqual(@as(usize, n), preds.len);

    // Predicting on out-of-range values stays finite.
    const probe = try ctx.full(&.{ 1, 2 }, 100.0);
    defer ctx.freeTensor(probe);
    const p = try gbdt.predict(probe);
    defer ctx.free(p);
    try std.testing.expect(std.math.isFinite(p[0]));
}
