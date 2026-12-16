//! Fast zero-dependency tabular CSV loader for `zoro.ml`.
//! Supports header skipping, custom delimiters, missing values (`""`, `NA`, `NaN`, `null` -> `NaN`),
//! and optional target column extraction.

const std = @import("std");
const Mat = @import("../core/tensor.zig").Tensor(f32);
const Context = @import("../context.zig").Context;

pub const Options = struct {
    has_header: bool = true,
    delimiter: u8 = ',',
    /// If set, extracts this column index into `y` and keeps the remaining columns in `x`.
    target_col: ?usize = null,
};

pub const Dataset = struct {
    allocator: std.mem.Allocator,
    x: Mat,
    /// Empty slice if `target_col == null`.
    y: []f32,

    pub fn deinit(self: Dataset) void {
        self.x.deinit(self.allocator);
        if (self.y.len > 0) self.allocator.free(self.y);
    }
};

fn parseFloatOrNan(raw: []const u8) !f32 {
    const s = std.mem.trim(u8, raw, " \t\r\"");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "na") or std.ascii.eqlIgnoreCase(s, "nan") or std.ascii.eqlIgnoreCase(s, "null")) {
        return std.math.nan(f32);
    }
    return std.fmt.parseFloat(f32, s);
}

pub fn parse(ctx: *Context, content: []const u8, opts: Options) !Dataset {
    const allocator = ctx.allocator;
    var x_vals: std.ArrayList(f32) = .empty;
    defer x_vals.deinit(allocator);
    var y_vals: std.ArrayList(f32) = .empty;
    defer y_vals.deinit(allocator);

    var lines = std.mem.splitScalar(u8, content, '\n');
    if (opts.has_header) _ = lines.next();

    var num_rows: usize = 0;
    var num_cols: usize = 0;

    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;

        var cols = std.mem.splitScalar(u8, line, opts.delimiter);
        var col_idx: usize = 0;
        var feat_count: usize = 0;
        while (cols.next()) |cell| {
            const val = try parseFloatOrNan(cell);
            if (opts.target_col) |tc| {
                if (col_idx == tc) {
                    try y_vals.append(allocator, val);
                } else {
                    try x_vals.append(allocator, val);
                    feat_count += 1;
                }
            } else {
                try x_vals.append(allocator, val);
                feat_count += 1;
            }
            col_idx += 1;
        }
        if (num_rows == 0) num_cols = feat_count else if (feat_count != num_cols) return error.InconsistentCsvColumns;
        num_rows += 1;
    }
    if (num_rows == 0 or num_cols == 0) return error.EmptyCsv;

    const x_data = try x_vals.toOwnedSlice(allocator);
    errdefer allocator.free(x_data);
    const y_data: []f32 = if (opts.target_col != null) try y_vals.toOwnedSlice(allocator) else &.{};

    return .{
        .allocator = allocator,
        .x = Mat.fromSlice(&.{ num_rows, num_cols }, x_data),
        .y = y_data,
    };
}

pub fn load(io: std.Io, ctx: *Context, path: []const u8, opts: Options) !Dataset {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, ctx.allocator, .unlimited);
    defer ctx.allocator.free(bytes);
    return parse(ctx, bytes, opts);
}

test "csv.parse loads features, target column, and NaN missing cells" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    const sample =
        \\f0,f1,target
        \\1.5, 2.5, 10.0
        \\NA,  4.0, 20.0
        \\3.0, ,    30.0
    ;

    const ds = try parse(ctx, sample, .{ .has_header = true, .target_col = 2 });
    defer ds.deinit();

    try std.testing.expectEqual(@as(usize, 3), ds.x.rows());
    try std.testing.expectEqual(@as(usize, 2), ds.x.cols());
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), ds.x.get2(0, 0), 1e-6);
    try std.testing.expect(std.math.isNan(ds.x.get2(1, 0)));
    try std.testing.expect(std.math.isNan(ds.x.get2(2, 1)));
    try std.testing.expectEqualSlices(f32, &[_]f32{ 10, 20, 30 }, ds.y);
}

test "csv.parse without header or target keeps every column" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    const ds = try parse(ctx, "1,2,3\n4.5,5,6\n", .{ .has_header = false });
    defer ds.deinit();
    try std.testing.expectEqual(@as(usize, 2), ds.x.rows());
    try std.testing.expectEqual(@as(usize, 3), ds.x.cols());
    try std.testing.expectEqual(@as(usize, 0), ds.y.len);
    try std.testing.expectEqual(@as(f32, 4.5), ds.x.get2(1, 0));

    // Custom delimiters and blank lines are handled.
    const semi = try parse(ctx, "1;2\n\n3;4\n", .{ .has_header = false, .delimiter = ';' });
    defer semi.deinit();
    try std.testing.expectEqual(@as(usize, 2), semi.x.rows());
    try std.testing.expectEqual(@as(f32, 3), semi.x.get2(1, 0));

    // Quoted cells and case-insensitive NA/NaN/Null markers become NaN.
    const quoted = try parse(ctx, "\"1\",\"NA\"\n2,null\n", .{ .has_header = false });
    defer quoted.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), quoted.x.get2(0, 0), 1e-6);
    try std.testing.expect(std.math.isNan(quoted.x.get2(0, 1)));
    try std.testing.expect(std.math.isNan(quoted.x.get2(1, 1)));
}

test "csv.parse surfaces malformed input errors" {
    const ctx = try Context.create(std.testing.allocator, .{ .threads = 1 });
    defer ctx.destroy();

    try std.testing.expectError(error.InconsistentCsvColumns, parse(ctx, "1,2\n3\n", .{ .has_header = false }));
    try std.testing.expectError(error.EmptyCsv, parse(ctx, "a,b\n", .{ .has_header = true }));
    try std.testing.expectError(error.InvalidCharacter, parse(ctx, "a,b\nx,2\n", .{ .has_header = true }));
}
