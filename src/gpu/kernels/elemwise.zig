const std = @import("std");
const spv = std.spirv;
const abi = @import("abi.zig");

const FloatBuf = extern struct {
    data: @SpirvType(.{ .runtime_array = f32 }),
};

const buf_a = @extern(*addrspace(.storage_buffer) const FloatBuf, .{
    .name = "A",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});
const buf_b = @extern(*addrspace(.storage_buffer) const FloatBuf, .{
    .name = "B",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 1 } },
});
const buf_out = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "Out",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 2 } },
});
const pc = @extern(*addrspace(.push_constant) const abi.ElemPush, .{
    .name = "pc",
});

inline fn fastTanh(x: f32) f32 {
    const cx = @min(@max(x, -10.0), 10.0);
    const e2x = @exp(2.0 * cx);
    return (e2x - 1.0) / (e2x + 1.0);
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 256, .y = 1, .z = 1 } }) void {
    const idx = spv.global_invocation_id[0];
    if (idx >= pc.count) return;

    const a = buf_a.data[idx];
    const res: f32 = switch (pc.op) {
        0 => a + buf_b.data[idx],
        1 => a - buf_b.data[idx],
        2 => a * buf_b.data[idx],
        3 => a * pc.alpha,
        4 => @max(0.0, a),
        5 => blk: {
            const inner = 0.7978845608 * (a + 0.044715 * a * a * a);
            break :blk 0.5 * a * (1.0 + fastTanh(inner));
        },
        6 => a / (1.0 + @exp(-a)),
        7 => 1.0 / (1.0 + @exp(-a)),
        8 => fastTanh(a),
        else => a,
    };
    buf_out.data[idx] = res;
}
