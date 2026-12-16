//! Pure-Zig Vulkan SPIR-V Compute Kernel: Fused Deep Learning Forward & Backward Ops.
//! Compiled directly by Zig's native SPIR-V backend (`spirv32-vulkan`, zero GLSL / zero glslc).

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
const buf_c = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "C",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 2 } },
});
const pc = @extern(*addrspace(.push_constant) const abi.DlPush, .{
    .name = "pc",
});

inline fn fastTanh(x: f32) f32 {
    const cx = @min(@max(x, -10.0), 10.0);
    const e2x = @exp(2.0 * cx);
    return (e2x - 1.0) / (e2x + 1.0);
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 256, .y = 1, .z = 1 } }) void {
    const tid = spv.global_invocation_id[0];
    const rows = pc.rows;
    const cols = pc.cols;
    const total = rows * cols;
    const op = pc.op;

    switch (op) {
        // 0: add_bias_relu (in-place on C)
        0 => {
            if (tid >= total) return;
            buf_c.data[tid] = @max(0.0, buf_c.data[tid] + buf_b.data[tid % cols]);
        },
        // 1: add_bias (in-place on C)
        1 => {
            if (tid >= total) return;
            buf_c.data[tid] += buf_b.data[tid % cols];
        },
        // 2: relu_backward (C += (A > 0) ? B : 0)
        2 => {
            if (tid >= total) return;
            if (buf_a.data[tid] > 0.0) buf_c.data[tid] += buf_b.data[tid];
        },
        // 3: softmax_ce_grad (one thread per batch row)
        3 => {
            if (tid >= rows) return;
            const base = tid * cols;
            var max_v = buf_a.data[base];
            var j: u32 = 1;
            while (j < cols) : (j += 1) {
                max_v = @max(max_v, buf_a.data[base + j]);
            }
            var sum_e: f32 = 0.0;
            j = 0;
            while (j < cols) : (j += 1) {
                const e = @exp(buf_a.data[base + j] - max_v);
                buf_c.data[base + j] = e;
                sum_e += e;
            }
            const inv_sum = 1.0 / sum_e;
            const inv_batch = 1.0 / @as(f32, @floatFromInt(rows));
            const lbl: u32 = @bitCast(buf_b.data[pc.b_off + tid]);
            j = 0;
            while (j < cols) : (j += 1) {
                const p = buf_c.data[base + j] * inv_sum;
                const y: f32 = if (j == lbl) 1.0 else 0.0;
                buf_c.data[base + j] = (p - y) * inv_batch;
            }
        },
        // 4: sgd_update
        4 => {
            if (tid >= total) return;
            buf_c.data[tid] -= pc.alpha * buf_a.data[tid];
        },
        // 5: bias_sgd (one thread per col)
        5 => {
            if (tid >= cols) return;
            var s: f32 = 0.0;
            var i: u32 = 0;
            while (i < rows) : (i += 1) s += buf_a.data[i * cols + tid];
            buf_c.data[tid] -= pc.alpha * s;
        },
        // 6: zero_buf
        6 => {
            if (tid >= total) return;
            buf_c.data[tid] = 0.0;
        },
        // 7: bias_grad_accum (one thread per col)
        7 => {
            if (tid >= cols) return;
            var s: f32 = 0.0;
            var i: u32 = 0;
            while (i < rows) : (i += 1) s += buf_a.data[i * cols + tid];
            buf_c.data[tid] += s;
        },
        // 8: gelu_fwd
        8 => {
            if (tid >= total) return;
            const x = buf_a.data[tid];
            buf_c.data[tid] = 0.5 * x * (1.0 + fastTanh(0.7978845608 * (x + 0.044715 * x * x * x)));
        },
        // 9: gelu_bwd
        9 => {
            if (tid >= total) return;
            const x = buf_a.data[tid];
            const x2 = x * x;
            const k: f32 = 0.7978845608;
            const t = fastTanh(k * (x + 0.044715 * x2 * x));
            const deriv = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x2);
            buf_c.data[tid] += buf_b.data[tid] * deriv;
        },
        // 10: relu_fwd
        10 => {
            if (tid >= total) return;
            buf_c.data[tid] = @max(0.0, buf_a.data[tid]);
        },
        // 11: sigmoid_fwd
        11 => {
            if (tid >= total) return;
            buf_c.data[tid] = 1.0 / (1.0 + @exp(-buf_a.data[tid]));
        },
        // 12: sigmoid_bwd
        12 => {
            if (tid >= total) return;
            const y = buf_a.data[tid];
            buf_c.data[tid] += buf_b.data[tid] * y * (1.0 - y);
        },
        // 13: tanh_fwd
        13 => {
            if (tid >= total) return;
            buf_c.data[tid] = fastTanh(buf_a.data[tid]);
        },
        // 14: tanh_bwd
        14 => {
            if (tid >= total) return;
            const y = buf_a.data[tid];
            buf_c.data[tid] += buf_b.data[tid] * (1.0 - y * y);
        },
        // 15: mse_grad
        15 => {
            if (tid >= total) return;
            buf_c.data[tid] = 2.0 * (buf_a.data[tid] - buf_b.data[tid]) / @as(f32, @floatFromInt(total));
        },
        // 16: add_accum
        16 => {
            if (tid >= total) return;
            buf_c.data[tid] += buf_a.data[tid];
        },
        // 17: add_fwd
        17 => {
            if (tid >= total) return;
            buf_c.data[tid] = buf_a.data[tid] + buf_b.data[tid];
        },
        // 18: relu_mask_inplace (C[tid] = (A[tid] > 0) ? C[tid] : 0)
        18 => {
            if (tid >= total) return;
            if (buf_a.data[tid] <= 0.0) buf_c.data[tid] = 0.0;
        },
        else => {},
    }
}
