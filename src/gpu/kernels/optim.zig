//! Pure-Zig Vulkan SPIR-V Compute Kernel: Resident GPU Momentum-SGD & AdamW Optimizer.
//! Compiled directly by Zig's native SPIR-V backend (`spirv32-vulkan`, zero GLSL / zero glslc).

const std = @import("std");
const spv = std.spirv;
const abi = @import("abi.zig");

const FloatBuf = extern struct {
    data: @SpirvType(.{ .runtime_array = f32 }),
};

const buf_w = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "W",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});
const buf_g = @extern(*addrspace(.storage_buffer) const FloatBuf, .{
    .name = "G",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 1 } },
});
const buf_m = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "M",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 2 } },
});
const buf_v = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "V",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 3 } },
});
const pc = @extern(*addrspace(.push_constant) const abi.OptimPush, .{
    .name = "pc",
});

export fn main() callconv(.{ .spirv_kernel = .{ .x = 256, .y = 1, .z = 1 } }) void {
    const i = spv.global_invocation_id[0];
    if (i >= pc.count) return;

    var w = buf_w.data[i];
    const g = buf_g.data[i];

    if (pc.op == 0) {
        const grad = g + pc.weight_decay * w;
        if (pc.beta1 != 0.0) {
            const m = pc.beta1 * buf_m.data[i] + grad;
            buf_m.data[i] = m;
            buf_w.data[i] = w - pc.lr * m;
        } else {
            buf_w.data[i] = w - pc.lr * grad;
        }
    } else {
        w *= (1.0 - pc.lr * pc.weight_decay);
        const m = pc.beta1 * buf_m.data[i] + (1.0 - pc.beta1) * g;
        const v = pc.beta2 * buf_v.data[i] + (1.0 - pc.beta2) * g * g;
        buf_m.data[i] = m;
        buf_v.data[i] = v;
        const step_size = pc.lr / pc.corr1;
        const v_hat = v / pc.corr2;
        buf_w.data[i] = w - step_size * m / (@sqrt(v_hat) + pc.eps);
    }
}
