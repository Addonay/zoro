//! Pure-Zig Vulkan SPIR-V Compute Kernel: Razor-Lean High-Occupancy 16x16 Shared-Memory GEMM
//! with lightweight fused epilogue (`none`, `bias`, `bias_relu` — zero transcendental bloat!).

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
const buf_bias = @extern(*addrspace(.storage_buffer) const FloatBuf, .{
    .name = "Bias",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 3 } },
});
const pc = @extern(*addrspace(.push_constant) const abi.GemmPush, .{
    .name = "pc",
});

const As = @extern(*addrspace(.shared) [16][17]f32, .{ .name = "As" });
const Bs = @extern(*addrspace(.shared) [16][17]f32, .{ .name = "Bs" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    const lx = spv.local_invocation_id[0];
    const ly = spv.local_invocation_id[1];
    const row = spv.workgroup_id[1] * 16 + ly;
    const col = spv.workgroup_id[0] * 16 + lx;

    const M = pc.M;
    const N = pc.N;
    const K = pc.K;
    const a_rstr = pc.a_rstr;
    const a_cstr = pc.a_cstr;
    const b_rstr = pc.b_rstr;
    const b_cstr = pc.b_cstr;
    const a_off = pc.a_off;
    const b_off = pc.b_off;

    var acc: f32 = 0.0;
    const num_tiles = (K + 15) / 16;

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;
        const a_k = k_base + lx;
        const b_k = k_base + ly;

        As[ly][lx] = if (row < M and a_k < K) buf_a.data[a_off + row * a_rstr + a_k * a_cstr] else 0.0;
        Bs[ly][lx] = if (b_k < K and col < N) buf_b.data[b_off + b_k * b_rstr + col * b_cstr] else 0.0;

        spv.workgroupBarrier();

        inline for (0..16) |k| {
            acc = @mulAdd(f32, As[ly][k], Bs[k][lx], acc);
        }

        spv.workgroupBarrier();
    }

    if (row < M and col < N) {
        const epi = pc.epilogue;
        if (epi != 0) {
            acc += buf_bias.data[col];
            if (epi == 2) acc = @max(0.0, acc);
        }
        const idx = pc.c_off + row * pc.c_rstr + col;
        if (pc.accumulate != 0) {
            buf_c.data[idx] += acc;
        } else {
            buf_c.data[idx] = acc;
        }
    }
}
