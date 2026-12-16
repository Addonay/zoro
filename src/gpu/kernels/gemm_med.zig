//! Pure-Zig Vulkan SPIR-V Compute Kernel: Sweet-Spot 32x32x16 (2x2/thread) High-Occupancy FMA GEMM
//! with lightweight fused epilogue (`none`, `bias`, `bias_relu`).
//! - 2x higher arithmetic intensity & 2x lower VRAM bandwidth than 16x16
//! - Only 4 VGPR accumulators per thread (maximum wave occupancy on AMD GCN/Vega/RDNA!)
//! - Saturates all GPU Compute Units on DL batch shapes (e.g. 64x128, 784x128, 256x256).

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

const As = @extern(*addrspace(.shared) [16][33]f32, .{ .name = "As" });
const Bs = @extern(*addrspace(.shared) [16][33]f32, .{ .name = "Bs" });

inline fn storeElem(idx: u32, col: u32, val: f32, accum: bool, epi: u32) void {
    var v = val;
    if (epi != 0) {
        v += buf_bias.data[col];
        if (epi == 2) v = @max(0.0, v);
    }
    if (accum) {
        buf_c.data[idx] += v;
    } else {
        buf_c.data[idx] = v;
    }
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    const lx = spv.local_invocation_id[0];
    const ly = spv.local_invocation_id[1];
    const tid = ly * 16 + lx;

    const wg_m = spv.workgroup_id[1] * 32;
    const wg_n = spv.workgroup_id[0] * 32;

    const M = pc.M;
    const N = pc.N;
    const K = pc.K;
    const a_rstr = pc.a_rstr;
    const a_cstr = pc.a_cstr;
    const b_rstr = pc.b_rstr;
    const b_cstr = pc.b_cstr;
    const a_off = pc.a_off;
    const b_off = pc.b_off;

    var c00: f32 = 0.0;
    var c01: f32 = 0.0;
    var c10: f32 = 0.0;
    var c11: f32 = 0.0;

    const num_tiles = (K + 15) / 16;

    // Coalesced A loads: 32 * 16 / 256 = 2 loads per thread (adjacent along K)
    const a_m0 = tid / 16; // 0..15
    const a_kl = tid % 16; // 0..15

    // Coalesced B loads: 16 * 32 / 256 = 2 loads per thread (adjacent along N)
    const b_k0 = tid / 32; // 0..7
    const b_nl = tid % 32; // 0..31
    const gn = wg_n + b_nl;

    const rm = ly * 2;
    const rn = lx * 2;

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;
        const a_gk = k_base + a_kl;

        if (wg_m + 31 < M and wg_n + 31 < N and k_base + 15 < K) {
            As[a_kl][a_m0 + 0] = buf_a.data[a_off + (wg_m + a_m0 + 0) * a_rstr + a_gk * a_cstr];
            As[a_kl][a_m0 + 16] = buf_a.data[a_off + (wg_m + a_m0 + 16) * a_rstr + a_gk * a_cstr];

            Bs[b_k0 + 0][b_nl] = buf_b.data[b_off + (k_base + b_k0 + 0) * b_rstr + gn * b_cstr];
            Bs[b_k0 + 8][b_nl] = buf_b.data[b_off + (k_base + b_k0 + 8) * b_rstr + gn * b_cstr];
        } else {
            const gm0 = wg_m + a_m0;
            const gm1 = gm0 + 16;
            As[a_kl][a_m0 + 0] = if (gm0 < M and a_gk < K) buf_a.data[a_off + gm0 * a_rstr + a_gk * a_cstr] else 0.0;
            As[a_kl][a_m0 + 16] = if (gm1 < M and a_gk < K) buf_a.data[a_off + gm1 * a_rstr + a_gk * a_cstr] else 0.0;

            const bk0 = k_base + b_k0;
            const bk1 = bk0 + 8;
            Bs[b_k0 + 0][b_nl] = if (bk0 < K and gn < N) buf_b.data[b_off + bk0 * b_rstr + gn * b_cstr] else 0.0;
            Bs[b_k0 + 8][b_nl] = if (bk1 < K and gn < N) buf_b.data[b_off + bk1 * b_rstr + gn * b_cstr] else 0.0;
        }

        spv.workgroupBarrier();

        inline for (0..16) |k| {
            const a0 = As[k][rm + 0];
            const a1 = As[k][rm + 1];
            const b0 = Bs[k][rn + 0];
            const b1 = Bs[k][rn + 1];

            c00 = @mulAdd(f32, a0, b0, c00);
            c01 = @mulAdd(f32, a0, b1, c01);
            c10 = @mulAdd(f32, a1, b0, c10);
            c11 = @mulAdd(f32, a1, b1, c11);
        }

        spv.workgroupBarrier();
    }

    const out_m = wg_m + rm;
    const out_n = wg_n + rn;
    const c_rstr = pc.c_rstr;
    const c_off = pc.c_off;
    const accum = pc.accumulate != 0;
    const epi = pc.epilogue;

    if (out_m + 0 < M) {
        const rb = c_off + (out_m + 0) * c_rstr;
        if (out_n + 0 < N) storeElem(rb + out_n + 0, out_n + 0, c00, accum, epi);
        if (out_n + 1 < N) storeElem(rb + out_n + 1, out_n + 1, c01, accum, epi);
    }
    if (out_m + 1 < M) {
        const rb = c_off + (out_m + 1) * c_rstr;
        if (out_n + 0 < N) storeElem(rb + out_n + 0, out_n + 0, c10, accum, epi);
        if (out_n + 1 < N) storeElem(rb + out_n + 1, out_n + 1, c11, accum, epi);
    }
}
