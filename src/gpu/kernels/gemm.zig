//! Pure-Zig Vulkan SPIR-V Compute Kernel: Optimized 64x64x16 Coalesced + Unrolled FMA GEMM.
//! - 100% coalesced global memory loads for row-major A (adjacent threads along K) and B (along N)
//! - Bank-conflict-free (+1 padded) shared memory tiles As[16][65], Bs[16][65]
//! - Fully unrolled K=16 inner loop with 16 pure VGPR FMA accumulators (zero stack array spills)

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
const pc = @extern(*addrspace(.push_constant) const abi.GemmPush, .{
    .name = "pc",
});

const As = @extern(*addrspace(.shared) [16][65]f32, .{ .name = "As" });
const Bs = @extern(*addrspace(.shared) [16][65]f32, .{ .name = "Bs" });

inline fn storeElem(idx: u32, val: f32, accum: bool) void {
    if (accum) {
        buf_c.data[idx] += val;
    } else {
        buf_c.data[idx] = val;
    }
}

inline fn storeRow4(row_base: u32, out_n: u32, N: u32, v0: f32, v1: f32, v2: f32, v3: f32, accum: bool) void {
    if (out_n + 3 < N) {
        storeElem(row_base + out_n + 0, v0, accum);
        storeElem(row_base + out_n + 1, v1, accum);
        storeElem(row_base + out_n + 2, v2, accum);
        storeElem(row_base + out_n + 3, v3, accum);
    } else {
        if (out_n + 0 < N) storeElem(row_base + out_n + 0, v0, accum);
        if (out_n + 1 < N) storeElem(row_base + out_n + 1, v1, accum);
        if (out_n + 2 < N) storeElem(row_base + out_n + 2, v2, accum);
        if (out_n + 3 < N) storeElem(row_base + out_n + 3, v3, accum);
    }
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    const lx = spv.local_invocation_id[0];
    const ly = spv.local_invocation_id[1];
    const tid = ly * 16 + lx;

    const wg_m = spv.workgroup_id[1] * 64;
    const wg_n = spv.workgroup_id[0] * 64;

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
    var c02: f32 = 0.0;
    var c03: f32 = 0.0;
    var c10: f32 = 0.0;
    var c11: f32 = 0.0;
    var c12: f32 = 0.0;
    var c13: f32 = 0.0;
    var c20: f32 = 0.0;
    var c21: f32 = 0.0;
    var c22: f32 = 0.0;
    var c23: f32 = 0.0;
    var c30: f32 = 0.0;
    var c31: f32 = 0.0;
    var c32: f32 = 0.0;
    var c33: f32 = 0.0;

    const num_tiles = (K + 15) / 16;

    // Coalesced A load mapping: adjacent threads read adjacent K elements (for row-major A)
    // and fall back cleanly for transposed A (a_rstr == 1).
    const a_m_base = tid / 16; // 0..15 (step += 16 -> covers 0..63)
    const a_kl = tid % 16; // 0..15

    // Coalesced B load mapping: adjacent threads read adjacent N elements (for row-major B)
    const b_k_base = tid / 64; // 0..3 (step += 4 -> covers 0..15)
    const b_nl = tid % 64; // 0..63
    const gn = wg_n + b_nl;

    const rm = ly * 4;
    const rn = lx * 4;

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;
        const a_gk = k_base + a_kl;

        // Fast interior tile path when K-tile is fully in-bounds (avoids branch per load!)
        if (wg_m + 63 < M and wg_n + 63 < N and k_base + 15 < K) {
            inline for (0..4) |step| {
                const ml = a_m_base + step * 16;
                As[a_kl][ml] = buf_a.data[a_off + (wg_m + ml) * a_rstr + a_gk * a_cstr];

                const kl = b_k_base + step * 4;
                Bs[kl][b_nl] = buf_b.data[b_off + (k_base + kl) * b_rstr + gn * b_cstr];
            }
        } else {
            inline for (0..4) |step| {
                const ml = a_m_base + step * 16;
                const gm = wg_m + ml;
                As[a_kl][ml] = if (gm < M and a_gk < K) buf_a.data[a_off + gm * a_rstr + a_gk * a_cstr] else 0.0;

                const kl = b_k_base + step * 4;
                const b_gk = k_base + kl;
                Bs[kl][b_nl] = if (b_gk < K and gn < N) buf_b.data[b_off + b_gk * b_rstr + gn * b_cstr] else 0.0;
            }
        }

        spv.workgroupBarrier();

        // Fully unrolled K=16 inner loop -> zero branch overhead, maximum RADV FMA scheduling!
        inline for (0..16) |k| {
            const a0 = As[k][rm + 0];
            const a1 = As[k][rm + 1];
            const a2 = As[k][rm + 2];
            const a3 = As[k][rm + 3];

            const b0 = Bs[k][rn + 0];
            const b1 = Bs[k][rn + 1];
            const b2 = Bs[k][rn + 2];
            const b3 = Bs[k][rn + 3];

            c00 = @mulAdd(f32, a0, b0, c00);
            c01 = @mulAdd(f32, a0, b1, c01);
            c02 = @mulAdd(f32, a0, b2, c02);
            c03 = @mulAdd(f32, a0, b3, c03);

            c10 = @mulAdd(f32, a1, b0, c10);
            c11 = @mulAdd(f32, a1, b1, c11);
            c12 = @mulAdd(f32, a1, b2, c12);
            c13 = @mulAdd(f32, a1, b3, c13);

            c20 = @mulAdd(f32, a2, b0, c20);
            c21 = @mulAdd(f32, a2, b1, c21);
            c22 = @mulAdd(f32, a2, b2, c22);
            c23 = @mulAdd(f32, a2, b3, c23);

            c30 = @mulAdd(f32, a3, b0, c30);
            c31 = @mulAdd(f32, a3, b1, c31);
            c32 = @mulAdd(f32, a3, b2, c32);
            c33 = @mulAdd(f32, a3, b3, c33);
        }

        spv.workgroupBarrier();
    }

    // Direct register stores (zero stack array spills)
    const out_m = wg_m + rm;
    const out_n = wg_n + rn;
    const c_rstr = pc.c_rstr;
    const c_off = pc.c_off;
    const accum = pc.accumulate != 0;

    if (out_m + 0 < M) storeRow4(c_off + (out_m + 0) * c_rstr, out_n, N, c00, c01, c02, c03, accum);
    if (out_m + 1 < M) storeRow4(c_off + (out_m + 1) * c_rstr, out_n, N, c10, c11, c12, c13, accum);
    if (out_m + 2 < M) storeRow4(c_off + (out_m + 2) * c_rstr, out_n, N, c20, c21, c22, c23, accum);
    if (out_m + 3 < M) storeRow4(c_off + (out_m + 3) * c_rstr, out_n, N, c30, c31, c32, c33, accum);
}
