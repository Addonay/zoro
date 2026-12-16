//! Pure-Zig Vulkan SPIR-V Compute Kernel: Razor-Lean 64x64x16 Coalesced + Unrolled FMA GEMM
//! with lightweight fused epilogue (`none`, `bias`, `bias_relu` — zero transcendental bloat!).
//! - Dedicated row-major interior fast path (eliminates stride multiplies in the hot tile loop)
//! - Bank-conflict-free (+1 padded) shared memory tiles As[16][65], Bs[16][65]
//! - 16 pure scalar VGPR FMA accumulators (zero stack spills, maximum wave occupancy!)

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

const As = @extern(*addrspace(.shared) [16][65]f32, .{ .name = "As" });
const Bs = @extern(*addrspace(.shared) [16][65]f32, .{ .name = "Bs" });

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

inline fn storeRow4(row_base: u32, out_n: u32, N: u32, v0: f32, v1: f32, v2: f32, v3: f32, accum: bool, epi: u32) void {
    if (out_n + 3 < N) {
        storeElem(row_base + out_n + 0, out_n + 0, v0, accum, epi);
        storeElem(row_base + out_n + 1, out_n + 1, v1, accum, epi);
        storeElem(row_base + out_n + 2, out_n + 2, v2, accum, epi);
        storeElem(row_base + out_n + 3, out_n + 3, v3, accum, epi);
    } else {
        if (out_n + 0 < N) storeElem(row_base + out_n + 0, out_n + 0, v0, accum, epi);
        if (out_n + 1 < N) storeElem(row_base + out_n + 1, out_n + 1, v1, accum, epi);
        if (out_n + 2 < N) storeElem(row_base + out_n + 2, out_n + 2, v2, accum, epi);
        if (out_n + 3 < N) storeElem(row_base + out_n + 3, out_n + 3, v3, accum, epi);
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

    const a_m_base = tid / 16;
    const a_kl = tid % 16;

    const b_k_base = tid / 64;
    const b_nl = tid % 64;
    const gn = wg_n + b_nl;

    const rm = ly * 4;
    const rn = lx * 4;

    const row_major = (a_cstr == 1 and b_cstr == 1);
    const full_mn = (wg_m + 63 < M and wg_n + 63 < N);

    // Precompute constant per-thread row/col base addresses for row-major interior fast path
    const a_base0 = a_off + (wg_m + a_m_base + 0) * a_rstr + a_kl;
    const a_base1 = a_off + (wg_m + a_m_base + 16) * a_rstr + a_kl;
    const a_base2 = a_off + (wg_m + a_m_base + 32) * a_rstr + a_kl;
    const a_base3 = a_off + (wg_m + a_m_base + 48) * a_rstr + a_kl;

    const b_step4 = 4 * b_rstr;
    const b_step16 = 16 * b_rstr;
    var b_ptr = b_off + b_k_base * b_rstr + gn;

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;

        if (row_major and full_mn and k_base + 15 < K) {
            As[a_kl][a_m_base + 0] = buf_a.data[a_base0 + k_base];
            As[a_kl][a_m_base + 16] = buf_a.data[a_base1 + k_base];
            As[a_kl][a_m_base + 32] = buf_a.data[a_base2 + k_base];
            As[a_kl][a_m_base + 48] = buf_a.data[a_base3 + k_base];

            Bs[b_k_base + 0][b_nl] = buf_b.data[b_ptr + 0 * b_step4];
            Bs[b_k_base + 4][b_nl] = buf_b.data[b_ptr + 1 * b_step4];
            Bs[b_k_base + 8][b_nl] = buf_b.data[b_ptr + 2 * b_step4];
            Bs[b_k_base + 12][b_nl] = buf_b.data[b_ptr + 3 * b_step4];
            b_ptr += b_step16;
        } else {
            const a_gk = k_base + a_kl;
            inline for (0..4) |step| {
                const ml = a_m_base + step * 16;
                const gm = wg_m + ml;
                As[a_kl][ml] = if (gm < M and a_gk < K) buf_a.data[a_off + gm * a_rstr + a_gk * a_cstr] else 0.0;

                const kl = b_k_base + step * 4;
                const b_gk = k_base + kl;
                Bs[kl][b_nl] = if (b_gk < K and gn < N) buf_b.data[b_off + b_gk * b_rstr + gn * b_cstr] else 0.0;
            }
            b_ptr += b_step16;
        }

        spv.workgroupBarrier();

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

    const out_m = wg_m + rm;
    const out_n = wg_n + rn;
    const c_rstr = pc.c_rstr;
    const c_off = pc.c_off;
    const accum = pc.accumulate != 0;
    const epi = pc.epilogue;

    if (out_m + 0 < M) storeRow4(c_off + (out_m + 0) * c_rstr, out_n, N, c00, c01, c02, c03, accum, epi);
    if (out_m + 1 < M) storeRow4(c_off + (out_m + 1) * c_rstr, out_n, N, c10, c11, c12, c13, accum, epi);
    if (out_m + 2 < M) storeRow4(c_off + (out_m + 2) * c_rstr, out_n, N, c20, c21, c22, c23, accum, epi);
    if (out_m + 3 < M) storeRow4(c_off + (out_m + 3) * c_rstr, out_n, N, c30, c31, c32, c33, accum, epi);
}
