//! Pure-Zig Vulkan SPIR-V Compute Kernel: Zero-Spill Branchless Packed FP16-Storage / FP32-Accumulation GEMM.
//! - Stores A and B as packed 2x IEEE-754 f16 per u32 (2x less VRAM & 2x fewer global loads!)
//! - Branchless f16 -> f32 bit-unpack (zero divergent branches in the inner tile load loop!)
//! - 16 pure scalar VGPR FMA accumulators (zero stack spills!)

const std = @import("std");
const spv = std.spirv;
const abi = @import("abi.zig");

const U32Buf = extern struct {
    data: @SpirvType(.{ .runtime_array = u32 }),
};
const FloatBuf = extern struct {
    data: @SpirvType(.{ .runtime_array = f32 }),
};

const buf_a = @extern(*addrspace(.storage_buffer) const U32Buf, .{
    .name = "A",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});
const buf_b = @extern(*addrspace(.storage_buffer) const U32Buf, .{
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

/// 100% branchless IEEE-754 f16 -> f32 conversion (zero control-flow divergence!).
/// Uses the classic shift-and-magic-bias trick: handles zero, normal, and subnormal values cleanly.
inline fn unpackF16Fast(h: u32) f32 {
    const sign = (h & 0x8000) << 16;
    const exp_mant = h & 0x7FFF;
    const is_zero_or_sub = exp_mant < 0x0400;
    const norm_bits = sign | ((exp_mant + 0x1C000) << 13);
    const norm_f: f32 = @bitCast(norm_bits);
    const sub_f: f32 = @as(f32, @floatFromInt(exp_mant)) * 5.960464477539063e-8;
    const sub_signed: f32 = if (sign != 0) -sub_f else sub_f;
    return if (is_zero_or_sub) sub_signed else norm_f;
}

inline fn loadF16(buf: *addrspace(.storage_buffer) const U32Buf, idx: u32) f32 {
    const word = buf.data[idx >> 1];
    const half = if ((idx & 1) == 0) (word & 0xFFFF) else (word >> 16);
    return unpackF16Fast(half);
}

inline fn storeElem(idx: u32, col: u32, val: f32, accum: bool, epi: u32) void {
    var v = val;
    if (epi != 0) {
        v += buf_bias.data[col];
        if (epi == 2) v = @max(0.0, v);
    }
    if (accum) buf_c.data[idx] += v else buf_c.data[idx] = v;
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

    const a_m_base = tid / 8; // 0..31 (2 steps -> 0..63)
    const a_k_pair = (tid % 8) * 2; // 0, 2, ..., 14

    const b_k_base = tid / 32; // 0..7 (2 steps -> 0..15)
    const b_n_pair = (tid % 32) * 2; // 0, 2, ..., 62

    const rm = ly * 4;
    const rn = lx * 4;
    const packed_fast = (a_cstr == 1 and b_cstr == 1 and (a_rstr & 1) == 0 and (b_rstr & 1) == 0 and (a_off & 1) == 0 and (b_off & 1) == 0);

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;

        if (packed_fast and wg_m + 63 < M and wg_n + 63 < N and k_base + 15 < K) {
            inline for (0..2) |step| {
                const ml = a_m_base + step * 32;
                const a_idx = a_off + (wg_m + ml) * a_rstr + (k_base + a_k_pair);
                const aw = buf_a.data[a_idx >> 1];
                As[a_k_pair + 0][ml] = unpackF16Fast(aw & 0xFFFF);
                As[a_k_pair + 1][ml] = unpackF16Fast(aw >> 16);

                const kl = b_k_base + step * 8;
                const b_idx = b_off + (k_base + kl) * b_rstr + (wg_n + b_n_pair);
                const bw = buf_b.data[b_idx >> 1];
                Bs[kl][b_n_pair + 0] = unpackF16Fast(bw & 0xFFFF);
                Bs[kl][b_n_pair + 1] = unpackF16Fast(bw >> 16);
            }
        } else {
            inline for (0..2) |step| {
                const ml = a_m_base + step * 32;
                const gm = wg_m + ml;
                const ak0 = k_base + a_k_pair;
                const ak1 = ak0 + 1;
                As[a_k_pair + 0][ml] = if (gm < M and ak0 < K) loadF16(buf_a, a_off + gm * a_rstr + ak0 * a_cstr) else 0.0;
                As[a_k_pair + 1][ml] = if (gm < M and ak1 < K) loadF16(buf_a, a_off + gm * a_rstr + ak1 * a_cstr) else 0.0;

                const kl = b_k_base + step * 8;
                const bgk = k_base + kl;
                const gn0 = wg_n + b_n_pair;
                const gn1 = gn0 + 1;
                Bs[kl][b_n_pair + 0] = if (bgk < K and gn0 < N) loadF16(buf_b, b_off + bgk * b_rstr + gn0 * b_cstr) else 0.0;
                Bs[kl][b_n_pair + 1] = if (bgk < K and gn1 < N) loadF16(buf_b, b_off + bgk * b_rstr + gn1 * b_cstr) else 0.0;
            }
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
