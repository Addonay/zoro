//! Pure-Zig Vulkan SPIR-V Compute Kernel: High-Throughput 128x128x16 (8x8/thread) Register-Tiled FMA GEMM
//! with lightweight fused epilogue (`none`, `bias`, `bias_relu` — zero transcendental bloat!).
//! - 2x higher arithmetic intensity (4.0 FMAs per LDS load vs 2.0 in 64x64)
//! - 2x lower global VRAM bandwidth (each loaded element reused across 128 outputs)
//! - Bank-conflict-free (+1 padded) shared memory tiles As[16][129], Bs[16][129]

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

const As = @extern(*addrspace(.shared) [16][129]f32, .{ .name = "As" });
const Bs = @extern(*addrspace(.shared) [16][129]f32, .{ .name = "Bs" });

inline fn storeElem(idx: u32, col: u32, val: f32, accum: bool, epi: u32) void {
    var v = val;
    if (epi != 0) {
        v += buf_bias.data[col];
        if (epi == 2) v = @max(0.0, v);
    }
    if (accum) buf_c.data[idx] += v else buf_c.data[idx] = v;
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    const lx = spv.local_invocation_id[0];
    const ly = spv.local_invocation_id[1];
    const tid = ly * 16 + lx;

    const wg_m = spv.workgroup_id[1] * 128;
    const wg_n = spv.workgroup_id[0] * 128;

    const M = pc.M;
    const N = pc.N;
    const K = pc.K;
    const a_rstr = pc.a_rstr;
    const a_cstr = pc.a_cstr;
    const b_rstr = pc.b_rstr;
    const b_cstr = pc.b_cstr;
    const a_off = pc.a_off;
    const b_off = pc.b_off;

    const V4 = @Vector(4, f32);
    var c0a: V4 = @splat(0.0);
    var c0b: V4 = @splat(0.0);
    var c1a: V4 = @splat(0.0);
    var c1b: V4 = @splat(0.0);
    var c2a: V4 = @splat(0.0);
    var c2b: V4 = @splat(0.0);
    var c3a: V4 = @splat(0.0);
    var c3b: V4 = @splat(0.0);
    var c4a: V4 = @splat(0.0);
    var c4b: V4 = @splat(0.0);
    var c5a: V4 = @splat(0.0);
    var c5b: V4 = @splat(0.0);
    var c6a: V4 = @splat(0.0);
    var c6b: V4 = @splat(0.0);
    var c7a: V4 = @splat(0.0);
    var c7b: V4 = @splat(0.0);

    const num_tiles = (K + 15) / 16;

    const a_m_base = tid / 16;
    const a_kl = tid % 16;

    const b_k_base = tid / 128;
    const b_nl = tid % 128;
    const gn = wg_n + b_nl;

    const rm0 = ly * 4;
    const rm1 = rm0 + 64;
    const rn0 = lx * 4;
    const rn1 = rn0 + 64;

    var t: u32 = 0;
    while (t < num_tiles) : (t += 1) {
        const k_base = t * 16;
        const a_gk = k_base + a_kl;

        if (wg_m + 127 < M and wg_n + 127 < N and k_base + 15 < K) {
            inline for (0..8) |step| {
                const ml = a_m_base + step * 16;
                As[a_kl][ml] = buf_a.data[a_off + (wg_m + ml) * a_rstr + a_gk * a_cstr];

                const kl = b_k_base + step * 2;
                Bs[kl][b_nl] = buf_b.data[b_off + (k_base + kl) * b_rstr + gn * b_cstr];
            }
        } else {
            inline for (0..8) |step| {
                const ml = a_m_base + step * 16;
                const gm = wg_m + ml;
                As[a_kl][ml] = if (gm < M and a_gk < K) buf_a.data[a_off + gm * a_rstr + a_gk * a_cstr] else 0.0;

                const kl = b_k_base + step * 2;
                const b_gk = k_base + kl;
                Bs[kl][b_nl] = if (b_gk < K and gn < N) buf_b.data[b_off + b_gk * b_rstr + gn * b_cstr] else 0.0;
            }
        }

        spv.workgroupBarrier();

        inline for (0..16) |k| {
            const ba = V4{ Bs[k][rn0 + 0], Bs[k][rn0 + 1], Bs[k][rn0 + 2], Bs[k][rn0 + 3] };
            const bb = V4{ Bs[k][rn1 + 0], Bs[k][rn1 + 1], Bs[k][rn1 + 2], Bs[k][rn1 + 3] };

            const a0: V4 = @splat(As[k][rm0 + 0]);
            c0a = @mulAdd(V4, a0, ba, c0a);
            c0b = @mulAdd(V4, a0, bb, c0b);

            const a1: V4 = @splat(As[k][rm0 + 1]);
            c1a = @mulAdd(V4, a1, ba, c1a);
            c1b = @mulAdd(V4, a1, bb, c1b);

            const a2: V4 = @splat(As[k][rm0 + 2]);
            c2a = @mulAdd(V4, a2, ba, c2a);
            c2b = @mulAdd(V4, a2, bb, c2b);

            const a3: V4 = @splat(As[k][rm0 + 3]);
            c3a = @mulAdd(V4, a3, ba, c3a);
            c3b = @mulAdd(V4, a3, bb, c3b);

            const a4: V4 = @splat(As[k][rm1 + 0]);
            c4a = @mulAdd(V4, a4, ba, c4a);
            c4b = @mulAdd(V4, a4, bb, c4b);

            const a5: V4 = @splat(As[k][rm1 + 1]);
            c5a = @mulAdd(V4, a5, ba, c5a);
            c5b = @mulAdd(V4, a5, bb, c5b);

            const a6: V4 = @splat(As[k][rm1 + 2]);
            c6a = @mulAdd(V4, a6, ba, c6a);
            c6b = @mulAdd(V4, a6, bb, c6b);

            const a7: V4 = @splat(As[k][rm1 + 3]);
            c7a = @mulAdd(V4, a7, ba, c7a);
            c7b = @mulAdd(V4, a7, bb, c7b);
        }

        spv.workgroupBarrier();
    }

    const c_rstr = pc.c_rstr;
    const c_off = pc.c_off;
    const accum = pc.accumulate != 0;
    const epi = pc.epilogue;

    const rows_v = [8]u32{
        wg_m + rm0 + 0,
        wg_m + rm0 + 1,
        wg_m + rm0 + 2,
        wg_m + rm0 + 3,
        wg_m + rm1 + 0,
        wg_m + rm1 + 1,
        wg_m + rm1 + 2,
        wg_m + rm1 + 3,
    };
    const vals_a = [8]V4{ c0a, c1a, c2a, c3a, c4a, c5a, c6a, c7a };
    const vals_b = [8]V4{ c0b, c1b, c2b, c3b, c4b, c5b, c6b, c7b };
    const on0 = wg_n + rn0;
    const on1 = wg_n + rn1;

    inline for (0..8) |r| {
        const gm = rows_v[r];
        if (gm < M) {
            const rb = c_off + gm * c_rstr;
            inline for (0..4) |j| {
                if (on0 + j < N) storeElem(rb + on0 + j, on0 + j, vals_a[r][j], accum, epi);
                if (on1 + j < N) storeElem(rb + on1 + j, on1 + j, vals_b[r][j], accum, epi);
            }
        }
    }
}
