//! Winograd F(2x2, 3x3) minimal-filtering 2D Convolution fast path (Lavin & Gray 2016).
//! Cuts 3x3 stride-1 convolution FLOPs by 2.25x (16 multiplies per 2x2 output tile instead of 36)
//! by transforming filters (3x3 -> 4x4) and input tiles (4x4 -> 4x4), executing 16 parallel BLIS GEMMs
//! across `[16, N*tiles, C_in] @ [16, C_in, C_out]`, and inverse-transforming back to 2x2 outputs!

const std = @import("std");
const Mat = @import("tensor.zig").Tensor(f32);
const SpinPool = @import("pool.zig").SpinPool;
const gemm = @import("gemm.zig");

/// Transforms a 3x3 filter `g` -> 4x4 Winograd filter `U = G g G^T`.
/// G = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]]
inline fn transformFilter3x3(g: [9]f32) [16]f32 {
    // T = G * g (4x3)
    var t: [12]f32 = undefined;
    inline for (0..3) |c| {
        const g0 = g[0 * 3 + c];
        const g1 = g[1 * 3 + c];
        const g2 = g[2 * 3 + c];
        t[0 * 3 + c] = g0;
        t[1 * 3 + c] = 0.5 * (g0 + g1 + g2);
        t[2 * 3 + c] = 0.5 * (g0 - g1 + g2);
        t[3 * 3 + c] = g2;
    }
    // U = T * G^T (4x4)
    var u: [16]f32 = undefined;
    inline for (0..4) |r| {
        const t0 = t[r * 3 + 0];
        const t1 = t[r * 3 + 1];
        const t2 = t[r * 3 + 2];
        u[r * 4 + 0] = t0;
        u[r * 4 + 1] = 0.5 * (t0 + t1 + t2);
        u[r * 4 + 2] = 0.5 * (t0 - t1 + t2);
        u[r * 4 + 3] = t2;
    }
    return u;
}

/// Transforms a 4x4 input tile `d` -> 4x4 Winograd tile `V = B^T d B`.
/// B^T = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
inline fn transformInput4x4(d: [16]f32) [16]f32 {
    var t: [16]f32 = undefined;
    inline for (0..4) |c| {
        const d0 = d[0 * 4 + c];
        const d1 = d[1 * 4 + c];
        const d2 = d[2 * 4 + c];
        const d3 = d[3 * 4 + c];
        t[0 * 4 + c] = d0 - d2;
        t[1 * 4 + c] = d1 + d2;
        t[2 * 4 + c] = d2 - d1;
        t[3 * 4 + c] = d1 - d3;
    }
    var v: [16]f32 = undefined;
    inline for (0..4) |r| {
        const t0 = t[r * 4 + 0];
        const t1 = t[r * 4 + 1];
        const t2 = t[r * 4 + 2];
        const t3 = t[r * 4 + 3];
        v[r * 4 + 0] = t0 - t2;
        v[r * 4 + 1] = t1 + t2;
        v[r * 4 + 2] = t2 - t1;
        v[r * 4 + 3] = t1 - t3;
    }
    return v;
}

/// Inverse-transforms a 4x4 Winograd output tile `M` -> 2x2 spatial output `Y = A^T M A`.
/// A^T = [[1, 1, 1, 0], [0, 1, -1, -1]]
inline fn transformOutput4x4(m: [16]f32) [4]f32 {
    var t: [8]f32 = undefined;
    inline for (0..4) |c| {
        const m0 = m[0 * 4 + c];
        const m1 = m[1 * 4 + c];
        const m2 = m[2 * 4 + c];
        const m3 = m[3 * 4 + c];
        t[0 * 4 + c] = m0 + m1 + m2;
        t[1 * 4 + c] = m1 - m2 - m3;
    }
    return .{
        t[0] + t[1] + t[2],
        t[1] - t[2] - t[3],
        t[4] + t[5] + t[6],
        t[5] - t[6] - t[7],
    };
}

/// High-speed Winograd F(2x2, 3x3) stride-1 2D convolution:
/// `x: [N, C_in, H, W]`, `weight: [C_out, C_in, 3, 3]`, optional `bias: [C_out]`,
/// writes `out: [N, C_out, out_h, out_w]` where `out_h = H + 2*padding - 2`, `out_w = W + 2*padding - 2`.
pub fn conv2d3x3(
    scratch_alloc: std.mem.Allocator,
    out: Mat,
    x: Mat,
    weight: Mat,
    bias: ?[]const f32,
    padding: usize,
    pool: ?*SpinPool,
) !void {
    std.debug.assert(x.rank == 4 and weight.rank == 4 and out.rank == 4);
    std.debug.assert(weight.shape[2] == 3 and weight.shape[3] == 3);

    const n = x.shape[0];
    const c_in = x.shape[1];
    const h = x.shape[2];
    const w_in = x.shape[3];
    const c_out = weight.shape[0];
    const out_h = out.shape[2];
    const out_w = out.shape[3];

    const tiles_h = (out_h + 1) / 2;
    const tiles_w = (out_w + 1) / 2;
    const tiles_per_img = tiles_h * tiles_w;
    const total_tiles = n * tiles_per_img;

    // 1) Transform all 3x3 filters -> U [16, C_in, C_out]
    const u_buf = try Mat.alloc(scratch_alloc, &.{ 16, c_in, c_out });
    defer u_buf.deinit(scratch_alloc);
    for (0..c_out) |co| {
        for (0..c_in) |ci| {
            var g: [9]f32 = undefined;
            for (0..3) |fh| for (0..3) |fw| {
                g[fh * 3 + fw] = weight.get4(co, ci, fh, fw);
            };
            const u = transformFilter3x3(g);
            inline for (0..16) |p| u_buf.at3(p, ci, co).* = u[p];
        }
    }

    // 2) Transform all 4x4 input tiles -> V [16, total_tiles, C_in]
    const v_buf = try Mat.alloc(scratch_alloc, &.{ 16, total_tiles, c_in });
    defer v_buf.deinit(scratch_alloc);
    const pad_i: isize = @intCast(padding);
    const h_i: isize = @intCast(h);
    const w_i: isize = @intCast(w_in);

    for (0..n) |ni| {
        for (0..tiles_h) |th| {
            const base_ih: isize = @as(isize, @intCast(th * 2)) - pad_i;
            for (0..tiles_w) |tw| {
                const base_iw: isize = @as(isize, @intCast(tw * 2)) - pad_i;
                const tile_idx = ni * tiles_per_img + th * tiles_w + tw;
                for (0..c_in) |ci| {
                    var d: [16]f32 = undefined;
                    inline for (0..4) |r| {
                        const ih = base_ih + @as(isize, @intCast(r));
                        inline for (0..4) |c| {
                            const iw = base_iw + @as(isize, @intCast(c));
                            d[r * 4 + c] = if (ih >= 0 and ih < h_i and iw >= 0 and iw < w_i)
                                x.get4(ni, ci, @intCast(ih), @intCast(iw))
                            else
                                0.0;
                        }
                    }
                    const v = transformInput4x4(d);
                    inline for (0..16) |p| v_buf.at3(p, tile_idx, ci).* = v[p];
                }
            }
        }
    }

    // 3) 16 batched BLIS GEMMs in parallel across SpinPool: M[p] = V[p] @ U[p] -> [16, total_tiles, C_out]
    const m_buf = try Mat.alloc(scratch_alloc, &.{ 16, total_tiles, c_out });
    defer m_buf.deinit(scratch_alloc);
    gemm.batchedGemm(f32, false, m_buf, v_buf, u_buf, pool);

    // 4) Inverse transform M -> 2x2 output tiles + bias -> out [N, C_out, out_h, out_w]
    for (0..n) |ni| {
        for (0..tiles_h) |th| {
            const oh0 = th * 2;
            for (0..tiles_w) |tw| {
                const ow0 = tw * 2;
                const tile_idx = ni * tiles_per_img + th * tiles_w + tw;
                for (0..c_out) |co| {
                    var m: [16]f32 = undefined;
                    inline for (0..16) |p| m[p] = m_buf.get3(p, tile_idx, co);
                    const y = transformOutput4x4(m);
                    const b_val: f32 = if (bias) |bd| bd[co] else 0.0;

                    out.at4(ni, co, oh0, ow0).* = y[0] + b_val;
                    if (ow0 + 1 < out_w) out.at4(ni, co, oh0, ow0 + 1).* = y[1] + b_val;
                    if (oh0 + 1 < out_h) {
                        out.at4(ni, co, oh0 + 1, ow0).* = y[2] + b_val;
                        if (ow0 + 1 < out_w) out.at4(ni, co, oh0 + 1, ow0 + 1).* = y[3] + b_val;
                    }
                }
            }
        }
    }
}

test "Winograd F(2x2, 3x3) matches direct 2D convolution exactly across odd/even sizes and padding" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const rng = prng.random();

    inline for (.{ .{ 2, 4, 6, 7, 7, 1 }, .{ 1, 3, 5, 8, 9, 0 } }) |cfg| {
        const n = cfg[0];
        const ci = cfg[1];
        const co = cfg[2];
        const h = cfg[3];
        const w = cfg[4];
        const pad = cfg[5];
        const oh = h + 2 * pad - 2;
        const ow = w + 2 * pad - 2;

        const x = try Mat.randUniform(alloc, &.{ n, ci, h, w }, rng, -1, 1);
        defer x.deinit(alloc);
        const filt = try Mat.randUniform(alloc, &.{ co, ci, 3, 3 }, rng, -1, 1);
        defer filt.deinit(alloc);
        const bias = try alloc.alloc(f32, co);
        defer alloc.free(bias);
        for (bias) |*b| b.* = rng.float(f32) - 0.5;

        const out_wino = try Mat.zeros(alloc, &.{ n, co, oh, ow });
        defer out_wino.deinit(alloc);
        try conv2d3x3(alloc, out_wino, x, filt, bias, pad, null);

        const out_ref = try Mat.zeros(alloc, &.{ n, co, oh, ow });
        defer out_ref.deinit(alloc);
        for (0..n) |ni| for (0..co) |o| for (0..oh) |r| for (0..ow) |c| {
            var acc: f32 = bias[o];
            for (0..ci) |ic| for (0..3) |fh| for (0..3) |fw| {
                const ih_s: isize = @as(isize, @intCast(r + fh)) - @as(isize, @intCast(pad));
                const iw_s: isize = @as(isize, @intCast(c + fw)) - @as(isize, @intCast(pad));
                if (ih_s >= 0 and ih_s < h and iw_s >= 0 and iw_s < w) {
                    acc += x.get4(ni, ic, @intCast(ih_s), @intCast(iw_s)) * filt.get4(o, ic, fh, fw);
                }
            };
            out_ref.at4(ni, o, r, c).* = acc;
        };

        for (out_ref.data, out_wino.data) |exp, got| {
            try std.testing.expectApproxEqAbs(exp, got, 1e-4);
        }
    }
}
