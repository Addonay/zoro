const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;
const SpinPool = @import("pool.zig").SpinPool;

/// High-performance 2D matrix multiply:
///   - `gemm`:      `dest = a * b`
///   - `gemmAccum`: `dest += a * b`
///
/// Uses a BLIS-style cache-packed 6x16 (f32) / 6x8 (f64) AVX2/FMA register microkernel
/// with L1/L2 panel packing for medium/large matrices (handles normal and transposed inputs
/// at full speed), a zero-packing direct SIMD fast path for tiny matrices, and lock-free
/// `SpinPool` parallelism across row blocks.
pub fn gemm(comptime T: type, dest: Tensor(T), a: Tensor(T), b: Tensor(T), pool: ?*SpinPool) void {
    gemmImpl(T, false, dest, a, b, pool);
}

pub fn gemmAccum(comptime T: type, dest: Tensor(T), a: Tensor(T), b: Tensor(T), pool: ?*SpinPool) void {
    gemmImpl(T, true, dest, a, b, pool);
}

/// Batched N-D matrix multiply for 2D, 3D (`[B, M, K] @ [B, K, N]`), or 4D (`[B, H, M, K] @ [B, H, K, N]`).
/// Supports batch-dimension broadcasting when either input has batch dim 1, and parallelizes
/// across `[B]` / `[B * H]` slices on `SpinPool` with zero lock contention!
pub fn batchedGemm(comptime T: type, comptime accumulate: bool, dest: Tensor(T), a: Tensor(T), b: Tensor(T), pool: ?*SpinPool) void {
    std.debug.assert(dest.rank == a.rank and a.rank == b.rank and dest.rank >= 2 and dest.rank <= 4);
    if (dest.rank == 2) {
        gemmImpl(T, accumulate, dest, a, b, pool);
        return;
    }

    const m = dest.shape[dest.rank - 2];
    const n = dest.shape[dest.rank - 1];
    const k = a.shape[a.rank - 1];
    std.debug.assert(a.shape[a.rank - 2] == m and b.shape[b.rank - 2] == k and b.shape[b.rank - 1] == n);

    if (dest.rank == 3) {
        const batches = dest.shape[0];
        if (pool) |p| {
            if (p.num_workers > 0 and batches >= 2 and batches * m * n * k >= 65_536) {
                const Ctx = struct { dest: Tensor(T), a: Tensor(T), b: Tensor(T), m: usize, n: usize, k: usize };
                const ctx = Ctx{ .dest = dest, .a = a, .b = b, .m = m, .n = n, .k = k };
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        for (start..end) |bi| {
                            const a_bi = if (c.a.shape[0] == 1) 0 else bi;
                            const b_bi = if (c.b.shape[0] == 1) 0 else bi;
                            const d_2d = slice2dAt(T, c.dest, bi * c.dest.strides[0], c.m, c.n, c.dest.strides[1], c.dest.strides[2]);
                            const a_2d = slice2dAt(T, c.a, a_bi * c.a.strides[0], c.m, c.k, c.a.strides[1], c.a.strides[2]);
                            const b_2d = slice2dAt(T, c.b, b_bi * c.b.strides[0], c.k, c.n, c.b.strides[1], c.b.strides[2]);
                            gemmImpl(T, accumulate, d_2d, a_2d, b_2d, null);
                        }
                    }
                }.run;
                p.parallelFor(batches, 1, &ctx, worker);
                return;
            }
        }
        for (0..batches) |bi| {
            const a_bi = if (a.shape[0] == 1) 0 else bi;
            const b_bi = if (b.shape[0] == 1) 0 else bi;
            const d_2d = slice2dAt(T, dest, bi * dest.strides[0], m, n, dest.strides[1], dest.strides[2]);
            const a_2d = slice2dAt(T, a, a_bi * a.strides[0], m, k, a.strides[1], a.strides[2]);
            const b_2d = slice2dAt(T, b, b_bi * b.strides[0], k, n, b.strides[1], b.strides[2]);
            gemmImpl(T, accumulate, d_2d, a_2d, b_2d, pool);
        }
        return;
    }

    // Rank 4: [B, H, M, K] @ [B, H, K, N]
    const b_dim = dest.shape[0];
    const h_dim = dest.shape[1];
    const total_slices = b_dim * h_dim;
    if (pool) |p| {
        if (p.num_workers > 0 and total_slices >= 2 and total_slices * m * n * k >= 65_536) {
            const Ctx = struct { dest: Tensor(T), a: Tensor(T), b: Tensor(T), h_dim: usize, m: usize, n: usize, k: usize };
            const ctx = Ctx{ .dest = dest, .a = a, .b = b, .h_dim = h_dim, .m = m, .n = n, .k = k };
            const worker = struct {
                fn run(raw: *const anyopaque, start: usize, end: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    for (start..end) |flat| {
                        const bi = flat / c.h_dim;
                        const hi = flat % c.h_dim;
                        const a_bi = if (c.a.shape[0] == 1) 0 else bi;
                        const b_bi = if (c.b.shape[0] == 1) 0 else bi;
                        const a_hi = if (c.a.shape[1] == 1) 0 else hi;
                        const b_hi = if (c.b.shape[1] == 1) 0 else hi;
                        const d_2d = slice2dAt(T, c.dest, bi * c.dest.strides[0] + hi * c.dest.strides[1], c.m, c.n, c.dest.strides[2], c.dest.strides[3]);
                        const a_2d = slice2dAt(T, c.a, a_bi * c.a.strides[0] + a_hi * c.a.strides[1], c.m, c.k, c.a.strides[2], c.a.strides[3]);
                        const b_2d = slice2dAt(T, c.b, b_bi * c.b.strides[0] + b_hi * c.b.strides[1], c.k, c.n, c.b.strides[2], c.b.strides[3]);
                        gemmImpl(T, accumulate, d_2d, a_2d, b_2d, null);
                    }
                }
            }.run;
            p.parallelFor(total_slices, 1, &ctx, worker);
            return;
        }
    }

    for (0..b_dim) |bi| {
        const a_bi = if (a.shape[0] == 1) 0 else bi;
        const b_bi = if (b.shape[0] == 1) 0 else bi;
        for (0..h_dim) |hi| {
            const a_hi = if (a.shape[1] == 1) 0 else hi;
            const b_hi = if (b.shape[1] == 1) 0 else hi;
            const d_2d = slice2dAt(T, dest, bi * dest.strides[0] + hi * dest.strides[1], m, n, dest.strides[2], dest.strides[3]);
            const a_2d = slice2dAt(T, a, a_bi * a.strides[0] + a_hi * a.strides[1], m, k, a.strides[2], a.strides[3]);
            const b_2d = slice2dAt(T, b, b_bi * b.strides[0] + b_hi * b.strides[1], k, n, b.strides[2], b.strides[3]);
            gemmImpl(T, accumulate, d_2d, a_2d, b_2d, pool);
        }
    }
}

fn slice2dAt(comptime T: type, src: Tensor(T), base_off: usize, r: usize, c: usize, rstr: usize, cstr: usize) Tensor(T) {
    return .{
        .rank = 2,
        .shape = .{ r, c, 1, 1, 1, 1 },
        .strides = .{ rstr, cstr, 1, 1, 1, 1 },
        .data = src.data[base_off..],
    };
}

fn BlisConfig(comptime T: type) type {
    return struct {
        pub const V: usize = if (T == f32) 8 else 4;
        pub const Vec = @Vector(V, T);
        pub const MR: usize = 6;
        pub const NR: usize = 2 * V; // 16 for f32, 8 for f64
        pub const MC: usize = 72; // 12 * MR -> 72 * 256 * 4 = 72 KiB (L2-resident)
        pub const KC: usize = 256; // 256 * 16 * 4 = 16 KiB per B micro-panel (L1-resident)
        pub const NC: usize = 512; // 32 * NR -> 256 * 512 * 4 = 512 KiB packed B panel (L3-resident)
    };
}

// Thread-local 64-byte aligned A & B panel buffers (zero heap allocations and zero lock contention!)
threadlocal var tl_pack_a_f32: [BlisConfig(f32).MC * BlisConfig(f32).KC]f32 align(64) = undefined;
threadlocal var tl_pack_a_f64: [BlisConfig(f64).MC * BlisConfig(f64).KC]f64 align(64) = undefined;
threadlocal var tl_pack_b_f32: [BlisConfig(f32).KC * BlisConfig(f32).NC]f32 align(64) = undefined;
threadlocal var tl_pack_b_f64: [BlisConfig(f64).KC * BlisConfig(f64).NC]f64 align(64) = undefined;

// Shared aligned B panel buffers packed in parallel across threads before parallel M-tile dispatch
var shared_pack_b_f32: [BlisConfig(f32).KC * BlisConfig(f32).NC]f32 align(64) = undefined;
var shared_pack_b_f64: [BlisConfig(f64).KC * BlisConfig(f64).NC]f64 align(64) = undefined;
var b_pack_mutex: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

fn acquireBPack() void {
    while (b_pack_mutex.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn releaseBPack() void {
    b_pack_mutex.store(false, .release);
}

fn getPackA(comptime T: type) []T {
    return if (T == f32) &tl_pack_a_f32 else &tl_pack_a_f64;
}

fn getTlPackB(comptime T: type) []T {
    return if (T == f32) &tl_pack_b_f32 else &tl_pack_b_f64;
}

fn getSharedPackB(comptime T: type) []T {
    return if (T == f32) &shared_pack_b_f32 else &shared_pack_b_f64;
}

fn gemmImpl(
    comptime T: type,
    comptime accumulate: bool,
    dest: Tensor(T),
    a: Tensor(T),
    b: Tensor(T),
    pool: ?*SpinPool,
) void {
    std.debug.assert(dest.rank == 2 and a.rank == 2 and b.rank == 2);
    std.debug.assert(dest.rows() == a.rows());
    std.debug.assert(dest.cols() == b.cols());
    std.debug.assert(a.cols() == b.rows());

    const m = dest.rows();
    const n = dest.cols();
    const k_dim = a.cols();
    if (m == 0 or n == 0 or k_dim == 0) return;

    // Tiny matrices: direct register-blocked SIMD without packing overhead
    if (m * n * k_dim < 65_536 or dest.colStride() != 1) {
        gemmDirectRows(T, accumulate, dest, a, b, 0, m);
        return;
    }

    gemmBlis(T, accumulate, dest, a, b, pool);
}

/// Packs an `mc x kc` block of `a` starting at `(row0, p0)` into sequential `MR`-row micro-panels.
fn packA(comptime T: type, dst: []T, a: Tensor(T), row0: usize, mc: usize, p0: usize, kc: usize) void {
    const MR = BlisConfig(T).MR;
    const a_rstr = a.rowStride();
    const a_cstr = a.colStride();

    var out_idx: usize = 0;
    var ir: usize = 0;
    while (ir < mc) : (ir += MR) {
        const mr = @min(MR, mc - ir);
        if (mr == MR and a_cstr == 1) {
            const r0 = a.data[(row0 + ir + 0) * a_rstr + p0 ..];
            const r1 = a.data[(row0 + ir + 1) * a_rstr + p0 ..];
            const r2 = a.data[(row0 + ir + 2) * a_rstr + p0 ..];
            const r3 = a.data[(row0 + ir + 3) * a_rstr + p0 ..];
            const r4 = a.data[(row0 + ir + 4) * a_rstr + p0 ..];
            const r5 = a.data[(row0 + ir + 5) * a_rstr + p0 ..];
            for (0..kc) |k| {
                dst[out_idx + 0] = r0[k];
                dst[out_idx + 1] = r1[k];
                dst[out_idx + 2] = r2[k];
                dst[out_idx + 3] = r3[k];
                dst[out_idx + 4] = r4[k];
                dst[out_idx + 5] = r5[k];
                out_idx += MR;
            }
        } else if (mr == MR and a_rstr == 1) {
            // Contiguous along i (transposed A: A^T)! Reads 6 consecutive floats per k!
            for (0..kc) |k| {
                const col = a.data[(p0 + k) * a_cstr + (row0 + ir) ..];
                dst[out_idx + 0] = col[0];
                dst[out_idx + 1] = col[1];
                dst[out_idx + 2] = col[2];
                dst[out_idx + 3] = col[3];
                dst[out_idx + 4] = col[4];
                dst[out_idx + 5] = col[5];
                out_idx += MR;
            }
        } else {
            for (0..kc) |k| {
                for (0..mr) |r| {
                    dst[out_idx + r] = a.get2(row0 + ir + r, p0 + k);
                }
                for (mr..MR) |r| dst[out_idx + r] = 0;
                out_idx += MR;
            }
        }
    }
}

/// Packs a sub-range `[jr_start, jr_end)` of a `kc x nc` block of `b` into sequential `NR`-col micro-panels.
/// Fast paths for BOTH row-major `B` (`b_cstr == 1`) AND transposed `B^T` (`b_rstr == 1`)!
fn packBRange(comptime T: type, dst: []T, b: Tensor(T), p0: usize, kc: usize, j0: usize, nc: usize, jr_start: usize, jr_end: usize) void {
    const NR = BlisConfig(T).NR;
    const b_rstr = b.rowStride();
    const b_cstr = b.colStride();

    var jr: usize = jr_start;
    var out_idx: usize = (jr_start / NR) * kc * NR;
    while (jr < jr_end) : (jr += NR) {
        const nr = @min(NR, nc - jr);
        if (nr == NR and b_cstr == 1) {
            for (0..kc) |k| {
                const src = b.data[(p0 + k) * b_rstr + (j0 + jr) ..];
                @memcpy(dst[out_idx .. out_idx + NR], src[0..NR]);
                out_idx += NR;
            }
        } else if (nr == NR and b_rstr == 1) {
            // Transposed B^T: rows along K are contiguous in memory for each column c!
            var col_ptrs: [NR][*]const T = undefined;
            inline for (0..NR) |c| {
                col_ptrs[c] = b.data.ptr + (j0 + jr + c) * b_cstr + p0;
            }
            var k: usize = 0;
            while (k + 4 <= kc) : (k += 4) {
                inline for (0..4) |dk| {
                    inline for (0..NR) |c| {
                        dst[out_idx + c] = col_ptrs[c][k + dk];
                    }
                    out_idx += NR;
                }
            }
            while (k < kc) : (k += 1) {
                inline for (0..NR) |c| {
                    dst[out_idx + c] = col_ptrs[c][k];
                }
                out_idx += NR;
            }
        } else {
            for (0..kc) |k| {
                for (0..nr) |c| {
                    dst[out_idx + c] = b.get2(p0 + k, j0 + jr + c);
                }
                for (nr..NR) |c| dst[out_idx + c] = 0;
                out_idx += NR;
            }
        }
    }
}

fn packB(comptime T: type, dst: []T, b: Tensor(T), p0: usize, kc: usize, j0: usize, nc: usize, pool: ?*SpinPool) void {
    const NR = BlisConfig(T).NR;
    if (pool) |p| {
        if (p.num_workers > 0 and nc >= 4 * NR and kc * nc >= 16_384) {
            const Ctx = struct { dst: []T, b: Tensor(T), p0: usize, kc: usize, j0: usize, nc: usize };
            const ctx = Ctx{ .dst = dst, .b = b, .p0 = p0, .kc = kc, .j0 = j0, .nc = nc };
            const worker = struct {
                fn run(raw: *const anyopaque, start: usize, end: usize) void {
                    const c: *const Ctx = @ptrCast(@alignCast(raw));
                    packBRange(T, c.dst, c.b, c.p0, c.kc, c.j0, c.nc, start, end);
                }
            }.run;
            p.parallelFor(nc, NR, &ctx, worker);
            return;
        }
    }
    packBRange(T, dst, b, p0, kc, j0, nc, 0, nc);
}

/// 6x(2*V) register-accumulating FMA microkernel on packed A (`kc * 6`) and packed B (`kc * 2*V`).
inline fn microkernel(
    comptime T: type,
    comptime accum_c: bool,
    kc: usize,
    a_ptr: [*]const T,
    b_ptr: [*]const T,
    c_ptr: [*]T,
    c_rstr: usize,
    mr: usize,
    nr: usize,
) void {
    const Cfg = BlisConfig(T);
    const V = Cfg.V;
    const Vec = Cfg.Vec;
    const MR = Cfg.MR;
    const NR = Cfg.NR;

    var c00: Vec = @splat(0);
    var c01: Vec = @splat(0);
    var c10: Vec = @splat(0);
    var c11: Vec = @splat(0);
    var c20: Vec = @splat(0);
    var c21: Vec = @splat(0);
    var c30: Vec = @splat(0);
    var c31: Vec = @splat(0);
    var c40: Vec = @splat(0);
    var c41: Vec = @splat(0);
    var c50: Vec = @splat(0);
    var c51: Vec = @splat(0);

    if (accum_c and mr == MR and nr == NR) {
        c00 = c_ptr[0 * c_rstr ..][0..V].*;
        c01 = c_ptr[0 * c_rstr + V ..][0..V].*;
        c10 = c_ptr[1 * c_rstr ..][0..V].*;
        c11 = c_ptr[1 * c_rstr + V ..][0..V].*;
        c20 = c_ptr[2 * c_rstr ..][0..V].*;
        c21 = c_ptr[2 * c_rstr + V ..][0..V].*;
        c30 = c_ptr[3 * c_rstr ..][0..V].*;
        c31 = c_ptr[3 * c_rstr + V ..][0..V].*;
        c40 = c_ptr[4 * c_rstr ..][0..V].*;
        c41 = c_ptr[4 * c_rstr + V ..][0..V].*;
        c50 = c_ptr[5 * c_rstr ..][0..V].*;
        c51 = c_ptr[5 * c_rstr + V ..][0..V].*;
    }

    var ap = a_ptr;
    var bp = b_ptr;
    var k: usize = 0;
    while (k + 4 <= kc) : (k += 4) {
        @prefetch(ap + 8 * MR, .{ .rw = .read, .locality = 3, .cache = .data });
        @prefetch(bp + 8 * NR, .{ .rw = .read, .locality = 3, .cache = .data });
        inline for (0..4) |_| {
            const b0: Vec = bp[0..V].*;
            const b1: Vec = bp[V .. 2 * V].*;

            const a0: Vec = @splat(ap[0]);
            c00 = @mulAdd(Vec, a0, b0, c00);
            c01 = @mulAdd(Vec, a0, b1, c01);

            const a1: Vec = @splat(ap[1]);
            c10 = @mulAdd(Vec, a1, b0, c10);
            c11 = @mulAdd(Vec, a1, b1, c11);

            const a2: Vec = @splat(ap[2]);
            c20 = @mulAdd(Vec, a2, b0, c20);
            c21 = @mulAdd(Vec, a2, b1, c21);

            const a3: Vec = @splat(ap[3]);
            c30 = @mulAdd(Vec, a3, b0, c30);
            c31 = @mulAdd(Vec, a3, b1, c31);

            const a4: Vec = @splat(ap[4]);
            c40 = @mulAdd(Vec, a4, b0, c40);
            c41 = @mulAdd(Vec, a4, b1, c41);

            const a5: Vec = @splat(ap[5]);
            c50 = @mulAdd(Vec, a5, b0, c50);
            c51 = @mulAdd(Vec, a5, b1, c51);

            ap += MR;
            bp += NR;
        }
    }
    while (k < kc) : (k += 1) {
        const b0: Vec = bp[0..V].*;
        const b1: Vec = bp[V .. 2 * V].*;

        const a0: Vec = @splat(ap[0]);
        c00 = @mulAdd(Vec, a0, b0, c00);
        c01 = @mulAdd(Vec, a0, b1, c01);

        const a1: Vec = @splat(ap[1]);
        c10 = @mulAdd(Vec, a1, b0, c10);
        c11 = @mulAdd(Vec, a1, b1, c11);

        const a2: Vec = @splat(ap[2]);
        c20 = @mulAdd(Vec, a2, b0, c20);
        c21 = @mulAdd(Vec, a2, b1, c21);

        const a3: Vec = @splat(ap[3]);
        c30 = @mulAdd(Vec, a3, b0, c30);
        c31 = @mulAdd(Vec, a3, b1, c31);

        const a4: Vec = @splat(ap[4]);
        c40 = @mulAdd(Vec, a4, b0, c40);
        c41 = @mulAdd(Vec, a4, b1, c41);

        const a5: Vec = @splat(ap[5]);
        c50 = @mulAdd(Vec, a5, b0, c50);
        c51 = @mulAdd(Vec, a5, b1, c51);

        ap += MR;
        bp += NR;
    }

    if (mr == MR and nr == NR) {
        c_ptr[0 * c_rstr ..][0..V].* = c00;
        c_ptr[0 * c_rstr + V ..][0..V].* = c01;
        c_ptr[1 * c_rstr ..][0..V].* = c10;
        c_ptr[1 * c_rstr + V ..][0..V].* = c11;
        c_ptr[2 * c_rstr ..][0..V].* = c20;
        c_ptr[2 * c_rstr + V ..][0..V].* = c21;
        c_ptr[3 * c_rstr ..][0..V].* = c30;
        c_ptr[3 * c_rstr + V ..][0..V].* = c31;
        c_ptr[4 * c_rstr ..][0..V].* = c40;
        c_ptr[4 * c_rstr + V ..][0..V].* = c41;
        c_ptr[5 * c_rstr ..][0..V].* = c50;
        c_ptr[5 * c_rstr + V ..][0..V].* = c51;
    } else {
        var tmp: [MR][NR]T = undefined;
        tmp[0][0..V].* = c00;
        tmp[0][V..NR].* = c01;
        tmp[1][0..V].* = c10;
        tmp[1][V..NR].* = c11;
        tmp[2][0..V].* = c20;
        tmp[2][V..NR].* = c21;
        tmp[3][0..V].* = c30;
        tmp[3][V..NR].* = c31;
        tmp[4][0..V].* = c40;
        tmp[4][V..NR].* = c41;
        tmp[5][0..V].* = c50;
        tmp[5][V..NR].* = c51;

        for (0..mr) |r| {
            const dst = c_ptr[r * c_rstr ..];
            if (accum_c) {
                for (0..nr) |c| dst[c] += tmp[r][c];
            } else {
                for (0..nr) |c| dst[c] = tmp[r][c];
            }
        }
    }
}

fn gemmBlisMacroRange(
    comptime T: type,
    comptime accum_c: bool,
    dest: Tensor(T),
    a: Tensor(T),
    pack_b: []const T,
    j0: usize,
    nc: usize,
    p0: usize,
    kc: usize,
    row_start: usize,
    row_end: usize,
) void {
    const Cfg = BlisConfig(T);
    const MR = Cfg.MR;
    const NR = Cfg.NR;
    const MC = Cfg.MC;

    const pack_a = getPackA(T);
    const d_rstr = dest.rowStride();

    var i: usize = row_start;
    while (i < row_end) : (i += MC) {
        const mc = @min(MC, row_end - i);
        packA(T, pack_a, a, i, mc, p0, kc);

        var jr: usize = 0;
        var b_panel_off: usize = 0;
        while (jr < nc) : ({
            jr += NR;
            b_panel_off += kc * NR;
        }) {
            const nr = @min(NR, nc - jr);
            const b_ptr = pack_b.ptr + b_panel_off;

            var ir: usize = 0;
            var a_panel_off: usize = 0;
            while (ir < mc) : ({
                ir += MR;
                a_panel_off += kc * MR;
            }) {
                const mr = @min(MR, mc - ir);
                const c_ptr = dest.data.ptr + (i + ir) * d_rstr + (j0 + jr);
                microkernel(T, accum_c, kc, pack_a.ptr + a_panel_off, b_ptr, c_ptr, d_rstr, mr, nr);
            }
        }
    }
}

fn gemmBlis(
    comptime T: type,
    comptime accumulate: bool,
    dest: Tensor(T),
    a: Tensor(T),
    b: Tensor(T),
    pool: ?*SpinPool,
) void {
    const Cfg = BlisConfig(T);
    const KC = Cfg.KC;
    const NC = Cfg.NC;
    const MR = Cfg.MR;

    const m = dest.rows();
    const n = dest.cols();
    const k_dim = a.cols();

    const use_pool = if (pool) |p| (p.num_workers > 0 and m >= 24 and m * n * k_dim >= 300_000) else false;

    // Single-threaded calls (including parallel batchedGemm workers!) use lock-free thread-local packB!
    if (!use_pool) {
        const pack_b = getTlPackB(T);
        var j0: usize = 0;
        while (j0 < n) : (j0 += NC) {
            const nc = @min(NC, n - j0);
            var p0: usize = 0;
            while (p0 < k_dim) : (p0 += KC) {
                const kc = @min(KC, k_dim - p0);
                const accum_this_k = accumulate or (p0 != 0);
                packB(T, pack_b, b, p0, kc, j0, nc, null);
                if (accum_this_k) {
                    gemmBlisMacroRange(T, true, dest, a, pack_b, j0, nc, p0, kc, 0, m);
                } else {
                    gemmBlisMacroRange(T, false, dest, a, pack_b, j0, nc, p0, kc, 0, m);
                }
            }
        }
        return;
    }

    acquireBPack();
    defer releaseBPack();
    const pack_b = getSharedPackB(T);

    var j0: usize = 0;
    while (j0 < n) : (j0 += NC) {
        const nc = @min(NC, n - j0);

        var p0: usize = 0;
        while (p0 < k_dim) : (p0 += KC) {
            const kc = @min(KC, k_dim - p0);
            const first_k = (p0 == 0);
            const accum_this_k = accumulate or !first_k;

            packB(T, pack_b, b, p0, kc, j0, nc, pool);

            const Ctx = struct {
                dest: Tensor(T),
                a: Tensor(T),
                pack_b: []const T,
                j0: usize,
                nc: usize,
                p0: usize,
                kc: usize,
            };
            const ctx = Ctx{ .dest = dest, .a = a, .pack_b = pack_b, .j0 = j0, .nc = nc, .p0 = p0, .kc = kc };
            if (accum_this_k) {
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        gemmBlisMacroRange(T, true, c.dest, c.a, c.pack_b, c.j0, c.nc, c.p0, c.kc, start, end);
                    }
                }.run;
                pool.?.parallelFor(m, MR, &ctx, worker);
            } else {
                const worker = struct {
                    fn run(raw: *const anyopaque, start: usize, end: usize) void {
                        const c: *const Ctx = @ptrCast(@alignCast(raw));
                        gemmBlisMacroRange(T, false, c.dest, c.a, c.pack_b, c.j0, c.nc, c.p0, c.kc, start, end);
                    }
                }.run;
                pool.?.parallelFor(m, MR, &ctx, worker);
            }
        }
    }
}

/// Direct zero-packing SIMD kernel for tiny matrices and non-unit-stride destinations.
pub fn gemmDirectRows(
    comptime T: type,
    comptime accumulate: bool,
    dest: Tensor(T),
    a: Tensor(T),
    b: Tensor(T),
    row_start: usize,
    row_end: usize,
) void {
    const V = if (T == f32) 8 else 4;
    const Vec = @Vector(V, T);

    const n = dest.cols();
    const k_dim = a.cols();
    const d_rstr = dest.rowStride();
    const b_rstr = b.rowStride();

    if (dest.colStride() == 1 and b.colStride() == 1) {
        var i: usize = row_start;
        while (i + 4 <= row_end) : (i += 4) {
            const d0 = dest.data[(i + 0) * d_rstr ..];
            const d1 = dest.data[(i + 1) * d_rstr ..];
            const d2 = dest.data[(i + 2) * d_rstr ..];
            const d3 = dest.data[(i + 3) * d_rstr ..];

            var j: usize = 0;
            while (j + 2 * V <= n) : (j += 2 * V) {
                var c00: Vec = if (accumulate) d0[j..][0..V].* else @splat(0);
                var c01: Vec = if (accumulate) d0[j + V ..][0..V].* else @splat(0);
                var c10: Vec = if (accumulate) d1[j..][0..V].* else @splat(0);
                var c11: Vec = if (accumulate) d1[j + V ..][0..V].* else @splat(0);
                var c20: Vec = if (accumulate) d2[j..][0..V].* else @splat(0);
                var c21: Vec = if (accumulate) d2[j + V ..][0..V].* else @splat(0);
                var c30: Vec = if (accumulate) d3[j..][0..V].* else @splat(0);
                var c31: Vec = if (accumulate) d3[j + V ..][0..V].* else @splat(0);

                for (0..k_dim) |k| {
                    const b_row = b.data[k * b_rstr + j ..];
                    const bv0: Vec = b_row[0..V].*;
                    const bv1: Vec = b_row[V .. 2 * V].*;
                    c00 = @mulAdd(Vec, @splat(a.get2(i + 0, k)), bv0, c00);
                    c01 = @mulAdd(Vec, @splat(a.get2(i + 0, k)), bv1, c01);
                    c10 = @mulAdd(Vec, @splat(a.get2(i + 1, k)), bv0, c10);
                    c11 = @mulAdd(Vec, @splat(a.get2(i + 1, k)), bv1, c11);
                    c20 = @mulAdd(Vec, @splat(a.get2(i + 2, k)), bv0, c20);
                    c21 = @mulAdd(Vec, @splat(a.get2(i + 2, k)), bv1, c21);
                    c30 = @mulAdd(Vec, @splat(a.get2(i + 3, k)), bv0, c30);
                    c31 = @mulAdd(Vec, @splat(a.get2(i + 3, k)), bv1, c31);
                }

                d0[j..][0..V].* = c00;
                d0[j + V ..][0..V].* = c01;
                d1[j..][0..V].* = c10;
                d1[j + V ..][0..V].* = c11;
                d2[j..][0..V].* = c20;
                d2[j + V ..][0..V].* = c21;
                d3[j..][0..V].* = c30;
                d3[j + V ..][0..V].* = c31;
            }
            while (j + V <= n) : (j += V) {
                var c0: Vec = if (accumulate) d0[j..][0..V].* else @splat(0);
                var c1: Vec = if (accumulate) d1[j..][0..V].* else @splat(0);
                var c2: Vec = if (accumulate) d2[j..][0..V].* else @splat(0);
                var c3: Vec = if (accumulate) d3[j..][0..V].* else @splat(0);
                for (0..k_dim) |k| {
                    const bv: Vec = b.data[k * b_rstr + j ..][0..V].*;
                    c0 = @mulAdd(Vec, @splat(a.get2(i + 0, k)), bv, c0);
                    c1 = @mulAdd(Vec, @splat(a.get2(i + 1, k)), bv, c1);
                    c2 = @mulAdd(Vec, @splat(a.get2(i + 2, k)), bv, c2);
                    c3 = @mulAdd(Vec, @splat(a.get2(i + 3, k)), bv, c3);
                }
                d0[j..][0..V].* = c0;
                d1[j..][0..V].* = c1;
                d2[j..][0..V].* = c2;
                d3[j..][0..V].* = c3;
            }
            while (j < n) : (j += 1) {
                var s0: T = if (accumulate) d0[j] else 0;
                var s1: T = if (accumulate) d1[j] else 0;
                var s2: T = if (accumulate) d2[j] else 0;
                var s3: T = if (accumulate) d3[j] else 0;
                for (0..k_dim) |k| {
                    const bv = b.data[k * b_rstr + j];
                    s0 += a.get2(i + 0, k) * bv;
                    s1 += a.get2(i + 1, k) * bv;
                    s2 += a.get2(i + 2, k) * bv;
                    s3 += a.get2(i + 3, k) * bv;
                }
                d0[j] = s0;
                d1[j] = s1;
                d2[j] = s2;
                d3[j] = s3;
            }
        }
        while (i < row_end) : (i += 1) {
            const d_row = dest.data[i * d_rstr ..];
            var j: usize = 0;
            while (j + V <= n) : (j += V) {
                var c: Vec = if (accumulate) d_row[j..][0..V].* else @splat(0);
                for (0..k_dim) |k| {
                    const bv: Vec = b.data[k * b_rstr + j ..][0..V].*;
                    c = @mulAdd(Vec, @splat(a.get2(i, k)), bv, c);
                }
                d_row[j..][0..V].* = c;
            }
            while (j < n) : (j += 1) {
                var s: T = if (accumulate) d_row[j] else 0;
                for (0..k_dim) |k| s += a.get2(i, k) * b.data[k * b_rstr + j];
                d_row[j] = s;
            }
        }
        return;
    }

    if (dest.colStride() == 1 and a.colStride() == 1 and b.rowStride() == 1) {
        const a_rstr = a.rowStride();
        const b_cstr = b.colStride();
        for (row_start..row_end) |i| {
            const a_row = a.data[i * a_rstr ..];
            const d_row = dest.data[i * d_rstr ..];
            for (0..n) |j| {
                const b_col = b.data[j * b_cstr ..];
                var acc: Vec = @splat(0);
                var k: usize = 0;
                while (k + V <= k_dim) : (k += V) {
                    acc = @mulAdd(Vec, a_row[k..][0..V].*, b_col[k..][0..V].*, acc);
                }
                var total: T = @reduce(.Add, acc);
                while (k < k_dim) : (k += 1) total += a_row[k] * b_col[k];
                if (accumulate) d_row[j] += total else d_row[j] = total;
            }
        }
        return;
    }

    for (row_start..row_end) |i| {
        if (!accumulate) {
            for (0..n) |j| dest.at2(i, j).* = 0;
        }
        for (0..k_dim) |k| {
            const a_ik = a.get2(i, k);
            for (0..n) |j| dest.at2(i, j).* += a_ik * b.get2(k, j);
        }
    }
}

test "BLIS packed gemm matches reference on large non-multiple dimensions and transposes" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);

    // Non-multiples of MR=6, NR=16, KC=256 to exercise all edge tiles + multi-K accumulation
    const M = 79;
    const K = 277;
    const N = 67;

    var a = try Mat.alloc(allocator, &.{ M, K });
    defer a.deinit(allocator);
    var b = try Mat.alloc(allocator, &.{ K, N });
    defer b.deinit(allocator);
    var c = try Mat.zeros(allocator, &.{ M, N });
    defer c.deinit(allocator);
    var c_at = try Mat.zeros(allocator, &.{ M, N });
    defer c_at.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    for (a.data) |*v| v.* = rng.float(f32) - 0.5;
    for (b.data) |*v| v.* = rng.float(f32) - 0.5;

    var expected = try Mat.zeros(allocator, &.{ M, N });
    defer expected.deinit(allocator);
    gemmDirectRows(f32, false, expected, a, b, 0, M);

    var pool: SpinPool = .{};
    try pool.init(4);
    defer pool.deinit();

    // 1) Normal packed BLIS GEMM with SpinPool
    gemm(f32, c, a, b, &pool);
    for (c.data, expected.data) |got, exp| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-3);
    }

    // 2) gemmAccum doubles result
    gemmAccum(f32, c, a, b, &pool);
    for (c.data, expected.data) |got, exp| {
        try std.testing.expectApproxEqAbs(exp * 2.0, got, 2e-3);
    }

    // 3) Transposed A (`A^T * B`) through BLIS packer
    var a_t_buf = try Mat.alloc(allocator, &.{ K, M });
    defer a_t_buf.deinit(allocator);
    a_t_buf.copyFrom(a.transpose2d());
    gemm(f32, c_at, a_t_buf.transpose2d(), b, &pool);
    for (c_at.data, expected.data) |got, exp| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-3);
    }
}

fn naiveMatmul(comptime T: type, dest: Tensor(T), a: Tensor(T), b: Tensor(T)) void {
    for (0..dest.rows()) |i| {
        for (0..dest.cols()) |j| {
            var sum: T = 0;
            for (0..a.cols()) |k| sum += a.get2(i, k) * b.get2(k, j);
            dest.at2(i, j).* = sum;
        }
    }
}

test "gemm tiny/odd shapes match naive reference (f32 and f64)" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();

    const cases = [_][3]usize{
        .{ 1, 1, 1 },
        .{ 3, 5, 7 },
        .{ 9, 8, 17 },
        .{ 13, 3, 2 },
        .{ 17, 33, 19 },
    };

    inline for (.{ f32, f64 }) |T| {
        for (cases) |dims| {
            const M = dims[0];
            const K = dims[1];
            const N = dims[2];
            var a = try Tensor(T).randUniform(allocator, &.{ M, K }, rng, -1, 1);
            defer a.deinit(allocator);
            var b = try Tensor(T).randUniform(allocator, &.{ K, N }, rng, -1, 1);
            defer b.deinit(allocator);
            var c = try Tensor(T).zeros(allocator, &.{ M, N });
            defer c.deinit(allocator);
            var expected = try Tensor(T).zeros(allocator, &.{ M, N });
            defer expected.deinit(allocator);

            naiveMatmul(T, expected, a, b);
            gemm(T, c, a, b, null);
            for (c.data, expected.data) |got, exp| {
                try std.testing.expectApproxEqAbs(exp, got, if (T == f32) 1e-4 else 1e-10);
            }
        }
    }
}

test "gemm on large dimensions with SpinPool and transposed operands" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);
    const M = 61;
    const K = 290;
    const N = 37;

    var prng_a = std.Random.DefaultPrng.init(1);
    var prng_b = std.Random.DefaultPrng.init(2);
    var a = try Mat.randUniform(allocator, &.{ M, K }, prng_a.random(), -0.5, 0.5);
    defer a.deinit(allocator);
    var b = try Mat.randUniform(allocator, &.{ K, N }, prng_b.random(), -0.5, 0.5);
    defer b.deinit(allocator);
    var expected = try Mat.zeros(allocator, &.{ M, N });
    defer expected.deinit(allocator);
    naiveMatmul(f32, expected, a, b);

    var pool: SpinPool = .{};
    try pool.init(3);
    defer pool.deinit();

    var c = try Mat.zeros(allocator, &.{ M, N });
    defer c.deinit(allocator);
    gemm(f32, c, a, b, &pool);
    for (c.data, expected.data) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-2);

    // accumulate into an existing result
    gemmAccum(f32, c, a, b, &pool);
    for (c.data, expected.data) |got, exp| try std.testing.expectApproxEqAbs(exp * 2.0, got, 2e-2);

    // Transposed B operand
    var b_t = try Mat.alloc(allocator, &.{ N, K });
    defer b_t.deinit(allocator);
    b_t.copyFrom(b.transpose2d());
    var c_tb = try Mat.zeros(allocator, &.{ M, N });
    defer c_tb.deinit(allocator);
    gemm(f32, c_tb, a, b_t.transpose2d(), &pool);
    for (c_tb.data, expected.data) |got, exp| try std.testing.expectApproxEqAbs(exp, got, 1e-2);
}

test "batchedGemm 3D and 4D with batch broadcasting" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);
    var prng = std.Random.DefaultPrng.init(21);
    const rng = prng.random();

    // 3D: [B=3, M=4, K=5] @ [B=3, K=5, N=6]
    {
        const B, const M, const K, const N = .{ 3, 4, 5, 6 };
        var a = try Mat.randUniform(allocator, &.{ B, M, K }, rng, -1, 1);
        defer a.deinit(allocator);
        var b = try Mat.randUniform(allocator, &.{ B, K, N }, rng, -1, 1);
        defer b.deinit(allocator);
        var c = try Mat.zeros(allocator, &.{ B, M, N });
        defer c.deinit(allocator);
        batchedGemm(f32, false, c, a, b, null);

        for (0..B) |bi| {
            for (0..M) |i| {
                for (0..N) |j| {
                    var sum: f32 = 0;
                    for (0..K) |k| sum += a.get3(bi, i, k) * b.get3(bi, k, j);
                    try std.testing.expectApproxEqAbs(sum, c.get3(bi, i, j), 1e-4);
                }
            }
        }
    }

    // 4D with broadcast batch dim on A: [1, H=2, M=2, K=3] @ [B=2, H=2, K=3, N=2]
    {
        const B, const H, const M, const K, const N = .{ 2, 2, 2, 3, 2 };
        var a = try Mat.randUniform(allocator, &.{ 1, H, M, K }, rng, -1, 1);
        defer a.deinit(allocator);
        var b = try Mat.randUniform(allocator, &.{ B, H, K, N }, rng, -1, 1);
        defer b.deinit(allocator);
        var c = try Mat.zeros(allocator, &.{ B, H, M, N });
        defer c.deinit(allocator);
        batchedGemm(f32, false, c, a, b, null);

        for (0..B) |bi| {
            for (0..H) |hi| {
                for (0..M) |i| {
                    for (0..N) |j| {
                        var sum: f32 = 0;
                        for (0..K) |k| sum += a.get4(0, hi, i, k) * b.get4(bi, hi, k, j);
                        try std.testing.expectApproxEqAbs(sum, c.get4(bi, hi, i, j), 1e-4);
                    }
                }
            }
        }
    }
}

test "gemmDirectRows computes a row sub-range only" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);
    const M = 10;
    const K = 7;
    const N = 9;

    var prng_g = std.Random.DefaultPrng.init(8);
    var a = try Mat.randUniform(allocator, &.{ M, K }, prng_g.random(), -1, 1);
    defer a.deinit(allocator);
    var prng_h = std.Random.DefaultPrng.init(9);
    var b = try Mat.randUniform(allocator, &.{ K, N }, prng_h.random(), -1, 1);
    defer b.deinit(allocator);
    var c = try Mat.full(allocator, &.{ M, N }, 123.0);
    defer c.deinit(allocator);
    var expected = try Mat.zeros(allocator, &.{ M, N });
    defer expected.deinit(allocator);
    naiveMatmul(f32, expected, a, b);

    gemmDirectRows(f32, false, c, a, b, 3, 8);
    for (0..M) |i| {
        for (0..N) |j| {
            if (i >= 3 and i < 8) {
                try std.testing.expectApproxEqAbs(expected.get2(i, j), c.get2(i, j), 1e-4);
            } else {
                try std.testing.expectEqual(@as(f32, 123.0), c.get2(i, j));
            }
        }
    }
}

test "gemm into a non-contiguous (transposed) destination matches naive" {
    const allocator = std.testing.allocator;
    const Mat = Tensor(f32);
    const M = 6;
    const K = 5;
    const N = 7;

    var prng = std.Random.DefaultPrng.init(31);
    const rng = prng.random();
    var a = try Mat.randUniform(allocator, &.{ M, K }, rng, -1, 1);
    defer a.deinit(allocator);
    var b = try Mat.randUniform(allocator, &.{ K, N }, rng, -1, 1);
    defer b.deinit(allocator);

    // Destination is a transposed view: [M, N] with colStride != 1 -> direct path.
    var backing = try Mat.zeros(allocator, &.{ N, M });
    defer backing.deinit(allocator);
    const dest = backing.transpose2d();
    try std.testing.expect(dest.colStride() != 1);

    gemm(f32, dest, a, b, null);

    for (0..M) |i| {
        for (0..N) |j| {
            var expected: f32 = 0;
            for (0..K) |k| expected += a.get2(i, k) * b.get2(k, j);
            try std.testing.expectApproxEqAbs(expected, dest.get2(i, j), 1e-4);
        }
    }
}
