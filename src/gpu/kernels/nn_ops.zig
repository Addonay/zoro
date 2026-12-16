//! Pure-Zig Vulkan SPIR-V Compute Kernel: LayerNorm, RMSNorm, Embedding, Conv2d (im2col/col2im), and MaxPool2d.
//! Compiled directly by Zig's native SPIR-V backend (`spirv32-vulkan`, zero GLSL / zero glslc).

const std = @import("std");
const spv = std.spirv;
const abi = @import("abi.zig");

const FloatBuf = extern struct {
    data: @SpirvType(.{ .runtime_array = f32 }),
};

const buf0 = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "B0",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 0 } },
});
const buf1 = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "B1",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 1 } },
});
const buf2 = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "B2",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 2 } },
});
const buf3 = @extern(*addrspace(.storage_buffer) FloatBuf, .{
    .name = "B3",
    .decoration = .{ .descriptor = .{ .set = 0, .binding = 3 } },
});
const pc = @extern(*addrspace(.push_constant) const abi.NnPush, .{
    .name = "pc",
});

export fn main() callconv(.{ .spirv_kernel = .{ .x = 256, .y = 1, .z = 1 } }) void {
    const tid = spv.global_invocation_id[0];
    switch (pc.op) {
        // 0: layer_norm_stats (one thread per row: writes x_hat into buf1, inv_std into buf2)
        0 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= rows) return;
            const base = tid * cols;
            const df: f32 = @floatFromInt(cols);

            var sum: f32 = 0.0;
            var j: u32 = 0;
            while (j < cols) : (j += 1) sum += buf0.data[base + j];
            const mean = sum / df;

            var vs: f32 = 0.0;
            j = 0;
            while (j < cols) : (j += 1) {
                const diff = buf0.data[base + j] - mean;
                vs += diff * diff;
            }
            const istd = 1.0 / @sqrt(vs / df + pc.f0);
            buf2.data[tid] = istd;

            j = 0;
            while (j < cols) : (j += 1) {
                buf1.data[base + j] = (buf0.data[base + j] - mean) * istd;
            }
        },
        // 1: layer_norm_affine (buf3[t] = buf0[t] * buf1[t % cols] + buf2[t % cols])
        1 => {
            const total = pc.p0 * pc.p1;
            if (tid >= total) return;
            const col = tid % pc.p1;
            buf3.data[tid] = buf0.data[tid] * buf1.data[col] + buf2.data[col];
        },
        // 2: layer_norm_bwd_x (buf0=x, buf1=gamma, buf2=d_out, buf3=d_x; one thread per row)
        2 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= rows) return;
            const base = tid * cols;
            const df: f32 = @floatFromInt(cols);

            var sum: f32 = 0.0;
            var j: u32 = 0;
            while (j < cols) : (j += 1) sum += buf0.data[base + j];
            const mean = sum / df;

            var vs: f32 = 0.0;
            j = 0;
            while (j < cols) : (j += 1) {
                const diff = buf0.data[base + j] - mean;
                vs += diff * diff;
            }
            const istd = 1.0 / @sqrt(vs / df + pc.f0);

            var s1: f32 = 0.0;
            var s2: f32 = 0.0;
            j = 0;
            while (j < cols) : (j += 1) {
                const xh = (buf0.data[base + j] - mean) * istd;
                const dyg = buf2.data[base + j] * buf1.data[j];
                s1 += dyg;
                s2 += dyg * xh;
            }
            const scale = istd / df;
            j = 0;
            while (j < cols) : (j += 1) {
                const xh = (buf0.data[base + j] - mean) * istd;
                const dyg = buf2.data[base + j] * buf1.data[j];
                buf3.data[base + j] += scale * (df * dyg - s1 - xh * s2);
            }
        },
        // 3: layer_norm_bwd_gb (buf0=x_hat, buf1=d_out, buf2=d_gamma, buf3=d_beta; one thread per col)
        3 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= cols) return;
            var dg: f32 = 0.0;
            var db: f32 = 0.0;
            var r: u32 = 0;
            while (r < rows) : (r += 1) {
                const idx = r * cols + tid;
                const dy = buf1.data[idx];
                dg += dy * buf0.data[idx];
                db += dy;
            }
            buf2.data[tid] += dg;
            buf3.data[tid] += db;
        },
        // 4: rms_norm_fwd (buf0=x, buf1=gamma, buf2=out, buf3=inv_rms; one thread per row)
        4 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= rows) return;
            const base = tid * cols;
            const df: f32 = @floatFromInt(cols);

            var ss: f32 = 0.0;
            var j: u32 = 0;
            while (j < cols) : (j += 1) {
                const v = buf0.data[base + j];
                ss += v * v;
            }
            const irms = 1.0 / @sqrt(ss / df + pc.f0);
            buf3.data[tid] = irms;
            j = 0;
            while (j < cols) : (j += 1) {
                buf2.data[base + j] = buf0.data[base + j] * irms * buf1.data[j];
            }
        },
        // 5: rms_norm_bwd_x (buf0=x, buf1=gamma, buf2=d_out, buf3=d_x; one thread per row)
        5 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= rows) return;
            const base = tid * cols;
            const df: f32 = @floatFromInt(cols);

            var ss: f32 = 0.0;
            var j: u32 = 0;
            while (j < cols) : (j += 1) {
                const v = buf0.data[base + j];
                ss += v * v;
            }
            const irms = 1.0 / @sqrt(ss / df + pc.f0);

            var dv: f32 = 0.0;
            j = 0;
            while (j < cols) : (j += 1) {
                dv += buf2.data[base + j] * buf1.data[j] * buf0.data[base + j];
            }
            const coeff = (irms * irms * irms) * dv / df;
            j = 0;
            while (j < cols) : (j += 1) {
                buf3.data[base + j] += buf2.data[base + j] * buf1.data[j] * irms - buf0.data[base + j] * coeff;
            }
        },
        // 6: rms_norm_bwd_g (buf0=x, buf1=inv_rms, buf2=d_out, buf3=d_gamma; one thread per col)
        6 => {
            const rows = pc.p0;
            const cols = pc.p1;
            if (tid >= cols) return;
            var dg: f32 = 0.0;
            var r: u32 = 0;
            while (r < rows) : (r += 1) {
                const idx = r * cols + tid;
                dg += buf2.data[idx] * buf0.data[idx] * buf1.data[r];
            }
            buf3.data[tid] += dg;
        },
        // 7: embedding_fwd (buf0=table, buf1=ids_u32, buf2=out; p0=seq_len, p1=dim, p2=ids_off)
        7 => {
            const seq_len = pc.p0;
            const dim = pc.p1;
            if (tid >= seq_len * dim) return;
            const row = tid / dim;
            const col = tid % dim;
            const tok: u32 = @bitCast(buf1.data[pc.p2 + row]);
            buf2.data[tid] = buf0.data[tok * dim + col];
        },
        // 8: embedding_bwd (buf0=ids_u32, buf1=d_out, buf2=d_table; one thread per col — zero races!)
        8 => {
            const seq_len = pc.p0;
            const dim = pc.p1;
            if (tid >= dim) return;
            var r: u32 = 0;
            while (r < seq_len) : (r += 1) {
                const tok: u32 = @bitCast(buf0.data[pc.p2 + r]);
                buf2.data[tok * dim + tid] += buf1.data[r * dim + tid];
            }
        },
        // 9: im2col_2d (buf0=x, buf1=cols; p0=N, p1=C_in, p2=H, p3=W, p4=kH, p5=kW, p6=stride, p7=pad, p8=x_off)
        9 => {
            const n = pc.p0;
            const c_in = pc.p1;
            const h = pc.p2;
            const w = pc.p3;
            const kh = pc.p4;
            const kw = pc.p5;
            const stride = pc.p6;
            const pad = pc.p7;
            const out_h = (h + 2 * pad - kh) / stride + 1;
            const out_w = (w + 2 * pad - kw) / stride + 1;
            const spatial = out_h * out_w;
            const col_k = c_in * kh * kw;
            const total = n * spatial * col_k;
            if (tid >= total) return;

            const row_idx = tid / col_k;
            const col_idx = tid % col_k;
            const ni = row_idx / spatial;
            const sp = row_idx % spatial;
            const oh = sp / out_w;
            const ow = sp % out_w;

            const ci = col_idx / (kh * kw);
            const rem = col_idx % (kh * kw);
            const fh = rem / kw;
            const fw = rem % kw;

            const ih_s: i32 = @as(i32, @intCast(oh * stride + fh)) - @as(i32, @intCast(pad));
            const iw_s: i32 = @as(i32, @intCast(ow * stride + fw)) - @as(i32, @intCast(pad));
            if (ih_s >= 0 and ih_s < @as(i32, @intCast(h)) and iw_s >= 0 and iw_s < @as(i32, @intCast(w))) {
                const x_idx = pc.p8 + (((ni * c_in + ci) * h + @as(u32, @intCast(ih_s))) * w + @as(u32, @intCast(iw_s)));
                buf1.data[tid] = buf0.data[x_idx];
            } else {
                buf1.data[tid] = 0.0;
            }
        },
        // 10: col2im_2d (gather-style per input pixel — zero races! buf0=dcols, buf1=dx)
        10 => {
            const n = pc.p0;
            const c_in = pc.p1;
            const h = pc.p2;
            const w = pc.p3;
            const kh = pc.p4;
            const kw = pc.p5;
            const stride = pc.p6;
            const pad = pc.p7;
            const total = n * c_in * h * w;
            if (tid >= total) return;

            const out_h = (h + 2 * pad - kh) / stride + 1;
            const out_w = (w + 2 * pad - kw) / stride + 1;
            const spatial = out_h * out_w;
            const col_k = c_in * kh * kw;

            const iw = tid % w;
            const t1 = tid / w;
            const ih = t1 % h;
            const t2 = t1 / h;
            const ci = t2 % c_in;
            const ni = t2 / c_in;

            var acc: f32 = 0.0;
            var fh: u32 = 0;
            while (fh < kh) : (fh += 1) {
                const h_num: i32 = @as(i32, @intCast(ih + pad)) - @as(i32, @intCast(fh));
                if (h_num < 0) continue;
                const h_u: u32 = @intCast(h_num);
                if (h_u % stride != 0) continue;
                const oh = h_u / stride;
                if (oh >= out_h) continue;

                var fw: u32 = 0;
                while (fw < kw) : (fw += 1) {
                    const w_num: i32 = @as(i32, @intCast(iw + pad)) - @as(i32, @intCast(fw));
                    if (w_num < 0) continue;
                    const w_u: u32 = @intCast(w_num);
                    if (w_u % stride != 0) continue;
                    const ow = w_u / stride;
                    if (ow >= out_w) continue;

                    const row_idx = ni * spatial + oh * out_w + ow;
                    const col_idx = (ci * kh + fh) * kw + fw;
                    acc += buf0.data[row_idx * col_k + col_idx];
                }
            }
            buf1.data[tid] += acc;
        },
        // 11: nchw_from_gemm_bias (buf0=gemm_out[N*spatial, C_out], buf1=bias[C_out], buf2=out[N, C_out, spatial])
        11 => {
            const n = pc.p0;
            const c_out = pc.p1;
            const spatial = pc.p2;
            if (tid >= n * c_out * spatial) return;
            const sp = tid % spatial;
            const t1 = tid / spatial;
            const co = t1 % c_out;
            const ni = t1 / c_out;
            buf2.data[tid] = buf0.data[(ni * spatial + sp) * c_out + co] + buf1.data[co];
        },
        // 12: nchw_grad_to_gemm (buf0=dout_nchw[N, C_out, spatial], buf1=dout_2d[N*spatial, C_out])
        12 => {
            const n = pc.p0;
            const c_out = pc.p1;
            const spatial = pc.p2;
            if (tid >= n * c_out * spatial) return;
            const co = tid % c_out;
            const row_idx = tid / c_out;
            const sp = row_idx % spatial;
            const ni = row_idx / spatial;
            buf1.data[tid] = buf0.data[(ni * c_out + co) * spatial + sp];
        },
        // 13: max_pool2d_fwd (buf0=x, buf1=out, buf2=argmax_u32; p0=N*C, p1=H, p2=W, p3=k, p4=stride)
        13 => {
            const nc = pc.p0;
            const h = pc.p1;
            const w = pc.p2;
            const k = pc.p3;
            const stride = pc.p4;
            const out_h = (h - k) / stride + 1;
            const out_w = (w - k) / stride + 1;
            if (tid >= nc * out_h * out_w) return;

            const ow = tid % out_w;
            const t1 = tid / out_w;
            const oh = t1 % out_h;
            const nci = t1 / out_h;

            var best_v: f32 = -3.4028234e38;
            var best_idx: u32 = 0;
            var kh: u32 = 0;
            while (kh < k) : (kh += 1) {
                var kw: u32 = 0;
                while (kw < k) : (kw += 1) {
                    const flat_in = (nci * h + (oh * stride + kh)) * w + (ow * stride + kw);
                    const v = buf0.data[flat_in];
                    if (v > best_v) {
                        best_v = v;
                        best_idx = flat_in;
                    }
                }
            }
            buf1.data[tid] = best_v;
            buf2.data[tid] = @bitCast(best_idx);
        },
        // 14: max_pool2d_bwd (gather-style per input pixel — zero races! buf0=d_out, buf1=argmax_u32, buf2=d_x)
        14 => {
            const nc = pc.p0;
            const h = pc.p1;
            const w = pc.p2;
            const k = pc.p3;
            const stride = pc.p4;
            if (tid >= nc * h * w) return;

            const out_h = (h - k) / stride + 1;
            const out_w = (w - k) / stride + 1;
            const iw = tid % w;
            const t1 = tid / w;
            const ih = t1 % h;
            const nci = t1 / h;

            const oh_start: u32 = if (ih >= k) (ih - k) / stride + 1 else 0;
            const ow_start: u32 = if (iw >= k) (iw - k) / stride + 1 else 0;
            const oh_end: u32 = @min(out_h, ih / stride + 1);
            const ow_end: u32 = @min(out_w, iw / stride + 1);

            var acc: f32 = 0.0;
            var oh = oh_start;
            while (oh < oh_end) : (oh += 1) {
                var ow = ow_start;
                while (ow < ow_end) : (ow += 1) {
                    const out_idx = (nci * out_h + oh) * out_w + ow;
                    const arg: u32 = @bitCast(buf1.data[out_idx]);
                    if (arg == tid) acc += buf0.data[out_idx];
                }
            }
            buf2.data[tid] += acc;
        },
        else => {},
    }
}
