//! Shared Host ↔ GPU Push-Constant ABI (imported by both `src/gpu/vulkan.zig` and the
//! pure-Zig SPIR-V kernels in `src/gpu/kernels/`, guaranteeing zero ABI drift at compile time!).

pub const ElemwiseOp = enum(u32) {
    add = 0,
    sub = 1,
    mul = 2,
    scale = 3,
    relu = 4,
    gelu = 5,
    silu = 6,
    sigmoid = 7,
    tanh = 8,
};

pub const DlOp = enum(u32) {
    add_bias_relu = 0,
    add_bias = 1,
    relu_backward = 2,
    softmax_ce_grad = 3,
    sgd_update = 4,
    bias_sgd = 5,
    zero_buf = 6,
    bias_grad_accum = 7,
    gelu_fwd = 8,
    gelu_bwd = 9,
    relu_fwd = 10,
    sigmoid_fwd = 11,
    sigmoid_bwd = 12,
    tanh_fwd = 13,
    tanh_bwd = 14,
    mse_grad = 15,
    add_accum = 16,
    add_fwd = 17,
    relu_mask_inplace = 18,
};

pub const GemmEpilogue = enum(u32) {
    none = 0,
    bias = 1,
    bias_relu = 2,
};

pub const GemmPush = extern struct {
    M: u32,
    N: u32,
    K: u32,
    a_rstr: u32,
    a_cstr: u32,
    b_rstr: u32,
    b_cstr: u32,
    c_rstr: u32,
    accumulate: u32,
    a_off: u32 = 0,
    b_off: u32 = 0,
    c_off: u32 = 0,
    epilogue: u32 = 0,
};

pub const ElemPush = extern struct {
    count: u32,
    op: u32,
    alpha: f32,
};

pub const DlPush = extern struct {
    op: u32,
    rows: u32,
    cols: u32,
    b_off: u32,
    alpha: f32,
};

pub const OptimPush = extern struct {
    count: u32,
    op: u32, // 0 = SGD, 1 = AdamW
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    corr1: f32,
    corr2: f32,
};

pub const NnOp = enum(u32) {
    layer_norm_stats = 0, // buf0=x, buf1=x_hat, buf2=inv_std; p0=rows, p1=cols, f0=eps
    layer_norm_affine = 1, // buf0=x_hat, buf1=gamma, buf2=beta, buf3=out; p0=rows, p1=cols
    layer_norm_bwd_x = 2, // buf0=x, buf1=gamma, buf2=d_out, buf3=d_x; p0=rows, p1=cols, f0=eps
    layer_norm_bwd_gb = 3, // buf0=x_hat, buf1=d_out, buf2=d_gamma, buf3=d_beta; p0=rows, p1=cols
    rms_norm_fwd = 4, // buf0=x, buf1=gamma, buf2=out, buf3=inv_rms; p0=rows, p1=cols, f0=eps
    rms_norm_bwd_x = 5, // buf0=x, buf1=gamma, buf2=d_out, buf3=d_x; p0=rows, p1=cols, f0=eps
    rms_norm_bwd_g = 6, // buf0=x, buf1=inv_rms, buf2=d_out, buf3=d_gamma; p0=rows, p1=cols
    embedding_fwd = 7, // buf0=table, buf1=ids, buf2=out; p0=seq_len, p1=dim, p2=ids_off
    embedding_bwd = 8, // buf0=ids, buf1=d_out, buf2=d_table; p0=seq_len, p1=dim, p2=ids_off
    im2col_2d = 9, // buf0=x, buf1=cols; p0=N, p1=C_in, p2=H, p3=W, p4=kH, p5=kW, p6=stride, p7=pad, p8=x_off
    col2im_2d = 10, // buf0=dcols, buf1=dx; p0=N, p1=C_in, p2=H, p3=W, p4=kH, p5=kW, p6=stride, p7=pad
    nchw_from_gemm_bias = 11, // buf0=gemm_out, buf1=bias, buf2=out_nchw; p0=N, p1=C_out, p2=spatial
    nchw_grad_to_gemm = 12, // buf0=dout_nchw, buf1=dout_2d; p0=N, p1=C_out, p2=spatial
    max_pool2d_fwd = 13, // buf0=x, buf1=out, buf2=argmax; p0=NC, p1=H, p2=W, p3=k, p4=stride
    max_pool2d_bwd = 14, // buf0=d_out, buf1=argmax, buf2=d_x; p0=NC, p1=H, p2=W, p3=k, p4=stride
};

pub const NnPush = extern struct {
    op: u32,
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
    p3: u32 = 0,
    p4: u32 = 0,
    p5: u32 = 0,
    p6: u32 = 0,
    p7: u32 = 0,
    p8: u32 = 0,
    f0: f32 = 0.0,
};
