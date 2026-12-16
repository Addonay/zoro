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
