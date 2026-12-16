# zoro Deep Learning Plan (`zoro.dl`)

Goal: A PyTorch-ergonomic, JAX-fast, Zig-native deep learning engine with zero Python overhead, arena-backed reverse-mode autograd, and modular backends (CPU SIMD today, Vulkan/WebGPU/CUDA tomorrow).

## Core Architecture Principles
1. **Explicit Arena Autograd (`Graph`)**:
   - Model parameters (`Param`) live on the caller's long-lived allocator (weight + grad tensors).
   - Intermediate activations and tape nodes live in a per-step `std.heap.ArenaAllocator`.
   - At the end of each step, `graph.reset()` frees all intermediates in O(1) without fragmenting the heap.
2. **Fused Compute Kernels**:
   - Every heavy op dispatches to `zoro.core.gemm` (`4x16` AVX2/FMA register microkernel + `SpinPool`) and fused epilogues (`matmul + bias`, `log_softmax + cross_entropy`).
3. **Composable `nn` Modules & Optimizers**:
   - Modules register `Param` pointers cleanly so optimizers (`SGD`, `AdamW`) and checkpoint I/O (`save`/`load`) operate on any model automatically.

## Phase 1 — Tensor Core & Autograd Foundation (Implemented)
- [x] **N-D Strided `Tensor(T)`** (`src/core/tensor.zig`): inline shape/stride metadata (rank up to 4), zero-copy views (`transpose`, `reshape`, `sliceRows`), pretty bracket formatting.
- [x] **SIMD GEMM + Lock-Free `SpinPool`** (`src/core/gemm.zig`, `src/core/pool.zig`): `4x16` FMA microkernel, `A * B^T` dot kernel, sub-microsecond atomic spin barrier.
- [x] **Reverse-Mode Autograd Tape** (`src/dl/autograd.zig`):
  - Ops: `matmul`, `add`, `sub`, `mul`, `addBias`, `relu`, `sigmoid`, `tanh`, `mseLoss`, `crossEntropyLoss`.
  - Topological reverse pass with gradient accumulation into `Param.grad`.

## Phase 2 — Layers, Optimizers, Data & I/O (Implemented)
- [x] **Layers** (`src/dl/nn.zig`): `Linear` (He / Xavier init), `Param`, `ParamList`.
- [x] **Optimizers** (`src/dl/optim.zig`):
  - `SGD` (with momentum & weight decay)
  - `AdamW` (decoupled weight decay, bias-corrected first/second moments)
- [x] **Data & Checkpointing** (`src/dl/data.zig`, `src/dl/io.zig`):
  - `DataLoader` (zero-copy index shuffling + batch assembly)
  - Binary checkpoint format (`ZORO` magic header, versioned tensor serialization)

## Phase 3 — Modern Architectures & Performance (Implemented)
- [x] **BLIS Cache-Packed GEMM** (`src/core/gemm.zig`): L1/L2 panel packing (`MC=72, KC=256, NC=256`) + `6x16` FMA microkernel with thread-local aligned buffers and `SpinPool` parallelism (hits `224+ GFLOP/s` on 8-core CPU and beats JAX `lax.scan` on MNIST).
- [x] **Layers** (`src/dl/nn.zig`): `Linear`, `Conv2d` (im2col + BLIS GEMM), `LayerNorm`, `RMSNorm`, `Embedding`, `MultiHeadAttention` (causal & bidirectional).
- [x] **Activations & Losses** (`src/dl/autograd.zig`): `relu`, `leakyRelu`, `gelu`, `silu`, `sigmoid`, `tanh`, `softmax`, `dropout`, `maxPool2d`, `scaledDotProductAttention`, `mseLoss`, `huberLoss`, `bceWithLogitsLoss`, `crossEntropyLoss`.
- [x] **LR Schedulers & Clipping** (`src/dl/optim.zig`): `CosineAnnealingLR` (with linear warmup), `StepLR`, `clipGradNorm`.
- [x] **`.safetensors` Interop** (`src/dl/safetensors.zig`): zero-dependency HuggingFace `.safetensors` encoder & decoder.

## Phase 4 — GPU Backend & Quantization (In Progress)
- [x] **Vulkan GPU Compute Backend** (`src/gpu/vulkan.zig`, `shaders/gemm.comp`, `shaders/elemwise.comp`):
  - Dynamically loaded `libvulkan.so.1` (zero hard link dependency on CPU-only machines).
  - `64x64x16` shared-memory tiled + `4x4` register-blocked GLSL compute shader (`394 GFLOP/s` on AMD Radeon RADV Renoir iGPU, portable across AMD/NVIDIA/Intel/MoltenVK).
  - Resident `GpuBuffer` API + transparent `dl.Graph.setGpuHook(vk.asGemmHook())`.
- [ ] **Resident GPU Graph / Command Batching**: keep parameters and intermediate activations resident in `GpuBuffer` across the entire training step (eliminates per-op fence sync & host transfers).
- [ ] **Mixed precision & Quantization**: `f16` / `bf16` storage, `int8` / `int4` group-quantized matmul for fast LLM inference.
- [ ] **Benchmark Suite**: head-to-head CPU + GPU comparisons vs PyTorch, JAX, scikit-learn, and LightGBM.
