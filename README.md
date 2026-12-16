# zoro

A fast, 100% pure-Zig native Machine Learning (`zoro.ml`), Deep Learning (`zoro.nn`), and Vulkan SPIR-V GPU Compute (`zoro.gpu`) library with zero external runtime or build dependencies.

## Highlights
- **100% pure Zig — even the GPU kernels**: Vulkan compute shaders are written in pure Zig (`src/gpu/kernels/*.zig`), compiled directly to SPIR-V by the Zig compiler via `build.zig`, and embedded into the binary. No GLSL, no `glslc`, no CUDA, no C headers.
- **Unified `zoro.Context`**: One runtime handle owns your allocator, deterministic PRNG, lock-free `SpinPool`, and optional Vulkan GPU backend (`.cpu`, `.gpu`, `.auto`). Every `.deinit()` across the library takes zero arguments.
- **Immaculate, consistent APIs**:
  - **`zoro.ml`**: Uniform `init(ctx, opts)` / `fit(x, y)` / `predict(x)` / `score(x, y)` / `deinit()` across all estimators (`LinearRegression`, `LogisticRegression`, `LinearSVC`, `RbfSVC`, `KNN*`, `DecisionTree*`, `RandomForestClassifier`, `GBDT*` with NaN routing & LightGBM histogram subtraction, `KMeans`, `PCA`, `KFold`, `Pipeline`, `csv`).
  - **`zoro.nn` + `zoro.optim`**: Plain Zig struct models with comptime reflection (`nn.deinitModel(&model)`, `nn.paramCount(&model)`, `nn.train(&model)` / `nn.eval(&model)`, `optim.AdamW.forModel(ctx, &model, .{})`, `io.saveSafetensors(io, ctx, path, &model)`).
  - **`zoro.gpu`**: Identical fluent `Var` + comptime `forModel` DX on Vulkan GPU (`g.begin()` -> forward/backward/step -> `g.flush()`).

## Quick Example

### Classical ML (`zoro.ml`)
```zig
const ctx = try zoro.Context.create(allocator, .{ .seed = 42 });
defer ctx.destroy();

var pipe = zoro.ml.Pipeline(zoro.ml.LogisticRegression).init(ctx, .{
    .estimator = .{ .lr = 0.2, .epochs = 100 },
});
defer pipe.deinit();
try pipe.fit(x_train, y_train);
const acc = try pipe.score(x_test, y_test);
```

### Deep Learning (`zoro.nn` + `zoro.optim`)
```zig
const MLP = struct {
    fc1: zoro.nn.Linear,
    fc2: zoro.nn.Linear,

    pub fn forward(self: *@This(), x: zoro.nn.Var) zoro.nn.Var {
        return x.layer(&self.fc1).relu().layer(&self.fc2);
    }
};

var model = MLP{
    .fc1 = try zoro.nn.Linear.init(ctx, 784, 128, .{}),
    .fc2 = try zoro.nn.Linear.init(ctx, 128, 10, .{ .init = .xavier_uniform }),
};
defer zoro.nn.deinitModel(&model);

var opt = try zoro.optim.AdamW.forModel(ctx, &model, .{ .lr = 1e-3 });
defer opt.deinit();

var tape = zoro.nn.Tape.init(ctx);
defer tape.deinit();

tape.reset();
opt.zeroGrad();
const loss = model.forward(tape.input(batch_x)).crossEntropy(batch_y);
try tape.backward(loss);
opt.step();
```

### Resident Vulkan GPU (`zoro.gpu`)
```zig
const ctx = try zoro.Context.create(allocator, .{ .device = .gpu, .seed = 42 });
defer ctx.destroy();

var arena = try zoro.gpu.Arena.init(ctx, 8 * 1024 * 1024, .compute);
defer arena.deinit();

var model = GpuMLP{
    .fc1 = try zoro.gpu.Linear.init(ctx, &arena, 784, 128, .{}),
    .fc2 = try zoro.gpu.Linear.init(ctx, &arena, 128, 10, .{ .init = .xavier_uniform }),
};
var opt = try zoro.gpu.SGD.forModel(ctx, &arena, &model, .{ .lr = 0.1 });
defer opt.deinit();

var g = try zoro.gpu.Graph.init(ctx, .{});
defer g.deinit();

try g.begin();
g.reset();
opt.zeroGrad(&g);
const loss = model.forward(g.input(x_gpu, offset, 64, 784)).crossEntropy(y_gpu, lbl_off);
try g.backward(loss);
opt.step(&g);
try g.flush();
```

## Layout
```text
zoro/
├── build.zig                 # Compiles pure-Zig SPIR-V kernels + library & examples
├── src/
│   ├── root.zig              # Public namespaces: Context, core, ml, nn, optim, data, io, gpu
│   ├── context.zig           # Unified Context (allocator, PRNG, SpinPool, VulkanBackend)
│   ├── core/
│   │   ├── pool.zig          # Lock-free SpinPool
│   │   ├── tensor.zig        # Rank 1..6 strided Tensor(T) with broadcasting & permute
│   │   ├── gemm.zig          # BLIS cache-packed 6x16 FMA GEMM + batched 3D/4D GEMM
│   │   ├── ops.zig           # Vectorized SIMD math & N-D broadcast ops
│   │   └── quant.zig         # Q8_0 quantized matmul & F16 conversion
│   ├── ml/
│   │   ├── metrics.zig       # MSE, RMSE, MAE, R2, accuracy, F1, precision/recall, log-loss
│   │   ├── preprocessing.zig # StandardScaler, MinMaxScaler, trainTestSplit
│   │   ├── linear.zig        # LinearRegression (Ridge/OLS), LogisticRegression
│   │   ├── svm.zig           # LinearSVC, RbfSVC
│   │   ├── neighbors.zig     # KNNClassifier, KNNRegressor
│   │   ├── tree.zig          # CART DecisionTreeClassifier & DecisionTreeRegressor
│   │   ├── ensemble.zig      # GBDTRegressor, GBDTClassifier (NaN + hist subtraction), RandomForest
│   │   ├── kmeans.zig        # KMeans++
│   │   ├── decomp.zig        # PCA
│   │   ├── cv.zig            # KFold cross-validation
│   │   ├── pipeline.zig      # Generic Pipeline(EstimatorT)
│   │   └── csv.zig           # Zero-dependency tabular CSV loader with NaN support
│   ├── dl/
│   │   ├── autograd.zig      # Arena-backed Tape + fluent Var autograd engine
│   │   ├── module.zig        # Comptime reflection (collectParams, deinitModel, train/eval, safetensors)
│   │   ├── nn.zig            # Linear, Conv2d, ConvTranspose2d, BatchNorm2d, LayerNorm, RMSNorm, Embedding, Dropout, MHA, TransformerBlock, GRUCell
│   │   ├── optim.zig         # SGD, AdamW, clipGradNorm, CosineAnnealingLR, StepLR
│   │   ├── data.zig          # Shuffling DataLoader
│   │   ├── io.zig            # Binary checkpoint save/load
│   │   └── safetensors.zig   # HuggingFace .safetensors encoder/decoder
│   └── gpu/
│       ├── vk_raw.zig        # Pure-Zig Vulkan 1.x ABI & dynamic loader (zero C headers)
│       ├── vulkan.zig        # VulkanBackend, GpuArena, batched command recording
│       ├── graph.zig         # Resident GPU autograd Graph, Var, Linear, SGD, AdamW
│       └── kernels/          # 100% pure-Zig SPIR-V compute kernels + shared host/GPU ABI
│           ├── abi.zig
│           ├── gemm.zig
│           ├── gemm_small.zig
│           ├── elemwise.zig
│           ├── dl_ops.zig
│           └── optim.zig
└── examples/
    ├── ml_demo.zig           # Classical ML showcase
    ├── dl_xor.zig            # Autograd MLP on XOR
    ├── dl_transformer.zig    # Batched causal TinyGPT Transformer
    ├── dl_mnist.zig          # MNIST trainer (CPU multi-threaded BLIS & --gpu Vulkan)
    └── gpu_demo.zig          # CPU BLIS vs Vulkan SPIR-V GEMM benchmark
```

## Build & Run
```bash
# Run full unit test suite (CPU + live Vulkan GPU kernels)
zig build test --summary all

# Run examples (add -Doptimize=ReleaseFast -Dcpu=native for peak SIMD/GPU speed)
zig build ml-demo
zig build dl-xor
zig build dl-transformer
zig build gpu-demo -Doptimize=ReleaseFast -Dcpu=native
zig build dl-mnist -Doptimize=ReleaseFast -Dcpu=native -- /path/to/mnist
zig build dl-mnist -Doptimize=ReleaseFast -Dcpu=native -- /path/to/mnist --gpu
```
