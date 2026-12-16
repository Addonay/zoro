# zoro Classical ML Plan (`zoro.ml`)

Goal: A scikit-learn-inspired, Zig-native classical ML suite that outperforms Python/NumPy/Cython pipelines through zero-copy views, explicit allocators, SIMD kernels, and lock-free multithreading.

## Core API Conventions
Every estimator follows a consistent, explicit-memory Zig contract:
- `init(options)` -> configures hyperparameters without allocating.
- `fit(allocator, X, y)` -> allocates learned model state and fits parameters.
- `predict(allocator, X)` / `predictInto(X, out)` -> zero-allocation inference via `predictInto`, or allocating convenience `predict`.
- `deinit(allocator)` -> releases all learned parameters deterministically.

## Phase 1 — Core Primitives & Preprocessing (Implemented)
- [x] **Metrics** (`src/ml/metrics.zig`):
  - Regression: `mse`, `rmse`, `mae`, `r2Score`
  - Classification: `accuracy`, `confusionMatrix` (next), `logLoss`
- [x] **Preprocessing** (`src/ml/preprocessing.zig`):
  - `StandardScaler` (`fit`, `transform`, `fitTransform`, `inverseTransform`)
  - `MinMaxScaler` (`fit`, `transform`, `inverseTransform`)
  - `trainTestSplit` (deterministic PRNG index shuffle)

## Phase 2 — Parametric & Unsupervised Models (Implemented)
- [x] **Linear Models** (`src/ml/linear.zig`):
  - `LinearRegression`: Closed-form Ridge/OLS via Cholesky factorization of `(X^T X + alpha*I) w = X^T y`, plus iterative GD fallback for wide matrices.
  - `LogisticRegression`: Binary & multiclass (softmax) cross-entropy with L2 regularization and mini-batch SGD.
- [x] **Clustering** (`src/ml/kmeans.zig`):
  - `KMeans`: k-means++ seeding, SIMD L2 distance assignment, empty-cluster re-seeding, inertia tracking.
- [x] **Trees** (`src/ml/tree.zig`):
  - `DecisionTreeClassifier` (CART with Gini impurity, configurable `max_depth`, `min_samples_split`).
  - `DecisionTreeRegressor` (CART with MSE variance reduction).

## Phase 3 — Ensembles & Dimensionality Reduction (Implemented)
- [x] **RandomForestClassifier** (`src/ml/ensemble.zig`): parallel tree building across `SpinPool`, bootstrap sampling, `sqrt(d)` feature subsampling.
- [x] **GBDTRegressor & GBDTClassifier** (`src/ml/ensemble.zig`): LightGBM-style quantile histogram-binned splits (`u8` column-major bins), 2nd-order Newton leaf weights, L2/gamma regularization, multiclass softmax boosting.
- [x] **PCA** (`src/ml/decomp.zig`): covariance BLIS GEMM + deflated power iteration with Gram-Schmidt re-orthogonalization & explained variance ratio.
- [x] **KNNClassifier & KNNRegressor** (`src/ml/neighbors.zig`): SIMD L2 distance, uniform/inverse-distance weighting, parallel batch queries via `SpinPool`.
- [x] **LinearSVC** (`src/ml/svm.zig`): Pegasos L2-regularized hinge-loss SGD with One-vs-Rest multiclass support.
- [x] **Metrics** (`src/ml/metrics.zig`): added `confusionMatrix` and `macroF1`.

## Phase 4 — Model Selection, Pipelines & Scale (Next)
- [ ] Histogram subtraction trick + multi-threaded feature-parallel GBDT splitting for 1M+ row tables.
- [ ] K-Fold & Stratified K-Fold cross-validation.
- [ ] Comptime-typed `Pipeline` chaining transformers + final estimator.
- [ ] CSV / Parquet lightweight loaders for tabular datasets.
- [ ] Head-to-head benchmark suite vs `scikit-learn` and `LightGBM`.
