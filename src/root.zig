//! zoro: A 100% pure-Zig native Machine Learning (`zoro.ml`), Deep Learning (`zoro.nn`),
//! and Vulkan SPIR-V GPU Compute (`zoro.gpu`) library with zero external dependencies.

pub const context = @import("context.zig");
pub const Context = context.Context;
pub const DevicePreference = context.DevicePreference;
pub const ActiveDevice = context.ActiveDevice;

pub const core = struct {
    pub const pool = @import("core/pool.zig");
    pub const tensor = @import("core/tensor.zig");
    pub const gemm = @import("core/gemm.zig");
    pub const winograd = @import("core/winograd.zig");
    pub const ops = @import("core/ops.zig");
    pub const quant = @import("core/quant.zig");

    pub const SpinPool = pool.SpinPool;
    pub const Tensor = tensor.Tensor;
    pub const Mat = tensor.Tensor(f32);
    pub const QuantizedQ8 = quant.QuantizedQ8;
    pub const QuantizedQ4 = quant.QuantizedQ4;
    pub const concat = tensor.concat;
    pub const stack = tensor.stack;
};

pub const ml = struct {
    pub const metrics = @import("ml/metrics.zig");
    pub const preprocessing = @import("ml/preprocessing.zig");
    pub const linear = @import("ml/linear.zig");
    pub const bayes = @import("ml/bayes.zig");
    pub const kmeans = @import("ml/kmeans.zig");
    pub const dbscan = @import("ml/dbscan.zig");
    pub const tree = @import("ml/tree.zig");
    pub const ensemble = @import("ml/ensemble.zig");
    pub const neighbors = @import("ml/neighbors.zig");
    pub const decomp = @import("ml/decomp.zig");
    pub const svm = @import("ml/svm.zig");
    pub const cv = @import("ml/cv.zig");
    pub const csv = @import("ml/csv.zig");
    pub const pipeline = @import("ml/pipeline.zig");
    pub const serialize = @import("ml/serialize.zig");

    pub const StandardScaler = preprocessing.StandardScaler;
    pub const MinMaxScaler = preprocessing.MinMaxScaler;
    pub const OneHotEncoder = preprocessing.OneHotEncoder;
    pub const PolynomialFeatures = preprocessing.PolynomialFeatures;
    pub const trainTestSplit = preprocessing.trainTestSplit;
    pub const LinearRegression = linear.LinearRegression;
    pub const LogisticRegression = linear.LogisticRegression;
    pub const Lasso = linear.Lasso;
    pub const GaussianNB = bayes.GaussianNB;
    pub const KMeans = kmeans.KMeans;
    pub const DBSCAN = dbscan.DBSCAN;
    pub const DecisionTreeClassifier = tree.DecisionTreeClassifier;
    pub const DecisionTreeRegressor = tree.DecisionTreeRegressor;
    pub const GBDTRegressor = ensemble.GBDTRegressor;
    pub const GBDTClassifier = ensemble.GBDTClassifier;
    pub const RandomForestClassifier = ensemble.RandomForestClassifier;
    pub const KNNClassifier = neighbors.KNNClassifier;
    pub const KNNRegressor = neighbors.KNNRegressor;
    pub const PCA = decomp.PCA;
    pub const LinearSVC = svm.LinearSVC;
    pub const RbfSVC = svm.RbfSVC;
    pub const KFold = cv.KFold;
    pub const StratifiedKFold = cv.StratifiedKFold;
    pub const GridSearchCV = cv.GridSearchCV;
    pub const Pipeline = pipeline.Pipeline;
    pub const saveModel = serialize.saveModel;
    pub const loadModel = serialize.loadModel;
    pub const encodeModel = serialize.encodeModel;
    pub const decodeModel = serialize.decodeModel;
};

pub const nn = struct {
    pub const autograd = @import("dl/autograd.zig");
    pub const module = @import("dl/module.zig");
    pub const layers = @import("dl/nn.zig");

    pub const Tape = autograd.Tape;
    pub const Graph = autograd.Graph;
    pub const Var = autograd.Var;
    pub const Param = autograd.Param;
    pub const NodeId = autograd.NodeId;
    pub const BagMode = autograd.BagMode;
    pub const GemmHook = autograd.GemmHook;

    pub const InitKind = layers.InitKind;
    pub const Linear = layers.Linear;
    pub const Conv1d = layers.Conv1d;
    pub const Conv2d = layers.Conv2d;
    pub const ConvTranspose2d = layers.ConvTranspose2d;
    pub const BatchNorm2d = layers.BatchNorm2d;
    pub const LayerNorm = layers.LayerNorm;
    pub const RMSNorm = layers.RMSNorm;
    pub const Embedding = layers.Embedding;
    pub const EmbeddingBag = layers.EmbeddingBag;
    pub const PositionalEncoding = layers.PositionalEncoding;
    pub const Dropout = layers.Dropout;
    pub const MultiHeadAttention = layers.MultiHeadAttention;
    pub const CrossAttention = layers.CrossAttention;
    pub const TransformerBlock = layers.TransformerBlock;
    pub const GRUCell = layers.GRUCell;
    pub const LSTMCell = layers.LSTMCell;
    pub const LSTM = layers.LSTM;
    pub const Activation = layers.Activation;
    pub const Sequential = layers.Sequential;

    pub const collectParams = module.collectParams;
    pub const paramCount = module.paramCount;
    pub const deinitModel = module.deinitModel;
    pub const setTraining = module.setTraining;
    pub const train = module.train;
    pub const eval = module.eval;
};

pub const optim = struct {
    const impl = @import("dl/optim.zig");
    pub const SGD = impl.SGD;
    pub const AdamW = impl.AdamW;
    pub const clipGradNorm = impl.clipGradNorm;
    pub const CosineAnnealingLR = impl.CosineAnnealingLR;
    pub const StepLR = impl.StepLR;
    pub const saveState = impl.saveState;
    pub const loadState = impl.loadState;
    pub const encodeState = impl.encodeState;
    pub const decodeState = impl.decodeState;
};

pub const data = struct {
    const impl = @import("dl/data.zig");
    pub const DataLoader = impl.DataLoader;
};

pub const io = struct {
    const bin = @import("dl/io.zig");
    const mod = @import("dl/module.zig");
    pub const safetensors = @import("dl/safetensors.zig");
    pub const saveSafetensors = mod.saveSafetensors;
    pub const loadSafetensors = mod.loadSafetensors;
    pub const saveModel = bin.saveModel;
    pub const loadModel = bin.loadModel;
    pub const saveParams = bin.saveParams;
    pub const loadParams = bin.loadParams;
};

pub const gpu = struct {
    pub const vulkan = @import("gpu/vulkan.zig");
    pub const graph = @import("gpu/graph.zig");

    pub const Backend = vulkan.VulkanBackend;
    pub const Buffer = vulkan.GpuBuffer;
    pub const Slice = vulkan.GpuSlice;
    pub const Arena = vulkan.GpuArena;
    pub const ElemwiseOp = vulkan.ElemwiseOp;
    pub const DlOp = vulkan.DlOp;
    pub const NnOp = vulkan.NnOp;
    pub const GemmEpilogue = vulkan.GemmEpilogue;
    pub const MemUsage = vulkan.MemUsage;

    pub const Graph = graph.GpuGraph;
    pub const Var = graph.GpuVar;
    pub const Param = graph.GpuParam;
    pub const Linear = graph.GpuLinear;
    pub const LayerNorm = graph.GpuLayerNorm;
    pub const RMSNorm = graph.GpuRMSNorm;
    pub const Embedding = graph.GpuEmbedding;
    pub const Conv2d = graph.GpuConv2d;
    pub const SGD = graph.GpuSGD;
    pub const AdamW = graph.GpuAdamW;
    pub const collectParams = graph.collectParams;
};

// Convenience top-level aliases
pub const Tensor = core.Tensor;
pub const Mat = core.Mat;
pub const SpinPool = core.SpinPool;

test {
    const testing = @import("std").testing;
    testing.refAllDecls(@This());
    testing.refAllDecls(context);
    testing.refAllDecls(core);
    testing.refAllDecls(core.pool);
    testing.refAllDecls(core.tensor);
    testing.refAllDecls(core.gemm);
    testing.refAllDecls(core.winograd);
    testing.refAllDecls(core.ops);
    testing.refAllDecls(core.quant);
    testing.refAllDecls(ml);
    testing.refAllDecls(ml.metrics);
    testing.refAllDecls(ml.preprocessing);
    testing.refAllDecls(ml.linear);
    testing.refAllDecls(ml.bayes);
    testing.refAllDecls(ml.kmeans);
    testing.refAllDecls(ml.dbscan);
    testing.refAllDecls(ml.tree);
    testing.refAllDecls(ml.ensemble);
    testing.refAllDecls(ml.neighbors);
    testing.refAllDecls(ml.decomp);
    testing.refAllDecls(ml.svm);
    testing.refAllDecls(ml.cv);
    testing.refAllDecls(ml.csv);
    testing.refAllDecls(ml.pipeline);
    testing.refAllDecls(ml.serialize);
    testing.refAllDecls(nn);
    testing.refAllDecls(nn.autograd);
    testing.refAllDecls(nn.module);
    testing.refAllDecls(nn.layers);
    testing.refAllDecls(@import("dl/optim.zig"));
    testing.refAllDecls(@import("dl/data.zig"));
    testing.refAllDecls(@import("dl/io.zig"));
    testing.refAllDecls(io.safetensors);
    testing.refAllDecls(gpu);
    testing.refAllDecls(gpu.vulkan);
    testing.refAllDecls(gpu.graph);
}
