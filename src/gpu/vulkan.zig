//! Portable Vulkan 1.x GPU Compute Backend for `zoro`.
//! Incorporates production patterns from `zui/src/gpu/backends/vulkan`:
//! - Direct device function dispatch via `vkGetDeviceProcAddr` (no loader trampoline).
//! - Owned `VkPipelineCache` for fast compute pipeline creation.
//! - Resettable per-batch `DescriptorPool` (`vkResetDescriptorPool`) + command-buffer batching
//!   with `vkCmdPipelineBarrier` between dispatches (record thousands of GPU ops per submit!).
//! - Memory type preference: `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` for compute/upload
//!   (zero-copy on AMD APUs & ReBAR GPUs), `HOST_CACHED` preference for CPU readbacks.
//! - Sub-allocated `GpuArena` slab allocator (256-byte aligned `GpuSlice` views).

const std = @import("std");
const vk = @import("vk_raw.zig");
const abi = @import("kernels/abi.zig");
const Mat = @import("../core/tensor.zig").Tensor(f32);
const GemmHook = @import("../dl/autograd.zig").GemmHook;
const Context = @import("../context.zig").Context;

const gemm_spv_raw = @embedFile("gemm_spv");
const gemm_small_spv_raw = @embedFile("gemm_small_spv");
const gemm_med_spv_raw = @embedFile("gemm_med_spv");
const gemm_large_spv_raw = @embedFile("gemm_large_spv");
const gemm_f16_spv_raw = @embedFile("gemm_f16_spv");
const elemwise_spv_raw = @embedFile("elemwise_spv");
const dl_ops_spv_raw = @embedFile("dl_ops_spv");
const optim_spv_raw = @embedFile("optim_spv");
const nn_ops_spv_raw = @embedFile("nn_ops_spv");

const gemm_spv_bytes: [gemm_spv_raw.len]u8 align(4) = gemm_spv_raw.*;
const gemm_small_spv_bytes: [gemm_small_spv_raw.len]u8 align(4) = gemm_small_spv_raw.*;
const gemm_med_spv_bytes: [gemm_med_spv_raw.len]u8 align(4) = gemm_med_spv_raw.*;
const gemm_large_spv_bytes: [gemm_large_spv_raw.len]u8 align(4) = gemm_large_spv_raw.*;
const gemm_f16_spv_bytes: [gemm_f16_spv_raw.len]u8 align(4) = gemm_f16_spv_raw.*;
const elemwise_spv_bytes: [elemwise_spv_raw.len]u8 align(4) = elemwise_spv_raw.*;
const dl_ops_spv_bytes: [dl_ops_spv_raw.len]u8 align(4) = dl_ops_spv_raw.*;
const optim_spv_bytes: [optim_spv_raw.len]u8 align(4) = optim_spv_raw.*;
const nn_ops_spv_bytes: [nn_ops_spv_raw.len]u8 align(4) = nn_ops_spv_raw.*;

pub const max_batch_dispatches: u32 = 32768;

pub const ElemwiseOp = abi.ElemwiseOp;
pub const DlOp = abi.DlOp;
pub const GemmEpilogue = abi.GemmEpilogue;
pub const OptimPush = abi.OptimPush;
pub const NnOp = abi.NnOp;
pub const NnPush = abi.NnPush;
const GemmPush = abi.GemmPush;
const ElemPush = abi.ElemPush;
const DlPush = abi.DlPush;

pub const MemUsage = enum {
    compute, // prefers DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    readback, // prefers HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
};

/// Owned GPU buffer with persistent mapped host pointer.
pub const GpuBuffer = struct {
    buffer: vk.Buffer = vk.NULL_HANDLE,
    memory: vk.DeviceMemory = vk.NULL_HANDLE,
    byte_size: usize = 0,
    mapped: ?[*]u8 = null,

    pub fn asSlice(self: GpuBuffer, num_floats: usize) GpuSlice {
        std.debug.assert(num_floats * @sizeOf(f32) <= self.byte_size);
        return .{
            .buffer = self.buffer,
            .byte_offset = 0,
            .byte_size = num_floats * @sizeOf(f32),
            .mapped = @ptrCast(@alignCast(self.mapped.?)),
        };
    }

    pub fn upload(self: GpuBuffer, src: []const f32) void {
        std.debug.assert(src.len * @sizeOf(f32) <= self.byte_size);
        const dst: [*]f32 = @ptrCast(@alignCast(self.mapped.?));
        @memcpy(dst[0..src.len], src);
    }

    pub fn uploadU32(self: GpuBuffer, src: []const u32) void {
        std.debug.assert(src.len * @sizeOf(u32) <= self.byte_size);
        const dst: [*]u32 = @ptrCast(@alignCast(self.mapped.?));
        @memcpy(dst[0..src.len], src);
    }

    /// Converts `f32` host data to IEEE-754 `f16` on the fly and uploads packed half-precision bytes (2x less VRAM!).
    pub fn uploadF16FromF32(self: GpuBuffer, src: []const f32) void {
        std.debug.assert(src.len * @sizeOf(f16) <= self.byte_size);
        const dst: [*]f16 = @ptrCast(@alignCast(self.mapped.?));
        for (src, 0..) |v, i| dst[i] = @floatCast(v);
    }

    pub fn download(self: GpuBuffer, dst: []f32) void {
        std.debug.assert(dst.len * @sizeOf(f32) <= self.byte_size);
        const src: [*]const f32 = @ptrCast(@alignCast(self.mapped.?));
        @memcpy(dst, src[0..dst.len]);
    }
};

/// Sub-allocated view inside a `GpuBuffer` or `GpuArena` (256-byte aligned).
pub const GpuSlice = struct {
    buffer: vk.Buffer,
    byte_offset: u64,
    byte_size: u64,
    mapped: [*]f32,

    pub fn upload(self: GpuSlice, src: []const f32) void {
        std.debug.assert(src.len * @sizeOf(f32) <= self.byte_size);
        @memcpy(self.mapped[0..src.len], src);
    }

    pub fn download(self: GpuSlice, dst: []f32) void {
        std.debug.assert(dst.len * @sizeOf(f32) <= self.byte_size);
        @memcpy(dst, self.mapped[0..dst.len]);
    }

    pub fn uploadU32(self: GpuSlice, src: []const u32) void {
        std.debug.assert(src.len * @sizeOf(u32) <= self.byte_size);
        const dst: [*]u32 = @ptrCast(@alignCast(self.mapped));
        @memcpy(dst[0..src.len], src);
    }

    pub fn hostSlice(self: GpuSlice) []f32 {
        return self.mapped[0 .. self.byte_size / @sizeOf(f32)];
    }
};

/// Bump-pointer GPU memory slab (avoids Vulkan's maxMemoryAllocationCount limit).
pub const GpuArena = struct {
    vk: *VulkanBackend,
    backing: GpuBuffer,
    cursor: usize = 0,

    pub fn init(ctx: *Context, total_bytes: usize, usage: MemUsage) !GpuArena {
        const gpu = ctx.gpuPtr() orelse return error.GpuNotInitialized;
        return initWithBackend(gpu, total_bytes, usage);
    }

    pub fn initWithBackend(gpu: *VulkanBackend, total_bytes: usize, usage: MemUsage) !GpuArena {
        return .{ .vk = gpu, .backing = try gpu.allocBufferBytes(total_bytes, usage) };
    }

    pub fn deinit(self: *GpuArena) void {
        self.vk.freeBuffer(&self.backing);
        self.cursor = 0;
    }

    pub fn reset(self: *GpuArena) void {
        self.cursor = 0;
    }

    pub fn allocFloats(self: *GpuArena, num_floats: usize) !GpuSlice {
        const align_bytes: usize = 256; // Guaranteed >= minStorageBufferOffsetAlignment on all Vulkan GPUs
        const aligned_off = std.mem.alignForward(usize, self.cursor, align_bytes);
        const size_bytes = @max(num_floats * @sizeOf(f32), 4);
        if (aligned_off + size_bytes > self.backing.byte_size) return error.GpuArenaOutOfMemory;
        self.cursor = aligned_off + size_bytes;
        return .{
            .buffer = self.backing.buffer,
            .byte_offset = aligned_off,
            .byte_size = size_bytes,
            .mapped = @ptrCast(@alignCast(self.backing.mapped.? + aligned_off)),
        };
    }

    pub fn allocU32(self: *GpuArena, count: usize) !GpuSlice {
        return self.allocFloats(count);
    }
};

pub const VulkanBackend = struct {
    inst_fns: vk.InstanceFns,
    dev_fns: vk.DeviceFns,
    instance: vk.Instance,
    phys_dev: vk.PhysicalDevice,
    device: vk.Device,
    queue: vk.Queue,
    queue_family: u32,
    mem_props: vk.PhysicalDeviceMemoryProperties,
    device_name_buf: [256]u8,
    device_name_len: usize,
    is_discrete: bool,

    // Pipeline cache, descriptor pools, pipelines
    pipeline_cache: vk.PipelineCache,
    desc_layout: vk.DescriptorSetLayout,
    desc_layout4: vk.DescriptorSetLayout,
    desc_pool: vk.DescriptorPool,
    desc_sets_used: u32 = 0,

    gemm_shader: vk.ShaderModule,
    gemm_pipe_layout: vk.PipelineLayout,
    gemm_pipeline: vk.Pipeline,

    gemm_small_shader: vk.ShaderModule,
    gemm_small_pipe_layout: vk.PipelineLayout,
    gemm_small_pipeline: vk.Pipeline,

    gemm_med_shader: vk.ShaderModule,
    gemm_med_pipe_layout: vk.PipelineLayout,
    gemm_med_pipeline: vk.Pipeline,

    gemm_large_shader: vk.ShaderModule,
    gemm_large_pipe_layout: vk.PipelineLayout,
    gemm_large_pipeline: vk.Pipeline,

    gemm_f16_shader: vk.ShaderModule,
    gemm_f16_pipe_layout: vk.PipelineLayout,
    gemm_f16_pipeline: vk.Pipeline,

    elem_shader: vk.ShaderModule,
    elem_pipe_layout: vk.PipelineLayout,
    elem_pipeline: vk.Pipeline,

    dl_shader: vk.ShaderModule,
    dl_pipe_layout: vk.PipelineLayout,
    dl_pipeline: vk.Pipeline,

    optim_shader: vk.ShaderModule,
    optim_pipe_layout: vk.PipelineLayout,
    optim_pipeline: vk.Pipeline,

    nn_shader: vk.ShaderModule,
    nn_pipe_layout: vk.PipelineLayout,
    nn_pipeline: vk.Pipeline,

    cmd_pool: vk.CommandPool,
    cmd_buf: vk.CommandBuffer,
    fence: vk.Fence,
    in_batch: bool = false,

    // Reusable host-tensor scratch buffers
    scratch_a: GpuBuffer = .{},
    scratch_b: GpuBuffer = .{},
    scratch_c: GpuBuffer = .{},

    min_gpu_flops: usize = 2_000_000,

    pub fn init(allow_software_fallback: bool) !VulkanBackend {
        var inst_f = try vk.InstanceFns.load();
        errdefer inst_f.close();

        const app_info = vk.ApplicationInfo{ .pApplicationName = "zoro", .pEngineName = "zoro-vk" };
        const inst_info = vk.InstanceCreateInfo{ .pApplicationInfo = &app_info };
        var instance: vk.Instance = null;
        if (inst_f.createInstance(&inst_info, null, &instance) != vk.SUCCESS) return error.VulkanCreateInstanceFailed;
        try inst_f.resolveInstance(instance);
        errdefer inst_f.destroyInstance(instance, null);

        var dev_count: u32 = 0;
        if (inst_f.enumeratePhysicalDevices(instance, &dev_count, null) != vk.SUCCESS or dev_count == 0) {
            return error.NoVulkanDevice;
        }
        var devs: [16]vk.PhysicalDevice = undefined;
        var cap: u32 = @min(dev_count, 16);
        _ = inst_f.enumeratePhysicalDevices(instance, &cap, &devs);

        var chosen_dev: vk.PhysicalDevice = null;
        var chosen_qfam: u32 = 0;
        var chosen_props: vk.PhysicalDeviceProperties = undefined;
        var best_score: i32 = -1;

        for (devs[0..cap]) |pd| {
            var props: vk.PhysicalDeviceProperties = undefined;
            inst_f.getPhysicalDeviceProperties(pd, &props);

            const score: i32 = switch (props.deviceType) {
                vk.PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 3,
                vk.PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 2,
                vk.PHYSICAL_DEVICE_TYPE_CPU => if (allow_software_fallback) 1 else -1,
                else => 0,
            };
            if (score <= best_score) continue;

            var q_count: u32 = 0;
            inst_f.getPhysicalDeviceQueueFamilyProperties(pd, &q_count, null);
            var q_props: [32]vk.QueueFamilyProperties = undefined;
            var q_cap: u32 = @min(q_count, 32);
            inst_f.getPhysicalDeviceQueueFamilyProperties(pd, &q_cap, &q_props);

            for (q_props[0..q_cap], 0..) |qp, qi| {
                if ((qp.queueFlags & vk.QUEUE_COMPUTE_BIT) != 0) {
                    chosen_dev = pd;
                    chosen_qfam = @intCast(qi);
                    chosen_props = props;
                    best_score = score;
                    break;
                }
            }
        }
        if (chosen_dev == null) return error.NoComputeGpuFound;

        var mem_props: vk.PhysicalDeviceMemoryProperties = undefined;
        inst_f.getPhysicalDeviceMemoryProperties(chosen_dev, &mem_props);

        const prio: f32 = 1.0;
        const q_info = vk.DeviceQueueCreateInfo{
            .queueFamilyIndex = chosen_qfam,
            .queueCount = 1,
            .pQueuePriorities = @ptrCast(&prio),
        };
        const dev_info = vk.DeviceCreateInfo{ .queueCreateInfoCount = 1, .pQueueCreateInfos = @ptrCast(&q_info) };
        var device: vk.Device = null;
        if (inst_f.createDevice(chosen_dev, &dev_info, null, &device) != vk.SUCCESS) return error.VulkanCreateDeviceFailed;

        const dev_f = try vk.DeviceFns.load(inst_f.getDeviceProcAddr, device);
        errdefer dev_f.destroyDevice(device, null);

        var queue: vk.Queue = null;
        dev_f.getDeviceQueue(device, chosen_qfam, 0, &queue);

        // Owned pipeline cache (`zui` pattern)
        const pc_info = vk.PipelineCacheCreateInfo{};
        var pipeline_cache: vk.PipelineCache = vk.NULL_HANDLE;
        if (dev_f.createPipelineCache(device, &pc_info, null, &pipeline_cache) != vk.SUCCESS) return error.VulkanPipelineFailed;

        // Shared 3-storage-buffer and 4-storage-buffer descriptor set layouts
        const bindings4 = [4]vk.DescriptorSetLayoutBinding{
            .{ .binding = 0, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = vk.SHADER_STAGE_COMPUTE_BIT },
            .{ .binding = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = vk.SHADER_STAGE_COMPUTE_BIT },
            .{ .binding = 2, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = vk.SHADER_STAGE_COMPUTE_BIT },
            .{ .binding = 3, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = vk.SHADER_STAGE_COMPUTE_BIT },
        };
        const dsl_info = vk.DescriptorSetLayoutCreateInfo{ .bindingCount = 3, .pBindings = &bindings4 };
        var desc_layout: vk.DescriptorSetLayout = vk.NULL_HANDLE;
        if (dev_f.createDescriptorSetLayout(device, &dsl_info, null, &desc_layout) != vk.SUCCESS) return error.VulkanPipelineFailed;

        const dsl4_info = vk.DescriptorSetLayoutCreateInfo{ .bindingCount = 4, .pBindings = &bindings4 };
        var desc_layout4: vk.DescriptorSetLayout = vk.NULL_HANDLE;
        if (dev_f.createDescriptorSetLayout(device, &dsl4_info, null, &desc_layout4) != vk.SUCCESS) return error.VulkanPipelineFailed;

        // Per-batch resettable descriptor pool (`zui` descriptor_sets.zig pattern)
        const pool_size = vk.DescriptorPoolSize{
            .type = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = max_batch_dispatches * 4,
        };
        const dp_info = vk.DescriptorPoolCreateInfo{
            .maxSets = max_batch_dispatches,
            .poolSizeCount = 1,
            .pPoolSizes = @ptrCast(&pool_size),
        };
        var desc_pool: vk.DescriptorPool = vk.NULL_HANDLE;
        if (dev_f.createDescriptorPool(device, &dp_info, null, &desc_pool) != vk.SUCCESS) return error.VulkanPipelineFailed;

        const gemm_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &gemm_spv_bytes, @sizeOf(GemmPush));
        const gemm_small_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &gemm_small_spv_bytes, @sizeOf(GemmPush));
        const gemm_med_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &gemm_med_spv_bytes, @sizeOf(GemmPush));
        const gemm_large_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &gemm_large_spv_bytes, @sizeOf(GemmPush));
        const gemm_f16_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &gemm_f16_spv_bytes, @sizeOf(GemmPush));
        const elem_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout, &elemwise_spv_bytes, @sizeOf(ElemPush));
        const dl_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout, &dl_ops_spv_bytes, @sizeOf(DlPush));
        const optim_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &optim_spv_bytes, @sizeOf(OptimPush));
        const nn_pipe = try createComputePipeline(&dev_f, device, pipeline_cache, desc_layout4, &nn_ops_spv_bytes, @sizeOf(NnPush));

        const cp_info = vk.CommandPoolCreateInfo{
            .flags = vk.COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = chosen_qfam,
        };
        var cmd_pool: vk.CommandPool = vk.NULL_HANDLE;
        if (dev_f.createCommandPool(device, &cp_info, null, &cmd_pool) != vk.SUCCESS) return error.VulkanCmdFailed;

        const cb_alloc = vk.CommandBufferAllocateInfo{
            .commandPool = cmd_pool,
            .level = vk.COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        var cmd_buf: vk.CommandBuffer = null;
        if (dev_f.allocateCommandBuffers(device, &cb_alloc, @ptrCast(&cmd_buf)) != vk.SUCCESS) return error.VulkanCmdFailed;

        const fence_info = vk.FenceCreateInfo{};
        var fence: vk.Fence = vk.NULL_HANDLE;
        if (dev_f.createFence(device, &fence_info, null, &fence) != vk.SUCCESS) return error.VulkanCmdFailed;

        const name_len = std.mem.indexOfScalar(u8, &chosen_props.deviceName, 0) orelse chosen_props.deviceName.len;

        return .{
            .inst_fns = inst_f,
            .dev_fns = dev_f,
            .instance = instance,
            .phys_dev = chosen_dev,
            .device = device,
            .queue = queue,
            .queue_family = chosen_qfam,
            .mem_props = mem_props,
            .device_name_buf = chosen_props.deviceName,
            .device_name_len = name_len,
            .is_discrete = (chosen_props.deviceType == vk.PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
            .pipeline_cache = pipeline_cache,
            .desc_layout = desc_layout,
            .desc_layout4 = desc_layout4,
            .desc_pool = desc_pool,
            .gemm_shader = gemm_pipe.shader,
            .gemm_pipe_layout = gemm_pipe.layout,
            .gemm_pipeline = gemm_pipe.pipeline,
            .gemm_small_shader = gemm_small_pipe.shader,
            .gemm_small_pipe_layout = gemm_small_pipe.layout,
            .gemm_small_pipeline = gemm_small_pipe.pipeline,
            .gemm_med_shader = gemm_med_pipe.shader,
            .gemm_med_pipe_layout = gemm_med_pipe.layout,
            .gemm_med_pipeline = gemm_med_pipe.pipeline,
            .gemm_large_shader = gemm_large_pipe.shader,
            .gemm_large_pipe_layout = gemm_large_pipe.layout,
            .gemm_large_pipeline = gemm_large_pipe.pipeline,
            .gemm_f16_shader = gemm_f16_pipe.shader,
            .gemm_f16_pipe_layout = gemm_f16_pipe.layout,
            .gemm_f16_pipeline = gemm_f16_pipe.pipeline,
            .elem_shader = elem_pipe.shader,
            .elem_pipe_layout = elem_pipe.layout,
            .elem_pipeline = elem_pipe.pipeline,
            .dl_shader = dl_pipe.shader,
            .dl_pipe_layout = dl_pipe.layout,
            .dl_pipeline = dl_pipe.pipeline,
            .optim_shader = optim_pipe.shader,
            .optim_pipe_layout = optim_pipe.layout,
            .optim_pipeline = optim_pipe.pipeline,
            .nn_shader = nn_pipe.shader,
            .nn_pipe_layout = nn_pipe.layout,
            .nn_pipeline = nn_pipe.pipeline,
            .cmd_pool = cmd_pool,
            .cmd_buf = cmd_buf,
            .fence = fence,
        };
    }

    pub fn deinit(self: *VulkanBackend) void {
        _ = self.dev_fns.queueWaitIdle(self.queue);
        self.freeBuffer(&self.scratch_a);
        self.freeBuffer(&self.scratch_b);
        self.freeBuffer(&self.scratch_c);
        self.dev_fns.destroyFence(self.device, self.fence, null);
        self.dev_fns.destroyCommandPool(self.device, self.cmd_pool, null);
        self.dev_fns.destroyPipeline(self.device, self.gemm_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.gemm_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.gemm_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.gemm_small_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.gemm_small_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.gemm_small_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.gemm_med_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.gemm_med_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.gemm_med_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.gemm_large_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.gemm_large_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.gemm_large_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.gemm_f16_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.gemm_f16_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.gemm_f16_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.elem_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.elem_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.elem_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.dl_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.dl_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.dl_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.optim_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.optim_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.optim_shader, null);
        self.dev_fns.destroyPipeline(self.device, self.nn_pipeline, null);
        self.dev_fns.destroyPipelineLayout(self.device, self.nn_pipe_layout, null);
        self.dev_fns.destroyShaderModule(self.device, self.nn_shader, null);
        self.dev_fns.destroyDescriptorPool(self.device, self.desc_pool, null);
        self.dev_fns.destroyDescriptorSetLayout(self.device, self.desc_layout, null);
        self.dev_fns.destroyDescriptorSetLayout(self.device, self.desc_layout4, null);
        self.dev_fns.destroyPipelineCache(self.device, self.pipeline_cache, null);
        self.dev_fns.destroyDevice(self.device, null);
        self.inst_fns.destroyInstance(self.instance, null);
        self.inst_fns.close();
    }

    pub fn deviceName(self: *const VulkanBackend) []const u8 {
        return self.device_name_buf[0..self.device_name_len];
    }

    fn createComputePipeline(
        f: *const vk.DeviceFns,
        device: vk.Device,
        cache: vk.PipelineCache,
        desc_layout: vk.DescriptorSetLayout,
        spv_bytes: []align(4) const u8,
        push_size: u32,
    ) !struct { shader: vk.ShaderModule, layout: vk.PipelineLayout, pipeline: vk.Pipeline } {
        const sm_info = vk.ShaderModuleCreateInfo{
            .codeSize = spv_bytes.len,
            .pCode = @ptrCast(spv_bytes.ptr),
        };
        var shader: vk.ShaderModule = vk.NULL_HANDLE;
        if (f.createShaderModule(device, &sm_info, null, &shader) != vk.SUCCESS) return error.VulkanShaderFailed;

        const push_range = vk.PushConstantRange{ .stageFlags = vk.SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = push_size };
        const pl_info = vk.PipelineLayoutCreateInfo{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&desc_layout),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&push_range),
        };
        var layout: vk.PipelineLayout = vk.NULL_HANDLE;
        if (f.createPipelineLayout(device, &pl_info, null, &layout) != vk.SUCCESS) return error.VulkanPipelineFailed;

        const cp_info = vk.ComputePipelineCreateInfo{
            .stage = .{ .stage = vk.SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main" },
            .layout = layout,
        };
        var pipeline: vk.Pipeline = vk.NULL_HANDLE;
        if (f.createComputePipelines(device, cache, 1, @ptrCast(&cp_info), null, @ptrCast(&pipeline)) != vk.SUCCESS) {
            return error.VulkanPipelineFailed;
        }
        return .{ .shader = shader, .layout = layout, .pipeline = pipeline };
    }

    /// `zui` chooseMemoryType pattern: satisfies `required` flags and prefers `preferred` flags.
    fn chooseMemoryType(self: *const VulkanBackend, type_bits: u32, required: vk.Flags, preferred: vk.Flags) ?u32 {
        var fallback: ?u32 = null;
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((type_bits & bit) == 0 or (flags & required) != required) continue;
            if (preferred == 0 or (flags & preferred) == preferred) return @intCast(i);
            if (fallback == null) fallback = @intCast(i);
        }
        return fallback;
    }

    pub fn allocBufferBytes(self: *VulkanBackend, byte_size_in: usize, usage: MemUsage) !GpuBuffer {
        const byte_size = @max(byte_size_in, 256);
        const buf_info = vk.BufferCreateInfo{
            .size = byte_size,
            .usage = vk.BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT,
        };
        var buffer: vk.Buffer = vk.NULL_HANDLE;
        if (self.dev_fns.createBuffer(self.device, &buf_info, null, &buffer) != vk.SUCCESS) return error.VulkanAllocFailed;

        var req: vk.MemoryRequirements = undefined;
        self.dev_fns.getBufferMemoryRequirements(self.device, buffer, &req);

        const required = vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const preferred: vk.Flags = switch (usage) {
            .compute => vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .readback => vk.MEMORY_PROPERTY_HOST_CACHED_BIT,
        };
        const mem_idx = self.chooseMemoryType(req.memoryTypeBits, required, preferred) orelse return error.VulkanNoSuitableMemory;

        const alloc_info = vk.MemoryAllocateInfo{ .allocationSize = req.size, .memoryTypeIndex = mem_idx };
        var memory: vk.DeviceMemory = vk.NULL_HANDLE;
        if (self.dev_fns.allocateMemory(self.device, &alloc_info, null, &memory) != vk.SUCCESS) return error.VulkanAllocFailed;
        if (self.dev_fns.bindBufferMemory(self.device, buffer, memory, 0) != vk.SUCCESS) return error.VulkanAllocFailed;

        var raw_ptr: ?*anyopaque = null;
        if (self.dev_fns.mapMemory(self.device, memory, 0, vk.WHOLE_SIZE, 0, &raw_ptr) != vk.SUCCESS) return error.VulkanMapFailed;

        return .{
            .buffer = buffer,
            .memory = memory,
            .byte_size = byte_size,
            .mapped = @ptrCast(raw_ptr),
        };
    }

    pub fn allocBuffer(self: *VulkanBackend, num_floats: usize) !GpuBuffer {
        return self.allocBufferBytes(num_floats * @sizeOf(f32), .compute);
    }

    pub fn freeBuffer(self: *VulkanBackend, buf: *GpuBuffer) void {
        if (buf.memory != vk.NULL_HANDLE) {
            self.dev_fns.unmapMemory(self.device, buf.memory);
            self.dev_fns.freeMemory(self.device, buf.memory, null);
        }
        if (buf.buffer != vk.NULL_HANDLE) {
            self.dev_fns.destroyBuffer(self.device, buf.buffer, null);
        }
        buf.* = .{};
    }

    // ------------------------------------------------------------------------
    // Command-Buffer Batching (`beginBatch` / `cmd*` / `barrier` / `flush`)
    // ------------------------------------------------------------------------

    pub fn beginBatch(self: *VulkanBackend) !void {
        std.debug.assert(!self.in_batch);
        if (self.dev_fns.resetDescriptorPool(self.device, self.desc_pool, 0) != vk.SUCCESS) return error.VulkanCmdFailed;
        self.desc_sets_used = 0;
        _ = self.dev_fns.resetCommandBuffer(self.cmd_buf, 0);
        const begin_info = vk.CommandBufferBeginInfo{ .flags = vk.COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        if (self.dev_fns.beginCommandBuffer(self.cmd_buf, &begin_info) != vk.SUCCESS) return error.VulkanCmdFailed;
        self.in_batch = true;
    }

    /// Inserts a lightweight GPU compute-to-compute memory barrier (no CPU stall!).
    pub fn barrier(self: *VulkanBackend) void {
        std.debug.assert(self.in_batch);
        const mb = vk.MemoryBarrier{
            .srcAccessMask = vk.ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = vk.ACCESS_SHADER_READ_BIT | vk.ACCESS_SHADER_WRITE_BIT,
        };
        self.dev_fns.cmdPipelineBarrier(
            self.cmd_buf,
            vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            @ptrCast(&mb),
            0,
            null,
            0,
            null,
        );
    }

    /// Submits all recorded GPU commands in a single `vkQueueSubmit` and waits on 1 fence.
    pub fn flush(self: *VulkanBackend) !void {
        std.debug.assert(self.in_batch);
        self.in_batch = false;
        if (self.dev_fns.endCommandBuffer(self.cmd_buf) != vk.SUCCESS) return error.VulkanCmdFailed;
        _ = self.dev_fns.resetFences(self.device, 1, @ptrCast(&self.fence));
        const submit = vk.SubmitInfo{ .commandBufferCount = 1, .pCommandBuffers = @ptrCast(&self.cmd_buf) };
        if (self.dev_fns.queueSubmit(self.queue, 1, @ptrCast(&submit), self.fence) != vk.SUCCESS) return error.VulkanSubmitFailed;
        if (self.dev_fns.waitForFences(self.device, 1, @ptrCast(&self.fence), 1, std.math.maxInt(u64)) != vk.SUCCESS) return error.VulkanWaitFailed;
    }

    fn recordDispatch(
        self: *VulkanBackend,
        pipeline: vk.Pipeline,
        layout: vk.PipelineLayout,
        b0: vk.DescriptorBufferInfo,
        b1: vk.DescriptorBufferInfo,
        b2: vk.DescriptorBufferInfo,
        push_ptr: *const anyopaque,
        push_size: u32,
        gx: u32,
        gy: u32,
    ) !void {
        // Automatically flush and reopen batch if descriptor pool is full
        if (self.desc_sets_used >= max_batch_dispatches) {
            try self.flush();
            try self.beginBatch();
        }

        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptorPool = self.desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = @ptrCast(&self.desc_layout),
        };
        var ds: vk.DescriptorSet = vk.NULL_HANDLE;
        if (self.dev_fns.allocateDescriptorSets(self.device, &alloc_info, @ptrCast(&ds)) != vk.SUCCESS) {
            return error.VulkanDescriptorPoolExhausted;
        }
        self.desc_sets_used += 1;

        const writes = [3]vk.WriteDescriptorSet{
            .{ .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b0) },
            .{ .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b1) },
            .{ .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b2) },
        };
        self.dev_fns.updateDescriptorSets(self.device, 3, &writes, 0, null);

        self.dev_fns.cmdBindPipeline(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, pipeline);
        self.dev_fns.cmdBindDescriptorSets(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, @ptrCast(&ds), 0, null);
        self.dev_fns.cmdPushConstants(self.cmd_buf, layout, vk.SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_ptr);
        self.dev_fns.cmdDispatch(self.cmd_buf, gx, gy, 1);
    }

    fn recordDispatch4(
        self: *VulkanBackend,
        pipeline: vk.Pipeline,
        layout: vk.PipelineLayout,
        b0: vk.DescriptorBufferInfo,
        b1: vk.DescriptorBufferInfo,
        b2: vk.DescriptorBufferInfo,
        b3: vk.DescriptorBufferInfo,
        push_ptr: *const anyopaque,
        push_size: u32,
        gx: u32,
        gy: u32,
    ) !void {
        if (self.desc_sets_used >= max_batch_dispatches) {
            try self.flush();
            try self.beginBatch();
        }
        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptorPool = self.desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = @ptrCast(&self.desc_layout4),
        };
        var ds: vk.DescriptorSet = vk.NULL_HANDLE;
        if (self.dev_fns.allocateDescriptorSets(self.device, &alloc_info, @ptrCast(&ds)) != vk.SUCCESS) {
            return error.VulkanDescriptorPoolExhausted;
        }
        self.desc_sets_used += 1;

        const writes = [4]vk.WriteDescriptorSet{
            .{ .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b0) },
            .{ .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b1) },
            .{ .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b2) },
            .{ .dstSet = ds, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b3) },
        };
        self.dev_fns.updateDescriptorSets(self.device, 4, &writes, 0, null);

        self.dev_fns.cmdBindPipeline(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, pipeline);
        self.dev_fns.cmdBindDescriptorSets(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, @ptrCast(&ds), 0, null);
        self.dev_fns.cmdPushConstants(self.cmd_buf, layout, vk.SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_ptr);
        self.dev_fns.cmdDispatch(self.cmd_buf, gx, gy, 1);
    }

    fn sliceInfo(s: GpuSlice) vk.DescriptorBufferInfo {
        return .{ .buffer = s.buffer, .offset = s.byte_offset, .range = s.byte_size };
    }

    fn bufInfo(b: GpuBuffer) vk.DescriptorBufferInfo {
        return .{ .buffer = b.buffer, .offset = 0, .range = vk.WHOLE_SIZE };
    }

    /// Records a batched GPU GEMM (`C = A @ B` or `C += A @ B`) into the current open batch.
    pub fn cmdGemm(
        self: *VulkanBackend,
        c: GpuSlice,
        a: GpuSlice,
        b: GpuSlice,
        m: usize,
        n: usize,
        k: usize,
        a_rstr: usize,
        a_cstr: usize,
        b_rstr: usize,
        b_cstr: usize,
        c_rstr: usize,
        accumulate: bool,
        a_off: usize,
        b_off: usize,
        c_off: usize,
    ) !void {
        try self.cmdGemmFused(c, a, b, c, m, n, k, a_rstr, a_cstr, b_rstr, b_cstr, c_rstr, accumulate, a_off, b_off, c_off, .none);
    }

    /// Records a batched GPU GEMM with fused epilogue (`none`, `bias`, `bias_relu`, `bias_gelu`),
    /// auto-selecting between 16x16 high-occupancy, 64x64 medium, and 128x128 8x8 register-tiled kernels!
    pub fn cmdGemmFused(
        self: *VulkanBackend,
        c: GpuSlice,
        a: GpuSlice,
        b: GpuSlice,
        bias: GpuSlice,
        m: usize,
        n: usize,
        k: usize,
        a_rstr: usize,
        a_cstr: usize,
        b_rstr: usize,
        b_cstr: usize,
        c_rstr: usize,
        accumulate: bool,
        a_off: usize,
        b_off: usize,
        c_off: usize,
        epilogue: GemmEpilogue,
    ) !void {
        const push = GemmPush{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .a_rstr = @intCast(a_rstr),
            .a_cstr = @intCast(a_cstr),
            .b_rstr = @intCast(b_rstr),
            .b_cstr = @intCast(b_cstr),
            .c_rstr = @intCast(c_rstr),
            .accumulate = if (accumulate) 1 else 0,
            .a_off = @intCast(a_off),
            .b_off = @intCast(b_off),
            .c_off = @intCast(c_off),
            .epilogue = @intFromEnum(epilogue),
        };
        const wg128_x: u32 = @intCast((n + 127) / 128);
        const wg128_y: u32 = @intCast((m + 127) / 128);
        const wg64_x: u32 = @intCast((n + 63) / 64);
        const wg64_y: u32 = @intCast((m + 63) / 64);
        const wg32_x: u32 = @intCast((n + 31) / 32);
        const wg32_y: u32 = @intCast((m + 31) / 32);

        if (m >= 512 and n >= 512 and wg128_x * wg128_y >= 32) {
            try self.recordDispatch4(self.gemm_large_pipeline, self.gemm_large_pipe_layout, sliceInfo(a), sliceInfo(b), sliceInfo(c), sliceInfo(bias), &push, @sizeOf(GemmPush), wg128_x, wg128_y);
        } else if (wg64_x * wg64_y >= 16) {
            try self.recordDispatch4(self.gemm_pipeline, self.gemm_pipe_layout, sliceInfo(a), sliceInfo(b), sliceInfo(c), sliceInfo(bias), &push, @sizeOf(GemmPush), wg64_x, wg64_y);
        } else if (wg32_x * wg32_y >= 8 and m >= 32 and n >= 32) {
            try self.recordDispatch4(self.gemm_med_pipeline, self.gemm_med_pipe_layout, sliceInfo(a), sliceInfo(b), sliceInfo(c), sliceInfo(bias), &push, @sizeOf(GemmPush), wg32_x, wg32_y);
        } else {
            const gx: u32 = @intCast((n + 15) / 16);
            const gy: u32 = @intCast((m + 15) / 16);
            try self.recordDispatch4(self.gemm_small_pipeline, self.gemm_small_pipe_layout, sliceInfo(a), sliceInfo(b), sliceInfo(c), sliceInfo(bias), &push, @sizeOf(GemmPush), gx, gy);
        }
    }

    /// Records a fused GPU DL op (`add_bias_relu`, `relu_backward`, `softmax_ce_grad`, `sgd_update`, `bias_sgd`).
    pub fn cmdDlOp(
        self: *VulkanBackend,
        op: DlOp,
        a: GpuSlice,
        b: GpuSlice,
        c: GpuSlice,
        rows: usize,
        cols: usize,
        b_off: usize,
        alpha: f32,
    ) !void {
        const push = DlPush{
            .op = @intFromEnum(op),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
            .b_off = @intCast(b_off),
            .alpha = alpha,
        };
        const threads: usize = switch (op) {
            .softmax_ce_grad => rows,
            .bias_sgd, .bias_grad_accum => cols,
            else => rows * cols,
        };
        const gx: u32 = @intCast((threads + 255) / 256);
        try self.recordDispatch(self.dl_pipeline, self.dl_pipe_layout, sliceInfo(a), sliceInfo(b), sliceInfo(c), &push, @sizeOf(DlPush), gx, 1);
    }

    /// Records a resident GPU SGD or AdamW optimizer step on `(param, grad, m, v)`.
    pub fn cmdOptimStep(
        self: *VulkanBackend,
        param: GpuSlice,
        grad: GpuSlice,
        m_buf: GpuSlice,
        v_buf: GpuSlice,
        push: OptimPush,
    ) !void {
        if (self.desc_sets_used >= max_batch_dispatches) {
            try self.flush();
            try self.beginBatch();
        }
        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptorPool = self.desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = @ptrCast(&self.desc_layout4),
        };
        var ds: vk.DescriptorSet = vk.NULL_HANDLE;
        if (self.dev_fns.allocateDescriptorSets(self.device, &alloc_info, @ptrCast(&ds)) != vk.SUCCESS) {
            return error.VulkanDescriptorPoolExhausted;
        }
        self.desc_sets_used += 1;

        const b0 = sliceInfo(param);
        const b1 = sliceInfo(grad);
        const b2 = sliceInfo(m_buf);
        const b3 = sliceInfo(v_buf);
        const writes = [4]vk.WriteDescriptorSet{
            .{ .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b0) },
            .{ .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b1) },
            .{ .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b2) },
            .{ .dstSet = ds, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b3) },
        };
        self.dev_fns.updateDescriptorSets(self.device, 4, &writes, 0, null);

        const gx: u32 = (push.count + 255) / 256;
        self.dev_fns.cmdBindPipeline(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.optim_pipeline);
        self.dev_fns.cmdBindDescriptorSets(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.optim_pipe_layout, 0, 1, @ptrCast(&ds), 0, null);
        self.dev_fns.cmdPushConstants(self.cmd_buf, self.optim_pipe_layout, vk.SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(OptimPush), &push);
        self.dev_fns.cmdDispatch(self.cmd_buf, gx, 1, 1);
    }

    /// Records a 4-buffer NN compute kernel (`LayerNorm`, `RMSNorm`, `Embedding`, `Conv2d` im2col/col2im, `MaxPool2d`).
    pub fn cmdNnOp(
        self: *VulkanBackend,
        s0: GpuSlice,
        s1: GpuSlice,
        s2: GpuSlice,
        s3: GpuSlice,
        push: NnPush,
        threads: usize,
    ) !void {
        if (threads == 0) return;
        if (self.desc_sets_used >= max_batch_dispatches) {
            try self.flush();
            try self.beginBatch();
        }
        const alloc_info = vk.DescriptorSetAllocateInfo{
            .descriptorPool = self.desc_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = @ptrCast(&self.desc_layout4),
        };
        var ds: vk.DescriptorSet = vk.NULL_HANDLE;
        if (self.dev_fns.allocateDescriptorSets(self.device, &alloc_info, @ptrCast(&ds)) != vk.SUCCESS) {
            return error.VulkanDescriptorPoolExhausted;
        }
        self.desc_sets_used += 1;

        const b0 = sliceInfo(s0);
        const b1 = sliceInfo(s1);
        const b2 = sliceInfo(s2);
        const b3 = sliceInfo(s3);
        const writes = [4]vk.WriteDescriptorSet{
            .{ .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b0) },
            .{ .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b1) },
            .{ .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b2) },
            .{ .dstSet = ds, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk.DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = @ptrCast(&b3) },
        };
        self.dev_fns.updateDescriptorSets(self.device, 4, &writes, 0, null);

        const gx: u32 = @intCast((threads + 255) / 256);
        self.dev_fns.cmdBindPipeline(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.nn_pipeline);
        self.dev_fns.cmdBindDescriptorSets(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.nn_pipe_layout, 0, 1, @ptrCast(&ds), 0, null);
        self.dev_fns.cmdPushConstants(self.cmd_buf, self.nn_pipe_layout, vk.SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(NnPush), &push);
        self.dev_fns.cmdDispatch(self.cmd_buf, gx, 1, 1);
    }

    /// Standalone immediate GPU GEMM on `GpuBuffer`s (wraps `beginBatch` + `cmdGemm` + `flush`).
    pub fn gemmDevice(
        self: *VulkanBackend,
        c_buf: GpuBuffer,
        a_buf: GpuBuffer,
        b_buf: GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
        a_rstr: usize,
        a_cstr: usize,
        b_rstr: usize,
        b_cstr: usize,
        c_rstr: usize,
        accumulate: bool,
    ) !void {
        try self.beginBatch();
        const push = GemmPush{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .a_rstr = @intCast(a_rstr),
            .a_cstr = @intCast(a_cstr),
            .b_rstr = @intCast(b_rstr),
            .b_cstr = @intCast(b_cstr),
            .c_rstr = @intCast(c_rstr),
            .accumulate = if (accumulate) 1 else 0,
        };
        const wg128_x: u32 = @intCast((n + 127) / 128);
        const wg128_y: u32 = @intCast((m + 127) / 128);
        const wg64_x: u32 = @intCast((n + 63) / 64);
        const wg64_y: u32 = @intCast((m + 63) / 64);
        if (m >= 512 and n >= 512 and wg128_x * wg128_y >= 32) {
            try self.recordDispatch4(self.gemm_large_pipeline, self.gemm_large_pipe_layout, bufInfo(a_buf), bufInfo(b_buf), bufInfo(c_buf), bufInfo(c_buf), &push, @sizeOf(GemmPush), wg128_x, wg128_y);
        } else {
            try self.recordDispatch4(self.gemm_pipeline, self.gemm_pipe_layout, bufInfo(a_buf), bufInfo(b_buf), bufInfo(c_buf), bufInfo(c_buf), &push, @sizeOf(GemmPush), wg64_x, wg64_y);
        }
        try self.flush();
    }

    /// Standalone immediate Mixed-Precision FP16-storage / FP32-accumulation GPU GEMM.
    /// `a_f16` and `b_f16` store packed IEEE-754 f16 (2x less VRAM & bandwidth); `c_f32` receives f32 output.
    pub fn gemmF16Device(
        self: *VulkanBackend,
        c_f32: GpuBuffer,
        a_f16: GpuBuffer,
        b_f16: GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
        a_rstr: usize,
        a_cstr: usize,
        b_rstr: usize,
        b_cstr: usize,
        c_rstr: usize,
        accumulate: bool,
    ) !void {
        try self.beginBatch();
        const push = GemmPush{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .a_rstr = @intCast(a_rstr),
            .a_cstr = @intCast(a_cstr),
            .b_rstr = @intCast(b_rstr),
            .b_cstr = @intCast(b_cstr),
            .c_rstr = @intCast(c_rstr),
            .accumulate = if (accumulate) 1 else 0,
        };
        const gx: u32 = @intCast((n + 63) / 64);
        const gy: u32 = @intCast((m + 63) / 64);
        try self.recordDispatch4(self.gemm_f16_pipeline, self.gemm_f16_pipe_layout, bufInfo(a_f16), bufInfo(b_f16), bufInfo(c_f32), bufInfo(c_f32), &push, @sizeOf(GemmPush), gx, gy);
        try self.flush();
    }

    /// Standalone immediate GPU elementwise op on `GpuBuffer`s.
    pub fn elemwiseDevice(
        self: *VulkanBackend,
        out_buf: GpuBuffer,
        a_buf: GpuBuffer,
        b_buf: GpuBuffer,
        count: usize,
        op: ElemwiseOp,
        alpha: f32,
    ) !void {
        try self.beginBatch();
        const push = ElemPush{ .count = @intCast(count), .op = @intFromEnum(op), .alpha = alpha };
        const gx: u32 = @intCast((count + 255) / 256);
        try self.recordDispatch(self.elem_pipeline, self.elem_pipe_layout, bufInfo(a_buf), bufInfo(b_buf), bufInfo(out_buf), &push, @sizeOf(ElemPush), gx, 1);
        try self.flush();
    }

    fn ensureScratch(self: *VulkanBackend, buf: *GpuBuffer, num_floats: usize) !void {
        const needed = num_floats * @sizeOf(f32);
        if (buf.byte_size >= needed) return;
        self.freeBuffer(buf);
        buf.* = try self.allocBuffer(@max(num_floats, 4096));
    }

    pub fn gemmHost(self: *VulkanBackend, dest: Mat, a: Mat, b: Mat, accumulate: bool) !void {
        std.debug.assert(dest.rank == 2 and a.rank == 2 and b.rank == 2 and dest.colStride() == 1);
        try self.ensureScratch(&self.scratch_a, a.data.len);
        try self.ensureScratch(&self.scratch_b, b.data.len);
        try self.ensureScratch(&self.scratch_c, dest.data.len);

        self.scratch_a.upload(a.data);
        self.scratch_b.upload(b.data);
        if (accumulate) self.scratch_c.upload(dest.data);

        try self.gemmDevice(
            self.scratch_c,
            self.scratch_a,
            self.scratch_b,
            dest.rows(),
            dest.cols(),
            a.cols(),
            a.rowStride(),
            a.colStride(),
            b.rowStride(),
            b.colStride(),
            dest.rowStride(),
            accumulate,
        );
        self.scratch_c.download(dest.data);
    }

    pub fn asGemmHook(self: *VulkanBackend) GemmHook {
        return .{
            .ctx = self,
            .gemm_fn = struct {
                fn run(raw: *anyopaque, dest: Mat, a: Mat, b: Mat, accumulate: bool) bool {
                    const backend: *VulkanBackend = @ptrCast(@alignCast(raw));
                    const flops = dest.rows() * dest.cols() * a.cols();
                    if (flops < backend.min_gpu_flops or dest.colStride() != 1) return false;
                    backend.gemmHost(dest, a, b, accumulate) catch return false;
                    return true;
                }
            }.run,
        };
    }
};

test "VulkanBackend batched GpuArena GEMM + fused DL ops match CPU reference" {
    var gpu = VulkanBackend.init(false) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer gpu.deinit();

    const allocator = std.testing.allocator;
    const cpu_gemm = @import("../core/gemm.zig");

    const M = 131;
    const K = 197;
    const N = 135;

    var a = try Mat.alloc(allocator, &.{ M, K });
    defer a.deinit(allocator);
    var b = try Mat.alloc(allocator, &.{ K, N });
    defer b.deinit(allocator);
    var bias = try Mat.alloc(allocator, &.{N});
    defer bias.deinit(allocator);
    var c_cpu = try Mat.zeros(allocator, &.{ M, N });
    defer c_cpu.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (a.data) |*v| v.* = rng.float(f32) - 0.5;
    for (b.data) |*v| v.* = rng.float(f32) - 0.5;
    for (bias.data) |*v| v.* = rng.float(f32) - 0.5;

    cpu_gemm.gemm(f32, c_cpu, a, b, null);
    for (0..M) |i| {
        for (0..N) |j| c_cpu.at2(i, j).* = @max(0.0, c_cpu.get2(i, j) + bias.data[j]);
    }

    // Sub-allocate all 4 tensors from ONE GpuArena and run GEMM -> barrier -> BiasReLU in ONE submit!
    var arena = try GpuArena.initWithBackend(&gpu, 2 * 1024 * 1024, .compute);
    defer arena.deinit();

    const ga = try arena.allocFloats(M * K);
    const gb = try arena.allocFloats(K * N);
    const gbias = try arena.allocFloats(N);
    const gc = try arena.allocFloats(M * N);

    ga.upload(a.data);
    gb.upload(b.data);
    gbias.upload(bias.data);

    try gpu.beginBatch();
    try gpu.cmdGemm(gc, ga, gb, M, N, K, K, 1, N, 1, N, false, 0, 0, 0);
    gpu.barrier();
    try gpu.cmdDlOp(.add_bias_relu, gc, gbias, gc, M, N, 0, 0.0);
    try gpu.flush();

    var c_gpu = try Mat.alloc(allocator, &.{ M, N });
    defer c_gpu.deinit(allocator);
    gc.download(c_gpu.data);

    for (c_cpu.data, c_gpu.data) |exp, got| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-3);
    }
}

test "VulkanBackend fused epilogue GEMM, 128x128 8x8 large GEMM, and packed FP16 GEMM match CPU" {
    var gpu = VulkanBackend.init(false) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer gpu.deinit();

    const allocator = std.testing.allocator;
    const cpu_gemm = @import("../core/gemm.zig");
    var prng = std.Random.DefaultPrng.init(314);
    const rng = prng.random();

    // 1) Large 128x128 8x8 kernel on non-multiple-of-128 shape (769 x 67 @ 67 x 773 -> 7*7=49 >= 32 WGs) + bias_relu epilogue!
    {
        const M = 769;
        const K = 67;
        const N = 773;
        const a = try Mat.randUniform(allocator, &.{ M, K }, rng, -0.5, 0.5);
        defer a.deinit(allocator);
        const b = try Mat.randUniform(allocator, &.{ K, N }, rng, -0.5, 0.5);
        defer b.deinit(allocator);
        const bias = try Mat.randUniform(allocator, &.{N}, rng, -0.5, 0.5);
        defer bias.deinit(allocator);
        const c_cpu = try Mat.zeros(allocator, &.{ M, N });
        defer c_cpu.deinit(allocator);

        cpu_gemm.gemm(f32, c_cpu, a, b, null);
        for (0..M) |i| for (0..N) |j| {
            c_cpu.at2(i, j).* = @max(0.0, c_cpu.get2(i, j) + bias.data[j]);
        };

        var arena = try GpuArena.initWithBackend(&gpu, 8 * 1024 * 1024, .compute);
        defer arena.deinit();
        const ga = try arena.allocFloats(M * K);
        const gb = try arena.allocFloats(K * N);
        const gbias = try arena.allocFloats(N);
        const gc = try arena.allocFloats(M * N);
        ga.upload(a.data);
        gb.upload(b.data);
        gbias.upload(bias.data);

        try gpu.beginBatch();
        try gpu.cmdGemmFused(gc, ga, gb, gbias, M, N, K, K, 1, N, 1, N, false, 0, 0, 0, .bias_relu);
        try gpu.flush();

        const c_gpu = try Mat.alloc(allocator, &.{ M, N });
        defer c_gpu.deinit(allocator);
        gc.download(c_gpu.data);
        for (c_cpu.data, c_gpu.data) |exp, got| try std.testing.expectApproxEqAbs(exp, got, 1e-3);
    }

    // 2) Mixed-precision packed FP16 storage -> FP32 accumulation GEMM (256 x 256)
    {
        const N = 256;
        const a = try Mat.randUniform(allocator, &.{ N, N }, rng, -0.5, 0.5);
        defer a.deinit(allocator);
        const b = try Mat.randUniform(allocator, &.{ N, N }, rng, -0.5, 0.5);
        defer b.deinit(allocator);
        const c_cpu = try Mat.zeros(allocator, &.{ N, N });
        defer c_cpu.deinit(allocator);
        cpu_gemm.gemm(f32, c_cpu, a, b, null);

        // Allocate half the bytes for f16 buffers!
        var ga = try gpu.allocBufferBytes(N * N * @sizeOf(f16), .compute);
        defer gpu.freeBuffer(&ga);
        var gb = try gpu.allocBufferBytes(N * N * @sizeOf(f16), .compute);
        defer gpu.freeBuffer(&gb);
        var gc = try gpu.allocBuffer(N * N);
        defer gpu.freeBuffer(&gc);
        ga.uploadF16FromF32(a.data);
        gb.uploadF16FromF32(b.data);

        try gpu.gemmF16Device(gc, ga, gb, N, N, N, N, 1, N, 1, N, false);
        const c_gpu = try Mat.alloc(allocator, &.{ N, N });
        defer c_gpu.deinit(allocator);
        gc.download(c_gpu.data);

        for (c_cpu.data, c_gpu.data) |exp, got| try std.testing.expectApproxEqAbs(exp, got, 1e-2);
    }
}

test "GpuBuffer upload/download and GpuArena bump allocation (skips without Vulkan)" {
    var gpu = VulkanBackend.init(false) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer gpu.deinit();
    try std.testing.expect(gpu.deviceName().len > 0);

    var buf = try gpu.allocBuffer(8);
    defer gpu.freeBuffer(&buf);
    const src = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    buf.upload(&src);
    var dst: [8]f32 = undefined;
    buf.download(&dst);
    try std.testing.expectEqualSlices(f32, &src, &dst);

    var arena = try GpuArena.initWithBackend(&gpu, 4096, .compute);
    defer arena.deinit();
    const s0 = try arena.allocFloats(8);
    s0.upload(&[_]f32{ 10, 20, 30, 40, 50, 60, 70, 80 });
    try std.testing.expectEqual(@as(f32, 30), s0.hostSlice()[2]);
    _ = try arena.allocU32(4);
    try std.testing.expectError(error.GpuArenaOutOfMemory, arena.allocFloats(4096));
    arena.reset();
    const s1 = try arena.allocFloats(8);
    try std.testing.expectEqual(s0.byte_offset, s1.byte_offset);
}

test "GPU elemwise kernels match CPU scalar loops (skips without Vulkan)" {
    var gpu = VulkanBackend.init(false) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer gpu.deinit();

    var a = try gpu.allocBuffer(16);
    defer gpu.freeBuffer(&a);
    var b = try gpu.allocBuffer(16);
    defer gpu.freeBuffer(&b);
    var c = try gpu.allocBuffer(16);
    defer gpu.freeBuffer(&c);

    const av = [_]f32{ 0.5, -1.5, 2, 3, -4, 5, 6, -7, 8, 9, -10, 11, 12, 13, -14, 15 };
    var bv: [16]f32 = undefined;
    for (&bv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 2.0;
    a.upload(&av);
    b.upload(&bv);

    var got: [16]f32 = undefined;
    try gpu.elemwiseDevice(c, a, b, 16, .add, 0);
    c.download(&got);
    for (av, bv, got) |x, y, z| try std.testing.expectApproxEqAbs(x + y, z, 1e-6);

    try gpu.elemwiseDevice(c, a, b, 16, .mul, 0);
    c.download(&got);
    for (av, bv, got) |x, y, z| try std.testing.expectApproxEqAbs(x * y, z, 1e-6);

    try gpu.elemwiseDevice(c, a, b, 16, .sub, 0);
    c.download(&got);
    for (av, bv, got) |x, y, z| try std.testing.expectApproxEqAbs(x - y, z, 1e-6);

    try gpu.elemwiseDevice(c, a, b, 16, .relu, 0);
    c.download(&got);
    for (av, got) |x, z| try std.testing.expectApproxEqAbs(@max(x, 0), z, 1e-6);

    try gpu.elemwiseDevice(c, a, b, 16, .tanh, 0);
    c.download(&got);
    for (av, got) |x, z| try std.testing.expectApproxEqAbs(std.math.tanh(x), z, 1e-5);

    try gpu.elemwiseDevice(c, a, b, 16, .scale, 2.5);
    c.download(&got);
    for (av, got) |x, z| try std.testing.expectApproxEqAbs(x * 2.5, z, 1e-6);
}

test "gemmDevice agrees with CPU gemm including transpose strides (skips without Vulkan)" {
    var gpu = VulkanBackend.init(false) catch |err| {
        if (err == error.VulkanNotAvailable or err == error.NoVulkanDevice or err == error.NoComputeGpuFound) return;
        return err;
    };
    defer gpu.deinit();

    const allocator = std.testing.allocator;
    const cpu_gemm = @import("../core/gemm.zig");
    const M = 17;
    const K = 23;
    const N = 9;

    var prng_a = std.Random.DefaultPrng.init(1);
    var prng_b = std.Random.DefaultPrng.init(2);
    var a = try Mat.randUniform(allocator, &.{ M, K }, prng_a.random(), -0.5, 0.5);
    defer a.deinit(allocator);
    var b = try Mat.randUniform(allocator, &.{ K, N }, prng_b.random(), -0.5, 0.5);
    defer b.deinit(allocator);
    var c_cpu = try Mat.zeros(allocator, &.{ M, N });
    defer c_cpu.deinit(allocator);
    cpu_gemm.gemm(f32, c_cpu, a, b, null);

    var ga = try gpu.allocBuffer(M * K);
    defer gpu.freeBuffer(&ga);
    var gb = try gpu.allocBuffer(K * N);
    defer gpu.freeBuffer(&gb);
    var gc = try gpu.allocBuffer(M * N);
    defer gpu.freeBuffer(&gc);
    ga.upload(a.data);
    gb.upload(b.data);
    try gpu.gemmDevice(gc, ga, gb, M, N, K, K, 1, N, 1, N, false);

    var c_gpu = try Mat.zeros(allocator, &.{ M, N });
    defer c_gpu.deinit(allocator);
    gc.download(c_gpu.data);
    for (c_cpu.data, c_gpu.data) |exp, got| try std.testing.expectApproxEqAbs(exp, got, 1e-3);
}
