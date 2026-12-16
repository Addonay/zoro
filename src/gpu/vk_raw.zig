//! Minimal, zero-C-header Vulkan 1.x Compute ABI declarations.
//! Follows `zui/src/gpu/backends/vulkan/sdk.zig` patterns:
//! - Resolves device functions via `vkGetDeviceProcAddr` (skips ICD loader trampoline).
//! - Supports `vkCmdPipelineBarrier`, `vkResetDescriptorPool`, `vkCreatePipelineCache`,
//!   and `HOST_CACHED` memory preference.

const std = @import("std");

pub const Flags = u32;
pub const DeviceSize = u64;
pub const Bool32 = u32;
pub const Result = i32;

pub const SUCCESS: Result = 0;

// Dispatchable handles
pub const Instance = ?*opaque {};
pub const PhysicalDevice = ?*opaque {};
pub const Device = ?*opaque {};
pub const Queue = ?*opaque {};
pub const CommandBuffer = ?*opaque {};

// Non-dispatchable handles (always u64)
pub const Buffer = u64;
pub const DeviceMemory = u64;
pub const ShaderModule = u64;
pub const DescriptorSetLayout = u64;
pub const PipelineLayout = u64;
pub const Pipeline = u64;
pub const PipelineCache = u64;
pub const DescriptorPool = u64;
pub const DescriptorSet = u64;
pub const CommandPool = u64;
pub const Fence = u64;

pub const NULL_HANDLE: u64 = 0;

// Structure types
pub const STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub const STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

// Flags & enums
pub const QUEUE_COMPUTE_BIT: Flags = 0x00000002;
pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

pub const BUFFER_USAGE_TRANSFER_SRC_BIT: Flags = 0x00000001;
pub const BUFFER_USAGE_TRANSFER_DST_BIT: Flags = 0x00000002;
pub const BUFFER_USAGE_STORAGE_BUFFER_BIT: Flags = 0x00000020;

pub const SHARING_MODE_EXCLUSIVE: u32 = 0;

pub const MEMORY_PROPERTY_DEVICE_LOCAL_BIT: Flags = 0x00000001;
pub const MEMORY_PROPERTY_HOST_VISIBLE_BIT: Flags = 0x00000002;
pub const MEMORY_PROPERTY_HOST_COHERENT_BIT: Flags = 0x00000004;
pub const MEMORY_PROPERTY_HOST_CACHED_BIT: Flags = 0x00000008;

pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const SHADER_STAGE_COMPUTE_BIT: Flags = 0x00000020;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: Flags = 0x00000002;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: Flags = 0x00000001;
pub const PIPELINE_STAGE_COMPUTE_SHADER_BIT: Flags = 0x00000800;
pub const ACCESS_SHADER_READ_BIT: Flags = 0x00000020;
pub const ACCESS_SHADER_WRITE_BIT: Flags = 0x00000040;
pub const WHOLE_SIZE: DeviceSize = ~@as(DeviceSize, 0);

pub const ApplicationInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = (1 << 22) | (1 << 12),
};

pub const InstanceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    pApplicationInfo: ?*const ApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

pub const PhysicalDeviceProperties = extern struct {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: u32,
    deviceName: [256]u8,
    pipelineCacheUUID: [16]u8,
    _padding: [824 - (5 * 4 + 256 + 16)]u8,
};

pub const Extent3D = extern struct { width: u32, height: u32, depth: u32 };

pub const QueueFamilyProperties = extern struct {
    queueFlags: Flags,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: Extent3D,
};

pub const MemoryType = extern struct { propertyFlags: Flags, heapIndex: u32 };
pub const MemoryHeap = extern struct { size: DeviceSize, flags: Flags };

pub const PhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32,
    memoryTypes: [32]MemoryType,
    memoryHeapCount: u32,
    memoryHeaps: [16]MemoryHeap,
};

pub const DeviceQueueCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: [*]const f32,
};

pub const DeviceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: [*]const DeviceQueueCreateInfo,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const anyopaque = null,
};

pub const BufferCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    size: DeviceSize,
    usage: Flags,
    sharingMode: u32 = SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

pub const MemoryRequirements = extern struct {
    size: DeviceSize,
    alignment: DeviceSize,
    memoryTypeBits: u32,
};

pub const MemoryAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: DeviceSize,
    memoryTypeIndex: u32,
};

pub const ShaderModuleCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    codeSize: usize,
    pCode: [*]const u32,
};

pub const PipelineCacheCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    initialDataSize: usize = 0,
    pInitialData: ?*const anyopaque = null,
};

pub const DescriptorSetLayoutBinding = extern struct {
    binding: u32,
    descriptorType: u32,
    descriptorCount: u32,
    stageFlags: Flags,
    pImmutableSamplers: ?*const anyopaque = null,
};

pub const DescriptorSetLayoutCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    bindingCount: u32,
    pBindings: [*]const DescriptorSetLayoutBinding,
};

pub const PushConstantRange = extern struct {
    stageFlags: Flags,
    offset: u32,
    size: u32,
};

pub const PipelineLayoutCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    setLayoutCount: u32,
    pSetLayouts: [*]const DescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: ?[*]const PushConstantRange = null,
};

pub const PipelineShaderStageCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    stage: Flags,
    module: ShaderModule,
    pName: [*:0]const u8,
    pSpecializationInfo: ?*const anyopaque = null,
};

pub const ComputePipelineCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    stage: PipelineShaderStageCreateInfo,
    layout: PipelineLayout,
    basePipelineHandle: Pipeline = NULL_HANDLE,
    basePipelineIndex: i32 = -1,
};

pub const DescriptorPoolSize = extern struct { type: u32, descriptorCount: u32 };

pub const DescriptorPoolCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    maxSets: u32,
    poolSizeCount: u32,
    pPoolSizes: [*]const DescriptorPoolSize,
};

pub const DescriptorSetAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    descriptorPool: DescriptorPool,
    descriptorSetCount: u32,
    pSetLayouts: [*]const DescriptorSetLayout,
};

pub const DescriptorBufferInfo = extern struct {
    buffer: Buffer,
    offset: DeviceSize,
    range: DeviceSize,
};

pub const WriteDescriptorSet = extern struct {
    sType: u32 = STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    pNext: ?*const anyopaque = null,
    dstSet: DescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32 = 0,
    descriptorCount: u32,
    descriptorType: u32,
    pImageInfo: ?*const anyopaque = null,
    pBufferInfo: ?[*]const DescriptorBufferInfo = null,
    pTexelBufferView: ?*const anyopaque = null,
};

pub const CommandPoolCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    queueFamilyIndex: u32,
};

pub const CommandBufferAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: CommandPool,
    level: u32,
    commandBufferCount: u32,
};

pub const CommandBufferBeginInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    pInheritanceInfo: ?*const anyopaque = null,
};

pub const MemoryBarrier = extern struct {
    sType: u32 = STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: Flags,
    dstAccessMask: Flags,
};

pub const SubmitInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?*const anyopaque = null,
    pWaitDstStageMask: ?*const Flags = null,
    commandBufferCount: u32,
    pCommandBuffers: [*]const CommandBuffer,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?*const anyopaque = null,
};

pub const FenceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_FENCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
};

pub const PfnVoid = *const fn () callconv(.c) void;
pub const PfnGetInstanceProcAddr = *const fn (Instance, [*:0]const u8) callconv(.c) ?PfnVoid;
pub const PfnGetDeviceProcAddr = *const fn (Device, [*:0]const u8) callconv(.c) ?PfnVoid;

pub const InstanceFns = struct {
    lib: std.DynLib,
    getInstanceProcAddr: PfnGetInstanceProcAddr,
    getDeviceProcAddr: PfnGetDeviceProcAddr,
    createInstance: *const fn (*const InstanceCreateInfo, ?*const anyopaque, *Instance) callconv(.c) Result,
    destroyInstance: *const fn (Instance, ?*const anyopaque) callconv(.c) void,
    enumeratePhysicalDevices: *const fn (Instance, *u32, ?[*]PhysicalDevice) callconv(.c) Result,
    getPhysicalDeviceProperties: *const fn (PhysicalDevice, *PhysicalDeviceProperties) callconv(.c) void,
    getPhysicalDeviceMemoryProperties: *const fn (PhysicalDevice, *PhysicalDeviceMemoryProperties) callconv(.c) void,
    getPhysicalDeviceQueueFamilyProperties: *const fn (PhysicalDevice, *u32, ?[*]QueueFamilyProperties) callconv(.c) void,
    createDevice: *const fn (PhysicalDevice, *const DeviceCreateInfo, ?*const anyopaque, *Device) callconv(.c) Result,

    pub fn load() !InstanceFns {
        var lib = std.DynLib.open("libvulkan.so.1") catch
            std.DynLib.open("libvulkan.so") catch
            return error.VulkanNotAvailable;
        errdefer lib.close();

        const gipa = lib.lookup(PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return error.VulkanSymbolMissing;
        const gdpa = lib.lookup(PfnGetDeviceProcAddr, "vkGetDeviceProcAddr") orelse return error.VulkanSymbolMissing;
        const create_inst = lib.lookup(@FieldType(InstanceFns, "createInstance"), "vkCreateInstance") orelse return error.VulkanSymbolMissing;

        return .{
            .lib = lib,
            .getInstanceProcAddr = gipa,
            .getDeviceProcAddr = gdpa,
            .createInstance = create_inst,
            .destroyInstance = undefined,
            .enumeratePhysicalDevices = undefined,
            .getPhysicalDeviceProperties = undefined,
            .getPhysicalDeviceMemoryProperties = undefined,
            .getPhysicalDeviceQueueFamilyProperties = undefined,
            .createDevice = undefined,
        };
    }

    pub fn resolveInstance(self: *InstanceFns, inst: Instance) !void {
        self.destroyInstance = try resolveInst(self.getInstanceProcAddr, inst, "vkDestroyInstance", @FieldType(InstanceFns, "destroyInstance"));
        self.enumeratePhysicalDevices = try resolveInst(self.getInstanceProcAddr, inst, "vkEnumeratePhysicalDevices", @FieldType(InstanceFns, "enumeratePhysicalDevices"));
        self.getPhysicalDeviceProperties = try resolveInst(self.getInstanceProcAddr, inst, "vkGetPhysicalDeviceProperties", @FieldType(InstanceFns, "getPhysicalDeviceProperties"));
        self.getPhysicalDeviceMemoryProperties = try resolveInst(self.getInstanceProcAddr, inst, "vkGetPhysicalDeviceMemoryProperties", @FieldType(InstanceFns, "getPhysicalDeviceMemoryProperties"));
        self.getPhysicalDeviceQueueFamilyProperties = try resolveInst(self.getInstanceProcAddr, inst, "vkGetPhysicalDeviceQueueFamilyProperties", @FieldType(InstanceFns, "getPhysicalDeviceQueueFamilyProperties"));
        self.createDevice = try resolveInst(self.getInstanceProcAddr, inst, "vkCreateDevice", @FieldType(InstanceFns, "createDevice"));
    }

    pub fn close(self: *InstanceFns) void {
        self.lib.close();
    }
};

/// Device-level dispatch table resolved directly via `vkGetDeviceProcAddr` (zero loader indirection).
pub const DeviceFns = struct {
    destroyDevice: *const fn (Device, ?*const anyopaque) callconv(.c) void,
    getDeviceQueue: *const fn (Device, u32, u32, *Queue) callconv(.c) void,
    createBuffer: *const fn (Device, *const BufferCreateInfo, ?*const anyopaque, *Buffer) callconv(.c) Result,
    destroyBuffer: *const fn (Device, Buffer, ?*const anyopaque) callconv(.c) void,
    getBufferMemoryRequirements: *const fn (Device, Buffer, *MemoryRequirements) callconv(.c) void,
    allocateMemory: *const fn (Device, *const MemoryAllocateInfo, ?*const anyopaque, *DeviceMemory) callconv(.c) Result,
    freeMemory: *const fn (Device, DeviceMemory, ?*const anyopaque) callconv(.c) void,
    bindBufferMemory: *const fn (Device, Buffer, DeviceMemory, DeviceSize) callconv(.c) Result,
    mapMemory: *const fn (Device, DeviceMemory, DeviceSize, DeviceSize, Flags, *?*anyopaque) callconv(.c) Result,
    unmapMemory: *const fn (Device, DeviceMemory) callconv(.c) void,
    createShaderModule: *const fn (Device, *const ShaderModuleCreateInfo, ?*const anyopaque, *ShaderModule) callconv(.c) Result,
    destroyShaderModule: *const fn (Device, ShaderModule, ?*const anyopaque) callconv(.c) void,
    createPipelineCache: *const fn (Device, *const PipelineCacheCreateInfo, ?*const anyopaque, *PipelineCache) callconv(.c) Result,
    destroyPipelineCache: *const fn (Device, PipelineCache, ?*const anyopaque) callconv(.c) void,
    createDescriptorSetLayout: *const fn (Device, *const DescriptorSetLayoutCreateInfo, ?*const anyopaque, *DescriptorSetLayout) callconv(.c) Result,
    destroyDescriptorSetLayout: *const fn (Device, DescriptorSetLayout, ?*const anyopaque) callconv(.c) void,
    createPipelineLayout: *const fn (Device, *const PipelineLayoutCreateInfo, ?*const anyopaque, *PipelineLayout) callconv(.c) Result,
    destroyPipelineLayout: *const fn (Device, PipelineLayout, ?*const anyopaque) callconv(.c) void,
    createComputePipelines: *const fn (Device, PipelineCache, u32, [*]const ComputePipelineCreateInfo, ?*const anyopaque, [*]Pipeline) callconv(.c) Result,
    destroyPipeline: *const fn (Device, Pipeline, ?*const anyopaque) callconv(.c) void,
    createDescriptorPool: *const fn (Device, *const DescriptorPoolCreateInfo, ?*const anyopaque, *DescriptorPool) callconv(.c) Result,
    destroyDescriptorPool: *const fn (Device, DescriptorPool, ?*const anyopaque) callconv(.c) void,
    resetDescriptorPool: *const fn (Device, DescriptorPool, Flags) callconv(.c) Result,
    allocateDescriptorSets: *const fn (Device, *const DescriptorSetAllocateInfo, [*]DescriptorSet) callconv(.c) Result,
    updateDescriptorSets: *const fn (Device, u32, [*]const WriteDescriptorSet, u32, ?*const anyopaque) callconv(.c) void,
    createCommandPool: *const fn (Device, *const CommandPoolCreateInfo, ?*const anyopaque, *CommandPool) callconv(.c) Result,
    destroyCommandPool: *const fn (Device, CommandPool, ?*const anyopaque) callconv(.c) void,
    allocateCommandBuffers: *const fn (Device, *const CommandBufferAllocateInfo, [*]CommandBuffer) callconv(.c) Result,
    resetCommandBuffer: *const fn (CommandBuffer, Flags) callconv(.c) Result,
    beginCommandBuffer: *const fn (CommandBuffer, *const CommandBufferBeginInfo) callconv(.c) Result,
    endCommandBuffer: *const fn (CommandBuffer) callconv(.c) Result,
    cmdBindPipeline: *const fn (CommandBuffer, u32, Pipeline) callconv(.c) void,
    cmdBindDescriptorSets: *const fn (CommandBuffer, u32, PipelineLayout, u32, u32, [*]const DescriptorSet, u32, ?[*]const u32) callconv(.c) void,
    cmdPushConstants: *const fn (CommandBuffer, PipelineLayout, Flags, u32, u32, *const anyopaque) callconv(.c) void,
    cmdPipelineBarrier: *const fn (CommandBuffer, Flags, Flags, Flags, u32, ?[*]const MemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void,
    cmdDispatch: *const fn (CommandBuffer, u32, u32, u32) callconv(.c) void,
    createFence: *const fn (Device, *const FenceCreateInfo, ?*const anyopaque, *Fence) callconv(.c) Result,
    destroyFence: *const fn (Device, Fence, ?*const anyopaque) callconv(.c) void,
    resetFences: *const fn (Device, u32, [*]const Fence) callconv(.c) Result,
    waitForFences: *const fn (Device, u32, [*]const Fence, Bool32, u64) callconv(.c) Result,
    queueSubmit: *const fn (Queue, u32, [*]const SubmitInfo, Fence) callconv(.c) Result,
    queueWaitIdle: *const fn (Queue) callconv(.c) Result,

    pub fn load(gdpa: PfnGetDeviceProcAddr, dev: Device) !DeviceFns {
        return .{
            .destroyDevice = try resolveDev(gdpa, dev, "vkDestroyDevice", @FieldType(DeviceFns, "destroyDevice")),
            .getDeviceQueue = try resolveDev(gdpa, dev, "vkGetDeviceQueue", @FieldType(DeviceFns, "getDeviceQueue")),
            .createBuffer = try resolveDev(gdpa, dev, "vkCreateBuffer", @FieldType(DeviceFns, "createBuffer")),
            .destroyBuffer = try resolveDev(gdpa, dev, "vkDestroyBuffer", @FieldType(DeviceFns, "destroyBuffer")),
            .getBufferMemoryRequirements = try resolveDev(gdpa, dev, "vkGetBufferMemoryRequirements", @FieldType(DeviceFns, "getBufferMemoryRequirements")),
            .allocateMemory = try resolveDev(gdpa, dev, "vkAllocateMemory", @FieldType(DeviceFns, "allocateMemory")),
            .freeMemory = try resolveDev(gdpa, dev, "vkFreeMemory", @FieldType(DeviceFns, "freeMemory")),
            .bindBufferMemory = try resolveDev(gdpa, dev, "vkBindBufferMemory", @FieldType(DeviceFns, "bindBufferMemory")),
            .mapMemory = try resolveDev(gdpa, dev, "vkMapMemory", @FieldType(DeviceFns, "mapMemory")),
            .unmapMemory = try resolveDev(gdpa, dev, "vkUnmapMemory", @FieldType(DeviceFns, "unmapMemory")),
            .createShaderModule = try resolveDev(gdpa, dev, "vkCreateShaderModule", @FieldType(DeviceFns, "createShaderModule")),
            .destroyShaderModule = try resolveDev(gdpa, dev, "vkDestroyShaderModule", @FieldType(DeviceFns, "destroyShaderModule")),
            .createPipelineCache = try resolveDev(gdpa, dev, "vkCreatePipelineCache", @FieldType(DeviceFns, "createPipelineCache")),
            .destroyPipelineCache = try resolveDev(gdpa, dev, "vkDestroyPipelineCache", @FieldType(DeviceFns, "destroyPipelineCache")),
            .createDescriptorSetLayout = try resolveDev(gdpa, dev, "vkCreateDescriptorSetLayout", @FieldType(DeviceFns, "createDescriptorSetLayout")),
            .destroyDescriptorSetLayout = try resolveDev(gdpa, dev, "vkDestroyDescriptorSetLayout", @FieldType(DeviceFns, "destroyDescriptorSetLayout")),
            .createPipelineLayout = try resolveDev(gdpa, dev, "vkCreatePipelineLayout", @FieldType(DeviceFns, "createPipelineLayout")),
            .destroyPipelineLayout = try resolveDev(gdpa, dev, "vkDestroyPipelineLayout", @FieldType(DeviceFns, "destroyPipelineLayout")),
            .createComputePipelines = try resolveDev(gdpa, dev, "vkCreateComputePipelines", @FieldType(DeviceFns, "createComputePipelines")),
            .destroyPipeline = try resolveDev(gdpa, dev, "vkDestroyPipeline", @FieldType(DeviceFns, "destroyPipeline")),
            .createDescriptorPool = try resolveDev(gdpa, dev, "vkCreateDescriptorPool", @FieldType(DeviceFns, "createDescriptorPool")),
            .destroyDescriptorPool = try resolveDev(gdpa, dev, "vkDestroyDescriptorPool", @FieldType(DeviceFns, "destroyDescriptorPool")),
            .resetDescriptorPool = try resolveDev(gdpa, dev, "vkResetDescriptorPool", @FieldType(DeviceFns, "resetDescriptorPool")),
            .allocateDescriptorSets = try resolveDev(gdpa, dev, "vkAllocateDescriptorSets", @FieldType(DeviceFns, "allocateDescriptorSets")),
            .updateDescriptorSets = try resolveDev(gdpa, dev, "vkUpdateDescriptorSets", @FieldType(DeviceFns, "updateDescriptorSets")),
            .createCommandPool = try resolveDev(gdpa, dev, "vkCreateCommandPool", @FieldType(DeviceFns, "createCommandPool")),
            .destroyCommandPool = try resolveDev(gdpa, dev, "vkDestroyCommandPool", @FieldType(DeviceFns, "destroyCommandPool")),
            .allocateCommandBuffers = try resolveDev(gdpa, dev, "vkAllocateCommandBuffers", @FieldType(DeviceFns, "allocateCommandBuffers")),
            .resetCommandBuffer = try resolveDev(gdpa, dev, "vkResetCommandBuffer", @FieldType(DeviceFns, "resetCommandBuffer")),
            .beginCommandBuffer = try resolveDev(gdpa, dev, "vkBeginCommandBuffer", @FieldType(DeviceFns, "beginCommandBuffer")),
            .endCommandBuffer = try resolveDev(gdpa, dev, "vkEndCommandBuffer", @FieldType(DeviceFns, "endCommandBuffer")),
            .cmdBindPipeline = try resolveDev(gdpa, dev, "vkCmdBindPipeline", @FieldType(DeviceFns, "cmdBindPipeline")),
            .cmdBindDescriptorSets = try resolveDev(gdpa, dev, "vkCmdBindDescriptorSets", @FieldType(DeviceFns, "cmdBindDescriptorSets")),
            .cmdPushConstants = try resolveDev(gdpa, dev, "vkCmdPushConstants", @FieldType(DeviceFns, "cmdPushConstants")),
            .cmdPipelineBarrier = try resolveDev(gdpa, dev, "vkCmdPipelineBarrier", @FieldType(DeviceFns, "cmdPipelineBarrier")),
            .cmdDispatch = try resolveDev(gdpa, dev, "vkCmdDispatch", @FieldType(DeviceFns, "cmdDispatch")),
            .createFence = try resolveDev(gdpa, dev, "vkCreateFence", @FieldType(DeviceFns, "createFence")),
            .destroyFence = try resolveDev(gdpa, dev, "vkDestroyFence", @FieldType(DeviceFns, "destroyFence")),
            .resetFences = try resolveDev(gdpa, dev, "vkResetFences", @FieldType(DeviceFns, "resetFences")),
            .waitForFences = try resolveDev(gdpa, dev, "vkWaitForFences", @FieldType(DeviceFns, "waitForFences")),
            .queueSubmit = try resolveDev(gdpa, dev, "vkQueueSubmit", @FieldType(DeviceFns, "queueSubmit")),
            .queueWaitIdle = try resolveDev(gdpa, dev, "vkQueueWaitIdle", @FieldType(DeviceFns, "queueWaitIdle")),
        };
    }
};

fn resolveInst(gipa: PfnGetInstanceProcAddr, inst: Instance, comptime name: [:0]const u8, comptime FnT: type) !FnT {
    const raw = gipa(inst, name) orelse return error.VulkanSymbolMissing;
    return @ptrCast(raw);
}

fn resolveDev(gdpa: PfnGetDeviceProcAddr, dev: Device, comptime name: [:0]const u8, comptime FnT: type) !FnT {
    const raw = gdpa(dev, name) orelse return error.VulkanSymbolMissing;
    return @ptrCast(raw);
}
