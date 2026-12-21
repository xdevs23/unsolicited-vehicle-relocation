// SPDX-License-Identifier: MIT

use std::fmt;

use crate::capabilities::{GpuFeatureFlags, QueueRole};
use crate::gpl::{PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle};
use crate::pipeline::ShaderStage;
use crate::pipeline_enums::{PixelFormat, PrimitiveTopology};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GfxActorRole {
    Memory,
    PipelineTable,
    CompletionTracker,
    CompletionDriver,
    Queue(QueueRole),
}

impl fmt::Display for GfxActorRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Memory => f.write_str("memory"),
            Self::PipelineTable => f.write_str("pipeline table"),
            Self::CompletionTracker => f.write_str("completion tracker"),
            Self::CompletionDriver => f.write_str("completion driver"),
            Self::Queue(role) => write!(f, "{role:?} queue"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GfxOperation {
    CreateInstance,
    EnumerateDevices,
    CreateDevice,
    QuerySurface,
    CreateSurface,
    CreateSwapchain,
    RecreateSwapchain,
    AcquireNextImage,
    QueuePresent,
    ProbePipelineCache,
    WaitIdle,
    AllocateMemory,
    MapMemory,
    FlushMemory,
    CreateBuffer,
    BindBufferMemory,
    CreateImage,
    CreateImageView,
    CreateSampler,
    BindImageMemory,
    CreateSemaphore,
    ExportSemaphoreFd,
    CreateCommandPool,
    RecordCommands,
    SubmitQueue,
    InitCompletionDriver,
    WakeCompletionDriver,
    CreateDescriptorPool,
    AllocateDescriptorSets,
    CreateDescriptorSetLayout,
    CreatePipelineLayout,
    CreatePipelineCache,
    MergePipelineCaches,
    CreateShaderModule,
    CreateGraphicsPipelineLibrary,
    LinkGraphicsPipeline,
    CreateGraphicsPipeline,
    CreateComputePipeline,
    ExportPipelineCache,
    ImportPipelineCache,
}

impl fmt::Display for GfxOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::CreateInstance => "create graphics instance",
            Self::EnumerateDevices => "enumerate physical devices",
            Self::CreateDevice => "create logical device",
            Self::QuerySurface => "query presentation surface",
            Self::CreateSurface => "create presentation surface",
            Self::CreateSwapchain => "create swapchain",
            Self::RecreateSwapchain => "recreate swapchain",
            Self::AcquireNextImage => "acquire next swapchain image",
            Self::QueuePresent => "present swapchain image",
            Self::ProbePipelineCache => "probe pipeline cache",
            Self::WaitIdle => "wait for device idle",
            Self::AllocateMemory => "allocate device memory",
            Self::MapMemory => "map device memory",
            Self::FlushMemory => "flush mapped memory range",
            Self::CreateBuffer => "create buffer",
            Self::BindBufferMemory => "bind buffer memory",
            Self::CreateImage => "create image",
            Self::CreateImageView => "create image view",
            Self::CreateSampler => "create sampler",
            Self::BindImageMemory => "bind image memory",
            Self::CreateSemaphore => "create semaphore",
            Self::ExportSemaphoreFd => "export semaphore sync fd",
            Self::CreateCommandPool => "create command pool",
            Self::RecordCommands => "record command buffer",
            Self::SubmitQueue => "submit command buffer to queue",
            Self::InitCompletionDriver => "initialize completion driver",
            Self::WakeCompletionDriver => "wake completion driver",
            Self::CreateDescriptorPool => "create descriptor pool",
            Self::AllocateDescriptorSets => "allocate descriptor sets",
            Self::CreateDescriptorSetLayout => "create descriptor set layout",
            Self::CreatePipelineLayout => "create pipeline layout",
            Self::CreatePipelineCache => "create pipeline cache",
            Self::MergePipelineCaches => "merge pipeline caches",
            Self::CreateShaderModule => "create shader module",
            Self::CreateGraphicsPipelineLibrary => "create graphics pipeline library",
            Self::LinkGraphicsPipeline => "link graphics pipeline from libraries",
            Self::CreateGraphicsPipeline => "create monolithic graphics pipeline",
            Self::CreateComputePipeline => "create compute pipeline",
            Self::ExportPipelineCache => "export pipeline cache",
            Self::ImportPipelineCache => "import pipeline cache",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DriverStatus {
    OutOfHostMemory,
    OutOfDeviceMemory,
    DeviceLost,
    SurfaceLost,
    OutOfDate,
    InitializationFailed,
    ExtensionNotPresent,
    FeatureNotPresent,
    IncompatibleDriver,
    TooManyObjects,
    FormatNotSupported,
    NativeWindowInUse,
    Unrecognized(i32),
}

impl fmt::Display for DriverStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfHostMemory => f.write_str("out of host memory"),
            Self::OutOfDeviceMemory => f.write_str("out of device memory"),
            Self::DeviceLost => f.write_str("device lost"),
            Self::SurfaceLost => f.write_str("surface lost"),
            Self::OutOfDate => f.write_str("swapchain out of date"),
            Self::InitializationFailed => f.write_str("initialization failed"),
            Self::ExtensionNotPresent => f.write_str("extension not present"),
            Self::FeatureNotPresent => f.write_str("feature not present"),
            Self::IncompatibleDriver => f.write_str("incompatible driver"),
            Self::TooManyObjects => f.write_str("too many objects"),
            Self::FormatNotSupported => f.write_str("format not supported"),
            Self::NativeWindowInUse => f.write_str("native window already in use"),
            Self::Unrecognized(code) => write!(f, "unrecognized driver status ({code})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentationFailureKind {
    SurfaceUnsupported,
    NoCompatibleFormat,
    NoPresentCapableQueue,
    UnsupportedWindowHandle,
    UnsupportedCompositeAlpha,
    UnsupportedImageUsage,
    InvalidExtent,
}

impl fmt::Display for PresentationFailureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::SurfaceUnsupported => "presentation surface extension is unavailable",
            Self::NoCompatibleFormat => "presentation surface exposes no compatible pixel format",
            Self::NoPresentCapableQueue => "graphics queue does not support surface presentation",
            Self::UnsupportedWindowHandle => "window handle type is not supported by this backend",
            Self::UnsupportedCompositeAlpha => {
                "presentation surface exposes no supported composite alpha mode"
            }
            Self::UnsupportedImageUsage => {
                "presentation surface does not support color attachment image usage"
            }
            Self::InvalidExtent => "presentation surface extent must have non-zero dimensions",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeFailureKind {
    NoPhysicalDevice,
    NoCompatibleDevice,
    LoaderVersionUnsupported,
    DriverQueryFailed,
    BudgetQueryUnsupported,
}

impl fmt::Display for ProbeFailureKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::NoPhysicalDevice => "capability probe found no physical graphics device",
            Self::NoCompatibleDevice => "capability probe found no compatible graphics device",
            Self::LoaderVersionUnsupported => "graphics loader API version is unsupported",
            Self::DriverQueryFailed => "graphics driver capability query failed",
            Self::BudgetQueryUnsupported => {
                "graphics device does not support memory budget queries"
            }
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineErrorKind {
    EmptyStageMask,
    InvalidSampleCount {
        sample_count: u32,
    },
    UnsupportedFormat {
        format: PixelFormat,
    },
    UnsupportedTopology {
        topology: PrimitiveTopology,
    },
    UnsupportedShaderStage {
        stage: ShaderStage,
    },
    UnsupportedFeature {
        feature: GpuFeatureFlags,
    },
    UnsupportedSubgroupRequirement,
    UnsupportedVertexInput,
    IncompatibleBindings {
        set: u32,
        binding: u32,
    },
    StageMismatch {
        expected: ShaderStage,
        actual: ShaderStage,
    },
    GraphicsPipelineLibraryUnavailable,
    DynamicRenderingUnavailable,
    InvalidEntryPoint,
    EmptyShaderBytecode,
    EmptyLibraryList,
    MissingRequiredStage {
        stage: ShaderStage,
    },
    ShaderCompilationFailed {
        stage: ShaderStage,
    },
    InvalidPipelineLayoutHandle {
        handle: PipelineLayoutHandle,
    },
    InvalidPipelineLibraryHandle {
        handle: PipelineLibraryHandle,
    },
    InvalidPipelineHandle {
        handle: PipelineHandle,
    },
    TooManyDescriptorSets {
        set_index: u32,
    },
    InvalidVariableDescriptorBinding {
        set: u32,
        binding: u32,
        max_count: u32,
    },
    PushConstantSizeOutOfRange {
        bytes: u32,
    },
    CacheSerializationFailed,
}

impl fmt::Display for PipelineErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyStageMask => {
                f.write_str("pipeline state must include at least one shader stage")
            }
            Self::InvalidSampleCount { sample_count } => {
                write!(f, "invalid pipeline sample count: {sample_count}")
            }
            Self::UnsupportedFormat { format } => {
                write!(f, "unsupported pixel format {format}")
            }
            Self::UnsupportedTopology { topology } => {
                write!(f, "unsupported primitive topology {topology}")
            }
            Self::UnsupportedShaderStage { stage } => {
                write!(f, "unsupported shader stage: {stage}")
            }
            Self::UnsupportedFeature { feature } => {
                write!(f, "pipeline requires unsupported device feature: {feature}")
            }
            Self::UnsupportedSubgroupRequirement => {
                f.write_str("shader subgroup requirement is unsupported by this device")
            }
            Self::UnsupportedVertexInput => {
                f.write_str("vertex input layout is invalid or unsupported")
            }
            Self::IncompatibleBindings { set, binding } => {
                write!(
                    f,
                    "incompatible descriptor bindings at set {set} binding {binding}"
                )
            }
            Self::StageMismatch { expected, actual } => {
                write!(
                    f,
                    "shader stage mismatch: expected {expected}, got {actual}"
                )
            }
            Self::GraphicsPipelineLibraryUnavailable => {
                f.write_str("graphics pipeline library extension is unavailable on this device")
            }
            Self::DynamicRenderingUnavailable => {
                f.write_str("dynamic rendering feature is unavailable on this device")
            }
            Self::InvalidEntryPoint => {
                f.write_str("shader entry point name is empty or contains interior NUL")
            }
            Self::EmptyShaderBytecode => f.write_str("compiled shader SPIR-V payload is empty"),
            Self::EmptyLibraryList => {
                f.write_str("graphics pipeline link requires at least one pipeline library")
            }
            Self::MissingRequiredStage { stage } => {
                write!(f, "missing required {stage} shader stage")
            }
            Self::ShaderCompilationFailed { stage } => {
                write!(f, "failed to compile {stage} shader stage to SPIR-V")
            }
            Self::InvalidPipelineLayoutHandle { handle } => {
                write!(f, "invalid pipeline layout handle: {handle}")
            }
            Self::InvalidPipelineLibraryHandle { handle } => {
                write!(f, "invalid pipeline library handle: {handle}")
            }
            Self::InvalidPipelineHandle { handle } => {
                write!(f, "invalid pipeline handle: {handle}")
            }
            Self::TooManyDescriptorSets { set_index } => {
                write!(
                    f,
                    "descriptor set index {set_index} exceeds supported layout limit"
                )
            }
            Self::InvalidVariableDescriptorBinding {
                set,
                binding,
                max_count,
            } => {
                write!(
                    f,
                    "invalid variable descriptor binding at set {set} binding {binding} (max_count={max_count})"
                )
            }
            Self::PushConstantSizeOutOfRange { bytes } => {
                write!(f, "push constant size {bytes} bytes is invalid")
            }
            Self::CacheSerializationFailed => {
                f.write_str("pipeline cache serialization or persistence failed")
            }
        }
    }
}
