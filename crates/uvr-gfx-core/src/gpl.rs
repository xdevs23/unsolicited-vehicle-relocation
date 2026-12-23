// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_registry_core::Capability;

use crate::GraphicsDevice;
use crate::error::GfxError;
pub use crate::heap::{
    ResourceHeapSetHandle, ResourceHeapSlot, ResourceHeapUpdate, SamplerHeapSetHandle,
    SamplerHeapUpdate,
};
use crate::pipeline::{
    ContentDigest, DrawVariantKey, IndexStripCut, InputElementSummary, PipelineBlendSummary,
    PipelineDepthStencilSummary, PipelineRasterizerSummary, PipelineStageMask,
    PipelineStateDescriptor, PipelineTopologyClass, ShaderStage,
};
use crate::pipeline_enums::{PixelFormat, PrimitiveTopology};
use crate::sampler::SamplerDesc;
use crate::sync::SubmissionTicket;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PipelineLayoutHandle(NonZeroU64);

impl PipelineLayoutHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for PipelineLayoutHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pipeline_layout#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PipelineLibraryHandle(NonZeroU64);

impl PipelineLibraryHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for PipelineLibraryHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pipeline_library#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PipelineHandle(NonZeroU64);

impl PipelineHandle {
    #[must_use]
    pub const fn new(value: NonZeroU64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for PipelineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pipeline#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CreatedPipeline {
    pub handle: PipelineHandle,
    pub driver_cache_hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CreatedPipelineLibrary {
    pub handle: PipelineLibraryHandle,
    pub driver_cache_hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DescriptorBindingKind {
    UniformBuffer,
    StorageBuffer,
    SampledTexture,
    StorageTexture,
    Sampler,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImageComponentType {
    Float,
    DepthCompare,
    Uint,
    AtomicUint,
    AtomicUint64,
    Sint,
}

impl ImageComponentType {
    #[must_use]
    pub const fn merge(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Float, Self::Float) => Some(Self::Float),
            (Self::DepthCompare, Self::DepthCompare | Self::Float)
            | (Self::Float, Self::DepthCompare) => Some(Self::DepthCompare),
            (Self::Uint, Self::Uint) => Some(Self::Uint),
            (Self::AtomicUint, Self::AtomicUint | Self::Uint) | (Self::Uint, Self::AtomicUint) => {
                Some(Self::AtomicUint)
            }
            (Self::AtomicUint64, Self::AtomicUint64) => Some(Self::AtomicUint64),
            (Self::Sint, Self::Sint) => Some(Self::Sint),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageViewKind {
    Dim1D,
    Dim1DArray,
    Dim2D,
    Dim2DArray,
    Dim2DMs,
    Dim2DArrayMs,
    Dim3D,
    Cube,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DescriptorBindingShape {
    #[default]
    Fixed,
    VariableUpdateAfterBind {
        max_count: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorBindingSpec {
    pub set: u32,
    pub binding: u32,
    pub kind: DescriptorBindingKind,
    pub count: u32,
    pub stages: PipelineStageMask,
    pub shape: DescriptorBindingShape,
    pub image_component_type: Option<ImageComponentType>,
    pub image_view_kind: Option<ImageViewKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineLayoutDesc {
    pub bindings: Vec<DescriptorBindingSpec>,
    pub push_constant_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledShaderStage {
    pub stage: ShaderStage,
    pub spirv_words: Vec<u32>,
    pub entry_point: String,
    pub required_subgroup_size: Option<u32>,
    pub require_full_subgroups: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineLibraryPart {
    VertexInput {
        input_elements: Vec<InputElementSummary>,
        vertex_strides: Vec<u32>,
        topology_class: PipelineTopologyClass,
        primitive_topology: PrimitiveTopology,
        strip_cut: IndexStripCut,
    },
    PreRasterization {
        vertex: CompiledShaderStage,
        geometry: Option<CompiledShaderStage>,
        rasterizer: PipelineRasterizerSummary,
        topology_class: PipelineTopologyClass,
    },
    FragmentShader {
        fragment: Option<CompiledShaderStage>,
        depth_stencil: PipelineDepthStencilSummary,
        depth_format: PixelFormat,
        sample_count: u32,
        sample_mask: u32,
        alpha_to_coverage_enable: bool,
    },
    FragmentOutput {
        color_formats: Vec<PixelFormat>,
        depth_format: PixelFormat,
        blend: PipelineBlendSummary,
        sample_count: u32,
        sample_mask: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineLinkMode {
    FastLink,
    LinkTimeOptimized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineTier {
    Tier1FastLinked,
    Tier1Monolithic,
    Tier2Optimized,
}

impl fmt::Display for PipelineTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Tier1FastLinked => "tier1_fast_linked",
            Self::Tier1Monolithic => "tier1_monolithic",
            Self::Tier2Optimized => "tier2_optimized",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramePaceSample {
    pub frame_duration_ns: Option<NonZeroU64>,
    pub target_frame_ns: Option<NonZeroU64>,
    pub latest_gpu_ticket: Option<SubmissionTicket>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameOptimizationReport {
    pub headroom_available: bool,
    pub queued_tier2_jobs: u64,
    pub completed_swaps: u64,
    pub retired_handles: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineTimestampSample {
    pub handle: PipelineHandle,
    pub gpu_duration_ns: u64,
    pub invocation_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineResolverConfig {
    pub enable_tier2: bool,
    pub cache_dir: Option<PathBuf>,
    pub async_graphics_compile: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineCacheStats {
    pub gpl_active: bool,
    pub vertex_input_libraries: u64,
    pub pre_raster_libraries: u64,
    pub fragment_shader_libraries: u64,
    pub fragment_output_libraries: u64,
    pub fast_linked_pipelines: u64,
    pub monolithic_pipelines: u64,
    pub compute_pipelines: u64,
    pub cache_hits: u64,
    pub driver_cache_hits: u64,
    pub tier2_promoted: u64,
    pub tier2_swapped: u64,
    pub tier2_pending: u64,
    pub disk_cache_loaded_bytes: u64,
    pub disk_cache_saved_bytes: u64,
    pub warm_winners_loaded: u64,
    pub prewarm_queued: u64,
    pub prewarm_completed: u64,
    pub prewarm_hits: u64,
    pub async_graphics_queued: u64,
    pub async_graphics_completed: u64,
    pub async_graphics_failed: u64,
    pub async_graphics_cancelled: u64,
    pub async_graphics_deferred_draws: u64,
    pub async_graphics_total_latency_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageBytecodeRef<'a> {
    pub stage: ShaderStage,
    pub digest: ContentDigest,
    pub bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageBytecodeOwned {
    pub stage: ShaderStage,
    pub digest: ContentDigest,
    pub bytes: Arc<[u8]>,
}

impl StageBytecodeOwned {
    #[must_use]
    pub fn as_ref(&self) -> StageBytecodeRef<'_> {
        StageBytecodeRef {
            stage: self.stage,
            digest: self.digest,
            bytes: self.bytes.as_ref(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InlineSamplerBinding {
    pub set: u32,
    pub binding: u32,
    pub desc: SamplerDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedPipeline {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub gpl_fast_linked: bool,
    pub cache_hit: bool,
    pub driver_cache_hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsResolveOutcome {
    Ready(ResolvedPipeline),
    CompilingAsync { job_key: ContentDigest },
}

pub trait CompileActivityObserver {
    fn compile_wait_started(&mut self) {}
    fn compile_wait_finished(&mut self) {}
    fn compile_started(&mut self);
    fn compile_finished(&mut self);
}

struct CompileObserverGuard<'a>(&'a mut dyn CompileActivityObserver);

impl Drop for CompileObserverGuard<'_> {
    fn drop(&mut self) {
        self.0.compile_finished();
    }
}

fn run_observed<T>(observer: &mut dyn CompileActivityObserver, f: impl FnOnce() -> T) -> T {
    observer.compile_started();
    let guard = CompileObserverGuard(observer);
    let result = f();
    drop(guard);
    result
}

pub trait PipelineResolver: Send + Sync {
    fn resolve_graphics(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError>;

    fn resolve_graphics_non_blocking(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        let stage_refs: Vec<StageBytecodeRef<'_>> =
            stages.iter().map(StageBytecodeOwned::as_ref).collect();
        self.resolve_graphics(desc, variant, &stage_refs)
            .map(GraphicsResolveOutcome::Ready)
    }

    fn resolve_graphics_non_blocking_observed(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        if self.supports_async_graphics() {
            return self.resolve_graphics_non_blocking(desc, variant, stages);
        }
        run_observed(observer, || {
            self.resolve_graphics_non_blocking(desc, variant, stages)
        })
    }

    fn supports_async_graphics(&self) -> bool {
        false
    }

    fn record_deferred_draw(&self) {}

    fn resolve_compute(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError>;

    fn resolve_compute_observed(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<ResolvedPipeline, GfxError> {
        run_observed(observer, || self.resolve_compute(desc, stage))
    }

    fn estimate_compile_cost(&self, _stages: &[StageBytecodeOwned]) -> Option<u64> {
        None
    }

    fn hint_pipeline_registered(
        &self,
        _desc: &Arc<PipelineStateDescriptor>,
        _stages: &[StageBytecodeOwned],
    ) {
    }

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError>;

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError>;

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError>;

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError>;

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError>;

    fn stats(&self) -> Result<PipelineCacheStats, GfxError>;

    fn pipeline_descriptor_slot_count(&self, handle: PipelineHandle) -> Option<u32>;

    fn pipeline_sampler_slot_count(&self, handle: PipelineHandle) -> Option<u32>;

    fn pipeline_table_slot_limits(&self, handle: PipelineHandle) -> Option<Vec<(u32, u32)>>;

    fn pipeline_sampler_table_slot_limits(&self, handle: PipelineHandle)
    -> Option<Vec<(u32, u32)>>;

    fn pipeline_inline_samplers(&self, handle: PipelineHandle)
    -> Option<Vec<InlineSamplerBinding>>;

    fn pipeline_uses_sampler_heap(&self, handle: PipelineHandle) -> bool;

    fn pipeline_uses_global_va_table(&self, handle: PipelineHandle) -> bool;

    fn pipeline_uses_buffer_stride_table(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn pipeline_uses_resource_heap(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn pipeline_uses_resource_heap_stride_table(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn compute_workgroup_size(&self, handle: PipelineHandle) -> Option<[u32; 3]>;
}

pub trait PipelineResolverFactory: Send + Sync {
    fn create_resolver(
        &self,
        device: Arc<dyn GraphicsDevice>,
        config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError>;
}

pub trait PipelineResolverFactoryConsumer: Send + Sync {
    fn attach_pipeline_resolver_factory(&self, factory: Arc<dyn PipelineResolverFactory>);
}

pub struct PipelineResolverFactoryConsumerSlot;

impl Capability for PipelineResolverFactoryConsumerSlot {
    type Object = Box<dyn PipelineResolverFactoryConsumer>;
}
