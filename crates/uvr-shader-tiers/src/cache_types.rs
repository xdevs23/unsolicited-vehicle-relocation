// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    CompiledShaderStage, DrawVariantKey, GfxError, InlineSamplerBinding, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineStateDescriptor, PipelineTier,
    ResolvedPipeline, SubmissionTicket,
};

use crate::worker::Tier2Job;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineCacheKind {
    Graphics,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier2JobState {
    Idle,
    Queued,
    Promoted,
    Failed,
}

#[derive(Debug, Clone)]
pub struct Tier2BuildTemplate {
    pub layout: PipelineLayoutHandle,
    pub gpl_libraries: Option<[PipelineLibraryHandle; 4]>,
    pub desc: PipelineStateDescriptor,
    pub variant: DrawVariantKey,
    pub compiled_stages: Vec<CompiledShaderStage>,
}

#[derive(Debug, Clone)]
pub enum PipelineSlot {
    Ready {
        handle: PipelineHandle,
        tier: PipelineTier,
        touch_count: u64,
        tier2_state: Tier2JobState,
        tier2_template: Option<Box<Tier2BuildTemplate>>,
    },
    Failed(GfxError),
}

pub struct CacheLookupOutcome {
    pub result: Result<ResolvedPipeline, GfxError>,
    pub tier2_job: Option<Box<Tier2Job>>,
}

pub enum CacheInsertOutcome {
    Inserted {
        resolved: ResolvedPipeline,
        tier2_job: Option<Box<Tier2Job>>,
    },
    Existing {
        resolved: ResolvedPipeline,
        tier2_job: Option<Box<Tier2Job>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryKind {
    VertexInput,
    PreRasterization,
    FragmentShader,
    FragmentOutput,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineMetadata {
    pub descriptor_slot_count: u32,
    pub sampler_slot_count: u32,
    pub table_slot_limits: Vec<(u32, u32)>,
    pub sampler_table_slot_limits: Vec<(u32, u32)>,
    pub inline_samplers: Vec<InlineSamplerBinding>,
    pub uses_sampler_heap: bool,
    pub uses_global_va_table: bool,
    pub compute_workgroup_size: Option<[u32; 3]>,
}

pub struct ReadyPipelineInsert {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredPipeline {
    pub handle: PipelineHandle,
    pub retire_after: Option<SubmissionTicket>,
}
