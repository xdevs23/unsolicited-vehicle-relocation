// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicU64};

use uvr_actor::{AskError, SendError, SpawnError};
use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, DriverStatus, GfxError, GfxOperation,
    GraphicsDevice, InlineSamplerBinding, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineStateDescriptor, PipelineTier, ResolvedPipeline, ShaderStage,
    SubmissionTicket,
};

use crate::worker::Tier2Job;

#[derive(Debug, Clone)]
pub struct ObservedPipelineInput {
    pub desc: PipelineStateDescriptor,
    pub variant: Option<DrawVariantKey>,
    pub stage_digests: Vec<(ShaderStage, ContentDigest)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
        prewarmed: bool,
        prewarm_claimed: bool,
        already_observed: bool,
    },
    Failed(GfxError),
}

#[derive(Debug)]
pub enum PublishedPipeline {
    Ready {
        handle: PipelineHandle,
        tier: PipelineTier,
        prewarmed_unclaimed: AtomicBool,
        needs_observation: AtomicBool,
        fast_hits: AtomicU64,
    },
    Failed(GfxError),
}

pub struct CacheLookupOutcome {
    pub result: Result<ResolvedPipeline, GfxError>,
    pub tier2_job: Option<Box<Tier2Job>>,
    pub needs_observation: bool,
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
    pub uses_buffer_stride_table: bool,
    pub compute_workgroup_size: Option<[u32; 3]>,
}

pub struct ReadyPipelineInsert {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
    pub observed: Option<ObservedPipelineInput>,
    pub is_prewarm: bool,
    pub already_observed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredPipeline {
    pub seq: u64,
    pub handle: PipelineHandle,
    pub retire_after: Option<SubmissionTicket>,
}

#[derive(Default)]
pub struct TeardownHandles {
    pub pipelines: Vec<PipelineHandle>,
    pub libraries: Vec<PipelineLibraryHandle>,
    pub layouts: Vec<PipelineLayoutHandle>,
}

pub struct FrameBoundaryOutcome {
    pub ready_retired: Vec<PipelineHandle>,
    pub completed_swaps: u64,
    pub discarded: Vec<PipelineHandle>,
    pub queued_tier2_jobs: u64,
}

pub struct WorkerDrainOutcome {
    pub discarded: Vec<PipelineHandle>,
    pub retiring_watermark: u64,
}

#[must_use]
pub fn resolved_from_slot(
    handle: PipelineHandle,
    tier: PipelineTier,
    cache_hit: bool,
    driver_cache_hit: bool,
) -> ResolvedPipeline {
    ResolvedPipeline {
        handle,
        tier,
        gpl_fast_linked: tier == PipelineTier::Tier1FastLinked,
        cache_hit,
        driver_cache_hit,
    }
}

pub fn destroy_pipeline_handles(handles: &[PipelineHandle], device: &dyn GraphicsDevice) -> u64 {
    let mut destroyed = 0u64;
    for &handle in handles {
        if let Err(err) = device.destroy_pipeline(handle) {
            eprintln!("uvr-shader-tiers: failed destroying retired pipeline {handle}: {err}");
        } else {
            destroyed = destroyed.saturating_add(1);
        }
    }
    destroyed
}

pub fn destroy_pipelines(handles: &[PipelineHandle], device: &dyn GraphicsDevice) {
    for &handle in handles {
        if let Err(err) = device.destroy_pipeline(handle) {
            eprintln!("uvr-shader-tiers: failed destroying retired pipeline {handle}: {err}");
        }
    }
}

pub fn destroy_teardown_handles(handles: TeardownHandles, device: &dyn GraphicsDevice) {
    for handle in handles.pipelines {
        if let Err(err) = device.destroy_pipeline(handle) {
            eprintln!("uvr-shader-tiers: failed destroying pipeline {handle}: {err}");
        }
    }
    for handle in handles.libraries {
        if let Err(err) = device.destroy_pipeline_library(handle) {
            eprintln!("uvr-shader-tiers: failed destroying library {handle}: {err}");
        }
    }
    for handle in handles.layouts {
        if let Err(err) = device.destroy_pipeline_layout(handle) {
            eprintln!("uvr-shader-tiers: failed destroying layout {handle}: {err}");
        }
    }
}

pub(crate) fn send_error_to_ask_error<M>(err: &SendError<M>) -> AskError {
    match err {
        SendError::ActorStopped(_) => AskError::ActorStopped,
        SendError::Full(_) => AskError::MailboxFull,
        SendError::SelfCall(_) => AskError::SelfCall,
    }
}

pub(crate) fn map_actor_ask_error(actor: &str, err: AskError) -> GfxError {
    eprintln!("uvr-shader-tiers: {actor} actor call failed: {err}");
    match err {
        AskError::ActorStopped => GfxError::CompletionActorStopped,
        AskError::MailboxFull | AskError::SelfCall => GfxError::SynchronizationPoisoned,
    }
}

pub(crate) fn map_actor_spawn_error(actor: &str, err: &SpawnError) -> GfxError {
    eprintln!("uvr-shader-tiers: failed spawning {actor} actor: {err}");
    let status = match err {
        SpawnError::InvalidName => DriverStatus::InitializationFailed,
        SpawnError::ThreadSpawn { .. } => DriverStatus::OutOfHostMemory,
    };
    GfxError::DriverCallFailed {
        operation: GfxOperation::InitCompletionDriver,
        status,
    }
}

pub(crate) fn record_created_pipeline_stat(
    stats: &mut uvr_gfx_core::PipelineCacheStats,
    kind: PipelineCacheKind,
    tier: PipelineTier,
    driver_cache_hit: bool,
) {
    let counter = match kind {
        PipelineCacheKind::Graphics if tier == PipelineTier::Tier1FastLinked => {
            &mut stats.fast_linked_pipelines
        }
        PipelineCacheKind::Graphics => &mut stats.monolithic_pipelines,
        PipelineCacheKind::Compute => &mut stats.compute_pipelines,
    };
    *counter = counter.saturating_add(1);
    if driver_cache_hit {
        stats.driver_cache_hits = stats.driver_cache_hits.saturating_add(1);
    }
}

pub(crate) fn published_entry_for_slot(
    enable_tier2: bool,
    kind: PipelineCacheKind,
    slot: &PipelineSlot,
) -> Option<PublishedPipeline> {
    match slot {
        PipelineSlot::Failed(err) => Some(PublishedPipeline::Failed(err.clone())),
        PipelineSlot::Ready {
            handle,
            tier,
            tier2_state,
            tier2_template,
            prewarmed,
            prewarm_claimed,
            already_observed,
            ..
        } => {
            let waiting_for_tier2_trigger = enable_tier2
                && kind == PipelineCacheKind::Graphics
                && *tier == PipelineTier::Tier1FastLinked
                && *tier2_state == Tier2JobState::Idle
                && tier2_template.is_some();
            if waiting_for_tier2_trigger {
                None
            } else {
                Some(PublishedPipeline::Ready {
                    handle: *handle,
                    tier: *tier,
                    prewarmed_unclaimed: AtomicBool::new(*prewarmed && !*prewarm_claimed),
                    needs_observation: AtomicBool::new(!*already_observed),
                    fast_hits: AtomicU64::new(0),
                })
            }
        }
    }
}

pub(crate) fn maybe_take_tier2_job(
    enable_tier2: bool,
    is_warm_winner: bool,
    key: ContentDigest,
    slot: &mut PipelineSlot,
    tier2_pending: &mut u64,
) -> Option<Box<Tier2Job>> {
    if !enable_tier2 {
        return None;
    }
    let PipelineSlot::Ready {
        tier,
        touch_count,
        tier2_state,
        tier2_template,
        ..
    } = slot
    else {
        return None;
    };
    if *tier != PipelineTier::Tier1FastLinked || *tier2_state != Tier2JobState::Idle {
        return None;
    }
    let threshold = if is_warm_winner { 1 } else { 2 };
    if *touch_count < threshold {
        return None;
    }
    let template = tier2_template.take()?;
    *tier2_state = Tier2JobState::Queued;
    *tier2_pending = tier2_pending.saturating_add(1);
    Some(Box::new(Tier2Job {
        key,
        layout: template.layout,
        gpl_libraries: template.gpl_libraries,
        desc: template.desc,
        variant: template.variant,
        compiled_stages: template.compiled_stages,
        touch_count: *touch_count,
    }))
}
