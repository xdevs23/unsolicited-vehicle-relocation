// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bitflags::bitflags;
use uvr_actor::{AskError, PublishedMap, SendError, SpawnError};
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, DriverStatus, GfxError, GfxOperation, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineStateDescriptor, PipelineTier, ResolvedPipeline, ShaderStage,
    SubmissionTicket,
};

use crate::cost_model::{DeviceCostModel, PipelineTimingAccumulator};
pub use crate::tier2_build::Tier2BuildTemplate;
pub use crate::tier2_state::Tier2JobState;
use crate::worker::Tier2Job;

#[derive(Debug, Clone)]
pub struct ObservedPipelineInput {
    pub desc: PipelineStateDescriptor,
    pub variant: Option<DrawVariantKey>,
    pub stage_digests: Vec<(ShaderStage, ContentDigest)>,
}

pub(crate) fn build_observed_input(
    has_cache_dir: bool,
    desc: &PipelineStateDescriptor,
    variant: Option<&DrawVariantKey>,
    stage_digests: impl Iterator<Item = (ShaderStage, ContentDigest)>,
) -> Option<ObservedPipelineInput> {
    has_cache_dir.then(|| ObservedPipelineInput {
        desc: desc.clone(),
        variant: variant.cloned(),
        stage_digests: stage_digests.collect(),
    })
}

pub struct AsyncGraphicsPendingGuard {
    pending: PublishedMap<ContentDigest, u64>,
    key: ContentDigest,
}

impl AsyncGraphicsPendingGuard {
    pub(crate) fn acquire(pending: &PublishedMap<ContentDigest, u64>, key: ContentDigest) -> Self {
        pending.modify(|map| {
            let next = map.get(&key).map_or(1, |count| count.saturating_add(1));
            map.extend([(key, Arc::new(next))]);
        });
        Self {
            pending: pending.clone(),
            key,
        }
    }
}

impl Drop for AsyncGraphicsPendingGuard {
    fn drop(&mut self) {
        self.pending.modify(|map| {
            if let Some(count) = map.get(&self.key) {
                let next = count.saturating_sub(1);
                if next == 0 {
                    let removed = map.remove(&self.key);
                    drop(removed);
                } else {
                    map.extend([(self.key, Arc::new(next))]);
                }
            }
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineCacheKind {
    Graphics,
    Compute,
}

#[derive(Debug, Clone)]
pub enum PipelineSlot {
    Ready {
        handle: PipelineHandle,
        tier: PipelineTier,
        driver_cache_hit: bool,
        touch_count: u64,
        tier1_compile_ns: u64,
        tier1_timing: PipelineTimingAccumulator,
        last_sample_frame: Option<u64>,
        max_sample_gap_frames: u64,
        tier2_state: Tier2JobState,
        tier2_template: Option<Box<Tier2BuildTemplate>>,
        prewarmed: bool,
        prewarm_claimed: bool,
        async_unclaimed: bool,
        already_observed: bool,
    },
    Failed(GfxError),
}

#[derive(Debug)]
pub enum PublishedPipeline {
    Ready {
        handle: PipelineHandle,
        tier: PipelineTier,
        driver_cache_hit: bool,
        prewarmed_unclaimed: AtomicBool,
        async_unclaimed: AtomicBool,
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

bitflags! {
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct PipelineLayoutFlags: u8 {
        const SAMPLER_HEAP = 1 << 0;
        const GLOBAL_VA_TABLE = 1 << 1;
        const BUFFER_STRIDE_TABLE = 1 << 2;
        const RESOURCE_HEAP = 1 << 3;
        const RESOURCE_HEAP_STRIDE_TABLE = 1 << 4;
        const RESOURCE_HEAP_SAMPLED_IMAGES = 1 << 5;
        const RESOURCE_HEAP_STORAGE_IMAGES = 1 << 6;
        const HEAP_GUEST_ADDRESS = 1 << 7;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineMetadata {
    pub descriptor_slot_count: u32,
    pub sampler_slot_count: u32,
    pub table_slot_limits: Vec<(u32, u32)>,
    pub sampler_table_slot_limits: Vec<(u32, u32)>,
    pub inline_samplers: Vec<InlineSamplerBinding>,
    pub fixed_sampled_image_bindings: Vec<u32>,
    pub fixed_storage_image_bindings: Vec<u32>,
    pub layout_flags: PipelineLayoutFlags,
    pub compute_workgroup_size: Option<[u32; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineInsertOrigin {
    SyncDraw,
    Prewarm,
    AsyncGraphics,
}

pub struct ReadyPipelineInsert {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub compile_nanos: u64,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
    pub observed: Option<ObservedPipelineInput>,
    pub origin: PipelineInsertOrigin,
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
    pub followup_tier2_jobs: Vec<Tier2Job>,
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
    stats: &mut PipelineCacheStats,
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

#[derive(Default)]
pub(crate) struct CacheFastCounters {
    pub(crate) fast_cache_hits: AtomicU64,
    pub(crate) fast_prewarm_hits: AtomicU64,
    pub(crate) prewarm_completed: AtomicU64,
    pub(crate) async_graphics_completed: AtomicU64,
    pub(crate) async_graphics_failed: AtomicU64,
    pub(crate) async_graphics_cancelled: AtomicU64,
    pub(crate) async_graphics_deferred_draws: AtomicU64,
    pub(crate) async_graphics_total_latency_us: AtomicU64,
}

impl CacheFastCounters {
    pub(crate) fn inc(counter: &AtomicU64, label: &str) {
        if counter.fetch_add(1, Ordering::Release) == u64::MAX {
            eprintln!("uvr-shader-tiers: {label} counter wrapped");
        }
    }

    pub(crate) fn merge_into(&self, stats: &mut PipelineCacheStats) {
        stats.cache_hits = stats
            .cache_hits
            .saturating_add(self.fast_cache_hits.load(Ordering::Acquire));
        stats.prewarm_completed = stats
            .prewarm_completed
            .saturating_add(self.prewarm_completed.load(Ordering::Acquire));
        stats.prewarm_hits = stats
            .prewarm_hits
            .saturating_add(self.fast_prewarm_hits.load(Ordering::Acquire));
        stats.async_graphics_completed = stats
            .async_graphics_completed
            .saturating_add(self.async_graphics_completed.load(Ordering::Acquire));
        stats.async_graphics_failed = stats
            .async_graphics_failed
            .saturating_add(self.async_graphics_failed.load(Ordering::Acquire));
        stats.async_graphics_cancelled = stats
            .async_graphics_cancelled
            .saturating_add(self.async_graphics_cancelled.load(Ordering::Acquire));
        stats.async_graphics_deferred_draws = stats
            .async_graphics_deferred_draws
            .saturating_add(self.async_graphics_deferred_draws.load(Ordering::Acquire));
        stats.async_graphics_total_latency_us = stats
            .async_graphics_total_latency_us
            .saturating_add(self.async_graphics_total_latency_us.load(Ordering::Acquire));
    }
}

pub(crate) fn published_entry_for_slot(
    enable_tier2: bool,
    cost_model: &DeviceCostModel,
    slot: &PipelineSlot,
) -> Option<PublishedPipeline> {
    match slot {
        PipelineSlot::Failed(err) => Some(PublishedPipeline::Failed(err.clone())),
        PipelineSlot::Ready {
            handle,
            tier,
            driver_cache_hit,
            touch_count,
            tier2_state,
            tier2_template,
            prewarmed,
            prewarm_claimed,
            async_unclaimed,
            already_observed,
            ..
        } => {
            let waiting_for_tier2_trigger = enable_tier2
                && *tier != PipelineTier::Tier2Optimized
                && tier2_state.is_idle()
                && tier2_template.is_some()
                && cost_model.awaits_promotion_touch(*touch_count);
            if waiting_for_tier2_trigger {
                None
            } else {
                Some(PublishedPipeline::Ready {
                    handle: *handle,
                    tier: *tier,
                    driver_cache_hit: *driver_cache_hit,
                    prewarmed_unclaimed: AtomicBool::new(*prewarmed && !*prewarm_claimed),
                    async_unclaimed: AtomicBool::new(*async_unclaimed),
                    needs_observation: AtomicBool::new(!*already_observed),
                    fast_hits: AtomicU64::new(0),
                })
            }
        }
    }
}
