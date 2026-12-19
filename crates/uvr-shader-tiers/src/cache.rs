// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap, HashSet};

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineStateDescriptor, PipelineTier, ResolvedPipeline,
    SubmissionTicket,
};

use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::{StartupCacheData, WinnerRecord};
use crate::worker::{Tier2Job, WorkerDrain};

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
    pub inline_samplers: Vec<InlineSamplerBinding>,
    pub compute_workgroup_size: Option<[u32; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredPipeline {
    pub handle: PipelineHandle,
    pub retire_after: Option<SubmissionTicket>,
}

pub struct ResolverCache {
    pub lifted_stages: BTreeMap<ContentDigest, LiftedStageEntry>,
    pub compiled_stages: BTreeMap<ContentDigest, CompiledStageEntry>,
    pub layouts: BTreeMap<ContentDigest, PipelineLayoutHandle>,
    pub vertex_input_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub pre_raster_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_shader_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_output_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub linked_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub compute_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub pipeline_meta: HashMap<PipelineHandle, PipelineMetadata>,
    pub warm_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub promoted_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub retiring_pipelines: Vec<RetiredPipeline>,
    pub enable_tier2: bool,
    pub stats: PipelineCacheStats,
}

fn resolved_from_slot(
    handle: PipelineHandle,
    tier: PipelineTier,
    cache_hit: bool,
) -> ResolvedPipeline {
    ResolvedPipeline {
        handle,
        tier,
        gpl_fast_linked: tier == PipelineTier::Tier1FastLinked,
        cache_hit,
    }
}

fn maybe_take_tier2_job(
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

impl ResolverCache {
    #[must_use]
    pub fn new(gpl_active: bool, enable_tier2: bool, startup: StartupCacheData) -> Self {
        let warm_winners_loaded = u64::try_from(startup.warm_winners.len()).unwrap_or(u64::MAX);
        let promoted_winners = startup.warm_winners.clone();
        Self {
            lifted_stages: BTreeMap::new(),
            compiled_stages: BTreeMap::new(),
            layouts: BTreeMap::new(),
            vertex_input_libs: BTreeMap::new(),
            pre_raster_libs: BTreeMap::new(),
            fragment_shader_libs: BTreeMap::new(),
            fragment_output_libs: BTreeMap::new(),
            linked_pipelines: BTreeMap::new(),
            compute_pipelines: BTreeMap::new(),
            pipeline_meta: HashMap::new(),
            warm_winners: startup.warm_winners,
            promoted_winners,
            retiring_pipelines: Vec::new(),
            enable_tier2,
            stats: PipelineCacheStats {
                gpl_active,
                disk_cache_loaded_bytes: startup.loaded_vkcache_bytes,
                warm_winners_loaded,
                ..PipelineCacheStats::default()
            },
        }
    }

    #[must_use]
    pub fn lookup_library(
        &self,
        kind: LibraryKind,
        key: ContentDigest,
    ) -> Option<PipelineLibraryHandle> {
        let map = match kind {
            LibraryKind::VertexInput => &self.vertex_input_libs,
            LibraryKind::PreRasterization => &self.pre_raster_libs,
            LibraryKind::FragmentShader => &self.fragment_shader_libs,
            LibraryKind::FragmentOutput => &self.fragment_output_libs,
        };
        map.get(&key).copied()
    }

    pub fn insert_library(
        &mut self,
        kind: LibraryKind,
        key: ContentDigest,
        handle: PipelineLibraryHandle,
    ) -> Result<PipelineLibraryHandle, PipelineLibraryHandle> {
        let (map, stat) = match kind {
            LibraryKind::VertexInput => (
                &mut self.vertex_input_libs,
                &mut self.stats.vertex_input_libraries,
            ),
            LibraryKind::PreRasterization => (
                &mut self.pre_raster_libs,
                &mut self.stats.pre_raster_libraries,
            ),
            LibraryKind::FragmentShader => (
                &mut self.fragment_shader_libs,
                &mut self.stats.fragment_shader_libraries,
            ),
            LibraryKind::FragmentOutput => (
                &mut self.fragment_output_libs,
                &mut self.stats.fragment_output_libraries,
            ),
        };
        if let Some(&existing) = map.get(&key) {
            return Err(existing);
        }
        map.extend([(key, handle)]);
        *stat = stat.saturating_add(1);
        Ok(handle)
    }

    pub fn lookup_pipeline(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Option<CacheLookupOutcome> {
        let is_warm = kind == PipelineCacheKind::Graphics && self.warm_winners.contains_key(&key);
        let enable_tier2 = self.enable_tier2 && kind == PipelineCacheKind::Graphics;
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        let slot = map.get_mut(&key)?;
        match slot {
            PipelineSlot::Ready {
                handle,
                tier,
                touch_count,
                ..
            } => {
                *touch_count = touch_count.saturating_add(1);
                let resolved = resolved_from_slot(*handle, *tier, true);
                self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                let tier2_job = maybe_take_tier2_job(
                    enable_tier2,
                    is_warm,
                    key,
                    slot,
                    &mut self.stats.tier2_pending,
                );
                Some(CacheLookupOutcome {
                    result: Ok(resolved),
                    tier2_job,
                })
            }
            PipelineSlot::Failed(err) => Some(CacheLookupOutcome {
                result: Err(err.clone()),
                tier2_job: None,
            }),
        }
    }

    pub fn insert_pipeline_ready(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        handle: PipelineHandle,
        tier: PipelineTier,
        tier2_template: Option<Box<Tier2BuildTemplate>>,
        metadata: PipelineMetadata,
    ) -> CacheInsertOutcome {
        let is_warm = kind == PipelineCacheKind::Graphics && self.warm_winners.contains_key(&key);
        let enable_tier2 = self.enable_tier2 && kind == PipelineCacheKind::Graphics;
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        if let Some(existing_slot) = map.get_mut(&key)
            && let PipelineSlot::Ready {
                handle: existing_handle,
                tier: existing_tier,
                touch_count,
                ..
            } = existing_slot
        {
            *touch_count = touch_count.saturating_add(1);
            let resolved = resolved_from_slot(*existing_handle, *existing_tier, true);
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            let tier2_job = maybe_take_tier2_job(
                enable_tier2,
                is_warm,
                key,
                existing_slot,
                &mut self.stats.tier2_pending,
            );
            return CacheInsertOutcome::Existing {
                resolved,
                tier2_job,
            };
        }

        let mut new_slot = PipelineSlot::Ready {
            handle,
            tier,
            touch_count: 1,
            tier2_state: Tier2JobState::Idle,
            tier2_template,
        };
        let tier2_job = maybe_take_tier2_job(
            enable_tier2,
            is_warm,
            key,
            &mut new_slot,
            &mut self.stats.tier2_pending,
        );
        map.extend([(key, new_slot)]);
        self.pipeline_meta.extend([(handle, metadata)]);
        match kind {
            PipelineCacheKind::Graphics if tier == PipelineTier::Tier1FastLinked => {
                self.stats.fast_linked_pipelines =
                    self.stats.fast_linked_pipelines.saturating_add(1);
            }
            PipelineCacheKind::Graphics => {
                self.stats.monolithic_pipelines = self.stats.monolithic_pipelines.saturating_add(1);
            }
            PipelineCacheKind::Compute => {
                self.stats.compute_pipelines = self.stats.compute_pipelines.saturating_add(1);
            }
        }
        CacheInsertOutcome::Inserted {
            resolved: resolved_from_slot(handle, tier, false),
            tier2_job,
        }
    }

    pub fn record_pipeline_failure(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        err: GfxError,
    ) {
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        if !map.contains_key(&key) {
            map.extend([(key, PipelineSlot::Failed(err))]);
        }
    }

    pub fn drain_completed_retirements(
        &mut self,
        completed_tickets: &HashSet<SubmissionTicket>,
    ) -> Vec<PipelineHandle> {
        let mut ready = Vec::new();
        self.retiring_pipelines.retain(|entry| {
            if entry
                .retire_after
                .is_some_and(|ticket| completed_tickets.contains(&ticket))
            {
                ready.push(entry.handle);
                false
            } else {
                true
            }
        });
        if !ready.is_empty() {
            self.pipeline_meta
                .retain(|handle, _| !ready.contains(handle));
        }
        ready
    }

    pub fn apply_worker_drain(
        &mut self,
        drain: WorkerDrain,
        retire_after: Option<SubmissionTicket>,
    ) -> (u64, Vec<PipelineHandle>) {
        for failed_key in drain.failed {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
            if let Some(PipelineSlot::Ready { tier2_state, .. }) =
                self.linked_pipelines.get_mut(&failed_key)
            {
                *tier2_state = Tier2JobState::Failed;
            }
        }
        for cancelled_key in drain.cancelled {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
            if let Some(PipelineSlot::Ready { tier2_state, .. }) =
                self.linked_pipelines.get_mut(&cancelled_key)
            {
                *tier2_state = Tier2JobState::Idle;
            }
        }

        let mut completed_swaps = 0u64;
        let mut discarded = Vec::new();
        for item in drain.completed {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
            if let Some(PipelineSlot::Ready {
                handle,
                tier,
                tier2_state,
                ..
            }) = self.linked_pipelines.get_mut(&item.key)
                && *tier != PipelineTier::Tier2Optimized
            {
                let superseded = *handle;
                *handle = item.handle;
                *tier = PipelineTier::Tier2Optimized;
                *tier2_state = Tier2JobState::Promoted;
                if let Some(meta) = self.pipeline_meta.get(&superseded).cloned() {
                    self.pipeline_meta.extend([(item.handle, meta)]);
                }
                self.retiring_pipelines.push(RetiredPipeline {
                    handle: superseded,
                    retire_after,
                });
                self.promoted_winners.extend([(
                    item.key,
                    WinnerRecord {
                        strategy: item.strategy,
                        build_us: item.build_us,
                    },
                )]);
                self.stats.tier2_promoted = self.stats.tier2_promoted.saturating_add(1);
                self.stats.tier2_swapped = self.stats.tier2_swapped.saturating_add(1);
                completed_swaps = completed_swaps.saturating_add(1);
            } else {
                discarded.push(item.handle);
            }
        }
        (completed_swaps, discarded)
    }

    pub fn destroy_all(&mut self, device: &dyn GraphicsDevice) {
        for retired in self.retiring_pipelines.drain(..) {
            if let Err(err) = device.destroy_pipeline(retired.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying retired pipeline {}: {err}",
                    retired.handle
                );
            }
        }
        for slot in self
            .linked_pipelines
            .values()
            .chain(self.compute_pipelines.values())
        {
            if let PipelineSlot::Ready { handle, .. } = slot
                && let Err(err) = device.destroy_pipeline(*handle)
            {
                eprintln!("uvr-shader-tiers: failed destroying pipeline {handle}: {err}");
            }
        }
        self.linked_pipelines.clear();
        self.compute_pipelines.clear();
        self.pipeline_meta.clear();

        for handle in self
            .vertex_input_libs
            .values()
            .chain(self.pre_raster_libs.values())
            .chain(self.fragment_shader_libs.values())
            .chain(self.fragment_output_libs.values())
            .copied()
        {
            if let Err(err) = device.destroy_pipeline_library(handle) {
                eprintln!("uvr-shader-tiers: failed destroying library {handle}: {err}");
            }
        }
        self.vertex_input_libs.clear();
        self.pre_raster_libs.clear();
        self.fragment_shader_libs.clear();
        self.fragment_output_libs.clear();

        for handle in self.layouts.values().copied() {
            if let Err(err) = device.destroy_pipeline_layout(handle) {
                eprintln!("uvr-shader-tiers: failed destroying layout {handle}: {err}");
            }
        }
        self.layouts.clear();
    }
}
