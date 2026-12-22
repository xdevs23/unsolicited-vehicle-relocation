// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use ash::vk;
use uvr_actor::ReplySender;
use uvr_gfx_core::{GfxActorRole, PipelineLayoutHandle, PipelineLibraryHandle};

use super::pin::{AcquiredBuildInputs, PipelineTableState};
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;

#[derive(Clone, Copy)]
pub(super) struct PinnedSeed {
    pub(super) id: u64,
    pub(super) cache: vk::PipelineCache,
}

struct SeedEntry {
    id: u64,
    cache: vk::PipelineCache,
    active_pins: usize,
}

#[derive(Clone, Copy)]
pub(super) struct WorkerCache {
    pub(super) handle: vk::PipelineCache,
    pub(super) synced_seed: u64,
    pub(super) dirty: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MergedExportCache {
    pub(super) handle: vk::PipelineCache,
    pub(super) synced_seed: u64,
}

pub(super) struct ExportCheckout {
    pub(super) merged_cache: Option<MergedExportCache>,
    pub(super) dirty_workers: Vec<WorkerCache>,
    pub(super) pending_seed: Option<PinnedSeed>,
}

pub(super) struct ReleaseOutcome {
    pub(super) caller_destroys: ReadyPipelineDestroys,
    pub(super) ready_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
}

pub(super) struct PinScheduler {
    active_pins: usize,
    next_seed_id: u64,
    current_seed: Option<SeedEntry>,
    draining_seeds: Vec<SeedEntry>,
    idle_workers: Vec<WorkerCache>,
    merged_cache: Option<MergedExportCache>,
    export_active: bool,
    pending_export_waiters: VecDeque<ReplySender<Result<ExportCheckout, VulkanError>>>,
    import_active: bool,
    pending_import_waiters: VecDeque<ReplySender<Result<Option<PinnedSeed>, VulkanError>>>,
    pending_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
    pending_destroy_batch: ReadyPipelineDestroys,
}

impl PinScheduler {
    pub(super) fn new() -> Self {
        Self {
            active_pins: 0,
            next_seed_id: 1,
            current_seed: None,
            draining_seeds: Vec::new(),
            idle_workers: Vec::new(),
            merged_cache: None,
            export_active: false,
            pending_export_waiters: VecDeque::new(),
            import_active: false,
            pending_import_waiters: VecDeque::new(),
            pending_destroy_all: None,
            pending_destroy_batch: ReadyPipelineDestroys::default(),
        }
    }

    pub(super) const fn is_destroying(&self) -> bool {
        self.pending_destroy_all.is_some()
    }

    pub(super) const fn active_pins(&self) -> usize {
        self.active_pins
    }

    fn stopped_error() -> VulkanError {
        VulkanError::actor_stopped(GfxActorRole::PipelineTable)
    }

    fn take_ready_destroy(&mut self) -> Option<ReplySender<ReadyPipelineDestroys>> {
        if self.active_pins > 0 {
            None
        } else {
            self.pending_destroy_all.take()
        }
    }

    fn pin_seed_if_newer(&mut self, synced_seed: u64) -> Option<PinnedSeed> {
        let seed = self.current_seed.as_mut()?;
        if synced_seed >= seed.id {
            return None;
        }
        seed.active_pins = seed.active_pins.saturating_add(1);
        Some(PinnedSeed {
            id: seed.id,
            cache: seed.cache,
        })
    }

    fn release_pinned_seed(&mut self, seed_id: u64, ready: &mut ReadyPipelineDestroys) {
        if let Some(seed) = self.current_seed.as_mut()
            && seed.id == seed_id
        {
            seed.active_pins = seed.active_pins.saturating_sub(1);
            return;
        }
        if let Some(pos) = self.draining_seeds.iter().position(|s| s.id == seed_id) {
            self.draining_seeds[pos].active_pins =
                self.draining_seeds[pos].active_pins.saturating_sub(1);
            if self.draining_seeds[pos].active_pins == 0 {
                let finished = self.draining_seeds.swap_remove(pos);
                ready.push_cache(finished.cache);
            }
        }
    }

    fn begin_import_checkout(&mut self) -> Option<PinnedSeed> {
        self.import_active = true;
        self.active_pins = self.active_pins.saturating_add(1);
        let seed = self.current_seed.as_mut()?;
        seed.active_pins = seed.active_pins.saturating_add(1);
        Some(PinnedSeed {
            id: seed.id,
            cache: seed.cache,
        })
    }

    pub(super) fn acquire_import(
        &mut self,
        reply: ReplySender<Result<Option<PinnedSeed>, VulkanError>>,
    ) {
        if self.is_destroying() {
            reply.send(Err(Self::stopped_error()));
            return;
        }
        if self.import_active {
            self.pending_import_waiters.push_back(reply);
            return;
        }
        let prev_seed = self.begin_import_checkout();
        reply.send(Ok(prev_seed));
    }

    pub(super) fn finish_import(
        &mut self,
        new_cache: Option<vk::PipelineCache>,
        pinned_prev_seed_id: Option<u64>,
    ) -> ReleaseOutcome {
        let mut caller_destroys = ReadyPipelineDestroys::default();
        if let Some(prev_id) = pinned_prev_seed_id {
            self.release_pinned_seed(prev_id, &mut caller_destroys);
        }
        if let Some(cache) = new_cache
            && cache != vk::PipelineCache::null()
        {
            if self.is_destroying() {
                caller_destroys.push_cache(cache);
            } else {
                let id = self.next_seed_id;
                self.next_seed_id = self.next_seed_id.saturating_add(1);
                let old = self.current_seed.replace(SeedEntry {
                    id,
                    cache,
                    active_pins: 0,
                });
                if let Some(old_seed) = old {
                    if old_seed.active_pins == 0 {
                        caller_destroys.push_cache(old_seed.cache);
                    } else {
                        self.draining_seeds.push(old_seed);
                    }
                }
            }
        }
        self.import_active = false;
        self.active_pins = self.active_pins.saturating_sub(1);
        if self.is_destroying() {
            self.pending_destroy_batch.extend(caller_destroys);
            return ReleaseOutcome {
                caller_destroys: ReadyPipelineDestroys::default(),
                ready_destroy_all: self.take_ready_destroy(),
            };
        }
        if let Some(next_reply) = self.pending_import_waiters.pop_front() {
            let prev_seed = self.begin_import_checkout();
            next_reply.send(Ok(prev_seed));
        }
        ReleaseOutcome {
            caller_destroys,
            ready_destroy_all: None,
        }
    }

    pub(super) fn acquire_build_pin(
        &mut self,
        state: &mut PipelineTableState,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Result<AcquiredBuildInputs, VulkanError> {
        if self.is_destroying() {
            return Err(Self::stopped_error());
        }
        let (vk_layout, vk_libraries, writes_depth_stencil) =
            state.acquire_build_inputs(layout_handle, library_handles)?;
        self.active_pins = self.active_pins.saturating_add(1);
        let worker_cache = self.idle_workers.pop();
        let synced_seed = worker_cache.as_ref().map_or(0, |w| w.synced_seed);
        let pending_seed = self.pin_seed_if_newer(synced_seed);
        Ok(AcquiredBuildInputs {
            vk_layout,
            vk_libraries,
            writes_depth_stencil,
            worker_cache,
            pending_seed,
        })
    }

    pub(super) fn release_build_pin(
        &mut self,
        worker_cache: Option<WorkerCache>,
        pinned_seed_id: Option<u64>,
        mut ready: ReadyPipelineDestroys,
    ) -> ReleaseOutcome {
        if let Some(wc) = worker_cache {
            self.idle_workers.push(wc);
        }
        if let Some(seed_id) = pinned_seed_id {
            self.release_pinned_seed(seed_id, &mut ready);
        }
        self.active_pins = self.active_pins.saturating_sub(1);
        if self.is_destroying() {
            self.pending_destroy_batch.extend(ready);
            return ReleaseOutcome {
                caller_destroys: ReadyPipelineDestroys::default(),
                ready_destroy_all: self.take_ready_destroy(),
            };
        }
        ReleaseOutcome {
            caller_destroys: ready,
            ready_destroy_all: None,
        }
    }

    fn begin_export_checkout(&mut self) -> ExportCheckout {
        self.export_active = true;
        self.active_pins = self.active_pins.saturating_add(1);
        let merged_cache = self.merged_cache.take();
        let synced_seed = merged_cache.as_ref().map_or(0, |m| m.synced_seed);
        let pending_seed = self.pin_seed_if_newer(synced_seed);

        let mut dirty_workers = Vec::new();
        let mut idx = 0;
        while idx < self.idle_workers.len() {
            if self.idle_workers[idx].dirty {
                dirty_workers.push(self.idle_workers.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        ExportCheckout {
            merged_cache,
            dirty_workers,
            pending_seed,
        }
    }

    pub(super) fn acquire_cache_export(
        &mut self,
        reply: ReplySender<Result<ExportCheckout, VulkanError>>,
    ) {
        if self.is_destroying() {
            reply.send(Err(Self::stopped_error()));
            return;
        }
        if self.export_active {
            self.pending_export_waiters.push_back(reply);
            return;
        }
        let checkout = self.begin_export_checkout();
        reply.send(Ok(checkout));
    }

    pub(super) fn return_export_workers(&mut self, workers: Vec<WorkerCache>) {
        self.idle_workers.extend(workers);
    }

    pub(super) fn release_cache_export(
        &mut self,
        merged_cache: Option<MergedExportCache>,
        remaining_workers: Vec<WorkerCache>,
        pinned_seed_id: Option<u64>,
    ) -> ReleaseOutcome {
        self.idle_workers.extend(remaining_workers);
        if let Some(mc) = merged_cache {
            debug_assert!(self.merged_cache.is_none());
            self.merged_cache = Some(mc);
        }

        let mut caller_destroys = ReadyPipelineDestroys::default();
        if let Some(seed_id) = pinned_seed_id {
            self.release_pinned_seed(seed_id, &mut caller_destroys);
        }

        self.export_active = false;
        self.active_pins = self.active_pins.saturating_sub(1);
        if self.is_destroying() {
            self.pending_destroy_batch.extend(caller_destroys);
            return ReleaseOutcome {
                caller_destroys: ReadyPipelineDestroys::default(),
                ready_destroy_all: self.take_ready_destroy(),
            };
        }
        if let Some(next_reply) = self.pending_export_waiters.pop_front() {
            let checkout = self.begin_export_checkout();
            next_reply.send(Ok(checkout));
        }
        ReleaseOutcome {
            caller_destroys,
            ready_destroy_all: None,
        }
    }

    pub(super) fn fail_pending_waiters(&mut self) {
        for waiter in self.pending_export_waiters.drain(..) {
            waiter.send(Err(Self::stopped_error()));
        }
        for waiter in self.pending_import_waiters.drain(..) {
            waiter.send(Err(Self::stopped_error()));
        }
    }

    pub(super) fn begin_destroy_all(
        &mut self,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Option<ReplySender<ReadyPipelineDestroys>> {
        self.fail_pending_waiters();
        if self.active_pins == 0 {
            return Some(reply);
        }
        if let Some(previous) = self.pending_destroy_all.replace(reply) {
            previous.send(ReadyPipelineDestroys::default());
        }
        None
    }

    pub(super) fn drain_caches_into(&mut self, ready: &mut ReadyPipelineDestroys) {
        ready.extend(std::mem::take(&mut self.pending_destroy_batch));
        if let Some(seed) = self.current_seed.take() {
            ready.push_cache(seed.cache);
        }
        for seed in self.draining_seeds.drain(..) {
            ready.push_cache(seed.cache);
        }
        for worker in self.idle_workers.drain(..) {
            ready.push_cache(worker.handle);
        }
        if let Some(mc) = self.merged_cache.take() {
            ready.push_cache(mc.handle);
        }
    }

    pub(super) fn take_pending_destroy(&mut self) -> Option<ReplySender<ReadyPipelineDestroys>> {
        self.pending_destroy_all.take()
    }
}
