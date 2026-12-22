// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use ash::vk;
use uvr_actor::ReplySender;
use uvr_gfx_core::{GfxActorRole, PipelineLayoutHandle, PipelineLibraryHandle};

use super::pin::{AcquiredBuildInputs, PipelineTableState};
use super::scheduler_export::PendingExportWaiter;
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;

#[derive(Clone, Copy)]
pub(super) struct PinnedSeed {
    pub(super) id: u64,
    pub(super) cache: vk::PipelineCache,
}

pub(super) struct SeedEntry {
    pub(super) id: u64,
    pub(super) cache: vk::PipelineCache,
    pub(super) active_pins: usize,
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
    pub(super) synced_base_seed: u64,
    pub(super) synced_session_seed: u64,
}

pub(super) struct ReleaseOutcome {
    pub(super) caller_destroys: ReadyPipelineDestroys,
    pub(super) ready_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
}

pub(super) struct PinScheduler {
    pub(super) cache_control: bool,
    pub(super) active_pins: usize,
    pub(super) next_seed_id: u64,
    pub(super) base_seed: Option<SeedEntry>,
    pub(super) session_seed: Option<SeedEntry>,
    pub(super) draining_seeds: Vec<SeedEntry>,
    pub(super) idle_workers: Vec<WorkerCache>,
    pub(super) merged_cache: Option<MergedExportCache>,
    pub(super) export_active: bool,
    pub(super) pending_export_waiters: VecDeque<PendingExportWaiter>,
    import_active: bool,
    pending_import_waiters: VecDeque<ReplySender<Result<Option<PinnedSeed>, VulkanError>>>,
    pending_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
    pub(super) pending_destroy_batch: ReadyPipelineDestroys,
}

impl PinScheduler {
    pub(super) fn new(cache_control: bool) -> Self {
        Self {
            cache_control,
            active_pins: 0,
            next_seed_id: 1,
            base_seed: None,
            session_seed: None,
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

    pub(super) fn stopped_error() -> VulkanError {
        VulkanError::actor_stopped(GfxActorRole::PipelineTable)
    }

    pub(super) fn take_ready_destroy(&mut self) -> Option<ReplySender<ReadyPipelineDestroys>> {
        if self.active_pins > 0 {
            None
        } else {
            self.pending_destroy_all.take()
        }
    }

    pub(super) fn pin_seed(slot: &mut Option<SeedEntry>) -> Option<PinnedSeed> {
        let seed = slot.as_mut()?;
        seed.active_pins = seed.active_pins.saturating_add(1);
        Some(PinnedSeed {
            id: seed.id,
            cache: seed.cache,
        })
    }

    pub(super) fn pin_seed_if_newer(
        slot: &mut Option<SeedEntry>,
        synced_seed: u64,
    ) -> Option<PinnedSeed> {
        let seed = slot.as_mut()?;
        if synced_seed >= seed.id {
            return None;
        }
        seed.active_pins = seed.active_pins.saturating_add(1);
        Some(PinnedSeed {
            id: seed.id,
            cache: seed.cache,
        })
    }

    pub(super) fn release_pinned_seed(&mut self, seed_id: u64, ready: &mut ReadyPipelineDestroys) {
        if let Some(seed) = self.base_seed.as_mut()
            && seed.id == seed_id
        {
            seed.active_pins = seed.active_pins.saturating_sub(1);
            return;
        }
        if let Some(seed) = self.session_seed.as_mut()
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

    pub(super) fn replace_seed_slot(
        slot: &mut Option<SeedEntry>,
        next_seed_id: &mut u64,
        draining_seeds: &mut Vec<SeedEntry>,
        cache: vk::PipelineCache,
        caller_destroys: &mut ReadyPipelineDestroys,
    ) {
        let id = *next_seed_id;
        *next_seed_id = next_seed_id.saturating_add(1);
        let old = slot.replace(SeedEntry {
            id,
            cache,
            active_pins: 0,
        });
        if let Some(old_seed) = old {
            if old_seed.active_pins == 0 {
                caller_destroys.push_cache(old_seed.cache);
            } else {
                draining_seeds.push(old_seed);
            }
        }
    }

    fn begin_import_checkout(&mut self) -> Option<PinnedSeed> {
        self.import_active = true;
        self.active_pins = self.active_pins.saturating_add(1);
        Self::pin_seed(&mut self.base_seed)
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
                Self::replace_seed_slot(
                    &mut self.base_seed,
                    &mut self.next_seed_id,
                    &mut self.draining_seeds,
                    cache,
                    &mut caller_destroys,
                );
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
        pin_caches: bool,
    ) -> Result<AcquiredBuildInputs, VulkanError> {
        if self.is_destroying() {
            return Err(Self::stopped_error());
        }
        let (vk_layout, vk_libraries, writes_depth_stencil) =
            state.acquire_build_inputs(layout_handle, library_handles)?;
        self.active_pins = self.active_pins.saturating_add(1);
        let (worker_cache, pending_base_seed, pinned_session_seed) = if !pin_caches {
            (None, None, None)
        } else if self.cache_control {
            (
                None,
                Self::pin_seed(&mut self.base_seed),
                Self::pin_seed(&mut self.session_seed),
            )
        } else {
            let worker_cache = self.idle_workers.pop();
            let synced_seed = worker_cache.as_ref().map_or(0, |w| w.synced_seed);
            let pending_base_seed = Self::pin_seed_if_newer(&mut self.base_seed, synced_seed);
            (worker_cache, pending_base_seed, None)
        };
        Ok(AcquiredBuildInputs {
            vk_layout,
            vk_libraries,
            writes_depth_stencil,
            worker_cache,
            pending_base_seed,
            pinned_session_seed,
        })
    }

    pub(super) fn checkout_delta_worker(&mut self) -> Option<WorkerCache> {
        self.idle_workers.pop()
    }

    pub(super) fn release_build_pin(
        &mut self,
        worker_cache: Option<WorkerCache>,
        pinned_base_seed_id: Option<u64>,
        pinned_session_seed_id: Option<u64>,
        mut ready: ReadyPipelineDestroys,
    ) -> ReleaseOutcome {
        if let Some(wc) = worker_cache {
            self.idle_workers.push(wc);
        }
        if let Some(seed_id) = pinned_base_seed_id {
            self.release_pinned_seed(seed_id, &mut ready);
        }
        if let Some(seed_id) = pinned_session_seed_id {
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

    pub(super) fn fail_pending_waiters(&mut self) {
        for waiter in self.pending_export_waiters.drain(..) {
            waiter.fail(Self::stopped_error());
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
        if let Some(seed) = self.base_seed.take() {
            ready.push_cache(seed.cache);
        }
        if let Some(seed) = self.session_seed.take() {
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
