// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use ash::vk;
use uvr_actor::ReplySender;

use super::scheduler::{MergedExportCache, PinScheduler, PinnedSeed, ReleaseOutcome, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;

pub(super) struct ExportCheckout {
    pub(super) merged_cache: Option<MergedExportCache>,
    pub(super) dirty_workers: Vec<WorkerCache>,
    pub(super) pending_base_seed: Option<PinnedSeed>,
    pub(super) pending_session_seed: Option<PinnedSeed>,
    pub(super) cache_control: bool,
}

pub(super) struct DeltaExportCheckout {
    pub(super) dirty_workers: Vec<WorkerCache>,
    pub(super) prev_session_seed: Option<PinnedSeed>,
}

pub(super) enum PendingExportWaiter {
    Full(ReplySender<Result<ExportCheckout, VulkanError>>),
    Delta(ReplySender<Result<Option<DeltaExportCheckout>, VulkanError>>),
}

impl PendingExportWaiter {
    pub(super) fn fail(self, err: VulkanError) {
        match self {
            Self::Full(reply) => reply.send(Err(err)),
            Self::Delta(reply) => reply.send(Err(err)),
        }
    }
}

impl PinScheduler {
    fn extract_dirty_workers(&mut self) -> Vec<WorkerCache> {
        let mut dirty_workers = Vec::new();
        let mut idx = 0;
        while idx < self.idle_workers.len() {
            if self.idle_workers[idx].dirty {
                dirty_workers.push(self.idle_workers.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        dirty_workers
    }

    fn begin_export_checkout(&mut self) -> ExportCheckout {
        self.export_active = true;
        self.active_pins = self.active_pins.saturating_add(1);
        let merged_cache = self.merged_cache.take();
        let synced_base = merged_cache.as_ref().map_or(0, |m| m.synced_base_seed);
        let synced_session = merged_cache.as_ref().map_or(0, |m| m.synced_session_seed);
        let pending_base_seed = Self::pin_seed_if_newer(&mut self.base_seed, synced_base);
        let pending_session_seed = Self::pin_seed_if_newer(&mut self.session_seed, synced_session);
        let dirty_workers = self.extract_dirty_workers();
        ExportCheckout {
            merged_cache,
            dirty_workers,
            pending_base_seed,
            pending_session_seed,
            cache_control: self.cache_control,
        }
    }

    fn begin_delta_export_checkout(&mut self) -> Option<DeltaExportCheckout> {
        let dirty_workers = self.extract_dirty_workers();
        if dirty_workers.is_empty() {
            return None;
        }
        self.export_active = true;
        self.active_pins = self.active_pins.saturating_add(1);
        let prev_session_seed = Self::pin_seed(&mut self.session_seed);
        Some(DeltaExportCheckout {
            dirty_workers,
            prev_session_seed,
        })
    }

    fn wake_next_export_waiter(&mut self) {
        while let Some(waiter) = self.pending_export_waiters.pop_front() {
            match waiter {
                PendingExportWaiter::Full(reply) => {
                    let checkout = self.begin_export_checkout();
                    reply.send(Ok(checkout));
                    return;
                }
                PendingExportWaiter::Delta(reply) => {
                    let checkout = self.begin_delta_export_checkout();
                    let activated = checkout.is_some();
                    reply.send(Ok(checkout));
                    if activated {
                        return;
                    }
                }
            }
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
            self.pending_export_waiters
                .push_back(PendingExportWaiter::Full(reply));
            return;
        }
        let checkout = self.begin_export_checkout();
        reply.send(Ok(checkout));
    }

    pub(super) fn acquire_delta_export(
        &mut self,
        reply: ReplySender<Result<Option<DeltaExportCheckout>, VulkanError>>,
    ) {
        if self.is_destroying() {
            reply.send(Err(Self::stopped_error()));
            return;
        }
        if self.export_active {
            self.pending_export_waiters
                .push_back(PendingExportWaiter::Delta(reply));
            return;
        }
        let checkout = self.begin_delta_export_checkout();
        reply.send(Ok(checkout));
    }

    pub(super) fn return_export_workers(&mut self, workers: Vec<WorkerCache>) {
        self.idle_workers.extend(workers);
    }

    pub(super) fn release_cache_export(
        &mut self,
        merged_cache: Option<MergedExportCache>,
        remaining_workers: Vec<WorkerCache>,
        pinned_base_seed_id: Option<u64>,
        pinned_session_seed_id: Option<u64>,
    ) -> ReleaseOutcome {
        self.idle_workers.extend(remaining_workers);
        if let Some(mc) = merged_cache {
            debug_assert!(self.merged_cache.is_none());
            self.merged_cache = Some(mc);
        }

        let mut caller_destroys = ReadyPipelineDestroys::default();
        if let Some(seed_id) = pinned_base_seed_id {
            self.release_pinned_seed(seed_id, &mut caller_destroys);
        }
        if let Some(seed_id) = pinned_session_seed_id {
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
        self.wake_next_export_waiter();
        ReleaseOutcome {
            caller_destroys,
            ready_destroy_all: None,
        }
    }

    pub(super) fn release_delta_export(
        &mut self,
        new_session_seed: Option<vk::PipelineCache>,
        returned_workers: Vec<WorkerCache>,
        pinned_prev_session_seed_id: Option<u64>,
    ) -> ReleaseOutcome {
        self.idle_workers.extend(returned_workers);
        let mut caller_destroys = ReadyPipelineDestroys::default();
        if let Some(prev_id) = pinned_prev_session_seed_id {
            self.release_pinned_seed(prev_id, &mut caller_destroys);
        }
        if let Some(cache) = new_session_seed
            && cache != vk::PipelineCache::null()
        {
            if self.is_destroying() {
                caller_destroys.push_cache(cache);
            } else {
                Self::replace_seed_slot(
                    &mut self.session_seed,
                    &mut self.next_seed_id,
                    &mut self.draining_seeds,
                    cache,
                    &mut caller_destroys,
                );
            }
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
        self.wake_next_export_waiter();
        ReleaseOutcome {
            caller_destroys,
            ready_destroy_all: None,
        }
    }
}
