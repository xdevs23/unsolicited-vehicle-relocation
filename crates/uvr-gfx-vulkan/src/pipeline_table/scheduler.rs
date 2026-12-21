// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use ash::vk;
use uvr_actor::ReplySender;
use uvr_gfx_core::{GfxActorRole, PipelineLayoutHandle, PipelineLibraryHandle};

use super::pin::{AcquiredBuildInputs, PipelineTableState};
use crate::error::VulkanError;
use crate::pipeline_retire::ReadyPipelineDestroys;

#[derive(Clone, Copy)]
pub(super) struct WorkerCache {
    pub(super) handle: vk::PipelineCache,
    pub(super) synced_imports: usize,
    pub(super) dirty: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MergedExportCache {
    pub(super) handle: vk::PipelineCache,
    pub(super) synced_imports: usize,
}

pub(super) struct ExportCheckout {
    pub(super) merged_cache: Option<MergedExportCache>,
    pub(super) dirty_workers: Vec<WorkerCache>,
    pub(super) unmerged_exports: Vec<vk::PipelineCache>,
    pub(super) pending_imports: Vec<vk::PipelineCache>,
    pub(super) target_imports: usize,
}

pub(super) struct ReleaseOutcome {
    pub(super) caller_destroys: ReadyPipelineDestroys,
    pub(super) ready_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
}

pub(super) struct PinScheduler {
    active_pins: usize,
    imported_caches: Vec<vk::PipelineCache>,
    idle_workers: Vec<WorkerCache>,
    merged_cache: Option<MergedExportCache>,
    unmerged_exports: Vec<vk::PipelineCache>,
    pending_destroy_all: Option<ReplySender<ReadyPipelineDestroys>>,
    pending_destroy_batch: ReadyPipelineDestroys,
}

impl PinScheduler {
    pub(super) fn new() -> Self {
        Self {
            active_pins: 0,
            imported_caches: Vec::new(),
            idle_workers: Vec::new(),
            merged_cache: None,
            unmerged_exports: Vec::new(),
            pending_destroy_all: None,
            pending_destroy_batch: ReadyPipelineDestroys::default(),
        }
    }

    pub(super) const fn is_destroying(&self) -> bool {
        self.pending_destroy_all.is_some()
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

    pub(super) fn register_imported_cache(
        &mut self,
        cache: vk::PipelineCache,
    ) -> Result<(), VulkanError> {
        if self.is_destroying() {
            return Err(Self::stopped_error());
        }
        if cache != vk::PipelineCache::null() {
            self.imported_caches.push(cache);
        }
        Ok(())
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
        let (vk_layout, vk_libraries) =
            state.acquire_build_inputs(layout_handle, library_handles)?;
        self.active_pins = self.active_pins.saturating_add(1);
        let worker_cache = self.idle_workers.pop();
        let synced = worker_cache.as_ref().map_or(0, |w| w.synced_imports);
        let pending_imports = self.imported_caches[synced..].to_vec();
        let target_imports = self.imported_caches.len();
        Ok(AcquiredBuildInputs {
            vk_layout,
            vk_libraries,
            worker_cache,
            pending_imports,
            target_imports,
        })
    }

    pub(super) fn release_build_pin(
        &mut self,
        worker_cache: Option<WorkerCache>,
        ready: ReadyPipelineDestroys,
    ) -> ReleaseOutcome {
        if let Some(wc) = worker_cache {
            self.idle_workers.push(wc);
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

    pub(super) fn acquire_cache_export(&mut self) -> Result<ExportCheckout, VulkanError> {
        if self.is_destroying() {
            return Err(Self::stopped_error());
        }
        self.active_pins = self.active_pins.saturating_add(1);
        let merged_cache = self.merged_cache.take();
        let synced = merged_cache.as_ref().map_or(0, |m| m.synced_imports);
        let pending_imports = self.imported_caches[synced..].to_vec();
        let target_imports = self.imported_caches.len();

        let mut dirty_workers = Vec::new();
        let mut idx = 0;
        while idx < self.idle_workers.len() {
            if self.idle_workers[idx].dirty {
                dirty_workers.push(self.idle_workers.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        let unmerged_exports = std::mem::take(&mut self.unmerged_exports);
        Ok(ExportCheckout {
            merged_cache,
            dirty_workers,
            unmerged_exports,
            pending_imports,
            target_imports,
        })
    }

    pub(super) fn return_export_workers(&mut self, workers: Vec<WorkerCache>) {
        self.idle_workers.extend(workers);
    }

    pub(super) fn release_cache_export(
        &mut self,
        merged_cache: Option<MergedExportCache>,
        remaining_workers: Vec<WorkerCache>,
        remaining_unmerged: Vec<vk::PipelineCache>,
        has_unique_data: bool,
    ) -> ReleaseOutcome {
        self.idle_workers.extend(remaining_workers);
        self.unmerged_exports.extend(remaining_unmerged);

        let mut caller_destroys = ReadyPipelineDestroys::default();
        if let Some(mc) = merged_cache {
            if self.merged_cache.is_none() {
                self.merged_cache = Some(mc);
            } else if has_unique_data {
                self.unmerged_exports.push(mc.handle);
            } else {
                caller_destroys.push_cache(mc.handle);
            }
        }

        self.active_pins = self.active_pins.saturating_sub(1);
        if self.is_destroying() {
            self.pending_destroy_batch.extend(caller_destroys);
            return ReleaseOutcome {
                caller_destroys: ReadyPipelineDestroys::default(),
                ready_destroy_all: self.take_ready_destroy(),
            };
        }
        ReleaseOutcome {
            caller_destroys,
            ready_destroy_all: None,
        }
    }

    pub(super) fn begin_destroy_all(
        &mut self,
        reply: ReplySender<ReadyPipelineDestroys>,
    ) -> Option<ReplySender<ReadyPipelineDestroys>> {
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
        for cache in self.imported_caches.drain(..) {
            ready.push_cache(cache);
        }
        for worker in self.idle_workers.drain(..) {
            ready.push_cache(worker.handle);
        }
        if let Some(mc) = self.merged_cache.take() {
            ready.push_cache(mc.handle);
        }
        for cache in self.unmerged_exports.drain(..) {
            ready.push_cache(cache);
        }
    }

    pub(super) fn take_pending_destroy(&mut self) -> Option<ReplySender<ReadyPipelineDestroys>> {
        self.pending_destroy_all.take()
    }
}
