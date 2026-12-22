// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_actor::ActorHandle;
use uvr_gfx_core::{
    GfxActorRole, GfxError, GfxOperation, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle,
};

use super::actor::PipelineTableCommand;
use super::scheduler::{MergedExportCache, PinnedSeed, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_layout::{
    create_raw_pipeline_cache, destroy_raw_pipeline_cache, export_raw_pipeline_cache,
    merge_raw_pipeline_caches,
};
use crate::pipeline_retire::{PipelineStores, ReadyPipelineDestroys};

pub(super) trait PipelineCacheDevice {
    fn create_pipeline_cache(
        &self,
        initial_data: &[u8],
        operation: GfxOperation,
    ) -> Result<vk::PipelineCache, VulkanError>;
    fn merge_pipeline_caches(
        &self,
        dst_cache: vk::PipelineCache,
        sources: &[vk::PipelineCache],
    ) -> Result<(), VulkanError>;
    fn export_pipeline_cache(&self, cache: vk::PipelineCache) -> Result<Vec<u8>, VulkanError>;
    fn destroy_pipeline_cache(&self, cache: vk::PipelineCache);
    fn destroy_ready(&self, ready: ReadyPipelineDestroys);
}

impl PipelineCacheDevice for ash::Device {
    fn create_pipeline_cache(
        &self,
        initial_data: &[u8],
        operation: GfxOperation,
    ) -> Result<vk::PipelineCache, VulkanError> {
        create_raw_pipeline_cache(self, initial_data, operation)
    }

    fn merge_pipeline_caches(
        &self,
        dst_cache: vk::PipelineCache,
        sources: &[vk::PipelineCache],
    ) -> Result<(), VulkanError> {
        merge_raw_pipeline_caches(self, dst_cache, sources)
    }

    fn export_pipeline_cache(&self, cache: vk::PipelineCache) -> Result<Vec<u8>, VulkanError> {
        export_raw_pipeline_cache(self, cache)
    }

    fn destroy_pipeline_cache(&self, cache: vk::PipelineCache) {
        destroy_raw_pipeline_cache(self, cache);
    }

    fn destroy_ready(&self, ready: ReadyPipelineDestroys) {
        ready.destroy_all(self);
    }
}

pub(super) fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

fn alloc_next_id(slot: &mut Option<NonZeroU64>) -> Result<NonZeroU64, VulkanError> {
    let id = slot.ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
    *slot = id.checked_add(1);
    Ok(id)
}

pub(super) struct AcquiredBuildInputs {
    pub(super) vk_layout: vk::PipelineLayout,
    pub(super) vk_libraries: Vec<vk::Pipeline>,
    pub(super) writes_depth_stencil: bool,
    pub(super) worker_cache: Option<WorkerCache>,
    pub(super) pending_seed: Option<PinnedSeed>,
}

pub(super) struct PipelineTableState {
    pub(super) stores: PipelineStores,
    next_layout_id: Option<NonZeroU64>,
    next_library_id: Option<NonZeroU64>,
    next_pipeline_id: Option<NonZeroU64>,
}

impl PipelineTableState {
    pub(super) fn new() -> Self {
        Self {
            stores: PipelineStores::new(),
            next_layout_id: Some(NonZeroU64::MIN),
            next_library_id: Some(NonZeroU64::MIN),
            next_pipeline_id: Some(NonZeroU64::MIN),
        }
    }

    pub(super) fn alloc_layout_handle(&mut self) -> Result<PipelineLayoutHandle, VulkanError> {
        alloc_next_id(&mut self.next_layout_id).map(PipelineLayoutHandle::new)
    }

    pub(super) fn alloc_library_handle(&mut self) -> Result<PipelineLibraryHandle, VulkanError> {
        alloc_next_id(&mut self.next_library_id).map(PipelineLibraryHandle::new)
    }

    pub(super) fn alloc_pipeline_handle(&mut self) -> Result<PipelineHandle, VulkanError> {
        alloc_next_id(&mut self.next_pipeline_id).map(PipelineHandle::new)
    }

    fn lookup_layout(
        &self,
        handle: PipelineLayoutHandle,
    ) -> Result<vk::PipelineLayout, VulkanError> {
        self.stores
            .layouts
            .get(&handle)
            .map(|r| r.layout)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))
    }

    pub(super) fn acquire_build_inputs(
        &mut self,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Result<(vk::PipelineLayout, Vec<vk::Pipeline>, bool), VulkanError> {
        let vk_layout = self.lookup_layout(layout_handle)?;
        let mut vk_libraries = Vec::with_capacity(library_handles.len());
        let mut writes_depth_stencil = false;
        for &lib_handle in library_handles {
            let (vk_lib, lib_writes_ds) = self
                .stores
                .libraries
                .get(&lib_handle)
                .map(|r| (r.pipeline, r.writes_depth_stencil))
                .ok_or_else(|| {
                    pipe_err(PipelineErrorKind::InvalidPipelineLibraryHandle { handle: lib_handle })
                })?;
            vk_libraries.push(vk_lib);
            writes_depth_stencil |= lib_writes_ds;
        }
        if let Some(layout_rec) = self.stores.layouts.get_mut(&layout_handle) {
            layout_rec.active_builds = layout_rec.active_builds.saturating_add(1);
        }
        for &lib_handle in library_handles {
            if let Some(lib_rec) = self.stores.libraries.get_mut(&lib_handle) {
                lib_rec.active_builds = lib_rec.active_builds.saturating_add(1);
            }
        }
        Ok((vk_layout, vk_libraries, writes_depth_stencil))
    }
}

struct ImportPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    new_cache: Option<vk::PipelineCache>,
    pinned_prev_seed_id: Option<u64>,
    commit_new_cache: bool,
}

impl<D: PipelineCacheDevice> Drop for ImportPin<'_, D> {
    fn drop(&mut self) {
        let cache = self.new_cache.take();
        let (send_cache, local_destroy) = if self.commit_new_cache {
            (cache, None)
        } else {
            (None, cache)
        };
        if let Some(unused) = local_destroy {
            self.device.destroy_pipeline_cache(unused);
        }
        let pinned_prev_seed_id = self.pinned_prev_seed_id;
        match self.actor.ask(|reply| PipelineTableCommand::FinishImport {
            new_cache: send_cache,
            pinned_prev_seed_id,
            reply,
        }) {
            Ok(ready) => self.device.destroy_ready(ready),
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed to finish pipeline cache import: {err}");
                if let Some(unadopted) = send_cache {
                    self.device.destroy_pipeline_cache(unadopted);
                }
            }
        }
    }
}

pub(super) fn import_pipeline_cache_with<D: PipelineCacheDevice>(
    actor: &ActorHandle<PipelineTableCommand>,
    device: &D,
    data: &[u8],
) -> Result<(), VulkanError> {
    if data.is_empty() {
        return Ok(());
    }
    let new_cache = device.create_pipeline_cache(data, GfxOperation::ImportPipelineCache)?;
    let prev_seed = match actor
        .ask(|reply| PipelineTableCommand::AcquireImport { reply })
        .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
        .and_then(|inner| inner)
    {
        Ok(prev) => prev,
        Err(err) => {
            device.destroy_pipeline_cache(new_cache);
            return Err(err);
        }
    };
    let mut pin = ImportPin {
        actor,
        device,
        new_cache: Some(new_cache),
        pinned_prev_seed_id: prev_seed.map(|s| s.id),
        commit_new_cache: false,
    };
    if let Some(prev) = prev_seed {
        device.merge_pipeline_caches(new_cache, &[prev.cache])?;
    }
    pin.commit_new_cache = true;
    drop(pin);
    Ok(())
}

pub(super) struct PipelineBuildPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    layout_handle: PipelineLayoutHandle,
    vk_layout: vk::PipelineLayout,
    library_handles: Vec<PipelineLibraryHandle>,
    vk_libraries: Vec<vk::Pipeline>,
    writes_depth_stencil: bool,
    worker_cache: Option<WorkerCache>,
    pinned_seed_id: Option<u64>,
}

impl<'a, D: PipelineCacheDevice> PipelineBuildPin<'a, D> {
    pub(super) fn acquire(
        actor: &'a ActorHandle<PipelineTableCommand>,
        device: &'a D,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Result<Self, VulkanError> {
        let owned_libraries = library_handles.to_vec();
        let acquired = actor
            .ask(|reply| PipelineTableCommand::AcquireBuildPin {
                layout_handle,
                library_handles: owned_libraries.clone(),
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        let mut pin = Self {
            actor,
            device,
            layout_handle,
            vk_layout: acquired.vk_layout,
            library_handles: owned_libraries,
            vk_libraries: acquired.vk_libraries,
            writes_depth_stencil: acquired.writes_depth_stencil,
            worker_cache: acquired.worker_cache,
            pinned_seed_id: acquired.pending_seed.map(|s| s.id),
        };
        if pin.worker_cache.is_none() {
            let handle = device.create_pipeline_cache(&[], GfxOperation::CreatePipelineCache)?;
            pin.worker_cache = Some(WorkerCache {
                handle,
                synced_seed: 0,
                dirty: false,
            });
        }
        if let Some(seed) = acquired.pending_seed
            && let Some(wc) = pin.worker_cache.as_mut()
        {
            device.merge_pipeline_caches(wc.handle, &[seed.cache])?;
            wc.synced_seed = seed.id;
        }
        Ok(pin)
    }

    pub(super) const fn vk_layout(&self) -> vk::PipelineLayout {
        self.vk_layout
    }

    pub(super) fn vk_libraries(&self) -> &[vk::Pipeline] {
        &self.vk_libraries
    }

    pub(super) const fn writes_depth_stencil(&self) -> bool {
        self.writes_depth_stencil
    }

    pub(super) fn cache(&self) -> vk::PipelineCache {
        self.worker_cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |w| w.handle)
    }

    pub(super) fn mark_dirty(&mut self) {
        if let Some(wc) = self.worker_cache.as_mut() {
            wc.dirty = true;
        }
    }
}

impl<D: PipelineCacheDevice> Drop for PipelineBuildPin<'_, D> {
    fn drop(&mut self) {
        let layout_handle = self.layout_handle;
        let library_handles = std::mem::take(&mut self.library_handles);
        let worker_cache = self.worker_cache.take();
        let worker_handle = worker_cache.map(|wc| wc.handle);
        let pinned_seed_id = self.pinned_seed_id;
        match self
            .actor
            .ask(|reply| PipelineTableCommand::ReleaseBuildPin {
                layout_handle,
                library_handles,
                worker_cache,
                pinned_seed_id,
                reply,
            }) {
            Ok(ready) => self.device.destroy_ready(ready),
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed to release pipeline build pin: {err}");
                if let Some(handle) = worker_handle {
                    self.device.destroy_pipeline_cache(handle);
                }
            }
        }
    }
}

pub(super) struct CacheExportPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    merged_cache: Option<MergedExportCache>,
    dirty_workers: Vec<WorkerCache>,
    pending_seed: Option<PinnedSeed>,
    pinned_seed_id: Option<u64>,
}

impl<'a, D: PipelineCacheDevice> CacheExportPin<'a, D> {
    pub(super) fn acquire(
        actor: &'a ActorHandle<PipelineTableCommand>,
        device: &'a D,
    ) -> Result<Self, VulkanError> {
        let checkout = actor
            .ask(|reply| PipelineTableCommand::AcquireCacheExport { reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        Ok(Self {
            actor,
            device,
            merged_cache: checkout.merged_cache,
            dirty_workers: checkout.dirty_workers,
            pending_seed: checkout.pending_seed,
            pinned_seed_id: checkout.pending_seed.map(|s| s.id),
        })
    }

    pub(super) fn export(&mut self) -> Result<Vec<u8>, VulkanError> {
        if self.merged_cache.is_none() && self.dirty_workers.is_empty() {
            return match self.pending_seed {
                Some(seed) => self.device.export_pipeline_cache(seed.cache),
                None => Ok(Vec::new()),
            };
        }

        let dst_handle = if let Some(mc) = self.merged_cache.as_ref() {
            mc.handle
        } else {
            let handle = self
                .device
                .create_pipeline_cache(&[], GfxOperation::ExportPipelineCache)?;
            self.merged_cache = Some(MergedExportCache {
                handle,
                synced_seed: 0,
            });
            handle
        };

        let source_count = usize::from(self.pending_seed.is_some()) + self.dirty_workers.len();
        if source_count > 0 {
            let mut sources = Vec::with_capacity(source_count);
            if let Some(seed) = self.pending_seed {
                sources.push(seed.cache);
            }
            sources.extend(self.dirty_workers.iter().map(|w| w.handle));

            self.device.merge_pipeline_caches(dst_handle, &sources)?;

            if let Some(seed) = self.pending_seed.take()
                && let Some(mc) = self.merged_cache.as_mut()
            {
                mc.synced_seed = seed.id;
            }
            if !self.dirty_workers.is_empty() {
                for worker in &mut self.dirty_workers {
                    worker.dirty = false;
                }
                let workers = std::mem::take(&mut self.dirty_workers);
                let backup = workers.clone();
                if let Err(err) = self
                    .actor
                    .ask(|reply| PipelineTableCommand::ReturnExportWorkers { workers, reply })
                {
                    eprintln!("uvr-gfx-vulkan: failed to return export workers: {err}");
                    self.dirty_workers = backup;
                }
            }
        }

        self.device.export_pipeline_cache(dst_handle)
    }
}

impl<D: PipelineCacheDevice> Drop for CacheExportPin<'_, D> {
    fn drop(&mut self) {
        let merged_cache = self.merged_cache.take();
        let merged_handle = merged_cache.map(|mc| mc.handle);
        let remaining_workers = std::mem::take(&mut self.dirty_workers);
        let worker_handles: Vec<vk::PipelineCache> =
            remaining_workers.iter().map(|w| w.handle).collect();
        let pinned_seed_id = self.pinned_seed_id;
        match self
            .actor
            .ask(|reply| PipelineTableCommand::ReleaseCacheExport {
                merged_cache,
                remaining_workers,
                pinned_seed_id,
                reply,
            }) {
            Ok(ready) => self.device.destroy_ready(ready),
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed to release pipeline cache export pin: {err}");
                if let Some(handle) = merged_handle {
                    self.device.destroy_pipeline_cache(handle);
                }
                for handle in worker_handles {
                    self.device.destroy_pipeline_cache(handle);
                }
            }
        }
    }
}
