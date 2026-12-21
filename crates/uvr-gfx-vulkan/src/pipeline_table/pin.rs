// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_actor::{ActorHandle, reply_channel};
use uvr_gfx_core::{
    GfxActorRole, GfxError, GfxOperation, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle,
};

use super::actor::PipelineTableCommand;
use super::scheduler::{MergedExportCache, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_layout::{
    create_raw_pipeline_cache, destroy_raw_pipeline_cache, export_raw_pipeline_cache,
    merge_raw_pipeline_caches,
};
use crate::pipeline_retire::{PipelineStores, ReadyPipelineDestroys};

pub(super) trait PipelineCacheDevice: Send + 'static {
    fn create_pipeline_cache(
        &self,
        initial_data: &[u8],
        operation: GfxOperation,
    ) -> Result<vk::PipelineCache, VulkanError>;
    fn merge_pipeline_caches(
        &self,
        dst_cache: vk::PipelineCache,
        sources: &[vk::PipelineCache],
        operation: GfxOperation,
    ) -> Result<(), VulkanError>;
    fn export_pipeline_cache(&self, cache: vk::PipelineCache) -> Result<Vec<u8>, VulkanError>;
    fn destroy_pipeline_cache(&self, cache: vk::PipelineCache);
    fn destroy_ready(&self, ready: ReadyPipelineDestroys);
    fn wait_device_idle_on_abrupt_exit(&self) -> Result<(), vk::Result>;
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
        operation: GfxOperation,
    ) -> Result<(), VulkanError> {
        merge_raw_pipeline_caches(self, dst_cache, sources, operation)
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

    fn wait_device_idle_on_abrupt_exit(&self) -> Result<(), vk::Result> {
        // SAFETY: Abrupt exit or unwind must wait for device idle before destroying owned pipeline handles.
        unsafe { self.device_wait_idle() }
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
    pub(super) worker_cache: Option<WorkerCache>,
    pub(super) pending_imports: Vec<vk::PipelineCache>,
    pub(super) target_imports: usize,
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
    ) -> Result<(vk::PipelineLayout, Vec<vk::Pipeline>), VulkanError> {
        let vk_layout = self.lookup_layout(layout_handle)?;
        let mut vk_libraries = Vec::with_capacity(library_handles.len());
        for &lib_handle in library_handles {
            let vk_lib = self
                .stores
                .libraries
                .get(&lib_handle)
                .map(|r| r.pipeline)
                .ok_or_else(|| {
                    pipe_err(PipelineErrorKind::InvalidPipelineLibraryHandle { handle: lib_handle })
                })?;
            vk_libraries.push(vk_lib);
        }
        if let Some(layout_rec) = self.stores.layouts.get_mut(&layout_handle) {
            layout_rec.active_builds = layout_rec.active_builds.saturating_add(1);
        }
        for &lib_handle in library_handles {
            if let Some(lib_rec) = self.stores.libraries.get_mut(&lib_handle) {
                lib_rec.active_builds = lib_rec.active_builds.saturating_add(1);
            }
        }
        Ok((vk_layout, vk_libraries))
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
    let cache = device.create_pipeline_cache(data, GfxOperation::ImportPipelineCache)?;
    let res = actor
        .ask(|reply| PipelineTableCommand::RegisterImportedCache { cache, reply })
        .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
        .and_then(|inner| inner);
    if res.is_err() {
        device.destroy_pipeline_cache(cache);
    }
    res
}

pub(super) struct PipelineBuildPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    layout_handle: PipelineLayoutHandle,
    vk_layout: vk::PipelineLayout,
    library_handles: Vec<PipelineLibraryHandle>,
    vk_libraries: Vec<vk::Pipeline>,
    worker_cache: Option<WorkerCache>,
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
            worker_cache: acquired.worker_cache,
        };
        if pin.worker_cache.is_none() {
            let handle = device.create_pipeline_cache(&[], GfxOperation::CreatePipelineCache)?;
            pin.worker_cache = Some(WorkerCache {
                handle,
                synced_imports: 0,
                dirty: false,
            });
        }
        if !acquired.pending_imports.is_empty()
            && let Some(wc) = pin.worker_cache.as_mut()
        {
            device.merge_pipeline_caches(
                wc.handle,
                &acquired.pending_imports,
                GfxOperation::CreatePipelineCache,
            )?;
            wc.synced_imports = acquired.target_imports;
        }
        Ok(pin)
    }

    pub(super) const fn vk_layout(&self) -> vk::PipelineLayout {
        self.vk_layout
    }

    pub(super) fn vk_libraries(&self) -> &[vk::Pipeline] {
        &self.vk_libraries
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
        let (reply, rx) = reply_channel();
        match self.actor.tell(PipelineTableCommand::ReleaseBuildPin {
            layout_handle,
            library_handles,
            worker_cache,
            reply,
        }) {
            Ok(()) => match rx.recv() {
                Ok(ready) => self.device.destroy_ready(ready),
                Err(err) => {
                    eprintln!("uvr-gfx-vulkan: failed to receive build pin destroys: {err}");
                }
            },
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed to release pipeline build pin: {err}");
                if let PipelineTableCommand::ReleaseBuildPin {
                    worker_cache: Some(wc),
                    ..
                } = err.into_inner()
                {
                    self.device.destroy_pipeline_cache(wc.handle);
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
    unmerged_exports: Vec<vk::PipelineCache>,
    pending_imports: Vec<vk::PipelineCache>,
    target_imports: usize,
    has_unique_data: bool,
}

impl<'a, D: PipelineCacheDevice> CacheExportPin<'a, D> {
    pub(super) fn acquire(
        actor: &'a ActorHandle<PipelineTableCommand>,
        device: &'a D,
    ) -> Result<Self, VulkanError> {
        let checkout = actor
            .ask(|reply| PipelineTableCommand::AcquireCacheExport { reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        let has_unique_data = checkout.merged_cache.is_some();
        Ok(Self {
            actor,
            device,
            merged_cache: checkout.merged_cache,
            dirty_workers: checkout.dirty_workers,
            unmerged_exports: checkout.unmerged_exports,
            pending_imports: checkout.pending_imports,
            target_imports: checkout.target_imports,
            has_unique_data,
        })
    }

    pub(super) fn export(&mut self) -> Result<Vec<u8>, VulkanError> {
        if self.merged_cache.is_none()
            && self.dirty_workers.is_empty()
            && self.unmerged_exports.is_empty()
            && self.pending_imports.len() == 1
        {
            return self.device.export_pipeline_cache(self.pending_imports[0]);
        }

        let dst_handle = if let Some(mc) = self.merged_cache.as_ref() {
            mc.handle
        } else {
            let handle = self
                .device
                .create_pipeline_cache(&[], GfxOperation::ExportPipelineCache)?;
            self.merged_cache = Some(MergedExportCache {
                handle,
                synced_imports: 0,
            });
            handle
        };

        let source_count =
            self.pending_imports.len() + self.dirty_workers.len() + self.unmerged_exports.len();
        if source_count > 0 {
            let mut sources = Vec::with_capacity(source_count);
            sources.extend_from_slice(&self.pending_imports);
            sources.extend(self.dirty_workers.iter().map(|w| w.handle));
            sources.extend_from_slice(&self.unmerged_exports);

            self.device.merge_pipeline_caches(
                dst_handle,
                &sources,
                GfxOperation::ExportPipelineCache,
            )?;

            if let Some(mc) = self.merged_cache.as_mut() {
                mc.synced_imports = self.target_imports;
            }
            if !self.dirty_workers.is_empty() || !self.unmerged_exports.is_empty() {
                self.has_unique_data = true;
            }
            self.pending_imports.clear();
            for cache in self.unmerged_exports.drain(..) {
                self.device.destroy_pipeline_cache(cache);
            }
            if !self.dirty_workers.is_empty() {
                for worker in &mut self.dirty_workers {
                    worker.dirty = false;
                }
                let workers = std::mem::take(&mut self.dirty_workers);
                if let Err(err) = self
                    .actor
                    .tell(PipelineTableCommand::ReturnExportWorkers { workers })
                {
                    eprintln!("uvr-gfx-vulkan: failed to return export workers: {err}");
                    if let PipelineTableCommand::ReturnExportWorkers { workers } = err.into_inner()
                    {
                        self.dirty_workers = workers;
                    }
                }
            }
        }

        self.device.export_pipeline_cache(dst_handle)
    }
}

impl<D: PipelineCacheDevice> Drop for CacheExportPin<'_, D> {
    fn drop(&mut self) {
        let merged_cache = self.merged_cache.take();
        let remaining_workers = std::mem::take(&mut self.dirty_workers);
        let remaining_unmerged = std::mem::take(&mut self.unmerged_exports);
        let has_unique_data = self.has_unique_data;
        let (reply, rx) = reply_channel();
        match self.actor.tell(PipelineTableCommand::ReleaseCacheExport {
            merged_cache,
            remaining_workers,
            remaining_unmerged,
            has_unique_data,
            reply,
        }) {
            Ok(()) => match rx.recv() {
                Ok(ready) => self.device.destroy_ready(ready),
                Err(err) => {
                    eprintln!("uvr-gfx-vulkan: failed to receive cache export destroys: {err}");
                }
            },
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: failed to release pipeline cache export pin: {err}");
                if let PipelineTableCommand::ReleaseCacheExport {
                    merged_cache,
                    remaining_workers,
                    remaining_unmerged,
                    ..
                } = err.into_inner()
                {
                    if let Some(mc) = merged_cache {
                        self.device.destroy_pipeline_cache(mc.handle);
                    }
                    for worker in remaining_workers {
                        self.device.destroy_pipeline_cache(worker.handle);
                    }
                    for cache in remaining_unmerged {
                        self.device.destroy_pipeline_cache(cache);
                    }
                }
            }
        }
    }
}
