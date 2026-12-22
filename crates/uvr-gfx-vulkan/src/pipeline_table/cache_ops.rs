// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_actor::ActorHandle;
use uvr_gfx_core::{GfxActorRole, GfxOperation};

use super::actor::PipelineTableCommand;
use super::scheduler::{MergedExportCache, PinnedSeed, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_layout::{
    create_raw_pipeline_cache, destroy_raw_pipeline_cache, export_raw_pipeline_cache,
    merge_raw_pipeline_caches,
};
use crate::pipeline_retire::ReadyPipelineDestroys;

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

struct TempCacheList<'a, D: PipelineCacheDevice> {
    device: &'a D,
    caches: Vec<vk::PipelineCache>,
}

impl<'a, D: PipelineCacheDevice> TempCacheList<'a, D> {
    const fn new(device: &'a D) -> Self {
        Self {
            device,
            caches: Vec::new(),
        }
    }

    fn push(&mut self, cache: vk::PipelineCache) {
        self.caches.push(cache);
    }

    fn as_slice(&self) -> &[vk::PipelineCache] {
        &self.caches
    }
}

impl<D: PipelineCacheDevice> Drop for TempCacheList<'_, D> {
    fn drop(&mut self) {
        for cache in self.caches.drain(..) {
            self.device.destroy_pipeline_cache(cache);
        }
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
    import_pipeline_cache_batch_with(actor, device, &[data])
}

pub(super) fn import_pipeline_cache_batch_with<D: PipelineCacheDevice>(
    actor: &ActorHandle<PipelineTableCommand>,
    device: &D,
    blobs: &[&[u8]],
) -> Result<(), VulkanError> {
    let non_empty: Vec<&[u8]> = blobs.iter().copied().filter(|b| !b.is_empty()).collect();
    let Some((&first_blob, rest_blobs)) = non_empty.split_first() else {
        return Ok(());
    };
    let mut extra_caches = TempCacheList::new(device);
    for blob in rest_blobs {
        let temp = device.create_pipeline_cache(blob, GfxOperation::ImportPipelineCache)?;
        extra_caches.push(temp);
    }
    let dst_cache = device.create_pipeline_cache(first_blob, GfxOperation::ImportPipelineCache)?;
    let prev_seed = match actor
        .ask(|reply| PipelineTableCommand::AcquireImport { reply })
        .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))
        .and_then(|inner| inner)
    {
        Ok(prev) => prev,
        Err(err) => {
            device.destroy_pipeline_cache(dst_cache);
            return Err(err);
        }
    };
    let mut pin = ImportPin {
        actor,
        device,
        new_cache: Some(dst_cache),
        pinned_prev_seed_id: prev_seed.map(|s| s.id),
        commit_new_cache: false,
    };
    let source_count = usize::from(prev_seed.is_some()) + extra_caches.as_slice().len();
    if source_count > 0 {
        let mut sources = Vec::with_capacity(source_count);
        if let Some(prev) = prev_seed {
            sources.push(prev.cache);
        }
        sources.extend_from_slice(extra_caches.as_slice());
        device.merge_pipeline_caches(dst_cache, &sources)?;
    }
    pin.commit_new_cache = true;
    drop(pin);
    drop(extra_caches);
    Ok(())
}

pub(super) fn merge_pipeline_cache_blobs_with<D: PipelineCacheDevice>(
    device: &D,
    blobs: &[&[u8]],
) -> Result<Option<Vec<u8>>, VulkanError> {
    let non_empty: Vec<&[u8]> = blobs.iter().copied().filter(|b| !b.is_empty()).collect();
    if non_empty.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if non_empty.len() == 1 {
        return Ok(Some(non_empty[0].to_vec()));
    }
    let mut temp_caches = TempCacheList::new(device);
    let dst = device.create_pipeline_cache(&[], GfxOperation::MergePipelineCaches)?;
    temp_caches.push(dst);
    let mut sources = Vec::with_capacity(non_empty.len());
    for blob in non_empty {
        let src = device.create_pipeline_cache(blob, GfxOperation::MergePipelineCaches)?;
        temp_caches.push(src);
        sources.push(src);
    }
    device.merge_pipeline_caches(dst, &sources)?;
    let merged = device.export_pipeline_cache(dst)?;
    drop(temp_caches);
    Ok(Some(merged))
}

pub(super) struct CacheExportPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    merged_cache: Option<MergedExportCache>,
    dirty_workers: Vec<WorkerCache>,
    pending_base_seed: Option<PinnedSeed>,
    pending_session_seed: Option<PinnedSeed>,
    pinned_base_seed_id: Option<u64>,
    pinned_session_seed_id: Option<u64>,
    cache_control: bool,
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
            pending_base_seed: checkout.pending_base_seed,
            pending_session_seed: checkout.pending_session_seed,
            pinned_base_seed_id: checkout.pending_base_seed.map(|s| s.id),
            pinned_session_seed_id: checkout.pending_session_seed.map(|s| s.id),
            cache_control: checkout.cache_control,
        })
    }

    pub(super) fn export(&mut self) -> Result<Vec<u8>, VulkanError> {
        if self.merged_cache.is_none() && self.dirty_workers.is_empty() {
            match (self.pending_base_seed, self.pending_session_seed) {
                (None, None) => return Ok(Vec::new()),
                (Some(base), None) => return self.device.export_pipeline_cache(base.cache),
                (None, Some(session)) => return self.device.export_pipeline_cache(session.cache),
                (Some(_), Some(_)) => {}
            }
        }

        let dst_handle = if let Some(mc) = self.merged_cache.as_ref() {
            mc.handle
        } else {
            let handle = self
                .device
                .create_pipeline_cache(&[], GfxOperation::ExportPipelineCache)?;
            self.merged_cache = Some(MergedExportCache {
                handle,
                synced_base_seed: 0,
                synced_session_seed: 0,
            });
            handle
        };

        let source_count = usize::from(self.pending_base_seed.is_some())
            + usize::from(self.pending_session_seed.is_some())
            + self.dirty_workers.len();
        if source_count > 0 {
            let mut sources = Vec::with_capacity(source_count);
            if let Some(seed) = self.pending_base_seed {
                sources.push(seed.cache);
            }
            if let Some(seed) = self.pending_session_seed {
                sources.push(seed.cache);
            }
            sources.extend(self.dirty_workers.iter().map(|w| w.handle));

            self.device.merge_pipeline_caches(dst_handle, &sources)?;

            if let Some(seed) = self.pending_base_seed.take()
                && let Some(mc) = self.merged_cache.as_mut()
            {
                mc.synced_base_seed = seed.id;
            }
            if let Some(seed) = self.pending_session_seed.take()
                && let Some(mc) = self.merged_cache.as_mut()
            {
                mc.synced_session_seed = seed.id;
            }
            if !self.dirty_workers.is_empty() {
                if !self.cache_control {
                    for worker in &mut self.dirty_workers {
                        worker.dirty = false;
                    }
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
        let pinned_base_seed_id = self.pinned_base_seed_id;
        let pinned_session_seed_id = self.pinned_session_seed_id;
        match self
            .actor
            .ask(|reply| PipelineTableCommand::ReleaseCacheExport {
                merged_cache,
                remaining_workers,
                pinned_base_seed_id,
                pinned_session_seed_id,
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

pub(super) struct CacheDeltaExportPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    dirty_workers: Vec<WorkerCache>,
    prev_session_seed: Option<PinnedSeed>,
    committed_session_seed: Option<vk::PipelineCache>,
    consume_dirty_workers: bool,
}

impl<'a, D: PipelineCacheDevice> CacheDeltaExportPin<'a, D> {
    pub(super) fn acquire(
        actor: &'a ActorHandle<PipelineTableCommand>,
        device: &'a D,
    ) -> Result<Option<Self>, VulkanError> {
        let checkout = actor
            .ask(|reply| PipelineTableCommand::AcquireDeltaExport { reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        Ok(checkout.map(|c| Self {
            actor,
            device,
            dirty_workers: c.dirty_workers,
            prev_session_seed: c.prev_session_seed,
            committed_session_seed: None,
            consume_dirty_workers: false,
        }))
    }

    pub(super) fn export_delta(&mut self) -> Result<Vec<u8>, VulkanError> {
        let delta_merged = self
            .device
            .create_pipeline_cache(&[], GfxOperation::ExportPipelineCache)?;
        let dirty_handles: Vec<vk::PipelineCache> =
            self.dirty_workers.iter().map(|w| w.handle).collect();
        if let Err(err) = self
            .device
            .merge_pipeline_caches(delta_merged, &dirty_handles)
        {
            self.device.destroy_pipeline_cache(delta_merged);
            return Err(err);
        }
        let delta_bytes = match self.device.export_pipeline_cache(delta_merged) {
            Ok(bytes) => bytes,
            Err(err) => {
                self.device.destroy_pipeline_cache(delta_merged);
                return Err(err);
            }
        };
        if let Some(prev) = self.prev_session_seed
            && let Err(err) = self
                .device
                .merge_pipeline_caches(delta_merged, &[prev.cache])
        {
            self.device.destroy_pipeline_cache(delta_merged);
            return Err(err);
        }
        self.committed_session_seed = Some(delta_merged);
        self.consume_dirty_workers = true;
        Ok(delta_bytes)
    }
}

impl<D: PipelineCacheDevice> Drop for CacheDeltaExportPin<'_, D> {
    fn drop(&mut self) {
        let new_session_seed = self.committed_session_seed.take();
        let workers = std::mem::take(&mut self.dirty_workers);
        let (returned_workers, consumed_workers) = if self.consume_dirty_workers {
            (Vec::new(), workers)
        } else {
            (workers, Vec::new())
        };
        let returned_backup: Vec<vk::PipelineCache> =
            returned_workers.iter().map(|w| w.handle).collect();
        let pinned_prev_session_seed_id = self.prev_session_seed.map(|s| s.id);
        match self
            .actor
            .ask(|reply| PipelineTableCommand::ReleaseDeltaExport {
                new_session_seed,
                returned_workers,
                pinned_prev_session_seed_id,
                reply,
            }) {
            Ok(ready) => self.device.destroy_ready(ready),
            Err(err) => {
                eprintln!(
                    "uvr-gfx-vulkan: failed to release pipeline cache delta export pin: {err}"
                );
                if let Some(unadopted) = new_session_seed {
                    self.device.destroy_pipeline_cache(unadopted);
                }
                for handle in returned_backup {
                    self.device.destroy_pipeline_cache(handle);
                }
            }
        }
        for worker in consumed_workers {
            self.device.destroy_pipeline_cache(worker.handle);
        }
    }
}
