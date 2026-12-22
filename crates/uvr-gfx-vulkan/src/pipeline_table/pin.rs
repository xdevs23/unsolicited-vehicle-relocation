// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_actor::ActorHandle;
use uvr_gfx_core::{
    GfxActorRole, GfxError, GfxOperation, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle,
};

use super::actor::PipelineTableCommand;
use super::cache_ops::PipelineCacheDevice;
use super::scheduler::{PinnedSeed, WorkerCache};
use crate::error::VulkanError;
use crate::pipeline_build::{PipelineCacheRunner, RawCreatedPipeline};
use crate::pipeline_retire::PipelineStores;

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
    pub(super) pending_base_seed: Option<PinnedSeed>,
    pub(super) pinned_session_seed: Option<PinnedSeed>,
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BuildPinCacheMode {
    TwoTier { creation_feedback: bool },
    Legacy,
    None,
}

pub(super) struct PipelineBuildPin<'a, D: PipelineCacheDevice> {
    actor: &'a ActorHandle<PipelineTableCommand>,
    device: &'a D,
    cache_mode: BuildPinCacheMode,
    layout_handle: PipelineLayoutHandle,
    vk_layout: vk::PipelineLayout,
    library_handles: Vec<PipelineLibraryHandle>,
    vk_libraries: Vec<vk::Pipeline>,
    writes_depth_stencil: bool,
    worker_cache: Option<WorkerCache>,
    pinned_base_seed: Option<PinnedSeed>,
    pinned_session_seed: Option<PinnedSeed>,
}

impl<'a, D: PipelineCacheDevice> PipelineBuildPin<'a, D> {
    pub(super) fn acquire(
        actor: &'a ActorHandle<PipelineTableCommand>,
        device: &'a D,
        cache_mode: BuildPinCacheMode,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Result<Self, VulkanError> {
        let owned_libraries = library_handles.to_vec();
        let pin_caches = cache_mode != BuildPinCacheMode::None;
        let acquired = actor
            .ask(|reply| PipelineTableCommand::AcquireBuildPin {
                layout_handle,
                library_handles: owned_libraries.clone(),
                pin_caches,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))??;
        let mut pin = Self {
            actor,
            device,
            cache_mode,
            layout_handle,
            vk_layout: acquired.vk_layout,
            library_handles: owned_libraries,
            vk_libraries: acquired.vk_libraries,
            writes_depth_stencil: acquired.writes_depth_stencil,
            worker_cache: acquired.worker_cache,
            pinned_base_seed: acquired.pending_base_seed,
            pinned_session_seed: acquired.pinned_session_seed,
        };
        if cache_mode == BuildPinCacheMode::Legacy {
            if pin.worker_cache.is_none() {
                let handle =
                    device.create_pipeline_cache(&[], GfxOperation::CreatePipelineCache)?;
                pin.worker_cache = Some(WorkerCache {
                    handle,
                    synced_seed: 0,
                    dirty: false,
                });
            }
            if let Some(seed) = acquired.pending_base_seed
                && let Some(wc) = pin.worker_cache.as_mut()
            {
                device.merge_pipeline_caches(wc.handle, &[seed.cache])?;
                wc.synced_seed = seed.id;
            }
        }
        Ok(pin)
    }

    pub(super) const fn vk_layout(&self) -> vk::PipelineLayout {
        self.vk_layout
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

    pub(super) fn ensure_worker_cache(&mut self) -> Result<vk::PipelineCache, VulkanError> {
        if let Some(wc) = self.worker_cache {
            return Ok(wc.handle);
        }
        let existing = self
            .actor
            .ask(|reply| PipelineTableCommand::CheckoutDeltaWorker { reply })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::PipelineTable, source))?;
        if let Some(wc) = existing {
            self.worker_cache = Some(wc);
            return Ok(wc.handle);
        }
        let handle = self
            .device
            .create_pipeline_cache(&[], GfxOperation::CreatePipelineCache)?;
        self.worker_cache = Some(WorkerCache {
            handle,
            synced_seed: 0,
            dirty: false,
        });
        Ok(handle)
    }

    pub(super) fn build_with_cache<F>(
        &mut self,
        mut build: F,
    ) -> Result<RawCreatedPipeline, VulkanError>
    where
        F: FnMut(
            vk::PipelineCache,
            vk::PipelineCreateFlags,
            vk::PipelineLayout,
            &[vk::Pipeline],
        ) -> Result<RawCreatedPipeline, VulkanError>,
    {
        match self.cache_mode {
            BuildPinCacheMode::TwoTier { creation_feedback } => {
                for seed in [self.pinned_base_seed, self.pinned_session_seed]
                    .into_iter()
                    .flatten()
                {
                    match build(
                        seed.cache,
                        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
                        self.vk_layout,
                        &self.vk_libraries,
                    ) {
                        Ok(mut raw) => {
                            if !creation_feedback {
                                raw.driver_cache_hit = true;
                            }
                            return Ok(raw);
                        }
                        Err(VulkanError::Driver {
                            result: vk::Result::PIPELINE_COMPILE_REQUIRED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
                let worker_cache = self.ensure_worker_cache()?;
                let raw = build(
                    worker_cache,
                    vk::PipelineCreateFlags::empty(),
                    self.vk_layout,
                    &self.vk_libraries,
                )?;
                self.mark_dirty();
                Ok(raw)
            }
            BuildPinCacheMode::Legacy => {
                let raw = build(
                    self.cache(),
                    vk::PipelineCreateFlags::empty(),
                    self.vk_layout,
                    &self.vk_libraries,
                )?;
                self.mark_dirty();
                Ok(raw)
            }
            BuildPinCacheMode::None => build(
                vk::PipelineCache::null(),
                vk::PipelineCreateFlags::empty(),
                self.vk_layout,
                &self.vk_libraries,
            ),
        }
    }
}

impl<D: PipelineCacheDevice> PipelineCacheRunner for PipelineBuildPin<'_, D> {
    fn run<F>(&mut self, mut build: F) -> Result<RawCreatedPipeline, VulkanError>
    where
        F: FnMut(
            vk::PipelineCache,
            vk::PipelineCreateFlags,
        ) -> Result<RawCreatedPipeline, VulkanError>,
    {
        self.build_with_cache(|cache, extra_flags, _, _| build(cache, extra_flags))
    }
}

impl<D: PipelineCacheDevice> Drop for PipelineBuildPin<'_, D> {
    fn drop(&mut self) {
        let layout_handle = self.layout_handle;
        let library_handles = std::mem::take(&mut self.library_handles);
        let worker_cache = self.worker_cache.take();
        let worker_handle = worker_cache.map(|wc| wc.handle);
        let pinned_base_seed_id = self.pinned_base_seed.map(|s| s.id);
        let pinned_session_seed_id = self.pinned_session_seed.map(|s| s.id);
        match self
            .actor
            .ask(|reply| PipelineTableCommand::ReleaseBuildPin {
                layout_handle,
                library_handles,
                worker_cache,
                pinned_base_seed_id,
                pinned_session_seed_id,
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
