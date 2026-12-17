// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Mutex;

use ash::vk;
use uvr_gfx_core::{
    GfxError, PipelineErrorKind, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
};

use crate::error::VulkanError;
use crate::pipeline_retire::PipelineStores;

pub(super) fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

fn alloc_next_id(slot: &mut Option<NonZeroU64>) -> Result<NonZeroU64, VulkanError> {
    let id = slot.ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
    *slot = id.checked_add(1);
    Ok(id)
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

pub(super) struct PipelineBuildPin<'a> {
    state: &'a Mutex<PipelineTableState>,
    device: &'a ash::Device,
    layout_handle: PipelineLayoutHandle,
    vk_layout: vk::PipelineLayout,
    library_handles: Vec<PipelineLibraryHandle>,
    vk_libraries: Vec<vk::Pipeline>,
}

impl<'a> PipelineBuildPin<'a> {
    pub(super) fn acquire(
        state: &'a Mutex<PipelineTableState>,
        device: &'a ash::Device,
        layout_handle: PipelineLayoutHandle,
        library_handles: &[PipelineLibraryHandle],
    ) -> Result<Self, VulkanError> {
        let mut guard = state
            .lock()
            .map_err(|_| VulkanError::from(GfxError::SynchronizationPoisoned))?;
        let (vk_layout, vk_libraries) =
            guard.acquire_build_inputs(layout_handle, library_handles)?;
        drop(guard);
        Ok(Self {
            state,
            device,
            layout_handle,
            vk_layout,
            library_handles: library_handles.to_vec(),
            vk_libraries,
        })
    }

    pub(super) const fn vk_layout(&self) -> vk::PipelineLayout {
        self.vk_layout
    }

    pub(super) fn vk_libraries(&self) -> &[vk::Pipeline] {
        &self.vk_libraries
    }
}

impl Drop for PipelineBuildPin<'_> {
    fn drop(&mut self) {
        let ready = if let Ok(mut state) = self.state.lock() {
            Some(
                state
                    .stores
                    .release_build_pins(self.layout_handle, &self.library_handles),
            )
        } else {
            None
        };
        if let Some(ready) = ready {
            ready.destroy_all(self.device);
        }
    }
}
