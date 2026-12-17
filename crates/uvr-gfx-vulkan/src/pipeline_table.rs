// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, DescriptorBindingSpec, DrawVariantKey, GfxError, GfxOperation,
    GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineStateDescriptor, SubmissionTicket,
};

use crate::error::VulkanError;
use crate::pipeline_build::{
    PipelineBuildContext, create_raw_compute_pipeline, create_raw_gpl_library,
    create_raw_linked_graphics_pipeline, create_raw_monolithic_graphics_pipeline,
};
use crate::pipeline_layout::{
    PipelineBundle, create_raw_pipeline_layout, destroy_set_layouts, export_raw_pipeline_cache,
    merge_raw_pipeline_cache,
};
use crate::pipeline_retire::{
    PipelineRetirementQueue, destroy_all_handles, retire_layout, retire_pipeline,
};
use crate::probe_queries::FormatSupport;
use crate::sync::CompletionEngine;

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

pub(crate) struct PipelineLayoutRecord {
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) set_layouts: Vec<vk::DescriptorSetLayout>,
    bindings: Vec<DescriptorBindingSpec>,
    push_constant_bytes: u32,
    pub(crate) last_ticket: Option<SubmissionTicket>,
}

pub(crate) struct PipelineEntry {
    pub(crate) pipeline: vk::Pipeline,
    layout_handle: PipelineLayoutHandle,
    pub(crate) last_ticket: Option<SubmissionTicket>,
}

struct PipelineTableState {
    layouts: HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    libraries: HashMap<PipelineLibraryHandle, vk::Pipeline>,
    pipelines: HashMap<PipelineHandle, PipelineEntry>,
    retired: PipelineRetirementQueue,
    next_layout_id: Option<NonZeroU64>,
    next_library_id: Option<NonZeroU64>,
    next_pipeline_id: Option<NonZeroU64>,
}

fn alloc_next_id(slot: &mut Option<NonZeroU64>) -> Result<NonZeroU64, VulkanError> {
    let id = slot.ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
    *slot = id.checked_add(1);
    Ok(id)
}

impl PipelineTableState {
    fn new() -> Self {
        Self {
            layouts: HashMap::new(),
            libraries: HashMap::new(),
            pipelines: HashMap::new(),
            retired: PipelineRetirementQueue::new(),
            next_layout_id: Some(NonZeroU64::MIN),
            next_library_id: Some(NonZeroU64::MIN),
            next_pipeline_id: Some(NonZeroU64::MIN),
        }
    }

    fn alloc_layout_handle(&mut self) -> Result<PipelineLayoutHandle, VulkanError> {
        alloc_next_id(&mut self.next_layout_id).map(PipelineLayoutHandle::new)
    }

    fn alloc_library_handle(&mut self) -> Result<PipelineLibraryHandle, VulkanError> {
        alloc_next_id(&mut self.next_library_id).map(PipelineLibraryHandle::new)
    }

    fn alloc_pipeline_handle(&mut self) -> Result<PipelineHandle, VulkanError> {
        alloc_next_id(&mut self.next_pipeline_id).map(PipelineHandle::new)
    }

    fn lookup_layout(
        &self,
        handle: PipelineLayoutHandle,
    ) -> Result<vk::PipelineLayout, VulkanError> {
        self.layouts
            .get(&handle)
            .map(|r| r.layout)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle }))
    }
}

pub struct PipelineTable {
    format_support: FormatSupport,
    pipeline_cache: RwLock<vk::PipelineCache>,
    state: Mutex<PipelineTableState>,
}

impl PipelineTable {
    pub fn new(device: &ash::Device, format_support: FormatSupport) -> Result<Self, VulkanError> {
        let info = vk::PipelineCacheCreateInfo::default();
        // SAFETY: `device` is a live logical device and empty `PipelineCacheCreateInfo` borrows nothing.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreatePipelineCache, err))?;
        Ok(Self {
            format_support,
            pipeline_cache: RwLock::new(pipeline_cache),
            state: Mutex::new(PipelineTableState::new()),
        })
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, PipelineTableState>, VulkanError> {
        self.state
            .lock()
            .map_err(|_| VulkanError::from(GfxError::SynchronizationPoisoned))
    }

    fn read_cache(&self) -> Result<RwLockReadGuard<'_, vk::PipelineCache>, VulkanError> {
        self.pipeline_cache
            .read()
            .map_err(|_| VulkanError::from(GfxError::SynchronizationPoisoned))
    }

    fn write_cache(&self) -> Result<RwLockWriteGuard<'_, vk::PipelineCache>, VulkanError> {
        self.pipeline_cache
            .write()
            .map_err(|_| VulkanError::from(GfxError::SynchronizationPoisoned))
    }

    pub fn export_pipeline_cache(&self, device: &ash::Device) -> Result<Vec<u8>, VulkanError> {
        let cache = self.read_cache()?;
        export_raw_pipeline_cache(device, *cache)
    }

    pub fn import_pipeline_cache(
        &self,
        device: &ash::Device,
        data: &[u8],
    ) -> Result<(), VulkanError> {
        if data.is_empty() {
            return Ok(());
        }
        let dst_cache = self.write_cache()?;
        merge_raw_pipeline_cache(device, *dst_cache, data)
    }

    pub fn note_submission(&self, touched: &[PipelineHandle], ticket: SubmissionTicket) {
        if touched.is_empty() {
            return;
        }
        if let Ok(mut state) = self.state.lock() {
            for &handle in touched {
                let layout_handle = if let Some(entry) = state.pipelines.get_mut(&handle) {
                    entry.last_ticket = Some(ticket);
                    Some(entry.layout_handle)
                } else {
                    None
                };
                if let Some(lh) = layout_handle
                    && let Some(layout_rec) = state.layouts.get_mut(&lh)
                {
                    layout_rec.last_ticket = Some(ticket);
                }
            }
        }
    }

    pub fn drain_retired(
        &self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        let ready = {
            let mut state = self.lock_state()?;
            if state.retired.is_empty() {
                return Ok(());
            }
            state
                .retired
                .take_ready(|ticket| completion.is_completed(ticket))?
        };
        ready.destroy_all(device);
        Ok(())
    }

    pub fn create_pipeline_layout(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, VulkanError> {
        let (layout, set_layouts) = create_raw_pipeline_layout(device, caps, desc)?;
        let insert_res = self.lock_state().and_then(|mut state| {
            let handle = state.alloc_layout_handle()?;
            state.layouts.extend([(
                handle,
                PipelineLayoutRecord {
                    layout,
                    set_layouts: set_layouts.clone(),
                    bindings: desc.bindings.clone(),
                    push_constant_bytes: desc.push_constant_bytes,
                    last_ticket: None,
                },
            )]);
            Ok(handle)
        });
        if insert_res.is_err() {
            // SAFETY: Newly created layout was never exposed to callers and is not referenced.
            unsafe {
                device.destroy_pipeline_layout(layout, None);
            }
            destroy_set_layouts(device, &set_layouts);
        }
        insert_res
    }

    pub fn destroy_pipeline_layout(
        &self,
        device: &ash::Device,
        completion: &CompletionEngine,
        handle: PipelineLayoutHandle,
    ) -> Result<(), VulkanError> {
        let ready = {
            let mut state = self.lock_state()?;
            let state = &mut *state;
            retire_layout(&mut state.layouts, &mut state.retired, completion, handle)?
        };
        ready.destroy_all(device);
        Ok(())
    }

    pub fn create_graphics_pipeline_library(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        part: &PipelineLibraryPart,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineLibraryHandle, VulkanError> {
        if !caps
            .features
            .contains(GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY)
        {
            return Err(pipe_err(
                PipelineErrorKind::GraphicsPipelineLibraryUnavailable,
            ));
        }
        if !caps.features.contains(GpuFeatureFlags::DYNAMIC_RENDERING) {
            return Err(pipe_err(PipelineErrorKind::DynamicRenderingUnavailable));
        }
        let vk_layout = {
            let table = self.lock_state()?;
            table.lookup_layout(layout_handle)?
        };
        let vk_pipeline = {
            let cache = self.read_cache()?;
            let ctx = PipelineBuildContext {
                device,
                cache: *cache,
                caps,
                format_support: self.format_support,
            };
            create_raw_gpl_library(&ctx, part, vk_layout)?
        };
        let insert_res = self.lock_state().and_then(|mut state| {
            let handle = state.alloc_library_handle()?;
            state.libraries.extend([(handle, vk_pipeline)]);
            Ok(handle)
        });
        if insert_res.is_err() {
            // SAFETY: Newly created library failed registration and is unreferenced.
            unsafe {
                device.destroy_pipeline(vk_pipeline, None);
            }
        }
        insert_res
    }

    pub fn destroy_pipeline_library(
        &self,
        device: &ash::Device,
        handle: PipelineLibraryHandle,
    ) -> Result<(), VulkanError> {
        let library = {
            let mut state = self.lock_state()?;
            state.libraries.remove(&handle).ok_or_else(|| {
                pipe_err(PipelineErrorKind::InvalidPipelineLibraryHandle { handle })
            })?
        };
        // SAFETY: Library handle was created by `device` and is removed from tracking before destroy.
        unsafe {
            device.destroy_pipeline(library, None);
        }
        Ok(())
    }

    fn register_pipeline(
        &self,
        device: &ash::Device,
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, VulkanError> {
        let insert_res = self.lock_state().and_then(|mut state| {
            let handle = state.alloc_pipeline_handle()?;
            state.pipelines.extend([(
                handle,
                PipelineEntry {
                    pipeline,
                    layout_handle,
                    last_ticket: None,
                },
            )]);
            Ok(handle)
        });
        if insert_res.is_err() {
            // SAFETY: Newly created pipeline failed registration and is unreferenced.
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
        insert_res
    }

    pub fn lookup_pipeline_bundle(
        &self,
        handle: PipelineHandle,
    ) -> Result<PipelineBundle, VulkanError> {
        let state = self.lock_state()?;
        let entry = state
            .pipelines
            .get(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?;
        let layout_rec = state.layouts.get(&entry.layout_handle).ok_or_else(|| {
            pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle {
                handle: entry.layout_handle,
            })
        })?;
        Ok(PipelineBundle {
            pipeline: entry.pipeline,
            layout: layout_rec.layout,
            set_layouts: layout_rec.set_layouts.clone(),
            bindings: layout_rec.bindings.clone(),
            push_constant_bytes: layout_rec.push_constant_bytes,
        })
    }

    pub fn link_graphics_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        libraries: &[PipelineLibraryHandle],
        layout_handle: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<PipelineHandle, VulkanError> {
        if !caps
            .features
            .contains(GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY)
        {
            return Err(pipe_err(
                PipelineErrorKind::GraphicsPipelineLibraryUnavailable,
            ));
        }
        if libraries.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyLibraryList));
        }
        let (vk_layout, vk_libs) = {
            let state = self.lock_state()?;
            let vk_layout = state.lookup_layout(layout_handle)?;
            let mut vk_libs = Vec::with_capacity(libraries.len());
            for &lib_handle in libraries {
                let &vk_lib = state.libraries.get(&lib_handle).ok_or_else(|| {
                    pipe_err(PipelineErrorKind::InvalidPipelineLibraryHandle { handle: lib_handle })
                })?;
                vk_libs.push(vk_lib);
            }
            (vk_layout, vk_libs)
        };
        let vk_pipeline = {
            let cache = self.read_cache()?;
            create_raw_linked_graphics_pipeline(device, *cache, &vk_libs, vk_layout, mode)?
        };
        self.register_pipeline(device, vk_pipeline, layout_handle)
    }

    pub fn create_monolithic_graphics_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, VulkanError> {
        if !caps.features.contains(GpuFeatureFlags::DYNAMIC_RENDERING) {
            return Err(pipe_err(PipelineErrorKind::DynamicRenderingUnavailable));
        }
        if stages.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
        }
        let vk_layout = {
            let table = self.lock_state()?;
            table.lookup_layout(layout_handle)?
        };
        let vk_pipeline = {
            let cache = self.read_cache()?;
            let ctx = PipelineBuildContext {
                device,
                cache: *cache,
                caps,
                format_support: self.format_support,
            };
            create_raw_monolithic_graphics_pipeline(&ctx, desc, variant, stages, vk_layout)?
        };
        self.register_pipeline(device, vk_pipeline, layout_handle)
    }

    pub fn create_compute_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        stage: &CompiledShaderStage,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, VulkanError> {
        let vk_layout = {
            let table = self.lock_state()?;
            table.lookup_layout(layout_handle)?
        };
        let vk_pipeline = {
            let cache = self.read_cache()?;
            create_raw_compute_pipeline(device, *cache, caps, stage, vk_layout)?
        };
        self.register_pipeline(device, vk_pipeline, layout_handle)
    }

    pub fn destroy_pipeline(
        &self,
        device: &ash::Device,
        completion: &CompletionEngine,
        handle: PipelineHandle,
    ) -> Result<(), VulkanError> {
        let ready = {
            let mut state = self.lock_state()?;
            let state = &mut *state;
            retire_pipeline(&mut state.pipelines, &mut state.retired, completion, handle)?
        };
        ready.destroy_all(device);
        Ok(())
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        let state = match self.state.get_mut() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        destroy_all_handles(
            device,
            &mut state.pipelines,
            &mut state.libraries,
            &mut state.layouts,
            &mut state.retired,
        );
        let cache = match self.pipeline_cache.get_mut() {
            Ok(c) => c,
            Err(poisoned) => poisoned.into_inner(),
        };
        if *cache != vk::PipelineCache::null() {
            // SAFETY: Device is idle and no pipelines are being created during shutdown.
            unsafe {
                device.destroy_pipeline_cache(*cache, None);
            }
            *cache = vk::PipelineCache::null();
        }
    }
}
