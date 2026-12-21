// SPDX-License-Identifier: MIT

mod pin;

use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary, DrawVariantKey, GfxError,
    GfxOperation, GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineHandle,
    PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart,
    PipelineLinkMode, PipelineStateDescriptor, SubmissionTicket,
};

use self::pin::{PipelineBuildPin, PipelineTableState, pipe_err};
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
    PipelineEntry, PipelineLayoutRecord, PipelineLibraryRecord, ReadyPipelineDestroys,
};
use crate::probe_queries::FormatSupport;
use crate::queue_tickets::QueueTicketSet;
use crate::sync::CompletionEngine;

pub struct PipelineTable {
    format_support: FormatSupport,
    creation_feedback: bool,
    use_viewport_with_count: bool,
    pipeline_cache: RwLock<vk::PipelineCache>,
    state: Mutex<PipelineTableState>,
}

impl PipelineTable {
    pub fn new(
        device: &ash::Device,
        format_support: FormatSupport,
        creation_feedback: bool,
        use_viewport_with_count: bool,
    ) -> Result<Self, VulkanError> {
        let info = vk::PipelineCacheCreateInfo::default();
        // SAFETY: `device` is a live logical device and empty `PipelineCacheCreateInfo` borrows nothing.
        let pipeline_cache = unsafe { device.create_pipeline_cache(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreatePipelineCache, err))?;
        Ok(Self {
            format_support,
            creation_feedback,
            use_viewport_with_count,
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

    pub fn note_submission(
        &self,
        touched: &[PipelineHandle],
        ticket: SubmissionTicket,
    ) -> Result<(), VulkanError> {
        if touched.is_empty() {
            return Ok(());
        }
        let mut state = self.lock_state()?;
        for &handle in touched {
            let layout_handle = if let Some(entry) = state.stores.pipelines.get_mut(&handle) {
                entry.last_tickets.record(ticket);
                Some(entry.layout_handle)
            } else {
                None
            };
            if let Some(lh) = layout_handle
                && let Some(layout_rec) = state.stores.layouts.get_mut(&lh)
            {
                layout_rec.last_tickets.record(ticket);
            }
        }
        Ok(())
    }

    pub fn drain_retired(
        &self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        let ready = {
            let mut state = self.lock_state()?;
            if state.stores.retired.is_empty() {
                return Ok(());
            }
            state
                .stores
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
            state.stores.layouts.extend([(
                handle,
                PipelineLayoutRecord {
                    layout,
                    set_layouts: set_layouts.clone(),
                    bindings: desc.bindings.clone(),
                    push_constant_bytes: desc.push_constant_bytes,
                    last_tickets: QueueTicketSet::default(),
                    active_builds: 0,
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

    pub fn retire_pipeline_layout(
        &self,
        completion: &CompletionEngine,
        handle: PipelineLayoutHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let mut state = self.lock_state()?;
        state
            .stores
            .retire_layout(|ticket| completion.is_completed(ticket), handle)
    }

    pub fn create_graphics_pipeline_library(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        part: &PipelineLibraryPart,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, VulkanError> {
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
        let pin = PipelineBuildPin::acquire(&self.state, device, layout_handle, &[])?;
        let raw = {
            let cache = self.read_cache()?;
            let ctx = PipelineBuildContext {
                device,
                cache: *cache,
                caps,
                format_support: self.format_support,
                creation_feedback: self.creation_feedback,
                use_viewport_with_count: self.use_viewport_with_count,
            };
            create_raw_gpl_library(&ctx, part, pin.vk_layout())?
        };
        let insert_res = self.lock_state().and_then(|mut state| {
            let handle = state.alloc_library_handle()?;
            state.stores.libraries.extend([(
                handle,
                PipelineLibraryRecord {
                    pipeline: raw.pipeline,
                    active_builds: 0,
                },
            )]);
            Ok(CreatedPipelineLibrary {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            })
        });
        if insert_res.is_err() {
            // SAFETY: Newly created library failed registration and is unreferenced.
            unsafe {
                device.destroy_pipeline(raw.pipeline, None);
            }
        }
        drop(pin);
        insert_res
    }

    pub fn destroy_pipeline_library(
        &self,
        device: &ash::Device,
        handle: PipelineLibraryHandle,
    ) -> Result<(), VulkanError> {
        let ready = {
            let mut state = self.lock_state()?;
            state.stores.retire_library(handle)?
        };
        ready.destroy_all(device);
        Ok(())
    }

    fn register_pipeline(
        &self,
        device: &ash::Device,
        pipeline: vk::Pipeline,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, VulkanError> {
        let insert_res = self.lock_state().and_then(|mut state| {
            if !state.stores.layouts.contains_key(&layout_handle) {
                return Err(pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle {
                    handle: layout_handle,
                }));
            }
            let handle = state.alloc_pipeline_handle()?;
            state.stores.pipelines.extend([(
                handle,
                PipelineEntry {
                    pipeline,
                    layout_handle,
                    last_tickets: QueueTicketSet::default(),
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
            .stores
            .pipelines
            .get(&handle)
            .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?;
        let layout_rec = state
            .stores
            .layouts
            .get(&entry.layout_handle)
            .ok_or_else(|| {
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
    ) -> Result<CreatedPipeline, VulkanError> {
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
        let pin = PipelineBuildPin::acquire(&self.state, device, layout_handle, libraries)?;
        let raw = {
            let cache = self.read_cache()?;
            create_raw_linked_graphics_pipeline(
                device,
                *cache,
                pin.vk_libraries(),
                pin.vk_layout(),
                mode,
                self.creation_feedback,
            )?
        };
        let result = self
            .register_pipeline(device, raw.pipeline, layout_handle)
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn create_monolithic_graphics_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[CompiledShaderStage],
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, VulkanError> {
        if !caps.features.contains(GpuFeatureFlags::DYNAMIC_RENDERING) {
            return Err(pipe_err(PipelineErrorKind::DynamicRenderingUnavailable));
        }
        if stages.is_empty() {
            return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
        }
        let pin = PipelineBuildPin::acquire(&self.state, device, layout_handle, &[])?;
        let raw = {
            let cache = self.read_cache()?;
            let ctx = PipelineBuildContext {
                device,
                cache: *cache,
                caps,
                format_support: self.format_support,
                creation_feedback: self.creation_feedback,
                use_viewport_with_count: self.use_viewport_with_count,
            };
            create_raw_monolithic_graphics_pipeline(&ctx, desc, variant, stages, pin.vk_layout())?
        };
        let result = self
            .register_pipeline(device, raw.pipeline, layout_handle)
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn create_compute_pipeline(
        &self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        stage: &CompiledShaderStage,
        layout_handle: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, VulkanError> {
        let pin = PipelineBuildPin::acquire(&self.state, device, layout_handle, &[])?;
        let raw = {
            let cache = self.read_cache()?;
            create_raw_compute_pipeline(
                device,
                *cache,
                caps,
                stage,
                pin.vk_layout(),
                self.creation_feedback,
            )?
        };
        let result = self
            .register_pipeline(device, raw.pipeline, layout_handle)
            .map(|handle| CreatedPipeline {
                handle,
                driver_cache_hit: raw.driver_cache_hit,
            });
        drop(pin);
        result
    }

    pub fn retire_pipeline(
        &self,
        completion: &CompletionEngine,
        handle: PipelineHandle,
    ) -> Result<ReadyPipelineDestroys, VulkanError> {
        let mut state = self.lock_state()?;
        state
            .stores
            .retire_pipeline(|ticket| completion.is_completed(ticket), handle)
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        let state = match self.state.get_mut() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.stores.destroy_all(device);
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
