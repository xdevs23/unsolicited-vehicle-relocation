// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, DescriptorBindingSpec, DrawVariantKey, GfxError, GfxOperation,
    GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineStateDescriptor,
};

use crate::error::VulkanError;
use crate::pipeline_build::{
    PipelineBuildContext, create_raw_compute_pipeline, create_raw_gpl_library,
    create_raw_linked_graphics_pipeline, create_raw_monolithic_graphics_pipeline,
};
use crate::pipeline_layout::{
    PipelineBundle, TempPipelineCacheGuard, create_raw_pipeline_layout, destroy_set_layouts,
};
use crate::probe_queries::FormatSupport;

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

struct PipelineLayoutRecord {
    layout: vk::PipelineLayout,
    set_layouts: Vec<vk::DescriptorSetLayout>,
    bindings: Vec<DescriptorBindingSpec>,
    push_constant_bytes: u32,
}

struct PipelineEntry {
    pipeline: vk::Pipeline,
    layout_handle: PipelineLayoutHandle,
}

struct PipelineTableState {
    layouts: HashMap<PipelineLayoutHandle, PipelineLayoutRecord>,
    libraries: HashMap<PipelineLibraryHandle, vk::Pipeline>,
    pipelines: HashMap<PipelineHandle, PipelineEntry>,
    next_layout_id: Option<NonZeroU64>,
    next_library_id: Option<NonZeroU64>,
    next_pipeline_id: Option<NonZeroU64>,
}

impl PipelineTableState {
    fn new() -> Self {
        Self {
            layouts: HashMap::new(),
            libraries: HashMap::new(),
            pipelines: HashMap::new(),
            next_layout_id: Some(NonZeroU64::MIN),
            next_library_id: Some(NonZeroU64::MIN),
            next_pipeline_id: Some(NonZeroU64::MIN),
        }
    }

    fn alloc_layout_handle(&mut self) -> Result<PipelineLayoutHandle, VulkanError> {
        let id = self
            .next_layout_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        self.next_layout_id = id.checked_add(1);
        Ok(PipelineLayoutHandle::new(id))
    }

    fn alloc_library_handle(&mut self) -> Result<PipelineLibraryHandle, VulkanError> {
        let id = self
            .next_library_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        self.next_library_id = id.checked_add(1);
        Ok(PipelineLibraryHandle::new(id))
    }

    fn alloc_pipeline_handle(&mut self) -> Result<PipelineHandle, VulkanError> {
        let id = self
            .next_pipeline_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        self.next_pipeline_id = id.checked_add(1);
        Ok(PipelineHandle::new(id))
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
        if *cache == vk::PipelineCache::null() {
            return Ok(Vec::new());
        }
        // SAFETY: `*cache` is a live pipeline cache created by `device` protected by shared read lock.
        unsafe { device.get_pipeline_cache_data(*cache) }
            .map_err(|err| VulkanError::driver(GfxOperation::ExportPipelineCache, err))
    }

    pub fn import_pipeline_cache(
        &self,
        device: &ash::Device,
        data: &[u8],
    ) -> Result<(), VulkanError> {
        if data.is_empty() {
            return Ok(());
        }
        let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        // SAFETY: `device` is a live logical device and `data` remains valid during `create_pipeline_cache`.
        let src_cache = unsafe { device.create_pipeline_cache(&info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::ImportPipelineCache, err))?;
        let guard = TempPipelineCacheGuard {
            device,
            handle: src_cache,
        };
        let dst_cache = self.write_cache()?;
        if *dst_cache == vk::PipelineCache::null() {
            return Err(pipe_err(PipelineErrorKind::CacheSerializationFailed));
        }
        let sources = [guard.handle];
        // SAFETY: `dst_cache` is exclusively locked for mutation and `sources` holds a distinct live cache owned by `device`.
        unsafe { device.merge_pipeline_caches(*dst_cache, &sources) }
            .map_err(|err| VulkanError::driver(GfxOperation::ImportPipelineCache, err))?;
        drop(dst_cache);
        drop(guard);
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
        handle: PipelineLayoutHandle,
    ) -> Result<(), VulkanError> {
        let record = {
            let mut state = self.lock_state()?;
            state.layouts.remove(&handle).ok_or_else(|| {
                pipe_err(PipelineErrorKind::InvalidPipelineLayoutHandle { handle })
            })?
        };
        // SAFETY: Caller destroys pipeline layout only after dependent pipelines are destroyed.
        unsafe {
            device.destroy_pipeline_layout(record.layout, None);
        }
        destroy_set_layouts(device, &record.set_layouts);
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
        handle: PipelineHandle,
    ) -> Result<(), VulkanError> {
        let entry = {
            let mut state = self.lock_state()?;
            state
                .pipelines
                .remove(&handle)
                .ok_or_else(|| pipe_err(PipelineErrorKind::InvalidPipelineHandle { handle }))?
        };
        // SAFETY: Pipeline handle was created by `device` and is removed from tracking before destroy.
        unsafe {
            device.destroy_pipeline(entry.pipeline, None);
        }
        Ok(())
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        let state = match self.state.get_mut() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        for (_, entry) in state.pipelines.drain() {
            // SAFETY: Device is idle during shutdown before destroying remaining pipelines.
            unsafe {
                device.destroy_pipeline(entry.pipeline, None);
            }
        }
        for (_, library) in state.libraries.drain() {
            // SAFETY: Device is idle and all linked pipelines were destroyed above.
            unsafe {
                device.destroy_pipeline(library, None);
            }
        }
        for (_, record) in state.layouts.drain() {
            // SAFETY: Device is idle and all pipelines and libraries referencing this layout were destroyed above.
            unsafe {
                device.destroy_pipeline_layout(record.layout, None);
            }
            destroy_set_layouts(device, &record.set_layouts);
        }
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
