// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary,
    DrawVariantKey, GfxError, GpuCapabilities, GpuFeatureFlags, GpuPressureObserver,
    GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats, ObserverId,
    PipelineCacheIdentity, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor,
    PipelineTimestampSample, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult,
    SubmissionTicket, Swapchain, SwapchainConfig,
};

use crate::cache_actor::map_actor_ask_error;
use crate::tests_fixtures::mock_gpu_capabilities;
use crate::tests_mock_actor::{ExportAction, LinkAction};
pub use crate::tests_mock_actor::{
    MockCacheHitKind, MockCountersHandle, MockDeviceCounters, MockDeviceEvent, MockExportBehavior,
    MockLtoBehavior, MockTicketMode,
};

pub struct MockDevice {
    caps: GpuCapabilities,
    counters: MockCountersHandle,
}

impl MockDevice {
    pub fn new(gpl: bool) -> (Arc<Self>, MockCountersHandle) {
        let mut features = GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::DYNAMIC_RENDERING;
        if gpl {
            features |=
                GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING;
        }
        Self::with_features(features)
    }

    pub fn with_features(features: GpuFeatureFlags) -> (Arc<Self>, MockCountersHandle) {
        Self::with_identity(
            features,
            PipelineCacheIdentity {
                vendor_id: 0x8086,
                device_id: 0xE20B,
                cache_uuid: [0x11; 16],
                driver_version: 1,
            },
        )
    }

    pub fn with_identity(
        features: GpuFeatureFlags,
        pipeline_cache_id: PipelineCacheIdentity,
    ) -> (Arc<Self>, MockCountersHandle) {
        Self::with_capabilities(mock_gpu_capabilities(features, pipeline_cache_id))
    }

    pub fn with_capabilities(caps: GpuCapabilities) -> (Arc<Self>, MockCountersHandle) {
        let counters = MockCountersHandle::spawn(MockDeviceCounters {
            exported_cache_blob: b"MOCK-VK-PIPELINE-CACHE-V1".to_vec(),
            ..MockDeviceCounters::default()
        });
        let dev = Arc::new(Self {
            caps,
            counters: counters.clone(),
        });
        (dev, counters)
    }
}

impl GraphicsDevice for MockDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        self.counters.run_fallible(|g| {
            g.refresh_budget_calls += 1;
            Ok(MemoryBudgetSnapshot {
                budgets: g.memory_budgets.clone(),
                pressure: g.memory_pressure,
            })
        })
    }
    fn create_swapchain(&self, _: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        Ok(MemoryPoolStats::default())
    }
    fn create_buffer(&self, _: &BufferDesc) -> Result<BufferHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_buffer(&self, _: BufferHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn buffer_device_address(&self, _: BufferHandle) -> Result<u64, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn create_image(&self, _: &ImageDesc) -> Result<ImageHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn destroy_image(&self, _: ImageHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_sampler_heap_set(&self, _: u32) -> Result<SamplerHeapSetHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn update_sampler_heap_set(
        &self,
        _: SamplerHeapSetHandle,
        _: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        Ok(())
    }
    fn destroy_sampler_heap_set(&self, _: SamplerHeapSetHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_resource_heap_set(&self, _: u32) -> Result<ResourceHeapSetHandle, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn update_resource_heap_set(
        &self,
        _: ResourceHeapSetHandle,
        _: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        Ok(())
    }
    fn destroy_resource_heap_set(&self, _: ResourceHeapSetHandle) -> Result<(), GfxError> {
        Ok(())
    }
    fn upload_buffer(
        &self,
        _: BufferHandle,
        _: u64,
        _: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn submit_ops(
        &self,
        _: QueueRole,
        _: &[RecordedGpuOp],
        _: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        self.counters.run_fallible(move |g| match &g.ticket_mode {
            MockTicketMode::AlwaysCompleted => Ok(true),
            MockTicketMode::Explicit(completed) => Ok(completed.contains(&ticket)),
        })
    }
    fn wait_ticket(&self, _: SubmissionTicket) -> Result<(), GfxError> {
        Ok(())
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        self.counters.wait_idle()
    }
    fn reclaim_memory(&self, _: u64) -> Result<ReclaimOutcome, GfxError> {
        Ok(ReclaimOutcome::default())
    }
    fn register_pressure_observer(
        &self,
        _: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }
    fn unregister_pressure_observer(&self, _: ObserverId) -> Result<(), GfxError> {
        Ok(())
    }
    fn create_pipeline_layout(
        &self,
        desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        let desc = desc.clone();
        self.counters.run_fallible(move |g| {
            g.layouts_created += 1;
            g.last_layout_desc = Some(desc);
            Ok(PipelineLayoutHandle::new(g.alloc_nz()?))
        })
    }
    fn destroy_pipeline_layout(&self, _: PipelineLayoutHandle) -> Result<(), GfxError> {
        self.counters.run_fallible(|g| {
            g.note_destroy();
            g.layouts_destroyed += 1;
            Ok(())
        })
    }
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        let part = part.clone();
        self.counters.run_fallible(move |g| {
            let driver_cache_hit = match &part {
                PipelineLibraryPart::VertexInput {
                    input_elements,
                    vertex_strides,
                    ..
                } => {
                    g.vi_libs_created += 1;
                    g.last_vi_elements.clone_from(input_elements);
                    g.last_vi_strides.clone_from(vertex_strides);
                    false
                }
                PipelineLibraryPart::PreRasterization { rasterizer, .. } => {
                    g.pr_libs_created += 1;
                    g.last_pr_rasterizer = Some(*rasterizer);
                    g.driver_cache_hits
                        .contains(&MockCacheHitKind::PreRasterLibrary)
                }
                PipelineLibraryPart::FragmentShader { .. } => {
                    g.fs_libs_created += 1;
                    g.driver_cache_hits
                        .contains(&MockCacheHitKind::FragmentShaderLibrary)
                }
                PipelineLibraryPart::FragmentOutput { color_formats, .. } => {
                    g.fo_libs_created += 1;
                    g.last_fo_color_formats.clone_from(color_formats);
                    false
                }
            };
            Ok(CreatedPipelineLibrary {
                handle: PipelineLibraryHandle::new(g.alloc_nz()?),
                driver_cache_hit,
            })
        })
    }
    fn destroy_pipeline_library(&self, _: PipelineLibraryHandle) -> Result<(), GfxError> {
        self.counters.run_fallible(|g| {
            g.note_destroy();
            g.libs_destroyed += 1;
            Ok(())
        })
    }
    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        _layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        match self.counters.link_graphics(libraries.len(), mode)? {
            LinkAction::Panic => panic!("simulated LTO worker panic"),
            LinkAction::Proceed { created, gate } => {
                if let Some(gate_rx) = gate {
                    gate_rx
                        .recv()
                        .map_err(|err| map_actor_ask_error("mock link gate", err))?;
                }
                created
            }
        }
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        _: &[CompiledShaderStage],
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        let elements = desc.input_elements.clone();
        let strides = variant.vertex_strides.clone();
        self.counters.run_fallible(move |g| {
            g.monolithic_created += 1;
            g.last_vi_elements = elements;
            g.last_vi_strides = strides;
            let driver_cache_hit = g
                .driver_cache_hits
                .contains(&MockCacheHitKind::MonolithicGraphics);
            Ok(CreatedPipeline {
                handle: PipelineHandle::new(g.alloc_nz()?),
                driver_cache_hit,
            })
        })
    }
    fn create_compute_pipeline(
        &self,
        _: &CompiledShaderStage,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.counters.run_fallible(|g| {
            g.compute_created += 1;
            let driver_cache_hit = g.driver_cache_hits.contains(&MockCacheHitKind::Compute);
            Ok(CreatedPipeline {
                handle: PipelineHandle::new(g.alloc_nz()?),
                driver_cache_hit,
            })
        })
    }
    fn destroy_pipeline(&self, handle: PipelineHandle) -> Result<(), GfxError> {
        self.counters.run_fallible(move |g| {
            g.note_destroy();
            g.pipelines_destroyed += 1;
            g.destroyed_pipeline_handles.push(handle);
            Ok(())
        })
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        let tid = rustix::thread::gettid();
        let nice = rustix::process::getpriority_process(Some(tid)).ok();
        match self.counters.export_start(thread::current().id(), nice)? {
            ExportAction::Panic => panic!("simulated export_pipeline_cache panic"),
            ExportAction::Proceed { blob, gate } => {
                if let Some(gate_rx) = gate {
                    gate_rx
                        .recv()
                        .map_err(|err| map_actor_ask_error("mock export gate", err))?;
                }
                self.counters.export_end()?;
                Ok(blob)
            }
        }
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        let data = data.to_vec();
        self.counters.run_fallible(move |g| {
            g.imported_cache_blobs.push(data);
            Ok(())
        })
    }
    fn set_pipeline_timestamps_enabled(&self, enabled: bool) -> Result<(), GfxError> {
        self.counters.run_fallible(move |g| {
            g.timestamps.enabled = enabled;
            g.timestamp_toggles.push(enabled);
            if !enabled {
                g.pending_timestamps.clear();
            }
            Ok(())
        })
    }
    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        self.counters.run_fallible(|g| {
            if g.timestamps.fail_drain {
                return Err(GfxError::DeviceUnavailable);
            }
            Ok(std::mem::take(&mut g.pending_timestamps))
        })
    }
}
