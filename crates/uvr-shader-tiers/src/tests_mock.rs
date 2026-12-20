// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex};

use uvr_gfx_core::{
    Alignment, ApiVersion, BufferDesc, BufferHandle, CompiledShaderStage, CreatedPipeline,
    CreatedPipelineLibrary, DeviceKind, DeviceLimits, DrawVariantKey, DriverIdentity, GfxError,
    GpuCapabilities, GpuFeatureFlags, GpuPressureObserver, GraphicsDevice, ImageDesc, ImageHandle,
    InputElementSummary, MemoryBudget, MemoryBudgetSnapshot, MemoryPoolStats, MemoryPressure,
    ObserverId, PipelineCacheIdentity, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode, PipelineRasterizerSummary,
    PipelineStageMask, PipelineStateDescriptor, PixelFormat, QueueRole, ReclaimOutcome,
    RecordedGpuOp, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult,
    SubgroupCapabilities, SubgroupControlFlags, SubgroupOperationFlags, SubmissionTicket,
    Swapchain, SwapchainConfig,
};

#[derive(Default)]
pub enum MockTicketMode {
    #[default]
    AlwaysCompleted,
    Explicit(HashSet<SubmissionTicket>),
}

#[derive(Default)]
pub enum MockLtoBehavior {
    #[default]
    Normal,
    Panic,
    GateOnCall {
        target_call: usize,
        open: bool,
    },
}

#[derive(Default)]
pub enum MockExportBehavior {
    #[default]
    Normal,
    GateOnCall {
        target_call: usize,
        open: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MockCacheHitKind {
    PreRasterLibrary,
    FragmentShaderLibrary,
    LinkedGraphics,
    MonolithicGraphics,
    Compute,
}

#[derive(Default)]
pub struct MockDeviceCounters {
    pub next_id: u64,
    pub wait_idle_calls: usize,
    pub wait_idle_before_first_destroy: bool,
    pub layouts_created: usize,
    pub layouts_destroyed: usize,
    pub vi_libs_created: usize,
    pub pr_libs_created: usize,
    pub fs_libs_created: usize,
    pub fo_libs_created: usize,
    pub last_vi_elements: Vec<InputElementSummary>,
    pub last_vi_strides: Vec<u32>,
    pub last_layout_desc: Option<PipelineLayoutDesc>,
    pub last_pr_rasterizer: Option<PipelineRasterizerSummary>,
    pub last_fo_color_formats: Vec<PixelFormat>,
    pub last_link_lib_count: usize,
    pub libs_destroyed: usize,
    pub fast_links: usize,
    pub lto_links: usize,
    pub monolithic_created: usize,
    pub compute_created: usize,
    pub pipelines_destroyed: usize,
    pub memory_budgets: Option<Vec<MemoryBudget>>,
    pub memory_pressure: Option<MemoryPressure>,
    pub exported_cache_blob: Vec<u8>,
    pub imported_cache_blobs: Vec<Vec<u8>>,
    pub export_calls: usize,
    pub export_behavior: MockExportBehavior,
    pub export_cv: Arc<Condvar>,
    pub lto_cv: Arc<Condvar>,
    pub ticket_mode: MockTicketMode,
    pub lto_behavior: MockLtoBehavior,
    pub gate_cv: Arc<Condvar>,
    pub driver_cache_hits: HashSet<MockCacheHitKind>,
}

impl MockDeviceCounters {
    fn alloc_nz(&mut self) -> Result<NonZeroU64, GfxError> {
        self.next_id += 1;
        NonZeroU64::new(self.next_id).ok_or(GfxError::HandleSpaceExhausted)
    }

    fn note_destroy(&mut self) {
        if self.pipelines_destroyed == 0 && self.libs_destroyed == 0 && self.layouts_destroyed == 0
        {
            self.wait_idle_before_first_destroy = self.wait_idle_calls > 0;
        }
    }
}

pub struct MockDevice {
    caps: GpuCapabilities,
    counters: Arc<Mutex<MockDeviceCounters>>,
}

impl MockDevice {
    pub fn new(gpl: bool) -> (Arc<Self>, Arc<Mutex<MockDeviceCounters>>) {
        let mut features = GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::DYNAMIC_RENDERING;
        if gpl {
            features |=
                GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING;
        }
        Self::with_features(features)
    }

    pub fn with_features(features: GpuFeatureFlags) -> (Arc<Self>, Arc<Mutex<MockDeviceCounters>>) {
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
    ) -> (Arc<Self>, Arc<Mutex<MockDeviceCounters>>) {
        let Ok(align_64) = Alignment::new(64) else {
            panic!("64 is a power of two");
        };
        let counters = Arc::new(Mutex::new(MockDeviceCounters {
            exported_cache_blob: b"MOCK-VK-PIPELINE-CACHE-V1".to_vec(),
            ..MockDeviceCounters::default()
        }));
        let dev = Arc::new(Self {
            caps: GpuCapabilities {
                device_name: String::from("MockTier1"),
                device_kind: DeviceKind::Discrete,
                vendor_id: pipeline_cache_id.vendor_id,
                device_id: pipeline_cache_id.device_id,
                device_uuid: [0x42; 16],
                api_version: ApiVersion {
                    major: 1,
                    minor: 3,
                    patch: 0,
                },
                driver: DriverIdentity {
                    name: String::from("mock"),
                    info: String::from("1.0"),
                    version: pipeline_cache_id.driver_version,
                    driver_uuid: [0; 16],
                },
                pipeline_cache_id,
                pipeline_cache_probe: None,
                subgroup: SubgroupCapabilities {
                    size: 32,
                    min_size: Some(16),
                    max_size: Some(32),
                    max_compute_workgroup_subgroups: Some(32),
                    supported_stages: PipelineStageMask::all(),
                    required_size_stages: PipelineStageMask::COMPUTE,
                    quad_operations_in_all_stages: true,
                    operations: SubgroupOperationFlags::BASIC,
                    controls: SubgroupControlFlags::SIZE_CONTROL
                        | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
                },
                limits: DeviceLimits {
                    buffer_image_granularity: align_64,
                    non_coherent_atom_size: align_64,
                    min_memory_map_alignment: align_64,
                    min_uniform_buffer_offset_alignment: align_64,
                    min_storage_buffer_offset_alignment: align_64,
                    min_texel_buffer_offset_alignment: align_64,
                    optimal_buffer_copy_offset_alignment: align_64,
                    optimal_buffer_copy_row_pitch_alignment: align_64,
                    max_memory_allocation_count: 1024,
                    max_memory_allocation_size: 1 << 30,
                    max_buffer_size: Some(1 << 30),
                    max_compute_shared_memory_size: 32_768,
                    max_uniform_buffer_range: 65_536,
                    max_storage_buffer_range: 134_217_728,
                    max_bound_descriptor_sets: 32,
                    max_push_constants_size: 256,
                    max_descriptor_set_update_after_bind_samplers: 2048,
                    max_per_stage_descriptor_update_after_bind_samplers: 2048,
                },
                queue_families: Vec::new(),
                memory_heaps: Vec::new(),
                memory_types: Vec::new(),
                memory_budgets: None,
                memory_pressure: None,
                features,
            },
            counters: Arc::clone(&counters),
        });
        (dev, counters)
    }
}

impl GraphicsDevice for MockDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }
    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        let g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        Ok(MemoryBudgetSnapshot {
            budgets: g.memory_budgets.clone(),
            pressure: g.memory_pressure,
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
        let g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        match &g.ticket_mode {
            MockTicketMode::AlwaysCompleted => Ok(true),
            MockTicketMode::Explicit(completed) => Ok(completed.contains(&ticket)),
        }
    }
    fn wait_ticket(&self, _: SubmissionTicket) -> Result<(), GfxError> {
        Ok(())
    }
    fn wait_idle(&self) -> Result<(), GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.wait_idle_calls += 1;
        g.export_cv.notify_all();
        Ok(())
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
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.layouts_created += 1;
        g.last_layout_desc = Some(desc.clone());
        Ok(PipelineLayoutHandle::new(g.alloc_nz()?))
    }
    fn destroy_pipeline_layout(&self, _: PipelineLayoutHandle) -> Result<(), GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.note_destroy();
        g.layouts_destroyed += 1;
        Ok(())
    }
    fn create_graphics_pipeline_library(
        &self,
        part: &PipelineLibraryPart,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        let driver_cache_hit = match part {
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
    }
    fn destroy_pipeline_library(&self, _: PipelineLibraryHandle) -> Result<(), GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.note_destroy();
        g.libs_destroyed += 1;
        Ok(())
    }
    fn link_graphics_pipeline(
        &self,
        libraries: &[PipelineLibraryHandle],
        _layout: PipelineLayoutHandle,
        mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        match mode {
            PipelineLinkMode::FastLink => g.fast_links += 1,
            PipelineLinkMode::LinkTimeOptimized => {
                if matches!(g.lto_behavior, MockLtoBehavior::Panic) {
                    drop(g);
                    panic!("simulated LTO worker panic");
                }
                g.lto_links += 1;
                g.lto_cv.notify_all();
                let current_call = g.lto_links;
                let gate_cv = Arc::clone(&g.gate_cv);
                while matches!(
                    g.lto_behavior,
                    MockLtoBehavior::GateOnCall {
                        target_call,
                        open: false
                    } if target_call == current_call
                ) {
                    g = gate_cv
                        .wait(g)
                        .map_err(|_| GfxError::SynchronizationPoisoned)?;
                }
            }
        }
        g.last_link_lib_count = libraries.len();
        let driver_cache_hit = g
            .driver_cache_hits
            .contains(&MockCacheHitKind::LinkedGraphics);
        Ok(CreatedPipeline {
            handle: PipelineHandle::new(g.alloc_nz()?),
            driver_cache_hit,
        })
    }
    fn create_monolithic_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        _: &[CompiledShaderStage],
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.monolithic_created += 1;
        g.last_vi_elements.clone_from(&desc.input_elements);
        g.last_vi_strides.clone_from(&variant.vertex_strides);
        let driver_cache_hit = g
            .driver_cache_hits
            .contains(&MockCacheHitKind::MonolithicGraphics);
        Ok(CreatedPipeline {
            handle: PipelineHandle::new(g.alloc_nz()?),
            driver_cache_hit,
        })
    }
    fn create_compute_pipeline(
        &self,
        _: &CompiledShaderStage,
        _: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.compute_created += 1;
        let driver_cache_hit = g.driver_cache_hits.contains(&MockCacheHitKind::Compute);
        Ok(CreatedPipeline {
            handle: PipelineHandle::new(g.alloc_nz()?),
            driver_cache_hit,
        })
    }
    fn destroy_pipeline(&self, _: PipelineHandle) -> Result<(), GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.note_destroy();
        g.pipelines_destroyed += 1;
        Ok(())
    }
    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.export_calls += 1;
        let current_call = g.export_calls;
        let blob = g.exported_cache_blob.clone();
        let export_cv = Arc::clone(&g.export_cv);
        export_cv.notify_all();
        while matches!(
            g.export_behavior,
            MockExportBehavior::GateOnCall {
                target_call,
                open: false
            } if target_call == current_call
        ) {
            g = export_cv
                .wait(g)
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
        }
        Ok(blob)
    }
    fn import_pipeline_cache(&self, data: &[u8]) -> Result<(), GfxError> {
        let mut g = self
            .counters
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        g.imported_cache_blobs.push(data.to_vec());
        Ok(())
    }
}
