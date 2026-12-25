// SPDX-License-Identifier: MIT

#[path = "tests_mock_gfx_actor.rs"]
mod actor;
#[path = "tests_mock_gfx_caps.rs"]
mod caps;
#[path = "tests_mock_gfx_state.rs"]
mod state;

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUploadSlice, BufferUsageFlags, ColorSpacePreference,
    CompiledShaderStage, CreatedPipeline, CreatedPipelineLibrary, DeviceOpenRequest,
    DrawVariantKey, GfxError, GpuCapabilities, GpuFeatureFlags, GpuPressureObserver,
    GraphicsBackend, GraphicsDevice, ImageDesc, ImageHandle, MemoryBudgetSnapshot, MemoryPoolStats,
    ObserverId, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle,
    PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor, PipelineTimestampSample,
    PixelFormat, PresentModeKind, QueueRole, ReclaimOutcome, RecordedGpuOp, ResourceHeapSetHandle,
    ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult,
    SubmissionTicket, SurfaceFormatKind, Swapchain, SwapchainConfig, SwapchainInfo, UploadRoute,
};

pub use self::actor::MockGpuHandle;
use self::actor::{MockExecutionMsg, MockGpuMsg, MockResourceMsg};
pub use self::caps::BdaSupport;
pub(crate) use self::caps::mock_caps;
use self::caps::mock_caps_with_bda;
use self::state::MockSwapchain;
pub use self::state::{
    MockGpuState, MockPresentSurfaceProvider, MockResourceLifecycleEvent, TicketWaitMode,
};

struct MockGraphicsDevice {
    caps: GpuCapabilities,
    state: MockGpuHandle,
}

impl MockGraphicsDevice {
    fn next_id(&self) -> Result<NonZeroU64, GfxError> {
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::NextId(reply)))
    }

    fn next_pipeline(&self) -> Result<CreatedPipeline, GfxError> {
        Ok(CreatedPipeline {
            handle: PipelineHandle::new(self.next_id()?),
            driver_cache_hit: false,
        })
    }

    fn require_bda(&self) -> Result<(), GfxError> {
        self.caps
            .features
            .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
            .then_some(())
            .ok_or(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
            })
    }
}

impl GraphicsDevice for MockGraphicsDevice {
    fn capabilities(&self) -> &GpuCapabilities {
        &self.caps
    }

    fn refresh_memory_budgets(&self) -> Result<MemoryBudgetSnapshot, GfxError> {
        Ok(MemoryBudgetSnapshot {
            budgets: None,
            pressure: None,
        })
    }

    fn create_swapchain(&self, config: &SwapchainConfig) -> Result<Box<dyn Swapchain>, GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Resource(MockResourceMsg::CheckSwapchainColorSpace(
                config.color_space,
                reply,
            ))
        })?;
        let format = match config.color_space {
            ColorSpacePreference::UnormOnSrgbSurface => SurfaceFormatKind::B8G8R8A8Unorm,
            ColorSpacePreference::SrgbNonLinear => SurfaceFormatKind::B8G8R8A8Srgb,
        };
        Ok(Box::new(MockSwapchain {
            info: SwapchainInfo {
                extent: config.extent,
                image_count: 2,
                format,
                present_mode: PresentModeKind::Fifo,
            },
            state: self.state.clone(),
        }))
    }

    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        Ok(MemoryPoolStats::default())
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        if desc.usage.contains(BufferUsageFlags::DEVICE_ADDRESS) {
            self.require_bda()?;
        }
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::CreateBuffer(*desc, reply)))
    }

    fn create_buffers(
        &self,
        descs: &[BufferDesc],
    ) -> Result<Vec<Result<BufferHandle, GfxError>>, GfxError> {
        let bda = self
            .caps
            .features
            .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS);
        Ok(self.state.ask(|reply| {
            MockGpuMsg::Resource(MockResourceMsg::CreateBuffers(descs.to_vec(), bda, reply))
        }))
    }

    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::DestroyBuffer(handle, reply)));
        Ok(())
    }

    fn buffer_device_address(&self, handle: BufferHandle) -> Result<u64, GfxError> {
        self.require_bda()?;
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::RecordBdaQuery(handle, reply)));
        Ok(0x0001_0000_0000_0000u64.wrapping_add(handle.get().wrapping_mul(0x0010_0000)))
    }

    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        if desc.format == PixelFormat::Unknown {
            return Err(GfxError::UnsupportedImageFormat {
                format: desc.format,
            });
        }
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::CreateImage(*desc, reply)))
    }

    fn create_images(
        &self,
        descs: &[ImageDesc],
    ) -> Result<Vec<Result<ImageHandle, GfxError>>, GfxError> {
        Ok(self.state.ask(|reply| {
            MockGpuMsg::Resource(MockResourceMsg::CreateImages(descs.to_vec(), reply))
        }))
    }

    fn destroy_image(&self, handle: ImageHandle) -> Result<(), GfxError> {
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::DestroyImage(handle, reply)));
        Ok(())
    }

    fn create_sampler_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::CreateSamplerHeap(descriptor_count, reply))
        })
    }

    fn update_sampler_heap_set(
        &self,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::UpdateSamplerHeap(
                handle,
                updates.to_vec(),
                reply,
            ))
        });
        Ok(())
    }

    fn destroy_sampler_heap_set(&self, handle: SamplerHeapSetHandle) -> Result<(), GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::DestroySamplerHeap(handle, reply))
        });
        Ok(())
    }

    fn create_resource_heap_set(
        &self,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::CreateResourceHeap(
                descriptor_count,
                reply,
            ))
        })
    }

    fn update_resource_heap_set(
        &self,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::UpdateResourceHeap(
                handle,
                updates.to_vec(),
                reply,
            ))
        })
    }

    fn destroy_resource_heap_set(&self, handle: ResourceHeapSetHandle) -> Result<(), GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::DestroyResourceHeap(handle, reply))
        });
        Ok(())
    }

    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::UploadBuffer(
                dst,
                dst_offset,
                data.to_vec(),
                reply,
            ))
        })?;
        Ok(StagingUploadResult {
            ticket: None,
            bytes_copied: u64::try_from(data.len()).unwrap_or(0),
            route: UploadRoute::DirectWrite,
        })
    }

    fn upload_buffers(
        &self,
        uploads: &[BufferUploadSlice<'_>],
    ) -> Result<Vec<Result<StagingUploadResult, GfxError>>, GfxError> {
        let owned: Vec<(BufferHandle, u64, Vec<u8>)> = uploads
            .iter()
            .map(|u| (u.dst, u.dst_offset, u.data.to_vec()))
            .collect();
        Ok(self
            .state
            .ask(|reply| MockGpuMsg::Execution(MockExecutionMsg::UploadBuffers(owned, reply))))
    }

    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        self.state.ask(|reply| {
            MockGpuMsg::Execution(MockExecutionMsg::SubmitOps(
                role,
                ops.to_vec(),
                wait_tickets.to_vec(),
                reply,
            ))
        })
    }

    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        Ok(self
            .state
            .ask(|reply| MockGpuMsg::Execution(MockExecutionMsg::IsTicketCompleted(ticket, reply))))
    }

    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError> {
        let waiter = self
            .state
            .ask(|reply| MockGpuMsg::Execution(MockExecutionMsg::BeginWaitTicket(ticket, reply)));
        if let Some(rx) = waiter
            && let Err(err) = rx.recv()
        {
            panic!("test mock GPU wait_ticket interrupted: {err}");
        }
        Ok(())
    }

    fn wait_idle(&self) -> Result<(), GfxError> {
        Ok(())
    }

    fn reclaim_memory(&self, _target_bytes: u64) -> Result<ReclaimOutcome, GfxError> {
        Ok(ReclaimOutcome::default())
    }

    fn register_pressure_observer(
        &self,
        _observer: Arc<dyn GpuPressureObserver>,
    ) -> Result<ObserverId, GfxError> {
        Err(GfxError::DeviceUnavailable)
    }

    fn unregister_pressure_observer(&self, _id: ObserverId) -> Result<(), GfxError> {
        Ok(())
    }

    fn create_pipeline_layout(
        &self,
        _desc: &PipelineLayoutDesc,
    ) -> Result<PipelineLayoutHandle, GfxError> {
        Ok(PipelineLayoutHandle::new(self.next_id()?))
    }

    fn destroy_pipeline_layout(&self, _handle: PipelineLayoutHandle) -> Result<(), GfxError> {
        Ok(())
    }

    fn create_graphics_pipeline_library(
        &self,
        _part: &PipelineLibraryPart,
        _layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipelineLibrary, GfxError> {
        Ok(CreatedPipelineLibrary {
            handle: PipelineLibraryHandle::new(self.next_id()?),
            driver_cache_hit: false,
        })
    }

    fn destroy_pipeline_library(&self, _handle: PipelineLibraryHandle) -> Result<(), GfxError> {
        Ok(())
    }

    fn link_graphics_pipeline(
        &self,
        _libraries: &[PipelineLibraryHandle],
        _layout: PipelineLayoutHandle,
        _mode: PipelineLinkMode,
    ) -> Result<CreatedPipeline, GfxError> {
        self.next_pipeline()
    }

    fn create_monolithic_graphics_pipeline(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[CompiledShaderStage],
        _layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.next_pipeline()
    }

    fn create_compute_pipeline(
        &self,
        _stage: &CompiledShaderStage,
        _layout: PipelineLayoutHandle,
    ) -> Result<CreatedPipeline, GfxError> {
        self.next_pipeline()
    }

    fn destroy_pipeline(&self, _handle: PipelineHandle) -> Result<(), GfxError> {
        Ok(())
    }

    fn export_pipeline_cache(&self) -> Result<Vec<u8>, GfxError> {
        Ok(Vec::new())
    }

    fn import_pipeline_cache(&self, _data: &[u8]) -> Result<(), GfxError> {
        Ok(())
    }

    fn set_pipeline_timestamps_enabled(&self, _enabled: bool) -> Result<(), GfxError> {
        Ok(())
    }

    fn drain_pipeline_timestamps(&self) -> Result<Vec<PipelineTimestampSample>, GfxError> {
        Ok(Vec::new())
    }
}

pub struct MockGraphicsBackend {
    pub state: MockGpuHandle,
}

impl GraphicsBackend for MockGraphicsBackend {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn probe_capabilities(&self) -> Result<GpuCapabilities, GfxError> {
        Ok(mock_caps())
    }

    fn open_device(
        &self,
        request: &DeviceOpenRequest,
    ) -> Result<Arc<dyn GraphicsDevice>, GfxError> {
        let enable_bda = self.state.ask(|reply| {
            MockGpuMsg::Resource(MockResourceMsg::OpenDevice(
                request.enable_presentation,
                reply,
            ))
        })?;
        Ok(Arc::new(MockGraphicsDevice {
            caps: mock_caps_with_bda(enable_bda),
            state: self.state.clone(),
        }))
    }
}

pub(crate) fn open_mock_device_with_caps(
    state: MockGpuHandle,
    caps: GpuCapabilities,
) -> Arc<dyn GraphicsDevice> {
    Arc::new(MockGraphicsDevice { caps, state })
}
