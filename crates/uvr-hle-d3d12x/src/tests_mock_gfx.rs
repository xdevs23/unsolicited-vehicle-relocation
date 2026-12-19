// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use uvr_gfx_core::{
    Alignment, ApiVersion, BufferDesc, BufferHandle, ColorSpacePreference, CompiledShaderStage,
    DeviceKind, DeviceLimits, DeviceOpenRequest, DisplayHandle, DrawVariantKey, DriverIdentity,
    GfxError, GpuCapabilities, GpuFeatureFlags, GpuPressureObserver, GraphicsBackend,
    GraphicsDevice, ImageDesc, ImageHandle, ImageUsageFlags, MemoryBudgetSnapshot, MemoryPoolStats,
    MemoryRole, ObserverId, PipelineCacheIdentity, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart, PipelineLinkMode,
    PipelineStageMask, PipelineStateDescriptor, PixelFormat, PresentModeKind,
    PresentSurfaceProvider, PresentTarget, PresentationFailureKind, QueueRole, ReclaimOutcome,
    RecordedGpuOp, StagingUploadResult, SubgroupCapabilities, SubgroupControlFlags,
    SubgroupOperationFlags, SubmissionTicket, SurfaceExtent, SurfaceFormatKind, SurfaceHandleOwner,
    Swapchain, SwapchainConfig, SwapchainInfo, TimelinePoint, UploadRoute, WindowHandle,
};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub enum TicketWaitMode {
    #[default]
    Immediate,
    Deferred,
    DeferredHeld,
}

#[derive(Default)]
pub struct MockGpuState {
    pub next_buf: u64,
    pub next_img: u64,
    pub next_point: u64,
    pub created_buffers: usize,
    pub created_buffer_roles: Vec<(BufferHandle, MemoryRole)>,
    pub destroyed_buffers: usize,
    pub destroyed_buffer_handles: Vec<BufferHandle>,
    pub created_images: usize,
    pub destroyed_images: usize,
    pub created_image_usages: Vec<(ImageHandle, ImageUsageFlags)>,
    pub created_image_formats: Vec<(ImageHandle, PixelFormat)>,
    pub fail_next_alloc_oom: u32,
    pub presented_images: Vec<ImageHandle>,
    pub open_requests: Vec<bool>,
    pub fail_presentation_open: bool,
    pub fail_unorm_swapchain: bool,
    pub uploads: Vec<(BufferHandle, u64, Vec<u8>)>,
    pub submitted_ops: Vec<RecordedGpuOp>,
    pub submitted_waits: Vec<Vec<SubmissionTicket>>,
    pub fail_next_upload_count: u32,
    pub fail_next_submit: bool,
    pub completed_point: u64,
    pub completed_points_by_role: HashMap<QueueRole, u64>,
    pub ticket_wait_mode: TicketWaitMode,
    pub wait_ticket_calls: usize,
    pub wait_cv: Arc<Condvar>,
}

impl MockGpuState {
    pub fn new() -> Self {
        Self::default()
    }

    fn is_ticket_done(&self, ticket: SubmissionTicket) -> bool {
        let done = self
            .completed_points_by_role
            .get(&ticket.role)
            .copied()
            .unwrap_or(self.completed_point);
        done >= ticket.point.get()
    }
}

struct MockSurfaceHandleOwner;

impl SurfaceHandleOwner for MockSurfaceHandleOwner {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, GfxError> {
        Err(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })
    }

    fn window_handle(&self) -> Result<WindowHandle<'_>, GfxError> {
        Err(GfxError::PresentationUnavailable {
            reason: PresentationFailureKind::UnsupportedWindowHandle,
        })
    }
}

pub struct MockPresentSurfaceProvider;

impl PresentSurfaceProvider for MockPresentSurfaceProvider {
    fn create_present_target(&self) -> Result<(PresentTarget, Option<SurfaceExtent>), GfxError> {
        Ok((
            PresentTarget::Window(Arc::new(MockSurfaceHandleOwner)),
            None,
        ))
    }
}

struct MockSwapchain {
    info: SwapchainInfo,
    state: Arc<Mutex<MockGpuState>>,
}

impl Swapchain for MockSwapchain {
    fn info(&self) -> SwapchainInfo {
        self.info
    }

    fn recreate(&mut self, extent: SurfaceExtent) -> Result<SwapchainInfo, GfxError> {
        self.info.extent = extent;
        Ok(self.info)
    }

    fn present_image(
        &mut self,
        image: ImageHandle,
        _wait_tickets: &[SubmissionTicket],
    ) -> Result<(), GfxError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        guard.presented_images.push(image);
        Ok(())
    }

    fn present_clear(&mut self) -> Result<(), GfxError> {
        Ok(())
    }
}

struct MockGraphicsDevice {
    caps: GpuCapabilities,
    state: Arc<Mutex<MockGpuState>>,
}

impl MockGraphicsDevice {
    fn lock(&self) -> Result<MutexGuard<'_, MockGpuState>, GfxError> {
        self.state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    fn next_id(&self) -> Result<NonZeroU64, GfxError> {
        let mut guard = self.lock()?;
        guard.next_buf += 1;
        NonZeroU64::new(guard.next_buf).ok_or(GfxError::HandleSpaceExhausted)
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
        let guard = self.lock()?;
        if guard.fail_unorm_swapchain
            && config.color_space == ColorSpacePreference::UnormOnSrgbSurface
        {
            return Err(GfxError::DeviceUnavailable);
        }
        drop(guard);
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
            state: Arc::clone(&self.state),
        }))
    }

    fn memory_stats(&self) -> Result<MemoryPoolStats, GfxError> {
        Ok(MemoryPoolStats::default())
    }

    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, GfxError> {
        let mut guard = self.lock()?;
        if guard.fail_next_alloc_oom > 0 {
            guard.fail_next_alloc_oom -= 1;
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: desc.size.get(),
                available_bytes: Some(0),
            });
        }
        guard.next_buf += 1;
        guard.created_buffers += 1;
        let id = NonZeroU64::new(guard.next_buf).ok_or(GfxError::HandleSpaceExhausted)?;
        let handle = BufferHandle::new(id);
        guard.created_buffer_roles.push((handle, desc.role));
        Ok(handle)
    }

    fn destroy_buffer(&self, handle: BufferHandle) -> Result<(), GfxError> {
        let mut guard = self.lock()?;
        guard.destroyed_buffers += 1;
        guard.destroyed_buffer_handles.push(handle);
        Ok(())
    }

    fn create_image(&self, desc: &ImageDesc) -> Result<ImageHandle, GfxError> {
        if desc.format == PixelFormat::Unknown {
            return Err(GfxError::UnsupportedImageFormat {
                format: desc.format,
            });
        }
        let mut guard = self.lock()?;
        if guard.fail_next_alloc_oom > 0 {
            guard.fail_next_alloc_oom -= 1;
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: 4096,
                available_bytes: Some(0),
            });
        }
        guard.next_img += 1;
        guard.created_images += 1;
        let id = NonZeroU64::new(guard.next_img).ok_or(GfxError::HandleSpaceExhausted)?;
        let handle = ImageHandle::new(id);
        guard.created_image_usages.push((handle, desc.usage));
        guard.created_image_formats.push((handle, desc.format));
        Ok(handle)
    }

    fn destroy_image(&self, _handle: ImageHandle) -> Result<(), GfxError> {
        self.lock()?.destroyed_images += 1;
        Ok(())
    }

    fn upload_buffer(
        &self,
        dst: BufferHandle,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<StagingUploadResult, GfxError> {
        let mut guard = self.lock()?;
        if guard.fail_next_upload_count > 0 {
            guard.fail_next_upload_count -= 1;
            return Err(GfxError::DeviceUnavailable);
        }
        guard.uploads.push((dst, dst_offset, data.to_vec()));
        Ok(StagingUploadResult {
            ticket: None,
            bytes_copied: u64::try_from(data.len()).unwrap_or(0),
            route: UploadRoute::DirectWrite,
        })
    }

    fn submit_ops(
        &self,
        role: QueueRole,
        ops: &[RecordedGpuOp],
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, GfxError> {
        let mut guard = self.lock()?;
        if guard.fail_next_submit {
            guard.fail_next_submit = false;
            return Err(GfxError::DeviceUnavailable);
        }
        guard.submitted_ops.extend_from_slice(ops);
        guard.submitted_waits.push(wait_tickets.to_vec());
        guard.next_point += 1;
        let pt = NonZeroU64::new(guard.next_point).ok_or(GfxError::HandleSpaceExhausted)?;
        Ok(SubmissionTicket {
            role,
            point: TimelinePoint::new(pt),
        })
    }

    fn is_ticket_completed(&self, ticket: SubmissionTicket) -> Result<bool, GfxError> {
        Ok(self.lock()?.is_ticket_done(ticket))
    }

    fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), GfxError> {
        let mut guard = self.lock()?;
        guard.wait_ticket_calls += 1;
        let cv = Arc::clone(&guard.wait_cv);
        cv.notify_all();
        if matches!(
            guard.ticket_wait_mode,
            TicketWaitMode::Deferred | TicketWaitMode::DeferredHeld
        ) {
            let waited = cv
                .wait_while(guard, |st| {
                    !st.is_ticket_done(ticket)
                        || st.ticket_wait_mode == TicketWaitMode::DeferredHeld
                })
                .map_err(|_| GfxError::SynchronizationPoisoned)?;
            drop(waited);
        } else {
            guard.completed_point = guard.completed_point.max(ticket.point.get());
            cv.notify_all();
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
    ) -> Result<PipelineLibraryHandle, GfxError> {
        Ok(PipelineLibraryHandle::new(self.next_id()?))
    }

    fn destroy_pipeline_library(&self, _handle: PipelineLibraryHandle) -> Result<(), GfxError> {
        Ok(())
    }

    fn link_graphics_pipeline(
        &self,
        _libraries: &[PipelineLibraryHandle],
        _layout: PipelineLayoutHandle,
        _mode: PipelineLinkMode,
    ) -> Result<PipelineHandle, GfxError> {
        Ok(PipelineHandle::new(self.next_id()?))
    }

    fn create_monolithic_graphics_pipeline(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[CompiledShaderStage],
        _layout: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, GfxError> {
        Ok(PipelineHandle::new(self.next_id()?))
    }

    fn create_compute_pipeline(
        &self,
        _stage: &CompiledShaderStage,
        _layout: PipelineLayoutHandle,
    ) -> Result<PipelineHandle, GfxError> {
        Ok(PipelineHandle::new(self.next_id()?))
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
}

pub struct MockGraphicsBackend {
    pub state: Arc<Mutex<MockGpuState>>,
}

fn mock_caps() -> GpuCapabilities {
    let Ok(align_256) = Alignment::new(256) else {
        panic!("256 is power of two");
    };
    let Ok(align_64) = Alignment::new(64) else {
        panic!("64 is power of two");
    };
    GpuCapabilities {
        device_name: String::from("MockGPU"),
        device_kind: DeviceKind::Discrete,
        vendor_id: 0x1002,
        device_id: 0x744C,
        device_uuid: [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        api_version: ApiVersion {
            major: 1,
            minor: 3,
            patch: 0,
        },
        driver: DriverIdentity {
            name: String::from("mock"),
            info: String::from("1.0"),
            version: 1,
            driver_uuid: [0; 16],
        },
        pipeline_cache_id: PipelineCacheIdentity {
            vendor_id: 0x1002,
            device_id: 0x744C,
            cache_uuid: [0; 16],
            driver_version: 1,
        },
        pipeline_cache_probe: None,
        subgroup: SubgroupCapabilities {
            size: 64,
            min_size: Some(32),
            max_size: Some(64),
            max_compute_workgroup_subgroups: None,
            supported_stages: PipelineStageMask::COMPUTE,
            required_size_stages: PipelineStageMask::empty(),
            quad_operations_in_all_stages: false,
            operations: SubgroupOperationFlags::BASIC,
            controls: SubgroupControlFlags::empty(),
        },
        limits: DeviceLimits {
            buffer_image_granularity: align_64,
            non_coherent_atom_size: align_64,
            min_memory_map_alignment: align_64,
            min_uniform_buffer_offset_alignment: align_256,
            min_storage_buffer_offset_alignment: align_64,
            min_texel_buffer_offset_alignment: align_64,
            optimal_buffer_copy_offset_alignment: align_64,
            optimal_buffer_copy_row_pitch_alignment: align_64,
            max_memory_allocation_count: 4096,
            max_memory_allocation_size: 1 << 30,
            max_buffer_size: Some(1 << 30),
            max_compute_shared_memory_size: 32_768,
            max_uniform_buffer_range: 65_536,
            max_storage_buffer_range: 134_217_728,
            max_bound_descriptor_sets: 32,
            max_push_constants_size: 256,
        },
        features: GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::MESH_SHADERS,
        queue_families: Vec::new(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        memory_budgets: None,
        memory_pressure: None,
    }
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
        let mut guard = self
            .state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        guard.open_requests.push(request.enable_presentation);
        if request.enable_presentation && guard.fail_presentation_open {
            return Err(GfxError::DeviceUnavailable);
        }
        drop(guard);
        Ok(Arc::new(MockGraphicsDevice {
            caps: mock_caps(),
            state: Arc::clone(&self.state),
        }))
    }
}
