// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, DisplayHandle, GfxError, ImageHandle, ImageUsageFlags,
    MemoryRole, PixelFormat, PresentSurfaceProvider, PresentTarget, PresentationFailureKind,
    QueueRole, RecordedGpuOp, ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle,
    SamplerHeapUpdate, SubmissionTicket, SurfaceExtent, SurfaceHandleOwner, Swapchain,
    SwapchainInfo, WindowHandle,
};

use super::actor::{MockGpuHandle, MockGpuMsg, MockResourceMsg};
use super::caps::BdaSupport;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub enum TicketWaitMode {
    #[default]
    Immediate,
    Deferred,
    DeferredHeld,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MockResourceLifecycleEvent {
    UpdateResourceHeap(ResourceHeapSetHandle, Vec<ResourceHeapUpdate>),
    DestroyResourceHeap(ResourceHeapSetHandle),
    DestroyBuffer(BufferHandle),
    DestroyImage(ImageHandle),
}

#[derive(Default, Clone)]
pub struct MockGpuState {
    pub next_buf: u64,
    pub next_img: u64,
    pub next_sampler_heap: u64,
    pub next_resource_heap: u64,
    pub next_point: u64,
    pub created_buffers: usize,
    pub create_buffers_batch_sizes: Vec<usize>,
    pub created_buffer_roles: Vec<(BufferHandle, MemoryRole)>,
    pub created_buffer_usages: Vec<(BufferHandle, BufferUsageFlags)>,
    pub bda_support: BdaSupport,
    pub bda_query_handles: Vec<BufferHandle>,
    pub destroyed_buffers: usize,
    pub destroyed_buffer_handles: Vec<BufferHandle>,
    pub created_images: usize,
    pub create_images_batch_sizes: Vec<usize>,
    pub destroyed_images: usize,
    pub destroyed_image_handles: Vec<ImageHandle>,
    pub created_image_usages: Vec<(ImageHandle, ImageUsageFlags)>,
    pub created_image_formats: Vec<(ImageHandle, PixelFormat)>,
    pub created_sampler_heaps: Vec<(SamplerHeapSetHandle, u32)>,
    pub sampler_heap_updates: Vec<(SamplerHeapSetHandle, Vec<SamplerHeapUpdate>)>,
    pub destroyed_sampler_heaps: Vec<SamplerHeapSetHandle>,
    pub created_resource_heaps: Vec<(ResourceHeapSetHandle, u32)>,
    pub resource_heap_updates: Vec<(ResourceHeapSetHandle, Vec<ResourceHeapUpdate>)>,
    pub destroyed_resource_heaps: Vec<ResourceHeapSetHandle>,
    pub lifecycle_log: Vec<MockResourceLifecycleEvent>,
    pub fail_next_alloc_oom: u32,
    pub presented_images: Vec<ImageHandle>,
    pub open_requests: Vec<bool>,
    pub fail_presentation_open: bool,
    pub fail_unorm_swapchain: bool,
    pub uploads: Vec<(BufferHandle, u64, Vec<u8>)>,
    pub upload_buffers_batch_sizes: Vec<usize>,
    pub staged_upload_tickets: VecDeque<Option<SubmissionTicket>>,
    pub submitted_ops: Vec<RecordedGpuOp>,
    pub submitted_waits: Vec<Vec<SubmissionTicket>>,
    pub fail_next_upload_count: u32,
    pub fail_next_submit: bool,
    pub fail_next_resource_heap_update: u32,
    pub completed_point: u64,
    pub completed_points_by_role: HashMap<QueueRole, u64>,
    pub ticket_wait_mode: TicketWaitMode,
    pub wait_ticket_calls: usize,
}

impl MockGpuState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn is_ticket_done(&self, ticket: SubmissionTicket) -> bool {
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

pub(super) struct MockSwapchain {
    pub info: SwapchainInfo,
    pub state: MockGpuHandle,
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
        self.state
            .ask(|reply| MockGpuMsg::Resource(MockResourceMsg::PresentImage(image, reply)));
        Ok(())
    }

    fn present_clear(&mut self) -> Result<(), GfxError> {
        Ok(())
    }
}
