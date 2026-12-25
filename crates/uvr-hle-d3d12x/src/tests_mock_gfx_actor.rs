// SPDX-License-Identifier: MIT

#[path = "tests_mock_gfx_handle.rs"]
mod handle;
#[path = "tests_mock_gfx_msg.rs"]
mod msg;

use std::collections::HashSet;
use std::num::NonZeroU64;

use uvr_actor::{Actor, Flow, ReplyReceiver, ReplySender, reply_channel};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, ColorSpacePreference, GfxError, GpuFeatureFlags,
    ImageDesc, ImageHandle, PixelFormat, RecordedGpuOp, ResourceHeapSetHandle,
    SamplerHeapSetHandle, StagingUploadResult, SubmissionTicket, TimelinePoint, UploadRoute,
};

pub use self::handle::MockGpuHandle;
pub(super) use self::msg::{
    MockControlMsg, MockExecutionMsg, MockGpuMsg, MockGpuMutation, MockResourceMsg, MockUpload,
};
use super::{BdaSupport, MockGpuState, MockResourceLifecycleEvent, TicketWaitMode};

enum MockWaiter {
    Ticket(SubmissionTicket, ReplySender<()>),
    WaitTicketCalls(usize, ReplySender<()>),
    CompletedPoint(u64, ReplySender<()>),
}

struct MockGpuActor {
    state: MockGpuState,
    destroyed_buffers: HashSet<BufferHandle>,
    waiters: Vec<MockWaiter>,
}

impl MockGpuActor {
    fn alloc_mock_buffer(&mut self, desc: BufferDesc) -> Result<BufferHandle, GfxError> {
        if self.state.fail_next_alloc_oom > 0 {
            self.state.fail_next_alloc_oom -= 1;
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: desc.size.get(),
                available_bytes: Some(0),
            });
        }
        self.state.next_buf += 1;
        self.state.created_buffers += 1;
        NonZeroU64::new(self.state.next_buf)
            .ok_or(GfxError::HandleSpaceExhausted)
            .map(|id| {
                let handle = BufferHandle::new(id);
                self.state.created_buffer_roles.push((handle, desc.role));
                self.state.created_buffer_usages.push((handle, desc.usage));
                handle
            })
    }

    fn alloc_mock_image(&mut self, desc: ImageDesc) -> Result<ImageHandle, GfxError> {
        if desc.format == PixelFormat::Unknown {
            return Err(GfxError::UnsupportedImageFormat {
                format: desc.format,
            });
        }
        if self.state.fail_next_alloc_oom > 0 {
            self.state.fail_next_alloc_oom -= 1;
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: 4096,
                available_bytes: Some(0),
            });
        }
        self.state.next_img += 1;
        self.state.created_images += 1;
        NonZeroU64::new(self.state.next_img)
            .ok_or(GfxError::HandleSpaceExhausted)
            .map(|id| {
                let handle = ImageHandle::new(id);
                self.state.created_image_usages.push((handle, desc.usage));
                self.state.created_image_formats.push((handle, desc.format));
                handle
            })
    }

    fn new(state: MockGpuState) -> Self {
        let destroyed_buffers = state.destroyed_buffer_handles.iter().copied().collect();
        Self {
            state,
            destroyed_buffers,
            waiters: Vec::new(),
        }
    }

    fn wake_ready_waiters(&mut self) {
        let existing = std::mem::take(&mut self.waiters);
        for waiter in existing {
            match waiter {
                MockWaiter::Ticket(ticket, reply)
                    if self.state.is_ticket_done(ticket)
                        && self.state.ticket_wait_mode != TicketWaitMode::DeferredHeld =>
                {
                    reply.send(());
                }
                MockWaiter::WaitTicketCalls(min_calls, reply)
                    if self.state.wait_ticket_calls >= min_calls =>
                {
                    reply.send(());
                }
                MockWaiter::CompletedPoint(min_point, reply)
                    if self.state.completed_point >= min_point =>
                {
                    reply.send(());
                }
                other => self.waiters.push(other),
            }
        }
    }

    fn apply_mutation(&mut self, mutation: MockGpuMutation) {
        match mutation {
            MockGpuMutation::SetBdaSupport(bda) => self.state.bda_support = bda,
            MockGpuMutation::SetFailNextAllocOom(count) => self.state.fail_next_alloc_oom = count,
            MockGpuMutation::SetFailPresentationOpen(fail) => {
                self.state.fail_presentation_open = fail;
            }
            MockGpuMutation::SetFailNextUploadCount(count) => {
                self.state.fail_next_upload_count = count;
            }
            MockGpuMutation::SetFailNextSubmit(fail) => self.state.fail_next_submit = fail,
            MockGpuMutation::SetFailNextResourceHeapUpdate(count) => {
                self.state.fail_next_resource_heap_update = count;
            }
            MockGpuMutation::StageNextUploadWith(ticket) => {
                self.state.staged_upload_tickets.push_back(Some(ticket));
            }
            MockGpuMutation::SetCompletedPoint(point) => {
                self.state.completed_point = point;
                self.wake_ready_waiters();
            }
            MockGpuMutation::SetRoleCompletedPoint(role, point) => {
                self.state.completed_points_by_role.extend([(role, point)]);
                self.wake_ready_waiters();
            }
            MockGpuMutation::ReleaseHeldTickets(point) => {
                if let Some(pt) = point {
                    self.state.completed_point = self.state.completed_point.max(pt);
                }
                self.state.ticket_wait_mode = TicketWaitMode::Deferred;
                self.wake_ready_waiters();
            }
            MockGpuMutation::ClearSubmittedOps => self.state.submitted_ops.clear(),
            MockGpuMutation::ClearUploads => self.state.uploads.clear(),
        }
    }

    fn handle_control(&mut self, msg: MockControlMsg) {
        match msg {
            MockControlMsg::Snapshot(reply) => reply.send(self.state.clone()),
            MockControlMsg::Mutate(mutation, reply) => {
                self.apply_mutation(mutation);
                reply.send(());
            }
            MockControlMsg::TakeSubmittedOps(reply) => {
                reply.send(std::mem::take(&mut self.state.submitted_ops));
            }
            MockControlMsg::TakeUploads(reply) => {
                reply.send(std::mem::take(&mut self.state.uploads));
            }
            MockControlMsg::TakeOpsAndUploads(reply) => {
                let ops = std::mem::take(&mut self.state.submitted_ops);
                let uploads = std::mem::take(&mut self.state.uploads);
                reply.send((ops, uploads));
            }
        }
    }

    fn handle_resource(&mut self, msg: MockResourceMsg) {
        match msg {
            MockResourceMsg::OpenDevice(enable_presentation, reply) => {
                self.state.open_requests.push(enable_presentation);
                if enable_presentation && self.state.fail_presentation_open {
                    reply.send(Err(GfxError::DeviceUnavailable));
                } else {
                    reply.send(Ok(self.state.bda_support == BdaSupport::Enabled));
                }
            }
            MockResourceMsg::CheckSwapchainColorSpace(color_space, reply) => {
                if self.state.fail_unorm_swapchain
                    && color_space == ColorSpacePreference::UnormOnSrgbSurface
                {
                    reply.send(Err(GfxError::DeviceUnavailable));
                } else {
                    reply.send(Ok(()));
                }
            }
            MockResourceMsg::PresentImage(image, reply) => {
                self.state.presented_images.push(image);
                reply.send(());
            }
            MockResourceMsg::NextId(reply) => {
                self.state.next_buf += 1;
                reply.send(
                    NonZeroU64::new(self.state.next_buf).ok_or(GfxError::HandleSpaceExhausted),
                );
            }
            MockResourceMsg::CreateBuffer(desc, reply) => {
                reply.send(self.alloc_mock_buffer(desc));
            }
            MockResourceMsg::CreateBuffers(descs, has_bda, reply) => {
                self.state.create_buffers_batch_sizes.push(descs.len());
                let results = descs
                    .into_iter()
                    .map(|desc| {
                        if desc.usage.contains(BufferUsageFlags::DEVICE_ADDRESS) && !has_bda {
                            return Err(GfxError::UnsupportedFeature {
                                missing: GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
                            });
                        }
                        self.alloc_mock_buffer(desc)
                    })
                    .collect();
                reply.send(results);
            }
            MockResourceMsg::DestroyBuffer(handle, reply) => {
                self.state.destroyed_buffers += 1;
                self.state.destroyed_buffer_handles.push(handle);
                self.destroyed_buffers.extend([handle]);
                self.state
                    .lifecycle_log
                    .push(MockResourceLifecycleEvent::DestroyBuffer(handle));
                reply.send(());
            }
            MockResourceMsg::RecordBdaQuery(handle, reply) => {
                self.state.bda_query_handles.push(handle);
                reply.send(());
            }
            MockResourceMsg::CreateImage(desc, reply) => {
                reply.send(self.alloc_mock_image(desc));
            }
            MockResourceMsg::CreateImages(descs, reply) => {
                self.state.create_images_batch_sizes.push(descs.len());
                let results = descs
                    .into_iter()
                    .map(|desc| self.alloc_mock_image(desc))
                    .collect();
                reply.send(results);
            }
            MockResourceMsg::DestroyImage(handle, reply) => {
                self.state.destroyed_images += 1;
                self.state.destroyed_image_handles.push(handle);
                self.state
                    .lifecycle_log
                    .push(MockResourceLifecycleEvent::DestroyImage(handle));
                reply.send(());
            }
        }
    }

    fn register_waiter(
        &mut self,
        ready: bool,
        make: impl FnOnce(ReplySender<()>) -> MockWaiter,
        reply: ReplySender<Option<ReplyReceiver<()>>>,
    ) {
        if ready {
            reply.send(None);
        } else {
            let (tx, rx) = reply_channel();
            self.waiters.push(make(tx));
            reply.send(Some(rx));
        }
    }

    fn handle_upload_buffers(
        &mut self,
        uploads: Vec<MockUpload>,
    ) -> Vec<Result<StagingUploadResult, GfxError>> {
        self.state.upload_buffers_batch_sizes.push(uploads.len());
        let mut results = Vec::with_capacity(uploads.len());
        for (dst, dst_offset, data) in uploads {
            if self.state.fail_next_upload_count > 0 {
                self.state.fail_next_upload_count -= 1;
                results.push(Err(GfxError::DeviceUnavailable));
            } else {
                let bytes_copied = u64::try_from(data.len()).unwrap_or(0);
                self.state.uploads.push((dst, dst_offset, data));
                let ticket = self.state.staged_upload_tickets.pop_front().flatten();
                let route = if ticket.is_some() {
                    UploadRoute::StagedCopy
                } else {
                    UploadRoute::DirectWrite
                };
                results.push(Ok(StagingUploadResult {
                    ticket,
                    bytes_copied,
                    route,
                }));
            }
        }
        results
    }

    fn alloc_sampler_heap(
        &mut self,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, GfxError> {
        self.state.next_sampler_heap += 1;
        NonZeroU64::new(self.state.next_sampler_heap)
            .ok_or(GfxError::HandleSpaceExhausted)
            .map(|id| {
                let handle = SamplerHeapSetHandle::new(id);
                self.state
                    .created_sampler_heaps
                    .push((handle, descriptor_count));
                handle
            })
    }

    fn alloc_resource_heap(
        &mut self,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, GfxError> {
        self.state.next_resource_heap += 1;
        NonZeroU64::new(self.state.next_resource_heap)
            .ok_or(GfxError::HandleSpaceExhausted)
            .map(|id| {
                let handle = ResourceHeapSetHandle::new(id);
                self.state
                    .created_resource_heaps
                    .push((handle, descriptor_count));
                handle
            })
    }

    fn handle_submit_ops(
        &mut self,
        role: uvr_gfx_core::QueueRole,
        ops: Vec<RecordedGpuOp>,
        waits: Vec<SubmissionTicket>,
    ) -> Result<SubmissionTicket, GfxError> {
        if self.state.fail_next_submit {
            self.state.fail_next_submit = false;
            return Err(GfxError::DeviceUnavailable);
        }
        for op in &ops {
            if let RecordedGpuOp::CopyBuffer(copy) = op {
                if self.destroyed_buffers.contains(&copy.src) {
                    return Err(GfxError::InvalidBufferHandle { handle: copy.src });
                }
                if self.destroyed_buffers.contains(&copy.dst) {
                    return Err(GfxError::InvalidBufferHandle { handle: copy.dst });
                }
            }
        }
        self.state.submitted_ops.extend(ops);
        self.state.submitted_waits.push(waits);
        self.state.next_point += 1;
        NonZeroU64::new(self.state.next_point)
            .ok_or(GfxError::HandleSpaceExhausted)
            .map(|pt| SubmissionTicket {
                role,
                point: TimelinePoint::new(pt),
            })
    }

    fn handle_execution(&mut self, msg: MockExecutionMsg) {
        match msg {
            MockExecutionMsg::CreateSamplerHeap(descriptor_count, reply) => {
                reply.send(self.alloc_sampler_heap(descriptor_count));
            }
            MockExecutionMsg::UpdateSamplerHeap(handle, updates, reply) => {
                self.state.sampler_heap_updates.push((handle, updates));
                reply.send(());
            }
            MockExecutionMsg::DestroySamplerHeap(handle, reply) => {
                self.state.destroyed_sampler_heaps.push(handle);
                reply.send(());
            }
            MockExecutionMsg::CreateResourceHeap(descriptor_count, reply) => {
                reply.send(self.alloc_resource_heap(descriptor_count));
            }
            MockExecutionMsg::UpdateResourceHeap(handle, updates, reply) => {
                if self.state.fail_next_resource_heap_update > 0 {
                    self.state.fail_next_resource_heap_update -= 1;
                    reply.send(Err(GfxError::DeviceUnavailable));
                    return;
                }
                self.state
                    .lifecycle_log
                    .push(MockResourceLifecycleEvent::UpdateResourceHeap(
                        handle,
                        updates.clone(),
                    ));
                self.state.resource_heap_updates.push((handle, updates));
                reply.send(Ok(()));
            }
            MockExecutionMsg::DestroyResourceHeap(handle, reply) => {
                self.state
                    .lifecycle_log
                    .push(MockResourceLifecycleEvent::DestroyResourceHeap(handle));
                self.state.destroyed_resource_heaps.push(handle);
                reply.send(());
            }
            MockExecutionMsg::UploadBuffer(dst, dst_offset, data, reply) => {
                if self.state.fail_next_upload_count > 0 {
                    self.state.fail_next_upload_count -= 1;
                    reply.send(Err(GfxError::DeviceUnavailable));
                } else {
                    self.state.uploads.push((dst, dst_offset, data));
                    reply.send(Ok(()));
                }
            }
            MockExecutionMsg::UploadBuffers(uploads, reply) => {
                reply.send(self.handle_upload_buffers(uploads));
            }
            MockExecutionMsg::SubmitOps(role, ops, waits, reply) => {
                reply.send(self.handle_submit_ops(role, ops, waits));
            }
            MockExecutionMsg::IsTicketCompleted(ticket, reply) => {
                reply.send(self.state.is_ticket_done(ticket));
            }
            MockExecutionMsg::BeginWaitTicket(ticket, reply) => {
                self.state.wait_ticket_calls += 1;
                self.wake_ready_waiters();
                if matches!(
                    self.state.ticket_wait_mode,
                    TicketWaitMode::Deferred | TicketWaitMode::DeferredHeld
                ) {
                    let ready = self.state.is_ticket_done(ticket)
                        && self.state.ticket_wait_mode != TicketWaitMode::DeferredHeld;
                    self.register_waiter(ready, |tx| MockWaiter::Ticket(ticket, tx), reply);
                } else {
                    self.state.completed_point = self.state.completed_point.max(ticket.point.get());
                    self.wake_ready_waiters();
                    reply.send(None);
                }
            }
            MockExecutionMsg::WaitForWaitTicketCalls(min_calls, reply) => {
                let ready = self.state.wait_ticket_calls >= min_calls;
                self.register_waiter(
                    ready,
                    |tx| MockWaiter::WaitTicketCalls(min_calls, tx),
                    reply,
                );
            }
            MockExecutionMsg::WaitForCompletedPoint(min_point, reply) => {
                let ready = self.state.completed_point >= min_point;
                self.register_waiter(ready, |tx| MockWaiter::CompletedPoint(min_point, tx), reply);
            }
        }
    }
}

impl Actor for MockGpuActor {
    type Message = MockGpuMsg;

    fn handle(&mut self, msg: Self::Message) -> Flow {
        match msg {
            MockGpuMsg::Control(control) => self.handle_control(control),
            MockGpuMsg::Resource(resource) => self.handle_resource(resource),
            MockGpuMsg::Execution(execution) => self.handle_execution(execution),
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.waiters.clear();
    }
}
