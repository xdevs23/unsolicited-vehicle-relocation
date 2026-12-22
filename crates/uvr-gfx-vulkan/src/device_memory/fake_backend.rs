// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use uvr_gfx_core::{
    BufferDesc, BufferHandle, GfxError, ImageDesc, ImageHandle, MemoryPoolStats,
    PipelineTimestampSample, PixelFormat, PressureCause, QueueRole, ReclaimOutcome, RecordedGpuOp,
    ResourceHeapSetHandle, ResourceHeapUpdate, SamplerHeapSetHandle, SamplerHeapUpdate,
    StagingUploadResult, SubmissionTicket, TimelinePoint, UploadRoute,
};

use super::backend::MemoryBackend;
use super::{MemoryOpOutcome, PresentBlitCommand, SubmitStepOutcome, UploadStepOutcome};
use crate::error::VulkanError;
use crate::pipeline_table::PipelineTable;
use crate::pressure::PendingPressureEvent;
use crate::staging_batch::{UploadBatchState, UploadBatchStepOutcome};

pub(super) struct FakeMemoryBackend {
    pub(super) own_allocated: Vec<u64>,
    pub(super) pending_pressure_events: Vec<PendingPressureEvent>,
    pub(super) destroy_calls: Arc<AtomicUsize>,
    pub(super) waited_idle_on_destroy: Arc<AtomicBool>,
    pub(super) panic_on_validate: Arc<AtomicBool>,
    pub(super) timestamps_enabled: Arc<AtomicBool>,
    pub(super) upload_waits_remaining: usize,
}

impl FakeMemoryBackend {
    pub(super) fn new() -> Self {
        Self {
            own_allocated: vec![4096, 1024],
            pending_pressure_events: vec![PendingPressureEvent {
                cause: PressureCause::AllocationEvent,
                pending_request: None,
                allocation_failed: false,
            }],
            destroy_calls: Arc::new(AtomicUsize::new(0)),
            waited_idle_on_destroy: Arc::new(AtomicBool::new(false)),
            panic_on_validate: Arc::new(AtomicBool::new(false)),
            timestamps_enabled: Arc::new(AtomicBool::new(false)),
            upload_waits_remaining: 1,
        }
    }

    fn take_outcome<T>(&mut self, result: Result<T, VulkanError>) -> MemoryOpOutcome<T> {
        MemoryOpOutcome {
            result,
            pressure_events: std::mem::take(&mut self.pending_pressure_events),
            own_allocated: self.own_allocated.clone(),
        }
    }
}

impl MemoryBackend for FakeMemoryBackend {
    fn own_allocated_by_heap(&mut self) -> Result<Vec<u64>, VulkanError> {
        Ok(self.own_allocated.clone())
    }

    fn memory_stats(&mut self) -> MemoryOpOutcome<MemoryPoolStats> {
        self.take_outcome(Ok(MemoryPoolStats {
            allocated_bytes: 5120,
            slab_capacity_bytes: 8192,
            live_device_allocations: 1,
            slab_count: 1,
            dedicated_count: 0,
            staging_capacity_bytes: 4096,
            staging_in_flight_bytes: 0,
        }))
    }

    fn create_buffer(&mut self, _desc: BufferDesc) -> MemoryOpOutcome<BufferHandle> {
        self.take_outcome(Ok(BufferHandle::new(NonZeroU64::MIN)))
    }

    fn create_buffers(
        &mut self,
        descs: Box<[BufferDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<BufferHandle, GfxError>>> {
        let mut out = Vec::with_capacity(descs.len());
        for (idx, desc) in descs.iter().enumerate() {
            if desc.usage.is_empty() {
                out.push(Err(GfxError::InvalidBufferUsage));
            } else {
                let raw = u64::try_from(idx + 1).unwrap_or(1);
                let handle = BufferHandle::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN));
                out.push(Ok(handle));
            }
        }
        self.take_outcome(Ok(out))
    }

    fn destroy_buffer(&mut self, _handle: BufferHandle) -> MemoryOpOutcome<()> {
        self.take_outcome(Ok(()))
    }

    fn buffer_device_address(&mut self, _handle: BufferHandle) -> Result<u64, VulkanError> {
        Ok(0x1000)
    }

    fn create_image(&mut self, _desc: ImageDesc) -> MemoryOpOutcome<ImageHandle> {
        self.take_outcome(Ok(ImageHandle::new(NonZeroU64::MIN)))
    }

    fn create_images(
        &mut self,
        descs: Box<[ImageDesc]>,
    ) -> MemoryOpOutcome<Vec<Result<ImageHandle, GfxError>>> {
        let mut out = Vec::with_capacity(descs.len());
        for (idx, desc) in descs.iter().enumerate() {
            if desc.format == PixelFormat::Unknown {
                out.push(Err(GfxError::UnsupportedImageFormat {
                    format: desc.format,
                }));
            } else {
                let raw = u64::try_from(idx + 1).unwrap_or(1);
                let handle = ImageHandle::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN));
                out.push(Ok(handle));
            }
        }
        self.take_outcome(Ok(out))
    }

    fn destroy_image(&mut self, _handle: ImageHandle) -> MemoryOpOutcome<()> {
        self.take_outcome(Ok(()))
    }

    fn create_sampler_heap_set(
        &mut self,
        _descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, VulkanError> {
        Ok(SamplerHeapSetHandle::new(NonZeroU64::MIN))
    }

    fn update_sampler_heap_set(
        &mut self,
        _handle: SamplerHeapSetHandle,
        _updates: &[SamplerHeapUpdate],
    ) -> Result<(), VulkanError> {
        Ok(())
    }

    fn destroy_sampler_heap_set(
        &mut self,
        _handle: SamplerHeapSetHandle,
    ) -> Result<(), VulkanError> {
        Ok(())
    }

    fn create_resource_heap_set(
        &mut self,
        _descriptor_count: u32,
    ) -> MemoryOpOutcome<ResourceHeapSetHandle> {
        self.take_outcome(Ok(ResourceHeapSetHandle::new(NonZeroU64::MIN)))
    }

    fn update_resource_heap_set(
        &mut self,
        _handle: ResourceHeapSetHandle,
        _updates: &[ResourceHeapUpdate],
    ) -> Result<(), VulkanError> {
        Ok(())
    }

    fn destroy_resource_heap_set(&mut self, _handle: ResourceHeapSetHandle) -> MemoryOpOutcome<()> {
        self.take_outcome(Ok(()))
    }

    fn upload_buffer_step(
        &mut self,
        _dst: BufferHandle,
        _dst_offset: u64,
        data: Box<[u8]>,
        _len_u64: u64,
        _atom_size: u64,
    ) -> MemoryOpOutcome<UploadStepOutcome> {
        if self.upload_waits_remaining > 0 {
            self.upload_waits_remaining -= 1;
            let ticket = SubmissionTicket {
                role: QueueRole::Transfer,
                point: TimelinePoint::new(NonZeroU64::MIN),
            };
            self.take_outcome(Ok(UploadStepOutcome::Wait { ticket, data }))
        } else {
            self.take_outcome(Ok(UploadStepOutcome::Done(StagingUploadResult {
                route: UploadRoute::StagedCopy,
                bytes_copied: 4,
                ticket: Some(SubmissionTicket {
                    role: QueueRole::Transfer,
                    point: TimelinePoint::new(NonZeroU64::MIN),
                }),
            })))
        }
    }

    fn upload_buffers_step(
        &mut self,
        mut state: UploadBatchState,
        _atom_size: u64,
    ) -> MemoryOpOutcome<UploadBatchStepOutcome> {
        let ticket = SubmissionTicket {
            role: QueueRole::Transfer,
            point: TimelinePoint::new(NonZeroU64::MIN),
        };
        if self.upload_waits_remaining > 0
            && let Some(upload) = state.next_upload()
        {
            self.upload_waits_remaining -= 1;
            let len = upload.len_u64;
            state.record_next_result(Ok(StagingUploadResult {
                route: UploadRoute::StagedCopy,
                bytes_copied: len,
                ticket: Some(ticket),
            }));
            return self.take_outcome(Ok(UploadBatchStepOutcome::Wait { ticket, state }));
        }
        while let Some(upload) = state.next_upload() {
            let len = upload.len_u64;
            state.record_next_result(Ok(StagingUploadResult {
                route: UploadRoute::StagedCopy,
                bytes_copied: len,
                ticket: Some(ticket),
            }));
        }
        self.take_outcome(Ok(UploadBatchStepOutcome::Done(state.into_results())))
    }

    fn submit_ops_step(
        &mut self,
        role: QueueRole,
        _ops: Box<[RecordedGpuOp]>,
        _wait_tickets: Box<[SubmissionTicket]>,
        _pipelines: &PipelineTable,
        _mesh_shader: Option<&ash::ext::mesh_shader::Device>,
    ) -> MemoryOpOutcome<SubmitStepOutcome> {
        self.take_outcome(Ok(SubmitStepOutcome::Done(SubmissionTicket {
            role,
            point: TimelinePoint::new(NonZeroU64::MIN),
        })))
    }

    fn reclaim_memory(
        &mut self,
        _target_bytes: u64,
    ) -> MemoryOpOutcome<(ReclaimOutcome, Vec<u64>)> {
        let alloc = self.own_allocated.clone();
        self.take_outcome(Ok((
            ReclaimOutcome {
                released_bytes: 0,
                slabs_freed: 0,
                staging_shrunk_bytes: 0,
            },
            alloc,
        )))
    }

    fn validate_image(&mut self, _image: ImageHandle) -> Result<(), VulkanError> {
        assert!(
            !self.panic_on_validate.load(Ordering::Acquire),
            "simulated memory actor panic"
        );
        Ok(())
    }

    fn submit_present_blit(
        &mut self,
        _command: PresentBlitCommand,
    ) -> MemoryOpOutcome<SubmissionTicket> {
        self.take_outcome(Ok(SubmissionTicket {
            role: QueueRole::Graphics,
            point: TimelinePoint::new(NonZeroU64::MIN),
        }))
    }

    fn set_pipeline_timestamps_enabled(&mut self, enabled: bool) -> Result<(), VulkanError> {
        self.timestamps_enabled.store(enabled, Ordering::Release);
        Ok(())
    }

    fn drain_pipeline_timestamps(&mut self) -> Result<Vec<PipelineTimestampSample>, VulkanError> {
        Ok(Vec::new())
    }

    fn destroy_subsystem(&mut self, wait_idle_first: bool) {
        self.waited_idle_on_destroy
            .store(wait_idle_first, Ordering::Release);
        let prev = self.destroy_calls.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
    }
}
