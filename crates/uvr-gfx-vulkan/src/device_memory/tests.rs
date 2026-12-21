// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use uvr_actor::{Intake, spawn};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxActorRole, GfxError, ImageDesc, ImageHandle,
    MemoryPoolStats, MemoryRole, PipelineTimestampSample, PressureCause, QueueRole, ReclaimOutcome,
    RecordedGpuOp, SamplerHeapSetHandle, SamplerHeapUpdate, StagingUploadResult, SubmissionTicket,
    TimelinePoint, UploadRoute,
};

use super::actor::MemoryActor;
use super::backend::MemoryBackend;
use super::{
    MemoryActorHandle, MemoryOpOutcome, PresentBlitCommand, SubmitStepOutcome, UploadStepOutcome,
};
use crate::error::VulkanError;
use crate::pipeline_table::PipelineTable;
use crate::pressure::PendingPressureEvent;

struct FakeMemoryBackend {
    own_allocated: Vec<u64>,
    pending_pressure_events: Vec<PendingPressureEvent>,
    destroy_calls: Arc<AtomicUsize>,
    waited_idle_on_destroy: Arc<AtomicBool>,
    panic_on_validate: Arc<AtomicBool>,
    timestamps_enabled: Arc<AtomicBool>,
    upload_waits_remaining: usize,
}

impl FakeMemoryBackend {
    fn new() -> Self {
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

    fn destroy_buffer(&mut self, _handle: BufferHandle) -> MemoryOpOutcome<()> {
        self.take_outcome(Ok(()))
    }

    fn buffer_device_address(&mut self, _handle: BufferHandle) -> Result<u64, VulkanError> {
        Ok(0x1000)
    }

    fn create_image(&mut self, _desc: ImageDesc) -> MemoryOpOutcome<ImageHandle> {
        self.take_outcome(Ok(ImageHandle::new(NonZeroU64::MIN)))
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

#[test]
fn own_allocated_query_is_pure_and_typed_commands_handle_wait_retry_and_clean_shutdown() {
    let backend = FakeMemoryBackend::new();
    let destroy_calls = Arc::clone(&backend.destroy_calls);
    let waited_idle = Arc::clone(&backend.waited_idle_on_destroy);
    let timestamps_enabled = Arc::clone(&backend.timestamps_enabled);
    let Ok(raw_handle) = spawn(
        "uvr-test-mem",
        Intake::unbounded(),
        MemoryActor::new(backend),
    ) else {
        panic!("memory actor must spawn");
    };
    let handle = MemoryActorHandle { handle: raw_handle };

    assert_eq!(handle.own_allocated_by_heap(), Ok(vec![4096, 1024]));

    let Ok(create_outcome) = handle.create_buffer(BufferDesc {
        size: NonZeroU64::MIN,
        usage: BufferUsageFlags::TRANSFER_DST,
        role: MemoryRole::GpuOnly,
    }) else {
        panic!("create_buffer must succeed");
    };
    assert_eq!(create_outcome.pressure_events.len(), 1);
    assert!(create_outcome.result.is_ok());

    let payload: Box<[u8]> = Box::from([1u8, 2, 3, 4].as_slice());
    let Ok(first_upload) =
        handle.upload_buffer_step(BufferHandle::new(NonZeroU64::MIN), 0, payload, 4, 64)
    else {
        panic!("first upload step must succeed");
    };
    let Ok(UploadStepOutcome::Wait {
        data: returned_payload,
        ..
    }) = first_upload.result
    else {
        panic!("expected Wait with returned payload");
    };
    assert_eq!(&*returned_payload, &[1u8, 2, 3, 4]);

    let Ok(second_upload) = handle.upload_buffer_step(
        BufferHandle::new(NonZeroU64::MIN),
        0,
        returned_payload,
        4,
        64,
    ) else {
        panic!("second upload step must succeed");
    };
    assert!(matches!(
        second_upload.result,
        Ok(UploadStepOutcome::Done(_))
    ));

    assert_eq!(handle.set_pipeline_timestamps_enabled(true), Ok(()));
    assert!(timestamps_enabled.load(Ordering::Acquire));
    assert_eq!(handle.drain_pipeline_timestamps(), Ok(Vec::new()));
    assert_eq!(handle.set_pipeline_timestamps_enabled(false), Ok(()));
    assert!(!timestamps_enabled.load(Ordering::Acquire));

    handle.shutdown();
    assert_eq!(destroy_calls.load(Ordering::Acquire), 1);
    assert!(!waited_idle.load(Ordering::Acquire));

    assert_eq!(
        handle.own_allocated_by_heap(),
        Err(GfxError::ActorStopped {
            actor: GfxActorRole::Memory,
        })
    );
}

#[test]
fn memory_actor_panic_waits_device_idle_before_destroying_subsystem() {
    let backend = FakeMemoryBackend::new();
    let destroy_calls = Arc::clone(&backend.destroy_calls);
    let waited_idle = Arc::clone(&backend.waited_idle_on_destroy);
    backend.panic_on_validate.store(true, Ordering::Release);
    let Ok(raw_handle) = spawn(
        "uvr-test-mem-panic",
        Intake::unbounded(),
        MemoryActor::new(backend),
    ) else {
        panic!("memory actor must spawn");
    };
    let handle = MemoryActorHandle { handle: raw_handle };

    assert_eq!(
        handle.validate_image(ImageHandle::new(NonZeroU64::MIN)),
        Err(GfxError::ActorStopped {
            actor: GfxActorRole::Memory,
        })
    );
    assert_eq!(handle.handle.wait_stopped(), Ok(()));
    assert_eq!(destroy_calls.load(Ordering::Acquire), 1);
    assert!(waited_idle.load(Ordering::Acquire));
}
