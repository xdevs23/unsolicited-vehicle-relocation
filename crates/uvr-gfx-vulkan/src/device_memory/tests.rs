// SPDX-License-Identifier: MIT

use std::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::{Intake, spawn};
use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxActorRole, GfxError, ImageDesc, ImageDimension,
    ImageHandle, ImageUsageFlags, MemoryRole, PixelFormat,
};

use super::actor::MemoryActor;
use super::fake_backend::FakeMemoryBackend;
use super::{MemoryActorHandle, UploadStepOutcome};
use crate::staging_batch::{OwnedBufferUpload, UploadBatchState, UploadBatchStepOutcome};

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

    let payload: Box<[u8]> = vec![1u8, 2, 3, 4].into_boxed_slice();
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
        Ok(UploadStepOutcome::Done(ref r)) if r.bytes_copied == 4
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

#[test]
fn memory_actor_batches_create_buffers_images_and_resumes_upload_buffers_step() {
    let backend = FakeMemoryBackend::new();
    let Ok(raw_handle) = spawn(
        "uvr-test-mem-batch",
        Intake::unbounded(),
        MemoryActor::new(backend),
    ) else {
        panic!("memory actor must spawn");
    };
    let handle = MemoryActorHandle { handle: raw_handle };

    let descs = Box::from([
        BufferDesc {
            size: NonZeroU64::MIN,
            usage: BufferUsageFlags::TRANSFER_DST,
            role: MemoryRole::GpuOnly,
        },
        BufferDesc {
            size: NonZeroU64::MIN,
            usage: BufferUsageFlags::empty(),
            role: MemoryRole::GpuOnly,
        },
        BufferDesc {
            size: NonZeroU64::MIN,
            usage: BufferUsageFlags::STORAGE,
            role: MemoryRole::Upload,
        },
    ]);
    let Ok(created) = handle.create_buffers(descs) else {
        panic!("create_buffers ask must succeed");
    };
    assert_eq!(created.pressure_events.len(), 1);
    let Ok(items) = created.result else {
        panic!("create_buffers result must be Ok");
    };
    assert_eq!(items.len(), 3);
    assert!(items[0].is_ok());
    assert_eq!(items[1], Err(GfxError::InvalidBufferUsage));
    assert!(items[2].is_ok());

    let state = UploadBatchState::new(vec![
        OwnedBufferUpload {
            dst: BufferHandle::new(NonZeroU64::MIN),
            dst_offset: 0,
            data: vec![1u8, 2, 3, 4],
            len_u64: 4,
        },
        OwnedBufferUpload {
            dst: BufferHandle::new(NonZeroU64::MIN),
            dst_offset: 4,
            data: vec![5u8, 6, 7, 8, 9, 10],
            len_u64: 6,
        },
    ]);
    let Ok(first) = handle.upload_buffers_step(state, 64) else {
        panic!("first upload_buffers_step ask must succeed");
    };
    let Ok(UploadBatchStepOutcome::Wait { state: resumed, .. }) = first.result else {
        panic!("expected Wait with partial progress");
    };
    assert_eq!(resumed.next_index(), 1);
    assert_eq!(resumed.completed_results().len(), 1);
    assert_eq!(
        resumed.completed_results()[0]
            .as_ref()
            .map(|r| r.bytes_copied),
        Ok(4)
    );

    let Ok(second) = handle.upload_buffers_step(resumed, 64) else {
        panic!("second upload_buffers_step ask must succeed");
    };
    let Ok(UploadBatchStepOutcome::Done(done)) = second.result else {
        panic!("expected Done on second step");
    };
    assert_eq!(done.len(), 2);
    assert_eq!(done[0].as_ref().map(|r| r.bytes_copied), Ok(4));
    assert_eq!(done[1].as_ref().map(|r| r.bytes_copied), Ok(6));

    handle.shutdown();
}

#[test]
fn memory_actor_batches_create_images_preserving_partial_failures() {
    let backend = FakeMemoryBackend::new();
    let Ok(raw_handle) = spawn(
        "uvr-test-mem-imgs",
        Intake::unbounded(),
        MemoryActor::new(backend),
    ) else {
        panic!("memory actor must spawn");
    };
    let handle = MemoryActorHandle { handle: raw_handle };

    let img_desc = |format: PixelFormat| ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: NonZeroU32::MIN,
        height: NonZeroU32::MIN,
        depth_or_layers: NonZeroU32::MIN,
        mip_levels: NonZeroU32::MIN,
        format,
        sample_count: NonZeroU32::MIN,
        usage: ImageUsageFlags::SAMPLED,
    };
    let Ok(created_imgs) = handle.create_images(Box::from([
        img_desc(PixelFormat::Rgba8Unorm),
        img_desc(PixelFormat::Unknown),
        img_desc(PixelFormat::D32Float),
    ])) else {
        panic!("create_images ask must succeed");
    };
    let Ok(img_items) = created_imgs.result else {
        panic!("create_images result must be Ok");
    };
    assert_eq!(img_items.len(), 3);
    assert!(img_items[0].is_ok());
    assert_eq!(
        img_items[1],
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Unknown,
        })
    );
    assert!(img_items[2].is_ok());

    handle.shutdown();
}
