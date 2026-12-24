// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{
    CarrierHost, CarrierVmError, ComDispatcher, FenceSignalError, FenceSignalSink,
};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_SIGNAL, DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_SOURCE_MEMORY,
    DSTORAGE_X_SOURCE_TYPE_SHIFT, DStorageErrorRecord, DStorageRequest, DStorageRequestX,
};
use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::status::{BarrierAction, QueueBarrierTracker, StagedBarrier, StatusArrayState};

use super::event_waiter::{
    RecordedSignal, RecordingCarrierHost, RecordingFenceSink, RecordingLog, make_recording_module,
};
use super::factory_x::{create_factory_x2, create_queue_x2, create_status_array_x};
use super::{
    create_factory, create_queue, create_status_array, ensure_test_vtables_registered, len_u32,
    make_proxy, mut_ptr_u64, ptr_u64, test_vtbl_addr,
};

fn take_error_record(module: &XcrdModule, queue: u64) -> DStorageErrorRecord {
    let mut rec = DStorageErrorRecord {
        failure_count: 0,
        pad0: 0,
        first_failure_hresult: 0,
        first_failure_command_type: 99,
    };
    assert_eq!(
        module
            .invoke_com(
                ComInterfaceId::DStorageQueue.as_u32(),
                queue,
                10,
                &[mut_ptr_u64(&raw mut rec)],
            )
            .return_value,
        HRESULT_S_OK
    );
    rec
}

fn make_mem_request(src: &[u8], dst: &mut [u8]) -> DStorageRequest {
    let options =
        u64::from(DSTORAGE_COMPRESSION_FORMAT_NONE) | (u64::from(DSTORAGE_SOURCE_MEMORY) << 8);
    DStorageRequest {
        options,
        source_file_or_ptr: ptr_u64(src.as_ptr()),
        source_offset_or_size: u64::from(len_u32(src.len())),
        source_size: 0,
        source_pad: 0,
        dest_buffer: mut_ptr_u64(dst.as_mut_ptr()),
        dest_size: len_u32(dst.len()),
        dest_reserved: [0; 7],
        uncompressed_size: len_u32(dst.len()),
        uncompressed_pad: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    }
}

fn wait_until_event_and_drain(
    module: &XcrdModule,
    queue: u64,
    rx: &Receiver<RecordedSignal>,
    expected_event: u64,
) {
    loop {
        match rx.recv() {
            Ok(RecordedSignal::Event(handle)) if handle == expected_event => break,
            Ok(_) => {}
            Err(err) => {
                panic!("recording channel closed before event 0x{expected_event:x}: {err}");
            }
        }
    }
    assert_eq!(
        module
            .invoke_com(ComInterfaceId::DStorageQueue.as_u32(), queue, 8, &[])
            .return_value,
        HRESULT_S_OK
    );
}

fn non_zero(val: u64) -> NonZeroU64 {
    match NonZeroU64::new(val) {
        Some(nz) => nz,
        None => panic!("expected non-zero handle"),
    }
}

#[test]
fn barrier_tracker_orders_signal_and_event_without_consuming_status_errors() {
    let (ev1, ev2) = (non_zero(0x111), non_zero(0x222));
    let log = RecordingLog::without_receiver();
    let host: Arc<dyn CarrierHost> = Arc::new(RecordingCarrierHost {
        log: Arc::clone(&log),
        fail_with: None,
    });
    let sink: Arc<dyn FenceSignalSink> = Arc::new(RecordingFenceSink {
        log: Arc::clone(&log),
        fail_with: None,
    });
    let status = match StatusArrayState::new(1) {
        Ok(arr) => Arc::new(arr),
        Err(err) => panic!("StatusArrayState::new failed: {err}"),
    };
    assert!(status.reset_slot(0).is_ok());

    let mut tracker = QueueBarrierTracker::new();
    tracker.activate_barriers(vec![
        StagedBarrier {
            start_seq: 1,
            end_seq: 1,
            action: BarrierAction::FenceSignal {
                fence_handle: 0xF001,
                value: 42,
                fence_sink: Some(Arc::clone(&sink)),
            },
        },
        StagedBarrier {
            start_seq: 1,
            end_seq: 1,
            action: BarrierAction::Event {
                event_handle: ev1,
                carrier_host: Some(Arc::clone(&host)),
            },
        },
        StagedBarrier {
            start_seq: 0,
            end_seq: 1,
            action: BarrierAction::Status {
                status_array: Arc::clone(&status),
                slot_index: 0,
            },
        },
        StagedBarrier {
            start_seq: 2,
            end_seq: 2,
            action: BarrierAction::Event {
                event_handle: ev2,
                carrier_host: Some(Arc::clone(&host)),
            },
        },
    ]);

    tracker.complete_seq(2, HRESULT_S_OK);
    assert_eq!(log.take(), [] as [RecordedSignal; 0]);
    assert!(!status.is_complete(0));

    tracker.complete_seq(1, HRESULT_E_ABORT);
    assert!(status.is_complete(0));
    assert_eq!(status.hresult(0), HRESULT_E_ABORT);
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xF001,
                value: 42,
            },
            RecordedSignal::Event(0x111),
            RecordedSignal::Event(0x222),
        ]
    );
}

#[test]
fn enqueue_signal_and_set_event_wait_for_queued_requests_and_submit_in_order() {
    let (module, log, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_0007);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src = b"SIGNAL_EVENT_ORDERED_PAYLOAD";
    let mut dst = vec![0u8; src.len()];
    let req = make_mem_request(src, &mut dst);

    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 77])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xCAFE_BABE])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 4, &[ptr_u64(&raw const status_proxy), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(log.take(), [] as [RecordedSignal; 0]);

    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );
    wait_until_event_and_drain(&module, queue, &rx, 0xCAFE_BABE);
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[0])
            .return_value,
        1
    );
    assert_eq!(dst.as_slice(), src);
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_0007,
                value: 77,
            },
            RecordedSignal::Event(0xCAFE_BABE),
        ]
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn console_x_submit_fires_signal_and_event_in_order() {
    let (module, log, rx) = make_recording_module(None, None);
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();
    let factory = create_factory_x2(&module);
    let queue = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
    let status_handle = create_status_array_x(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_0009);

    let payload = *b"CONSOLE_X_SUBMIT";
    let mut dst = [0u8; 16];
    let req = DStorageRequestX {
        options: u64::from(DSTORAGE_SOURCE_MEMORY) << DSTORAGE_X_SOURCE_TYPE_SHIFT,
        destination: mut_ptr_u64(dst.as_mut_ptr()),
        destination_reserved: 0,
        destination_size: len_u32(dst.len()),
        destination_pad: 0,
        source_file_or_ptr: ptr_u64(payload.as_ptr()),
        source_offset: 0,
        source_size: len_u32(payload.len()),
        intermediate_size: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    };

    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 123])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xBEEF_0001])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 4, &[ptr_u64(&raw const status_proxy), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );
    wait_until_event_and_drain(&module, queue, &rx, 0xBEEF_0001);
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[0])
            .return_value,
        1
    );
    assert_eq!(dst, payload);
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_0009,
                value: 123,
            },
            RecordedSignal::Event(0xBEEF_0001),
        ]
    );
    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(fac_x_id, factory);
}

#[test]
fn invalid_signal_and_event_handles_record_errors_without_firing() {
    let (module, log, rx) = make_recording_module(None, None);
    drop(rx);
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let factory = create_factory_x2(&module);
    let queue = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);

    assert_eq!(
        module.invoke_com(q_id, queue, 12, &[0]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(take_error_record(&module, queue).failure_count, 0);
    assert_eq!(log.take(), [] as [RecordedSignal; 0]);

    assert_eq!(
        module.invoke_com(q_id, queue, 5, &[0, 999]).return_value,
        HRESULT_S_OK
    );
    let null_err = take_error_record(&module, queue);
    assert_eq!(null_err.failure_count, 1);
    assert_eq!(
        null_err.first_failure_hresult.cast_unsigned(),
        u32::try_from(HRESULT_E_INVALIDARG).unwrap_or(0)
    );
    assert_eq!(
        null_err.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_SIGNAL
    );

    ensure_test_vtables_registered();
    let wrong_iface_proxy = ComProxyHeader {
        vtbl: test_vtbl_addr(ComInterfaceId::DStorageStatusArray),
        refs: 1,
        iface_id: ComInterfaceId::D3D12Fence.as_u32(),
        handle: 0xD3D1_2000_0000_0099,
    };
    assert_eq!(
        module
            .invoke_com(
                q_id,
                queue,
                5,
                &[ptr_u64(&raw const wrong_iface_proxy), 555],
            )
            .return_value,
        HRESULT_S_OK
    );
    let forged_err = take_error_record(&module, queue);
    assert_eq!(forged_err.failure_count, 1);
    assert_eq!(
        forged_err.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_SIGNAL
    );
    assert_eq!(log.take(), [] as [RecordedSignal; 0]);

    module.release_com(q_id, queue);
    module.release_com(fac_x_id, factory);
}

#[test]
fn sink_and_host_errors_do_not_block_subsequent_barriers() {
    let (module, log, rx) = make_recording_module(
        Some(CarrierVmError::SystemFailure { code: 6 }),
        Some(FenceSignalError::UnknownFence { handle: 0x55 }),
    );
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0x55);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    assert_eq!(
        module
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 11])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 12, &[0x777]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 4, &[ptr_u64(&raw const status_proxy), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );
    wait_until_event_and_drain(&module, queue, &rx, 0x777);
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[0])
            .return_value,
        1
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0x55,
                value: 11,
            },
            RecordedSignal::Event(0x777),
        ]
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}
