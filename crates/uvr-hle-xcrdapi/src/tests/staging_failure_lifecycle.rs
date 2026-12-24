// SPDX-License-Identifier: MIT

use std::sync::mpsc::Receiver;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::ComDispatcher;

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_MIN_QUEUE_CAPACITY,
    DSTORAGE_SOURCE_MEMORY, DStorageErrorRecord, DStorageQueueDesc, DStorageQueueInfo,
    DStorageRequest,
};
use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK};

use super::event_waiter::{RecordedSignal, make_recording_module};
use super::{
    create_factory, create_queue, create_status_array, len_u32, make_proxy, mut_ptr_u64, ptr_u64,
};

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

pub(super) fn query_queue_info(module: &XcrdModule, queue: u64) -> DStorageQueueInfo {
    let mut info = DStorageQueueInfo {
        desc: DStorageQueueDesc {
            source_type: 0,
            capacity: 0,
            priority: 0,
            pad0: 0,
            pad1: 0,
            name_ptr: 0,
            device_ptr: 0,
        },
        empty_slot_count: 0,
        request_count_until_auto_submit: 0,
        reserved: 0,
    };
    assert_eq!(
        module
            .invoke_com(
                ComInterfaceId::DStorageQueue.as_u32(),
                queue,
                11,
                &[mut_ptr_u64(&raw mut info)],
            )
            .return_value,
        HRESULT_S_OK
    );
    info
}

pub(super) fn take_error_record(module: &XcrdModule, queue: u64) -> DStorageErrorRecord {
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

fn wait_for_event(rx: &Receiver<RecordedSignal>, expected_event: u64) {
    loop {
        match rx.recv() {
            Ok(RecordedSignal::Event(handle)) if handle == expected_event => break,
            Ok(_) => {}
            Err(err) => {
                panic!("recording channel closed before event 0x{expected_event:x}: {err}");
            }
        }
    }
}

#[test]
fn query_info_counts_staged_failures_in_empty_slots_and_auto_submit_countdown() {
    let (module, _, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let q_id = ComInterfaceId::DStorageQueue.as_u32();

    let src = b"TOO_LARGE";
    let mut dst = [0u8; 4];
    let mut bad_req = make_mem_request(src, &mut dst);
    bad_req.dest_buffer = 0;

    for _ in 0..5 {
        assert_eq!(
            module
                .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
                .return_value,
            HRESULT_S_OK
        );
    }

    let before_submit = query_queue_info(&module, queue);
    assert_eq!(
        before_submit.empty_slot_count,
        DSTORAGE_MIN_QUEUE_CAPACITY - 5
    );
    assert_eq!(
        before_submit.request_count_until_auto_submit,
        DSTORAGE_MIN_QUEUE_CAPACITY - 5
    );

    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xCAFE_1001])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );
    wait_for_event(&rx, 0xCAFE_1001);

    let after_submit = query_queue_info(&module, queue);
    assert_eq!(after_submit.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY);
    assert_eq!(
        after_submit.request_count_until_auto_submit,
        DSTORAGE_MIN_QUEUE_CAPACITY
    );

    module.release_com(q_id, queue);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn close_with_staged_failures_completes_pending_status_barriers() {
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 2);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src = b"VALID_BEFORE_CLOSE";
    let mut dst = [0u8; 18];
    let valid_req = make_mem_request(src, &mut dst);
    let mut bad_req = make_mem_request(src, &mut dst);
    bad_req.dest_buffer = 0;

    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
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
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const valid_req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 4, &[ptr_u64(&raw const status_proxy), 1])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[0])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[1])
            .return_value,
        0
    );

    assert_eq!(
        module.invoke_com(q_id, queue, 8, &[]).return_value,
        HRESULT_S_OK
    );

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
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[1])
            .return_value,
        1
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[1])
            .return_value,
        HRESULT_E_ABORT
    );
    assert_eq!(dst, [0u8; 18]);

    let closed_rec_before = take_error_record(&module, queue);
    assert_eq!(closed_rec_before.failure_count, 2);
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
            .return_value,
        HRESULT_S_OK
    );
    let closed_rec_after = take_error_record(&module, queue);
    assert_eq!(closed_rec_after.failure_count, 1);
    assert_eq!(
        closed_rec_after.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn capacity_triggered_auto_submit_driven_by_staged_failures() {
    let (module, _, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src = b"CAP_FAIL";
    let mut dst = [0u8; 4];
    let mut bad_req = make_mem_request(src, &mut dst);
    bad_req.dest_buffer = 0;

    let before_cap = usize::from(DSTORAGE_MIN_QUEUE_CAPACITY - 1);
    for _ in 0..before_cap {
        assert_eq!(
            module
                .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
                .return_value,
            HRESULT_S_OK
        );
    }
    assert_eq!(
        module
            .invoke_com(q_id, queue, 4, &[ptr_u64(&raw const status_proxy), 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xCAFE_2002])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[0])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[0])
            .return_value,
        HRESULT_E_PENDING
    );
    let almost_full = query_queue_info(&module, queue);
    assert_eq!(almost_full.request_count_until_auto_submit, 1);

    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const bad_req)])
            .return_value,
        HRESULT_S_OK
    );
    wait_for_event(&rx, 0xCAFE_2002);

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
        HRESULT_E_INVALIDARG
    );
    let after_auto_submit = query_queue_info(&module, queue);
    assert_eq!(
        after_auto_submit.empty_slot_count,
        DSTORAGE_MIN_QUEUE_CAPACITY
    );
    assert_eq!(
        after_auto_submit.request_count_until_auto_submit,
        DSTORAGE_MIN_QUEUE_CAPACITY
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}
