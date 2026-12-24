// SPDX-License-Identifier: MIT

use std::sync::mpsc::Receiver;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::ComDispatcher;

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_SOURCE_MEMORY,
    DSTORAGE_X_SOURCE_TYPE_SHIFT, DStorageErrorRecord, DStorageRequest, DStorageRequestX,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};

use super::event_waiter::{RecordedSignal, make_recording_module};
use super::factory_x::{create_factory_x2, create_queue_x2, create_status_array_x};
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

#[test]
fn staging_rejected_request_propagates_hresult_to_status_and_does_not_stall_barriers() {
    let (module, log, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_0011);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src = b"REJECT_DEST_TOO_SMALL";
    let mut dst = [0u8; 4];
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
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 55])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xBEEF_1001])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );

    wait_until_event_and_drain(&module, queue, &rx, 0xBEEF_1001);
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
    assert_eq!(dst, [0u8; 4]);
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_0011,
                value: 55,
            },
            RecordedSignal::Event(0xBEEF_1001),
        ]
    );

    let err_rec = take_error_record(&module, queue);
    assert_eq!(err_rec.failure_count, 1);
    assert_eq!(
        err_rec.first_failure_hresult.cast_unsigned(),
        u32::try_from(HRESULT_E_INVALIDARG).unwrap_or(0)
    );
    assert_eq!(
        err_rec.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn mixed_batch_completes_valid_request_and_reports_staging_rejection_in_status() {
    let (module, log, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 2);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_0022);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src1 = b"VALID_FIRST_ITEM";
    let mut dst1 = [0u8; 16];
    let valid_req1 = make_mem_request(src1, &mut dst1);

    let src2 = b"VALID_SECOND_ITEM";
    let mut dst2 = [0u8; 17];
    let valid_req2 = make_mem_request(src2, &mut dst2);

    let mut bad_dst = [0u8; 8];
    let mut rejected_req = make_mem_request(b"TOO_BIG_FOR_DST", &mut bad_dst);
    rejected_req.dest_size = 4;

    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const valid_req1)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const rejected_req)])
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
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const rejected_req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const valid_req2)])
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
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 99])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xBEEF_2002])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );

    wait_until_event_and_drain(&module, queue, &rx, 0xBEEF_2002);
    assert_eq!(&dst1, src1);
    assert_eq!(&dst2, src2);
    assert_eq!(bad_dst, [0u8; 8]);

    for slot in [0u64, 1u64] {
        assert_eq!(
            module
                .invoke_com(st_id, status_handle, 3, &[slot])
                .return_value,
            1
        );
        assert_eq!(
            module
                .invoke_com(st_id, status_handle, 4, &[slot])
                .return_value,
            HRESULT_E_INVALIDARG
        );
    }
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_0022,
                value: 99,
            },
            RecordedSignal::Event(0xBEEF_2002),
        ]
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn console_x_staging_rejected_request_propagates_hresult_to_status() {
    let (module, log, rx) = make_recording_module(None, None);
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();
    let factory = create_factory_x2(&module);
    let queue = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
    let status_handle = create_status_array_x(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_0033);

    let payload = *b"CONSOLE_X_REJECT";
    let mut dst = [0u8; 8];
    let bad_req = DStorageRequestX {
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
            .invoke_com(q_id, queue, 5, &[ptr_u64(&raw const fence_proxy), 77])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 12, &[0xBEEF_3003])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );

    wait_until_event_and_drain(&module, queue, &rx, 0xBEEF_3003);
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
    assert_eq!(dst, [0u8; 8]);
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_0033,
                value: 77,
            },
            RecordedSignal::Event(0xBEEF_3003),
        ]
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(fac_x_id, factory);
}
