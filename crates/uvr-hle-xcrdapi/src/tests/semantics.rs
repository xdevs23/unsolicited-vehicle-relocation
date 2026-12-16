// SPDX-License-Identifier: MIT

use std::fs;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{ApiStatus, ComDispatcher, DecompressionCodec};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_EVENT, DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_COMMAND_TYPE_SIGNAL,
    DSTORAGE_COMMAND_TYPE_STATUS, DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_MAX_QUEUE_CAPACITY,
    DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY, DStorageErrorRecord, DStorageQueueDesc,
    DStorageRequest, IID_IDSTORAGE_QUEUE2,
};
use crate::decompress::decompress;
use crate::error::{
    DecompressErrorKind, HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL,
    HRESULT_E_PENDING, HRESULT_S_OK, XcrdError,
};
use crate::queue::{QueueState, resolve_com_proxy_handle};
use crate::status::{QueueBarrierTracker, StagedBarrier, StatusArrayState};

use super::block_codec::build_codec_fixtures;
use super::{
    TempDir, create_factory, create_queue, create_status_array, ensure_test_vtables_registered,
    len_u32, make_file_request, make_proxy, mut_ptr_u64, open_file, ptr_u64, test_vtbl_addr,
};

const GARBAGE_HIGH_32: u64 = 0xDEAD_BEEF_0000_0000;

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

fn make_memory_request(src: &[u8], dst: &mut [u8], cancellation_tag: u64) -> DStorageRequest {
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
        cancellation_tag,
        name_ptr: 0,
    }
}

#[test]
fn multi_submit_and_out_of_order_status_barriers_wait_for_earlier_reads() {
    let status = match StatusArrayState::new(3) {
        Ok(arr) => Arc::new(arr),
        Err(err) => panic!("StatusArrayState::new failed: {err}"),
    };
    let tracker = QueueBarrierTracker::new();

    assert!(status.reset_slot(0).is_ok());
    assert!(status.reset_slot(1).is_ok());
    assert!(status.reset_slot(2).is_ok());

    tracker.activate_barriers(vec![StagedBarrier {
        start_seq: 0,
        end_seq: 1,
        status_array: Arc::clone(&status),
        slot_index: 0,
    }]);
    assert!(!status.is_complete(0));
    assert_eq!(status.hresult(0), HRESULT_E_PENDING);

    tracker.activate_barriers(vec![StagedBarrier {
        start_seq: 1,
        end_seq: 2,
        status_array: Arc::clone(&status),
        slot_index: 1,
    }]);
    tracker.complete_seq(2, HRESULT_S_OK);
    assert!(!status.is_complete(0));
    assert!(!status.is_complete(1));

    tracker.complete_seq(1, HRESULT_E_ABORT);
    assert!(status.is_complete(0));
    assert_eq!(status.hresult(0), HRESULT_E_ABORT);
    assert!(status.is_complete(1));
    assert_eq!(status.hresult(1), HRESULT_S_OK);

    tracker.activate_barriers(vec![StagedBarrier {
        start_seq: 2,
        end_seq: 2,
        status_array: Arc::clone(&status),
        slot_index: 2,
    }]);
    assert!(status.is_complete(2));
    assert_eq!(status.hresult(2), HRESULT_S_OK);
}

#[test]
fn cross_submit_status_barrier_waits_for_previously_submitted_read() {
    let dir = TempDir::new("multi-submit");
    let file_path = dir.root.join("chunk.bin");
    let payload = b"MULTI_SUBMIT_BARRIER_OK!";
    if let Err(err) = fs::write(&file_path, payload) {
        panic!("write failed: {err}");
    }
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let file_handle = open_file(&module, factory, &win_path);
    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_handle);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_FILE));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let mut dst = vec![0u8; payload.len()];
    let req = make_file_request(
        &file_proxy,
        0,
        len_u32(payload.len()),
        &mut dst,
        len_u32(payload.len()),
        DSTORAGE_COMPRESSION_FORMAT_NONE,
        1,
    );
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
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
    while module
        .invoke_com(st_id, status_handle, 3, &[0])
        .return_value
        == 0
    {
        thread::yield_now();
    }
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(dst, payload);

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn win64_upper_32_bit_garbage_is_masked_and_out_of_range_status_completes() {
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let fac_id = ComInterfaceId::DStorageFactory.as_u32();
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    assert_eq!(
        module
            .invoke_com(fac_id, factory, 6, &[GARBAGE_HIGH_32 | 0x5])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(fac_id, factory, 7, &[GARBAGE_HIGH_32 | (64 * 1024 * 1024)])
            .return_value,
        HRESULT_S_OK
    );

    let status_handle = create_status_array(&module, factory, GARBAGE_HIGH_32 | 4);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));

    let src = b"UPPER_BITS_OK!!";
    let mut dst = [0u8; 15];
    let req = make_memory_request(src, &mut dst, 1);
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                q_id,
                queue,
                4,
                &[ptr_u64(&raw const status_proxy), GARBAGE_HIGH_32 | 2],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(q_id, queue, 6, &[]).return_value,
        HRESULT_S_OK
    );
    while module
        .invoke_com(st_id, status_handle, 3, &[GARBAGE_HIGH_32 | 2])
        .return_value
        == 0
    {
        thread::yield_now();
    }
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[GARBAGE_HIGH_32 | 2])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(&dst, src);

    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 3, &[GARBAGE_HIGH_32 | 0x63])
            .return_value,
        1
    );
    assert_eq!(
        module
            .invoke_com(st_id, status_handle, 4, &[GARBAGE_HIGH_32 | 0x63])
            .return_value,
        HRESULT_E_INVALIDARG
    );

    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(fac_id, factory);
}

#[test]
fn forged_com_proxy_and_source_type_mismatch_are_rejected() {
    ensure_test_vtables_registered();
    let forged_vtbl: [u64; 1] = [0xBEEF];
    let forged_file = ComProxyHeader {
        vtbl: ptr_u64(forged_vtbl.as_ptr()),
        refs: 1,
        iface_id: ComInterfaceId::DStorageFile.as_u32(),
        handle: 0x5556_0003_0000_0001,
    };
    assert_eq!(
        resolve_com_proxy_handle(
            ptr_u64(&raw const forged_file),
            ComInterfaceId::DStorageFile
        ),
        None
    );

    let wrong_vtbl_file = ComProxyHeader {
        vtbl: test_vtbl_addr(ComInterfaceId::DStorageStatusArray),
        refs: 1,
        iface_id: ComInterfaceId::DStorageFile.as_u32(),
        handle: 0x5556_0003_0000_0001,
    };
    assert_eq!(
        resolve_com_proxy_handle(
            ptr_u64(&raw const wrong_vtbl_file),
            ComInterfaceId::DStorageFile
        ),
        None
    );

    let zero_refs_file = ComProxyHeader {
        vtbl: test_vtbl_addr(ComInterfaceId::DStorageFile),
        refs: 0,
        iface_id: ComInterfaceId::DStorageFile.as_u32(),
        handle: 0x5556_0003_0000_0001,
    };
    assert_eq!(
        resolve_com_proxy_handle(
            ptr_u64(&raw const zero_refs_file),
            ComInterfaceId::DStorageFile
        ),
        None
    );

    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let file_queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_FILE));
    let q_id = ComInterfaceId::DStorageQueue.as_u32();

    let src = b"WRONG_QUEUE_TYPE";
    let mut dst = [0u8; 16];
    let mem_req = make_memory_request(src, &mut dst, 1);
    assert_eq!(
        module
            .invoke_com(q_id, file_queue, 3, &[ptr_u64(&raw const mem_req)])
            .return_value,
        HRESULT_S_OK
    );

    let err_record = take_error_record(&module, file_queue);
    assert_eq!(err_record.failure_count, 1);
    assert_eq!(
        err_record.first_failure_hresult.cast_unsigned(),
        u32::try_from(HRESULT_E_INVALIDARG).unwrap_or(0)
    );
    assert_eq!(
        err_record.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );

    assert_eq!(
        module
            .invoke_com(q_id, file_queue, 4, &[ptr_u64(&raw const forged_file), 0])
            .return_value,
        HRESULT_S_OK
    );
    let status_err = take_error_record(&module, file_queue);
    assert_eq!(status_err.failure_count, 1);
    assert_eq!(
        status_err.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_STATUS
    );

    module.release_com(q_id, file_queue);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn zlib_trailing_bytes_inflight_cancel_queue2_and_unimplemented_slots() {
    let fixtures = build_codec_fixtures();
    let mut with_trailing = fixtures.zlib_bytes;
    with_trailing.push(0xAA);
    assert!(matches!(
        decompress(
            &with_trailing,
            fixtures.raw_payload.len(),
            DecompressionCodec::Zlib
        ),
        Err(XcrdError::DecompressionFailed {
            codec: DecompressionCodec::Zlib,
            detail: DecompressErrorKind::TrailingBytes,
        })
    ));

    let desc = DStorageQueueDesc {
        source_type: u64::from(DSTORAGE_SOURCE_MEMORY),
        capacity: 2,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    };
    let mut qstate = QueueState::new(desc, crate::queue_request::QueueAbiKind::Pc, false);
    let src = b"CANCEL_ME";
    let mut dst = [0u8; 9];
    let req = make_memory_request(src, &mut dst, 0xABCD_0001);
    let files = std::collections::HashMap::new();
    let page_store = std::sync::OnceLock::new();
    let telemetry = std::sync::Arc::new(std::sync::OnceLock::new());
    assert!(!crate::queue_request::stage_request(
        &mut qstate,
        ptr_u64(&raw const req),
        &files,
        &page_store,
    ));
    let (jobs, _, _) = qstate.drain_for_submit(|| 1, &telemetry);
    assert_eq!(jobs.len(), 1);
    assert!(!jobs[0].meta.cancelled.load(Ordering::Acquire));
    qstate.cancel_with_tag(0xFFFF_0000, 0xABCD_0000);
    assert!(jobs[0].meta.cancelled.load(Ordering::Acquire));

    let req2 = make_memory_request(src, &mut dst, 0x1111_0001);
    assert!(!crate::queue_request::stage_request(
        &mut qstate,
        ptr_u64(&raw const req2),
        &files,
        &page_store,
    ));
    assert!(crate::queue_request::stage_request(
        &mut qstate,
        ptr_u64(&raw const req2),
        &files,
        &page_store,
    ));
    let (jobs2, _, _) = qstate.drain_for_submit(|| 2, &telemetry);
    assert_eq!(jobs2.len(), 2);
    assert!(!jobs2[0].meta.cancelled.load(Ordering::Acquire));
    qstate.cancel_all();
    assert!(jobs2[0].meta.cancelled.load(Ordering::Acquire));
    assert!(jobs2[1].meta.cancelled.load(Ordering::Acquire));
}

#[test]
fn queue2_iid_and_unimplemented_queue_slots_fail_loud() {
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let fac_id = ComInterfaceId::DStorageFactory.as_u32();
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let q2_desc = DStorageQueueDesc {
        source_type: u64::from(DSTORAGE_SOURCE_MEMORY),
        capacity: DSTORAGE_MAX_QUEUE_CAPACITY,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    };
    let iid_q2 = IID_IDSTORAGE_QUEUE2;
    let mut out_q2 = 0u64;
    let create_q2 = module.invoke_com(
        fac_id,
        factory,
        3,
        &[
            ptr_u64(&raw const q2_desc),
            ptr_u64(&raw const iid_q2),
            mut_ptr_u64(&raw mut out_q2),
        ],
    );
    assert_eq!(create_q2.return_value, HRESULT_S_OK);
    let q2_handle = match create_q2.created_object {
        Some(obj) => obj.handle,
        None => panic!("IDStorageQueue2 creation returned no handle"),
    };
    let qi_q2 = module.invoke_com(
        q_id,
        q2_handle,
        0,
        &[ptr_u64(&raw const iid_q2), mut_ptr_u64(&raw mut out_q2)],
    );
    assert_eq!(qi_q2.return_value, HRESULT_S_OK);
    assert!(qi_q2.created_object.is_some());

    let sig = module.invoke_com(q_id, q2_handle, 5, &[0, 1]);
    assert_eq!(sig.status, ApiStatus::NotImplemented);
    assert_eq!(sig.return_value, HRESULT_E_NOTIMPL);
    assert_eq!(
        take_error_record(&module, q2_handle).first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_SIGNAL
    );

    let err_ev = module.invoke_com(q_id, q2_handle, 9, &[]);
    assert_eq!(err_ev.status, ApiStatus::NotImplemented);
    assert_eq!(err_ev.return_value, HRESULT_E_NOTIMPL);

    let set_ev = module.invoke_com(q_id, q2_handle, 12, &[0]);
    assert_eq!(set_ev.status, ApiStatus::NotImplemented);
    assert_eq!(set_ev.return_value, HRESULT_E_NOTIMPL);
    assert_eq!(
        take_error_record(&module, q2_handle).first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_EVENT
    );

    module.release_com(q_id, q2_handle);
    module.release_com(fac_id, factory);
}
