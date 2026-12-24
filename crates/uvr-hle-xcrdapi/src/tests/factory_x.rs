// SPDX-License-Identifier: MIT

use std::fs;
use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_SOURCE_FILE,
    DSTORAGE_SOURCE_MEMORY, DSTORAGE_X_SOURCE_TYPE_SHIFT, DSTORAGE_X_ZLIB_BIT, DStorageErrorRecord,
    DStorageQueueDesc, DStorageRequestX, Guid, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FACTORY_X2,
    IID_IDSTORAGE_FILE, IID_IDSTORAGE_FILE_X, IID_IDSTORAGE_QUEUE, IID_IDSTORAGE_QUEUE_X2,
    IID_IDSTORAGE_STATUS_ARRAY, IID_IDSTORAGE_STATUS_ARRAY_X, IID_IUNKNOWN,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK};

use super::event_waiter::InflightDoneWaiter;
use super::{TempDir, len_u32, make_proxy, mut_ptr_u64, ptr_u64, utf16_nul};

pub(super) fn create_factory_x2(module: &XcrdModule) -> u64 {
    let iid_x2 = IID_IDSTORAGE_FACTORY_X2;
    let mut out_slot = 0u64;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("DStorageGetFactory")),
        &[ptr_u64(&raw const iid_x2), mut_ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    match outcome.created_object {
        Some(obj) => {
            assert_eq!(obj.iface_id, ComInterfaceId::DStorageFactoryX.as_u32());
            assert_eq!(obj.out_arg_index, 1);
            obj.handle
        }
        None => panic!("DStorageGetFactory(IID_IDSTORAGE_FACTORY_X2) returned no COM object"),
    }
}

#[test]
fn dstorage_factory_x2_query_interface_and_guid_display() {
    assert_eq!(
        IID_IDSTORAGE_FACTORY_X2.to_string(),
        "{62959D11-D45F-4884-A0A3-F7862EA243AE}"
    );

    let module = XcrdModule::new();
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    assert!(module.handles_interface(fac_x_id));
    let factory = create_factory_x2(&module);

    for accepted_iid in [
        IID_IUNKNOWN,
        IID_IDSTORAGE_FACTORY,
        IID_IDSTORAGE_FACTORY_X2,
    ] {
        let mut qi_out = 0u64;
        let qi = module.invoke_com(
            fac_x_id,
            factory,
            0,
            &[
                ptr_u64(&raw const accepted_iid),
                mut_ptr_u64(&raw mut qi_out),
            ],
        );
        assert_eq!(qi.return_value, HRESULT_S_OK);
        let Some(obj) = qi.created_object else {
            panic!("QueryInterface returned no COM object for {accepted_iid}");
        };
        assert_eq!(obj.iface_id, fac_x_id);
        assert_eq!(obj.handle, factory);
    }

    let unknown_iid = Guid {
        data1: 0x1111_2222,
        data2: 0x3333,
        data3: 0x4444,
        data4: [0x55; 8],
    };
    let mut qi_bad_out = 0xBEEFu64;
    let qi_bad = module.invoke_com(
        fac_x_id,
        factory,
        0,
        &[
            ptr_u64(&raw const unknown_iid),
            mut_ptr_u64(&raw mut qi_bad_out),
        ],
    );
    assert_eq!(qi_bad.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(qi_bad_out, 0);

    module.release_com(fac_x_id, factory);
}

#[test]
fn dstorage_factory_x2_vtable_slots_create_objects_and_configure_factory() {
    let module = XcrdModule::new();
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let factory = create_factory_x2(&module);
    let mut out_slot = 0u64;

    let queue_desc = DStorageQueueDesc {
        source_type: u64::from(DSTORAGE_SOURCE_MEMORY),
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    };
    let iid_queue = IID_IDSTORAGE_QUEUE;
    let queue_res = module.invoke_com(
        fac_x_id,
        factory,
        3,
        &[
            ptr_u64(&raw const queue_desc),
            ptr_u64(&raw const iid_queue),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(queue_res.return_value, HRESULT_S_OK);
    let Some(queue_obj) = queue_res.created_object else {
        panic!("FactoryX CreateQueue returned no COM object");
    };
    assert_eq!(queue_obj.iface_id, ComInterfaceId::DStorageQueue.as_u32());

    let iid_status = IID_IDSTORAGE_STATUS_ARRAY;
    let status_res = module.invoke_com(
        fac_x_id,
        factory,
        5,
        &[
            4,
            0,
            ptr_u64(&raw const iid_status),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(status_res.return_value, HRESULT_S_OK);
    let Some(status_obj) = status_res.created_object else {
        panic!("FactoryX CreateStatusArray returned no COM object");
    };
    assert_eq!(
        status_obj.iface_id,
        ComInterfaceId::DStorageStatusArray.as_u32()
    );

    let dir = TempDir::new("factory-x");
    let file_path = dir.root.join("asset.bin");
    if let Err(err) = fs::write(&file_path, b"FACTORY_X2_OK") {
        panic!("write failed: {err}");
    }
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let path_w = utf16_nul(&win_path);
    let iid_file = IID_IDSTORAGE_FILE;
    let file_res = module.invoke_com(
        fac_x_id,
        factory,
        4,
        &[
            ptr_u64(path_w.as_ptr()),
            ptr_u64(&raw const iid_file),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(file_res.return_value, HRESULT_S_OK);
    let Some(file_obj) = file_res.created_object else {
        panic!("FactoryX OpenFile returned no COM object");
    };
    assert_eq!(file_obj.iface_id, ComInterfaceId::DStorageFile.as_u32());

    assert_eq!(
        module
            .invoke_com(fac_x_id, factory, 6, &[0xFF])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(fac_x_id, factory, 7, &[0x1]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(fac_x_id, factory, 8, &[0x0200_0000])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(fac_x_id, factory, 9, &[0x3]).return_value,
        HRESULT_S_OK
    );

    module.release_com(file_obj.iface_id, file_obj.handle);
    module.release_com(status_obj.iface_id, status_obj.handle);
    module.release_com(queue_obj.iface_id, queue_obj.handle);
    module.release_com(fac_x_id, factory);
}

pub(super) fn create_queue_x2(module: &XcrdModule, factory: u64, source_type: u8) -> u64 {
    let mut out_slot = 0u64;
    let queue_desc = DStorageQueueDesc {
        source_type: u64::from(source_type),
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 1,
    };
    let iid_queue_x2 = IID_IDSTORAGE_QUEUE_X2;
    let res = module.invoke_com(
        ComInterfaceId::DStorageFactoryX.as_u32(),
        factory,
        10,
        &[
            ptr_u64(&raw const queue_desc),
            ptr_u64(&raw const iid_queue_x2),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(obj) = res.created_object else {
        panic!("FactoryX CreateQueue1 returned no COM object");
    };
    obj.handle
}

pub(super) fn create_status_array_x(module: &XcrdModule, factory: u64, capacity: u64) -> u64 {
    let mut out_slot = 0u64;
    let iid_status_x = IID_IDSTORAGE_STATUS_ARRAY_X;
    let res = module.invoke_com(
        ComInterfaceId::DStorageFactoryX.as_u32(),
        factory,
        5,
        &[
            capacity,
            0,
            ptr_u64(&raw const iid_status_x),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(obj) = res.created_object else {
        panic!("FactoryX CreateStatusArray returned no COM object");
    };
    obj.handle
}

#[test]
fn console_x_queue1_decodes_swapped_request_layout() {
    let module = XcrdModule::new();
    let waiter = InflightDoneWaiter::attach(&module);
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let factory = create_factory_x2(&module);
    let mut out_slot = 0u64;
    let queue_handle = create_queue_x2(&module, factory, DSTORAGE_SOURCE_FILE);
    let status_handle = create_status_array_x(&module, factory, 1);

    let payload = b"CONSOLE_X_ZLIB_STREAM_OK_0123456789";
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if let Err(err) = encoder.write_all(payload) {
        panic!("zlib write failed: {err}");
    }
    let compressed = match encoder.finish() {
        Ok(bytes) => bytes,
        Err(err) => panic!("zlib finish failed: {err}"),
    };
    let mut disk_bytes = vec![0xCCu8; 64];
    disk_bytes.extend_from_slice(&compressed);

    let dir = TempDir::new("console-x-req");
    let file_path = dir.root.join("pack.bin");
    if let Err(err) = fs::write(&file_path, &disk_bytes) {
        panic!("write failed: {err}");
    }
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let path_w = utf16_nul(&win_path);
    let iid_file_x = IID_IDSTORAGE_FILE_X;
    let file_res = module.invoke_com(
        fac_x_id,
        factory,
        4,
        &[
            ptr_u64(path_w.as_ptr()),
            ptr_u64(&raw const iid_file_x),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(file_res.return_value, HRESULT_S_OK);
    let Some(file_obj) = file_res.created_object else {
        panic!("FactoryX OpenFile returned no COM object");
    };

    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_obj.handle);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);

    let mut dest = vec![0u8; payload.len()];
    let req = DStorageRequestX {
        options: DSTORAGE_X_ZLIB_BIT,
        destination: mut_ptr_u64(dest.as_mut_ptr()),
        destination_reserved: 0,
        destination_size: len_u32(dest.len()),
        destination_pad: 0,
        source_file_or_ptr: ptr_u64(&raw const file_proxy),
        source_offset: 64,
        source_size: len_u32(compressed.len()),
        intermediate_size: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    };

    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let s_iface = ComInterfaceId::DStorageStatusArray.as_u32();
    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 3, &[ptr_u64(&raw const req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                q_iface,
                queue_handle,
                4,
                &[ptr_u64(&raw const status_proxy), 0],
            )
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 6, &[])
            .return_value,
        HRESULT_S_OK
    );
    let qinfo = waiter.wait_one_and_sync(&module, queue_handle);
    assert_eq!(qinfo.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY);
    assert_eq!(
        module
            .invoke_com(s_iface, status_handle, 3, &[0])
            .return_value,
        1
    );
    assert_eq!(
        module
            .invoke_com(s_iface, status_handle, 4, &[0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(dest.as_slice(), payload);

    module.release_com(file_obj.iface_id, file_obj.handle);
    module.release_com(s_iface, status_handle);
    module.release_com(q_iface, queue_handle);
    module.release_com(fac_x_id, factory);
}

fn read_queue_error_record(module: &XcrdModule, queue: u64) -> DStorageErrorRecord {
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
fn console_x_rejects_zero_or_undersized_destination_without_writing() {
    let module = XcrdModule::new();
    let waiter = InflightDoneWaiter::attach(&module);
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let s_iface = ComInterfaceId::DStorageStatusArray.as_u32();
    let factory = create_factory_x2(&module);
    let queue_handle = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
    let status_handle = create_status_array_x(&module, factory, 2);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);

    let payload = *b"CONSOLE_X_BOUND!";
    let mut dest = [0xAAu8; 16];
    let mem_uncompressed_options =
        u64::from(DSTORAGE_SOURCE_MEMORY) << DSTORAGE_X_SOURCE_TYPE_SHIFT;
    let Ok(expected_hr) = u32::try_from(HRESULT_E_INVALIDARG) else {
        panic!("HRESULT_E_INVALIDARG exceeds u32");
    };

    for (destination_size, source_size) in [
        (0u32, len_u32(payload.len())),
        (8, len_u32(payload.len())),
        (0, 0),
    ] {
        let bad_req = DStorageRequestX {
            options: mem_uncompressed_options,
            destination: mut_ptr_u64(dest.as_mut_ptr()),
            destination_reserved: 0,
            destination_size,
            destination_pad: 0,
            source_file_or_ptr: ptr_u64(payload.as_ptr()),
            source_offset: 0,
            source_size,
            intermediate_size: 0,
            cancellation_tag: 0,
            name_ptr: 0,
        };
        assert_eq!(
            module
                .invoke_com(q_iface, queue_handle, 3, &[ptr_u64(&raw const bad_req)])
                .return_value,
            HRESULT_S_OK
        );
        let rec = read_queue_error_record(&module, queue_handle);
        assert_eq!(rec.failure_count, 1);
        assert_eq!(rec.first_failure_hresult.cast_unsigned(), expected_hr);
        assert_eq!(
            rec.first_failure_command_type,
            DSTORAGE_COMMAND_TYPE_REQUEST
        );
        assert_eq!(dest, [0xAAu8; 16]);
    }

    let ret = |iface, handle, slot, args: &[u64]| {
        module.invoke_com(iface, handle, slot, args).return_value
    };
    let status_ptr = ptr_u64(&raw const status_proxy);

    assert_eq!(
        ret(q_iface, queue_handle, 4, &[status_ptr, 0]),
        HRESULT_S_OK
    );
    assert_eq!(ret(q_iface, queue_handle, 6, &[]), HRESULT_S_OK);
    assert_eq!(ret(s_iface, status_handle, 3, &[0]), 1);
    assert_eq!(ret(s_iface, status_handle, 4, &[0]), HRESULT_E_INVALIDARG);

    let valid_req = DStorageRequestX {
        options: mem_uncompressed_options,
        destination: mut_ptr_u64(dest.as_mut_ptr()),
        destination_reserved: 0,
        destination_size: len_u32(dest.len()),
        destination_pad: 0,
        source_file_or_ptr: ptr_u64(payload.as_ptr()),
        source_offset: 0,
        source_size: len_u32(payload.len()),
        intermediate_size: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    };
    assert_eq!(
        ret(q_iface, queue_handle, 3, &[ptr_u64(&raw const valid_req)]),
        HRESULT_S_OK
    );
    assert_eq!(
        ret(q_iface, queue_handle, 4, &[status_ptr, 1]),
        HRESULT_S_OK
    );
    assert_eq!(ret(q_iface, queue_handle, 6, &[]), HRESULT_S_OK);
    let qinfo = waiter.wait_one_and_sync(&module, queue_handle);
    assert_eq!(qinfo.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY);
    assert_eq!(ret(s_iface, status_handle, 3, &[1]), 1);
    assert_eq!(ret(s_iface, status_handle, 4, &[1]), HRESULT_S_OK);
    assert_eq!(dest, payload);

    module.release_com(s_iface, status_handle);
    module.release_com(q_iface, queue_handle);
    module.release_com(fac_x_id, factory);
}
