// SPDX-License-Identifier: MIT

use std::fs;
use std::sync::Arc;
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{ComDispatcher, DecompressionCodec};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMPRESSION_FORMAT_BLOCK_COMPRESSED, DSTORAGE_COMPRESSION_FORMAT_NONE,
    DSTORAGE_COMPRESSION_FORMAT_ZLIB, DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY,
    DStorageErrorRecord, DStorageRequest,
};
use crate::error::{DecompressErrorKind, HRESULT_E_ABORT, HRESULT_S_OK, XcrdError};

use super::block_codec::{CodecFixtures, build_codec_fixtures};
use super::event_waiter::{RecordedSignal, TestEventRouter, make_recording_module};
use super::{
    TempDir, create_factory, create_queue, create_status_array, decompress, len_u32,
    make_file_request, make_proxy, mut_ptr_u64, open_file, ptr_u64,
};

fn enqueue_batch_with_status(
    module: &XcrdModule,
    queue: u64,
    status_proxy: &ComProxyHeader,
    reqs: &[DStorageRequest],
) {
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    for (idx, req) in reqs.iter().enumerate() {
        assert_eq!(
            module
                .invoke_com(q_id, queue, 3, &[ptr_u64(req)])
                .return_value,
            HRESULT_S_OK
        );
        assert_eq!(
            module
                .invoke_com(
                    q_id,
                    queue,
                    4,
                    &[ptr_u64(status_proxy), u64::try_from(idx).unwrap_or(0)],
                )
                .return_value,
            HRESULT_S_OK
        );
    }
}

fn submit_and_wait_status(
    module: &XcrdModule,
    events: &TestEventRouter,
    queue: u64,
    status: u64,
    slots: u64,
) {
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();
    events.submit_and_wait(module, queue, false);
    for idx in 0..slots {
        assert_eq!(module.invoke_com(st_id, status, 3, &[idx]).return_value, 1);
    }
    assert_eq!(
        module.invoke_com(q_id, queue, 8, &[]).return_value,
        HRESULT_S_OK
    );
}

#[test]
fn io_uring_reads_raw_zlib_and_block_compressed_archives() {
    let dir = TempDir::new("uring-codecs");
    let CodecFixtures {
        raw_payload,
        zlib_bytes,
        tex_blocks,
        bc_interleaved,
        bc_planar,
    } = build_codec_fixtures();

    let archive_path = dir.root.join("archive.pack");
    let mut archive = vec![0xCCu8; 64];
    let off_raw = 64u64;
    archive.extend_from_slice(&raw_payload);
    let off_zlib = u64::try_from(archive.len()).unwrap_or(0);
    archive.extend_from_slice(&zlib_bytes);
    let off_bc_int = u64::try_from(archive.len()).unwrap_or(0);
    archive.extend_from_slice(&bc_interleaved);
    let off_bc_pln = u64::try_from(archive.len()).unwrap_or(0);
    archive.extend_from_slice(&bc_planar);
    if let Err(err) = fs::write(&archive_path, &archive) {
        panic!("archive write failed: {err}");
    }

    let module = XcrdModule::new();
    let events = TestEventRouter::attach(&module);
    let factory = create_factory(&module);
    let win_path = format!(
        "Z:{}",
        archive_path.display().to_string().replace('/', "\\")
    );
    let file_handle = open_file(&module, factory, &win_path);
    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_handle);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_FILE));
    let status = create_status_array(&module, factory, 4);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status);

    let mut dst_raw = vec![0u8; raw_payload.len()];
    let mut dst_zlib = vec![0u8; raw_payload.len()];
    let mut dst_bc_int = vec![0u8; tex_blocks.len()];
    let mut dst_bc_pln = vec![0u8; tex_blocks.len()];

    let reqs = [
        make_file_request(
            &file_proxy,
            off_raw,
            len_u32(raw_payload.len()),
            &mut dst_raw,
            len_u32(raw_payload.len()),
            DSTORAGE_COMPRESSION_FORMAT_NONE,
            1,
        ),
        make_file_request(
            &file_proxy,
            off_zlib,
            len_u32(zlib_bytes.len()),
            &mut dst_zlib,
            len_u32(raw_payload.len()),
            DSTORAGE_COMPRESSION_FORMAT_ZLIB,
            2,
        ),
        make_file_request(
            &file_proxy,
            off_bc_int,
            len_u32(bc_interleaved.len()),
            &mut dst_bc_int,
            len_u32(tex_blocks.len()),
            DSTORAGE_COMPRESSION_FORMAT_BLOCK_COMPRESSED,
            3,
        ),
        make_file_request(
            &file_proxy,
            off_bc_pln,
            len_u32(bc_planar.len()),
            &mut dst_bc_pln,
            len_u32(tex_blocks.len()),
            DSTORAGE_COMPRESSION_FORMAT_BLOCK_COMPRESSED,
            4,
        ),
    ];

    enqueue_batch_with_status(&module, queue, &status_proxy, &reqs);
    submit_and_wait_status(&module, &events, queue, status, 4);

    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();
    for idx in 0..4u64 {
        assert_eq!(module.invoke_com(st_id, status, 3, &[idx]).return_value, 1);
        assert_eq!(
            module.invoke_com(st_id, status, 4, &[idx]).return_value,
            HRESULT_S_OK
        );
    }

    assert_eq!(dst_raw, raw_payload);
    assert_eq!(dst_zlib, raw_payload);
    assert_eq!(dst_bc_int, tex_blocks);
    assert_eq!(dst_bc_pln, tex_blocks);

    module.release_com(ComInterfaceId::DStorageQueue.as_u32(), queue);
    module.release_com(st_id, status);
    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn cancellation_by_tag_and_corrupt_stream_errors() {
    let dir = TempDir::new("cancel-errors");
    let file_path = dir.root.join("data.bin");
    let payload = b"0123456789ABCDEF";
    if let Err(err) = fs::write(&file_path, payload) {
        panic!("write failed: {err}");
    }

    let module = XcrdModule::new();
    let events = TestEventRouter::attach(&module);
    let factory = create_factory(&module);
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let file_handle = open_file(&module, factory, &win_path);
    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_handle);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_FILE));
    let status = create_status_array(&module, factory, 3);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status);

    let mut cancelled_dst = [0xEEu8; 16];
    let mut kept_dst = [0u8; 16];
    let mut corrupt_dst = [0u8; 16];
    let reqs = [
        make_file_request(
            &file_proxy,
            0,
            16,
            &mut cancelled_dst,
            16,
            DSTORAGE_COMPRESSION_FORMAT_NONE,
            0xAA00_0001,
        ),
        make_file_request(
            &file_proxy,
            0,
            16,
            &mut kept_dst,
            16,
            DSTORAGE_COMPRESSION_FORMAT_NONE,
            0xBB00_0001,
        ),
        make_file_request(
            &file_proxy,
            0,
            16,
            &mut corrupt_dst,
            16,
            DSTORAGE_COMPRESSION_FORMAT_ZLIB,
            0xCC00_0001,
        ),
    ];

    enqueue_batch_with_status(&module, queue, &status_proxy, &reqs);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    assert_eq!(
        module
            .invoke_com(q_id, queue, 7, &[0xFF00_0000, 0xAA00_0000])
            .return_value,
        HRESULT_S_OK
    );
    submit_and_wait_status(&module, &events, queue, status, 3);

    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();
    assert_eq!(cancelled_dst, [0xEEu8; 16]);
    assert_eq!(&kept_dst, payload);
    assert_eq!(
        module.invoke_com(st_id, status, 4, &[0]).return_value,
        HRESULT_E_ABORT
    );
    assert_eq!(
        module.invoke_com(st_id, status, 4, &[1]).return_value,
        HRESULT_S_OK
    );
    assert_ne!(
        module.invoke_com(st_id, status, 4, &[2]).return_value,
        HRESULT_S_OK
    );

    let mut err_record = DStorageErrorRecord {
        failure_count: 0,
        pad0: 0,
        first_failure_hresult: 0,
        first_failure_command_type: 0,
    };
    assert_eq!(
        module
            .invoke_com(q_id, queue, 10, &[mut_ptr_u64(&raw mut err_record)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(err_record.failure_count, 1);

    assert!(matches!(
        decompress(b"NOPE", 16, DecompressionCodec::BlockCompressed),
        Err(XcrdError::DecompressionFailed {
            detail: DecompressErrorKind::TruncatedHeader,
            ..
        })
    ));

    module.release_com(q_id, queue);
    module.release_com(st_id, status);
    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

fn run_backpressure_worker(
    module: &XcrdModule,
    events: &TestEventRouter,
    factory: u64,
    file_handle: u64,
    worker_idx: usize,
    per_worker: usize,
    chunk_size: usize,
) {
    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_handle);
    let queue = create_queue(module, factory, u64::from(DSTORAGE_SOURCE_FILE));
    let status = create_status_array(module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let mut buffers: Vec<Vec<u8>> = (0..per_worker).map(|_| vec![0u8; chunk_size]).collect();
    for (local_i, buf) in buffers.iter_mut().enumerate() {
        let global_i = worker_idx * per_worker + local_i;
        let offset = u64::try_from(global_i * chunk_size).unwrap_or(0);
        let req = make_file_request(
            &file_proxy,
            offset,
            len_u32(chunk_size),
            buf,
            len_u32(chunk_size),
            DSTORAGE_COMPRESSION_FORMAT_NONE,
            offset,
        );
        assert_eq!(
            module
                .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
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
    submit_and_wait_status(module, events, queue, status, 1);

    assert_eq!(module.invoke_com(st_id, status, 3, &[0]).return_value, 1);
    assert_eq!(
        module.invoke_com(st_id, status, 4, &[0]).return_value,
        HRESULT_S_OK
    );
    for (local_i, buf) in buffers.iter().enumerate() {
        let expected = u8::try_from((worker_idx * per_worker + local_i) & 0xFF).unwrap_or(0);
        assert!(buf.iter().all(|&b| b == expected));
    }
    module.release_com(q_id, queue);
    module.release_com(st_id, status);
}

#[test]
fn concurrent_multi_request_backpressure() {
    let dir = TempDir::new("backpressure");
    let file_path = dir.root.join("big.bin");
    let chunk_size = 64usize;
    let total_chunks = 256usize;
    let mut content = Vec::with_capacity(chunk_size * total_chunks);
    for idx in 0..total_chunks {
        content.resize(
            content.len() + chunk_size,
            u8::try_from(idx & 0xFF).unwrap_or(0),
        );
    }
    if let Err(err) = fs::write(&file_path, &content) {
        panic!("write failed: {err}");
    }

    let module = XcrdModule::new();
    let events = TestEventRouter::attach(&module);
    let factory = create_factory(&module);
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let file_handle = open_file(&module, factory, &win_path);

    let mut threads = Vec::new();
    for worker_idx in 0..4usize {
        let mod_clone = module.clone();
        let events_clone = Arc::clone(&events);
        threads.push(thread::spawn(move || {
            run_backpressure_worker(
                &mod_clone,
                &events_clone,
                factory,
                file_handle,
                worker_idx,
                total_chunks / 4,
                chunk_size,
            );
        }));
    }
    for handle in threads {
        assert!(handle.join().is_ok(), "worker thread panicked");
    }

    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn close_queue_signals_staged_fence_event_and_status_barriers() {
    let (module, log, rx) = make_recording_module(None, None);
    let factory = create_factory(&module);
    let queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));
    let status_handle = create_status_array(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, 0xD3D1_2000_0000_00AA);
    let q_id = ComInterfaceId::DStorageQueue.as_u32();
    let st_id = ComInterfaceId::DStorageStatusArray.as_u32();

    let src = b"UNSUBMITTED_DATA";
    let mut dst = [0x55u8; 16];
    let req = DStorageRequest {
        options: u64::from(DSTORAGE_COMPRESSION_FORMAT_NONE)
            | (u64::from(DSTORAGE_SOURCE_MEMORY) << 8),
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
    };
    assert_eq!(
        module
            .invoke_com(q_id, queue, 3, &[ptr_u64(&raw const req)])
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
            .invoke_com(q_id, queue, 12, &[0xABCD_1234])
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
        module.invoke_com(q_id, queue, 8, &[]).return_value,
        HRESULT_S_OK
    );
    loop {
        match rx.recv() {
            Ok(RecordedSignal::Event(0xABCD_1234)) => break,
            Ok(_) => {}
            Err(err) => panic!("recording channel closed before close event: {err}"),
        }
    }
    assert_eq!(dst, [0x55u8; 16]);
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
        HRESULT_E_ABORT
    );
    assert_eq!(
        log.take(),
        vec![
            RecordedSignal::Fence {
                handle: 0xD3D1_2000_0000_00AA,
                value: 99,
            },
            RecordedSignal::Event(0xABCD_1234),
        ]
    );
    module.release_com(q_id, queue);
    module.release_com(st_id, status_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}
