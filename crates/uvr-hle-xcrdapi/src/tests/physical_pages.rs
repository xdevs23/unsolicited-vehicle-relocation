// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::sync::Arc;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use uvr_actor::ConsistentCell;
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, PageMappingBatch, PhysicalPageStore, PhysicalPageStoreConsumer,
    RuntimeError,
};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY,
    DSTORAGE_X_BCPACK_SHIFT, DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT,
    DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT, DSTORAGE_X_SOURCE_TYPE_SHIFT, DSTORAGE_X_ZLIB_BIT,
    DStorageErrorRecord, DStorageRequestX, IID_IDSTORAGE_FILE_X,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};

use super::event_waiter::TestEventRouter;
use super::factory_x::{create_factory_x2, create_queue_x2, create_status_array_x};
use super::{TempDir, len_u32, make_proxy, mut_ptr_u64, ptr_u64, utf16_nul};

pub(super) const PAGE_64K: usize = 65_536;

pub(super) const fn zero_request_x(options: u64) -> DStorageRequestX {
    DStorageRequestX {
        options,
        destination: 0,
        destination_reserved: 0,
        destination_size: 0,
        destination_pad: 0,
        source_file_or_ptr: 0,
        source_offset: 0,
        source_size: 0,
        intermediate_size: 0,
        cancellation_tag: 0,
        name_ptr: 0,
    }
}

pub(super) struct MockPhysicalPageStore {
    pages: ConsistentCell<HashMap<u64, Vec<u8>>>,
}

impl MockPhysicalPageStore {
    pub(super) fn with_pfns(pfns: &[u64]) -> Arc<Self> {
        let mut map = HashMap::new();
        for &pfn in pfns {
            let prev = map.insert(pfn, vec![0u8; PAGE_64K]);
            assert!(prev.is_none());
        }
        Arc::new(Self {
            pages: ConsistentCell::new(map),
        })
    }

    pub(super) fn read_page(&self, pfn: u64) -> Vec<u8> {
        let snapshot = self.pages.read();
        match snapshot.get(&pfn) {
            Some(bytes) => bytes.clone(),
            None => panic!("missing mock pfn {pfn}"),
        }
    }
}

impl PhysicalPageStore for MockPhysicalPageStore {
    fn write_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        data: &[u8],
    ) -> Result<(), RuntimeError> {
        if data.is_empty() {
            return Ok(());
        }
        if pfns.is_empty() || first_page_offset >= PAGE_64K {
            return Err(RuntimeError::Api {
                module: "mock-xmem",
                status: ApiStatus::InvalidArgument,
            });
        }
        self.pages.modify(|current| {
            let mut next = current.clone();
            let mut cursor = 0usize;
            for (idx, &pfn) in pfns.iter().enumerate() {
                if cursor >= data.len() {
                    break;
                }
                let Some(page) = next.get_mut(&pfn) else {
                    return (
                        current.clone(),
                        Err(RuntimeError::Api {
                            module: "mock-xmem",
                            status: ApiStatus::InvalidArgument,
                        }),
                    );
                };
                let off = if idx == 0 { first_page_offset } else { 0 };
                let chunk = (PAGE_64K - off).min(data.len() - cursor);
                page[off..off + chunk].copy_from_slice(&data[cursor..cursor + chunk]);
                cursor += chunk;
            }
            if cursor != data.len() {
                return (
                    current.clone(),
                    Err(RuntimeError::Api {
                        module: "mock-xmem",
                        status: ApiStatus::InvalidArgument,
                    }),
                );
            }
            (next, Ok(()))
        })
    }

    fn read_pages(
        &self,
        pfns: &[u64],
        first_page_offset: usize,
        out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        if out.is_empty() {
            return Ok(());
        }
        if pfns.is_empty() || first_page_offset >= PAGE_64K {
            return Err(RuntimeError::Api {
                module: "mock-xmem",
                status: ApiStatus::InvalidArgument,
            });
        }
        let snapshot = self.pages.read();
        let mut cursor = 0usize;
        for (idx, &pfn) in pfns.iter().enumerate() {
            if cursor >= out.len() {
                break;
            }
            let Some(page) = snapshot.get(&pfn) else {
                return Err(RuntimeError::Api {
                    module: "mock-xmem",
                    status: ApiStatus::InvalidArgument,
                });
            };
            let off = if idx == 0 { first_page_offset } else { 0 };
            let chunk = (PAGE_64K - off).min(out.len() - cursor);
            out[cursor..cursor + chunk].copy_from_slice(&page[off..off + chunk]);
            cursor += chunk;
        }
        if cursor != out.len() {
            return Err(RuntimeError::Api {
                module: "mock-xmem",
                status: ApiStatus::InvalidArgument,
            });
        }
        Ok(())
    }

    fn read_virtual_range(&self, _va: u64, _out: &mut [u8]) -> Result<bool, RuntimeError> {
        Ok(false)
    }

    fn copy_page_mappings(
        &self,
        _pool_va: u64,
        _pool_page_count: u32,
        _batches: &[PageMappingBatch<'_>],
    ) -> Result<Vec<(u64, u64)>, RuntimeError> {
        Ok(Vec::new())
    }
}

fn open_file_x(module: &XcrdModule, factory: u64, win_path: &str) -> u64 {
    let mut out_slot = 0u64;
    let path_w = utf16_nul(win_path);
    let iid_file_x = IID_IDSTORAGE_FILE_X;
    let res = module.invoke_com(
        ComInterfaceId::DStorageFactoryX.as_u32(),
        factory,
        4,
        &[
            ptr_u64(path_w.as_ptr()),
            ptr_u64(&raw const iid_file_x),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    match res.created_object {
        Some(obj) => obj.handle,
        None => panic!("FactoryX OpenFile returned no COM object"),
    }
}

fn enqueue_and_wait(
    module: &XcrdModule,
    events: &TestEventRouter,
    queue_handle: u64,
    status_handle: u64,
    status_proxy: &uvr_bridge_abi::ComProxyHeader,
    slot: u64,
    req: &DStorageRequestX,
) {
    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let s_iface = ComInterfaceId::DStorageStatusArray.as_u32();
    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 3, &[ptr_u64(req)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 4, &[ptr_u64(status_proxy), slot])
            .return_value,
        HRESULT_S_OK
    );
    events.submit_and_wait(module, queue_handle);
    assert_eq!(
        module
            .invoke_com(s_iface, status_handle, 3, &[slot])
            .return_value,
        1
    );
    assert_eq!(
        module
            .invoke_com(s_iface, status_handle, 4, &[slot])
            .return_value,
        HRESULT_S_OK
    );
}

#[test]
fn console_x_rejects_unsupported_bcpack_mode_on_enqueue() {
    let module = XcrdModule::new();
    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let factory = create_factory_x2(&module);
    let queue_handle = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
    let payload = [0x11u8; 32];
    let mut dst = [0u8; 32];
    let bad_req = DStorageRequestX {
        destination: mut_ptr_u64(dst.as_mut_ptr()),
        destination_size: len_u32(dst.len()),
        source_file_or_ptr: ptr_u64(payload.as_ptr()),
        source_size: len_u32(payload.len()),
        ..zero_request_x(
            (2u64 << DSTORAGE_X_BCPACK_SHIFT)
                | (u64::from(DSTORAGE_SOURCE_MEMORY) << DSTORAGE_X_SOURCE_TYPE_SHIFT),
        )
    };
    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 3, &[ptr_u64(&raw const bad_req)])
            .return_value,
        HRESULT_S_OK
    );
    let mut rec = DStorageErrorRecord {
        failure_count: 0,
        pad0: 0,
        first_failure_hresult: 0,
        first_failure_command_type: 99,
    };
    assert_eq!(
        module
            .invoke_com(q_iface, queue_handle, 10, &[mut_ptr_u64(&raw mut rec)])
            .return_value,
        HRESULT_S_OK
    );
    let Ok(expected_hr) = u32::try_from(HRESULT_E_INVALIDARG) else {
        panic!("HRESULT_E_INVALIDARG exceeds u32");
    };
    assert_eq!(rec.failure_count, 1);
    assert_eq!(rec.first_failure_hresult.cast_unsigned(), expected_hr);
    assert_eq!(
        rec.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );
    module.release_com(q_iface, queue_handle);
    module.release_com(fac_x_id, factory);
}

pub(super) fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if let Err(err) = encoder.write_all(data) {
        panic!("zlib write failed: {err}");
    }
    match encoder.finish() {
        Ok(bytes) => bytes,
        Err(err) => panic!("zlib finish failed: {err}"),
    }
}

pub(super) fn assert_physical_pages_match(
    store: &MockPhysicalPageStore,
    pfns: &[u64],
    offset: usize,
    expected: &[u8],
) {
    let mut actual = Vec::new();
    for &pfn in pfns {
        actual.extend_from_slice(&store.read_page(pfn));
    }
    assert!(actual[..offset].iter().all(|&b| b == 0));
    assert_eq!(&actual[offset..offset + expected.len()], expected);
    assert!(actual[offset + expected.len()..].iter().all(|&b| b == 0));
}

#[test]
fn console_x_destination_is_physical_pages_uncompressed_and_zlib_multi_page() {
    let dest_pfns = [0x100u64, 0x200, 0x300];
    let zlib_pfns = [0x400u64, 0x500, 0x600];
    let store = MockPhysicalPageStore::with_pfns(&[0x100, 0x200, 0x300, 0x400, 0x500, 0x600]);

    let module = XcrdModule::new();
    let events = TestEventRouter::attach(&module);
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let s_iface = ComInterfaceId::DStorageStatusArray.as_u32();
    let factory = create_factory_x2(&module);
    let queue_handle = create_queue_x2(&module, factory, DSTORAGE_SOURCE_FILE);
    let status_handle = create_status_array_x(&module, factory, 2);

    let raw_offset = 10_000usize;
    let raw_payload: Vec<u8> = (0..(PAGE_64K + 30_000))
        .map(|i| u8::try_from((i * 17 + 3) & 0xFF).unwrap_or(0))
        .collect();
    let zlib_offset = 50_000usize;
    let zlib_payload: Vec<u8> = (0..(PAGE_64K + 25_000))
        .map(|i| u8::try_from((i / 7 + i % 13) & 0xFF).unwrap_or(0))
        .collect();
    let zlib_compressed = zlib_compress(&zlib_payload);

    let mut disk_bytes = raw_payload.clone();
    let zlib_file_offset = u64::try_from(disk_bytes.len()).unwrap_or(0);
    disk_bytes.extend_from_slice(&zlib_compressed);

    let dir = TempDir::new("console-x-phys");
    let file_path = dir.root.join("stream.bin");
    if let Err(err) = fs::write(&file_path, &disk_bytes) {
        panic!("write failed: {err}");
    }
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let file_handle = open_file_x(&module, factory, &win_path);
    let file_proxy = make_proxy(ComInterfaceId::DStorageFile, file_handle);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);

    let req_raw = DStorageRequestX {
        destination: ptr_u64(dest_pfns.as_ptr()),
        destination_reserved: u64::try_from(raw_offset).unwrap_or(0),
        destination_size: len_u32(raw_payload.len()),
        source_file_or_ptr: ptr_u64(&raw const file_proxy),
        source_size: len_u32(raw_payload.len()),
        ..zero_request_x(DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT)
    };
    enqueue_and_wait(
        &module,
        &events,
        queue_handle,
        status_handle,
        &status_proxy,
        0,
        &req_raw,
    );

    let req_zlib = DStorageRequestX {
        destination: ptr_u64(zlib_pfns.as_ptr()),
        destination_reserved: u64::try_from(zlib_offset).unwrap_or(0),
        destination_size: len_u32(zlib_payload.len()),
        source_file_or_ptr: ptr_u64(&raw const file_proxy),
        source_offset: zlib_file_offset,
        source_size: len_u32(zlib_compressed.len()),
        ..zero_request_x(DSTORAGE_X_ZLIB_BIT | DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT)
    };
    enqueue_and_wait(
        &module,
        &events,
        queue_handle,
        status_handle,
        &status_proxy,
        1,
        &req_zlib,
    );

    assert_physical_pages_match(&store, &dest_pfns, raw_offset, &raw_payload);
    assert_physical_pages_match(&store, &zlib_pfns, zlib_offset, &zlib_payload);

    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(s_iface, status_handle);
    module.release_com(q_iface, queue_handle);
    module.release_com(fac_x_id, factory);
}

#[test]
fn console_x_source_is_physical_pages_copies_and_decompresses_into_physical_dest() {
    let src_pfns = [0x10u64, 0x20];
    let dst_pfns = [0x30u64, 0x40, 0x50];
    let store = MockPhysicalPageStore::with_pfns(&[0x10, 0x20, 0x30, 0x40, 0x50]);

    let payload: Vec<u8> = (0..(PAGE_64K + 5_000))
        .map(|i| u8::try_from((i * 11 + 5) & 0xFF).unwrap_or(0))
        .collect();
    let compressed = zlib_compress(&payload);

    let src_offset = PAGE_64K - 128;
    let dst_offset = 4_096usize;
    assert!(
        store
            .write_pages(&src_pfns, src_offset, &compressed)
            .is_ok()
    );

    let module = XcrdModule::new();
    let events = TestEventRouter::attach(&module);
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let fac_x_id = ComInterfaceId::DStorageFactoryX.as_u32();
    let q_iface = ComInterfaceId::DStorageQueue.as_u32();
    let s_iface = ComInterfaceId::DStorageStatusArray.as_u32();
    let factory = create_factory_x2(&module);
    let queue_handle = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
    let status_handle = create_status_array_x(&module, factory, 1);
    let status_proxy = make_proxy(ComInterfaceId::DStorageStatusArray, status_handle);

    let req = DStorageRequestX {
        destination: ptr_u64(dst_pfns.as_ptr()),
        destination_reserved: u64::try_from(dst_offset).unwrap_or(0),
        destination_size: len_u32(payload.len()),
        source_file_or_ptr: ptr_u64(src_pfns.as_ptr()),
        source_offset: u64::try_from(src_offset).unwrap_or(0),
        source_size: len_u32(compressed.len()),
        ..zero_request_x(
            DSTORAGE_X_ZLIB_BIT
                | DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT
                | (u64::from(DSTORAGE_SOURCE_MEMORY) << DSTORAGE_X_SOURCE_TYPE_SHIFT)
                | DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT,
        )
    };
    enqueue_and_wait(
        &module,
        &events,
        queue_handle,
        status_handle,
        &status_proxy,
        0,
        &req,
    );
    assert_physical_pages_match(&store, &dst_pfns, dst_offset, &payload);

    module.release_com(s_iface, status_handle);
    module.release_com(q_iface, queue_handle);
    module.release_com(fac_x_id, factory);
}
