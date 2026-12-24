// SPDX-License-Identifier: MIT

mod block_codec;
mod console_x_options;
mod event_waiter;
mod factory_x;
mod physical_pages;
mod queue_priority;
mod semantics;
mod signal_event;
mod staged_submit;
mod staging_failure;
mod staging_failure_lifecycle;
mod streaming;

use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::OnceInit;
use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader, ComVtblEntry, register_com_vtables};
use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    ApiModule, ApiModuleSlot, ApiStatus, ComDispatcher, ComDispatcherSlot, DecompressionCodec,
    PhysicalPageStoreConsumerSlot, SymbolKey,
};

use crate::abi::{
    ByHandleFileInformation, DSTORAGE_COMPRESSION_FORMAT_ZLIB,
    DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK, DSTORAGE_COMPRESSION_SUPPORT_NONE,
    DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_SOURCE_FILE, DSTORAGE_SOURCE_MEMORY, DStorageQueueDesc,
    DStorageQueueInfo, DStorageRequest, Guid, IID_IDSTORAGE_FACTORY, IID_IDSTORAGE_FILE,
    IID_IDSTORAGE_QUEUE, IID_IDSTORAGE_STATUS_ARRAY, IID_IUNKNOWN, translate_win32_path,
};
use crate::error::{HRESULT_E_NOINTERFACE, HRESULT_S_OK, XcrdError};
use crate::{XCRDAPI_DLL_NAME, XcrdModule, register};

pub(super) fn decompress(
    input: &[u8],
    expected_uncompressed_len: usize,
    codec: DecompressionCodec,
) -> Result<Vec<u8>, XcrdError> {
    crate::decompress::decompress(input, expected_uncompressed_len, codec)
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDir {
    pub(super) root: PathBuf,
}

impl TempDir {
    pub(super) fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "uvr-xcrdapi-test-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&root) {
            panic!("failed to create temp dir {}: {err}", root.display());
        }
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.root.exists()
            && let Err(err) = fs::remove_dir_all(&self.root)
        {
            eprintln!("failed to remove temp dir {}: {err}", self.root.display());
        }
    }
}

pub(super) fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer exceeds u64: {err}"),
    }
}

pub(super) fn mut_ptr_u64<T>(ptr: *mut T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer exceeds u64: {err}"),
    }
}

pub(super) fn len_u32(len: usize) -> u32 {
    match u32::try_from(len) {
        Ok(val) => val,
        Err(err) => panic!("length exceeds u32: {err}"),
    }
}

pub(super) fn utf16_nul(text: &str) -> Vec<u16> {
    let mut out: Vec<u16> = text.encode_utf16().collect();
    out.push(0);
    out
}

static TEST_VTBL_STORAGE: [[u64; 1]; 6] = [[1], [2], [3], [4], [5], [6]];

pub(super) fn test_vtbl_addr(iface: ComInterfaceId) -> u64 {
    const TEST_IFACES: [ComInterfaceId; 6] = [
        ComInterfaceId::DStorageFactory,
        ComInterfaceId::DStorageFactoryX,
        ComInterfaceId::DStorageQueue,
        ComInterfaceId::DStorageFile,
        ComInterfaceId::DStorageStatusArray,
        ComInterfaceId::D3D12Fence,
    ];
    let Some(idx) = TEST_IFACES.iter().position(|&candidate| candidate == iface) else {
        panic!("unexpected COM interface in test: {iface:?}");
    };
    ptr_u64(TEST_VTBL_STORAGE[idx].as_ptr())
}

static TEST_VTABLES_INIT: OnceInit<()> = OnceInit::new();

pub(super) fn ensure_test_vtables_registered() {
    let () = *TEST_VTABLES_INIT.get_or_init(|| {
        let entries = [
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFactory.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::DStorageFactory),
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFactoryX.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::DStorageFactoryX),
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageQueue.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::DStorageQueue),
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageFile.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::DStorageFile),
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::DStorageStatusArray.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::DStorageStatusArray),
            },
            ComVtblEntry {
                iface_id: ComInterfaceId::D3D12Fence.as_u32(),
                reserved: 0,
                vtbl: test_vtbl_addr(ComInterfaceId::D3D12Fence),
            },
        ];
        assert!(register_com_vtables(&entries));
    });
}

pub(super) fn make_proxy(iface: ComInterfaceId, handle: u64) -> ComProxyHeader {
    ensure_test_vtables_registered();
    ComProxyHeader {
        vtbl: test_vtbl_addr(iface),
        refs: 1,
        iface_id: iface.as_u32(),
        handle,
    }
}

pub(super) fn create_factory(module: &XcrdModule) -> u64 {
    let iid = IID_IDSTORAGE_FACTORY;
    let mut out_slot: u64 = 0;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("DStorageGetFactory")),
        &[ptr_u64(&raw const iid), mut_ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    match outcome.created_object {
        Some(obj) => {
            assert_eq!(obj.iface_id, ComInterfaceId::DStorageFactory.as_u32());
            assert_eq!(obj.out_arg_index, 1);
            obj.handle
        }
        None => panic!("DStorageGetFactory did not return a COM object"),
    }
}

pub(super) fn create_queue(module: &XcrdModule, factory: u64, source_type: u64) -> u64 {
    let desc = DStorageQueueDesc {
        source_type,
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: 0,
        pad0: 0,
        pad1: 0,
        name_ptr: 0,
        device_ptr: 0,
    };
    let iid = IID_IDSTORAGE_QUEUE;
    let mut out_slot: u64 = 0;
    let outcome = module.invoke_com(
        ComInterfaceId::DStorageFactory.as_u32(),
        factory,
        3,
        &[
            ptr_u64(&raw const desc),
            ptr_u64(&raw const iid),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    match outcome.created_object {
        Some(obj) => obj.handle,
        None => panic!("CreateQueue did not return a COM object"),
    }
}

pub(super) fn open_file(module: &XcrdModule, factory: u64, win32_path: &str) -> u64 {
    let path_w = utf16_nul(win32_path);
    let iid = IID_IDSTORAGE_FILE;
    let mut out_slot: u64 = 0;
    let outcome = module.invoke_com(
        ComInterfaceId::DStorageFactory.as_u32(),
        factory,
        4,
        &[
            ptr_u64(path_w.as_ptr()),
            ptr_u64(&raw const iid),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    match outcome.created_object {
        Some(obj) => obj.handle,
        None => panic!("OpenFile did not return a COM object"),
    }
}

pub(super) fn create_status_array(module: &XcrdModule, factory: u64, capacity: u64) -> u64 {
    let iid = IID_IDSTORAGE_STATUS_ARRAY;
    let mut out_slot: u64 = 0;
    let outcome = module.invoke_com(
        ComInterfaceId::DStorageFactory.as_u32(),
        factory,
        5,
        &[
            capacity,
            0,
            ptr_u64(&raw const iid),
            mut_ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    match outcome.created_object {
        Some(obj) => obj.handle,
        None => panic!("CreateStatusArray did not return a COM object"),
    }
}

pub(super) fn make_file_request(
    file_proxy: &ComProxyHeader,
    offset: u64,
    src_size: u32,
    dst: &mut [u8],
    uncompressed_size: u32,
    compression_format: u8,
    cancellation_tag: u64,
) -> DStorageRequest {
    let options = u64::from(compression_format) | (u64::from(DSTORAGE_SOURCE_FILE) << 8);
    DStorageRequest {
        options,
        source_file_or_ptr: ptr_u64(file_proxy),
        source_offset_or_size: offset,
        source_size: src_size,
        source_pad: 0,
        dest_buffer: mut_ptr_u64(dst.as_mut_ptr()),
        dest_size: len_u32(dst.len()),
        dest_reserved: [0; 7],
        uncompressed_size,
        uncompressed_pad: 0,
        cancellation_tag,
        name_ptr: 0,
    }
}

#[test]
fn translates_win32_paths_and_reads_file_information() {
    let z_path = translate_win32_path("Z:\\tmp\\archive\\chunk.bin");
    assert_eq!(z_path.ok(), Some(PathBuf::from("/tmp/archive/chunk.bin")));

    let ext_path = translate_win32_path(r"\\?\z:\var\data\tex.pak");
    assert_eq!(ext_path.ok(), Some(PathBuf::from("/var/data/tex.pak")));

    let rel_path = translate_win32_path(r"assets\level0\mesh.dat");
    assert_eq!(rel_path.ok(), Some(PathBuf::from("assets/level0/mesh.dat")));

    assert!(translate_win32_path("").is_err());

    let dir = TempDir::new("fileinfo");
    let file_path = dir.root.join("sample.bin");
    let payload = vec![0xA5u8; 4097];
    if let Err(err) = fs::write(&file_path, &payload) {
        panic!("write failed: {err}");
    }

    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let win_path = format!("Z:{}", file_path.display().to_string().replace('/', "\\"));
    let file_handle = open_file(&module, factory, &win_path);

    let mut info = ByHandleFileInformation {
        file_attributes: 0,
        creation_time_low: 0,
        creation_time_high: 0,
        last_access_time_low: 0,
        last_access_time_high: 0,
        last_write_time_low: 0,
        last_write_time_high: 0,
        volume_serial_number: 0,
        file_size_high: 0,
        file_size_low: 0,
        number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    let info_res = module.invoke_com(
        ComInterfaceId::DStorageFile.as_u32(),
        file_handle,
        4,
        &[mut_ptr_u64(&raw mut info)],
    );
    assert_eq!(info_res.return_value, HRESULT_S_OK);
    assert_eq!(info.file_size_high, 0);
    assert_eq!(info.file_size_low, 4097);
    assert_eq!(size_of::<ByHandleFileInformation>(), 52);

    module.release_com(ComInterfaceId::DStorageFile.as_u32(), file_handle);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);
}

#[test]
fn com_surface_metadata_query_interface_and_registration() {
    let module = XcrdModule::new();
    let factory = create_factory(&module);
    let mem_queue = create_queue(&module, factory, u64::from(DSTORAGE_SOURCE_MEMORY));

    let mut qinfo = DStorageQueueInfo {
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
                mem_queue,
                11,
                &[mut_ptr_u64(&raw mut qinfo)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(qinfo.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY);
    assert_eq!(
        module
            .invoke_com(
                ComInterfaceId::DStorageQueue.as_u32(),
                mem_queue,
                13,
                &[u64::from(DSTORAGE_COMPRESSION_FORMAT_ZLIB)]
            )
            .return_value,
        u64::from(DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK)
    );
    assert_eq!(
        module
            .invoke_com(ComInterfaceId::DStorageQueue.as_u32(), mem_queue, 13, &[99])
            .return_value,
        u64::from(DSTORAGE_COMPRESSION_SUPPORT_NONE)
    );

    let unknown_iid = Guid {
        data1: 1,
        data2: 2,
        data3: 3,
        data4: [4; 8],
    };
    let mut qi_out = 0xDEADu64;
    let qi_bad = module.invoke_com(
        ComInterfaceId::DStorageFactory.as_u32(),
        factory,
        0,
        &[
            ptr_u64(&raw const unknown_iid),
            mut_ptr_u64(&raw mut qi_out),
        ],
    );
    assert_eq!(qi_bad.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(qi_out, 0);

    let iunknown = IID_IUNKNOWN;
    let qi_ok = module.invoke_com(
        ComInterfaceId::DStorageFactory.as_u32(),
        factory,
        0,
        &[ptr_u64(&raw const iunknown), mut_ptr_u64(&raw mut qi_out)],
    );
    assert_eq!(qi_ok.return_value, HRESULT_S_OK);
    assert!(qi_ok.created_object.is_some());

    module.release_com(ComInterfaceId::DStorageQueue.as_u32(), mem_queue);
    module.release_com(ComInterfaceId::DStorageFactory.as_u32(), factory);

    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(store.all::<ApiModuleSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(store.all::<ComDispatcherSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(
        store
            .all::<PhysicalPageStoreConsumerSlot>()
            .map(|v| v.len()),
        Ok(1)
    );
    assert_eq!(module.dll_name(), XCRDAPI_DLL_NAME);
}
