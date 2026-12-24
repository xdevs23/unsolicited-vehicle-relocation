// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::mpsc::Receiver;

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use crate::XcrdModule;
use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_SOURCE_MEMORY,
    DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT, DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT,
    DSTORAGE_X_SOURCE_TYPE_SHIFT, DSTORAGE_X_ZLIB_BIT, DStorageRequestX,
};
use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK};

use super::event_waiter::{RecordedSignal, RecordingLog, make_recording_module};
use super::factory_x::{create_factory_x2, create_queue_x2, create_status_array_x};
use super::physical_pages::{
    MockPhysicalPageStore, PAGE_64K, assert_physical_pages_match, zero_request_x, zlib_compress,
};
use super::staging_failure_lifecycle::{query_queue_info, take_error_record};
use super::{len_u32, make_proxy, mut_ptr_u64, ptr_u64};

const MEMORY_SOURCE: u64 = (DSTORAGE_SOURCE_MEMORY as u64) << DSTORAGE_X_SOURCE_TYPE_SHIFT;
const UNMAPPED_TABLE_ADDR: u64 = 0x1000;
const FENCE_HANDLE: u64 = 0xD3D1_2000_0000_0044;
const DONE_EVENT: u64 = 0xBEEF_4004;

struct ConsoleQueue {
    module: XcrdModule,
    log: Arc<RecordingLog>,
    rx: Receiver<RecordedSignal>,
    factory: u64,
    queue: u64,
    status: u64,
    status_proxy: ComProxyHeader,
    fence_proxy: ComProxyHeader,
}

impl ConsoleQueue {
    fn new(store: Option<&Arc<MockPhysicalPageStore>>) -> Self {
        let (module, log, rx) = make_recording_module(None, None);
        if let Some(store) = store {
            module.attach_physical_page_store(Arc::clone(store) as Arc<dyn PhysicalPageStore>);
        }
        let factory = create_factory_x2(&module);
        let queue = create_queue_x2(&module, factory, DSTORAGE_SOURCE_MEMORY);
        let status = create_status_array_x(&module, factory, 2);
        Self {
            module,
            log,
            rx,
            factory,
            queue,
            status,
            status_proxy: make_proxy(ComInterfaceId::DStorageStatusArray, status),
            fence_proxy: make_proxy(ComInterfaceId::D3D12Fence, FENCE_HANDLE),
        }
    }

    fn call(&self, slot: u16, args: &[u64]) {
        let iface = ComInterfaceId::DStorageQueue.as_u32();
        let outcome = self.module.invoke_com(iface, self.queue, slot, args);
        assert_eq!(outcome.return_value, HRESULT_S_OK);
    }

    fn enqueue(&self, req: &DStorageRequestX) {
        self.call(3, &[ptr_u64(req)]);
    }

    fn enqueue_status(&self, index: u64) {
        self.call(4, &[ptr_u64(&raw const self.status_proxy), index]);
    }

    fn enqueue_signal(&self, value: u64) {
        self.call(5, &[ptr_u64(&raw const self.fence_proxy), value]);
    }

    fn enqueue_done_event(&self) {
        self.call(12, &[DONE_EVENT]);
    }

    fn submit(&self) {
        self.call(6, &[]);
    }

    fn close(&self) {
        self.call(8, &[]);
    }

    fn cancel_tag(&self, tag: u64) {
        self.call(7, &[u64::MAX, tag]);
    }

    fn status_hresult(&self, index: u64) -> u64 {
        let iface = ComInterfaceId::DStorageStatusArray.as_u32();
        self.module
            .invoke_com(iface, self.status, 4, &[index])
            .return_value
    }

    fn staged_requests(&self) -> u16 {
        let info = query_queue_info(&self.module, self.queue);
        DSTORAGE_MIN_QUEUE_CAPACITY - info.request_count_until_auto_submit
    }

    fn wait_event(&self) {
        loop {
            match self.rx.recv() {
                Ok(RecordedSignal::Event(DONE_EVENT)) => break,
                Ok(_) => {}
                Err(err) => panic!("recording channel closed before completion: {err}"),
            }
        }
    }

    fn wait_done(&self) {
        self.wait_event();
        let info = query_queue_info(&self.module, self.queue);
        assert_eq!(info.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY);
    }
}

impl Drop for ConsoleQueue {
    fn drop(&mut self) {
        for (iface, handle) in [
            (ComInterfaceId::DStorageQueue, self.queue),
            (ComInterfaceId::DStorageStatusArray, self.status),
            (ComInterfaceId::DStorageFactoryX, self.factory),
        ] {
            self.module.release_com(iface.as_u32(), handle);
        }
    }
}

fn patterned(len: usize, step: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from((i * step + 1) & 0xFF).unwrap_or(0))
        .collect()
}

fn paged_request(
    options: u64,
    source: &[u8],
    table_ptr: u64,
    offset: usize,
    len: usize,
) -> DStorageRequestX {
    DStorageRequestX {
        destination: table_ptr,
        destination_reserved: u64::from(len_u32(offset)),
        destination_size: len_u32(len),
        source_file_or_ptr: ptr_u64(source.as_ptr()),
        source_size: len_u32(source.len()),
        ..zero_request_x(options | MEMORY_SOURCE | DSTORAGE_X_DEST_PHYSICAL_PAGES_BIT)
    }
}

#[test]
fn queue_with_a_device_holds_requests_and_barriers_until_submit() {
    let console = ConsoleQueue::new(None);
    let payload = *b"HELD_UNTIL_SUBMIT";
    let mut dst = [0u8; 17];
    console.enqueue(&DStorageRequestX {
        destination: mut_ptr_u64(dst.as_mut_ptr()),
        destination_size: len_u32(dst.len()),
        source_file_or_ptr: ptr_u64(payload.as_ptr()),
        source_size: len_u32(payload.len()),
        ..zero_request_x(MEMORY_SOURCE)
    });
    console.enqueue_status(0);
    console.enqueue_signal(9);
    console.enqueue_done_event();

    assert_eq!(console.staged_requests(), 1);
    assert_eq!(console.status_hresult(0), HRESULT_E_PENDING);
    assert_eq!(console.log.take(), [] as [RecordedSignal; 0]);
    assert_eq!(dst, [0u8; 17]);

    console.submit();
    console.wait_done();
    assert_eq!(console.staged_requests(), 0);
    assert_eq!(console.status_hresult(0), HRESULT_S_OK);
    assert_eq!(dst, payload);
    assert_eq!(
        console.log.take(),
        [
            RecordedSignal::Fence {
                handle: FENCE_HANDLE,
                value: 9,
            },
            RecordedSignal::Event(DONE_EVENT),
        ]
    );
}

#[test]
fn queue_with_a_device_submits_without_a_call_once_capacity_is_reached() {
    let console = ConsoleQueue::new(None);
    let payload = [0x5Au8; 8];
    let mut dst = [0u8; 8];
    let mut last_dst = [0u8; 8];
    let request_into = |destination| DStorageRequestX {
        destination,
        destination_size: len_u32(payload.len()),
        source_file_or_ptr: ptr_u64(payload.as_ptr()),
        source_size: len_u32(payload.len()),
        ..zero_request_x(MEMORY_SOURCE)
    };
    let req = request_into(mut_ptr_u64(dst.as_mut_ptr()));
    for _ in 1..DSTORAGE_MIN_QUEUE_CAPACITY {
        console.enqueue(&req);
    }
    console.enqueue_done_event();
    assert_eq!(console.staged_requests(), DSTORAGE_MIN_QUEUE_CAPACITY - 1);
    assert_eq!(console.log.take(), [] as [RecordedSignal; 0]);

    console.enqueue(&request_into(mut_ptr_u64(last_dst.as_mut_ptr())));
    assert_eq!(console.staged_requests(), 0);
    console.wait_event();
    console.enqueue_status(0);
    console.enqueue_done_event();
    console.submit();
    console.wait_done();
    assert_eq!(console.status_hresult(0), HRESULT_S_OK);
    assert_eq!(dst, payload);
    assert_eq!(last_dst, payload);
    console.close();
}

#[test]
fn page_numbers_written_between_enqueue_and_submit_receive_every_byte() {
    let store = MockPhysicalPageStore::with_pfns(&[0x10, 0x11, 0x20, 0x21, 0x30, 0x40]);
    let console = ConsoleQueue::new(Some(&store));
    let raw = patterned(PAGE_64K + 700, 7);
    let inflated = patterned(PAGE_64K + 900, 13);
    let deflated = zlib_compress(&inflated);
    let replaced = patterned(4_096, 29);

    let mut raw_table = [0u64; 2];
    let mut zlib_table = [0u64; 2];
    let mut replaced_table = [0x40u64];
    console.enqueue(&paged_request(
        0,
        &raw,
        mut_ptr_u64(raw_table.as_mut_ptr()),
        512,
        raw.len(),
    ));
    console.enqueue(&paged_request(
        DSTORAGE_X_ZLIB_BIT,
        &deflated,
        mut_ptr_u64(zlib_table.as_mut_ptr()),
        0,
        inflated.len(),
    ));
    console.enqueue_status(0);
    console.enqueue(&paged_request(
        0,
        &replaced,
        mut_ptr_u64(replaced_table.as_mut_ptr()),
        0,
        replaced.len(),
    ));
    console.enqueue_status(1);
    console.enqueue_done_event();
    assert_eq!(console.staged_requests(), 3);

    raw_table.copy_from_slice(&[0x10, 0x11]);
    zlib_table.copy_from_slice(&[0x20, 0x21]);
    replaced_table.copy_from_slice(&[0x30]);
    console.submit();
    console.wait_done();

    assert_eq!(console.status_hresult(0), HRESULT_S_OK);
    assert_eq!(console.status_hresult(1), HRESULT_S_OK);
    assert_physical_pages_match(&store, &raw_table, 512, &raw);
    assert_physical_pages_match(&store, &zlib_table, 0, &inflated);
    assert_physical_pages_match(&store, &replaced_table, 0, &replaced);
    assert_physical_pages_match(&store, &[0x40], 0, &[]);
}

#[test]
fn source_page_numbers_written_between_enqueue_and_submit_supply_the_data() {
    let store = MockPhysicalPageStore::with_pfns(&[0x50, 0x51]);
    let console = ConsoleQueue::new(Some(&store));
    let payload = patterned(PAGE_64K + 300, 5);
    assert!(store.write_pages(&[0x50, 0x51], 64, &payload).is_ok());

    let mut table = [0u64; 2];
    let mut dst = vec![0u8; payload.len()];
    console.enqueue(&DStorageRequestX {
        destination: mut_ptr_u64(dst.as_mut_ptr()),
        destination_size: len_u32(dst.len()),
        source_file_or_ptr: mut_ptr_u64(table.as_mut_ptr()),
        source_offset: 64,
        source_size: len_u32(payload.len()),
        ..zero_request_x(MEMORY_SOURCE | DSTORAGE_X_SOURCE_PHYSICAL_PAGES_BIT)
    });
    console.enqueue_status(0);
    console.enqueue_done_event();

    table.copy_from_slice(&[0x50, 0x51]);
    console.submit();
    console.wait_done();
    assert_eq!(console.status_hresult(0), HRESULT_S_OK);
    assert_eq!(dst, payload);
}

#[test]
fn cancelling_a_staged_request_aborts_only_its_own_status_range() {
    let store = MockPhysicalPageStore::with_pfns(&[0x60, 0x61, 0x62]);
    let console = ConsoleQueue::new(Some(&store));
    let payload = patterned(2_048, 3);
    let mut tables = [0u64; 3];
    let [first_ptr, cancelled_ptr, last_ptr] = tables.each_mut().map(|pfn| mut_ptr_u64(pfn));
    let request = |table_ptr, cancellation_tag| DStorageRequestX {
        cancellation_tag,
        ..paged_request(0, &payload, table_ptr, 0, payload.len())
    };

    console.enqueue(&request(first_ptr, 1));
    console.enqueue_status(0);
    console.enqueue(&request(cancelled_ptr, 2));
    console.enqueue(&request(last_ptr, 3));
    console.enqueue_status(1);
    console.enqueue_signal(31);
    console.enqueue_done_event();
    console.cancel_tag(2);
    assert_eq!(console.staged_requests(), 2);
    assert_eq!(console.status_hresult(1), HRESULT_E_PENDING);
    assert_eq!(console.log.take(), [] as [RecordedSignal; 0]);

    tables.copy_from_slice(&[0x60, 0x61, 0x62]);
    console.submit();
    console.wait_done();
    assert_eq!(console.status_hresult(0), HRESULT_S_OK);
    assert_eq!(console.status_hresult(1), HRESULT_E_ABORT);
    assert_physical_pages_match(&store, &[0x60], 0, &payload);
    assert_physical_pages_match(&store, &[0x61], 0, &[]);
    assert_physical_pages_match(&store, &[0x62], 0, &payload);
    assert_eq!(
        take_error_record(&console.module, console.queue).failure_count,
        0
    );
    assert_eq!(
        console.log.take(),
        [
            RecordedSignal::Fence {
                handle: FENCE_HANDLE,
                value: 31,
            },
            RecordedSignal::Event(DONE_EVENT),
        ]
    );
}

#[test]
fn unreadable_page_table_at_submit_fails_its_request_and_leaves_the_rest_running() {
    let store = MockPhysicalPageStore::with_pfns(&[0x70]);
    let console = ConsoleQueue::new(Some(&store));
    let payload = patterned(1_024, 11);
    let table = [0x70u64];

    console.enqueue(&paged_request(
        0,
        &payload,
        UNMAPPED_TABLE_ADDR,
        0,
        payload.len(),
    ));
    console.enqueue_status(0);
    console.enqueue(&paged_request(
        0,
        &payload,
        ptr_u64(table.as_ptr()),
        0,
        payload.len(),
    ));
    console.enqueue_status(1);
    console.enqueue_done_event();
    assert_eq!(
        take_error_record(&console.module, console.queue).failure_count,
        0
    );

    console.submit();
    console.wait_done();
    assert_eq!(console.status_hresult(0), HRESULT_E_INVALIDARG);
    assert_eq!(console.status_hresult(1), HRESULT_S_OK);
    assert_physical_pages_match(&store, &table, 0, &payload);
    let record = take_error_record(&console.module, console.queue);
    assert_eq!(record.failure_count, 1);
    assert_eq!(
        u64::from(record.first_failure_hresult.cast_unsigned()),
        HRESULT_E_INVALIDARG
    );
    assert_eq!(
        record.first_failure_command_type,
        DSTORAGE_COMMAND_TYPE_REQUEST
    );
}

#[test]
fn page_table_errors_preserve_side_address_and_page_count() {
    let offset_err = crate::staged_transfer::GuestPageTable::covering(
        crate::error::PageTableSide::Source,
        0x2000,
        PAGE_64K,
        64,
    );
    let offset_msg = offset_err
        .err()
        .map(|err| err.to_string())
        .unwrap_or_default();
    assert!(offset_msg.contains("physical source"));
    assert!(offset_msg.contains(&PAGE_64K.to_string()));

    let align_err = crate::staged_transfer::GuestPageTable::covering(
        crate::error::PageTableSide::Destination,
        0x2004,
        0,
        PAGE_64K + 1,
    );
    let align_msg = align_err
        .err()
        .map(|err| err.to_string())
        .unwrap_or_default();
    assert!(align_msg.contains("physical destination"));
    assert!(align_msg.contains("0x2004"));
    assert!(align_msg.contains("2 pages"));
}
