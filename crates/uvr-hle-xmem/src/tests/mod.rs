// SPDX-License-Identifier: MIT

mod carrier_affinity;
mod copy_mappings;
mod hardening;
mod mapped_intervals;
mod page_store;
mod physical;
mod pinned_writes;
mod placeholder;
mod read_plan;
mod same_pfn_remap;
mod semantics;
mod write_log;

use std::mem::size_of;
use std::ptr;
use std::slice;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{
    AddressSpaceSlot, ApiModule, ApiModuleSlot, ApiStatus, PhysicalPageStoreSlot, SymbolKey,
};

use crate::abi::{
    MEM_COMMIT, MEM_FREE, MEM_PRIVATE, MEM_RESERVE, MEM_RESET, MemoryBasicInformation,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, WorkingSetStatistics,
};
use crate::pressure::{
    HostMemorySnapshot, MemoryPressure, classify_pressure, compute_slab_bytes, parse_meminfo,
    parse_psi_some_avg10,
};
use crate::{XMemAddressSpace, XMemModule, register};

pub(super) fn sym(name: &str) -> SymbolKey {
    SymbolKey::Name(name.to_owned())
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

pub(super) fn len_u64(len: usize) -> u64 {
    match u64::try_from(len) {
        Ok(val) => val,
        Err(err) => panic!("length exceeds u64: {err}"),
    }
}

pub(super) fn write_u32_at(addr: u64, value: u32) {
    let raw = match usize::try_from(addr) {
        Ok(v) => v,
        Err(err) => panic!("address exceeds usize: {err}"),
    };
    let ptr = ptr::with_exposed_provenance_mut::<u32>(raw);
    // SAFETY: Test writes to an aligned `u32` inside a committed RW mapping returned by `XMemModule`.
    unsafe { ptr::write_volatile(ptr, value) };
}

pub(super) fn read_u32_at(addr: u64) -> u32 {
    let raw = match usize::try_from(addr) {
        Ok(v) => v,
        Err(err) => panic!("address exceeds usize: {err}"),
    };
    let ptr = ptr::with_exposed_provenance::<u32>(raw);
    // SAFETY: Test reads an aligned `u32` inside a committed readable mapping returned by `XMemModule`.
    unsafe { ptr::read_volatile(ptr) }
}

pub(super) fn slice_from_va_mut(addr: u64, len: usize) -> &'static mut [u8] {
    let raw = match usize::try_from(addr) {
        Ok(v) => v,
        Err(err) => panic!("address exceeds usize: {err}"),
    };
    let ptr = ptr::with_exposed_provenance_mut::<u8>(raw);
    // SAFETY: Test creates a short-lived mutable byte slice over a committed RW mapping owned by this test.
    unsafe { slice::from_raw_parts_mut(ptr, len) }
}

pub(super) fn slice_from_va(addr: u64, len: usize) -> &'static [u8] {
    let raw = match usize::try_from(addr) {
        Ok(v) => v,
        Err(err) => panic!("address exceeds usize: {err}"),
    };
    let ptr = ptr::with_exposed_provenance::<u8>(raw);
    // SAFETY: Test creates a short-lived shared byte slice over a committed readable mapping owned by this test.
    unsafe { slice::from_raw_parts(ptr, len) }
}

pub(super) fn query_mbi(module: &XMemModule, address: u64) -> MemoryBasicInformation {
    let mut mbi = MemoryBasicInformation {
        base_address: 0,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        reserved_pad: 0,
        region_size: 0,
        state: 0,
        protect: 0,
        mem_type: 0,
        tail_pad: 0,
    };
    let outcome = module.invoke(
        &sym("XMemVirtualQuery"),
        &[
            address,
            mut_ptr_u64(&raw mut mbi),
            len_u64(size_of::<MemoryBasicInformation>()),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, 48);
    mbi
}

#[test]
fn virtual_alloc_reserve_commit_read_write_query_and_free() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let size = 128 * 1024u64;
    let first_page = 64 * 1024u64;

    let reserved = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[0, size, u64::from(MEM_RESERVE), 0, u64::from(PAGE_NOACCESS)],
    );
    assert_eq!(reserved.status, ApiStatus::Ok);
    let base = reserved.return_value;
    assert_ne!(base, 0);
    assert_eq!(base % first_page, 0);

    let mbi = query_mbi(&module, base);
    assert_eq!(mbi.base_address, base);
    assert_eq!(mbi.allocation_base, base);
    assert_eq!(mbi.allocation_protect, PAGE_NOACCESS);
    assert_eq!(mbi.region_size, size);
    assert_eq!(mbi.state, MEM_RESERVE);
    assert_eq!(mbi.protect, 0);
    assert_eq!(mbi.mem_type, MEM_PRIVATE);

    let committed = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            base,
            first_page,
            u64::from(MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(committed.status, ApiStatus::Ok);
    assert_eq!(committed.return_value, base);

    write_u32_at(base, 0xCAFE_BABEu32);
    write_u32_at(base + first_page - 4, 0x1234_5678u32);
    assert_eq!(read_u32_at(base), 0xCAFE_BABEu32);
    assert_eq!(read_u32_at(base + first_page - 4), 0x1234_5678u32);

    let committed_mbi = query_mbi(&module, base);
    assert_eq!(committed_mbi.region_size, first_page);
    assert_eq!(committed_mbi.state, MEM_COMMIT);
    assert_eq!(committed_mbi.protect, PAGE_READWRITE);
    assert_eq!(committed_mbi.allocation_protect, PAGE_NOACCESS);
    assert_eq!(committed_mbi.mem_type, MEM_PRIVATE);

    let second_mbi = query_mbi(&module, base + first_page);
    assert_eq!(second_mbi.region_size, first_page);
    assert_eq!(second_mbi.state, MEM_RESERVE);

    let protect_ro = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            base,
            first_page,
            u64::from(MEM_COMMIT),
            0,
            u64::from(PAGE_READONLY),
        ],
    );
    assert_eq!(protect_ro.status, ApiStatus::Ok);
    assert_eq!(read_u32_at(base), 0xCAFE_BABEu32);
    assert_eq!(query_mbi(&module, base).protect, PAGE_READONLY);

    let reset = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            base,
            first_page,
            u64::from(MEM_RESET),
            0,
            u64::from(PAGE_READONLY),
        ],
    );
    assert_eq!(reset.status, ApiStatus::Ok);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(query_mbi(&module, base).state, MEM_FREE);
}

#[test]
fn xmem_alloc_respects_alignment_and_zero_init_attributes() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let attrs_64k_zero = (15u64 << 24) | (1u64 << 28);
    let alloc = module.invoke(&sym("XMemAlloc"), &[10_000, attrs_64k_zero]);
    assert_eq!(alloc.status, ApiStatus::Ok);
    let ptr = alloc.return_value;
    assert_ne!(ptr, 0);
    assert_eq!(ptr % 65_536, 0);

    let bytes = slice_from_va(ptr, 10_000);
    assert!(bytes.iter().all(|&b| b == 0));

    write_u32_at(ptr, 0x55AA_1234);
    assert_eq!(read_u32_at(ptr), 0x55AA_1234);
    assert_eq!(
        module
            .invoke(&sym("XMemFree"), &[ptr, attrs_64k_zero])
            .status,
        ApiStatus::Ok
    );

    let page_size = match crate::sys::host_page_size() {
        Ok(size) => size,
        Err(err) => panic!("host_page_size failed: {err}"),
    };
    let expected_align = 4096u64.max(page_size);
    let attrs_4k = 11u64 << 24;
    let alloc_default = module.invoke(&sym("XMemAllocDefault"), &[512, attrs_4k]);
    assert_eq!(alloc_default.status, ApiStatus::Ok);
    assert_eq!(alloc_default.return_value % expected_align, 0);
    assert_eq!(
        module
            .invoke(
                &sym("XMemFreeDefault"),
                &[alloc_default.return_value, attrs_4k]
            )
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn xmem_transfer_memory_accepts_pool_and_byte_count() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let transfer = module.invoke(&sym("XMemTransferMemory"), &[0, 64 * 1024]);
    assert_eq!(transfer.status, ApiStatus::Ok);
    assert_eq!(transfer.return_value, 1);

    let zero_transfer = module.invoke(&sym("XMemTransferMemory"), &[1, 0]);
    assert_eq!(zero_transfer.status, ApiStatus::Ok);
    assert_eq!(zero_transfer.return_value, 1);

    let wrong_arity = module.invoke(&sym("XMemTransferMemory"), &[0, 64 * 1024, 0, 0]);
    assert_eq!(wrong_arity.status, ApiStatus::InvalidArgument);
}

#[test]
fn working_set_statistics_and_pressure_parsing() {
    let module = XMemModule::new(XMemAddressSpace::new());
    assert_eq!(
        module.invoke(&sym("XMemIsToolsMemAvailable"), &[]),
        uvr_runtime_core::CallOutcome {
            status: ApiStatus::Ok,
            return_value: 0,
            created_object: None,
        }
    );

    let mut stats = WorkingSetStatistics {
        flags: 0,
        reserved_virtual_bytes: 0,
        total_physical_bytes: 0,
        committed_physical_bytes: 0,
        available_physical_bytes: 0,
        allocated_physical_bytes: 0,
        committed_virtual_bytes: 0,
        active_mappings: 0,
        reserved_pool_bytes: 0,
        reserved0: 0,
        reserved1: 0,
        reserved_tail: [0; 5],
    };
    let stats_res = module.invoke(
        &sym("XMemGetWorkingSetStatistics"),
        &[1, mut_ptr_u64(&raw mut stats)],
    );
    assert_eq!(stats_res.status, ApiStatus::Ok);
    assert_eq!(stats_res.return_value, 1);
    assert_eq!(stats.flags, 1);
    assert!(stats.total_physical_bytes > 0);
    assert!(stats.available_physical_bytes > 0);
    assert!(stats.committed_physical_bytes <= stats.total_physical_bytes);
    assert_eq!(
        stats.total_physical_bytes - stats.committed_physical_bytes,
        stats.available_physical_bytes
    );
    assert_eq!(stats.allocated_physical_bytes, 0);

    let sample_meminfo =
        "MemTotal:       16384000 kB\nMemFree:         2048000 kB\nMemAvailable:    8192000 kB\n";
    let parsed = parse_meminfo(sample_meminfo);
    assert!(parsed.is_ok());
    if let Ok((total, avail)) = parsed {
        assert_eq!(total, 16_384_000 * 1024);
        assert_eq!(avail, 8_192_000 * 1024);
    }

    let sample_psi = "some avg10=12.50 avg60=3.10 avg300=1.00 total=999\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
    assert_eq!(parse_psi_some_avg10(sample_psi), Some(12.50));
    assert_eq!(
        classify_pressure(&HostMemorySnapshot {
            total_bytes: 16_000,
            available_bytes: 8_000,
            psi_some_avg10: Some(0.5),
        }),
        MemoryPressure::Normal
    );
    assert_eq!(
        classify_pressure(&HostMemorySnapshot {
            total_bytes: 16_000,
            available_bytes: 8_000,
            psi_some_avg10: Some(12.5),
        }),
        MemoryPressure::Elevated
    );
    assert_eq!(
        classify_pressure(&HostMemorySnapshot {
            total_bytes: 16_000,
            available_bytes: 8_000,
            psi_some_avg10: Some(30.0),
        }),
        MemoryPressure::Critical
    );
    assert_eq!(
        classify_pressure(&HostMemorySnapshot {
            total_bytes: 16_000,
            available_bytes: 500,
            psi_some_avg10: None,
        }),
        MemoryPressure::Critical
    );

    let critical = HostMemorySnapshot {
        total_bytes: 16_384_000 * 1024,
        available_bytes: 512_000 * 1024,
        psi_some_avg10: Some(30.0),
    };
    let slab_bytes = match compute_slab_bytes(&critical, 65_536, 1) {
        Ok(bytes) => bytes,
        Err(err) => panic!("compute_slab_bytes failed: {err}"),
    };
    assert_eq!(slab_bytes, 65_536);

    let mut store = LayerStore::new();
    register(&mut store);
    assert_eq!(store.all::<ApiModuleSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(store.all::<AddressSpaceSlot>().map(|v| v.len()), Ok(1));
    assert_eq!(store.all::<PhysicalPageStoreSlot>().map(|v| v.len()), Ok(1));
}
