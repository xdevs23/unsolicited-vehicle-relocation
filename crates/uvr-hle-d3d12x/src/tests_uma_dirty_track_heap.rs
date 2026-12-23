// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::collections::HashSet;

#[cfg(target_os = "linux")]
use uvr_bridge_abi::ComInterfaceId;
#[cfg(target_os = "linux")]
use uvr_guest_mem::GuestBuffer;

#[cfg(target_os = "linux")]
use super::live::{create_direct_uma_buffer, record_vb_draw};
#[cfg(target_os = "linux")]
use super::{buffer_handle, resolve_and_commit};
use crate::abi::XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS;
#[cfg(target_os = "linux")]
use crate::descriptor_mem::encode_tagged_descriptor_bytes;
#[cfg(target_os = "linux")]
use crate::fast_views::FastTableViews;
#[cfg(target_os = "linux")]
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
#[cfg(target_os = "linux")]
use crate::resource_heap_sync::refresh_resource_heap_slots;
#[cfg(target_os = "linux")]
use crate::state::{CbvSrvUavDescriptor, DeviceState, ObjectTables};
#[cfg(target_os = "linux")]
use crate::tests::direct::DirectTables;
#[cfg(target_os = "linux")]
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
#[cfg(target_os = "linux")]
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
#[cfg(target_os = "linux")]
use crate::tests::{make_proxy, ptr_u64};
#[cfg(target_os = "linux")]
use crate::tests_buffer_element::raw_element;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_raw_uma_heap_buffers::make_resource_heap;

#[cfg(target_os = "linux")]
fn raw_uma_desc(gpu_va: u64, size: u64) -> CbvSrvUavDescriptor {
    CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va,
        size,
        is_uav: false,
        element: raw_element(16),
    }
}

#[cfg(target_os = "linux")]
fn encoded_raw_uma(gpu_va: u64, size: u64) -> (CbvSrvUavDescriptor, [u8; 32]) {
    let desc = raw_uma_desc(gpu_va, size);
    let bytes = encode_tagged_descriptor_bytes(Some(desc));
    (desc, bytes)
}

#[cfg(target_os = "linux")]
fn install_live_heap(
    tables: &mut ObjectTables,
    dev_handle: u64,
    heap_handle: u64,
    cpu_start: u64,
    num_descriptors: u32,
) {
    let mut heap = make_resource_heap(dev_handle, num_descriptors);
    heap.cpu_start = cpu_start;
    heap.cpu_end = cpu_start + u64::from(num_descriptors) * 32;
    heap.gpu_start = cpu_start;
    heap.host_alloc = Some((cpu_start, XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS));
    tables.descriptor_heaps.extend([(heap_handle, heap)]);
}

#[cfg(target_os = "linux")]
fn write_guarded_slot(pages: &GuardedPages, base_offset: usize, slot_idx: usize, bytes: &[u8; 32]) {
    let page_size = pages.page_size();
    let abs_off = base_offset + slot_idx * 32;
    let page_idx = abs_off / page_size;
    let in_page = abs_off % page_size;
    assert!(in_page + 32 <= page_size);
    let mut page = vec![0u8; page_size];
    page[in_page..in_page + 32].copy_from_slice(bytes);
    pages.write_page(page_idx, &page);
}

#[cfg(target_os = "linux")]
#[test]
fn live_heap_dirty_scan_arms_skips_clean_and_detects_slot_500_write() {
    let heap_buf = GuestBuffer::new_zeroed(2048 * 32)
        .unwrap_or_else(|err| panic!("GuestBuffer alloc failed: {err}"));
    let (desc0, bytes0) = encoded_raw_uma(0x1000_0000, 256);
    assert!(heap_buf.write_at(0, &bytes0));

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    tables
        .devices
        .extend([(dev_handle, DeviceState::new(None, None))]);
    install_live_heap(&mut tables, dev_handle, heap_handle, heap_buf.addr(), 2048);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("initial refresh failed: {err:?}"));
    let epoch1 = {
        let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) else {
            panic!("heap missing");
        };
        assert!(heap.raw_heap_wp_epoch.is_some());
        assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
        assert_eq!(heap.dirty_resource_slots, HashSet::from([0u32]));
        heap.dirty_resource_slots.clear();
        heap.raw_heap_wp_epoch
    };

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("clean refresh failed: {err:?}"));
    let epoch2 = {
        let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
            panic!("heap missing");
        };
        assert!(heap.raw_heap_wp_epoch >= epoch1);
        assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
        assert!(heap.dirty_resource_slots.is_empty());
        heap.raw_heap_wp_epoch
    };

    let (desc500, bytes500) = encoded_raw_uma(0x2000_0000, 512);
    assert!(heap_buf.write_at(500 * 32, &bytes500));

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("dirty refresh failed: {err:?}"));
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert!(heap.raw_heap_wp_epoch > epoch2);
    assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
    assert_eq!(heap.decoded_guest_slots.get(&500), Some(&desc500));
    assert_eq!(heap.dirty_resource_slots, HashSet::from([500u32]));
}

#[cfg(target_os = "linux")]
#[test]
fn live_heap_dirty_scan_skips_untouched_pages_on_clean_submit() {
    let pages = GuardedPages::new(16);
    let page_size = pages.page_size();
    let slots = u32::try_from((16 * page_size) / 32).unwrap_or(0);
    let (desc0, bytes0) = encoded_raw_uma(0x1100_0000, 128);
    write_guarded_slot(&pages, 0, 0, &bytes0);

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    tables
        .devices
        .extend([(dev_handle, DeviceState::new(None, None))]);
    install_live_heap(&mut tables, dev_handle, heap_handle, pages.addr(), slots);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("initial refresh failed: {err:?}"));
    let epoch1 = {
        let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) else {
            panic!("heap missing");
        };
        assert!(heap.raw_heap_wp_epoch.is_some());
        heap.dirty_resource_slots.clear();
        heap.raw_heap_wp_epoch
    };

    pages.protect_none(7);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("clean refresh should not read protected page 7: {err:?}"));
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert_eq!(heap.raw_heap_wp_epoch, epoch1);
    assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
    assert!(heap.dirty_resource_slots.is_empty());

    let (desc_p3, bytes_p3) = encoded_raw_uma(0x1200_0000, 256);
    let slot_p3 = (3 * page_size + 64) / 32;
    let slot_p3_u32 = u32::try_from(slot_p3).unwrap_or(0);
    write_guarded_slot(&pages, 0, slot_p3, &bytes_p3);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("dirty page 3 refresh should not read page 7: {err:?}"));
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert_eq!(heap.decoded_guest_slots.get(&slot_p3_u32), Some(&desc_p3));
    assert_eq!(heap.dirty_resource_slots, HashSet::from([slot_p3_u32]));
}

#[cfg(target_os = "linux")]
#[test]
fn live_heap_unaligned_start_and_partial_tail_page_detect_writes() {
    let heap_buf = GuestBuffer::new_zeroed(4096 * 4)
        .unwrap_or_else(|err| panic!("GuestBuffer alloc failed: {err}"));
    let unaligned_off = 4096 - 32;
    let slot_count = 135u32;
    let (desc0, bytes0) = encoded_raw_uma(0x3000_0000, 128);
    assert!(heap_buf.write_at(unaligned_off, &bytes0));

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    tables
        .devices
        .extend([(dev_handle, DeviceState::new(None, None))]);
    let cpu_start = heap_buf.addr() + u64::try_from(unaligned_off).unwrap_or(0);
    install_live_heap(&mut tables, dev_handle, heap_handle, cpu_start, slot_count);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("initial unaligned refresh failed: {err:?}"));
    if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
        assert!(heap.raw_heap_wp_epoch.is_some());
        assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
        heap.dirty_resource_slots.clear();
    }

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("clean unaligned refresh failed: {err:?}"));
    if let Some(heap) = tables.descriptor_heaps.get(&heap_handle) {
        assert!(heap.dirty_resource_slots.is_empty());
    }

    let (desc_tail_start, bytes_tail_start) = encoded_raw_uma(0x3100_0000, 256);
    assert!(heap_buf.write_at(unaligned_off + 128 * 32, &bytes_tail_start));
    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("tail start refresh failed: {err:?}"));
    if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
        assert_eq!(heap.decoded_guest_slots.get(&128), Some(&desc_tail_start));
        assert_eq!(heap.dirty_resource_slots, HashSet::from([128u32]));
        heap.dirty_resource_slots.clear();
    }

    let (desc_last, bytes_last) = encoded_raw_uma(0x3200_0000, 512);
    assert!(heap_buf.write_at(unaligned_off + 134 * 32, &bytes_last));
    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("tail last slot refresh failed: {err:?}"));
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert_eq!(heap.decoded_guest_slots.get(&0), Some(&desc0));
    assert_eq!(heap.decoded_guest_slots.get(&128), Some(&desc_tail_start));
    assert_eq!(heap.decoded_guest_slots.get(&134), Some(&desc_last));
    assert_eq!(heap.dirty_resource_slots, HashSet::from([134u32]));
}

#[cfg(target_os = "linux")]
#[test]
fn live_heap_map_fixed_remap_triggers_fallback_rescan_and_rearm() {
    let pages = GuardedPages::new(8);
    let page_size = pages.page_size();
    let slots = u32::try_from((8 * page_size) / 32).unwrap_or(0);
    let first_slot = (2 * page_size + 64) / 32;
    let remapped_slot = (2 * page_size + 256) / 32;
    let rearmed_slot = (2 * page_size + 512) / 32;
    let first_idx = u32::try_from(first_slot).unwrap_or(0);
    let remapped_idx = u32::try_from(remapped_slot).unwrap_or(0);
    let rearmed_idx = u32::try_from(rearmed_slot).unwrap_or(0);
    let (desc_a, bytes_a) = encoded_raw_uma(0x4000_0000, 128);
    write_guarded_slot(&pages, 0, first_slot, &bytes_a);

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    tables
        .devices
        .extend([(dev_handle, DeviceState::new(None, None))]);
    install_live_heap(&mut tables, dev_handle, heap_handle, pages.addr(), slots);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("initial refresh failed: {err:?}"));
    if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
        assert!(heap.raw_heap_wp_epoch.is_some());
        assert_eq!(heap.decoded_guest_slots.get(&first_idx), Some(&desc_a));
        heap.dirty_resource_slots.clear();
    }

    pages.remap_page_fixed(2);
    let (desc_b, bytes_b) = encoded_raw_uma(0x4100_0000, 256);
    write_guarded_slot(&pages, 0, remapped_slot, &bytes_b);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("post-remap refresh failed: {err:?}"));
    let rearmed_epoch = {
        let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) else {
            panic!("heap missing");
        };
        assert!(heap.raw_heap_wp_epoch.is_some());
        assert_eq!(heap.decoded_guest_slots.get(&first_idx), None);
        assert_eq!(heap.decoded_guest_slots.get(&remapped_idx), Some(&desc_b));
        assert_eq!(
            heap.dirty_resource_slots,
            HashSet::from([first_idx, remapped_idx])
        );
        heap.dirty_resource_slots.clear();
        heap.raw_heap_wp_epoch
    };

    let (desc_c, bytes_c) = encoded_raw_uma(0x4200_0000, 512);
    let mut remapped_buf = vec![0u8; page_size];
    remapped_buf[256..288].copy_from_slice(&bytes_b);
    remapped_buf[512..544].copy_from_slice(&bytes_c);
    pages.write_page(2, &remapped_buf);

    refresh_resource_heap_slots(&mut tables, dev_handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("post-rearm refresh failed: {err:?}"));
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert!(heap.raw_heap_wp_epoch > rearmed_epoch);
    assert_eq!(heap.decoded_guest_slots.get(&remapped_idx), Some(&desc_b));
    assert_eq!(heap.decoded_guest_slots.get(&rearmed_idx), Some(&desc_c));
    assert_eq!(heap.dirty_resource_slots, HashSet::from([rearmed_idx]));
}

#[cfg(target_os = "linux")]
#[test]
fn buffer_sharing_os_page_with_descriptor_heap_keeps_dirty_bits_when_heap_scans_first() {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"heap_buf_share_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = dt.create_com_obj(
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = dt.create_com_obj(dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = dt.create_com_obj(
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );

    let shared_pages = GuardedPages::new(2);
    let page_bytes = shared_pages.page_size();
    let mut page0 = vec![0u8; page_bytes];
    page0[2048..4096].fill(0x22);
    shared_pages.write_page(0, &page0);

    let heap_handle = 9001u64;
    install_live_heap(
        &mut dt.tables,
        dev.handle,
        heap_handle,
        shared_pages.addr(),
        64,
    );
    let buf_b = buffer_handle(303);
    let res_b = create_direct_uma_buffer(&mut dt, dev, shared_pages.addr() + 2048, 2048, buf_b);

    let ops_b = record_vb_draw(
        &mut dt,
        cmd,
        alloc.handle,
        pso.handle,
        true,
        &[shared_pages.addr() + 2048],
    );
    assert_eq!(
        resolve_and_commit(&mut dt.tables, dev.handle, &ops_b, None).len(),
        1
    );

    page0[2048 + 16] = 0xAA;
    shared_pages.write_page(0, &page0);
    refresh_resource_heap_slots(&mut dt.tables, dev.handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("initial heap arm failed: {err:?}"));
    let flushes_after_arm = resolve_and_commit(&mut dt.tables, dev.handle, &ops_b, None);
    assert_eq!(flushes_after_arm.len(), 1);
    assert_eq!(flushes_after_arm[0].0, buf_b);
    assert_eq!(flushes_after_arm[0].2[16], 0xAA);

    let (desc5, bytes5) = encoded_raw_uma(0x5000_0000, 128);
    page0[5 * 32..6 * 32].copy_from_slice(&bytes5);
    page0[2048 + 32] = 0xEE;
    shared_pages.write_page(0, &page0);

    refresh_resource_heap_slots(&mut dt.tables, dev.handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("heap scan failed: {err:?}"));
    let Some(heap) = dt.tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert_eq!(heap.decoded_guest_slots.get(&5), Some(&desc5));

    let flushes_b = resolve_and_commit(&mut dt.tables, dev.handle, &ops_b, None);
    assert_eq!(flushes_b.len(), 1);
    assert_eq!(flushes_b[0].0, buf_b);
    assert_eq!(flushes_b[0].2[32], 0xEE);

    page0[2048 + 64] = 0xDD;
    shared_pages.write_page(0, &page0);
    refresh_resource_heap_slots(&mut dt.tables, dev.handle, heap_handle, true, None)
        .unwrap_or_else(|err| panic!("heap scan with buf-only write failed: {err:?}"));
    let flushes_b2 = resolve_and_commit(&mut dt.tables, dev.handle, &ops_b, None);
    assert_eq!(flushes_b2.len(), 1);
    assert_eq!(flushes_b2[0].0, buf_b);
    assert_eq!(flushes_b2[0].2[64], 0xDD);

    for obj in [res_b, cmd, alloc, pso, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}
