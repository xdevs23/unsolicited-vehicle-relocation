// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferElement, BufferHandle, ResourceHeapSetHandle, ResourceHeapSlot, ResourceHeapUpdate,
};
use uvr_runtime_core::ComDispatcher;

use super::super::{RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables};
use super::{BoundSpanCap, HeapSpanRoom};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::fast_views::FastTableViews;
use crate::queue_page_mappings::{
    PageMappingEvent, RemappedVaSpans, invalidate_remapped_uma_resources_on_tables,
};
use crate::state::{CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ObjectTables};
use crate::tests::render_present_tests::ok_slot;
use crate::tests_raw_uma_heap_buffers::{make_mock_device, make_resource_heap};
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, new_guest_buf, setup_module_with_backend, submit_list_live,
    write_cbv_live,
};
use crate::uma_upload_pipeline::tests::CapsOverrideBackend;

const DEVICE: u64 = 1;
const HEAP: u64 = 2;
const PAGE: u64 = BUFFER_SYNC_PAGE_SIZE;
const BASE_VA: u64 = 0x1_0000_0000;
const FRAME_WINDOW: u64 = 4;

fn buffer(id: u64) -> BufferHandle {
    let Some(id) = NonZeroU64::new(id) else {
        panic!("buffer id must be non-zero");
    };
    BufferHandle::new(id)
}

const fn page_va(page: u64) -> u64 {
    BASE_VA + page * PAGE
}

const fn descriptor(gpu_va: u64, size: u64) -> CbvSrvUavDescriptor {
    CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va,
        size,
        is_uav: false,
        element: BufferElement::UNSPECIFIED,
    }
}

struct HeapSpans {
    tables: ObjectTables,
    mock: crate::tests::mock_gfx::MockGpuHandle,
    set: ResourceHeapSetHandle,
}

impl HeapSpans {
    fn new() -> Self {
        let (mock, gpu_dev) = make_mock_device();
        let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
        tables
            .devices
            .extend([(DEVICE, DeviceState::new(Some(Arc::clone(&gpu_dev)), None))]);
        let set = match gpu_dev.create_resource_heap_set(8) {
            Ok(set) => set,
            Err(err) => panic!("heap set creation failed: {err:?}"),
        };
        let mut heap = make_resource_heap(DEVICE, 8);
        heap.gpu_resource_heap_set = Some(set);
        tables.descriptor_heaps.extend([(HEAP, heap)]);
        let mut spans = Self { tables, mock, set };
        let dev = spans.device();
        if dev.raw_uma_heap_buffers.note_heap_bound(HEAP) {
            dev.bump_heap_topology_epoch();
        }
        spans
    }

    fn device(&mut self) -> &mut DeviceState {
        let Some(dev) = self.tables.devices.get_mut(&DEVICE) else {
            panic!("device must exist");
        };
        dev
    }

    fn heap(&mut self) -> &mut DescriptorHeapState {
        let Some(heap) = self.tables.descriptor_heaps.get_mut(&HEAP) else {
            panic!("heap must exist");
        };
        heap
    }

    fn insert_span_returning(&mut self, id: u64, first_page: u64, pages: u64) -> Vec<BufferHandle> {
        let span = RawUmaHeapSpan {
            base_va: page_va(first_page),
            byte_size: pages * PAGE,
            buffer: buffer(id),
        };
        let commit = RawUmaHeapSpanCommit {
            spans: vec![(span, true)],
            evict_bound_cap: None,
            heap_span_room: None,
        };
        commit_raw_uma_heap_spans_on_tables(&mut self.tables, DEVICE, commit)
    }

    fn insert_span(&mut self, id: u64, first_page: u64, pages: u64) {
        assert_eq!(self.insert_span_returning(id, first_page, pages), []);
    }

    fn point_slot_at(&mut self, slot: u32, id: u64, page: u64) {
        let heap = self.heap();
        heap.decoded_guest_slots
            .extend([(slot, descriptor(page_va(page), PAGE))]);
        heap.synced_resources.extend([(
            slot,
            ResourceHeapSlot::Buffer {
                buffer: buffer(id),
                offset: 0,
                range: PAGE,
                element: BufferElement::UNSPECIFIED,
            },
        )]);
        heap.buffer_to_synced_slots
            .entry(buffer(id))
            .or_default()
            .extend([slot]);
    }

    fn make_room(&mut self, vram_share_pages: u64, incoming_pages: u64) -> Vec<BufferHandle> {
        self.device().raw_uma_heap_buffers.advance_submit_gen();
        let commit = RawUmaHeapSpanCommit {
            spans: Vec::new(),
            evict_bound_cap: None,
            heap_span_room: Some(HeapSpanRoom {
                cap: BoundSpanCap::KeepRecentFrames {
                    soft_cap_bytes: 0,
                    vram_share_bytes: vram_share_pages * PAGE,
                },
                incoming_bytes: incoming_pages * PAGE,
            }),
        };
        commit_raw_uma_heap_spans_on_tables(&mut self.tables, DEVICE, commit)
    }

    fn resolved(&mut self, page: u64) -> Option<BufferHandle> {
        self.device()
            .raw_uma_heap_buffers
            .resolve(page_va(page), PAGE)
            .map(|(buffer, _)| buffer)
    }

    fn assert_slot_awaits_a_new_span(&mut self, slot: u32, evicted: u64) {
        let heap = self.heap();
        assert!(heap.uncovered_raw_uma_slots.contains(&slot));
        assert!(heap.dirty_resource_slots.contains(&slot));
        assert!(!heap.synced_resources.contains_key(&slot));
        assert!(!heap.buffer_to_synced_slots.contains_key(&buffer(evicted)));
        let cleared = vec![ResourceHeapUpdate {
            index: slot,
            slot: ResourceHeapSlot::Empty,
        }];
        assert_eq!(
            self.mock.snapshot().resource_heap_updates,
            [(self.set, cleared)]
        );
    }
}

#[test]
fn spans_no_slot_points_at_are_evicted_oldest_first_until_the_incoming_bytes_fit() {
    let mut spans = HeapSpans::new();
    for id in 1..=4 {
        spans.insert_span(id, id * 10, 2);
    }
    spans.point_slot_at(0, 1, 10);
    assert_eq!(spans.make_room(9, 1), []);
    assert_eq!(spans.make_room(8, 1), [buffer(2)]);
    assert_eq!(spans.make_room(2, 2), [buffer(3), buffer(4)]);
    assert_eq!(spans.resolved(10), Some(buffer(1)));
    assert_eq!(
        spans.device().raw_uma_heap_buffers.resident_bytes(),
        2 * PAGE
    );
    assert!(!spans.device().buffer_refcounts.contains_key(&buffer(2)));
}

#[test]
fn spans_of_a_heap_left_unbound_are_evicted_and_their_slots_wait_for_a_new_span() {
    let mut spans = HeapSpans::new();
    spans.insert_span(1, 10, 2);
    spans.point_slot_at(3, 1, 10);
    for _ in 0..FRAME_WINDOW {
        assert_eq!(spans.make_room(0, 1), []);
        spans.device().raw_uma_heap_buffers.advance_frame();
    }
    assert_eq!(spans.make_room(0, 1), [buffer(1)]);
    spans.assert_slot_awaits_a_new_span(3, 1);

    spans.insert_span(2, 10, 2);
    assert!(!spans.heap().uncovered_raw_uma_slots.contains(&3));
    assert!(spans.heap().dirty_resource_slots.contains(&3));
    assert_eq!(spans.resolved(10), Some(buffer(2)));
}

#[test]
fn a_fully_unmapped_span_is_released_even_while_a_bound_heap_points_at_it() {
    let mut spans = HeapSpans::new();
    spans.insert_span(1, 10, 2);
    spans.point_slot_at(3, 1, 10);
    let mut unmap = |first: u64, end: u64| {
        let remapped = RemappedVaSpans {
            events: vec![PageMappingEvent::Unmapped(page_va(first), page_va(end))],
        };
        invalidate_remapped_uma_resources_on_tables(&mut spans.tables, DEVICE, &remapped)
            .map(|(_, evicted)| evicted)
            .unwrap_or_default()
    };
    assert_eq!(unmap(10, 11), []);
    assert_eq!(unmap(11, 12), [buffer(1)]);
    spans.assert_slot_awaits_a_new_span(3, 1);
}

#[test]
fn a_span_enclosed_by_a_larger_one_is_replaced_and_gpu_written_pages_stay_pinned() {
    for has_gpu_writes in [false, true] {
        let mut spans = HeapSpans::new();
        spans.insert_span(1, 12, 1);
        spans.point_slot_at(3, 1, 12);
        if has_gpu_writes {
            let sync = spans.device().buffer_sync.entry(buffer(1)).or_default();
            sync.mark_diverged(&[(0, 1)]);
        }
        let immediate = spans.insert_span_returning(2, 10, 8);
        assert_eq!(spans.resolved(12), Some(buffer(2)));
        assert_eq!(spans.heap().uncovered_raw_uma_slots, HashSet::new());
        assert!(spans.heap().dirty_resource_slots.contains(&3));
        if has_gpu_writes {
            let pool = &mut spans.device().raw_uma_heap_buffers;
            let (copies, retired) = pool.take_pending_span_replacements();
            let got = (immediate, retired, copies.len(), copies[0].dst_offset);
            assert_eq!(got, (Vec::new(), vec![buffer(1)], 1, 2 * PAGE));
            assert_eq!(spans.make_room(0, 1), []);
        } else {
            assert_eq!(immediate, [buffer(1)]);
        }
    }
}

#[test]
fn rewriting_one_heap_slot_every_submit_keeps_a_bounded_number_of_buffers() {
    let vram_share = 4096;
    let mut submits = None;
    let (module, mock, dev) = setup_module_with_backend(|backend| {
        let (limited, _, receiver) = CapsOverrideBackend::new(backend, vram_share);
        submits = Some(receiver);
        Arc::new(limited)
    });
    let page_len = 4096;
    let page_count = 24u8;
    let source = new_guest_buf((usize::from(page_count) + 1) * page_len);
    let Some(first_va) = source.addr().checked_next_multiple_of(PAGE) else {
        panic!("guest address overflow");
    };
    let Ok(first_offset) = usize::try_from(first_va - source.addr()) else {
        panic!("guest offset overflow");
    };
    for page in 0..page_count {
        let offset = first_offset + usize::from(page) * page_len;
        assert!(source.write_at(offset, &[page + 1; 4096]));
    }
    let heap_mem = new_guest_buf(32);
    let (heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 1, &heap_mem);
    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    for page in (0..page_count).chain([0]) {
        write_cbv_live(
            &module,
            dev,
            first_va + u64::from(page) * PAGE,
            4096,
            heap_cpu,
        );
        submit_list_live(&module, queue, cmd);
        let snap = mock.snapshot();
        assert!(
            snap.created_buffers - snap.destroyed_buffers <= 2,
            "{} buffers are alive after page {page}",
            snap.created_buffers - snap.destroyed_buffers
        );
        let Some((bound, _, data)) = snap.uploads.last() else {
            panic!("page {page} was never uploaded");
        };
        assert_eq!(data, &vec![page + 1; page_len]);
        let slot = snap
            .resource_heap_updates
            .last()
            .and_then(|(_, updates)| updates.last())
            .map(|update| update.slot);
        assert!(
            matches!(slot, Some(ResourceHeapSlot::Buffer { buffer, .. }) if buffer == *bound),
            "slot must point at the buffer holding page {page}, got {slot:?}"
        );
    }
    for obj in [cmd, alloc, queue, pso, heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let end = mock.snapshot();
    assert_eq!(end.created_buffers, end.destroyed_buffers);
    drop(submits);
}

#[test]
fn gpu_written_heap_span_is_not_capacity_evicted_after_leaving_frame_window() {
    let mut spans = HeapSpans::new();
    spans.insert_span(1, 10, 2);
    spans.point_slot_at(3, 1, 10);
    crate::buffer_page_sync::record_gpu_written_buffer_pages(
        &mut spans.tables,
        DEVICE,
        buffer(1),
        &[(0, 2)],
    );
    for _ in 0..(FRAME_WINDOW + 3) {
        spans.device().raw_uma_heap_buffers.advance_frame();
    }
    assert_eq!(spans.make_room(0, 1), []);
    assert_eq!(spans.resolved(10), Some(buffer(1)));
    assert_eq!(
        spans
            .device()
            .buffer_sync
            .get(&buffer(1))
            .map(|sync| sync.gpu_diverged_pages.as_slice()),
        Some(
            [crate::buffer_sync_state::DivergedPageRange {
                start_page: 0,
                end_page: 2,
                write_seq: 1,
                definite: true,
            }]
            .as_slice()
        )
    );
}

#[test]
fn evicting_multiple_buffers_batches_resource_heap_clears_and_memoizes_fruitless_scans() {
    let mut spans = HeapSpans::new();
    spans.insert_span(1, 10, 2);
    spans.insert_span(2, 20, 2);
    spans.insert_span(3, 30, 2);
    spans.point_slot_at(0, 1, 10);
    spans.point_slot_at(1, 2, 20);
    spans.point_slot_at(2, 3, 30);

    assert_eq!(spans.make_room(0, 1), []);
    let cache_key = super::eviction_cache_key(&spans.tables, DEVICE)
        .unwrap_or_else(|| panic!("expected cache key"));
    assert!(
        spans
            .device()
            .raw_uma_heap_buffers
            .is_fruitless_eviction_cached(cache_key)
    );
    assert_eq!(spans.make_room(0, 1), []);
    assert!(
        spans
            .device()
            .raw_uma_heap_buffers
            .is_fruitless_eviction_cached(cache_key)
    );

    for _ in 0..FRAME_WINDOW {
        spans.device().raw_uma_heap_buffers.advance_frame();
    }
    let evicted = spans.make_room(0, 1);
    assert_eq!(evicted, [buffer(1), buffer(2), buffer(3)]);
    let updates = spans.mock.snapshot().resource_heap_updates;
    assert_eq!(
        updates.len(),
        1,
        "all evicted buffers on one heap must be cleared in one batched update"
    );
    let cleared_indices: Vec<u32> = updates[0].1.iter().map(|u| u.index).collect();
    assert_eq!(cleared_indices, [0, 1, 2]);
}

#[test]
fn uav_image_targets_deduplicates_thousands_of_slots_by_resource_and_plane() {
    let mut spans = HeapSpans::new();
    let heap = make_resource_heap(DEVICE, 1024);
    let cpu_start = heap.cpu_start;
    spans.tables.descriptor_heaps.extend([(HEAP, heap)]);
    let Some(dev) = spans.tables.devices.get_mut(&DEVICE) else {
        panic!("missing device");
    };
    for res_id in 0..4u64 {
        let resource_handle = 100 + res_id;
        let start = res_id * 256;
        for slot in start..start + 256 {
            dev.set_cbv_srv_uav_view(
                cpu_start + slot * 32,
                Some(CbvSrvUavDescriptor::Image {
                    resource_handle,
                    access: crate::state::ImageDescriptorAccess::Uav,
                    view: None,
                }),
                false,
            );
        }
    }
    let refreshed = crate::resource_heap_sync::refresh_resource_heap_slots(
        &mut spans.tables,
        DEVICE,
        HEAP,
        false,
        None,
    );
    assert!(refreshed.is_ok());
    let Some(heap) = spans.tables.descriptor_heaps.get(&HEAP) else {
        panic!("missing heap");
    };
    assert_eq!(heap.uav_image_slots.len(), 1024);
    assert_eq!(heap.uav_image_targets().count(), 4);
}

#[test]
fn releasing_heap_and_filling_another_with_same_slot_count_invalidates_eviction_cache() {
    let mut spans = HeapSpans::new();
    let heap_b = 3u64;
    let first_cpu = spans
        .tables
        .descriptor_heaps
        .get(&HEAP)
        .map_or(0, |h| h.cpu_start);
    let mut second = make_resource_heap(DEVICE, 8);
    second.cpu_start = first_cpu + 0x1000;
    second.cpu_end = second.cpu_start + 8 * 32;
    let second_cpu = second.cpu_start;
    spans.tables.descriptor_heaps.extend([(heap_b, second)]);
    let dev = spans.device();
    if dev.raw_uma_heap_buffers.note_heap_bound(heap_b) {
        dev.bump_heap_topology_epoch();
    }
    spans.insert_span(1, 10, 2);
    spans.insert_span(2, 20, 2);
    let bind_view = |spans: &mut HeapSpans, heap: u64, cpu: u64, page: u64| {
        spans
            .device()
            .set_cbv_srv_uav_view(cpu, Some(descriptor(page_va(page), PAGE)), false);
        assert!(
            crate::resource_heap_sync::refresh_resource_heap_slots(
                &mut spans.tables,
                DEVICE,
                heap,
                false,
                None,
            )
            .is_ok()
        );
    };
    bind_view(&mut spans, HEAP, first_cpu, 10);
    bind_view(&mut spans, heap_b, second_cpu, 20);

    assert_eq!(spans.make_room(0, 1), []);
    let key_before = super::eviction_cache_key(&spans.tables, DEVICE)
        .unwrap_or_else(|| panic!("expected cache key"));
    assert!(
        spans
            .device()
            .raw_uma_heap_buffers
            .is_fruitless_eviction_cached(key_before)
    );

    let removed = crate::release::remove_com_object(
        &mut spans.tables,
        uvr_bridge_abi::ComInterfaceId::D3D12DescriptorHeap.as_u32(),
        HEAP,
    );
    assert!(removed.cleanup.is_none());
    assert!(!spans.tables.descriptor_heaps.contains_key(&HEAP));
    bind_view(&mut spans, heap_b, second_cpu + 32, 20);

    let key_after = super::eviction_cache_key(&spans.tables, DEVICE)
        .unwrap_or_else(|| panic!("expected cache key after topology change"));
    assert_ne!(key_before, key_after);
    assert_eq!(spans.make_room(0, 1), [buffer(1)]);
}
