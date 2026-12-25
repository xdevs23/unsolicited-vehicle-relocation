// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::BufferHandle;

use super::WrittenResources;
use crate::buffer_dirty_track::BufferSyncCommits;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, commit_uma_buffer_sync};
use crate::state::{DeviceState, ObjectTables};

const DEVICE: u64 = 1;

fn buffer(raw: u64) -> BufferHandle {
    BufferHandle::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN))
}

#[test]
fn thousands_of_repeated_possible_writes_collapse_to_one_entry_per_buffer() {
    const BUFFERS: u64 = 5;
    const WRITES_PER_BUFFER: u64 = 1_000;
    let mut written = WrittenResources::default();
    for _ in 0..WRITES_PER_BUFFER {
        for raw in 1..=BUFFERS {
            written.push_possible_buffer_range(buffer(raw), 0, 519 * BUFFER_SYNC_PAGE_SIZE);
        }
    }
    let translated = written.into_translated(Vec::new(), 0, false);
    let expected: Vec<_> = (1..=BUFFERS)
        .map(|raw| (buffer(raw), vec![(0, 519)]))
        .collect();
    assert_eq!(translated.possibly_written_buffer_pages, expected);

    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let mut dev = DeviceState::new(None, None);
    dev.buffer_refcounts
        .extend((1..=BUFFERS).map(|raw| (buffer(raw), 1)));
    tables.devices.extend([(DEVICE, dev)]);
    let commits = BufferSyncCommits {
        possibly_gpu_written: translated.possibly_written_buffer_pages,
        ..BufferSyncCommits::default()
    };
    commit_uma_buffer_sync(&mut tables, DEVICE, &commits);
    assert_eq!(tables.devices[&DEVICE].gpu_write_seq, BUFFERS);
}

#[test]
fn interleaved_possible_writes_never_reorder_earlier_pages_past_another_buffer() {
    let mut written = WrittenResources::default();
    written.push_possible_buffer_range(buffer(1), 0, BUFFER_SYNC_PAGE_SIZE);
    written.push_possible_buffer_range(buffer(2), 0, BUFFER_SYNC_PAGE_SIZE);
    written.push_possible_buffer_range(
        buffer(1),
        30 * BUFFER_SYNC_PAGE_SIZE,
        BUFFER_SYNC_PAGE_SIZE,
    );
    written.push_possible_buffer_range(buffer(2), 9 * BUFFER_SYNC_PAGE_SIZE, 0);
    let translated = written.into_translated(Vec::new(), 0, false);
    assert_eq!(
        translated.possibly_written_buffer_pages,
        vec![
            (buffer(1), vec![(0, 1)]),
            (buffer(2), vec![(0, 1)]),
            (buffer(1), vec![(30, 31)]),
        ]
    );

    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let mut dev = DeviceState::new(None, None);
    dev.buffer_refcounts
        .extend([(buffer(1), 1), (buffer(2), 1)]);
    tables.devices.extend([(DEVICE, dev)]);
    let commits = BufferSyncCommits {
        possibly_gpu_written: translated.possibly_written_buffer_pages,
        ..BufferSyncCommits::default()
    };
    commit_uma_buffer_sync(&mut tables, DEVICE, &commits);
    let seq_for = |raw: u64, page: u64| {
        tables.devices[&DEVICE].buffer_sync[&buffer(raw)]
            .gpu_diverged_pages
            .iter()
            .find(|r| (r.start_page..r.end_page).contains(&page))
            .map(|r| r.write_seq)
    };
    assert!(seq_for(2, 0) > seq_for(1, 0));
    assert!(seq_for(1, 30) > seq_for(2, 0));
}

#[test]
fn definite_writes_stay_split_wherever_the_stream_switches_buffers() {
    let mut written = WrittenResources::default();
    for (raw, page) in [(1, 0), (1, 1), (2, 0), (1, 5)] {
        written.push_buffer_range(buffer(raw), page * BUFFER_SYNC_PAGE_SIZE, 1);
    }
    let translated = written.into_translated(Vec::new(), 0, false);
    assert_eq!(
        translated.written_buffer_pages,
        [
            (buffer(1), vec![(0, 2)]),
            (buffer(2), vec![(0, 1)]),
            (buffer(1), vec![(5, 6)]),
        ]
    );
}

#[test]
fn resource_heap_uav_flush_orders_heaps_and_slots_deterministically() {
    use uvr_gfx_core::{ContentDigest, DrawVariantKey};

    use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12DescriptorHeapDesc};
    use crate::raw_uma_heap_buffers::RawUmaHeapSpan;
    use crate::state::{CbvSrvUavDescriptor, DescriptorHeapState, RootBindingView};
    use crate::tests_buffer_element::raw_element;

    let digest = ContentDigest::from_bytes([7; 32]);
    let variant = DrawVariantKey::default();
    let pipe = uvr_gfx_core::PipelineHandle::new(NonZeroU64::MIN);
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let mut dev = DeviceState::new(None, None);
    dev.resolved_pipelines
        .extend([((digest, variant.clone()), pipe)]);
    dev.pipeline_uses_resource_heap.extend([(pipe, true)]);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);

    let heap_handles = [50u64, 10, 40, 20, 30];
    let slot_indices = [9u32, 2, 7, 1];
    let mut next_buf = 1u64;
    let mut expected_by_key = Vec::new();
    for &heap_h in &heap_handles {
        let mut heap = DescriptorHeapState::new(
            DEVICE,
            D3D12DescriptorHeapDesc {
                heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 16,
                flags: 1,
                node_mask: 0,
            },
            0x1000 * heap_h,
            0x1000 * heap_h + 512,
            0x1000 * heap_h,
            None,
        );
        for &slot in &slot_indices {
            let va = 0x1000_0000 + next_buf * BUFFER_SYNC_PAGE_SIZE;
            let buf = buffer(next_buf);
            next_buf += 1;
            assert!(dev.raw_uma_heap_buffers.try_insert_with_kind(
                RawUmaHeapSpan {
                    base_va: va,
                    byte_size: BUFFER_SYNC_PAGE_SIZE,
                    buffer: buf,
                },
                true,
            ));
            heap.decoded_guest_slots.extend([(
                slot,
                CbvSrvUavDescriptor::RawUmaBuffer {
                    gpu_va: va,
                    size: BUFFER_SYNC_PAGE_SIZE,
                    is_uav: true,
                    element: raw_element(0),
                },
            )]);
            heap.uav_buffer_slots.extend([slot]);
            expected_by_key.push(((heap_h, slot), (buf, vec![(0, 1)])));
        }
        tables.descriptor_heaps.extend([(heap_h, heap)]);
    }
    tables.devices.extend([(DEVICE, dev)]);
    expected_by_key.sort_unstable_by_key(|&(key, _)| key);
    let expected: Vec<_> = expected_by_key
        .into_iter()
        .map(|(_, entry)| entry)
        .collect();

    for _ in 0..20 {
        let mut written = WrittenResources::default();
        for &heap_h in &heap_handles {
            let bindings = RootBindingView {
                pipeline_digest: digest,
                variant: &variant,
                pso_root_layout: None,
                root_views: &[],
                root_tables: &[],
                root_signature: None,
                bound_resource_heap: Some(heap_h),
            };
            written.record_resource_heap(&tables, DEVICE, bindings);
        }
        written.flush_resource_heap_uav_writes(&tables, DEVICE);
        let translated = written.into_translated(Vec::new(), 0, false);
        assert_eq!(translated.possibly_written_buffer_pages, expected);
    }
}
