// SPDX-License-Identifier: MIT

#[path = "tests_raw_uma_bindings_audit.rs"]
mod audit_tests;

use std::collections::BTreeSet;
use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, DescriptorResourceRef, QueueRole, RecordedGpuOp,
    SubmissionTicket, TimelinePoint,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use super::*;
use crate::abi::{D3D12IndexBufferView, D3D12VertexBufferView};
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_bound_fixture::{PageAlignedGuestBuffer, uploaded_bytes_at};
use crate::tests_resource_heap_sync::write_cbv_live;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};

const TILE_VA: u64 = 0x0000_2B00_0000_0000;

fn buffer_handle(raw: u64) -> BufferHandle {
    BufferHandle::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN))
}

fn plan(slices: &[(u64, u64)], store: &MockPageStore) -> Vec<(u64, u64)> {
    let mut ranges = with_readability(Some(store), |map| {
        plan_bound_slice_page_ranges(slices, 64 * 1024 * 1024, map)
    })
    .unwrap_or_else(|err| panic!("planning failed: {err:?}"));
    ranges.sort_unstable();
    ranges
}

#[test]
fn small_slices_share_one_tile_and_fall_back_to_exact_pages_when_it_is_not_readable() {
    let store = MockPageStore::new();
    let tile_len = usize::try_from(TILE_BYTES + ROOT_VIEW_WINDOW_BYTES).unwrap_or(0);
    store.set_virtual_range(TILE_VA, vec![0u8; tile_len]);
    let next_tile = TILE_VA + TILE_BYTES;

    let in_tile_steps = (TILE_BYTES - ROOT_VIEW_WINDOW_BYTES) / 256 + 1;
    let sliding_windows: Vec<(u64, u64)> = (0..in_tile_steps)
        .map(|step| (TILE_VA + step * 256, ROOT_VIEW_WINDOW_BYTES))
        .collect();
    assert_eq!(
        plan(&sliding_windows, &store),
        vec![(TILE_VA, TILE_VA + TILE_BYTES)]
    );
    let straddling = (next_tile - 0x4000, ROOT_VIEW_WINDOW_BYTES);
    assert_eq!(
        plan(&[straddling], &store),
        vec![(next_tile - 0x4000, next_tile + 0xC000)]
    );
    assert_eq!(
        plan(
            &[(next_tile + 100, 200), (TILE_VA + 0x1100, 0x2_0000)],
            &store
        ),
        vec![
            (TILE_VA + 0x1000, TILE_VA + 0x2_2000),
            (next_tile, next_tile + 0x1000)
        ]
    );
    assert_eq!(
        plan(&[(next_tile + 0x8000, ROOT_VIEW_WINDOW_BYTES)], &store),
        Vec::new()
    );
}

#[test]
fn misaligned_descriptor_stays_staged_while_the_same_vertex_slice_uses_the_pool() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = RawUmaHeapSpan {
        base_va: TILE_VA,
        byte_size: 0x2_0000,
        buffer: buffer_handle(3),
    };
    assert!(pool.try_insert_with_kind(span, true));
    let misaligned = (TILE_VA + 0x110, 64);
    let aligned = (TILE_VA + 0x200, 64);
    let outside = (TILE_VA + 0x1_FFF0, 64);
    let mut descriptors = BTreeSet::from([misaligned, aligned, outside]);
    let mut streams = BTreeSet::from([misaligned, outside]);
    let mut roots = BTreeSet::from([TILE_VA + 0x100, TILE_VA + 0x110, TILE_VA + 0x1_8000]);

    let pooled =
        PooledRawUmaBindings::take_from(&pool, 256, &mut descriptors, &mut streams, &mut roots);
    assert_eq!(descriptors, BTreeSet::from([misaligned, outside]));
    assert_eq!(streams, BTreeSet::from([outside]));
    assert_eq!(roots, BTreeSet::from([TILE_VA + 0x110, TILE_VA + 0x1_8000]));
    assert_eq!(pooled.descriptors.keys().collect::<Vec<_>>(), [&aligned]);
    assert_eq!(pooled.streams.keys().collect::<Vec<_>>(), [&misaligned]);
    assert_eq!(
        pooled.root_views.keys().collect::<Vec<_>>(),
        [&(TILE_VA + 0x100)]
    );
}

#[test]
fn overlapping_spans_keep_resolving_to_the_first_inserted_one() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = |base_va, byte_size, raw| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer: buffer_handle(raw),
    };
    let base = TILE_VA;
    assert!(pool.try_insert_with_kind(span(base, 0x4000, 1), true));
    assert!(pool.try_insert_with_kind(span(base + 0x3000, 0x3000, 2), true));
    let slice = (base + 0x4100, 0x100);
    assert_eq!(
        pool.resolve(slice.0, slice.1),
        Some((buffer_handle(2), 0x1100))
    );

    assert!(pool.try_insert_with_kind(span(base + 0x2000, 0x8000, 3), true));
    assert!(pool.try_insert_with_kind(span(base + 0x20_000, 0x40_0000, 4), true));
    assert_eq!(
        pool.resolve(slice.0, slice.1),
        Some((buffer_handle(2), 0x1100))
    );
    assert_eq!(
        pool.resolve(base + 0x3000, 0x4000),
        Some((buffer_handle(3), 0x1000))
    );
    let mut touched = Vec::new();
    pool.for_each_overlapping(base + 0x3F00, base + 0x4000, |span| {
        touched.push(span.buffer);
    });
    touched.sort_unstable_by_key(|buffer| buffer.get());
    assert_eq!(touched, [1, 2, 3].map(buffer_handle));
}

struct BoundSceneBinds {
    vertex: (BufferHandle, u64),
    index: (BufferHandle, u64),
    table_cbv: (BufferHandle, u64),
    root_cbv: (BufferHandle, u64),
}

fn last_binds(snap: &MockGpuState) -> BoundSceneBinds {
    let mut vertex = None;
    let mut index = None;
    let mut views = Vec::new();
    for op in &snap.submitted_ops {
        match op {
            RecordedGpuOp::BindVertexBuffers { buffers, .. } => {
                vertex = buffers.first().map(|bind| (bind.buffer, bind.offset));
            }
            RecordedGpuOp::BindIndexBuffer(bind) => index = Some((bind.buffer, bind.offset)),
            RecordedGpuOp::BindDescriptors(bind) => {
                views = bind
                    .writes
                    .iter()
                    .filter_map(|write| match write.resource {
                        DescriptorResourceRef::Buffer {
                            buffer,
                            offset,
                            range,
                        } => Some((range, (buffer, offset))),
                        _ => None,
                    })
                    .collect();
            }
            _ => {}
        }
    }
    let view_with = |range: u64| {
        views
            .iter()
            .find_map(|&(found, bind)| (found == range).then_some(bind))
    };
    let (Some(vertex), Some(index), Some(table_cbv), Some(root_cbv)) = (
        vertex,
        index,
        view_with(512),
        view_with(ROOT_VIEW_WINDOW_BYTES),
    ) else {
        panic!("vertex, index, table and root bindings must all be submitted");
    };
    BoundSceneBinds {
        vertex,
        index,
        table_cbv,
        root_cbv,
    }
}

#[test]
fn bound_raw_slices_upload_once_then_only_mutated_pages_ordered_before_the_next_submit() {
    const PAGE: usize = 4096;
    let h = DrawHarness::new(b"pooled_raw_bindings_vs");
    let heap_mem = GuestBuffer::new_zeroed(4 * 32)
        .unwrap_or_else(|err| panic!("descriptor heap alloc failed: {err}"));
    let (heap, slots_cpu, table_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let memory = PageAlignedGuestBuffer::new(32);
    for page in 0..32usize {
        let fill = u8::try_from(page + 1).unwrap_or(0);
        assert!(memory.write_at(page * PAGE, &[fill; PAGE]));
    }
    let page_va = |page: u64| memory.va() + page * 4096;
    write_cbv_live(&h.module, h.dev, page_va(4), 512, slots_cpu);
    let vbv = D3D12VertexBufferView {
        buffer_location: page_va(0) + 16,
        size_in_bytes: 8192,
        stride_in_bytes: 16,
    };
    let ibv = D3D12IndexBufferView {
        buffer_location: page_va(3) + 6,
        size_in_bytes: 96,
        format: 57,
    };
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 47, &[ptr_u64(&raw const ibv)]);
    ok_slot(&h.module, h.cmd, 36, &[0, table_base]);
    ok_slot(&h.module, h.cmd, 42, &[5, page_va(8)]);
    ok_slot(&h.module, h.cmd, 13, &[6, 1, 0, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let submit = || {
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
        h.mock.snapshot()
    };

    let first = submit();
    let binds = last_binds(&first);
    for (buffer, _) in [binds.vertex, binds.index, binds.table_cbv, binds.root_cbv] {
        assert!(
            first
                .created_buffer_usages
                .iter()
                .any(|&(created, usage)| created == buffer
                    && usage.contains(
                        BufferUsageFlags::VERTEX
                            | BufferUsageFlags::INDEX
                            | BufferUsageFlags::UNIFORM
                            | BufferUsageFlags::STORAGE
                            | BufferUsageFlags::TRANSFER_DST
                    ))
        );
    }
    let bytes = |snap: &MockGpuState, bind: (BufferHandle, u64), len| {
        uploaded_bytes_at(snap, bind.0, bind.1, len)
    };
    assert_eq!(bytes(&first, binds.vertex, PAGE - 16), vec![1; PAGE - 16]);
    assert_eq!(bytes(&first, binds.index, 96), vec![4; 96]);
    assert_eq!(bytes(&first, binds.table_cbv, 512), vec![5; 512]);
    assert_eq!(bytes(&first, binds.root_cbv, PAGE), vec![9; PAGE]);
    assert_eq!(bytes(&first, binds.root_cbv, 16 * PAGE)[15 * PAGE], 24);

    let unchanged = submit();
    assert_eq!(unchanged.uploads.len(), first.uploads.len());
    assert_eq!(unchanged.created_buffers, first.created_buffers);

    let copy_ticket = SubmissionTicket {
        role: QueueRole::Transfer,
        point: TimelinePoint::new(NonZeroU64::new(77).unwrap_or(NonZeroU64::MIN)),
    };
    h.mock.stage_next_upload_with(copy_ticket);
    assert!(memory.write_at(PAGE + 100, &[0xAA; 8]));
    assert!(memory.write_at(4 * PAGE + 64, &[0xBB; 8]));
    let mutated = submit();
    let new_uploads = &mutated.uploads[first.uploads.len()..];
    let uploaded: usize = new_uploads.iter().map(|(_, _, data)| data.len()).sum();
    assert_eq!(uploaded, 2 * PAGE);
    assert!(
        mutated
            .submitted_waits
            .last()
            .is_some_and(|waits| waits.contains(&copy_ticket))
    );
    let rebound = last_binds(&mutated);
    assert_eq!(rebound.vertex, binds.vertex);
    assert_eq!(rebound.table_cbv, binds.table_cbv);
    assert_eq!(
        bytes(&mutated, rebound.vertex, 8192)[PAGE + 84..PAGE + 92],
        [0xAA; 8]
    );
    assert_eq!(bytes(&mutated, rebound.table_cbv, 512)[64..72], [0xBB; 8]);
    assert_eq!(bytes(&mutated, rebound.index, 96), vec![4; 96]);

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}
