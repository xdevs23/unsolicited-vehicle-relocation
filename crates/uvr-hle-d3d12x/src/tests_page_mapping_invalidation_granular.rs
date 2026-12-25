// SPDX-License-Identifier: MIT

#[path = "tests_page_mapping_same_pfn.rs"]
mod same_pfn_tests;
#[path = "tests_page_mapping_invalidation_wp.rs"]
mod wp_tests;

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BufferHandle, RecordedGpuOp};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, CreatedComObject, PhysicalPageStore, PhysicalPageStoreConsumer,
};

use super::create_placed_buffer;
use crate::D3D12XModule;
use crate::abi::{D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12VertexBufferView};
use crate::buffer_dirty_track::{ArmedPageSpan, BufferArmedCommit, BufferSyncCommits};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferPageDigestCommit, commit_uma_buffer_sync,
};
use crate::error::HRESULT_S_OK;
use crate::fast_views::FastTableViews;
use crate::queue_page_mappings::{
    D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw, PageMappingEvent, RemappedVaSpans,
    invalidate_remapped_uma_resources_on_tables,
};
use crate::state::{DeviceState, ObjectTables};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_uma_image_sync_state::{
    SyncStateHarness, create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all,
    reset_cmd, setup_sync_harness, take_ops,
};
use crate::va_map::GpuVaEntry;

const TILE_64K_BYTES: usize = 65_536;
const TILE_64K_U64: u64 = 65_536;

fn invoke_batch_ranges(
    module: &D3D12XModule,
    queue: CreatedComObject,
    dst_va: u64,
    ranges: &[D3D12PageMappingRangeRaw],
) {
    let batches = [D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: u32::try_from(ranges.len()).unwrap_or(0),
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];
    let outcome = module.invoke_com(
        queue.iface_id,
        queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 8],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

fn draw_vertex_buffer_once(hx: &SyncStateHarness, buf_va: u64, total_u64: u64) {
    let vbv = [D3D12VertexBufferView {
        buffer_location: buf_va,
        size_in_bytes: u32::try_from(total_u64).unwrap_or(0),
        stride_in_bytes: 16,
    }];
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 48, &[0, 1, ptr_u64(vbv.as_ptr())]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(hx, true), HRESULT_S_OK);
    reset_cmd(hx);
}

fn sample_srv_has_upload(hx: &SyncStateHarness) -> bool {
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(hx, true), HRESULT_S_OK);
    reset_cmd(hx);
    take_ops(&hx.mock)
        .iter()
        .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
}

fn range_raw(range_type: u32, page_count: u32) -> D3D12PageMappingRangeRaw {
    D3D12PageMappingRangeRaw {
        range_type,
        pool_page_start: 0,
        page_count,
    }
}

#[test]
fn remap_uploads_only_changed_tiles_and_unmap_forgets_the_uploaded_bytes() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    let buf_va = 0x0000_6000_0010_0000u64;
    let total_bytes = 4 * TILE_64K_BYTES;
    let total_u64 = 4 * TILE_64K_U64;
    let mut initial_bytes = vec![0u8; total_bytes];
    for tile in 0..4usize {
        let fill = u8::try_from(0x10 + tile).unwrap_or(0xFF);
        initial_bytes[tile * TILE_64K_BYTES..(tile + 1) * TILE_64K_BYTES].fill(fill);
    }
    store.set_virtual_range(buf_va, initial_bytes.clone());
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    let buf_res = create_placed_buffer(&hx.module, hx.dev, buf_va, total_u64);

    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    let snap1 = hx.mock.snapshot();
    let uploads_after_first = snap1.uploads.len();
    assert!(
        snap1
            .uploads
            .iter()
            .any(|(_, off, data)| *off == 0 && data.len() == total_bytes)
    );

    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads_after_first);

    invoke_batch_ranges(&hx.module, hx.queue, buf_va, &[range_raw(3, 4)]);
    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads_after_first);

    let tile1_remap = [range_raw(3, 1), range_raw(0, 1), range_raw(3, 2)];
    invoke_batch_ranges(&hx.module, hx.queue, buf_va, &tile1_remap);
    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    let uploads_after_same = hx.mock.snapshot().uploads.len();
    assert_eq!(uploads_after_same, uploads_after_first);

    let mut updated_bytes = initial_bytes;
    updated_bytes[TILE_64K_BYTES..2 * TILE_64K_BYTES].fill(0xE1);
    store.set_virtual_range(buf_va, updated_bytes);
    invoke_batch_ranges(&hx.module, hx.queue, buf_va, &tile1_remap);
    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    let snap_after = hx.mock.snapshot();
    let new_uploads = &snap_after.uploads[uploads_after_same..];
    assert_eq!(new_uploads.len(), 1);
    assert_eq!(new_uploads[0].1, TILE_64K_U64);
    assert_eq!(new_uploads[0].2.len(), TILE_64K_BYTES);
    assert!(new_uploads[0].2.iter().all(|&b| b == 0xE1));
    let uploads_after_update = snap_after.uploads.len();

    let tile2_unmap = [range_raw(3, 2), range_raw(2, 1), range_raw(3, 1)];
    invoke_batch_ranges(&hx.module, hx.queue, buf_va, &tile2_unmap);
    draw_vertex_buffer_once(&hx, buf_va, total_u64);
    let snap_unmap = hx.mock.snapshot();
    let unmap_uploads = &snap_unmap.uploads[uploads_after_update..];
    assert_eq!(unmap_uploads.len(), 1);
    assert_eq!(unmap_uploads[0].1, 2 * TILE_64K_U64);
    assert_eq!(unmap_uploads[0].2.len(), TILE_64K_BYTES);
    assert!(unmap_uploads[0].2.iter().all(|&b| b == 0x12));

    release_all(&hx.module, [buf_res]);
    release_all(&hx.module, hx.owned);
}

#[test]
fn copy_page_mappings_reuploads_gpu_written_sampled_texture_on_remap() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let tex_region = guest_buf(256 * 1024);
    let tex_va = (tex_region.addr() + 0xFFFFu64) & !0xFFFFu64;
    let src_va = tex_va + TILE_64K_U64;
    let Ok(tex_off) = usize::try_from(tex_va - tex_region.addr()) else {
        panic!("aligned offset overflow");
    };
    assert!(tex_region.write_at(tex_off, &[0x55; 64]));
    assert!(tex_region.write_at(tex_off + TILE_64K_BYTES, &[0x33; 64]));

    let sampled_desc = placed_tex_desc(16, 4, 28, 0x100, 0);
    let tex_res = create_placed_tex(&hx.module, hx.dev, tex_va, &sampled_desc);
    let src_res = create_placed_tex(&hx.module, hx.dev, src_va, &sampled_desc);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_res.handle);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src_res.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );

    ok_slot(
        &hx.module,
        hx.cmd,
        17,
        &[ptr_u64(&raw const tex_proxy), ptr_u64(&raw const src_proxy)],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    reset_cmd(&hx);
    assert!(
        take_ops(&hx.mock)
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
    );

    assert!(!sample_srv_has_upload(&hx));

    assert!(tex_region.write_at(tex_off, &[0xCC; 64]));
    invoke_batch_ranges(
        &hx.module,
        hx.queue,
        tex_va,
        &[D3D12PageMappingRangeRaw {
            range_type: 0,
            pool_page_start: 0,
            page_count: 1,
        }],
    );
    assert!(sample_srv_has_upload(&hx));

    release_all(&hx.module, [src_res, tex_res]);
    release_all(&hx.module, hx.owned);
    drop(tex_region);
}

#[test]
fn copy_page_mappings_preserves_gpu_written_render_target_on_unmap_and_remap() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let tex_region = guest_buf(128 * 1024);
    let tex_va = (tex_region.addr() + 0xFFFFu64) & !0xFFFFu64;
    let Ok(tex_off) = usize::try_from(tex_va - tex_region.addr()) else {
        panic!("aligned offset overflow");
    };
    assert!(tex_region.write_at(tex_off, &[0x55; 64]));

    let rt_desc = placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let tex_res = create_placed_tex(&hx.module, hx.dev, tex_va, &rt_desc);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_res.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const tex_proxy), 0, hx.rtv_h],
    );
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );

    let clear_color = [0.25f32, 0.5, 0.75, 1.0];
    ok_slot(
        &hx.module,
        hx.cmd,
        52,
        &[hx.rtv_h, ptr_u64(clear_color.as_ptr()), 0, 0],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    reset_cmd(&hx);
    assert!(take_ops(&hx.mock).iter().any(|op| matches!(
        op,
        RecordedGpuOp::ClearColorImage(_) | RecordedGpuOp::ClearColorSubresource(_)
    )));
    let orig_rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, hx.rt.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        20,
        &[ptr_u64(&raw const orig_rt_proxy), 0, hx.rtv_h],
    );

    assert!(tex_region.write_at(tex_off, &[0xCC; 64]));
    invoke_batch_ranges(
        &hx.module,
        hx.queue,
        tex_va,
        &[D3D12PageMappingRangeRaw {
            range_type: 2,
            pool_page_start: 0,
            page_count: 1,
        }],
    );
    assert!(!sample_srv_has_upload(&hx));

    invoke_batch_ranges(
        &hx.module,
        hx.queue,
        tex_va,
        &[D3D12PageMappingRangeRaw {
            range_type: 0,
            pool_page_start: 0,
            page_count: 1,
        }],
    );
    assert!(!sample_srv_has_upload(&hx));

    release_all(&hx.module, [tex_res]);
    release_all(&hx.module, hx.owned);
    drop(tex_region);
}

#[test]
fn concurrent_digest_and_armed_commit_skips_remapped_pages_and_preserves_untouched() {
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let Some(nz) = NonZeroU64::new(42) else {
        panic!("non-zero buffer handle required");
    };
    let gpu_buffer = BufferHandle::new(nz);
    let base_va = 0x0000_6000_0020_0000u64;
    let total_bytes = 4 * TILE_64K_U64;
    let total_sync_pages = total_bytes / BUFFER_SYNC_PAGE_SIZE;

    let mut dev = DeviceState::new(None, None);
    dev.buffer_refcounts.extend([(gpu_buffer, 1)]);
    assert!(
        dev.va_map
            .insert_placed(GpuVaEntry {
                resource_handle: 100,
                buffer: Some(gpu_buffer),
                base_va,
                size: total_bytes,
            })
            .is_ok()
    );
    tables.devices.extend([(dev_handle, dev)]);

    let pre_remap_commits = BufferSyncCommits {
        digests: (0..total_sync_pages)
            .map(|page_idx| BufferPageDigestCommit {
                buffer: gpu_buffer,
                dirty_generation: 0,
                remap_seq: 0,
                global_va_write_epoch: 0,
                page_idx,
                digest: [u8::try_from(page_idx & 0xFF).unwrap_or(0); 32],
                uploaded: true,
            })
            .collect(),
        armed: vec![BufferArmedCommit {
            buffer: gpu_buffer,
            dirty_generation: 0,
            start_page: 0,
            end_page: total_sync_pages,
            synced_epoch: 1,
        }],
        unreadable: Vec::new(),
        possibly_gpu_written: Vec::new(),
        used_global_va_table: false,
    };

    let evicted = invalidate_remapped_uma_resources_on_tables(
        &mut tables,
        dev_handle,
        &RemappedVaSpans {
            events: vec![
                PageMappingEvent::Unmapped(base_va + 2 * TILE_64K_U64, base_va + 3 * TILE_64K_U64),
                PageMappingEvent::Mapped(base_va + TILE_64K_U64, base_va + 2 * TILE_64K_U64),
            ],
        },
    );
    assert!(evicted.is_none());

    commit_uma_buffer_sync(&mut tables, dev_handle, &pre_remap_commits);

    let Some(sync) = tables
        .devices
        .get(&dev_handle)
        .and_then(|d| d.buffer_sync.get(&gpu_buffer))
    else {
        panic!("missing buffer sync state");
    };
    assert_eq!(sync.dirty_generation, 0);
    assert_eq!(sync.remap_seq, 1);
    assert_eq!(
        sync.armed_runs.as_slice(),
        &[ArmedPageSpan {
            start_page: 0,
            end_page: total_sync_pages,
            synced_epoch: 1,
        }]
    );
    let remapped_lo = TILE_64K_U64 / BUFFER_SYNC_PAGE_SIZE;
    let remapped_hi = (3 * TILE_64K_U64) / BUFFER_SYNC_PAGE_SIZE;
    for page_idx in 0..total_sync_pages {
        let present = sync.page_digests.shared().contains_key(&page_idx);
        if (remapped_lo..remapped_hi).contains(&page_idx) {
            assert!(!present);
        } else {
            assert!(present);
        }
    }
}
