// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_runtime_core::{PhysicalPageStore, PhysicalPageStoreConsumer};

#[cfg(target_os = "linux")]
use super::{TILE_64K_BYTES, TILE_64K_U64, draw_vertex_buffer_once, invoke_batch_ranges};
#[cfg(target_os = "linux")]
use crate::queue_page_mappings::D3D12PageMappingRangeRaw;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_page_mappings::MockPageStore;
#[cfg(target_os = "linux")]
use crate::tests_uma_image_sync_state::{release_all, setup_sync_harness};

#[cfg(target_os = "linux")]
#[test]
fn copy_page_mappings_uffd_wp_reuploads_and_rearms_only_remapped_tile() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let page_bytes = uvr_guest_mem::os_page_size();
    assert_eq!(TILE_64K_BYTES % page_bytes, 0);
    let os_pages_per_tile = TILE_64K_BYTES / page_bytes;
    let pages = GuardedPages::new(5 * os_pages_per_tile);
    let aligned_va = (pages.addr() + (TILE_64K_U64 - 1)) & !(TILE_64K_U64 - 1);
    let Ok(base_os_page) = usize::try_from(aligned_va - pages.addr()).map(|off| off / page_bytes)
    else {
        panic!("aligned offset overflow");
    };
    for tile in 0..4usize {
        let fill = vec![u8::try_from(0x10 + tile).unwrap_or(0xFF); page_bytes];
        for p in 0..os_pages_per_tile {
            pages.write_page(base_os_page + tile * os_pages_per_tile + p, &fill);
        }
    }

    let total_u64 = 4 * TILE_64K_U64;
    let buf_res = super::super::create_placed_buffer(&hx.module, hx.dev, aligned_va, total_u64);

    draw_vertex_buffer_once(&hx, aligned_va, total_u64);
    let uploads_after_first = hx.mock.snapshot().uploads.len();
    assert!(uploads_after_first > 0);

    draw_vertex_buffer_once(&hx, aligned_va, total_u64);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads_after_first);

    let new_tile = vec![0xE1u8; page_bytes];
    for p in 0..os_pages_per_tile {
        let idx = base_os_page + os_pages_per_tile + p;
        pages.remap_page_fixed(idx);
        pages.write_page(idx, &new_tile);
    }
    invoke_batch_ranges(
        &hx.module,
        hx.queue,
        aligned_va,
        &[
            D3D12PageMappingRangeRaw {
                range_type: 3,
                pool_page_start: 0,
                page_count: 1,
            },
            D3D12PageMappingRangeRaw {
                range_type: 0,
                pool_page_start: 0,
                page_count: 1,
            },
            D3D12PageMappingRangeRaw {
                range_type: 3,
                pool_page_start: 0,
                page_count: 2,
            },
        ],
    );

    draw_vertex_buffer_once(&hx, aligned_va, total_u64);
    let snap_remap = hx.mock.snapshot();
    let remap_uploads = &snap_remap.uploads[uploads_after_first..];
    assert_eq!(remap_uploads.len(), 1);
    assert_eq!(remap_uploads[0].1, TILE_64K_U64);
    assert_eq!(remap_uploads[0].2.len(), TILE_64K_BYTES);
    assert!(remap_uploads[0].2.iter().all(|&b| b == 0xE1));
    let uploads_after_remap = snap_remap.uploads.len();

    draw_vertex_buffer_once(&hx, aligned_va, total_u64);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads_after_remap);

    let mutated = vec![0xF2u8; page_bytes];
    pages.write_page(base_os_page + os_pages_per_tile, &mutated);
    draw_vertex_buffer_once(&hx, aligned_va, total_u64);
    let snap_after_write = hx.mock.snapshot();
    let write_uploads = &snap_after_write.uploads[uploads_after_remap..];
    assert_eq!(write_uploads.len(), 1);
    assert_eq!(write_uploads[0].1, TILE_64K_U64);
    assert_eq!(write_uploads[0].2, mutated);

    release_all(&hx.module, [buf_res]);
    release_all(&hx.module, hx.owned);
    drop(pages);
}
