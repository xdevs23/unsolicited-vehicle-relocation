// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_hle_xmem::{XMemAddressSpace, XMemModule};
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComDispatcher, DxMetricKind, PhysicalPageStore,
    PhysicalPageStoreConsumer, SymbolKey, TelemetryConsumer, UmaSyncCounter,
};

use super::{TILE_64K_U64, create_placed_buffer, draw_vertex_buffer_once, range_raw};
use crate::error::HRESULT_S_OK;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::ptr_u64;
use crate::tests_pso_metrics::fixtures::RecordingTelemetrySink;
use crate::tests_uma_image_sync_state::{SyncStateHarness, release_all, setup_sync_harness};

const POOL_TILES: u64 = 3;
const RESERVE_PHYSICAL: u64 = 0x2000 | 0x0040_0000;
const PAGE_READWRITE: u64 = 0x04;

fn invoke_xmem(module: &XMemModule, name: &str, args: &[u64]) -> u64 {
    let outcome = module.invoke(&SymbolKey::Name(name.to_owned()), args);
    assert_eq!(outcome.status, ApiStatus::Ok, "{name}");
    outcome.return_value
}

fn copy_from_pool(
    hx: &SyncStateHarness,
    pool_va: u64,
    dst_va: u64,
    ranges: &[D3D12PageMappingRangeRaw],
) {
    let batch = D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: u32::try_from(ranges.len()).unwrap_or(0),
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    };
    let outcome = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(&raw const batch), pool_va, POOL_TILES],
    );
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

#[test]
fn repeating_page_mappings_neither_invalidates_nor_uploads_and_is_counted() {
    let hx = setup_sync_harness(true, None);
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    hx.module.attach_telemetry(Arc::clone(&sink) as _);
    let space = XMemAddressSpace::new();
    let xmem = XMemModule::new(space.clone());
    let store: Arc<dyn PhysicalPageStore> = Arc::new(space);
    hx.module.attach_physical_page_store(Arc::clone(&store));

    let mut count = POOL_TILES;
    let mut pfns = [0u64; 3];
    let allocated = [0, ptr_u64(&raw mut count), ptr_u64(pfns.as_mut_ptr())];
    assert_eq!(
        invoke_xmem(&xmem, "XMemAllocatePhysicalPages", &allocated),
        1
    );
    let reserve = [
        0,
        POOL_TILES * TILE_64K_U64,
        RESERVE_PHYSICAL,
        0,
        PAGE_READWRITE,
    ];
    let pool_va = invoke_xmem(&xmem, "XMemVirtualAlloc", &reserve);
    let dst_va = invoke_xmem(&xmem, "XMemVirtualAlloc", &reserve);
    let map_pool = [pool_va, POOL_TILES, ptr_u64(pfns.as_ptr())];
    assert_eq!(
        invoke_xmem(&xmem, "XMemMapPhysicalPages", &map_pool),
        pool_va
    );
    for (&pfn, fill) in pfns.iter().zip([0x11u8, 0x22, 0x22]) {
        assert!(store.write_pages(&[pfn], 0, &vec![fill; 0x1_0000]).is_ok());
    }

    let total = 2 * TILE_64K_U64;
    copy_from_pool(&hx, pool_va, dst_va, &[range_raw(0, 2)]);
    let buffer = create_placed_buffer(&hx.module, hx.dev, dst_va, total);
    draw_vertex_buffer_once(&hx, dst_va, total);
    let skipped = || {
        sink.count_metric(DxMetricKind::UmaSync(
            UmaSyncCounter::RemapSamePfnSkippedPages,
        ))
    };
    assert_eq!(skipped(), 0);
    let uploads = hx.mock.snapshot().uploads.len();
    assert!(uploads > 0);

    copy_from_pool(&hx, pool_va, dst_va, &[range_raw(0, 2)]);
    draw_vertex_buffer_once(&hx, dst_va, total);
    assert_eq!(skipped(), 2);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads);

    let other_tile_same_bytes = D3D12PageMappingRangeRaw {
        pool_page_start: 2,
        ..range_raw(0, 1)
    };
    copy_from_pool(
        &hx,
        pool_va,
        dst_va,
        &[range_raw(3, 1), other_tile_same_bytes],
    );
    draw_vertex_buffer_once(&hx, dst_va, total);
    assert_eq!(skipped(), 2);
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads);

    copy_from_pool(&hx, pool_va, dst_va, &[range_raw(3, 1), range_raw(0, 1)]);
    draw_vertex_buffer_once(&hx, dst_va, total);
    let snapshot = hx.mock.snapshot();
    assert_eq!(snapshot.uploads.len(), uploads + 1);
    assert_eq!(snapshot.uploads[uploads].1, TILE_64K_U64);
    assert_eq!(snapshot.uploads[uploads].2, vec![0x11u8; 0x1_0000]);

    release_all(&hx.module, [buffer]);
    release_all(&hx.module, hx.owned);
    for va in [dst_va, pool_va] {
        assert_eq!(invoke_xmem(&xmem, "XMemFree", &[va, 0]), 0);
    }
}
