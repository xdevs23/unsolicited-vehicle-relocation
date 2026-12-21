// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use uvr_gfx_core::{BufferHandle, DeviceOpenRequest, GlobalVaTableEntry, GraphicsBackend};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use super::decode_packed_table;
use super::fixture::{
    execute_dispatch, find_set5_binding, register_uma_buffer, setup_dispatch_fixture,
    split_u64_dwords,
};
use crate::error::HRESULT_S_OK;
use crate::fast_views::FastTableViews;
use crate::global_va_table::{
    GlobalVaSpan, GlobalVaSpanPriority, normalize_global_va_spans, overlay_staging_spans_onto_base,
};
use crate::resource_image::release_buffer_ref;
use crate::state::{DeviceState, ObjectTables, UmaStagingSlot, UmaStagingSlotState};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::uma_staging_pool::install_uma_staging_buffer;
use crate::va_map::{GpuVaEntry, GpuVaMap};

fn assert_overlay_matches_full(va_spans: &[GlobalVaSpan], staging_spans: &[GlobalVaSpan]) {
    let mut combined = Vec::with_capacity(va_spans.len() + staging_spans.len());
    combined.extend_from_slice(va_spans);
    combined.extend_from_slice(staging_spans);
    let expected = normalize_global_va_spans(&combined);
    let base = normalize_global_va_spans(va_spans);
    let actual =
        overlay_staging_spans_onto_base(&base, staging_spans).unwrap_or_else(|| base.clone());
    assert_eq!(actual, expected);
}

const fn va_span(
    guest_start: u64,
    guest_end: u64,
    host_delta: u64,
    is_committed: bool,
    resource_handle: u64,
) -> GlobalVaSpan {
    GlobalVaSpan {
        guest_start,
        guest_end,
        host_delta,
        priority: GlobalVaSpanPriority::VaMap {
            is_committed,
            base_va: guest_start,
            resource_handle,
        },
    }
}

const fn staging_span(guest_start: u64, guest_end: u64, host_delta: u64, tier: u8) -> GlobalVaSpan {
    GlobalVaSpan {
        guest_start,
        guest_end,
        host_delta,
        priority: GlobalVaSpanPriority::Staging(tier),
    }
}

#[test]
fn overlay_matches_full_normalize_on_overlaps_gaps_coalescing_and_clipped_tiers() {
    let va_spans = [
        va_span(0x1000, 0x1008, 0x4000, true, 1),
        va_span(0x1008, 0x1010, 0x8000, true, 2),
        va_span(0x1012, 0x1020, 0x8000, true, 3),
        va_span(0x1024, 0x1040, 0xC000, false, 4),
        va_span(0x1030, 0x1050, 0xD000, false, 5),
        va_span(0x2000, 0x2100, 0x5000, true, 6),
    ];
    let staging_spans = [
        staging_span(0x1006, 0x1012, 0x9000, 3),
        staging_span(0x101E, 0x1022, 0x9100, 3),
        staging_span(0x1020, 0x1024, 0x9200, 2),
        staging_span(0x1000, 0x1080, 0x9300, 1),
        staging_span(0x1F00, 0x2000, 0x5000, 2),
        staging_span(0x2100, 0x2200, 0x5000, 1),
        staging_span(0x3000, 0x3002, 0x1000, 3),
        staging_span(0x3100, 0x3200, 0x1001, 3),
    ];

    assert_overlay_matches_full(&va_spans, &staging_spans);
    let base = normalize_global_va_spans(&va_spans);
    let Some(merged) = overlay_staging_spans_onto_base(&base, &staging_spans) else {
        panic!("expected staging spans to produce merged table");
    };
    assert!(merged.contains(&GlobalVaTableEntry::new(0x1F00, 0x2200, 0x5000)));
    assert!(merged.contains(&GlobalVaTableEntry::new(0x1020, 0x1024, 0x9200)));

    let fully_covered = [staging_span(0x2010, 0x20F0, 0x7000, 3)];
    assert_eq!(overlay_staging_spans_onto_base(&base, &fully_covered), None);
    assert_overlay_matches_full(&va_spans, &fully_covered);
}

#[test]
fn overlay_matches_full_normalize_across_deterministic_fuzz_matrix() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for seed in 0..64u64 {
        let mut va_spans = Vec::new();
        let va_count = usize::try_from((next_u64() % 12) + 1).unwrap_or(1);
        for idx in 0..va_count {
            let start = 0x10_0000 + (next_u64() % 48) * 2;
            let len = (next_u64() % 24) + 1;
            let delta = (next_u64() % 6) * 4 + u64::from((next_u64() % 9) == 0);
            va_spans.push(GlobalVaSpan {
                guest_start: start,
                guest_end: start + len,
                host_delta: delta,
                priority: GlobalVaSpanPriority::VaMap {
                    is_committed: (next_u64() & 1) == 0,
                    base_va: start,
                    resource_handle: seed * 100 + u64::try_from(idx).unwrap_or(0),
                },
            });
        }

        let mut staging_spans = Vec::new();
        let st_count = usize::try_from(next_u64() % 16).unwrap_or(0);
        for _ in 0..st_count {
            let start = 0x10_0000 + (next_u64() % 56) * 2;
            let len = (next_u64() % 28) + 1;
            let delta = (next_u64() % 6) * 4 + u64::from((next_u64() % 9) == 0);
            let tier = u8::try_from((next_u64() % 3) + 1).unwrap_or(1);
            staging_spans.push(GlobalVaSpan {
                guest_start: start,
                guest_end: start + len,
                host_delta: delta,
                priority: GlobalVaSpanPriority::Staging(tier),
            });
        }

        assert_overlay_matches_full(&va_spans, &staging_spans);
    }
}

#[test]
fn bda_queries_are_cached_per_buffer_across_repeated_submits_and_evicted_on_destroy() {
    let f = setup_dispatch_fixture(false);
    let Ok(backing) = GuestBuffer::new_zeroed(196_608) else {
        panic!("backing alloc failed");
    };
    let raw_offset = 73_728usize;
    assert!(backing.write_at(0, &0x1122_3344u32.to_le_bytes()));
    assert!(backing.write_at(4096, &0x5566_7788u32.to_le_bytes()));
    assert!(backing.write_at(raw_offset, &0x99AA_BBCCu32.to_le_bytes()));

    let va1 = backing.addr();
    let va2 = va1 + 4096;
    let raw_va = va1 + 73_728u64;
    let res1 = register_uma_buffer(&f.module, f.dev, va1, 4096);
    let res2 = register_uma_buffer(&f.module, f.dev, va2, 4096);
    let [a0, a1] = split_u64_dwords(va1);
    let [u0, u1] = split_u64_dwords(raw_va);

    for _ in 0..4 {
        assert_eq!(execute_dispatch(&f, true, &[a0, a1, u0, u1]), HRESULT_S_OK);
        let point = f.gpu_state.snapshot().next_point;
        f.gpu_state.set_completed_point(point);
    }

    let snap = f.gpu_state.snapshot();
    let mut query_counts: HashMap<BufferHandle, usize> = HashMap::new();
    for &handle in &snap.bda_query_handles {
        *query_counts.entry(handle).or_insert(0) += 1;
    }
    assert!(query_counts.len() >= 3);
    for (handle, count) in &query_counts {
        assert_eq!(
            *count, 1,
            "buffer {handle:?} BDA queried {count} times across repeated submits"
        );
    }

    f.module.release_com(res2.iface_id, res2.handle);

    let uploads_before = f.gpu_state.snapshot().uploads.len();
    assert_eq!(execute_dispatch(&f, true, &[a0, a1]), HRESULT_S_OK);
    let snap_after = f.gpu_state.snapshot();
    let Some((table_buf, _, _)) = find_set5_binding(&snap_after.submitted_ops) else {
        panic!("expected set 5 binding after va_map removal");
    };
    let Some((_, _, packed)) = snap_after.uploads[uploads_before..]
        .iter()
        .find(|(buf, _, _)| *buf == table_buf)
    else {
        panic!("va_map removal must invalidate cached base and upload updated table");
    };
    let (count, entries) = decode_packed_table(packed);
    assert_eq!(count, 1);
    assert_eq!(entries[0].guest_start, va1);
    assert!(entries.iter().all(|e| e.guest_start != va2));

    let mut post_counts: HashMap<BufferHandle, usize> = HashMap::new();
    for &handle in &snap_after.bda_query_handles {
        *post_counts.entry(handle).or_insert(0) += 1;
    }
    for (handle, count) in &post_counts {
        assert_eq!(
            *count, 1,
            "surviving buffer {handle:?} BDA must not be re-queried after va_map rebuild"
        );
    }

    f.module.release_com(res1.iface_id, res1.handle);
    f.release_all();
}

#[test]
fn buffer_destruction_and_staging_replacement_evict_bda_cache_entries() {
    let gpu_state = MockGpuHandle::new();
    let backend = MockGraphicsBackend { state: gpu_state };
    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        preferred_device_uuid: None,
        enable_presentation: false,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("open_device failed");
    };
    let buf_shared = BufferHandle::new(NonZeroU64::MIN);
    let buf_staging_old = BufferHandle::new(NonZeroU64::MIN.saturating_add(1));
    let buf_staging_new = BufferHandle::new(NonZeroU64::MIN.saturating_add(2));

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(Some(gpu_dev.clone()), None);
    dev.buffer_refcounts.extend([(buf_shared, 2)]);
    dev.buffer_bda_cache
        .extend([(buf_shared, 0x1000_0000), (buf_staging_old, 0x2000_0000)]);
    dev.uma_staging_slots.push(UmaStagingSlot {
        buffer: buf_staging_old,
        capacity: 4096,
        state: UmaStagingSlotState::Idle,
    });
    assert!(!release_buffer_ref(&mut dev, buf_shared));
    assert!(dev.buffer_bda_cache.contains_key(&buf_shared));
    assert!(release_buffer_ref(&mut dev, buf_shared));
    assert!(!dev.buffer_bda_cache.contains_key(&buf_shared));

    tables.devices.extend([(1u64, dev)]);
    let Ok((active, replaced)) = install_uma_staging_buffer(
        &mut tables,
        1,
        gpu_dev.as_ref(),
        8192,
        Some((buf_staging_new, 8192)),
    ) else {
        panic!("install_uma_staging_buffer failed");
    };
    assert_eq!(active, Some(buf_staging_new));
    assert_eq!(replaced, Some(buf_staging_old));
    let Some(dev) = tables.devices.get_mut(&1) else {
        panic!("missing device state");
    };
    assert!(!dev.buffer_bda_cache.contains_key(&buf_staging_old));
    dev.buffer_bda_cache
        .extend([(buf_staging_new, 0x3000_0000)]);
    dev.destroy_uma_staging();
    assert!(!dev.buffer_bda_cache.contains_key(&buf_staging_new));
}

#[test]
fn va_map_generation_increments_on_every_entry_mutation() {
    let mut map = GpuVaMap::new();
    let g0 = map.generation();
    let b1 = BufferHandle::new(NonZeroU64::MIN);
    let b2 = BufferHandle::new(NonZeroU64::MIN.saturating_add(1));

    assert!(
        map.insert(GpuVaEntry {
            resource_handle: 1,
            buffer: None,
            base_va: 0x10_0000,
            size: 0x1000,
        })
        .is_ok()
    );
    let g1 = map.generation();
    assert_ne!(g1, g0);

    map.set_buffer(0x10_0000, 1, false, b1);
    let g2 = map.generation();
    assert_ne!(g2, g1);

    map.set_buffer(0x10_0000, 1, false, b1);
    assert_eq!(map.generation(), g2);

    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 2,
            buffer: None,
            base_va: 0x20_0000,
            size: 0x1000,
        })
        .is_ok()
    );
    let g3 = map.generation();
    assert_ne!(g3, g2);

    map.set_buffer(0x20_0000, 2, true, b2);
    let g4 = map.generation();
    assert_ne!(g4, g3);

    assert!(map.remove_placed(0x20_0000, 2).is_some());
    let g5 = map.generation();
    assert_ne!(g5, g4);

    assert!(map.remove(0x10_0000).is_some());
    let g6 = map.generation();
    assert_ne!(g6, g5);

    assert!(map.remove(0x10_0000).is_none());
    assert_eq!(map.generation(), g6);
}
