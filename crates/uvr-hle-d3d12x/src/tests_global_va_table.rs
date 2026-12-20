// SPDX-License-Identifier: MIT

#[path = "tests_global_va_table_fixture.rs"]
mod fixture;
#[path = "tests_global_va_table_pool.rs"]
mod pool_tests;

use std::num::NonZeroU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, GLOBAL_VA_TABLE_ENTRY_BYTES, GLOBAL_VA_TABLE_HEADER_BYTES,
    GlobalVaTableEntry, QueueRole, SubmissionTicket, TimelinePoint,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use self::fixture::{
    find_set5_binding, make_dispatch_op, register_uma_buffer, setup_dispatch_fixture,
    split_u64_dwords,
};
use crate::global_va_table::{
    GlobalVaSpan, GlobalVaSpanPriority, normalize_global_va_spans, pack_global_va_table,
};
use crate::queue_submit_prepare::{
    ExecutionContext, PreparedExecution, prepare_execution_submission,
};
use crate::uma_staging_pool::release_reserved_uma_staging;
use crate::va_map::{GpuVaEntry, GpuVaMap};

fn decode_packed_table(bytes: &[u8]) -> (u32, Vec<GlobalVaTableEntry>) {
    assert!(bytes.len() >= GLOBAL_VA_TABLE_HEADER_BYTES);
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    assert_eq!(&bytes[4..16], &[0u8; 12]);
    let Ok(entry_count) = usize::try_from(count) else {
        panic!("entry count overflow");
    };
    assert_eq!(
        bytes.len(),
        GLOBAL_VA_TABLE_HEADER_BYTES + entry_count * GLOBAL_VA_TABLE_ENTRY_BYTES
    );
    let mut entries = Vec::with_capacity(entry_count);
    for idx in 0..entry_count {
        let base = GLOBAL_VA_TABLE_HEADER_BYTES + idx * GLOBAL_VA_TABLE_ENTRY_BYTES;
        let read_u64 = |off: usize| {
            u64::from_le_bytes([
                bytes[base + off],
                bytes[base + off + 1],
                bytes[base + off + 2],
                bytes[base + off + 3],
                bytes[base + off + 4],
                bytes[base + off + 5],
                bytes[base + off + 6],
                bytes[base + off + 7],
            ])
        };
        assert_eq!(read_u64(24), 0);
        entries.push(GlobalVaTableEntry::new(
            read_u64(0),
            read_u64(8),
            read_u64(16),
        ));
    }
    (count, entries)
}

#[test]
fn normalize_and_pack_global_va_table_sorts_resolves_overlaps_and_round_trips() {
    let va_prio = |handle: u64| GlobalVaSpanPriority::VaMap {
        is_committed: true,
        base_va: 0,
        resource_handle: handle,
    };
    let spans = [
        GlobalVaSpan {
            guest_start: 0x3000,
            guest_end: 0x4000,
            host_delta: 0x2000,
            priority: va_prio(8),
        },
        GlobalVaSpan {
            guest_start: 0x1000,
            guest_end: 0x5000,
            host_delta: 0x1000,
            priority: va_prio(1),
        },
        GlobalVaSpan {
            guest_start: 0x2000,
            guest_end: 0x3000,
            host_delta: 0x8000,
            priority: va_prio(10),
        },
        GlobalVaSpan {
            guest_start: 0x2000,
            guest_end: 0x3000,
            host_delta: 0x4000,
            priority: va_prio(5),
        },
        GlobalVaSpan {
            guest_start: 0x6000,
            guest_end: 0x6002,
            host_delta: 0x1000,
            priority: va_prio(20),
        },
        GlobalVaSpan {
            guest_start: 0x7000,
            guest_end: 0x8000,
            host_delta: 0x1001,
            priority: va_prio(20),
        },
        GlobalVaSpan {
            guest_start: 0x5000,
            guest_end: 0x6000,
            host_delta: 0x1000,
            priority: va_prio(1),
        },
    ];

    let entries = normalize_global_va_spans(&spans);
    assert_eq!(
        entries,
        vec![
            GlobalVaTableEntry::new(0x1000, 0x2000, 0x1000),
            GlobalVaTableEntry::new(0x2000, 0x3000, 0x8000),
            GlobalVaTableEntry::new(0x3000, 0x4000, 0x2000),
            GlobalVaTableEntry::new(0x4000, 0x6000, 0x1000),
        ]
    );
    for pair in entries.windows(2) {
        assert!(pair[0].guest_end <= pair[1].guest_start);
    }

    let Ok(packed) = pack_global_va_table(&entries) else {
        panic!("packing small global VA table must succeed");
    };
    let (count, decoded) = decode_packed_table(&packed);
    assert_eq!(count, 4);
    assert_eq!(decoded, entries);
}

#[test]
fn overlap_priority_matches_va_map_resolve_committed_over_placed_and_base_order() {
    let mut map = GpuVaMap::new();
    let committed_buf = BufferHandle::new(NonZeroU64::MIN);
    let placed_low_buf = BufferHandle::new(NonZeroU64::MIN.saturating_add(1));
    let placed_high_base_buf = BufferHandle::new(NonZeroU64::MIN.saturating_add(2));
    let placed_high_handle_buf = BufferHandle::new(NonZeroU64::MIN.saturating_add(3));

    assert!(
        map.insert(GpuVaEntry {
            resource_handle: 1,
            buffer: Some(committed_buf),
            base_va: 0x10_0000,
            size: 0x1000,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 50,
            buffer: Some(placed_low_buf),
            base_va: 0x10_0000,
            size: 0x3000,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 10,
            buffer: Some(placed_high_base_buf),
            base_va: 0x10_1800,
            size: 0x1000,
        })
        .is_ok()
    );
    assert!(
        map.insert_placed(GpuVaEntry {
            resource_handle: 60,
            buffer: Some(placed_high_handle_buf),
            base_va: 0x10_1800,
            size: 0x0800,
        })
        .is_ok()
    );

    let delta_for = |h: u64| h * 0x1000;
    let mut spans: Vec<GlobalVaSpan> = map
        .all_entries()
        .map(|(entry, is_committed)| GlobalVaSpan {
            guest_start: entry.base_va,
            guest_end: entry.base_va + entry.size,
            host_delta: delta_for(entry.resource_handle),
            priority: GlobalVaSpanPriority::VaMap {
                is_committed,
                base_va: entry.base_va,
                resource_handle: entry.resource_handle,
            },
        })
        .collect();
    spans.push(GlobalVaSpan {
        guest_start: 0x10_0000,
        guest_end: 0x10_4000,
        host_delta: 0x99_0000,
        priority: GlobalVaSpanPriority::Staging(3),
    });

    let entries = normalize_global_va_spans(&spans);
    for probe in [0x10_0400u64, 0x10_1200, 0x10_1A00, 0x10_2200, 0x10_2A00] {
        let Some((resolved, _)) = map.resolve(probe) else {
            panic!("va_map must resolve 0x{probe:x}");
        };
        let Some(matched) = entries
            .iter()
            .find(|e| e.guest_start <= probe && probe < e.guest_end)
        else {
            panic!("normalized table must contain 0x{probe:x}");
        };
        assert_eq!(
            matched.host_delta,
            delta_for(resolved.resource_handle),
            "mismatch at 0x{probe:x}: expected handle {}",
            resolved.resource_handle
        );
    }
    let Some(staging_tail) = entries
        .iter()
        .find(|e| e.guest_start <= 0x10_3400 && 0x10_3400 < e.guest_end)
    else {
        panic!("staging tail outside va_map must be preserved");
    };
    assert_eq!(staging_tail.host_delta, 0x99_0000);
}

fn assert_first_dispatch_table_and_flushes(
    prepared: &PreparedExecution,
    uma_res_va: u64,
    raw_uma_va: u64,
) -> BufferHandle {
    let Some((table_buf, table_off, table_range)) = prepared
        .submission
        .as_ref()
        .and_then(|s| find_set5_binding(&s.gpu_ops))
    else {
        panic!("uses_global_va_table dispatch must bind descriptor set 5");
    };
    assert_eq!(table_off, 0);

    let Some((_, _, _, packed)) = prepared
        .flushes
        .iter()
        .find(|(_, buf, _, _)| *buf == table_buf)
    else {
        panic!("global VA table upload must be scheduled");
    };
    let Ok(packed_len) = u64::try_from(packed.len()) else {
        panic!("packed len overflow");
    };
    assert_eq!(table_range, packed_len);
    let (entry_count, entries) = decode_packed_table(packed);
    assert_eq!(entry_count, 2);
    assert!(entries.iter().any(|e| e.guest_start == uma_res_va));
    assert!(entries.iter().any(|e| e.guest_start == (raw_uma_va & !3)));
    assert!(
        prepared
            .flushes
            .iter()
            .any(|(_, _, _, bytes)| bytes.starts_with(&0xDEAD_BEEFu32.to_le_bytes()))
    );
    assert!(
        prepared
            .flushes
            .iter()
            .any(|(_, _, _, bytes)| bytes.starts_with(&0xCAFE_BABEu32.to_le_bytes()))
    );
    table_buf
}

#[test]
fn bda_enabled_flushes_root_const_va_mirrors_raw_uma_binds_set5_and_caches() {
    let f = setup_dispatch_fixture(false);
    let Ok(uma_res_mem) = GuestBuffer::new_zeroed(4096) else {
        panic!("uma_res_mem alloc failed");
    };
    assert!(uma_res_mem.write_at(0, &0xDEAD_BEEFu32.to_le_bytes()));
    let uma_res_va = uma_res_mem.addr();
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, uma_res_va, 4096),
        0
    );

    let Ok(raw_uma_mem) = GuestBuffer::new_zeroed(256) else {
        panic!("raw_uma_mem alloc failed");
    };
    assert!(raw_uma_mem.write_at(0, &0xCAFE_BABEu32.to_le_bytes()));
    let raw_uma_va = raw_uma_mem.addr();

    let [r0, r1] = split_u64_dwords(uma_res_va);
    let [u0, u1] = split_u64_dwords(raw_uma_va);
    let recorded_ops = vec![make_dispatch_op(f.va_digest, vec![r0, r1, u0, u1])];
    let ctx = ExecutionContext {
        queue_handle: f.queue_handle,
        dev_handle: f.dev_handle,
        role: QueueRole::Compute,
        recorded_ops: &recorded_ops,
        live_guest_mem: true,
    };

    let Ok(prepared) = prepare_execution_submission(&f.module.inner, &ctx) else {
        panic!("prepare_execution_submission must succeed");
    };
    let table_buf = assert_first_dispatch_table_and_flushes(&prepared, uma_res_va, raw_uma_va);

    {
        let Ok(guard) = f.gpu_state.lock() else {
            panic!("gpu_state lock poisoned");
        };
        let bda_count = guard
            .created_buffer_usages
            .iter()
            .filter(|(h, u)| *h != table_buf && u.contains(BufferUsageFlags::DEVICE_ADDRESS))
            .count();
        assert!(bda_count >= 2);
    }

    if let Ok(mut tables) = f.module.inner.lock_tables() {
        let ticket = SubmissionTicket {
            role: QueueRole::Compute,
            point: TimelinePoint::new(NonZeroU64::MIN),
        };
        if let Some(reservation) = &prepared.global_va_table_reservation
            && let Some(dev) = tables.devices.get_mut(&f.dev_handle)
        {
            dev.global_va_table.commit_reservation(reservation, ticket);
        }
        if let Some(staging_buf) = prepared.active_staging {
            release_reserved_uma_staging(&mut tables, f.dev_handle, staging_buf);
        }
    }

    let Ok(second) = prepare_execution_submission(&f.module.inner, &ctx) else {
        panic!("second prepare_execution_submission must succeed");
    };
    assert!(
        !second
            .flushes
            .iter()
            .any(|(_, buf, _, _)| *buf == table_buf)
    );
    assert!(
        second
            .submission
            .as_ref()
            .and_then(|s| find_set5_binding(&s.gpu_ops))
            .is_some()
    );

    let plain_ops = vec![make_dispatch_op(f.plain_digest, vec![r0, r1])];
    let plain_ctx = ExecutionContext {
        queue_handle: f.queue_handle,
        dev_handle: f.dev_handle,
        role: QueueRole::Compute,
        recorded_ops: &plain_ops,
        live_guest_mem: true,
    };
    let Ok(plain) = prepare_execution_submission(&f.module.inner, &plain_ctx) else {
        panic!("plain dispatch prepare must succeed");
    };
    assert_eq!(
        plain
            .submission
            .as_ref()
            .and_then(|s| find_set5_binding(&s.gpu_ops)),
        None
    );

    f.module
        .release_com(ComInterfaceId::D3D12Device as u32, f.dev_handle);
    let Ok(guard) = f.gpu_state.lock() else {
        panic!("gpu_state lock poisoned");
    };
    assert!(guard.destroyed_buffer_handles.contains(&table_buf));
}

#[test]
fn non_bda_device_omits_device_address_flag_and_skips_set5_binding() {
    let f = setup_dispatch_fixture(true);
    let Ok(uma_res_mem) = GuestBuffer::new_zeroed(4096) else {
        panic!("uma_res_mem alloc failed");
    };
    let uma_res_va = uma_res_mem.addr();
    assert_ne!(
        register_uma_buffer(&f.module, f.dev_handle, uma_res_va, 4096),
        0
    );

    let [r0, r1] = split_u64_dwords(uma_res_va);
    let recorded_ops = vec![make_dispatch_op(f.va_digest, vec![r0, r1])];
    let ctx = ExecutionContext {
        queue_handle: f.queue_handle,
        dev_handle: f.dev_handle,
        role: QueueRole::Compute,
        recorded_ops: &recorded_ops,
        live_guest_mem: true,
    };
    let Ok(prepared) = prepare_execution_submission(&f.module.inner, &ctx) else {
        panic!("non-BDA prepare_execution_submission must succeed gracefully");
    };
    assert_eq!(
        prepared
            .submission
            .as_ref()
            .and_then(|s| find_set5_binding(&s.gpu_ops)),
        None
    );
    let Ok(guard) = f.gpu_state.lock() else {
        panic!("gpu_state lock poisoned");
    };
    assert!(
        guard
            .created_buffer_usages
            .iter()
            .all(|(_, u)| !u.contains(BufferUsageFlags::DEVICE_ADDRESS))
    );
}
