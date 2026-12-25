// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    DeviceOpenRequest, GraphicsBackend, QueueRole, SubmissionTicket, TimelinePoint,
};

use super::super::buffer_handle;
use crate::abi::D3D12CommandQueueDesc;
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::fast_views::FastTableViews;
use crate::global_va_table::sync_global_va_table;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::state::{CommandQueueState, DeviceState, ObjectMeta, ObjectTables};
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend, TicketWaitMode};

const HEAP_VA: u64 = 0x0000_2F80_0000_0000;

fn commit_span(
    tables: &mut ObjectTables,
    base_va: u64,
    pages: u64,
    id: u64,
) -> Vec<uvr_gfx_core::BufferHandle> {
    commit_raw_uma_heap_spans_on_tables(
        tables,
        1,
        RawUmaHeapSpanCommit {
            spans: vec![(
                RawUmaHeapSpan {
                    base_va,
                    byte_size: pages * BUFFER_SYNC_PAGE_SIZE,
                    buffer: buffer_handle(id),
                },
                false,
            )],
            evict_bound_cap: None,
            heap_span_room: None,
        },
    )
}

fn setup_in_flight_device() -> (
    ObjectTables,
    MockGpuHandle,
    Arc<dyn uvr_gfx_core::GraphicsDevice>,
    SubmissionTicket,
) {
    let mut mock_state = MockGpuState::new();
    mock_state.ticket_wait_mode = TicketWaitMode::DeferredHeld;
    let mock = MockGpuHandle::with_state(mock_state);
    let backend = MockGraphicsBackend {
        state: mock.clone(),
    };
    let gpu_dev = backend
        .open_device(&DeviceOpenRequest {
            enable_presentation: false,
            preferred_device_uuid: None,
            run_pipeline_cache_probe: false,
        })
        .unwrap_or_else(|err| panic!("open mock device failed: {err:?}"));
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables
        .devices
        .extend([(1u64, DeviceState::new(Some(Arc::clone(&gpu_dev)), None))]);
    let ticket1 = SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(NonZeroU64::MIN),
    };
    let queue = CommandQueueState {
        meta: ObjectMeta::default(),
        device_handle: 1,
        desc: D3D12CommandQueueDesc::default(),
        last_ticket: Some(ticket1),
        last_tickets: vec![ticket1],
        pending_waits: Vec::new(),
        pending_fence_waits: Vec::new(),
        last_write_seq: 0,
    };
    tables.command_queues.extend([(2u64, queue)]);
    (tables, mock, gpu_dev, ticket1)
}

#[test]
fn retiring_span_without_pending_copy_defers_destroy_while_prior_submit_is_in_flight() {
    let (mut tables, mock, gpu_dev, ticket1) = setup_in_flight_device();

    assert_eq!(commit_span(&mut tables, HEAP_VA, 4, 20), []);
    assert_eq!(commit_span(&mut tables, HEAP_VA, 8, 21), []);
    let (copies, deferred) = tables
        .devices
        .get_mut(&1)
        .unwrap_or_else(|| panic!("dev"))
        .raw_uma_heap_buffers
        .take_pending_span_replacements();
    assert_eq!(copies, []);
    assert_eq!(deferred, vec![buffer_handle(20)]);

    let gva_base = HEAP_VA + 16 * BUFFER_SYNC_PAGE_SIZE;
    assert_eq!(commit_span(&mut tables, gva_base, 4, 30), []);
    if let Some(dev) = tables.devices.get_mut(&1) {
        dev.global_va_table.set_cached_base_entries(0, Vec::new());
        let Ok((reservation, _)) =
            dev.global_va_table
                .reserve_slot(gpu_dev.as_ref(), 0, Some(Vec::new()), 64)
        else {
            panic!("reserve_slot failed");
        };
        dev.global_va_table
            .commit_reservation(&reservation, ticket1);
    }
    assert_eq!(commit_span(&mut tables, gva_base, 8, 31), []);

    let mut flushes = Vec::new();
    let sync_before = sync_global_va_table(
        &mut tables,
        1,
        &[],
        None,
        None,
        &PooledRawUmaBindings::default(),
        &mut flushes,
    )
    .unwrap_or_else(|err| panic!("sync_global_va_table failed: {err:?}"));
    assert!(sync_before.retired_buffers.is_none());

    mock.set_completed_point(1);
    let sync_after = sync_global_va_table(
        &mut tables,
        1,
        &[],
        None,
        None,
        &PooledRawUmaBindings::default(),
        &mut flushes,
    )
    .unwrap_or_else(|err| panic!("sync_global_va_table failed: {err:?}"));
    let drained = sync_after
        .retired_buffers
        .map(|(_, bufs)| bufs)
        .unwrap_or_default();
    assert_eq!(drained, vec![buffer_handle(30)]);
}
