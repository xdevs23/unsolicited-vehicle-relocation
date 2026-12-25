// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BufferHandle, DeviceOpenRequest, GraphicsBackend, GraphicsBackendConsumer, QueueRole,
    SubmissionTicket, TimelinePoint,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use super::{
    commit_submitted_state_on_tables, execute_prepared_submission, flush_prepared_buffers,
};
use uvr_runtime_core::UmaUploadSource;

use crate::D3D12XModule;
use crate::abi::{D3D12_COMMAND_LIST_TYPE_COPY, D3D12CommandQueueDesc};
use crate::fence_cascade::dedup_tickets_by_role;
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_flush::BufferSyncCommits;
use crate::queue_submit_prepare::{GpuSubmission, PreparedExecution};
use crate::state::{CommandQueueState, ObjectMeta, ObjectTables, insert_unique};
use crate::submit_profile::SubmitProfile;
use crate::tables_msg::SubmitCommitInput;
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_uma_image_sync_state::release_all;
use crate::uma_image_stream::{BackgroundImageReport, BackgroundImageUsage};
use crate::uma_upload_metrics::FlushAttribution;

fn make_ticket(role: QueueRole, point: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(point) else {
        panic!("test ticket point must be non-zero");
    };
    SubmissionTicket {
        role,
        point: TimelinePoint::new(nz),
    }
}

fn make_buffer_handle(raw: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("test buffer handle must be non-zero");
    };
    BufferHandle::new(nz)
}

fn create_queue_of_type(
    module: &D3D12XModule,
    dev: CreatedComObject,
    queue_type: u32,
) -> CreatedComObject {
    let desc = D3D12CommandQueueDesc {
        queue_type,
        ..D3D12CommandQueueDesc::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

fn create_closed_empty_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
    list_type: u32,
) -> (CreatedComObject, CreatedComObject) {
    let mut out = 0u64;
    let alloc = create_com_obj(
        module,
        dev,
        9,
        &[u64::from(list_type), 0, ptr_u64(&raw mut out)],
    );
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            u64::from(list_type),
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    ok_slot(module, cmd, 9, &[]);
    (alloc, cmd)
}

fn submit_single_cmd(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    ok_slot(module, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

const fn buffer_flush() -> FlushAttribution {
    FlushAttribution::Source(UmaUploadSource::Buffers)
}

#[test]
fn commit_submitted_state_preserves_newer_same_role_and_added_role_pending_waits() {
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let dev_handle = 1;
    let queue_handle = 2;
    let initial_waits = vec![
        make_ticket(QueueRole::Graphics, 5),
        make_ticket(QueueRole::Transfer, 2),
    ];
    let res = insert_unique(
        &mut tables.command_queues,
        queue_handle,
        CommandQueueState {
            meta: ObjectMeta::default(),
            device_handle: dev_handle,
            desc: D3D12CommandQueueDesc::default(),
            last_ticket: None,
            last_tickets: Vec::new(),
            pending_waits: initial_waits.clone(),
            pending_fence_waits: Vec::new(),
            last_write_seq: 0,
        },
    );
    assert!(res.is_ok());

    if let Some(queue) = tables.command_queues.get_mut(&queue_handle) {
        queue.pending_waits = dedup_tickets_by_role(queue.pending_waits.iter().copied().chain([
            make_ticket(QueueRole::Graphics, 8),
            make_ticket(QueueRole::Compute, 3),
        ]));
    }

    let submitted_ticket = make_ticket(QueueRole::Graphics, 9);
    let destroyed = commit_submitted_state_on_tables(
        &mut tables,
        &SubmitCommitInput {
            queue_handle,
            dev_handle,
            ticket: submitted_ticket,
            consumed_waits: initial_waits,
            active_staging: None,
            digest_commits: Vec::new(),
            unreadable_image_commits: Vec::new(),
            buffer_sync_commits: BufferSyncCommits::default(),
            gpu_written_images: Vec::new(),
            alias_written_images: Vec::new(),
            alias_refreshed_images: Vec::new(),
            gpu_written_buffer_pages: Vec::new(),
            global_va_table_reservations: Vec::new(),
            buffer_stride_table_reservation: None,
            retired_raw_uma_buffers: Vec::new(),
            background_images: BackgroundImageReport::default(),
            page_store: None,
        },
    );
    assert_eq!(destroyed, []);

    let Some(queue) = tables.command_queues.get(&queue_handle) else {
        panic!("missing queue after commit");
    };
    assert_eq!(queue.last_ticket, Some(submitted_ticket));
    assert_eq!(
        queue.pending_waits,
        vec![
            make_ticket(QueueRole::Graphics, 8),
            make_ticket(QueueRole::Compute, 3),
        ]
    );
}

#[test]
fn flush_prepared_buffers_returns_deduped_upload_tickets_by_role() {
    let mut mock_init = MockGpuState::new();
    mock_init.staged_upload_tickets = VecDeque::from([
        Some(make_ticket(QueueRole::Transfer, 4)),
        None,
        Some(make_ticket(QueueRole::Transfer, 9)),
        Some(make_ticket(QueueRole::Compute, 3)),
    ]);
    let mock = MockGpuHandle::with_state(mock_init);
    let backend = MockGraphicsBackend { state: mock };
    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("mock device must open");
    };
    let module = D3D12XModule::new();

    let flush_only = flush_prepared_buffers(
        &module.inner,
        vec![
            (
                Arc::clone(&gpu_dev),
                make_buffer_handle(1),
                0,
                vec![1; 16],
                buffer_flush(),
            ),
            (
                Arc::clone(&gpu_dev),
                make_buffer_handle(2),
                0,
                vec![2; 16],
                buffer_flush(),
            ),
            (
                Arc::clone(&gpu_dev),
                make_buffer_handle(3),
                0,
                vec![3; 16],
                buffer_flush(),
            ),
            (
                Arc::clone(&gpu_dev),
                make_buffer_handle(4),
                0,
                vec![4; 16],
                buffer_flush(),
            ),
        ],
    );
    assert_eq!(
        flush_only.ok(),
        Some(vec![
            make_ticket(QueueRole::Transfer, 9),
            make_ticket(QueueRole::Compute, 3),
        ])
    );
    module.shutdown();
}

fn idle_execution() -> PreparedExecution {
    PreparedExecution {
        active_staging: None,
        obsolete_staging: None,
        flushes: Vec::new(),
        preupload_tickets: Vec::new(),
        digest_commits: Vec::new(),
        unreadable_image_commits: Vec::new(),
        buffer_sync_commits: BufferSyncCommits::default(),
        gpu_written_images: Vec::new(),
        alias_written_images: Vec::new(),
        alias_refreshed_images: Vec::new(),
        gpu_written_buffer_pages: Vec::new(),
        query_value_writes: Vec::new(),
        global_va_table_reservations: Vec::new(),
        obsolete_global_va_buffers: None,
        buffer_stride_table_reservation: None,
        obsolete_buffer_stride_buffer: None,
        obsolete_raw_uma_buffers: None,
        deferred_draws: 0,
        alias_undo: crate::queue_alias_sync::AliasPlanUndo::default(),
        background_images: BackgroundImageReport::default(),
        background_image_staged_bytes: 0,
        submission: None,
    }
}

#[test]
fn execute_prepared_submission_merges_flush_tickets_without_corrupting_consumed_waits() {
    clear_com_vtables();
    let mut mock_init = MockGpuState::new();
    mock_init.ticket_wait_mode = TicketWaitMode::Deferred;
    mock_init.staged_upload_tickets = VecDeque::from([
        Some(make_ticket(QueueRole::Transfer, 10)),
        Some(make_ticket(QueueRole::Transfer, 6)),
    ]);
    let mock = MockGpuHandle::with_state(mock_init);
    let backend = Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    });
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::clone(&backend) as Arc<dyn GraphicsBackend>);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let q_copy = create_queue_of_type(&module, dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let q_gfx = create_queue_of_type(&module, dev, 0);
    let mut out = 0u64;
    let f_copy = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let (alloc_copy, cmd_copy) =
        create_closed_empty_cmd(&module, dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let (alloc_gfx, cmd_gfx) = create_closed_empty_cmd(&module, dev, 0);

    submit_single_cmd(&module, q_copy, cmd_copy);
    submit_single_cmd(&module, q_copy, cmd_copy);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, f_copy.handle);
    ok_slot(&module, q_copy, 14, &[ptr_u64(&raw const fence_proxy), 2]);
    ok_slot(&module, q_gfx, 15, &[ptr_u64(&raw const fence_proxy), 2]);

    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("mock device must open");
    };
    let prepared = PreparedExecution {
        flushes: [5u8, 6]
            .map(|id| {
                let buffer = make_buffer_handle(u64::from(id));
                (
                    Arc::clone(&gpu_dev),
                    buffer,
                    0,
                    vec![id; 16],
                    buffer_flush(),
                )
            })
            .into(),
        submission: Some(GpuSubmission {
            gpu_dev,
            role: QueueRole::Graphics,
            gpu_ops: Vec::new(),
            waits: vec![
                make_ticket(QueueRole::Graphics, 1),
                make_ticket(QueueRole::Transfer, 1),
            ],
        }),
        ..idle_execution()
    };

    let res = execute_prepared_submission(
        &module.inner,
        q_gfx.handle,
        dev.handle,
        prepared,
        &SubmitProfile::default(),
    );
    assert!(res.is_ok());

    submit_single_cmd(&module, q_gfx, cmd_gfx);
    let submitted_waits = mock.snapshot().submitted_waits;
    assert_eq!(submitted_waits.len(), 4);
    assert_eq!(
        submitted_waits[2],
        vec![
            make_ticket(QueueRole::Graphics, 1),
            make_ticket(QueueRole::Transfer, 10),
        ]
    );
    assert_eq!(
        submitted_waits[3],
        vec![make_ticket(QueueRole::Transfer, 2)]
    );

    mock.set_completed_point(u64::MAX);
    release_all(
        &module,
        [
            cmd_gfx, alloc_gfx, cmd_copy, alloc_copy, f_copy, q_gfx, q_copy, dev,
        ],
    );
    module.shutdown();
}

#[test]
fn execute_prepared_submission_merges_preupload_tickets_into_submit_waits() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let backend = Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    });
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::clone(&backend) as Arc<dyn GraphicsBackend>);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let q_gfx = create_queue_of_type(&module, dev, 0);
    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("mock device must open");
    };
    let prepared = PreparedExecution {
        preupload_tickets: vec![make_ticket(QueueRole::Transfer, 14)],
        submission: Some(GpuSubmission {
            gpu_dev,
            role: QueueRole::Graphics,
            gpu_ops: Vec::new(),
            waits: vec![make_ticket(QueueRole::Graphics, 2)],
        }),
        ..idle_execution()
    };

    assert!(
        execute_prepared_submission(
            &module.inner,
            q_gfx.handle,
            dev.handle,
            prepared,
            &SubmitProfile::default()
        )
        .is_ok()
    );
    let submitted_waits = mock.snapshot().submitted_waits;
    assert_eq!(submitted_waits.len(), 1);
    assert_eq!(
        submitted_waits[0],
        vec![
            make_ticket(QueueRole::Graphics, 2),
            make_ticket(QueueRole::Transfer, 14),
        ]
    );

    release_all(&module, [q_gfx, dev]);
    module.shutdown();
}

#[test]
fn a_fast_submit_raises_the_background_image_limit_of_the_next_one() {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::with_state(MockGpuState::new()),
    };
    let Ok(gpu_dev) = backend.open_device(&DeviceOpenRequest {
        enable_presentation: false,
        preferred_device_uuid: None,
        run_pipeline_cache_probe: false,
    }) else {
        panic!("mock device must open");
    };
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let dev_handle = 7u64;
    tables.devices.extend([(
        dev_handle,
        crate::state::DeviceState::new(Some(gpu_dev), None),
    )]);
    let first_limit = tables.devices[&dev_handle].background_images.limit_bytes();
    let mut input = idle_commit_input(dev_handle);
    input.background_images = BackgroundImageReport {
        usage: BackgroundImageUsage {
            admitted_bytes: first_limit,
            has_deferred: true,
        },
        elapsed: Duration::from_micros(1),
    };
    assert_eq!(commit_submitted_state_on_tables(&mut tables, &input), []);
    assert_eq!(
        tables.devices[&dev_handle].background_images.limit_bytes(),
        2 * first_limit
    );
}

fn idle_commit_input(dev_handle: u64) -> SubmitCommitInput {
    SubmitCommitInput {
        queue_handle: 0,
        dev_handle,
        ticket: make_ticket(QueueRole::Graphics, 1),
        consumed_waits: Vec::new(),
        active_staging: None,
        digest_commits: Vec::new(),
        unreadable_image_commits: Vec::new(),
        buffer_sync_commits: BufferSyncCommits::default(),
        gpu_written_images: Vec::new(),
        alias_written_images: Vec::new(),
        alias_refreshed_images: Vec::new(),
        gpu_written_buffer_pages: Vec::new(),
        global_va_table_reservations: Vec::new(),
        buffer_stride_table_reservation: None,
        retired_raw_uma_buffers: Vec::new(),
        background_images: BackgroundImageReport::default(),
        page_store: None,
    }
}
