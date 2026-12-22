// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, QueueRole, SubmissionTicket,
};
use uvr_runtime_core::{
    CarrierHost, CarrierHostConsumer, CarrierVmError, ComDispatcher, CreatedComObject, EventLane,
    FenceSignalError, FenceSignalSink, VaReserveMode,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12CommandQueueDesc,
    descriptor_increment_size,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fence_cascade::dispatch_fence_effects;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::CbvSrvUavDescriptor;
use crate::tables_msg::FenceWaitStep;
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_buffer_element::raw_element;
use crate::tests_submit_pipeline::buf_desc;
use crate::tests_uma_image_sync_state::release_all;

fn create_queue_with_type(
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

fn wait_for_fence_at_least(module: &D3D12XModule, fence: CreatedComObject, target: u64) {
    loop {
        if fence_completed_val(module, fence) >= target {
            return;
        }
        match module
            .inner
            .tables
            .poll_or_register_fence_wait(fence.handle, u64::MAX)
        {
            Ok(FenceWaitStep::WaitForNotification { notify }) => {
                if let Err(err) = notify.recv() {
                    panic!("fence notification wait failed: {err}");
                }
            }
            Ok(
                FenceWaitStep::Completed { effects }
                | FenceWaitStep::RetryAfterEffects { effects }
                | FenceWaitStep::WaitGpuTickets { effects, .. },
            ) => {
                dispatch_fence_effects(&module.inner, effects);
            }
            Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
        }
    }
}

#[test]
fn descriptor_table_cache_memoizes_lookups_separates_limits_and_breaks_overlap_ties_deterministically()
 {
    clear_com_vtables();
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let buf_a = dt.committed_resource(dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc(256, 0));
    let buf_b = dt.committed_resource(
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_desc(512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let (heap1, cpu_base, _) = dt.create_heap(
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let (heap2, _, _) = dt.create_heap(
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let gpu_base = dt
        .invoke_com(heap1.iface_id, heap1.handle, 10, &[])
        .return_value;
    let cpu_base2 = dt
        .invoke_com(heap2.iface_id, heap2.handle, 9, &[])
        .return_value;
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let pa = make_proxy(ComInterfaceId::D3D12Resource, buf_a.handle);
    let pb = make_proxy(ComInterfaceId::D3D12Resource, buf_b.handle);
    dt.ok_slot(dev, 18, &[ptr_u64(&raw const pa), 0, cpu_base]);
    dt.ok_slot(dev, 19, &[ptr_u64(&raw const pb), 0, 0, cpu_base + inc]);
    dt.ok_slot(dev, 18, &[ptr_u64(&raw const pb), 0, cpu_base2]);

    if let Some(h2) = dt.tables.descriptor_heaps.get_mut(&heap2.handle) {
        h2.gpu_start = gpu_base;
    }
    let mut cache = DescriptorTableCache::new(&dt.tables, dev.handle);
    let first = cache.get_or_scan(&dt.tables, gpu_base, false, Some(2));
    let second = cache.get_or_scan(&dt.tables, gpu_base, false, Some(2));
    let single_slot = cache.get_or_scan(&dt.tables, gpu_base, false, Some(1));
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(
        first.as_ref(),
        &[
            (
                0,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_a.handle,
                    offset: 0,
                    size: 256,
                    is_uav: false,
                    element: raw_element(0),
                },
            ),
            (
                1,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_b.handle,
                    offset: 0,
                    size: 512,
                    is_uav: true,
                    element: raw_element(0),
                },
            ),
        ]
    );
    assert_eq!(single_slot.len(), 1);
    for obj in [heap2, heap1, buf_b, buf_a, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn cross_queue_wait_before_signal_and_signal_after_wait_order_gpu_tickets() {
    clear_com_vtables();
    let mut mock_init = MockGpuState::new();
    mock_init.ticket_wait_mode = TicketWaitMode::Deferred;
    let mock = MockGpuHandle::with_state(mock_init);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let q_gfx = create_queue_with_type(&module, dev, 0);
    let q_comp = create_queue_with_type(&module, dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let q_idle = create_queue_with_type(&module, dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let mut out = 0u64;
    let fence1 = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let fence2 = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let (alloc_gfx, cmd_gfx) = create_closed_empty_cmd(&module, dev, 0);
    let (alloc_comp, cmd_comp) =
        create_closed_empty_cmd(&module, dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);

    let f1_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence1.handle);
    let f2_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence2.handle);

    ok_slot(&module, q_comp, 15, &[ptr_u64(&raw const f1_proxy), 5]);
    ok_slot(&module, q_idle, 15, &[ptr_u64(&raw const f1_proxy), 5]);

    submit_single_cmd(&module, q_gfx, cmd_gfx);
    ok_slot(&module, q_gfx, 14, &[ptr_u64(&raw const f1_proxy), 5]);

    submit_single_cmd(&module, q_comp, cmd_comp);
    let waits = mock.snapshot().submitted_waits;
    assert_eq!(waits.len(), 2);
    assert_eq!(waits[0], Vec::new());
    assert_eq!(waits[1].len(), 1);
    let expected_ticket: SubmissionTicket = waits[1][0];
    assert_eq!(expected_ticket.role, QueueRole::Graphics);
    assert_eq!(expected_ticket.point.get(), 1);

    ok_slot(&module, q_idle, 14, &[ptr_u64(&raw const f2_proxy), 9]);
    let f2_before = module
        .invoke_com(fence2.iface_id, fence2.handle, 8, &[])
        .return_value;
    assert_eq!(f2_before, 0);

    mock.set_completed_point(expected_ticket.point.get());
    wait_for_fence_at_least(&module, fence1, 5);
    wait_for_fence_at_least(&module, fence2, 9);

    let f2_after = module
        .invoke_com(fence2.iface_id, fence2.handle, 8, &[])
        .return_value;
    assert_eq!(f2_after, 9);

    release_all(
        &module,
        [
            cmd_comp, alloc_comp, cmd_gfx, alloc_gfx, fence2, fence1, q_idle, q_comp, q_gfx, dev,
        ],
    );
    module.shutdown();
}

fn fence_completed_val(module: &D3D12XModule, fence: CreatedComObject) -> u64 {
    module
        .invoke_com(fence.iface_id, fence.handle, 8, &[])
        .return_value
}

fn queue_fence_op(
    module: &D3D12XModule,
    queue: CreatedComObject,
    slot: u16,
    fence: CreatedComObject,
    value: u64,
) {
    let proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    ok_slot(module, queue, slot, &[ptr_u64(&raw const proxy), value]);
}

fn set_role_points(mock: &MockGpuHandle, updates: &[(QueueRole, u64)]) {
    for &(role, point) in updates {
        mock.set_role_completed_point(role, point);
    }
}

#[test]
fn idle_queue_wait_then_signal_defers_until_waited_fence_advances() {
    clear_com_vtables();
    let mock = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend { state: mock }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let q_idle = create_queue_with_type(&module, dev, 0);
    let mut out = 0u64;
    let fence_f = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let fence_g = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);

    queue_fence_op(&module, q_idle, 15, fence_f, 5);
    queue_fence_op(&module, q_idle, 14, fence_g, 9);
    assert_eq!(fence_completed_val(&module, fence_g), 0);

    ok_slot(&module, fence_f, 10, &[4]);
    assert_eq!(fence_completed_val(&module, fence_g), 0);

    ok_slot(&module, fence_f, 10, &[5]);
    assert_eq!(fence_completed_val(&module, fence_g), 9);

    release_all(&module, [fence_g, fence_f, q_idle, dev]);
    module.shutdown();
}

#[test]
fn multi_role_pending_waits_wait_for_both_graphics_and_transfer_queues() {
    clear_com_vtables();
    let mut mock_init = MockGpuState::new();
    mock_init.ticket_wait_mode = TicketWaitMode::Deferred;
    let mock = MockGpuHandle::with_state(mock_init);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock.clone(),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let q_copy = create_queue_with_type(&module, dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let q_gfx = create_queue_with_type(&module, dev, 0);
    let q_idle = create_queue_with_type(&module, dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let mut out = 0u64;
    let f_copy = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let f_gfx = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let f_out = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    let (alloc_copy, cmd_copy) =
        create_closed_empty_cmd(&module, dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let (alloc_gfx, cmd_gfx) = create_closed_empty_cmd(&module, dev, 0);

    submit_single_cmd(&module, q_copy, cmd_copy);
    submit_single_cmd(&module, q_gfx, cmd_gfx);
    queue_fence_op(&module, q_copy, 14, f_copy, 1);
    queue_fence_op(&module, q_gfx, 14, f_gfx, 1);
    queue_fence_op(&module, q_idle, 15, f_copy, 1);
    queue_fence_op(&module, q_idle, 15, f_gfx, 1);
    queue_fence_op(&module, q_idle, 14, f_out, 9);

    assert_eq!(fence_completed_val(&module, f_copy), 0);
    assert_eq!(fence_completed_val(&module, f_gfx), 0);
    assert_eq!(fence_completed_val(&module, f_out), 0);

    set_role_points(&mock, &[(QueueRole::Graphics, 2), (QueueRole::Transfer, 0)]);
    assert_eq!(fence_completed_val(&module, f_gfx), 1);
    assert_eq!(fence_completed_val(&module, f_out), 0);

    set_role_points(&mock, &[(QueueRole::Transfer, 1)]);
    wait_for_fence_at_least(&module, f_copy, 1);
    wait_for_fence_at_least(&module, f_out, 9);
    assert_eq!(fence_completed_val(&module, f_out), 9);

    release_all(
        &module,
        [
            cmd_gfx, alloc_gfx, cmd_copy, alloc_copy, f_out, f_gfx, f_copy, q_idle, q_gfx, q_copy,
            dev,
        ],
    );
    module.shutdown();
}

#[test]
fn fence_signal_sink_advances_fence_wakes_events_and_rejects_unknown_handles() {
    struct RecordingHost {
        signaled: ConsistentCell<Vec<u64>>,
    }

    impl CarrierHost for RecordingHost {
        fn reserve_va(
            &self,
            _base_hint: u64,
            _size: usize,
            _mode: VaReserveMode,
        ) -> Result<u64, CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }

        fn release_va(&self, _base: u64, _size: usize) -> Result<(), CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }

        fn signal_event(
            &self,
            _: EventLane,
            event_handle: NonZeroU64,
        ) -> Result<(), CarrierVmError> {
            self.signaled.modify(|current| {
                let mut next = current.clone();
                next.push(event_handle.get());
                (next, ())
            });
            Ok(())
        }

        fn create_event(
            &self,
            _manual_reset: bool,
            _initial_state: bool,
        ) -> Result<NonZeroU64, CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }

        fn duplicate_handle(&self, _handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }

        fn close_handle(&self, _: EventLane, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }
    }

    clear_com_vtables();
    let host = Arc::new(RecordingHost {
        signaled: ConsistentCell::new(Vec::new()),
    });
    let module = D3D12XModule::new();
    module.attach_carrier_host(Arc::clone(&host) as Arc<dyn CarrierHost>);
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out = 0u64;
    let fence = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);

    assert_eq!(
        module.signal_fence(0xDEAD_BEEF, 7),
        Err(FenceSignalError::UnknownFence {
            handle: 0xDEAD_BEEF
        })
    );

    ok_slot(&module, fence, 9, &[5, 0xABCD]);
    assert_eq!(fence_completed_val(&module, fence), 0);
    assert_eq!(module.signal_fence(fence.handle, 5), Ok(()));
    assert_eq!(fence_completed_val(&module, fence), 5);
    assert_eq!(*host.signaled.read(), vec![0xABCD]);

    release_all(&module, [fence, dev]);
    module.shutdown();
}
