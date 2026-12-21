// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, QueueRole, SubmissionTicket,
};
use uvr_runtime_core::{
    CarrierHost, CarrierHostConsumer, CarrierVmError, ComDispatcher, CreatedComObject,
    FenceSignalError, FenceSignalSink, VaReserveMode,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12CommandQueueDesc,
    D3D12DescriptorHeapDesc, descriptor_increment_size,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::CbvSrvUavDescriptor;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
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

fn wait_for_fence_at_least(module: &D3D12XModule, fence_handle: u64, target: u64) {
    let mut tables = match module.inner.lock_tables() {
        Ok(g) => g,
        Err(err) => panic!("tables lock poisoned: {err}"),
    };
    loop {
        let Some(fence) = tables.fences.get(&fence_handle) else {
            panic!("missing fence handle");
        };
        if fence.completed_value() >= target {
            return;
        }
        tables = match module.inner.wait_fences(tables) {
            Ok(g) => g,
            Err(err) => panic!("wait_fences failed: {err}"),
        };
    }
}

#[test]
fn descriptor_table_cache_memoizes_lookups_separates_limits_and_breaks_overlap_ties_deterministically()
 {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend { state: mock }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let buf_a = committed_resource(&module, dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc(256, 0));
    let buf_b = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &buf_desc(512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
    );
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let heap1 = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let heap2 = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
    );
    let cpu_base = module
        .invoke_com(heap1.iface_id, heap1.handle, 9, &[])
        .return_value;
    let gpu_base = module
        .invoke_com(heap1.iface_id, heap1.handle, 10, &[])
        .return_value;
    let cpu_base2 = module
        .invoke_com(heap2.iface_id, heap2.handle, 9, &[])
        .return_value;
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let pa = make_proxy(ComInterfaceId::D3D12Resource, buf_a.handle);
    let pb = make_proxy(ComInterfaceId::D3D12Resource, buf_b.handle);
    ok_slot(&module, dev, 18, &[ptr_u64(&raw const pa), 0, cpu_base]);
    ok_slot(
        &module,
        dev,
        19,
        &[ptr_u64(&raw const pb), 0, 0, cpu_base + inc],
    );
    ok_slot(&module, dev, 18, &[ptr_u64(&raw const pb), 0, cpu_base2]);

    let Ok(mut tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    if let Some(h2) = tables.descriptor_heaps.get_mut(&heap2.handle) {
        h2.gpu_start = gpu_base;
    }
    let mut cache = DescriptorTableCache::new(&tables, dev.handle);
    let first = cache.get_or_scan(&tables, gpu_base, false, Some(2));
    let second = cache.get_or_scan(&tables, gpu_base, false, Some(2));
    let single_slot = cache.get_or_scan(&tables, gpu_base, false, Some(1));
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
                    stride: 0,
                },
            ),
            (
                1,
                CbvSrvUavDescriptor::Buffer {
                    resource_handle: buf_b.handle,
                    offset: 0,
                    size: 512,
                    is_uav: true,
                    stride: 0,
                },
            ),
        ]
    );
    assert_eq!(single_slot.len(), 1);
    drop(tables);

    release_all(&module, [heap2, heap1, buf_b, buf_a, dev]);
}

#[test]
fn cross_queue_wait_before_signal_and_signal_after_wait_order_gpu_tickets() {
    clear_com_vtables();
    let mut mock_init = MockGpuState::new();
    mock_init.ticket_wait_mode = TicketWaitMode::Deferred;
    let mock = Arc::new(Mutex::new(mock_init));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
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
    let waits = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard.submitted_waits.clone()
    };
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

    {
        let mut guard = match mock.lock() {
            Ok(g) => g,
            Err(err) => panic!("mock lock poisoned: {err}"),
        };
        guard.completed_point = expected_ticket.point.get();
        guard.wait_cv.notify_all();
    }
    wait_for_fence_at_least(&module, fence1.handle, 5);
    wait_for_fence_at_least(&module, fence2.handle, 9);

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

fn set_role_points(mock: &Arc<Mutex<MockGpuState>>, updates: &[(QueueRole, u64)]) {
    let mut guard = match mock.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock lock poisoned: {err}"),
    };
    guard
        .completed_points_by_role
        .extend(updates.iter().copied());
    guard.wait_cv.notify_all();
}

#[test]
fn idle_queue_wait_then_signal_defers_until_waited_fence_advances() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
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
    let mock = Arc::new(Mutex::new(mock_init));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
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

    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(out_fence) = tables.fences.get(&f_out.handle) else {
            panic!("missing f_out fence");
        };
        assert_eq!(out_fence.pending_signals.len(), 1);
        let tickets = &out_fence.pending_signals[0].tickets;
        assert_eq!(tickets.len(), 2);
        assert!(
            tickets
                .iter()
                .any(|t| t.role == QueueRole::Transfer && t.point.get() == 1)
        );
        assert!(
            tickets
                .iter()
                .any(|t| t.role == QueueRole::Graphics && t.point.get() == 2)
        );
    }

    set_role_points(&mock, &[(QueueRole::Graphics, 2), (QueueRole::Transfer, 0)]);
    assert_eq!(fence_completed_val(&module, f_gfx), 1);
    assert_eq!(fence_completed_val(&module, f_out), 0);

    set_role_points(&mock, &[(QueueRole::Transfer, 1)]);
    wait_for_fence_at_least(&module, f_copy.handle, 1);
    wait_for_fence_at_least(&module, f_out.handle, 9);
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
        signaled: Arc<Mutex<Vec<u64>>>,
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

        fn signal_event(&self, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
            if let Ok(mut guard) = self.signaled.lock() {
                guard.push(event_handle.get());
            }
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

        fn close_handle(&self, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
            Err(CarrierVmError::Unsupported)
        }
    }

    clear_com_vtables();
    let signaled = Arc::new(Mutex::new(Vec::new()));
    let module = D3D12XModule::new();
    module.attach_carrier_host(Arc::new(RecordingHost {
        signaled: Arc::clone(&signaled),
    }));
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
    assert_eq!(signaled.lock().map(|g| g.clone()).ok(), Some(vec![0xABCD]));

    release_all(&module, [fence, dev]);
    module.shutdown();
}
