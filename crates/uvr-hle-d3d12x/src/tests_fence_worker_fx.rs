// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, QueueRole, SubmissionTicket, TimelinePoint};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::HRESULT_S_OK;
use crate::fence_cascade::{advance_fence_and_cascade, dispatch_fence_effects};
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_com::queue_signal_on_tables;
use crate::tables_msg::FenceWaitStep;
use crate::tests::direct::DirectTables;
use crate::tests::mock_gfx::{MockGpuHandle, MockGpuState, MockGraphicsBackend, TicketWaitMode};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(super) struct FenceTestHarness {
    pub(super) module: D3D12XModule,
    pub(super) mock_state: MockGpuHandle,
    pub(super) dev: CreatedComObject,
    pub(super) alloc: CreatedComObject,
    pub(super) queue: CreatedComObject,
    pub(super) fence: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

impl FenceTestHarness {
    pub(super) fn create_queue(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &self.module,
            self.dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
        );
        self.owned.insert(0, queue);
        queue
    }

    pub(super) fn create_fence(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let fence = create_com_obj(
            &self.module,
            self.dev,
            36,
            &[0, 0, 0, ptr_u64(&raw mut out_slot)],
        );
        self.owned.insert(0, fence);
        fence
    }

    fn create_open_cmd(&mut self) -> CreatedComObject {
        let mut out_slot = 0u64;
        let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, self.alloc.handle);
        let cmd = create_com_obj(
            &self.module,
            self.dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_proxy),
                0,
                0,
                ptr_u64(&raw mut out_slot),
            ],
        );
        self.owned.insert(0, cmd);
        cmd
    }

    fn execute_live_cmd_on(&self, queue: CreatedComObject, cmd: CreatedComObject) {
        let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
        let lists = [ptr_u64(&raw const cmd_proxy)];
        let ctx = ComInvokeContext {
            has_host_allocator: true,
            ..ComInvokeContext::default()
        };
        let outcome = self.module.invoke_com_with_context(
            queue.iface_id,
            queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
            ctx,
        );
        let ComInvokeOutcome::Completed(done) = outcome else {
            panic!("expected Completed outcome from ExecuteCommandLists");
        };
        assert_eq!(done.status, ApiStatus::Ok);
        assert_eq!(done.return_value, HRESULT_S_OK);
    }

    fn ok_invoke(&self, obj: CreatedComObject, slot: u16, args: &[u64]) {
        assert_eq!(
            self.module
                .invoke_com(obj.iface_id, obj.handle, slot, args)
                .return_value,
            HRESULT_S_OK
        );
    }

    pub(super) fn record_write_u32_and_execute(
        &mut self,
        queue: CreatedComObject,
        marker: &AtomicU32,
        value: u64,
    ) {
        let cmd = self.create_open_cmd();
        self.ok_invoke(cmd, 71, &[ptr_u64(marker), value]);
        self.ok_invoke(cmd, 9, &[]);
        self.execute_live_cmd_on(queue, cmd);
    }

    pub(super) fn signal_queue(
        &self,
        queue: CreatedComObject,
        fence: CreatedComObject,
        value: u64,
    ) {
        let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        self.ok_invoke(queue, 14, &[ptr_u64(&raw const fence_proxy), value]);
    }

    pub(super) fn wait_queue(&self, queue: CreatedComObject, fence: CreatedComObject, value: u64) {
        let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        self.ok_invoke(queue, 15, &[ptr_u64(&raw const fence_proxy), value]);
    }

    pub(super) fn fence_completed_value(&self, fence: CreatedComObject) -> u64 {
        self.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
    }

    pub(super) fn wait_for_ticket_wait_and_complete_point(
        &self,
        min_calls: usize,
        completed_point: u64,
    ) {
        self.mock_state.wait_for_wait_ticket_calls(min_calls);
        self.mock_state.set_completed_point(completed_point);
    }

    pub(super) fn release_held_ticket(&self) {
        self.mock_state.release_held_tickets(None);
    }

    pub(super) fn release_all(self) {
        for obj in self.owned {
            self.module.release_com(obj.iface_id, obj.handle);
        }
        self.module.shutdown();
    }
}

pub(super) fn setup_queue_and_fence(
    ticket_wait_mode: TicketWaitMode,
    submit_initial: bool,
) -> FenceTestHarness {
    clear_com_vtables();
    let mut state = MockGpuState::new();
    state.ticket_wait_mode = ticket_wait_mode;
    let mock_state = MockGpuHandle::with_state(state);
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock_state.clone(),
    }));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    if submit_initial {
        assert_eq!(
            module
                .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
                .return_value,
            HRESULT_S_OK
        );
        let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
        let lists = [ptr_u64(&raw const cmd_proxy)];
        assert_eq!(
            module
                .invoke_com(
                    queue.iface_id,
                    queue.handle,
                    10,
                    &[1, ptr_u64(lists.as_ptr())]
                )
                .return_value,
            HRESULT_S_OK
        );
    }
    let fence = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out_slot)]);
    let owned = vec![cmd, alloc, fence, queue, dev];
    FenceTestHarness {
        module,
        mock_state,
        dev,
        alloc,
        queue,
        fence,
        owned,
    }
}

pub(super) fn setup_executed_queue_and_fence(ticket_wait_mode: TicketWaitMode) -> FenceTestHarness {
    setup_queue_and_fence(ticket_wait_mode, true)
}

pub(super) fn wait_for_fence_value(
    module: &D3D12XModule,
    fence: CreatedComObject,
    target: u64,
) -> usize {
    loop {
        if module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
            >= target
        {
            return match module
                .inner
                .tables
                .poll_or_register_fence_wait(fence.handle, target.saturating_add(1))
            {
                Ok(FenceWaitStep::WaitForNotification { .. }) => 0,
                Ok(FenceWaitStep::WaitGpuTickets { tickets, .. }) => tickets.len().max(1),
                Ok(
                    FenceWaitStep::Completed { effects }
                    | FenceWaitStep::RetryAfterEffects { effects },
                ) => {
                    let jobs = effects.worker_jobs.len();
                    dispatch_fence_effects(&module.inner, effects);
                    jobs
                }
                Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
            };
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

pub(super) fn assert_direct_write_value_signal_isolation_and_drain() {
    let mut state = MockGpuState::new();
    state.completed_point = 1;
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::with_state(state),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let q_desc = D3D12CommandQueueDesc::default();
    let mut out = 0u64;
    let queue = dt.create_com_obj(
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let fence = dt.create_com_obj(dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
    if let Some(q) = dt.tables.command_queues.get_mut(&queue.handle) {
        q.last_ticket = Some(SubmissionTicket {
            role: QueueRole::Graphics,
            point: TimelinePoint::new(NonZeroU64::MIN),
        });
        q.last_write_seq = 1;
    }
    let Ok(effects) = queue_signal_on_tables(&mut dt.tables, queue.handle, fence.handle, 1, 0)
    else {
        panic!("queue_signal_on_tables failed");
    };
    assert!(!effects.advanced_any);
    let Some(fence_a) = dt.tables.fences.get(&fence.handle) else {
        panic!("missing fence A");
    };
    assert_eq!(fence_a.pending_signals().len(), 1);
    assert_eq!(fence_a.pending_signals()[0].tickets, Vec::new());

    let done_effects = advance_fence_and_cascade(&mut dt.tables, fence.handle, 1, 1);
    assert!(done_effects.advanced_any);
    let remaining_pending = dt
        .tables
        .fences
        .get(&fence.handle)
        .map_or(usize::MAX, |f| f.pending_signals().len());
    assert_eq!(remaining_pending, 0);
    for obj in [fence, queue, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}
