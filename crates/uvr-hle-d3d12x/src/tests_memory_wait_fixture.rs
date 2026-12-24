// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, PresentSurfaceProviderConsumer,
    QueueRole, RecordedGpuOp, SubmissionTicket,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject, DxMetricKind,
    TelemetryConsumer, TelemetrySink,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandQueueDesc, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::tests::mock_gfx::{
    MockGpuHandle, MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider, TicketWaitMode,
};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_async_graphics_defer::fixture::{
    CountingTelemetrySink, ScriptedAsyncResolverFactory, ScriptedAsyncResolverState,
};

pub(crate) const GREATER_EQUAL: u64 = 7;

#[derive(Clone, Copy)]
pub(crate) enum ListOp {
    Dispatch(u32),
    Write32(u64, u64),
    Write64(u64, u64),
    Wait32(u64, u64, u64),
    Wait64(u64, u64, u64),
}

pub(crate) struct MemoryWaitRig {
    pub(crate) module: D3D12XModule,
    pub(crate) mock: MockGpuHandle,
    pub(crate) resolver: Arc<ScriptedAsyncResolverState>,
    pub(crate) sink: Arc<CountingTelemetrySink>,
    pub(crate) dev: CreatedComObject,
    pso: CreatedComObject,
}

impl MemoryWaitRig {
    pub(crate) fn with_unfinished_gpu() -> Self {
        let mut state = MockGpuState::new();
        state.ticket_wait_mode = TicketWaitMode::Deferred;
        Self::with_gpu_state(state)
    }

    pub(crate) fn with_instant_gpu() -> Self {
        let mut state = MockGpuState::new();
        state.completed_point = u64::MAX;
        Self::with_gpu_state(state)
    }

    fn with_gpu_state(state: MockGpuState) -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::with_state(state);
        let resolver = ScriptedAsyncResolverState::new();
        let sink = CountingTelemetrySink::new();
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
        module.attach_pipeline_resolver_factory(Arc::new(ScriptedAsyncResolverFactory(
            Arc::clone(&resolver),
        )));
        module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let cs = make_dummy_dxbc(&[(b"SHEX", b"memory_wait_cs")]);
        let desc = D3D12ComputePipelineStateDescRaw {
            cs: bytecode_ref(&cs),
            ..D3D12ComputePipelineStateDescRaw::default()
        };
        let mut out = 0u64;
        let pso = create_com_obj(
            &module,
            dev,
            11,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        );
        Self {
            module,
            mock,
            resolver,
            sink,
            dev,
            pso,
        }
    }

    pub(crate) fn queue(&self, queue_type: u32) -> CreatedComObject {
        let desc = D3D12CommandQueueDesc {
            queue_type,
            ..D3D12CommandQueueDesc::default()
        };
        let mut out = 0u64;
        create_com_obj(
            &self.module,
            self.dev,
            8,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        )
    }

    pub(crate) fn fence(&self) -> CreatedComObject {
        let mut out = 0u64;
        create_com_obj(
            &self.module,
            self.dev,
            36,
            &[0, 0, 0, ptr_u64(&raw mut out)],
        )
    }

    pub(crate) fn open_list(&self) -> CreatedComObject {
        let mut out = 0u64;
        let alloc = create_com_obj(&self.module, self.dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, self.pso.handle);
        create_com_obj(
            &self.module,
            self.dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_p),
                ptr_u64(&raw const pso_p),
                0,
                ptr_u64(&raw mut out),
            ],
        )
    }

    pub(crate) fn record(&self, ops: &[ListOp]) -> CreatedComObject {
        let list = self.open_list();
        for &op in ops {
            match op {
                ListOp::Dispatch(groups) => {
                    ok_slot(&self.module, list, 14, &[u64::from(groups), 1, 1]);
                }
                ListOp::Write32(address, value) => {
                    ok_slot(&self.module, list, 71, &[address, value]);
                }
                ListOp::Write64(address, value) => {
                    ok_slot(&self.module, list, 72, &[address, value, 0, 0]);
                }
                ListOp::Wait32(address, compare, value) => {
                    ok_slot(&self.module, list, 73, &[address, compare, value]);
                }
                ListOp::Wait64(address, compare, value) => {
                    ok_slot(&self.module, list, 74, &[address, compare, value]);
                }
            }
        }
        ok_slot(&self.module, list, 9, &[]);
        list
    }

    pub(crate) fn execute(&self, queue: CreatedComObject, live_guest_mem: bool, ops: &[ListOp]) {
        assert_eq!(
            self.execute_result(queue, live_guest_mem, ops),
            HRESULT_S_OK
        );
    }

    pub(crate) fn execute_result(
        &self,
        queue: CreatedComObject,
        live_guest_mem: bool,
        ops: &[ListOp],
    ) -> u64 {
        let list = self.record(ops);
        let list_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, list.handle);
        let lists = [ptr_u64(&raw const list_p)];
        let ctx = ComInvokeContext {
            has_host_allocator: live_guest_mem,
            ..ComInvokeContext::default()
        };
        let ComInvokeOutcome::Completed(done) = self.module.invoke_com_with_context(
            queue.iface_id,
            queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
            ctx,
        ) else {
            panic!("expected ExecuteCommandLists to complete");
        };
        done.return_value
    }

    pub(crate) fn signal(&self, queue: CreatedComObject, fence: CreatedComObject, value: u64) {
        let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        ok_slot(
            &self.module,
            queue,
            14,
            &[ptr_u64(&raw const fence_p), value],
        );
    }

    pub(crate) fn wait(&self, queue: CreatedComObject, fence: CreatedComObject, value: u64) {
        let fence_p = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
        ok_slot(
            &self.module,
            queue,
            15,
            &[ptr_u64(&raw const fence_p), value],
        );
    }

    pub(crate) fn fence_value(&self, fence: CreatedComObject) -> u64 {
        self.module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value
    }

    pub(crate) fn present(&self, queue: CreatedComObject) -> u64 {
        self.module
            .invoke_com(queue.iface_id, queue.handle, 32, &[0, 0])
            .return_value
    }

    pub(crate) fn drain_fence(&self, queue: CreatedComObject) {
        let fence = self.fence();
        self.signal(queue, fence, 1);
        ok_slot(&self.module, fence, 9, &[1, 0]);
        self.module.release_com(fence.iface_id, fence.handle);
    }

    pub(crate) fn wait_submits(&self, min_submits: u64) {
        self.sink.wait_for_total(DxMetricKind::Submit, min_submits);
    }

    pub(crate) fn wait_presents(&self, min_presents: u64) {
        self.sink
            .wait_for_total(DxMetricKind::Present, min_presents);
    }

    pub(crate) fn submitted_dispatches(&self) -> Vec<u32> {
        self.mock
            .snapshot()
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::Dispatch(dispatch) => Some(dispatch.group_x),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn submitted_waits(&self) -> Vec<Vec<(QueueRole, u64)>> {
        self.mock
            .snapshot()
            .submitted_waits
            .iter()
            .map(|waits| {
                waits
                    .iter()
                    .map(|&SubmissionTicket { role, point }| (role, point.get()))
                    .collect()
            })
            .collect()
    }
}

pub(crate) fn placed_buffer(rig: &MemoryWaitRig, gpu_va: u64, size: u64) -> CreatedComObject {
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let mut out = 0u64;
    create_com_obj(
        &rig.module,
        rig.dev,
        133,
        &[
            gpu_va,
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

pub(crate) fn guest_buf_filled(len: usize, fill: u8) -> GuestBuffer {
    let Ok(buf) = GuestBuffer::new_zeroed(len) else {
        panic!("GuestBuffer allocation failed");
    };
    assert!(buf.write_at(0, &vec![fill; len]));
    buf
}

pub(crate) fn execute_recorded_list(
    rig: &MemoryWaitRig,
    queue: CreatedComObject,
    list: CreatedComObject,
    live_guest_mem: bool,
) {
    ok_slot(&rig.module, list, 9, &[]);
    let list_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, list.handle);
    let lists = [ptr_u64(&raw const list_p)];
    let ctx = ComInvokeContext {
        has_host_allocator: live_guest_mem,
        ..ComInvokeContext::default()
    };
    let ComInvokeOutcome::Completed(done) = rig.module.invoke_com_with_context(
        queue.iface_id,
        queue.handle,
        10,
        &[1, ptr_u64(lists.as_ptr())],
        ctx,
    ) else {
        panic!("expected ExecuteCommandLists to complete");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
}
