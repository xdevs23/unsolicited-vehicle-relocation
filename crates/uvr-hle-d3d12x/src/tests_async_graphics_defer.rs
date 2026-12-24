// SPDX-License-Identifier: MIT

#[path = "tests_async_graphics_defer_fixture.rs"]
pub(crate) mod fixture;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    ContentDigest, GraphicsBackendConsumer, PipelineHandle, PipelineResolverFactoryConsumer,
    RecordedGpuOp,
};
use uvr_runtime_core::{
    ComDispatcher, CreatedComObject, DxMetricKind, TelemetryConsumer, TelemetrySink,
};

use self::fixture::{
    CountingTelemetrySink, ScriptedAsyncResolverFactory, ScriptedAsyncResolverState,
    ScriptedGraphicsMode, handle_nz,
};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12ResourceBarrierRaw,
};
use crate::device_queues::tests::{create_action_cmd_sig, indirect_buffer_desc};
use crate::error::HRESULT_S_OK;
use crate::fence_cascade::dispatch_fence_effects;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::{
    D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw,
    D3D12PipelineStateStreamDescRaw,
};
use crate::tables_msg::FenceWaitStep;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, push_stream_shader};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct DeferHarness {
    module: D3D12XModule,
    mock: MockGpuHandle,
    resolver: Arc<ScriptedAsyncResolverState>,
    sink: Arc<CountingTelemetrySink>,
    dev: CreatedComObject,
    rt: CreatedComObject,
    rtv_h: u64,
    queue: CreatedComObject,
    cmd: CreatedComObject,
    fence: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

impl DeferHarness {
    fn new() -> Self {
        clear_com_vtables();
        let mock = MockGpuHandle::new();
        let resolver = ScriptedAsyncResolverState::new();
        let sink = CountingTelemetrySink::new();
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: mock.clone(),
        }));
        module.attach_pipeline_resolver_factory(Arc::new(ScriptedAsyncResolverFactory(
            Arc::clone(&resolver),
        )));
        module.attach_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);

        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let rt = committed_resource(
            &module,
            dev,
            D3D12_HEAP_TYPE_DEFAULT,
            &tex2d_desc(16, 16, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        );
        let heap_desc = D3D12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: 0,
            node_mask: 1,
        };
        let mut out = 0u64;
        let rtv_heap = create_com_obj(
            &module,
            dev,
            14,
            &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
        );
        let rtv_h = module
            .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
            .return_value;
        let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
        ok_slot(&module, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let cmd = create_com_obj(
            &module,
            dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_p),
                0,
                0,
                ptr_u64(&raw mut out),
            ],
        );
        let fence = create_com_obj(&module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out)]);
        Self {
            module,
            mock,
            resolver,
            sink,
            dev,
            rt,
            rtv_h,
            queue,
            cmd,
            fence,
            owned: vec![fence, cmd, alloc, queue, rtv_heap, rt, dev],
        }
    }

    fn create_gfx_pso(&self, tag: &[u8]) -> (CreatedComObject, ContentDigest) {
        let vs = make_dummy_dxbc(&[(b"SHEX", tag)]);
        let digest = ContentDigest::from_bytes(*blake3::hash(&vs).as_bytes());
        let desc = D3D12GraphicsPipelineStateDescRaw {
            vs: bytecode_ref(&vs),
            primitive_topology_type: 3,
            num_render_targets: 1,
            ..D3D12GraphicsPipelineStateDescRaw::default()
        };
        let mut out = 0u64;
        let pso = create_com_obj(
            &self.module,
            self.dev,
            10,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        );
        (pso, digest)
    }

    fn create_compute_pso(&self, tag: &[u8]) -> CreatedComObject {
        let cs = make_dummy_dxbc(&[(b"SHEX", tag)]);
        let desc = D3D12ComputePipelineStateDescRaw {
            cs: bytecode_ref(&cs),
            ..D3D12ComputePipelineStateDescRaw::default()
        };
        let mut out = 0u64;
        create_com_obj(
            &self.module,
            self.dev,
            11,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        )
    }

    fn create_mesh_pso(&self, tag: &[u8]) -> (CreatedComObject, ContentDigest) {
        let ms = make_dummy_dxbc(&[(b"SHEX", tag)]);
        let digest = ContentDigest::from_bytes(*blake3::hash(&ms).as_bytes());
        let ps = make_dummy_dxbc(&[(b"SHEX", b"defer_mesh_ps")]);
        let mut stream = Vec::new();
        push_stream_shader(&mut stream, 25, &ms);
        push_stream_shader(&mut stream, 2, &ps);
        for word in [15u32, 28, 0, 0, 0, 0, 0, 0, 0, 1] {
            stream.extend_from_slice(&word.to_le_bytes());
        }
        let desc = D3D12PipelineStateStreamDescRaw {
            size_in_bytes: u64::try_from(stream.len()).unwrap_or(0),
            stream_ptr: ptr_u64(stream.as_ptr()),
        };
        let mut out = 0u64;
        let pso = create_com_obj(
            &self.module,
            self.dev,
            47,
            &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        );
        (pso, digest)
    }

    fn record_clear_and_barrier(&self) {
        let clear = [0.25f32, 0.5, 0.75, 1.0];
        ok_slot(
            &self.module,
            self.cmd,
            52,
            &[self.rtv_h, ptr_u64(clear.as_ptr()), 0, 0],
        );
        let rt_p = make_proxy(ComInterfaceId::D3D12Resource, self.rt.handle);
        let barrier = D3D12ResourceBarrierRaw {
            barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            payload: [ptr_u64(&raw const rt_p), 0x400u64 << 32, 0x80],
        };
        ok_slot(
            &self.module,
            self.cmd,
            26,
            &[1, ptr_u64(&raw const barrier)],
        );
    }

    fn execute_and_take_ops(&self, signal_value: u64) -> Vec<RecordedGpuOp> {
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        assert_eq!(
            self.module
                .invoke_com(
                    self.queue.iface_id,
                    self.queue.handle,
                    10,
                    &[1, ptr_u64(lists.as_ptr())],
                )
                .return_value,
            HRESULT_S_OK
        );
        let fence_p = make_proxy(ComInterfaceId::D3D12Fence, self.fence.handle);
        ok_slot(
            &self.module,
            self.queue,
            14,
            &[ptr_u64(&raw const fence_p), signal_value],
        );
        loop {
            let completed = self
                .module
                .invoke_com(self.fence.iface_id, self.fence.handle, 8, &[])
                .return_value;
            if completed >= signal_value {
                break;
            }
            match self
                .module
                .inner
                .tables
                .poll_or_register_fence_wait(self.fence.handle, signal_value)
            {
                Ok(FenceWaitStep::WaitForNotification { notify }) => {
                    assert_eq!(notify.recv(), Ok(()));
                }
                Ok(
                    FenceWaitStep::Completed { effects }
                    | FenceWaitStep::RetryAfterEffects { effects }
                    | FenceWaitStep::WaitGpuTickets { effects, .. },
                ) => dispatch_fence_effects(&self.module.inner, effects),
                Err(err) => panic!("poll_or_register_fence_wait failed: {err}"),
            }
        }
        let ops = self.mock.snapshot().submitted_ops;
        self.mock.clear_submitted_ops();
        ops
    }

    fn release(self, extra: impl IntoIterator<Item = CreatedComObject>) {
        for obj in extra.into_iter().chain(self.owned) {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

#[test]
fn deferred_graphics_draw_preserves_clear_barriers_ready_draw_compute_and_fences_then_pops_in() {
    let hx = DeferHarness::new();
    assert!(hx.resolver.seen_async_config.load(Ordering::Acquire));

    let (pending_pso, pending_digest) = hx.create_gfx_pso(b"pending_gfx_vs");
    let (ready_pso, ready_digest) = hx.create_gfx_pso(b"ready_gfx_vs");
    let comp_pso = hx.create_compute_pso(b"sync_compute_cs");
    hx.resolver
        .set_mode(pending_digest, ScriptedGraphicsMode::PendingAsync);
    hx.resolver
        .set_mode(ready_digest, ScriptedGraphicsMode::Ready(202));

    let pending_p = make_proxy(ComInterfaceId::D3D12PipelineState, pending_pso.handle);
    let ready_p = make_proxy(ComInterfaceId::D3D12PipelineState, ready_pso.handle);
    let comp_p = make_proxy(ComInterfaceId::D3D12PipelineState, comp_pso.handle);

    hx.record_clear_and_barrier();
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const pending_p)]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const ready_p)]);
    ok_slot(&hx.module, hx.cmd, 12, &[6, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const comp_p)]);
    ok_slot(&hx.module, hx.cmd, 14, &[4, 1, 1]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);

    let ops1 = hx.execute_and_take_ops(1);
    assert!(
        ops1.iter()
            .any(|op| matches!(op, RecordedGpuOp::ClearColorImage(_)))
    );
    assert!(
        ops1.iter()
            .any(|op| matches!(op, RecordedGpuOp::MemoryBarrier(_)))
    );
    let bound_gfx1: Vec<PipelineHandle> = ops1
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindGraphicsPipeline(h) => Some(*h),
            _ => None,
        })
        .collect();
    assert_eq!(bound_gfx1, vec![handle_nz(202)]);
    assert_eq!(
        ops1.iter()
            .filter(|op| matches!(op, RecordedGpuOp::Draw(_)))
            .count(),
        1
    );
    assert_eq!(
        ops1.iter()
            .filter(|op| matches!(op, RecordedGpuOp::Dispatch(_)))
            .count(),
        1
    );
    assert_eq!(hx.resolver.compute_calls.load(Ordering::SeqCst), 1);
    assert_eq!(hx.sink.total(DxMetricKind::DeferredDraw), 2);
    assert_eq!(hx.resolver.deferred_draws.load(Ordering::SeqCst), 2);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileStart), 1);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileDone), 1);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileFailed), 0);

    hx.resolver.set_mode(
        pending_digest,
        ScriptedGraphicsMode::ReadyFirstAsyncClaim(101),
    );
    let ops2 = hx.execute_and_take_ops(2);
    let bound_gfx2: Vec<PipelineHandle> = ops2
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindGraphicsPipeline(h) => Some(*h),
            _ => None,
        })
        .collect();
    assert_eq!(
        bound_gfx2,
        vec![handle_nz(101), handle_nz(101), handle_nz(202)]
    );
    assert_eq!(
        ops2.iter()
            .filter(|op| matches!(op, RecordedGpuOp::Draw(_)))
            .count(),
        3
    );
    assert_eq!(hx.sink.total(DxMetricKind::DeferredDraw), 2);
    assert_eq!(hx.resolver.deferred_draws.load(Ordering::SeqCst), 2);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompiled), 3);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCacheHit), 1);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileFailed), 0);

    hx.release([comp_pso, ready_pso, pending_pso]);
}

#[test]
fn deferred_indirect_and_mesh_draws_preserve_clear_barriers_and_report_later_failures() {
    let hx = DeferHarness::new();
    let (indirect_pso, indirect_digest) = hx.create_gfx_pso(b"indirect_defer_vs");
    let (mesh_pso, mesh_digest) = hx.create_mesh_pso(b"mesh_defer_ms");
    hx.resolver
        .set_mode(indirect_digest, ScriptedGraphicsMode::PendingAsync);
    hx.resolver
        .set_mode(mesh_digest, ScriptedGraphicsMode::PendingAsync);

    let arg_buf = committed_resource(
        &hx.module,
        hx.dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &indirect_buffer_desc(64),
    );
    let draw_sig = create_action_cmd_sig(&hx.module, hx.dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16);
    let indirect_p = make_proxy(ComInterfaceId::D3D12PipelineState, indirect_pso.handle);
    let mesh_p = make_proxy(ComInterfaceId::D3D12PipelineState, mesh_pso.handle);
    let sig_p = make_proxy(ComInterfaceId::D3D12CommandSignature, draw_sig.handle);
    let arg_p = make_proxy(ComInterfaceId::D3D12Resource, arg_buf.handle);

    hx.record_clear_and_barrier();
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const indirect_p)]);
    ok_slot(
        &hx.module,
        hx.cmd,
        61,
        &[
            ptr_u64(&raw const sig_p),
            1,
            ptr_u64(&raw const arg_p),
            0,
            0,
            0,
        ],
    );
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const mesh_p)]);
    ok_slot(&hx.module, hx.cmd, 129, &[2, 1, 1]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);

    let ops1 = hx.execute_and_take_ops(1);
    assert!(
        ops1.iter()
            .any(|op| matches!(op, RecordedGpuOp::ClearColorImage(_)))
    );
    assert!(
        ops1.iter()
            .any(|op| matches!(op, RecordedGpuOp::MemoryBarrier(_)))
    );
    assert!(
        !ops1
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::BeginRendering(_)))
    );
    assert_eq!(hx.sink.total(DxMetricKind::DeferredDraw), 2);
    assert_eq!(hx.resolver.deferred_draws.load(Ordering::SeqCst), 2);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileStart), 0);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileDone), 0);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileFailed), 0);

    hx.resolver
        .set_mode(indirect_digest, ScriptedGraphicsMode::Fail);
    hx.resolver
        .set_mode(mesh_digest, ScriptedGraphicsMode::Ready(303));
    let ops2 = hx.execute_and_take_ops(2);
    assert!(
        ops2.iter()
            .any(|op| matches!(op, RecordedGpuOp::DrawMeshTasks(_)))
    );
    assert!(
        !ops2
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::DrawIndirect(_)))
    );
    assert_eq!(hx.sink.total(DxMetricKind::DeferredDraw), 2);
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileFailed), 1);

    let ops3 = hx.execute_and_take_ops(3);
    assert!(
        ops3.iter()
            .any(|op| matches!(op, RecordedGpuOp::DrawMeshTasks(_)))
    );
    assert_eq!(hx.sink.total(DxMetricKind::ShaderCompileFailed), 1);

    hx.release([draw_sig, arg_buf, mesh_pso, indirect_pso]);
}
