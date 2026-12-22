// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::ConsistentCell;
use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsBackendConsumer,
    GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineResolverFactoryConsumer,
    PipelineStateDescriptor, PipelineTier, RecordedGpuOp, ResolvedPipeline,
    ShaderTelemetryConsumer, ShaderTelemetrySource, ShaderTouchEvent, StageBytecodeOwned,
    StageBytecodeRef,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
};
use crate::error::{HRESULT_DXGI_ERROR_DEVICE_REMOVED, HRESULT_S_OK};
use crate::exports::feature_enabled_for_disable_env;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::pso_telemetry_tests::RecordingTelemetryConsumer;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, open_pso_device};
use crate::tests::render_present_tests::{committed_resource, tex2d_desc};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

struct ReentrantTelemetryConsumer {
    module: D3D12XModule,
    dev: CreatedComObject,
    reentered: AtomicUsize,
}

impl ShaderTelemetryConsumer for ReentrantTelemetryConsumer {
    fn record_shader_touch(&self, _event: &ShaderTouchEvent) {
        let node_count = self
            .module
            .invoke_com(self.dev.iface_id, self.dev.handle, 7, &[])
            .return_value;
        assert_eq!(node_count, 1);
        let noop = Arc::new(RecordingTelemetryConsumer::new());
        self.module
            .attach_telemetry_consumer(noop as Arc<dyn ShaderTelemetryConsumer>);
        assert_eq!(self.reentered.fetch_add(1, Ordering::SeqCst), 0);
    }
}

fn record_single_draw_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
    alloc: CreatedComObject,
    pso: CreatedComObject,
    rtv_h: Option<u64>,
) -> CreatedComObject {
    let mut out_slot = 0u64;
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    if let Some(rtv) = rtv_h {
        assert_eq!(
            module
                .invoke_com(
                    cmd.iface_id,
                    cmd.handle,
                    50,
                    &[1, ptr_u64(&raw const rtv), 1, 0]
                )
                .return_value,
            HRESULT_S_OK
        );
    }
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 12, &[3, 1, 0, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    cmd
}

#[test]
fn failed_submit_records_zero_touches_and_reentrant_consumer_succeeds() {
    clear_com_vtables();
    let mock_state = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock_state.clone(),
    }));
    let consumer = Arc::new(RecordingTelemetryConsumer::new());
    module.attach_telemetry_consumer(Arc::clone(&consumer) as Arc<dyn ShaderTelemetryConsumer>);
    let dev = open_pso_device(&module);
    let reentrant = Arc::new(ReentrantTelemetryConsumer {
        module: module.clone(),
        dev,
        reentered: AtomicUsize::new(0),
    });
    module.attach_telemetry_consumer(Arc::clone(&reentrant) as Arc<dyn ShaderTelemetryConsumer>);

    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"fail_submit_vs")]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out_slot = 0u64;
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let cmd = record_single_draw_cmd(&module, dev, alloc, pso, None);

    mock_state.set_fail_next_submit(true);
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
        HRESULT_DXGI_ERROR_DEVICE_REMOVED
    );
    assert_eq!(consumer.snapshot().len(), 0);
    assert_eq!(module.shader_touch_seen_count().ok(), Some(0));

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
    let events = consumer.snapshot();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].draw_sequence.submit_ordinal, 0);
    assert_eq!(reentrant.reentered.load(Ordering::SeqCst), 1);

    for obj in [cmd, alloc, queue, pso, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

struct RecordingResolverState {
    graphics_calls: AtomicUsize,
    registration_hints: AtomicUsize,
    frame_samples: ConsistentCell<Vec<FramePaceSample>>,
    flushes: AtomicUsize,
    snapshot_persists: AtomicUsize,
    snapshot_schedules: AtomicUsize,
    shutdown_persists: AtomicUsize,
}

impl RecordingResolverState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            graphics_calls: AtomicUsize::new(0),
            registration_hints: AtomicUsize::new(0),
            frame_samples: ConsistentCell::new(Vec::new()),
            flushes: AtomicUsize::new(0),
            snapshot_persists: AtomicUsize::new(0),
            snapshot_schedules: AtomicUsize::new(0),
            shutdown_persists: AtomicUsize::new(0),
        })
    }
}

struct RecordingResolver(Arc<RecordingResolverState>);

impl PipelineResolver for RecordingResolver {
    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        assert_ne!(stages, []);
        let prev = self.0.graphics_calls.fetch_add(1, Ordering::SeqCst);
        let next_id = u64::try_from(prev + 1).ok().and_then(NonZeroU64::new);
        let Some(handle_id) = next_id else {
            return Err(GfxError::HandleSpaceExhausted);
        };
        let (tier, gpl_fast_linked, cache_hit, driver_cache_hit) = match prev {
            0 => (PipelineTier::Tier1FastLinked, true, false, false),
            1 => (PipelineTier::Tier2Optimized, false, true, false),
            _ => (PipelineTier::Tier1FastLinked, true, false, true),
        };
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(handle_id),
            tier,
            gpl_fast_linked,
            cache_hit,
            driver_cache_hit,
        })
    }

    fn resolve_compute(
        &self,
        _desc: &PipelineStateDescriptor,
        _stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn hint_pipeline_registered(
        &self,
        _desc: &Arc<PipelineStateDescriptor>,
        stages: &[StageBytecodeOwned],
    ) {
        assert_ne!(stages, []);
        assert!(self.0.registration_hints.fetch_add(1, Ordering::SeqCst) < usize::MAX);
    }

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        self.0.frame_samples.modify(|current| {
            let mut next = current.clone();
            next.push(sample);
            (next, ())
        });
        Ok(FrameOptimizationReport::default())
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        assert!(self.0.flushes.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        assert!(self.0.snapshot_persists.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        assert!(self.0.snapshot_schedules.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(())
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        assert!(self.0.shutdown_persists.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }
    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        None
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

struct RecordingResolverFactory(Arc<RecordingResolverState>);

impl PipelineResolverFactory for RecordingResolverFactory {
    fn create_resolver(
        &self,
        _device: Arc<dyn GraphicsDevice>,
        _config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(RecordingResolver(Arc::clone(&self.0))))
    }
}

fn take_last_bound_pipeline(mock_state: &MockGpuHandle) -> PipelineHandle {
    let ops = mock_state.snapshot().submitted_ops;
    mock_state.clear_submitted_ops();
    let Some(handle) = ops.into_iter().rev().find_map(|op| match op {
        RecordedGpuOp::BindGraphicsPipeline(h) | RecordedGpuOp::BindComputePipeline(h) => Some(h),
        _ => None,
    }) else {
        panic!("expected BindPipeline op");
    };
    handle
}

fn execute_single_cmd_list(module: &D3D12XModule, queue: CreatedComObject, cmd: CreatedComObject) {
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

fn create_simple_rtv(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, u64) {
    let rt = committed_resource(
        module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(16, 16, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rtv_heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let rtv_heap = create_com_obj(
        module,
        dev,
        14,
        &[
            ptr_u64(&raw const rtv_heap_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    let rtv_h = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    assert_eq!(
        module
            .invoke_com(
                dev.iface_id,
                dev.handle,
                20,
                &[ptr_u64(&raw const rt_proxy), 0, rtv_h]
            )
            .return_value,
        HRESULT_S_OK
    );
    (rt, rtv_heap, rtv_h)
}

#[test]
fn pipeline_resolver_runs_lazily_on_execute_command_lists_not_on_pso_create() {
    clear_com_vtables();
    let mock_state = MockGpuHandle::new();
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: mock_state.clone(),
    }));
    let rec = RecordingResolverState::new();
    module.attach_pipeline_resolver_factory(Arc::new(RecordingResolverFactory(Arc::clone(&rec))));

    let dev = open_pso_device(&module);
    let (rt, rtv_heap, rtv_h) = create_simple_rtv(&module, dev);
    let mut out_slot = 0u64;

    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"lazy_vs")]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(rec.graphics_calls.load(Ordering::SeqCst), 0);
    assert_eq!(rec.registration_hints.load(Ordering::SeqCst), 1);

    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let cmd = record_single_draw_cmd(&module, dev, alloc, pso, Some(rtv_h));
    assert_eq!(rec.graphics_calls.load(Ordering::SeqCst), 0);
    assert_eq!(rec.registration_hints.load(Ordering::SeqCst), 1);

    for (expected_calls, expected_sched, id_offset) in [(1, 1, 0), (2, 1, 1), (3, 2, 2)] {
        execute_single_cmd_list(&module, queue, cmd);
        assert_eq!(rec.graphics_calls.load(Ordering::SeqCst), expected_calls);
        assert_eq!(
            rec.snapshot_schedules.load(Ordering::SeqCst),
            expected_sched
        );
        assert_eq!(rec.snapshot_persists.load(Ordering::SeqCst), 0);
        assert_eq!(
            take_last_bound_pipeline(&mock_state),
            PipelineHandle::new(NonZeroU64::MIN.saturating_add(id_offset))
        );
    }

    let samples = (*rec.frame_samples.read()).clone();
    assert_eq!(samples.len(), 3);
    assert!(samples[0].frame_duration_ns.is_none());
    assert!(samples[0].latest_gpu_ticket.is_some());
    assert!(samples[1].latest_gpu_ticket.is_some());
    assert_eq!(rec.flushes.load(Ordering::SeqCst), 0);
    assert_eq!(rec.shutdown_persists.load(Ordering::SeqCst), 0);

    for obj in [cmd, alloc, queue, pso, rtv_heap, rt, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(rec.flushes.load(Ordering::SeqCst), 0);
    assert_eq!(rec.shutdown_persists.load(Ordering::SeqCst), 1);
}

#[test]
fn disable_env_flag_parses_standard_truthy_values() {
    assert!(feature_enabled_for_disable_env(None));
    assert!(feature_enabled_for_disable_env(Some("")));
    assert!(feature_enabled_for_disable_env(Some("0")));
    assert!(feature_enabled_for_disable_env(Some("false")));
    assert!(feature_enabled_for_disable_env(Some("FALSE")));
    assert!(!feature_enabled_for_disable_env(Some("1")));
    assert!(!feature_enabled_for_disable_env(Some("true")));
    assert!(!feature_enabled_for_disable_env(Some("TRUE")));
    assert!(!feature_enabled_for_disable_env(Some(" True ")));
    assert!(!feature_enabled_for_disable_env(Some("yes")));
    assert!(!feature_enabled_for_disable_env(Some("YES")));
    assert!(!feature_enabled_for_disable_env(Some("on")));
    assert!(!feature_enabled_for_disable_env(Some("ON")));
}
