// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsBackendConsumer,
    GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineResolverFactoryConsumer,
    PipelineStateDescriptor, PipelineTier, ResolvedPipeline, ShaderTelemetryConsumer,
    ShaderTelemetrySource, ShaderTouchEvent, StageBytecodeRef,
};
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::{HRESULT_DXGI_ERROR_DEVICE_REMOVED, HRESULT_S_OK};
use crate::exports::tier2_enabled_for_disable_env;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_telemetry_tests::RecordingTelemetryConsumer;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, open_pso_device};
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
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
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
    let cmd = record_single_draw_cmd(&module, dev, alloc, pso);

    match mock_state.lock() {
        Ok(mut g) => g.fail_next_submit = true,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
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
    let telemetry = match module.inner.lock_telemetry() {
        Ok(g) => g,
        Err(err) => panic!("telemetry poisoned: {err}"),
    };
    assert_eq!(telemetry.seen.len(), 0);
    drop(telemetry);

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

struct RecordingResolver {
    graphics_calls: Arc<AtomicUsize>,
    frame_samples: Arc<Mutex<Vec<FramePaceSample>>>,
    flushes: Arc<AtomicUsize>,
    snapshot_persists: Arc<AtomicUsize>,
    snapshot_schedules: Arc<AtomicUsize>,
    shutdown_persists: Arc<AtomicUsize>,
}

impl PipelineResolver for RecordingResolver {
    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        assert_ne!(stages, []);
        let prev = self.graphics_calls.fetch_add(1, Ordering::SeqCst);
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

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let mut samples = self
            .frame_samples
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)?;
        samples.push(sample);
        Ok(FrameOptimizationReport::default())
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        assert!(self.flushes.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        assert!(self.snapshot_persists.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        assert!(self.snapshot_schedules.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(())
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        assert!(self.shutdown_persists.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }

    fn pipeline_descriptor_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_sampler_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _handle: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_sampler_table_slot_limits(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<InlineSamplerBinding>> {
        None
    }

    fn pipeline_uses_sampler_heap(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn pipeline_uses_global_va_table(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn compute_workgroup_size(&self, _handle: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

struct RecordingResolverFactory {
    graphics_calls: Arc<AtomicUsize>,
    frame_samples: Arc<Mutex<Vec<FramePaceSample>>>,
    flushes: Arc<AtomicUsize>,
    snapshot_persists: Arc<AtomicUsize>,
    snapshot_schedules: Arc<AtomicUsize>,
    shutdown_persists: Arc<AtomicUsize>,
}

impl PipelineResolverFactory for RecordingResolverFactory {
    fn create_resolver(
        &self,
        _device: Arc<dyn GraphicsDevice>,
        _config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(RecordingResolver {
            graphics_calls: Arc::clone(&self.graphics_calls),
            frame_samples: Arc::clone(&self.frame_samples),
            flushes: Arc::clone(&self.flushes),
            snapshot_persists: Arc::clone(&self.snapshot_persists),
            snapshot_schedules: Arc::clone(&self.snapshot_schedules),
            shutdown_persists: Arc::clone(&self.shutdown_persists),
        }))
    }
}

fn single_resolved_handle(module: &D3D12XModule, dev_handle: u64) -> PipelineHandle {
    let tables = match module.inner.lock_tables() {
        Ok(g) => g,
        Err(err) => panic!("tables poisoned: {err}"),
    };
    let Some(dev_state) = tables.devices.get(&dev_handle) else {
        panic!("missing device state");
    };
    assert_eq!(dev_state.resolved_pipelines.len(), 1);
    let Some(&handle) = dev_state.resolved_pipelines.values().next() else {
        panic!("expected resolved pipeline handle");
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

#[test]
fn pipeline_resolver_runs_lazily_on_execute_command_lists_not_on_pso_create() {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    let graphics_calls = Arc::new(AtomicUsize::new(0));
    let frame_samples = Arc::new(Mutex::new(Vec::new()));
    let flushes = Arc::new(AtomicUsize::new(0));
    let snapshot_persists = Arc::new(AtomicUsize::new(0));
    let snapshot_schedules = Arc::new(AtomicUsize::new(0));
    let shutdown_persists = Arc::new(AtomicUsize::new(0));
    module.attach_pipeline_resolver_factory(Arc::new(RecordingResolverFactory {
        graphics_calls: Arc::clone(&graphics_calls),
        frame_samples: Arc::clone(&frame_samples),
        flushes: Arc::clone(&flushes),
        snapshot_persists: Arc::clone(&snapshot_persists),
        snapshot_schedules: Arc::clone(&snapshot_schedules),
        shutdown_persists: Arc::clone(&shutdown_persists),
    }));

    let dev = open_pso_device(&module);
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"lazy_vs")]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out_slot = 0u64;
    let pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(graphics_calls.load(Ordering::SeqCst), 0);

    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let cmd = record_single_draw_cmd(&module, dev, alloc, pso);
    assert_eq!(graphics_calls.load(Ordering::SeqCst), 0);

    execute_single_cmd_list(&module, queue, cmd);
    assert_eq!(graphics_calls.load(Ordering::SeqCst), 1);
    assert_eq!(snapshot_schedules.load(Ordering::SeqCst), 1);
    assert_eq!(snapshot_persists.load(Ordering::SeqCst), 0);
    assert_eq!(
        single_resolved_handle(&module, dev.handle),
        PipelineHandle::new(NonZeroU64::MIN)
    );

    execute_single_cmd_list(&module, queue, cmd);
    assert_eq!(graphics_calls.load(Ordering::SeqCst), 2);
    assert_eq!(snapshot_schedules.load(Ordering::SeqCst), 1);
    assert_eq!(snapshot_persists.load(Ordering::SeqCst), 0);
    assert_eq!(
        single_resolved_handle(&module, dev.handle),
        PipelineHandle::new(NonZeroU64::MIN.saturating_add(1))
    );

    execute_single_cmd_list(&module, queue, cmd);
    assert_eq!(graphics_calls.load(Ordering::SeqCst), 3);
    assert_eq!(snapshot_schedules.load(Ordering::SeqCst), 2);
    assert_eq!(snapshot_persists.load(Ordering::SeqCst), 0);
    assert_eq!(
        single_resolved_handle(&module, dev.handle),
        PipelineHandle::new(NonZeroU64::MIN.saturating_add(2))
    );

    let samples = match frame_samples.lock() {
        Ok(g) => g.clone(),
        Err(err) => panic!("frame samples poisoned: {err}"),
    };
    assert_eq!(samples.len(), 3);
    assert!(samples[0].frame_duration_ns.is_none());
    assert!(samples[0].latest_gpu_ticket.is_some());
    assert!(samples[1].latest_gpu_ticket.is_some());
    assert_eq!(flushes.load(Ordering::SeqCst), 0);
    assert_eq!(shutdown_persists.load(Ordering::SeqCst), 0);

    for obj in [cmd, alloc, queue, pso, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    assert_eq!(flushes.load(Ordering::SeqCst), 0);
    assert_eq!(shutdown_persists.load(Ordering::SeqCst), 1);
}

#[test]
fn disable_tier2_env_flag_parses_only_truthy_values() {
    assert!(tier2_enabled_for_disable_env(None));
    assert!(tier2_enabled_for_disable_env(Some("")));
    assert!(tier2_enabled_for_disable_env(Some("0")));
    assert!(tier2_enabled_for_disable_env(Some("false")));
    assert!(tier2_enabled_for_disable_env(Some("FALSE")));
    assert!(!tier2_enabled_for_disable_env(Some("1")));
    assert!(!tier2_enabled_for_disable_env(Some("true")));
    assert!(!tier2_enabled_for_disable_env(Some("TRUE")));
    assert!(!tier2_enabled_for_disable_env(Some(" True ")));
}
