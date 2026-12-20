// SPDX-License-Identifier: MIT

#[path = "tests_vsharp_oob.rs"]
mod vsharp_oob_tests;

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BarrierStage, DispatchOp, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, MemoryBarrierOp,
    PipelineCacheStats, PipelineHandle, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineResolverFactoryConsumer, PipelineStateDescriptor,
    PipelineTier, PresentSurfaceProviderConsumer, RecordedGpuOp, ResolvedPipeline,
    StageBytecodeRef,
};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComDispatcher, ComInvokeContext,
    ComInvokeOutcome, CreatedComObject, HostFreeRequest,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12CommandQueueDesc, D3D12ResourceDesc,
    D3D12TextureCopyLocationRaw, DxgiSampleDesc, XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend, MockPresentSurfaceProvider};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

struct ComputeWorkgroupResolver {
    local_size: Option<[u32; 3]>,
}

impl PipelineResolver for ComputeWorkgroupResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _: &PipelineStateDescriptor,
        _: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let Some(two) = NonZeroU64::new(2) else {
            return Err(GfxError::HandleSpaceExhausted);
        };
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(two),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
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
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        self.local_size
    }
}

struct ComputeWorkgroupResolverFactory(Option<[u32; 3]>);

impl PipelineResolverFactory for ComputeWorkgroupResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(ComputeWorkgroupResolver { local_size: self.0 }))
    }
}

struct ComputeHarness {
    module: D3D12XModule,
    mock: Arc<Mutex<MockGpuState>>,
    dev: CreatedComObject,
    pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
}

impl ComputeHarness {
    fn new(local_size: Option<[u32; 3]>) -> Self {
        clear_com_vtables();
        let mock = Arc::new(Mutex::new(MockGpuState::new()));
        let module = D3D12XModule::new();
        module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
            state: Arc::clone(&mock),
        }));
        module.attach_present_surface_provider(Arc::new(MockPresentSurfaceProvider));
        module.attach_pipeline_resolver_factory(Arc::new(ComputeWorkgroupResolverFactory(
            local_size,
        )));
        let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
        let cs_bc = make_dummy_dxbc(&[(b"SHEX", b"dispatch_x_cs")]);
        let cs_desc = D3D12ComputePipelineStateDescRaw {
            cs: bytecode_ref(&cs_bc),
            ..D3D12ComputePipelineStateDescRaw::default()
        };
        let mut out = 0u64;
        let pso = create_com_obj(
            &module,
            dev,
            11,
            &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out)],
        );
        let q_desc = D3D12CommandQueueDesc::default();
        let queue = create_com_obj(
            &module,
            dev,
            8,
            &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
        );
        let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
        let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
        let cmd = create_com_obj(
            &module,
            dev,
            12,
            &[
                0,
                0,
                ptr_u64(&raw const alloc_p),
                ptr_u64(&raw const pso_p),
                0,
                ptr_u64(&raw mut out),
            ],
        );
        Self {
            module,
            mock,
            dev,
            pso,
            queue,
            alloc,
            cmd,
        }
    }

    fn close_and_execute(&self) -> Vec<RecordedGpuOp> {
        ok_slot(&self.module, self.cmd, 9, &[]);
        let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, self.cmd.handle);
        let lists = [ptr_u64(&raw const cmd_p)];
        ok_slot(&self.module, self.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
        let Ok(guard) = self.mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard.submitted_ops.clone()
    }

    fn release_all(self) {
        for obj in [self.cmd, self.alloc, self.queue, self.pso, self.dev] {
            self.module.release_com(obj.iface_id, obj.handle);
        }
    }
}

const fn live_ctx(host_alloc_result: Option<u64>) -> ComInvokeContext {
    ComInvokeContext {
        has_host_allocator: true,
        host_alloc_result,
        com_alloc_result: None,
        guest_callback_result: None,
    }
}

fn expect_completed(outcome: ComInvokeOutcome) -> ComCallOutcome {
    let ComInvokeOutcome::Completed(done) = outcome else {
        panic!("expected Completed outcome");
    };
    done
}

#[test]
fn dispatch_x_lowers_group_counts_and_use_thread_dimensions_with_workgroup_div_ceil() {
    let h = ComputeHarness::new(Some([64, 8, 2]));
    ok_slot(&h.module, h.cmd, 80, &[5, 3, 2, 0]);
    ok_slot(&h.module, h.cmd, 80, &[130, 17, 3, 0x20]);
    let ops = h.close_and_execute();
    let dispatches: Vec<DispatchOp> = ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::Dispatch(d) => Some(*d),
            _ => None,
        })
        .collect();
    assert_eq!(
        dispatches,
        vec![
            DispatchOp {
                group_x: 5,
                group_y: 3,
                group_z: 2,
            },
            DispatchOp {
                group_x: 3,
                group_y: 3,
                group_z: 2,
            },
        ]
    );
    h.release_all();
}

#[test]
fn dispatch_x_use_thread_dimensions_skips_when_workgroup_size_unknown() {
    let h = ComputeHarness::new(None);
    ok_slot(&h.module, h.cmd, 80, &[130, 17, 3, 0x20]);
    let ops = h.close_and_execute();
    assert!(!ops.iter().any(|op| matches!(
        op,
        RecordedGpuOp::Dispatch(_) | RecordedGpuOp::BindComputePipeline(_)
    )));
    h.release_all();
}

#[test]
fn cmdlist_x_copy_hint_and_sync_barrier_slots_record_expected_gpu_ops() {
    let h = ComputeHarness::new(Some([1, 1, 1]));
    let tex_desc = tex2d_desc(16, 16, 28, 0);
    let src_tex = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);
    let dst_tex = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 256,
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
    let src_buf = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc);
    let dst_buf = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &buf_desc);

    let src_tex_p = make_proxy(ComInterfaceId::D3D12Resource, src_tex.handle);
    let dst_tex_p = make_proxy(ComInterfaceId::D3D12Resource, dst_tex.handle);
    let src_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const src_tex_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        ..D3D12TextureCopyLocationRaw::default()
    };
    let dst_loc = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const dst_tex_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        ..D3D12TextureCopyLocationRaw::default()
    };
    let copy_tex_args = [
        ptr_u64(&raw const dst_loc),
        0,
        0,
        0,
        ptr_u64(&raw const src_loc),
        0,
        0,
    ];
    ok_slot(&h.module, h.cmd, 85, &copy_tex_args);

    let src_buf_p = make_proxy(ComInterfaceId::D3D12Resource, src_buf.handle);
    let dst_buf_p = make_proxy(ComInterfaceId::D3D12Resource, dst_buf.handle);
    ok_slot(
        &h.module,
        h.cmd,
        86,
        &[
            ptr_u64(&raw const dst_buf_p),
            ptr_u64(&raw const src_buf_p),
            0,
        ],
    );
    ok_slot(&h.module, h.cmd, 101, &[1, 2, 3]);
    for barrier_slot in [131, 132, 146] {
        ok_slot(&h.module, h.cmd, barrier_slot, &[]);
    }

    let ops = h.close_and_execute();
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, RecordedGpuOp::CopyImage(_)))
            .count(),
        1
    );
    assert_eq!(
        ops.iter()
            .filter(|op| matches!(op, RecordedGpuOp::CopyBuffer(_)))
            .count(),
        1
    );
    let barriers: Vec<MemoryBarrierOp> = ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::MemoryBarrier(b) => Some(*b),
            _ => None,
        })
        .collect();
    assert_eq!(
        barriers,
        vec![
            MemoryBarrierOp {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            };
            3
        ]
    );
    for obj in [dst_buf, src_buf, dst_tex, src_tex] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    h.release_all();
}

#[test]
fn allocate_upload_rejects_unbacked_invalid_closed_and_unexpected_alloc_result() {
    let h = ComputeHarness::new(None);
    let ctx = live_ctx(None);

    assert_eq!(
        h.module
            .invoke_com(h.cmd.iface_id, h.cmd.handle, 148, &[64, 16])
            .return_value,
        0
    );
    for args in [[0, 16], [64, 3], [64, 24]] {
        let done = expect_completed(h.module.invoke_com_with_context(
            h.cmd.iface_id,
            h.cmd.handle,
            148,
            &args,
            ctx,
        ));
        assert_eq!(done.return_value, 0);
    }
    let unexpected = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        101,
        &[],
        live_ctx(Some(0x1000_0000)),
    ));
    assert_eq!(unexpected.status, ApiStatus::InvalidArgument);

    ok_slot(&h.module, h.cmd, 9, &[]);
    let closed = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[32, 16],
        ctx,
    ));
    assert_eq!(closed.return_value, 0);
    h.release_all();
}

#[test]
fn allocate_upload_callbacks_alignment_headroom_reset_and_release() {
    let h = ComputeHarness::new(None);
    let ctx = live_ctx(None);
    let first_size = 5 * 1024 * 1024u64;

    let cb = h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[first_size, 8192],
        ctx,
    );
    let ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory { size, attributes }) =
        cb
    else {
        panic!("expected AllocateGuestMemory callback");
    };
    assert_eq!(attributes, XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS);
    assert!(size >= first_size + 8191 + 4 * 1024 * 1024);

    let failed = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[first_size, 8192],
        live_ctx(Some(0)),
    ));
    assert_eq!(failed.return_value, 0);

    let fake_base = 0x0000_2000_0000_1000u64;
    let p1 = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[first_size, 8192],
        live_ctx(Some(fake_base)),
    ))
    .return_value;
    assert_eq!(p1, 0x0000_2000_0000_2000);
    assert_eq!(p1 % 8192, 0);

    let p2 = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[37, 256],
        ctx,
    ))
    .return_value;
    assert!(p2 >= p1 + first_size && p2.is_multiple_of(256));

    let p3 = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[20, 4],
        ctx,
    ))
    .return_value;
    assert!(p3 >= p2 + 37 && p3.is_multiple_of(16));

    ok_slot(&h.module, h.cmd, 9, &[]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    ok_slot(&h.module, h.cmd, 10, &[ptr_u64(&raw const alloc_p), 0]);
    let reused = expect_completed(h.module.invoke_com_with_context(
        h.cmd.iface_id,
        h.cmd.handle,
        148,
        &[64, 256],
        ctx,
    ))
    .return_value;
    assert_eq!(reused, fake_base);

    assert_eq!(
        h.module.release_com_with_free(h.cmd.iface_id, h.cmd.handle),
        Some(HostFreeRequest {
            ptr: fake_base,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        })
    );
    for obj in [h.alloc, h.queue, h.pso, h.dev] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
}
