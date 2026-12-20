// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BindDescriptorsOp, DESCRIPTOR_BINDING_PARAM_STRIDE, DescriptorBindingWrite,
    DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats,
    PipelineHandle, PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineStateDescriptor, PipelineTier, RecordedGpuOp,
    ResolvedPipeline, StageBytecodeRef, decode_resource_binding, resource_heap_fallback_binding,
};
use uvr_runtime_core::ComDispatcher;

use super::{buf, create_cbv, create_exec_objects, heap, setup_mock, tex};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, descriptor_increment_size,
};
use crate::guids::IID_ID3D12DEVICE;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::state::{BoundRootView, RootViewSource};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::create_test_root_sig;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use uvr_runtime_core::CreatedComObject;

fn create_table_root_sig(m: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                range_type: 2,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out_slot = 0u64;
    create_com_obj(
        m,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

struct ExpectedRootState<'a> {
    views: &'a [BoundRootView],
    tables: &'a [(u32, u64)],
    constants: &'a [u32],
}

fn assert_cmd_root_state(
    m: &D3D12XModule,
    cmd_h: u64,
    gfx: &ExpectedRootState<'_>,
    comp: &ExpectedRootState<'_>,
) {
    let Ok(t) = m.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(c) = t.command_lists.get(&cmd_h) else {
        panic!("missing cmdlist");
    };
    assert_eq!(c.graphics_root_views.as_slice(), gfx.views);
    assert_eq!(c.graphics_root_tables.as_slice(), gfx.tables);
    assert_eq!(c.graphics_root_constants.as_slice(), gfx.constants);
    assert_eq!(c.compute_root_views.as_slice(), comp.views);
    assert_eq!(c.compute_root_tables.as_slice(), comp.tables);
    assert_eq!(c.compute_root_constants.as_slice(), comp.constants);
}

fn submitted_binds(mock: &Arc<Mutex<MockGpuState>>) -> Vec<BindDescriptorsOp> {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.clone()),
            _ => None,
        })
        .collect()
}

fn assert_single_buffer_bind(m: &D3D12XModule, mock: &Arc<Mutex<MockGpuState>>, res_handle: u64) {
    let gpu_buf = {
        let Ok(t) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(b) = t.resources.get(&res_handle).and_then(|r| r.gpu_buffer) else {
            panic!("missing GPU buffer for resource {res_handle}");
        };
        b
    };
    let binds = submitted_binds(mock);
    assert_eq!(binds.len(), 1);
    assert_eq!(
        binds[0].writes,
        vec![DescriptorBindingWrite {
            set: 0,
            binding: 0,
            resource: DescriptorResourceRef::Buffer {
                buffer: gpu_buf,
                offset: 0,
                range: 256,
            },
        }]
    );
}

#[test]
fn switching_root_signature_clears_stale_bindings_and_same_rs_preserves_them() {
    let (m, mock, dev) = setup_mock();
    let rt = tex(&m, dev, 64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let buf_a = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let buf_b = buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 4096, 0);
    let first_rs = create_test_root_sig(&m, dev);
    let second_rs = create_table_root_sig(&m, dev);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let (sv_heap, host_base, shader_base) = heap(
        &m,
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    create_cbv(&m, dev, buf_b, 0, 256, host_base);
    let va_a = m
        .invoke_com(buf_a.iface_id, buf_a.handle, 11, &[])
        .return_value;

    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    let first_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, first_rs.handle);
    let second_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, second_rs.handle);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 44, &[0, va_a]);
    ok_slot(&m, cmd, 36, &[1, shader_base]);
    ok_slot(&m, cmd, 38, &[0, 0x1122_3344, 0]);
    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 43, &[0, va_a]);
    ok_slot(&m, cmd, 35, &[1, shader_base]);
    ok_slot(&m, cmd, 37, &[0, 0x5566_7788, 0]);

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const first_proxy)]);
    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const first_proxy)]);
    let view_a = BoundRootView {
        param_index: 0,
        source: RootViewSource::Resource {
            handle: buf_a.handle,
            offset: 0,
        },
    };
    let comp_bound = ExpectedRootState {
        views: &[view_a],
        tables: &[(1, shader_base)],
        constants: &[0x5566_7788],
    };
    let empty = ExpectedRootState {
        views: &[],
        tables: &[],
        constants: &[],
    };
    assert_cmd_root_state(
        &m,
        cmd.handle,
        &ExpectedRootState {
            views: &[view_a],
            tables: &[(1, shader_base)],
            constants: &[0x1122_3344],
        },
        &comp_bound,
    );

    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const second_proxy)]);
    assert_cmd_root_state(&m, cmd.handle, &empty, &comp_bound);

    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, shader_base]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);

    ok_slot(&m, cmd, 33, &[ptr_u64(&raw const second_proxy)]);
    assert_cmd_root_state(
        &m,
        cmd.handle,
        &ExpectedRootState {
            views: &[],
            tables: &[(0, shader_base)],
            constants: &[],
        },
        &empty,
    );

    ok_slot(&m, cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    assert_single_buffer_bind(&m, &mock, buf_b.handle);

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, sv_heap, rtv_heap, second_rs, first_rs, buf_b, buf_a,
        rt, dev,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
}

struct TableLimitsResolver {
    descriptor_slots: Option<u32>,
    table_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolver for TableLimitsResolver {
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
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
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

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }

    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        self.descriptor_slots
    }

    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.table_limits.clone()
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
        None
    }
}

struct TableLimitsResolverFactory {
    descriptor_slots: Option<u32>,
    table_limits: Option<Vec<(u32, u32)>>,
}

impl PipelineResolverFactory for TableLimitsResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(TableLimitsResolver {
            descriptor_slots: self.descriptor_slots,
            table_limits: self.table_limits.clone(),
        }))
    }
}

fn create_two_table_rs(m: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let model = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                    range_type: 2,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                    range_type: 2,
                    num_descriptors: 2,
                    base_shader_register: 1,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out_slot = 0u64;
    create_com_obj(
        m,
        dev,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

fn run_two_table_draw(
    descriptor_slots: Option<u32>,
    table_limits: Option<Vec<(u32, u32)>>,
) -> (Vec<u32>, Option<Vec<(u32, u32)>>) {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let m = D3D12XModule::new();
    m.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    m.attach_pipeline_resolver_factory(Arc::new(TableLimitsResolverFactory {
        descriptor_slots,
        table_limits,
    }));
    let dev = create_device_with_iid(&m, IID_ID3D12DEVICE);
    let rt = tex(&m, dev, 32, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (rtv_heap, rtv_h, _) = heap(&m, dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rt_p = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(&m, dev, 20, &[ptr_u64(&raw const rt_p), 0, rtv_h]);

    let bufs: Vec<CreatedComObject> = (0..5)
        .map(|_| buf(&m, dev, D3D12_HEAP_TYPE_UPLOAD, 512, 0))
        .collect();
    let heap_ty = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let (sv_heap, cpu_base, gpu_base) = heap(
        &m,
        dev,
        heap_ty,
        5,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let inc = u64::from(descriptor_increment_size(heap_ty));
    for (idx, item) in bufs.iter().enumerate() {
        create_cbv(
            &m,
            dev,
            *item,
            0,
            256,
            cpu_base + u64::try_from(idx).unwrap_or(0) * inc,
        );
    }

    let rs = create_two_table_rs(&m, dev);
    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let [gfx_pso, comp_pso, queue, alloc, cmd] = create_exec_objects(&m, dev);
    ok_slot(&m, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&m, cmd, 50, &[1, ptr_u64(&raw const rtv_h), 1, 0]);
    ok_slot(&m, cmd, 20, &[4]);
    ok_slot(&m, cmd, 36, &[0, gpu_base]);
    ok_slot(&m, cmd, 36, &[1, gpu_base + 3 * inc]);
    ok_slot(&m, cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&m, cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_slot(&m, queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let stored_limits = {
        let Ok(tables) = m.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(dev_state) = tables.devices.get(&dev.handle) else {
            panic!("missing device state");
        };
        dev_state
            .pipeline_table_slot_limits
            .get(&PipelineHandle::new(NonZeroU64::MIN))
            .cloned()
    };
    let binds = submitted_binds(&mock);
    assert_eq!(binds.len(), 1);
    let bound_slots = binds[0].writes.iter().map(|w| w.binding).collect();

    for obj in [
        cmd, alloc, queue, comp_pso, gfx_pso, rs, sv_heap, rtv_heap, rt,
    ] {
        m.release_com(obj.iface_id, obj.handle);
    }
    for obj in bufs {
        m.release_com(obj.iface_id, obj.handle);
    }
    m.release_com(dev.iface_id, dev.handle);
    (bound_slots, stored_limits)
}

#[test]
fn resolver_populates_table_slot_limits_and_fallback_lanes_never_collide() {
    let fallback_b = resource_heap_fallback_binding(0);
    assert!(fallback_b.is_some());
    assert_eq!(fallback_b.and_then(decode_resource_binding), None);

    let (bound_slots, stored_limits) = run_two_table_draw(Some(500), Some(vec![(0, 3)]));
    assert_eq!(stored_limits, Some(vec![(0, 3)]));
    assert_eq!(
        bound_slots,
        vec![
            0,
            DESCRIPTOR_BINDING_PARAM_STRIDE,
            2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
        ]
    );

    let (fallback_slots, none_limits) = run_two_table_draw(Some(500), None);
    assert_eq!(none_limits, None);
    assert_eq!(
        fallback_slots,
        vec![0, 1, DESCRIPTOR_BINDING_PARAM_STRIDE + 1]
    );
}
