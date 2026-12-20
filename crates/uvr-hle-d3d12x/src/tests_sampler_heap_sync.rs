// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    BindDescriptorsOp, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats,
    PipelineHandle, PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineStateDescriptor, PipelineTier, RecordedGpuOp,
    ResolvedPipeline, RootArgumentKind, RootArgumentLayout, SamplerAddressMode, StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::D3D12CommandQueueDesc;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_sampler_heap::sampler_desc_with_address;
use crate::tests_samplers::{build_draw_fixture, create_live_sampler_heap, ok_live};

struct SamplerHeapPipelineResolver;

impl PipelineResolver for SamplerHeapPipelineResolver {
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
        Some(1)
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(0)
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        Some(Vec::new())
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        true
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

struct SamplerHeapPipelineResolverFactory;

impl PipelineResolverFactory for SamplerHeapPipelineResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(SamplerHeapPipelineResolver))
    }
}

fn create_root_sig_from_model(
    module: &D3D12XModule,
    dev: CreatedComObject,
    model: &RootSignatureModel,
) -> (u64, Option<CreatedComObject>) {
    let Ok(blob) = model.serialize_dxbc() else {
        panic!("root signature model must serialize");
    };
    let mut out = 0u64;
    let res = module.invoke_com(
        dev.iface_id,
        dev.handle,
        16,
        &[
            0,
            ptr_u64(blob.as_ptr()),
            u64::try_from(blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    (res.return_value, res.created_object)
}

fn two_constant_param_root_sig_model() -> RootSignatureModel {
    RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Constants {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 2,
                },
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                    range_type: 0,
                    num_descriptors: 4,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
            RootParameterModel {
                shader_visibility: 0,
                kind: RootParameterKind::Constants {
                    shader_register: 1,
                    register_space: 0,
                    num_32bit_values: 4,
                },
            },
        ],
        static_samplers: Vec::new(),
        flags: 0,
    }
}

fn assert_pso_root_layout(
    module: &D3D12XModule,
    dev: CreatedComObject,
    rs_proxy_addr: u64,
) -> CreatedComObject {
    let vs_bc = make_dummy_dxbc(&[(b"SHEX", b"root_const_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        root_signature_ptr: rs_proxy_addr,
        vs: bytecode_ref(&vs_bc),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let pso = create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let expected_layout = RootArgumentLayout::new(vec![
        RootArgumentKind::RootConstants {
            num_32bit_values: 2,
        },
        RootArgumentKind::DescriptorTable {
            num_descriptors: Some(4),
            is_sampler: false,
        },
        RootArgumentKind::RootConstants {
            num_32bit_values: 4,
        },
    ]);
    let Ok(tables) = module.inner.lock_tables() else {
        panic!("tables lock poisoned");
    };
    let Some(pso_state) = tables.pipeline_states.get(&pso.handle) else {
        panic!("missing PSO state");
    };
    assert_eq!(
        pso_state.descriptor.root_argument_layout.as_ref(),
        Some(&expected_layout)
    );
    pso
}

fn assert_rejects_oversized_root_constants(module: &D3D12XModule, dev: CreatedComObject) {
    let oversized = RootSignatureModel {
        version: RootSignatureVersion::V1_1,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::Constants {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 65,
            },
        }],
        static_samplers: Vec::new(),
        flags: 0,
    };
    let (over_hr, over_obj) = create_root_sig_from_model(module, dev, &oversized);
    assert_eq!(over_hr, HRESULT_E_INVALIDARG);
    assert!(over_obj.is_none());
}

#[test]
fn root_constants_use_per_parameter_offsets_validate_bounds_and_propagate_to_pso() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let (hr, maybe_rs) =
        create_root_sig_from_model(&module, dev, &two_constant_param_root_sig_model());
    assert_eq!(hr, HRESULT_S_OK);
    let Some(rs) = maybe_rs else {
        panic!("expected root signature object");
    };
    assert_rejects_oversized_root_constants(&module, dev);

    let rs_proxy = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let pso = assert_pso_root_layout(&module, dev, ptr_u64(&raw const rs_proxy));

    let mut out = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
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
            ptr_u64(&raw mut out),
        ],
    );

    ok_slot(&module, cmd, 38, &[0, 0xDEAD_BEEF, 0]);
    ok_slot(&module, cmd, 34, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&module, cmd, 38, &[0, 0x1111_0000, 0]);
    ok_slot(&module, cmd, 38, &[0, 0x1111_0001, 1]);
    let p2_vals = [0x2222_0000u32, 0x2222_0001, 0x2222_0002, 0x2222_0003];
    ok_slot(&module, cmd, 40, &[2, 4, ptr_u64(p2_vals.as_ptr()), 0]);

    for (slot, args) in [
        (38, vec![1, 0xBAD0_0001, 0]),
        (38, vec![0, 0xBAD0_0002, 2]),
        (40, vec![2, 2, ptr_u64(p2_vals.as_ptr()), 3]),
    ] {
        assert_eq!(
            module
                .invoke_com(cmd.iface_id, cmd.handle, slot, &args)
                .return_value,
            HRESULT_E_INVALIDARG
        );
    }

    ok_slot(&module, cmd, 33, &[ptr_u64(&raw const rs_proxy)]);
    ok_slot(&module, cmd, 37, &[0, 0xAAAA_0001, 1]);
    let comp_vals = [0xBBBB_0002u32, 0xBBBB_0003];
    ok_slot(&module, cmd, 39, &[2, 2, ptr_u64(comp_vals.as_ptr()), 1]);

    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(cmd_state) = tables.command_lists.get(&cmd.handle) else {
            panic!("missing cmd state");
        };
        assert_eq!(
            cmd_state.graphics_root_constants,
            vec![
                0x1111_0000,
                0x1111_0001,
                0x2222_0000,
                0x2222_0001,
                0x2222_0002,
                0x2222_0003,
            ]
        );
        assert_eq!(
            cmd_state.compute_root_constants,
            vec![0, 0xAAAA_0001, 0, 0xBBBB_0002, 0xBBBB_0003]
        );
    }

    for obj in [cmd, alloc, queue, pso, rs, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn assert_first_sampler_heap_sync(
    mock: &Arc<Mutex<MockGpuState>>,
) -> uvr_gfx_core::SamplerHeapSetHandle {
    let Ok(guard) = mock.lock() else {
        panic!("mock lock poisoned");
    };
    assert_eq!(guard.created_sampler_heaps.len(), 1);
    let (handle, count) = guard.created_sampler_heaps[0];
    assert_eq!(count, 4);
    assert_eq!(guard.sampler_heap_updates.len(), 1);
    assert_eq!(guard.sampler_heap_updates[0].0, handle);
    let updated: Vec<(u32, SamplerAddressMode)> = guard.sampler_heap_updates[0]
        .1
        .iter()
        .map(|u| (u.index, u.sampler.address_u))
        .collect();
    assert_eq!(
        updated,
        vec![
            (0, SamplerAddressMode::Repeat),
            (3, SamplerAddressMode::ClampToEdge),
        ]
    );
    let binds: Vec<&BindDescriptorsOp> = guard
        .submitted_ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(binds.len(), 1);
    assert_eq!(binds[0].sampler_heap, Some(handle));
    assert!(binds[0].writes.iter().all(|w| w.set != 2));
    handle
}

#[test]
fn submit_time_sampler_heap_sync_diffs_updates_skips_legacy_set2_and_destroys_on_release() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(SamplerHeapPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let Ok(samp_mem) = GuestBuffer::new_zeroed(4 * 16) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, _) = create_live_sampler_heap(&module, dev, 4, &samp_mem);
    let slot0_repeat = sampler_desc_with_address(1, 0x15);
    let slot3_clamp = sampler_desc_with_address(3, 0x15);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const slot0_repeat), samp_host],
    );
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const slot3_clamp), samp_host + 3 * 16],
    );

    let draw = build_draw_fixture(&module, dev);
    let samp_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, samp_heap.handle);
    let heap_ptrs = [ptr_u64(&raw const samp_p)];
    ok_slot(&module, draw.cmd, 32, &[1, ptr_u64(heap_ptrs.as_ptr())]);
    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let heap_set_handle = assert_first_sampler_heap_sync(&mock);

    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.created_sampler_heaps.len(), 1);
        assert_eq!(guard.sampler_heap_updates.len(), 1);
    }

    let slot3_mirror = sampler_desc_with_address(2, 0x15);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const slot3_mirror), samp_host + 3 * 16],
    );
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.created_sampler_heaps.len(), 1);
        assert_eq!(guard.sampler_heap_updates.len(), 2);
        assert_eq!(guard.sampler_heap_updates[1].0, heap_set_handle);
        let diff: Vec<(u32, SamplerAddressMode)> = guard.sampler_heap_updates[1]
            .1
            .iter()
            .map(|u| (u.index, u.sampler.address_u))
            .collect();
        assert_eq!(diff, vec![(3, SamplerAddressMode::MirroredRepeat)]);
        assert_eq!(guard.destroyed_sampler_heaps, []);
    }

    module.release_com(samp_heap.iface_id, samp_heap.handle);
    {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        assert_eq!(guard.destroyed_sampler_heaps, vec![heap_set_handle]);
    }

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
