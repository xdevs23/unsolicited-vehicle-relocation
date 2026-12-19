// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DescriptorBindingWrite, DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport,
    FramePaceSample, GfxError, GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding,
    PipelineCacheStats, PipelineHandle, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineResolverFactoryConsumer, PipelineStateDescriptor,
    PipelineTier, RecordedGpuOp, ResolvedPipeline, SamplerAddressMode, SamplerBorderColor,
    SamplerDesc, SamplerFilter, StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12DescriptorHeapDesc, D3D12ResourceDesc, D3D12SamplerDesc, DxgiSampleDesc,
    descriptor_increment_size,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::guids::IID_ID3D12DEVICE;
use crate::state::CbvSrvUavDescriptor;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_samplers::{build_draw_fixture, create_live_sampler_heap, ok_live};

fn expected_bound_heap_sampler_writes() -> Vec<DescriptorBindingWrite> {
    vec![
        DescriptorBindingWrite {
            set: 2,
            binding: 1,
            resource: DescriptorResourceRef::Sampler(SamplerDesc {
                mag_filter: SamplerFilter::Linear,
                min_filter: SamplerFilter::Linear,
                mipmap_mode: SamplerFilter::Linear,
                address_u: SamplerAddressMode::Repeat,
                address_v: SamplerAddressMode::Repeat,
                address_w: SamplerAddressMode::Repeat,
                mip_lod_bias_bits: 0.0f32.to_bits(),
                anisotropy_enable: false,
                max_anisotropy: 1,
                compare_op: None,
                min_lod_bits: 0.0f32.to_bits(),
                max_lod_bits: 8.0f32.to_bits(),
                border_color: SamplerBorderColor::OpaqueBlack,
            }),
        },
        DescriptorBindingWrite {
            set: 2,
            binding: 3,
            resource: DescriptorResourceRef::Sampler(SamplerDesc {
                mag_filter: SamplerFilter::Linear,
                min_filter: SamplerFilter::Linear,
                mipmap_mode: SamplerFilter::Nearest,
                address_u: SamplerAddressMode::ClampToEdge,
                address_v: SamplerAddressMode::ClampToEdge,
                address_w: SamplerAddressMode::ClampToEdge,
                mip_lod_bias_bits: 0.0f32.to_bits(),
                anisotropy_enable: false,
                max_anisotropy: 1,
                compare_op: None,
                min_lod_bits: 0.0f32.to_bits(),
                max_lod_bits: 2.0f32.to_bits(),
                border_color: SamplerBorderColor::OpaqueBlack,
            }),
        },
    ]
}

#[test]
fn bound_sampler_descriptor_heap_emits_set2_writes_without_root_table() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(16);
    let Ok(samp_mem) = GuestBuffer::new_zeroed(4 * inc_usize) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, _) = create_live_sampler_heap(&module, dev, 4, &samp_mem);

    let mut out = 0u64;
    let cbv_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let cbv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const cbv_desc), 0, ptr_u64(&raw mut out)],
    );

    let linear_wrap = D3D12SamplerDesc {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0, 0.0, 0.0, 1.0],
        min_lod: 0.0,
        max_lod: 8.0,
    };
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const linear_wrap), samp_host + inc],
    );

    let mut raw_ssharp = [0u8; 16];
    raw_ssharp[0..4].copy_from_slice(&(2u32 | (2u32 << 3) | (2u32 << 6)).to_le_bytes());
    raw_ssharp[4..8].copy_from_slice(&(512u32 << 12).to_le_bytes());
    raw_ssharp[8..12].copy_from_slice(&((1u32 << 20) | (1u32 << 22) | (1u32 << 26)).to_le_bytes());
    raw_ssharp[12..16].copy_from_slice(&(1u32 << 30).to_le_bytes());
    assert!(samp_mem.write_at(3 * inc_usize, &raw_ssharp));

    let draw = build_draw_fixture(&module, dev);
    let cbv_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, cbv_heap.handle);
    let samp_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, samp_heap.handle);
    let heap_ptrs = [ptr_u64(&raw const cbv_p), ptr_u64(&raw const samp_p)];
    ok_slot(&module, draw.cmd, 32, &[2, ptr_u64(heap_ptrs.as_ptr())]);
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

    let binds: Vec<Vec<DescriptorBindingWrite>> = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::BindDescriptors(b) => Some(b.writes.clone()),
                _ => None,
            })
            .collect()
    };
    assert_eq!(binds, vec![expected_bound_heap_sampler_writes()]);

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        cbv_heap,
        samp_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

fn create_live_srv_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64) {
    let heap_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let outcome = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out)],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(created) = outcome else {
        panic!("unexpected callback");
    };
    let Some(heap) = created.created_object else {
        panic!("expected created descriptor heap");
    };
    let srv_gpu = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    (heap, srv_gpu)
}

#[test]
fn bounded_descriptor_table_scan_skips_non_descriptor_slots_and_reads_following_entries() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let heap_buf = match GuestBuffer::new_zeroed(4 * 32) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer failed: {err}"),
    };
    let (heap, srv_gpu) = create_live_srv_heap(&module, dev, &heap_buf);

    let mut slot0_garbage = [0u8; 32];
    slot0_garbage[0] = 0x1F;
    assert!(heap_buf.write_at(0, &slot0_garbage));

    let tex_backing = match GuestBuffer::new_zeroed(4096) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer failed: {err}"),
    };
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 16,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 61,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0x100,
        ..D3D12ResourceDesc::default()
    };
    let mut tex_out = 0u64;
    let tex = create_com_obj(
        &module,
        dev,
        133,
        &[
            tex_backing.addr(),
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut tex_out),
        ],
    );
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
    let srv_outcome = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, heap_buf.addr() + 32],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    assert!(matches!(srv_outcome, ComInvokeOutcome::Completed(_)));

    let tables = match module.inner.lock_tables() {
        Ok(g) => g,
        Err(err) => panic!("tables poisoned: {err}"),
    };
    let mut cache = DescriptorTableCache::new(&tables, dev.handle);
    assert_eq!(
        cache.get_or_scan(&tables, srv_gpu, true, None).as_ref(),
        &[]
    );
    assert_eq!(
        cache.get_or_scan(&tables, srv_gpu, true, Some(4)).as_ref(),
        &[(
            1,
            CbvSrvUavDescriptor::Image {
                resource_handle: tex.handle,
                is_uav: false,
                view: None,
            }
        )]
    );
    drop(tables);
    module.release_com(tex.iface_id, tex.handle);
    module.release_com(heap.iface_id, heap.handle);
    module.release_com(dev.iface_id, dev.handle);
}

struct SplitSlotResolver {
    descriptor_slots: u32,
    sampler_slots: u32,
}

impl PipelineResolver for SplitSlotResolver {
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
        Some(self.descriptor_slots)
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        Some(self.sampler_slots)
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        Some(Vec::new())
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

pub(crate) struct SplitSlotResolverFactory {
    pub descriptor_slots: u32,
    pub sampler_slots: u32,
}

impl PipelineResolverFactory for SplitSlotResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(SplitSlotResolver {
            descriptor_slots: self.descriptor_slots,
            sampler_slots: self.sampler_slots,
        }))
    }
}

pub(crate) fn sampler_desc_with_address(address: u32, filter: u32) -> D3D12SamplerDesc {
    D3D12SamplerDesc {
        filter,
        address_u: address,
        address_v: address,
        address_w: address,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0, 0.0, 0.0, 1.0],
        min_lod: 0.0,
        max_lod: 8.0,
    }
}

#[test]
fn sixteen_byte_sampler_heap_preserves_adjacent_slots_and_uses_sampler_slot_limit() {
    clear_com_vtables();
    assert_eq!(
        descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
        16
    );
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(SplitSlotResolverFactory {
        descriptor_slots: 1,
        sampler_slots: 4,
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let Ok(samp_mem) = GuestBuffer::new_zeroed(4 * 16) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, samp_shader) = create_live_sampler_heap(&module, dev, 4, &samp_mem);
    let slots = [
        sampler_desc_with_address(1, 0x15),
        sampler_desc_with_address(2, 0x00),
        sampler_desc_with_address(4, 0x15),
        sampler_desc_with_address(3, 0x15),
    ];
    for (idx, desc) in slots.iter().enumerate() {
        let offset = u64::try_from(idx * 16).unwrap_or(0);
        ok_live(&module, dev, 22, &[ptr_u64(desc), samp_host + offset]);
    }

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
    ok_slot(&module, draw.cmd, 36, &[0, samp_shader]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    let writes: Vec<(u32, SamplerAddressMode)> = {
        let Ok(guard) = mock.lock() else {
            panic!("mock lock poisoned");
        };
        guard
            .submitted_ops
            .iter()
            .filter_map(|op| match op {
                RecordedGpuOp::BindDescriptors(b) => Some(&b.writes),
                _ => None,
            })
            .flatten()
            .filter_map(|w| match w.resource {
                DescriptorResourceRef::Sampler(s) if w.set == 2 => Some((w.binding, s.address_v)),
                _ => None,
            })
            .collect()
    };
    assert_eq!(
        writes,
        vec![
            (0, SamplerAddressMode::Repeat),
            (1, SamplerAddressMode::MirroredRepeat),
            (2, SamplerAddressMode::ClampToBorder),
            (3, SamplerAddressMode::ClampToEdge),
        ]
    );

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        samp_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
