// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    DescriptorResourceRef, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsBackendConsumer, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats,
    PipelineHandle, PipelineResolver, PipelineResolverConfig, PipelineResolverFactory,
    PipelineResolverFactoryConsumer, PipelineStateDescriptor, PipelineTier, RecordedGpuOp,
    ResolvedPipeline, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
    StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::D3D12StaticSamplerDescRaw;
use crate::guids::IID_ID3D12DEVICE;
use crate::rootsig::{RootSignatureModel, RootSignatureVersion};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::tests_sampler_heap::{SplitSlotResolverFactory, sampler_desc_with_address};
use crate::tests_samplers::{build_draw_fixture, create_live_sampler_heap, ok_live};

struct InlineSamplerResolver {
    sampler_slots: u32,
    inline_samplers: Vec<InlineSamplerBinding>,
}

impl PipelineResolver for InlineSamplerResolver {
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
        Some(self.sampler_slots)
    }

    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        Some(self.inline_samplers.clone())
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

struct InlineSamplerResolverFactory {
    sampler_slots: u32,
    inline_samplers: Vec<InlineSamplerBinding>,
}

impl PipelineResolverFactory for InlineSamplerResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(InlineSamplerResolver {
            sampler_slots: self.sampler_slots,
            inline_samplers: self.inline_samplers.clone(),
        }))
    }
}

fn create_static_border_root_sig(module: &D3D12XModule, dev: CreatedComObject) -> CreatedComObject {
    let static_sampler_raw = D3D12StaticSamplerDescRaw {
        filter: 0x15,
        address_u: 4,
        address_v: 4,
        address_w: 4,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 1,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 8.0f32.to_bits(),
        shader_register: 0,
        register_space: 0,
        shader_visibility: 0,
    };
    let rs_model = RootSignatureModel {
        version: RootSignatureVersion::V1_0,
        parameters: Vec::new(),
        static_samplers: vec![static_sampler_raw],
        flags: 0,
    };
    let Ok(rs_blob) = rs_model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let Ok(rs_len) = u64::try_from(rs_blob.len()) else {
        panic!("root signature blob length must fit in u64");
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        16,
        &[
            0,
            ptr_u64(rs_blob.as_ptr()),
            rs_len,
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

fn submitted_set2_samplers(mock: &Arc<Mutex<MockGpuState>>) -> Vec<(u32, SamplerAddressMode)> {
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
}

#[test]
fn inline_pipeline_sampler_takes_priority_over_bound_heap_table_and_static_samplers() {
    clear_com_vtables();
    let inline_clamp = SamplerDesc {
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
        max_lod_bits: 12.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    };

    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(InlineSamplerResolverFactory {
        sampler_slots: 2,
        inline_samplers: vec![InlineSamplerBinding {
            set: 2,
            binding: 0,
            desc: inline_clamp,
        }],
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let Ok(samp_mem) = GuestBuffer::new_zeroed(2 * 16) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, samp_shader) = create_live_sampler_heap(&module, dev, 2, &samp_mem);
    let repeat_slot0 = sampler_desc_with_address(1, 0x15);
    let mirror_slot1 = sampler_desc_with_address(2, 0x15);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const repeat_slot0), samp_host],
    );
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const mirror_slot1), samp_host + 16],
    );

    let rs = create_static_border_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);
    let rs_p = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    let samp_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, samp_heap.handle);
    let heap_ptrs = [ptr_u64(&raw const samp_p)];
    ok_slot(&module, draw.cmd, 34, &[ptr_u64(&raw const rs_p)]);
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

    assert_eq!(
        submitted_set2_samplers(&mock),
        vec![
            (0, SamplerAddressMode::ClampToEdge),
            (1, SamplerAddressMode::MirroredRepeat),
        ]
    );

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        rs,
        samp_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn bound_sampler_heap_fills_slots_beyond_partial_explicit_sampler_table() {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(SplitSlotResolverFactory {
        descriptor_slots: 1,
        sampler_slots: 2,
    }));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let Ok(samp_mem) = GuestBuffer::new_zeroed(3 * 16) else {
        panic!("sampler heap buf alloc failed");
    };
    let (samp_heap, samp_host, samp_shader) = create_live_sampler_heap(&module, dev, 3, &samp_mem);
    let repeat_slot0 = sampler_desc_with_address(1, 0x15);
    let mirror_slot1 = sampler_desc_with_address(2, 0x15);
    let clamp_slot2 = sampler_desc_with_address(3, 0x15);
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const repeat_slot0), samp_host],
    );
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const mirror_slot1), samp_host + 16],
    );
    ok_live(
        &module,
        dev,
        22,
        &[ptr_u64(&raw const clamp_slot2), samp_host + 2 * 16],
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
    ok_slot(&module, draw.cmd, 36, &[0, samp_shader + 2 * 16]);
    ok_slot(&module, draw.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&module, draw.cmd, 9, &[]);

    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, draw.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&module, draw.queue, 10, &[1, ptr_u64(lists.as_ptr())]);

    assert_eq!(
        submitted_set2_samplers(&mock),
        vec![
            (0, SamplerAddressMode::ClampToEdge),
            (1, SamplerAddressMode::MirroredRepeat),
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
