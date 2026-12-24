// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError, GraphicsDevice,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor, PipelineTier,
    ResolvedPipeline, StageBytecodeRef,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandSignatureDesc, D3D12ConstantBufferViewDesc,
    D3D12DescriptorHeapDesc, D3D12IndirectArgumentDescRaw, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::{
    D3D12ComputePipelineStateDescRaw, D3D12GraphicsPipelineStateDescRaw,
    D3D12PipelineStateStreamDescRaw,
};
use crate::srv_decode::{D3D12_SRV_DIMENSION_BUFFER, D3D12ShaderResourceViewDescRaw};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc, push_stream_shader};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

pub(crate) const HEAP_MARKER: &[u8] = b"use_res_heap";
pub(crate) const HEAP_SAMPLED_MARKER: &[u8] = b"use_res_heap_srv";
pub(crate) const HEAP_STORAGE_MARKER: &[u8] = b"use_res_heap_uav";
pub(crate) const TABLE_STORAGE_MARKER: &[u8] = b"table_uav_at_1";
pub(crate) const TABLE_LOAD_ONLY_MARKER: &[u8] = b"table_srv_only_at_0";
pub(crate) const TABLE_DUAL_IMAGE_MARKER: &[u8] = b"table_dual_at_1";
pub(super) const PLAIN_MARKER: &[u8] = b"plain_pipe";

const LIVE_CTX: ComInvokeContext = ComInvokeContext {
    has_host_allocator: true,
    host_alloc_result: None,
    com_alloc_result: None,
    guest_callback_result: None,
};

pub(super) struct DualResourceHeapResolver;

impl DualResourceHeapResolver {
    fn handle_for(raw: u64) -> PipelineHandle {
        let Some(nz) = NonZeroU64::new(raw) else {
            panic!("constant handle must be non-zero");
        };
        PipelineHandle::new(nz)
    }

    fn has_marker(bytes: &[u8], marker: &[u8]) -> bool {
        bytes.windows(marker.len()).any(|window| window == marker)
    }

    fn stage_handle(bytes: &[u8]) -> u64 {
        if Self::has_marker(bytes, HEAP_SAMPLED_MARKER) {
            4
        } else if Self::has_marker(bytes, HEAP_STORAGE_MARKER) {
            6
        } else if Self::has_marker(bytes, TABLE_DUAL_IMAGE_MARKER) {
            7
        } else if Self::has_marker(bytes, TABLE_LOAD_ONLY_MARKER) {
            5
        } else if Self::has_marker(bytes, TABLE_STORAGE_MARKER) {
            3
        } else if Self::has_marker(bytes, HEAP_MARKER) {
            2
        } else {
            1
        }
    }
}

impl PipelineResolver for DualResourceHeapResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        let raw = stages
            .iter()
            .map(|s| Self::stage_handle(s.bytes))
            .max()
            .unwrap_or(1);
        Ok(ResolvedPipeline {
            handle: Self::handle_for(raw),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: Self::handle_for(Self::stage_handle(stage.bytes)),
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
    fn pipeline_descriptor_slot_count(&self, handle: PipelineHandle) -> Option<u32> {
        Some(match handle.get() {
            3 | 7 => 2,
            5 => 1,
            _ => 0,
        })
    }
    fn pipeline_fixed_sampled_image_bindings(&self, handle: PipelineHandle) -> Vec<u32> {
        match handle.get() {
            5 => vec![0],
            7 => vec![0, 1],
            _ => Vec::new(),
        }
    }
    fn pipeline_fixed_storage_image_bindings(&self, handle: PipelineHandle) -> Vec<u32> {
        match handle.get() {
            3 | 7 => vec![1],
            _ => Vec::new(),
        }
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
        false
    }
    fn pipeline_uses_resource_heap(&self, handle: PipelineHandle) -> bool {
        handle.get().is_multiple_of(2)
    }
    fn pipeline_uses_resource_heap_sampled_images(&self, handle: PipelineHandle) -> bool {
        matches!(handle.get(), 2 | 4)
    }
    fn pipeline_uses_resource_heap_storage_images(&self, handle: PipelineHandle) -> bool {
        matches!(handle.get(), 2 | 6)
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        Some([8, 8, 1])
    }
}

pub(crate) struct DualResourceHeapResolverFactory;

impl PipelineResolverFactory for DualResourceHeapResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        _: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(DualResourceHeapResolver))
    }
}

pub(crate) fn ok_live(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = module.invoke_com_with_context(obj.iface_id, obj.handle, slot, args, LIVE_CTX);
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback on slot {slot}");
    };
    assert_eq!(res.return_value, HRESULT_S_OK);
}

pub(crate) fn new_guest_buf(len: usize) -> GuestBuffer {
    match GuestBuffer::new_zeroed(len) {
        Ok(buf) => buf,
        Err(err) => panic!("guest buffer allocation failed: {err}"),
    }
}

pub(crate) fn create_live_resource_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    count: u32,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: count,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out = 0u64;
    let outcome = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backing.addr()),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback creating resource heap");
    };
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(heap) = res.created_object else {
        panic!("expected resource descriptor heap");
    };
    let cpu = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let gpu = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    (heap, cpu, gpu)
}

pub(super) fn buf_resource_desc(size: u64, flags: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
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
        flags,
        ..D3D12ResourceDesc::default()
    }
}

pub(super) fn create_gfx_pso(
    module: &D3D12XModule,
    dev: CreatedComObject,
    marker: &[u8],
) -> CreatedComObject {
    let vs = make_dummy_dxbc(&[(b"SHEX", marker)]);
    let desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        num_render_targets: 1,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

pub(crate) fn create_comp_pso(
    module: &D3D12XModule,
    dev: CreatedComObject,
    marker: &[u8],
) -> CreatedComObject {
    let cs = make_dummy_dxbc(&[(b"SHEX", marker)]);
    let desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        11,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

pub(super) fn create_mesh_pso(
    module: &D3D12XModule,
    dev: CreatedComObject,
    marker: &[u8],
) -> CreatedComObject {
    let ms = make_dummy_dxbc(&[(b"SHEX", marker)]);
    let ps = make_dummy_dxbc(&[(b"SHEX", b"mesh_ps")]);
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
    create_com_obj(
        module,
        dev,
        47,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out)],
    )
}

pub(super) fn create_cmd_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
    stride: u32,
    arg_type: u32,
) -> CreatedComObject {
    let arg = D3D12IndirectArgumentDescRaw {
        arg_type,
        ..D3D12IndirectArgumentDescRaw::default()
    };
    let desc = D3D12CommandSignatureDesc {
        byte_stride: stride,
        num_argument_descs: 1,
        argument_descs_ptr: ptr_u64(&raw const arg),
        node_mask: 1,
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        41,
        &[ptr_u64(&raw const desc), 0, 0, ptr_u64(&raw mut out)],
    )
}

pub(super) fn write_buf_srv_live(
    module: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    first_elem: u64,
    num_elems: u32,
    stride: u32,
    dest_cpu: u64,
) {
    let res_p = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
    let srv = D3D12ShaderResourceViewDescRaw {
        format: 0,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        payload_u64: first_elem,
        payload_w2: num_elems,
        payload_w3: stride,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    ok_live(
        module,
        dev,
        18,
        &[ptr_u64(&raw const res_p), ptr_u64(&raw const srv), dest_cpu],
    );
}

pub(crate) fn write_tex_srv_live(
    module: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    dest_cpu: u64,
) {
    let res_p = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
    ok_live(module, dev, 18, &[ptr_u64(&raw const res_p), 0, dest_cpu]);
}

pub(crate) fn write_tex_uav_live(
    module: &D3D12XModule,
    dev: CreatedComObject,
    res: CreatedComObject,
    dest_cpu: u64,
) {
    let res_p = make_proxy(ComInterfaceId::D3D12Resource, res.handle);
    ok_live(
        module,
        dev,
        19,
        &[ptr_u64(&raw const res_p), 0, 0, dest_cpu],
    );
}

pub(crate) fn write_cbv_live(
    module: &D3D12XModule,
    dev: CreatedComObject,
    gpu_va: u64,
    size_in_bytes: u32,
    dest_cpu: u64,
) {
    let cbv = D3D12ConstantBufferViewDesc {
        buffer_location: gpu_va,
        size_in_bytes,
        pad0: 0,
    };
    ok_live(module, dev, 17, &[ptr_u64(&raw const cbv), dest_cpu]);
}

pub(super) fn encode_gfx10_vsharp(gpu_va: u64, stride: u32, num_records: u32) -> [u8; 32] {
    let lo = u32::try_from(gpu_va & 0xFFFF_FFFF).unwrap_or(0);
    let hi = u32::try_from((gpu_va >> 32) & 0xFFFF).unwrap_or(0);
    let w1 = hi | ((stride & 0x3FFF) << 16);
    let w3 = (1 << 12) | 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let words = [lo, w1, num_records, w3, 0, 0, 0, 0];
    let mut out = [0u8; 32];
    for (idx, word) in words.into_iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

pub(crate) fn submit_list_live(
    module: &D3D12XModule,
    queue: CreatedComObject,
    cmd: CreatedComObject,
) {
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(module, queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

pub(crate) fn bind_heap_on_cmd(
    module: &D3D12XModule,
    cmd: CreatedComObject,
    heap: CreatedComObject,
) {
    let heap_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, heap.handle);
    let ptrs = [ptr_u64(&raw const heap_p)];
    ok_slot(module, cmd, 32, &[1, ptr_u64(ptrs.as_ptr())]);
}
