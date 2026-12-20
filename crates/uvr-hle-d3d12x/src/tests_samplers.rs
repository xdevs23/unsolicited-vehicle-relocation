// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{
    CompareOp, DESCRIPTOR_BINDING_PARAM_STRIDE, DescriptorBindingWrite, DescriptorResourceRef,
    GraphicsBackendConsumer, PipelineResolverFactoryConsumer, RecordedGpuOp, SamplerAddressMode,
    SamplerBorderColor, SamplerDesc, SamplerFilter,
};
use uvr_gfx10_desc::decode_gfx10_sampler_descriptor;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc,
    D3D12ConsoleSamplerDesc, D3D12DescriptorHeapDesc, D3D12SamplerDesc, D3D12StaticSamplerDescRaw,
    descriptor_increment_size,
};
use crate::descriptor_mem::{SamplerSlotState, decode_raw_sampler_bytes};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::rootsig::{
    DescriptorRangeModel, RootParameterKind, RootParameterModel, RootSignatureModel,
    RootSignatureVersion,
};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

pub(crate) struct DrawFixture {
    pub rt: CreatedComObject,
    pub rtv_heap: CreatedComObject,
    pub rtv_cpu: u64,
    pub pso: CreatedComObject,
    pub queue: CreatedComObject,
    pub alloc: CreatedComObject,
    pub cmd: CreatedComObject,
}

pub(crate) fn create_live_sampler_heap(
    module: &D3D12XModule,
    dev: CreatedComObject,
    count: u32,
    backing: &GuestBuffer,
) -> (CreatedComObject, u64, u64) {
    let desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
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
        panic!("unexpected callback");
    };
    let Some(heap) = res.created_object else {
        panic!("expected sampler descriptor heap");
    };
    let host = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let shader = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    (heap, host, shader)
}

pub(crate) fn ok_live(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) {
    let outcome = module.invoke_com_with_context(
        obj.iface_id,
        obj.handle,
        slot,
        args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(res) = outcome else {
        panic!("unexpected callback on slot {slot}");
    };
    assert_eq!(res.return_value, HRESULT_S_OK);
}

pub(crate) fn build_draw_fixture(module: &D3D12XModule, dev: CreatedComObject) -> DrawFixture {
    let rt = committed_resource(
        module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(32, 32, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let mut out = 0u64;
    let rtv_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: 0,
        node_mask: 1,
    };
    let rtv_heap = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const rtv_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_cpu = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(module, dev, 20, &[ptr_u64(&raw const rt_proxy), 0, rtv_cpu]);

    let vs = make_dummy_dxbc(&[(b"SHEX", b"samp_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = create_com_obj(
        module,
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = create_com_obj(
        module,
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
    DrawFixture {
        rt,
        rtv_heap,
        rtv_cpu,
        pso,
        queue,
        alloc,
        cmd,
    }
}

fn create_static_sampler_root_sig(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> CreatedComObject {
    let static_sampler_raw = D3D12StaticSamplerDescRaw {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 1,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: f32::MAX.to_bits(),
        shader_register: 5,
        register_space: 0,
        shader_visibility: 0,
    };
    let rs_model = RootSignatureModel {
        version: RootSignatureVersion::V1_0,
        parameters: vec![RootParameterModel {
            shader_visibility: 0,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRangeModel {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                num_descriptors: 3,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: vec![static_sampler_raw],
        flags: 0,
    };
    let Ok(rs_blob) = rs_model.serialize_dxbc() else {
        panic!("root signature serialize failed");
    };
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        16,
        &[
            0,
            ptr_u64(rs_blob.as_ptr()),
            u64::try_from(rs_blob.len()).unwrap_or(0),
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

fn expected_sampler_writes() -> Vec<DescriptorBindingWrite> {
    vec![
        DescriptorBindingWrite {
            set: 2,
            binding: 6,
            resource: DescriptorResourceRef::Sampler(SamplerDesc {
                mag_filter: SamplerFilter::Nearest,
                min_filter: SamplerFilter::Nearest,
                mipmap_mode: SamplerFilter::Nearest,
                address_u: SamplerAddressMode::ClampToEdge,
                address_v: SamplerAddressMode::ClampToEdge,
                address_w: SamplerAddressMode::ClampToEdge,
                mip_lod_bias_bits: 0.25f32.to_bits(),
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
            binding: 6 + DESCRIPTOR_BINDING_PARAM_STRIDE,
            resource: DescriptorResourceRef::Sampler(SamplerDesc {
                mag_filter: SamplerFilter::Linear,
                min_filter: SamplerFilter::Linear,
                mipmap_mode: SamplerFilter::Linear,
                address_u: SamplerAddressMode::Repeat,
                address_v: SamplerAddressMode::ClampToBorder,
                address_w: SamplerAddressMode::MirrorClampToEdge,
                mip_lod_bias_bits: (-1.0f32).to_bits(),
                anisotropy_enable: true,
                max_anisotropy: 16,
                compare_op: Some(CompareOp::LessOrEqual),
                min_lod_bits: 0.5f32.to_bits(),
                max_lod_bits: 12.0f32.to_bits(),
                border_color: SamplerBorderColor::OpaqueWhite,
            }),
        },
        DescriptorBindingWrite {
            set: 2,
            binding: 6 + 2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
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
        DescriptorBindingWrite {
            set: 2,
            binding: 5,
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
                max_lod_bits: f32::MAX.to_bits(),
                border_color: SamplerBorderColor::OpaqueBlack,
            }),
        },
    ]
}

#[test]
fn decodes_raw_gfx10_sampler_descriptor_fields_and_signed_lod_bias() {
    let neg_half_bias = u32::from(0x3F80u16);
    let w0 = 5u32 | (6u32 << 3) | (1u32 << 6) | (3u32 << 9) | (3u32 << 12);
    let w1 = 256u32 | (1024u32 << 12);
    let w2 = neg_half_bias | (3u32 << 20) | (2u32 << 26);
    let w3 = 2u32 << 30;
    let Some(decoded) = decode_gfx10_sampler_descriptor([w0, w1, w2, w3]) else {
        panic!("expected valid GFX10 sampler descriptor");
    };
    assert_eq!(decoded.address_u, SamplerAddressMode::MirrorClampToEdge);
    assert_eq!(decoded.address_v, SamplerAddressMode::ClampToBorder);
    assert_eq!(decoded.address_w, SamplerAddressMode::MirroredRepeat);
    assert!(decoded.anisotropy_enable);
    assert_eq!(decoded.max_anisotropy, 8);
    assert_eq!(decoded.compare_op, Some(CompareOp::LessOrEqual));
    assert_eq!(decoded.min_lod_bits, 1.0f32.to_bits());
    assert_eq!(decoded.max_lod_bits, 4.0f32.to_bits());
    assert_eq!(decoded.mip_lod_bias_bits, (-0.5f32).to_bits());
    assert_eq!(decoded.mag_filter, SamplerFilter::Linear);
    assert_eq!(decoded.min_filter, SamplerFilter::Nearest);
    assert_eq!(decoded.mipmap_mode, SamplerFilter::Linear);
    assert_eq!(decoded.border_color, SamplerBorderColor::OpaqueWhite);

    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&w0.to_le_bytes());
    raw[4..8].copy_from_slice(&w1.to_le_bytes());
    raw[8..12].copy_from_slice(&w2.to_le_bytes());
    raw[12..16].copy_from_slice(&w3.to_le_bytes());
    assert_eq!(
        decode_raw_sampler_bytes(raw),
        Some(SamplerSlotState::Valid(decoded))
    );
    assert_eq!(
        decode_raw_sampler_bytes([0u8; 16]),
        Some(SamplerSlotState::Zeroed)
    );
}

fn populate_sampler_heaps(
    module: &D3D12XModule,
    dev: CreatedComObject,
    src_host: u64,
    dst_host: u64,
    dst_mem: &GuestBuffer,
    inc: u64,
) {
    let point_clamp = D3D12ConsoleSamplerDesc {
        filter_reduction: 0,
        mag_filter: 2,
        min_filter: 2,
        mip_filter: 1,
        z_filter: 1,
        mip_lod_bias: 0.25,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        min_lod: 0.0,
        max_lod: 8.0,
        border_color: 1,
        comparison_func: 1,
        max_anisotropy: 1,
    };
    ok_live(
        module,
        dev,
        61,
        &[ptr_u64(&raw const point_clamp), src_host],
    );

    let aniso_cmp = D3D12SamplerDesc {
        filter: 0xD5,
        address_u: 1,
        address_v: 4,
        address_w: 5,
        mip_lod_bias: -1.0,
        max_anisotropy: 16,
        comparison_func: 4,
        border_color: [1.0, 1.0, 1.0, 1.0],
        min_lod: 0.5,
        max_lod: 12.0,
    };
    ok_live(
        module,
        dev,
        22,
        &[ptr_u64(&raw const aniso_cmp), src_host + inc],
    );
    ok_live(
        module,
        dev,
        24,
        &[
            2,
            dst_host,
            src_host,
            u64::from(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
        ],
    );

    let inc_usize = usize::try_from(inc).unwrap_or(16);
    let mut raw_ssharp = [0u8; 16];
    raw_ssharp[0..4].copy_from_slice(&(2u32 | (2u32 << 3) | (2u32 << 6)).to_le_bytes());
    raw_ssharp[4..8].copy_from_slice(&(512u32 << 12).to_le_bytes());
    raw_ssharp[8..12].copy_from_slice(&((1u32 << 20) | (1u32 << 22) | (1u32 << 26)).to_le_bytes());
    raw_ssharp[12..16].copy_from_slice(&(1u32 << 30).to_le_bytes());
    assert!(dst_mem.write_at(2 * inc_usize, &raw_ssharp));
}

#[test]
fn create_sampler_copy_and_static_samplers_emit_vulkan_sampler_writes() {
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
    let Ok(src_mem) = GuestBuffer::new_zeroed(3 * inc_usize) else {
        panic!("src sampler buf alloc failed");
    };
    let Ok(dst_mem) = GuestBuffer::new_zeroed(4 * inc_usize) else {
        panic!("dst sampler buf alloc failed");
    };
    let (src_heap, src_host, _) = create_live_sampler_heap(&module, dev, 3, &src_mem);
    let (dst_heap, dst_host, dst_shader) = create_live_sampler_heap(&module, dev, 4, &dst_mem);
    populate_sampler_heaps(&module, dev, src_host, dst_host, &dst_mem, inc);

    let rs = create_static_sampler_root_sig(&module, dev);
    let draw = build_draw_fixture(&module, dev);
    let rs_p = make_proxy(ComInterfaceId::D3D12RootSignature, rs.handle);
    ok_slot(&module, draw.cmd, 34, &[ptr_u64(&raw const rs_p)]);
    ok_slot(
        &module,
        draw.cmd,
        50,
        &[1, ptr_u64(&raw const draw.rtv_cpu), 1, 0],
    );
    ok_slot(&module, draw.cmd, 20, &[4]);
    ok_slot(&module, draw.cmd, 36, &[0, dst_shader]);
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
    assert_eq!(binds, vec![expected_sampler_writes()]);

    for obj in [
        draw.cmd,
        draw.alloc,
        draw.queue,
        draw.pso,
        draw.rtv_heap,
        draw.rt,
        rs,
        dst_heap,
        src_heap,
        dev,
    ] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
