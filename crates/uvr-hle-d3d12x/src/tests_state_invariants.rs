// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    ComponentSwizzle, DescriptorBindingWrite, DescriptorResourceRef, ImageUsageFlags,
    ImageViewKind, ImageViewSpec, PixelFormat, RecordedGpuOp, SamplerAddressMode,
    SamplerBorderColor, SamplerFilter,
};
use uvr_gfx10_desc::decode_gfx10_sampler_descriptor;
use uvr_runtime_core::ComDispatcher;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc, D3D12SamplerDesc,
    D3D12StaticSamplerDescRaw, DxgiSampleDesc, descriptor_increment_size,
};
use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::error::HRESULT_E_INVALIDARG;
use crate::sampler_decode::{decode_d3d12_sampler_desc, decode_d3d12_static_sampler};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12ShaderResourceViewDescRaw,
    D3D12UnorderedAccessViewDescRaw, decode_shader_4_component_mapping,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_buffer_element::packed_float_element;
use crate::tests_samplers::create_live_sampler_heap;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};
use crate::tests_uma_image_sync_state::guest_buf;

#[test]
fn gfx10_descriptor_type_dispatch_ignores_trailing_bytes_and_preserves_image_subresource_and_uav() {
    let va = 0x0000_2345_6789_0000u64;
    let mut vsharp_with_trailing = [0u8; 32];
    vsharp_with_trailing[0..4].copy_from_slice(&0x6789_0000u32.to_le_bytes());
    vsharp_with_trailing[4..8].copy_from_slice(&(0x2345u32 | (16u32 << 16)).to_le_bytes());
    vsharp_with_trailing[8..12].copy_from_slice(&4u32.to_le_bytes());
    vsharp_with_trailing[12..16].copy_from_slice(&0x0002_4FACu32.to_le_bytes());
    vsharp_with_trailing[16..20].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(vsharp_with_trailing, |_| None),
        Some(DescriptorSlotState::Valid(
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: 64,
                is_uav: false,
                element: packed_float_element(16),
            }
        ))
    );

    let addr256 = va >> 8;
    let Ok(w0) = u32::try_from(addr256 & 0xFFFF_FFFF) else {
        panic!("low 32-bit mask must fit in u32");
    };
    let Ok(w1) = u32::try_from((addr256 >> 32) & 0xFF) else {
        panic!("high 8-bit mask must fit in u32");
    };
    let identity_swizzle = 4u32 | (5u32 << 3) | (6u32 << 6) | (7u32 << 9);
    let w3_mip = identity_swizzle | (1u32 << 12) | (3u32 << 16) | (13u32 << 28);
    let w4_array = 5u32 | (2u32 << 16);
    let mut tsharp_subresource = [0u8; 32];
    tsharp_subresource[0..4].copy_from_slice(&w0.to_le_bytes());
    tsharp_subresource[4..8].copy_from_slice(&w1.to_le_bytes());
    tsharp_subresource[12..16].copy_from_slice(&w3_mip.to_le_bytes());
    tsharp_subresource[16..20].copy_from_slice(&w4_array.to_le_bytes());
    let decoded = decode_raw_descriptor_bytes_with_va(tsharp_subresource, |_| {
        Some(ResolvedVaTarget {
            resource_handle: 91,
            offset: 0,
            byte_size: 0,
            is_image: true,
            resource_format: PixelFormat::Unknown,
        })
    });
    assert_eq!(
        decoded,
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 91,
            access: ImageDescriptorAccess::RawTSharp,
            view: Some(ImageViewSpec {
                format: PixelFormat::Unknown,
                swizzle: [ComponentSwizzle::Identity; 4],
                base_mip: 1,
                mip_count: 3,
                base_layer: 2,
                layer_count: 4,
                view_kind: None,
            }),
        }))
    );

    let w3_zero_tail = identity_swizzle | (9u32 << 28);
    let mut tsharp_zero_tail = [0u8; 32];
    tsharp_zero_tail[0..4].copy_from_slice(&w0.to_le_bytes());
    tsharp_zero_tail[4..8].copy_from_slice(&w1.to_le_bytes());
    tsharp_zero_tail[12..16].copy_from_slice(&w3_zero_tail.to_le_bytes());
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(tsharp_zero_tail, |_| Some(ResolvedVaTarget {
            resource_handle: 92,
            offset: 0,
            byte_size: 0,
            is_image: true,
            resource_format: PixelFormat::Unknown,
        })),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 92,
            access: ImageDescriptorAccess::RawTSharp,
            view: None,
        }))
    );
}

fn first_bind_writes(h: &DrawHarness) -> Vec<DescriptorBindingWrite> {
    h.mock
        .snapshot()
        .submitted_ops
        .into_iter()
        .find_map(|op| match op {
            RecordedGpuOp::BindDescriptors(b) => Some(b.writes),
            _ => None,
        })
        .unwrap_or_default()
}

fn submit_single_draw(h: &DrawHarness, table_gpu: u64) {
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 36, &[0, table_gpu]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
}

#[test]
fn srv_component_mapping_rejects_6_and_7_and_uav_view_spec_is_preserved_in_descriptor_writes() {
    assert_eq!(decode_shader_4_component_mapping(6), None);
    assert_eq!(decode_shader_4_component_mapping(7 << 3), None);
    assert_eq!(decode_shader_4_component_mapping(6 << 6), None);
    assert_eq!(decode_shader_4_component_mapping(7 << 9), None);

    let h = DrawHarness::new(b"uav_view_vs");
    let inc_usize = usize::try_from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ))
    .unwrap_or(32);
    let heap_mem = guest_buf(4 * inc_usize);
    let (heap, host, shader) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);

    let tex_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: 32,
        height: 32,
        depth_or_array_size: 4,
        mip_levels: 4,
        format: 27,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..D3D12ResourceDesc::default()
    };
    let tex = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &tex_desc);
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);

    let bad_srv = D3D12ShaderResourceViewDescRaw {
        format: 28,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        shader_4_component_mapping: 6,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let bad_res = h.module.invoke_com(
        h.dev.iface_id,
        h.dev.handle,
        18,
        &[
            ptr_u64(&raw const tex_proxy),
            ptr_u64(&raw const bad_srv),
            host,
        ],
    );
    assert_eq!(bad_res.return_value, HRESULT_E_INVALIDARG);

    let uav_desc = D3D12UnorderedAccessViewDescRaw {
        format: 28,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        payload_u64: 2u64 | (1u64 << 32),
        payload_w2: 2,
        ..D3D12UnorderedAccessViewDescRaw::default()
    };
    ok_live(
        &h.module,
        h.dev,
        19,
        &[
            ptr_u64(&raw const tex_proxy),
            0,
            ptr_u64(&raw const uav_desc),
            host,
        ],
    );
    submit_single_draw(&h, shader);

    let Some(&(gpu_img, _)) = h
        .mock
        .snapshot()
        .created_image_usages
        .iter()
        .find(|(_, u)| u.contains(ImageUsageFlags::STORAGE))
    else {
        panic!("missing gpu image");
    };
    assert_eq!(
        first_bind_writes(&h),
        vec![DescriptorBindingWrite {
            set: 3,
            binding: 0,
            resource: DescriptorResourceRef::Image {
                image: gpu_img,
                view: Some(ImageViewSpec {
                    format: PixelFormat::Rgba8Unorm,
                    swizzle: [ComponentSwizzle::Identity; 4],
                    base_mip: 2,
                    mip_count: 1,
                    base_layer: 1,
                    layer_count: 2,
                    view_kind: Some(ImageViewKind::Dim2DArray),
                }),
            },
        }]
    );

    for obj in [tex, heap] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    h.release();
}

#[test]
fn sampler_decode_fixes_clamp3_mip_none_aniso_gate_compare_reject_and_exact_border() {
    let w0 = 3u32 | (3u32 << 3) | (3u32 << 6) | (4u32 << 9);
    let w1 = 256u32 | (1024u32 << 12);
    let w2_non_aniso_mip_none = (1u32 << 20) | (1u32 << 22);
    let Some(non_aniso) = decode_gfx10_sampler_descriptor([w0, w1, w2_non_aniso_mip_none, 0])
    else {
        panic!("expected decoded sampler");
    };
    assert_eq!(non_aniso.address_u, SamplerAddressMode::MirrorClampToEdge);
    assert_eq!(non_aniso.address_v, SamplerAddressMode::MirrorClampToEdge);
    assert_eq!(non_aniso.address_w, SamplerAddressMode::MirrorClampToEdge);
    assert!(!non_aniso.anisotropy_enable);
    assert_eq!(non_aniso.max_anisotropy, 1);
    assert_eq!(non_aniso.max_lod_bits, non_aniso.min_lod_bits);

    let w2_aniso_point = (2u32 << 20) | (1u32 << 26);
    let Some(aniso) = decode_gfx10_sampler_descriptor([w0, w1, w2_aniso_point, 0]) else {
        panic!("expected decoded aniso sampler");
    };
    assert!(aniso.anisotropy_enable);
    assert_eq!(aniso.max_anisotropy, 16);
    assert_eq!(aniso.mag_filter, SamplerFilter::Nearest);
    assert_eq!(aniso.max_lod_bits, 4.0f32.to_bits());

    let bad_cmp = D3D12SamplerDesc {
        filter: 0x95,
        comparison_func: 99,
        ..D3D12SamplerDesc::default()
    };
    assert_eq!(decode_d3d12_sampler_desc(&bad_cmp), None);

    let bad_static = D3D12StaticSamplerDescRaw {
        filter: 0x95,
        comparison_func: 0,
        ..D3D12StaticSamplerDescRaw::default()
    };
    assert_eq!(decode_d3d12_static_sampler(&bad_static), None);

    let border_cases = [
        ([0.0, 0.0, 0.0, 0.0], SamplerBorderColor::TransparentBlack),
        ([0.0, 0.0, 0.0, 1.0], SamplerBorderColor::OpaqueBlack),
        ([1.0, 1.0, 1.0, 1.0], SamplerBorderColor::OpaqueWhite),
        ([0.6, 0.6, 0.6, 1.0], SamplerBorderColor::OpaqueBlack),
        ([0.0, 0.0, 0.0, 0.4], SamplerBorderColor::OpaqueBlack),
    ];
    for (border_color, expected) in border_cases {
        let desc = D3D12SamplerDesc {
            border_color,
            ..D3D12SamplerDesc::default()
        };
        let Some(decoded) = decode_d3d12_sampler_desc(&desc) else {
            panic!("expected valid sampler desc");
        };
        assert_eq!(decoded.border_color, expected);
    }
}

#[test]
fn explicit_sampler_table_prevents_bound_heap_bleed_beyond_table_range() {
    let h = DrawHarness::new(b"samp_table_vs");
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    ));
    let inc_usize = usize::try_from(inc).unwrap_or(32);
    let heap_mem = guest_buf(4 * inc_usize);
    let (samp_heap, host, shader) = create_live_sampler_heap(&h.module, h.dev, 4, &heap_mem);

    let linear = D3D12SamplerDesc {
        filter: 0x15,
        address_u: 1,
        address_v: 1,
        address_w: 1,
        max_anisotropy: 1,
        ..D3D12SamplerDesc::default()
    };
    let point = D3D12SamplerDesc {
        filter: 0x00,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        max_anisotropy: 1,
        ..D3D12SamplerDesc::default()
    };
    ok_live(&h.module, h.dev, 22, &[ptr_u64(&raw const linear), host]);
    ok_live(
        &h.module,
        h.dev,
        22,
        &[ptr_u64(&raw const point), host + 2 * inc],
    );
    ok_live(
        &h.module,
        h.dev,
        22,
        &[ptr_u64(&raw const point), host + 3 * inc],
    );

    let samp_p = make_proxy(ComInterfaceId::D3D12DescriptorHeap, samp_heap.handle);
    let heap_ptrs = [ptr_u64(&raw const samp_p)];
    ok_slot(&h.module, h.cmd, 32, &[1, ptr_u64(heap_ptrs.as_ptr())]);
    submit_single_draw(&h, shader + 2 * inc);

    let writes = first_bind_writes(&h);
    assert_eq!(writes.len(), 2);
    assert_eq!(writes[0].binding, 0);
    assert_eq!(writes[1].binding, 1);
    assert!(matches!(
        writes[0].resource,
        DescriptorResourceRef::Sampler(s) if s.mag_filter == SamplerFilter::Nearest
    ));

    h.module.release_com(samp_heap.iface_id, samp_heap.handle);
    h.release();
}
