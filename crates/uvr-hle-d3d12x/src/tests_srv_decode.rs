// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ComponentSwizzle, ImageViewKind, ImageViewSpec, PixelFormat};

use crate::descriptor_mem::{
    DescriptorSlotState, decode_raw_descriptor_bytes_with_va, encode_tagged_descriptor_bytes,
};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2DMS, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, D3D12ShaderResourceViewDescRaw,
    D3D12UnorderedAccessViewDescRaw, decode_image_srv_view, decode_image_uav_view,
    pack_image_view_fields, unpack_image_view_fields,
};
use crate::state::CbvSrvUavDescriptor;

#[test]
fn decodes_and_packs_d3d12_depth_and_stencil_srv_formats() {
    let default_mapping = (1u32 << 3) | (2u32 << 6) | (3u32 << 9);
    let stencil_g_to_r = 1u32 | (4u32 << 3) | (4u32 << 6) | (5u32 << 9);
    let cases = [
        (
            21u32,
            PixelFormat::R32FloatX8X24Typeless,
            default_mapping,
            [ComponentSwizzle::Identity; 4],
        ),
        (
            22u32,
            PixelFormat::X32TypelessG8X24Uint,
            default_mapping,
            [ComponentSwizzle::Identity; 4],
        ),
        (
            46u32,
            PixelFormat::R24UnormX8Typeless,
            default_mapping,
            [ComponentSwizzle::Identity; 4],
        ),
        (
            47u32,
            PixelFormat::X24TypelessG8Uint,
            stencil_g_to_r,
            [
                ComponentSwizzle::G,
                ComponentSwizzle::Zero,
                ComponentSwizzle::Zero,
                ComponentSwizzle::One,
            ],
        ),
    ];
    for (dxgi_format, expected_format, mapping, expected_swizzle) in cases {
        let desc = D3D12ShaderResourceViewDescRaw {
            format: dxgi_format,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: mapping,
            payload_u64: 1u64 | (2u64 << 32),
            ..D3D12ShaderResourceViewDescRaw::default()
        };
        let expected = ImageViewSpec {
            format: expected_format,
            swizzle: expected_swizzle,
            base_mip: 1,
            mip_count: 2,
            base_layer: 0,
            layer_count: 0,
            view_kind: Some(ImageViewKind::Dim2D),
        };
        assert_eq!(decode_image_srv_view(&desc), Some(expected));
        let (f1, f2) = pack_image_view_fields(expected);
        assert_eq!(unpack_image_view_fields(f1, f2), expected);
    }
}

#[test]
fn decodes_and_round_trips_view_kind_for_srv_uav_and_tagged_guest_descriptors() {
    let default_mapping = (1u32 << 3) | (2u32 << 6) | (3u32 << 9);
    let srv_cases = [
        (D3D12_SRV_DIMENSION_TEXTURE1D, ImageViewKind::Dim1D),
        (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            ImageViewKind::Dim1DArray,
        ),
        (D3D12_SRV_DIMENSION_TEXTURE2D, ImageViewKind::Dim2D),
        (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            ImageViewKind::Dim2DArray,
        ),
        (D3D12_SRV_DIMENSION_TEXTURE2DMS, ImageViewKind::Dim2DMs),
        (
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            ImageViewKind::Dim2DArrayMs,
        ),
        (D3D12_SRV_DIMENSION_TEXTURE3D, ImageViewKind::Dim3D),
        (D3D12_SRV_DIMENSION_TEXTURECUBE, ImageViewKind::Cube),
        (D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, ImageViewKind::Cube),
    ];

    for (dim, expected_kind) in srv_cases {
        let srv_desc = D3D12ShaderResourceViewDescRaw {
            format: 28,
            view_dimension: dim,
            shader_4_component_mapping: default_mapping,
            payload_u64: 1u64 | (3u64 << 32),
            payload_w2: 2,
            payload_w3: 4,
            ..D3D12ShaderResourceViewDescRaw::default()
        };
        let Some(view) = decode_image_srv_view(&srv_desc) else {
            panic!("SRV view decode failed for dim {dim}");
        };
        assert_eq!(view.view_kind, Some(expected_kind));
        let (f1, f2) = pack_image_view_fields(view);
        assert_eq!(unpack_image_view_fields(f1, f2), view);

        let desc = CbvSrvUavDescriptor::Image {
            resource_handle: 42,
            is_uav: false,
            view: Some(view),
        };
        let Some(raw_arr) = encode_tagged_descriptor_bytes(Some(desc)) else {
            panic!("tagged descriptor encode failed");
        };
        assert_eq!(
            decode_raw_descriptor_bytes_with_va(raw_arr, |_| None),
            Some(DescriptorSlotState::Valid(desc))
        );
    }

    let uav_cases = [
        (D3D12_SRV_DIMENSION_TEXTURE1D, ImageViewKind::Dim1D),
        (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            ImageViewKind::Dim1DArray,
        ),
        (D3D12_SRV_DIMENSION_TEXTURE2D, ImageViewKind::Dim2D),
        (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            ImageViewKind::Dim2DArray,
        ),
        (D3D12_SRV_DIMENSION_TEXTURE3D, ImageViewKind::Dim3D),
    ];
    for (dim, expected_kind) in uav_cases {
        let uav_desc = D3D12UnorderedAccessViewDescRaw {
            format: 28,
            view_dimension: dim,
            payload_u64: 1u64 | (2u64 << 32),
            payload_w2: 3,
            ..D3D12UnorderedAccessViewDescRaw::default()
        };
        let view = decode_image_uav_view(&uav_desc);
        assert_eq!(view.view_kind, Some(expected_kind));
        let (f1, f2) = pack_image_view_fields(view);
        assert_eq!(unpack_image_view_fields(f1, f2), view);
    }
}
