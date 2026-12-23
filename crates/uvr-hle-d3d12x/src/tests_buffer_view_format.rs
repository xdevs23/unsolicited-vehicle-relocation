// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferElement, BufferFormatLayout, BufferNumericFormat};

use crate::descriptor_mem::{
    DescriptorSlotState, decode_raw_descriptor_bytes_with_va, encode_tagged_descriptor_bytes,
};
use crate::srv_decode::{
    BufferViewRange, D3D12_SRV_DIMENSION_BUFFER, D3D12ShaderResourceViewDescRaw,
    D3D12UnorderedAccessViewDescRaw, decode_buffer_srv_range, decode_buffer_uav_range,
};
use crate::state::CbvSrvUavDescriptor;
use crate::tests_buffer_element::{raw_element, typed_element};

const RESOURCE_BYTES: u64 = 4096;
const RAW_VIEW_FLAG: u32 = 1;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const IDENTITY_DST_SEL: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
const REVERSED_DST_SEL: u32 = 6 | (5 << 3) | (4 << 6) | (7 << 9);
const BGRX_DST_SEL: u32 = 6 | (5 << 3) | (4 << 6) | (1 << 9);
const A8_DST_SEL: u32 = 4 << 9;

fn view_elements(format: u32, structure_stride: u32, flags: u32) -> [Option<BufferElement>; 2] {
    let shader_resource = D3D12ShaderResourceViewDescRaw {
        format,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 2,
        payload_w2: 8,
        payload_w3: structure_stride,
        payload_w4: flags,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    let unordered_access = D3D12UnorderedAccessViewDescRaw {
        format,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 2,
        payload_w2: 8,
        payload_w3: structure_stride,
        payload_w6: flags,
        ..D3D12UnorderedAccessViewDescRaw::default()
    };
    [
        decode_buffer_srv_range(&shader_resource, RESOURCE_BYTES),
        decode_buffer_uav_range(&unordered_access, RESOURCE_BYTES),
    ]
    .map(|range| range.map(|range| range.element))
}

fn vsharp(stride: u32, format_word: u32) -> [u8; 32] {
    let descriptor = [0x1000_0000, 0x12 | (stride << 16), 16, format_word];
    let mut bytes = [0u8; 32];
    for (chunk, word) in bytes.chunks_mut(4).zip(descriptor) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn vsharp_element(stride: u32, format_word: u32) -> BufferElement {
    match decode_raw_descriptor_bytes_with_va(vsharp(stride, format_word), |_| None) {
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::RawUmaBuffer { element, .. })) => {
            element
        }
        other => panic!("expected a raw memory buffer view, got {other:?}"),
    }
}

#[test]
fn typed_views_carry_their_element_format() {
    use BufferFormatLayout::{
        A8, B4G4R4A4, B5G5R5A1, B5G6R5, Bgra8, Bgrx8, R8, R11G11B10, R16, R32, Rg8, Rg16, Rgb9E5,
        Rgb10A2, Rgba8, Rgba16, Rgba32,
    };
    use BufferNumericFormat::{Float, Sint, Snorm, Srgb, Uint, Unorm};
    for (dxgi, stride, layout, numeric) in [
        (2, 16, Rgba32, Float),
        (10, 8, Rgba16, Float),
        (12, 8, Rgba16, Uint),
        (24, 4, Rgb10A2, Unorm),
        (26, 4, R11G11B10, Float),
        (28, 4, Rgba8, Unorm),
        (29, 4, Rgba8, Srgb),
        (30, 4, Rgba8, Uint),
        (34, 4, Rg16, Float),
        (36, 4, Rg16, Uint),
        (37, 4, Rg16, Snorm),
        (38, 4, Rg16, Sint),
        (42, 4, R32, Uint),
        (49, 2, Rg8, Unorm),
        (57, 2, R16, Uint),
        (62, 1, R8, Uint),
        (65, 1, A8, Unorm),
        (67, 4, Rgb9E5, Float),
        (85, 2, B5G6R5, Unorm),
        (86, 2, B5G5R5A1, Unorm),
        (87, 4, Bgra8, Unorm),
        (88, 4, Bgrx8, Unorm),
        (91, 4, Bgra8, Srgb),
        (93, 4, Bgrx8, Srgb),
        (115, 2, B4G4R4A4, Unorm),
    ] {
        let expected = Some(typed_element(stride, layout, numeric));
        assert_eq!(view_elements(dxgi, 0, 0), [expected; 2], "format {dxgi}");
    }
    assert_eq!(
        view_elements(DXGI_FORMAT_R32_TYPELESS, 0, 0),
        [Some(raw_element(4)); 2]
    );
}

#[test]
fn structured_and_byte_address_views_have_no_element_format() {
    assert_eq!(view_elements(0, 48, 0), [Some(raw_element(48)); 2]);
    assert_eq!(
        view_elements(DXGI_FORMAT_R32_TYPELESS, 0, RAW_VIEW_FLAG),
        [Some(BufferElement::UNSPECIFIED); 2]
    );
    assert_eq!(view_elements(0, u32::MAX, 0), [None; 2]);
}

#[test]
fn typed_view_ranges_count_elements_of_the_format_size() {
    let srv = D3D12ShaderResourceViewDescRaw {
        format: 36,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        payload_u64: 3,
        payload_w2: 10,
        ..D3D12ShaderResourceViewDescRaw::default()
    };
    assert_eq!(
        decode_buffer_srv_range(&srv, RESOURCE_BYTES),
        Some(BufferViewRange {
            offset: 12,
            size: 40,
            element: typed_element(4, BufferFormatLayout::Rg16, BufferNumericFormat::Uint),
        })
    );
}

#[test]
fn hardware_buffer_descriptors_carry_format_and_channel_order() {
    use BufferFormatLayout::{A8, Bgr10A2, Bgra8, Bgrx8, Rg16, Rgba8};
    use BufferNumericFormat::{Uint, Unorm};
    assert_eq!(
        vsharp_element(4, IDENTITY_DST_SEL | (27 << 12)),
        typed_element(4, Rg16, Uint)
    );
    assert_eq!(
        vsharp_element(4, IDENTITY_DST_SEL | (56 << 12)),
        typed_element(4, Rgba8, Unorm)
    );
    assert_eq!(
        vsharp_element(4, REVERSED_DST_SEL | (56 << 12)),
        typed_element(4, Bgra8, Unorm)
    );
    assert_eq!(
        vsharp_element(4, BGRX_DST_SEL | (56 << 12)),
        typed_element(4, Bgrx8, Unorm)
    );
    assert_eq!(
        vsharp_element(1, A8_DST_SEL | (1 << 12)),
        typed_element(1, A8, Unorm)
    );
    assert_eq!(
        vsharp_element(4, REVERSED_DST_SEL | (50 << 12)),
        typed_element(4, Bgr10A2, Unorm)
    );
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(vsharp(12, IDENTITY_DST_SEL | (100 << 12)), |_| None),
        None
    );
}

#[test]
fn tagged_descriptors_round_trip_typed_elements() {
    let element = typed_element(4, BufferFormatLayout::Rg16, BufferNumericFormat::Uint);
    for descriptor in [
        CbvSrvUavDescriptor::Buffer {
            resource_handle: 7,
            offset: 64,
            size: 128,
            is_uav: true,
            element,
        },
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va: 0x7000_0000,
            size: 128,
            is_uav: false,
            element,
        },
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va: 0x7000_1000,
            size: 256,
            is_uav: true,
            element,
        },
    ] {
        let bytes = encode_tagged_descriptor_bytes(Some(descriptor));
        assert_eq!(
            decode_raw_descriptor_bytes_with_va(bytes, |_| None),
            Some(DescriptorSlotState::Valid(descriptor))
        );
    }
}
