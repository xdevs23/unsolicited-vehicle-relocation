// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ComponentSwizzle, ImageViewSpec, PixelFormat};

use crate::descriptor_mem::va_target::ResolvedVaTarget;
use crate::descriptor_mem::{DescriptorSlotState, decode_raw_descriptor_bytes_with_va};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};

struct TsharpRawParams {
    gpu_va: u64,
    format: u32,
    rsrc_type: u32,
    dst_sel: [u32; 4],
    base_mip: u32,
    last_mip: u32,
    w4: u32,
    w5: u32,
}

fn encode_tsharp_full(p: &TsharpRawParams) -> [u8; 32] {
    let addr256 = p.gpu_va >> 8;
    let w0 = u32::try_from(addr256 & 0xFFFF_FFFF).unwrap_or(0);
    let w1 = u32::try_from((addr256 >> 32) & 0xFF).unwrap_or(0) | ((p.format & 0x1FF) << 20);
    let w3 = (p.dst_sel[0] & 7)
        | ((p.dst_sel[1] & 7) << 3)
        | ((p.dst_sel[2] & 7) << 6)
        | ((p.dst_sel[3] & 7) << 9)
        | ((p.base_mip & 0xF) << 12)
        | ((p.last_mip & 0xF) << 16)
        | ((p.rsrc_type & 0xF) << 28);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[12..16].copy_from_slice(&w3.to_le_bytes());
    out[16..20].copy_from_slice(&p.w4.to_le_bytes());
    out[20..24].copy_from_slice(&p.w5.to_le_bytes());
    out
}

const fn image_target(resource_handle: u64, resource_format: PixelFormat) -> ResolvedVaTarget {
    ResolvedVaTarget {
        resource_handle,
        offset: 0,
        byte_size: 0,
        is_image: true,
        resource_format,
    }
}

#[test]
fn tsharp_decodes_base_array_at_word4_bit_16_and_ignores_bits_13_to_15() {
    let img_va = 0x0000_2345_6789_0000u64;
    let bytes = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 0,
        rsrc_type: 13,
        dst_sel: [4, 5, 6, 7],
        base_mip: 0,
        last_mip: 0,
        w4: 7 | (3 << 16) | (0x7 << 13),
        w5: 0,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(bytes, |_| Some(image_target(
            101,
            PixelFormat::Unknown
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 101,
            access: ImageDescriptorAccess::RawTSharp,
            view: Some(ImageViewSpec {
                format: PixelFormat::Unknown,
                swizzle: [ComponentSwizzle::Identity; 4],
                base_mip: 0,
                mip_count: 0,
                base_layer: 3,
                layer_count: 5,
                view_kind: None,
            }),
        }))
    );

    let only_low_reserved = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 0,
        rsrc_type: 13,
        dst_sel: [4, 5, 6, 7],
        base_mip: 0,
        last_mip: 0,
        w4: 0x5 << 13,
        w5: 0,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(only_low_reserved, |_| Some(image_target(
            102,
            PixelFormat::Unknown
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 102,
            access: ImageDescriptorAccess::RawTSharp,
            view: None,
        }))
    );
}

#[test]
fn tsharp_uses_word5_bits_7_to_4_for_max_mip_fallback_not_array_pitch() {
    let img_va = 0x0000_2345_6789_0000u64;
    let array_pitch_only = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 0,
        rsrc_type: 9,
        dst_sel: [4, 5, 6, 7],
        base_mip: 0,
        last_mip: 0,
        w4: 0,
        w5: 0x0000_000F,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(array_pitch_only, |_| Some(image_target(
            201,
            PixelFormat::Unknown
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 201,
            access: ImageDescriptorAccess::RawTSharp,
            view: None,
        }))
    );

    let max_mip_nonzero = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 0,
        rsrc_type: 9,
        dst_sel: [4, 5, 6, 7],
        base_mip: 0,
        last_mip: 0,
        w4: 0,
        w5: 4 << 4,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(max_mip_nonzero, |_| Some(image_target(
            202,
            PixelFormat::Unknown
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 202,
            access: ImageDescriptorAccess::RawTSharp,
            view: Some(ImageViewSpec {
                format: PixelFormat::Unknown,
                swizzle: [ComponentSwizzle::Identity; 4],
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 0,
                view_kind: None,
            }),
        }))
    );
}

const fn view_spec(format: PixelFormat, swizzle: [ComponentSwizzle; 4]) -> ImageViewSpec {
    ImageViewSpec {
        format,
        swizzle,
        base_mip: 0,
        mip_count: 0,
        base_layer: 0,
        layer_count: 0,
        view_kind: None,
    }
}

fn assert_tsharp_cases(
    base_handle: u64,
    cases: &[(u32, [u32; 4], PixelFormat, Option<ImageViewSpec>)],
) {
    let img_va = 0x0000_2345_6789_0000u64;
    for (idx, &(fmt, dst_sel, res_fmt, expected_view)) in cases.iter().enumerate() {
        let handle = base_handle + u64::try_from(idx).unwrap_or(0);
        let raw = encode_tsharp_full(&TsharpRawParams {
            gpu_va: img_va,
            format: fmt,
            rsrc_type: 9,
            dst_sel,
            base_mip: 0,
            last_mip: 0,
            w4: 0,
            w5: 0,
        });
        assert_eq!(
            decode_raw_descriptor_bytes_with_va(raw, |_| Some(image_target(handle, res_fmt))),
            Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                resource_handle: handle,
                access: ImageDescriptorAccess::RawTSharp,
                view: expected_view,
            }))
        );
    }
}

#[test]
fn tsharp_reconciles_bgra_rgba_a8_r8_and_packed_16bit_swizzles() {
    let ident = [ComponentSwizzle::Identity; 4];
    let bgra_swiz = [
        ComponentSwizzle::B,
        ComponentSwizzle::G,
        ComponentSwizzle::R,
        ComponentSwizzle::A,
    ];
    let rgb1_swiz = [
        ComponentSwizzle::R,
        ComponentSwizzle::G,
        ComponentSwizzle::B,
        ComponentSwizzle::One,
    ];
    let alpha_from_r = [
        ComponentSwizzle::Zero,
        ComponentSwizzle::Zero,
        ComponentSwizzle::Zero,
        ComponentSwizzle::R,
    ];
    let r001_swiz = [
        ComponentSwizzle::R,
        ComponentSwizzle::Zero,
        ComponentSwizzle::Zero,
        ComponentSwizzle::One,
    ];
    assert_tsharp_cases(
        300,
        &[
            (56, [4, 5, 6, 7], PixelFormat::Rgba8Unorm, None),
            (
                56,
                [6, 5, 4, 7],
                PixelFormat::Rgba8Unorm,
                Some(view_spec(PixelFormat::Unknown, bgra_swiz)),
            ),
            (
                130,
                [6, 5, 4, 7],
                PixelFormat::Rgba8Unorm,
                Some(view_spec(PixelFormat::Rgba8UnormSrgb, bgra_swiz)),
            ),
            (56, [6, 5, 4, 7], PixelFormat::Bgra8Unorm, None),
            (
                56,
                [6, 5, 4, 1],
                PixelFormat::Bgra8Unorm,
                Some(view_spec(PixelFormat::Unknown, rgb1_swiz)),
            ),
            (
                130,
                [6, 5, 4, 7],
                PixelFormat::Bgra8Unorm,
                Some(view_spec(PixelFormat::Bgra8UnormSrgb, ident)),
            ),
            (
                130,
                [6, 5, 4, 1],
                PixelFormat::Bgra8Unorm,
                Some(view_spec(PixelFormat::Bgra8UnormSrgb, rgb1_swiz)),
            ),
            (
                56,
                [6, 5, 4, 7],
                PixelFormat::Bgra8UnormSrgb,
                Some(view_spec(PixelFormat::Bgra8Unorm, ident)),
            ),
            (1, [0, 0, 0, 4], PixelFormat::A8Unorm, None),
            (
                1,
                [0, 0, 0, 4],
                PixelFormat::R8Unorm,
                Some(view_spec(PixelFormat::Unknown, alpha_from_r)),
            ),
            (
                1,
                [4, 0, 0, 1],
                PixelFormat::R8Unorm,
                Some(view_spec(PixelFormat::Unknown, r001_swiz)),
            ),
            (133, [6, 5, 4, 7], PixelFormat::B5G6R5Unorm, None),
            (
                133,
                [6, 5, 4, 1],
                PixelFormat::B5G6R5Unorm,
                Some(view_spec(PixelFormat::Unknown, rgb1_swiz)),
            ),
            (
                133,
                [4, 5, 6, 7],
                PixelFormat::B5G6R5Unorm,
                Some(view_spec(PixelFormat::Unknown, bgra_swiz)),
            ),
            (134, [6, 5, 4, 7], PixelFormat::B5G5R5A1Unorm, None),
            (136, [6, 5, 4, 7], PixelFormat::B4G4R4A4Unorm, None),
        ],
    );
}

#[test]
fn tsharp_decodes_depth_stencil_and_compressed_views_without_redundant_pinning() {
    let ident = [ComponentSwizzle::Identity; 4];
    assert_tsharp_cases(
        350,
        &[
            (
                141,
                [4, 5, 6, 7],
                PixelFormat::D24UnormS8Uint,
                Some(view_spec(PixelFormat::R24UnormX8Typeless, ident)),
            ),
            (
                142,
                [4, 5, 6, 7],
                PixelFormat::D24UnormS8Uint,
                Some(view_spec(PixelFormat::X24TypelessG8Uint, ident)),
            ),
            (
                145,
                [4, 5, 6, 7],
                PixelFormat::D32FloatS8X24Uint,
                Some(view_spec(PixelFormat::X32TypelessG8X24Uint, ident)),
            ),
            (
                146,
                [4, 5, 6, 7],
                PixelFormat::D32FloatS8X24Uint,
                Some(view_spec(PixelFormat::R32FloatX8X24Typeless, ident)),
            ),
            (
                132,
                [4, 5, 6, 7],
                PixelFormat::Unknown,
                Some(view_spec(PixelFormat::Rgb9E5Ufloat, ident)),
            ),
            (
                182,
                [4, 5, 6, 7],
                PixelFormat::Bc7Unorm,
                Some(view_spec(PixelFormat::Bc7UnormSrgb, ident)),
            ),
            (181, [4, 5, 6, 7], PixelFormat::Bc7Unorm, None),
        ],
    );
}

#[test]
fn tsharp_msaa_descriptors_ignore_sample_count_in_mip_fields() {
    let img_va = 0x0000_2345_6789_0000u64;
    let msaa_2d = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 56,
        rsrc_type: 14,
        dst_sel: [4, 5, 6, 7],
        base_mip: 2,
        last_mip: 2,
        w4: 0,
        w5: 2 << 4,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(msaa_2d, |_| Some(image_target(
            401,
            PixelFormat::Rgba8Unorm
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 401,
            access: ImageDescriptorAccess::RawTSharp,
            view: None,
        }))
    );

    let msaa_2d_array = encode_tsharp_full(&TsharpRawParams {
        gpu_va: img_va,
        format: 56,
        rsrc_type: 15,
        dst_sel: [4, 5, 6, 7],
        base_mip: 3,
        last_mip: 3,
        w4: 3 | (1 << 16),
        w5: 3 << 4,
    });
    assert_eq!(
        decode_raw_descriptor_bytes_with_va(msaa_2d_array, |_| Some(image_target(
            402,
            PixelFormat::Rgba8Unorm
        ))),
        Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
            resource_handle: 402,
            access: ImageDescriptorAccess::RawTSharp,
            view: Some(ImageViewSpec {
                format: PixelFormat::Unknown,
                swizzle: [ComponentSwizzle::Identity; 4],
                base_mip: 0,
                mip_count: 0,
                base_layer: 1,
                layer_count: 3,
                view_kind: None,
            }),
        }))
    );
}
