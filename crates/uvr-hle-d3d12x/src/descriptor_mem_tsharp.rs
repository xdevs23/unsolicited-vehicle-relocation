// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ComponentSwizzle, ImageViewSpec, PixelFormat};
use uvr_gfx10_desc::decode_gfx10_image_format;

use super::decode::{DescriptorSlotState, GFX10_RSRC_TYPE_SHIFT, MIN_GFX10_BUFFER_VA, le_u32};
use super::va_target::{DescriptorVaQuery, ResolvedVaTarget, TSharpShape};
use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};
use crate::srv_decode::decode_gfx10_image_swizzle;
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};

const GFX10_IMG_VA_HI_MASK: u32 = 0xFF;
const GFX10_IMG_BASE_LEVEL_SHIFT: u32 = 12;
const GFX10_IMG_LAST_LEVEL_SHIFT: u32 = 16;
const GFX10_IMG_ARRAY_MASK: u32 = 0x1FFF;
const GFX10_IMG_BASE_ARRAY_SHIFT: u32 = 16;
const GFX10_IMG_MAX_MIP_SHIFT: u32 = 4;
const GFX10_IMG_WIDTH_LO_SHIFT: u32 = 30;
const GFX10_IMG_WIDTH_HI_MASK: u32 = 0xFFF;
const GFX10_IMG_WIDTH_LO_BITS: u32 = 2;
const GFX10_IMG_HEIGHT_SHIFT: u32 = 14;
const GFX10_IMG_HEIGHT_MASK: u32 = 0x3FFF;

fn decode_tsharp_shape([w1, w2, w3, w4, w5]: [u32; 5], raw_format: PixelFormat) -> TSharpShape {
    let rsrc_type = (w3 >> GFX10_RSRC_TYPE_SHIFT) & 0xF;
    let width_lo = w1 >> GFX10_IMG_WIDTH_LO_SHIFT;
    let width_hi = (w2 & GFX10_IMG_WIDTH_HI_MASK) << GFX10_IMG_WIDTH_LO_BITS;
    TSharpShape {
        dimension: match rsrc_type {
            8 | 12 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            10 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            _ => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        },
        width: u64::from(width_hi | width_lo) + 1,
        height: ((w2 >> GFX10_IMG_HEIGHT_SHIFT) & GFX10_IMG_HEIGHT_MASK) + 1,
        mip_levels: if matches!(rsrc_type, 14 | 15) {
            1
        } else {
            ((w5 >> GFX10_IMG_MAX_MIP_SHIFT) & 0xF).max((w3 >> GFX10_IMG_LAST_LEVEL_SHIFT) & 0xF)
                + 1
        },
        depth_or_layers: (w4 & GFX10_IMG_ARRAY_MASK) + 1,
        format: (raw_format != PixelFormat::Unknown).then_some(raw_format),
    }
}

fn inclusive_level_count(base: u32, last: u32, fallback: u32) -> u32 {
    if base > 0 || last > 0 {
        last.checked_sub(base).map_or(0, |d| d + 1)
    } else {
        fallback
    }
}

const fn swap_rb_component(swizzle: ComponentSwizzle, channel: usize) -> ComponentSwizzle {
    let resolved = match swizzle {
        ComponentSwizzle::Identity => match channel {
            0 => ComponentSwizzle::R,
            1 => ComponentSwizzle::G,
            2 => ComponentSwizzle::B,
            _ => ComponentSwizzle::A,
        },
        other => other,
    };
    match resolved {
        ComponentSwizzle::R => ComponentSwizzle::B,
        ComponentSwizzle::B => ComponentSwizzle::R,
        other => other,
    }
}

const fn undo_rb_swizzle(swizzle: [ComponentSwizzle; 4]) -> [ComponentSwizzle; 4] {
    let swapped = [
        swap_rb_component(swizzle[0], 0),
        swap_rb_component(swizzle[1], 1),
        swap_rb_component(swizzle[2], 2),
        swap_rb_component(swizzle[3], 3),
    ];
    match swapped {
        [
            ComponentSwizzle::R,
            ComponentSwizzle::G,
            ComponentSwizzle::B,
            ComponentSwizzle::A,
        ] => [ComponentSwizzle::Identity; 4],
        other => other,
    }
}

fn resolve_tsharp_format_and_swizzle(
    raw_format: PixelFormat,
    w3: u32,
    resource_format: PixelFormat,
) -> (PixelFormat, [ComponentSwizzle; 4]) {
    let raw_swizzle = decode_gfx10_image_swizzle(w3);
    let (resolved_format, swizzle) = match (raw_format, resource_format) {
        (PixelFormat::Rgba8Unorm, PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb) => {
            (PixelFormat::Bgra8Unorm, undo_rb_swizzle(raw_swizzle))
        }
        (PixelFormat::Rgba8UnormSrgb, PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb) => {
            (PixelFormat::Bgra8UnormSrgb, undo_rb_swizzle(raw_swizzle))
        }
        (PixelFormat::R8Unorm, PixelFormat::A8Unorm) => {
            let swizzle = match raw_swizzle {
                [
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::R,
                ] => [ComponentSwizzle::Identity; 4],
                other => other,
            };
            (PixelFormat::A8Unorm, swizzle)
        }
        (PixelFormat::B5G6R5Unorm | PixelFormat::B5G5R5A1Unorm | PixelFormat::B4G4R4A4Unorm, _) => {
            (raw_format, undo_rb_swizzle(raw_swizzle))
        }
        _ => (raw_format, raw_swizzle),
    };
    let view_format =
        if resource_format != PixelFormat::Unknown && resolved_format == resource_format {
            PixelFormat::Unknown
        } else {
            resolved_format
        };
    (view_format, swizzle)
}

pub(super) fn decode_gfx10_image_descriptor(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(DescriptorVaQuery) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    let (w0, w1, w2, w3, w4, w5) = (
        le_u32(&bytes, 0),
        le_u32(&bytes, 4),
        le_u32(&bytes, 8),
        le_u32(&bytes, 12),
        le_u32(&bytes, 16),
        le_u32(&bytes, 20),
    );
    let rsrc_type = (w3 >> GFX10_RSRC_TYPE_SHIFT) & 0xF;
    if !(8..=15).contains(&rsrc_type) {
        return None;
    }
    let gpu_va = ((u64::from(w1 & GFX10_IMG_VA_HI_MASK) << 32) | u64::from(w0)) << 8;
    if gpu_va < MIN_GFX10_BUFFER_VA {
        return None;
    }
    let raw_format = decode_gfx10_image_format(w1);
    let target = resolve_va(DescriptorVaQuery {
        gpu_va,
        image_shape: Some(decode_tsharp_shape([w1, w2, w3, w4, w5], raw_format)),
    })?;
    if !target.is_image {
        return None;
    }
    let (format, swizzle) =
        resolve_tsharp_format_and_swizzle(raw_format, w3, target.resource_format);
    let (base_mip, mip_count) = if matches!(rsrc_type, 14 | 15) {
        (0, 0)
    } else {
        let base_mip = (w3 >> GFX10_IMG_BASE_LEVEL_SHIFT) & 0xF;
        let last_mip = (w3 >> GFX10_IMG_LAST_LEVEL_SHIFT) & 0xF;
        let mip_count = inclusive_level_count(
            base_mip,
            last_mip,
            u32::from(((w5 >> GFX10_IMG_MAX_MIP_SHIFT) & 0xF) > 0),
        );
        (base_mip, mip_count)
    };
    let (base_layer, layer_count) = if matches!(rsrc_type, 11 | 12 | 13 | 15) {
        let base_array = (w4 >> GFX10_IMG_BASE_ARRAY_SHIFT) & GFX10_IMG_ARRAY_MASK;
        (
            base_array,
            inclusive_level_count(base_array, w4 & GFX10_IMG_ARRAY_MASK, 0),
        )
    } else {
        (0, 0)
    };
    let has_custom_view = format != PixelFormat::Unknown
        || swizzle != [ComponentSwizzle::Identity; 4]
        || base_mip != 0
        || mip_count != 0
        || base_layer != 0
        || layer_count != 0;
    let view = has_custom_view.then_some(ImageViewSpec {
        format,
        swizzle,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        view_kind: None,
    });
    Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: target.resource_handle,
        access: ImageDescriptorAccess::RawTSharp,
        view,
    }))
}
