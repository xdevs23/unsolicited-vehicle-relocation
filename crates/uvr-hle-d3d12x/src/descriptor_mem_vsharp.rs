// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferElement, BufferFormat, BufferFormatLayout, BufferNumericFormat};
use uvr_gfx10_desc::decode_gfx10_buffer_descriptor_format;

use super::decode::{DescriptorSlotState, MIN_GFX10_BUFFER_VA, le_u32};
use super::va_target::{DescriptorVaQuery, ResolvedVaTarget};
use crate::abi::{
    D3D12_RAW_VIEW_ALIGN_BYTES, D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP,
    D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES,
};
use crate::state::CbvSrvUavDescriptor;

const GFX10_VA_HI_MASK: u32 = 0xFFFF;
const GFX10_BUF_VA_NONCANONICAL_BIT: u32 = 0x8000;
const GFX10_STRIDE_SHIFT: u32 = 16;
const GFX10_STRIDE_MASK: u32 = 0x3FFF;
const GFX10_BUF_SWIZZLE_ENABLE_SHIFT: u32 = 30;
const GFX10_BUF_FORMAT_FIELD: u32 = 0x7F << 12;
const GFX10_BUF_INDEX_STRIDE_SHIFT: u32 = 21;
const GFX10_BUF_OOB_SELECT_SHIFT: u32 = 28;
const GFX10_BUF_TYPE_SHIFT: u32 = 30;
const GFX10_BUF_RESERVED_MASK: u32 = (1 << 27) | (1 << 25) | (0x3 << 19);
const GFX10_DST_SEL_IDENTITY: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);
const GFX10_CBV_WORD3: u32 = 0x0002_403C;
const GFX10_CBV_STRIDE_BYTES: u32 = 16;
const GFX10_CBV_MAX_RECORDS: u32 = 4096;
const MAX_STRUCTURED_ALIGN_BYTES: u32 = 16;

const fn has_dxgi_numeric(layout: BufferFormatLayout, numeric: BufferNumericFormat) -> bool {
    use BufferFormatLayout as Layout;
    use BufferNumericFormat as Numeric;
    match layout {
        Layout::R10G11B11 | Layout::R2G10B10A10 => false,
        Layout::R11G11B10 => matches!(numeric, Numeric::Float),
        Layout::Rgb10A2 | Layout::Bgr10A2 => matches!(numeric, Numeric::Unorm | Numeric::Uint),
        _ => !matches!(numeric, Numeric::Uscaled | Numeric::Sscaled),
    }
}

fn texel_bytes(layout: BufferFormatLayout) -> u32 {
    let bits: u32 = layout
        .fields()
        .iter()
        .flatten()
        .map(|field| field.bits)
        .sum();
    match layout {
        BufferFormatLayout::Bgrx8 => u32::BITS / u8::BITS,
        _ => bits.div_ceil(u8::BITS),
    }
}

fn has_valid_dst_swizzle(layout: BufferFormatLayout, w3: u32) -> bool {
    let dst_sel = w3 & 0xFFF;
    if dst_sel == GFX10_DST_SEL_IDENTITY {
        return true;
    }
    let sels = [
        dst_sel & 0x7,
        (dst_sel >> 3) & 0x7,
        (dst_sel >> 6) & 0x7,
        (dst_sel >> 9) & 0x7,
    ];
    let channels = match layout {
        BufferFormatLayout::A8 => 1,
        _ => layout.fields().iter().filter(|f| f.is_some()).count(),
    };
    let max_channel = 4 + u32::try_from(channels).unwrap_or(4);
    let mut has_channel = false;
    for sel in sels {
        match sel {
            0 | 1 => {}
            4..=7 if sel < max_channel => has_channel = true,
            _ => return false,
        }
    }
    has_channel
}

fn is_creatable_buffer_view(
    gpu_va: u64,
    stride: u32,
    w3: u32,
    format: BufferFormat,
) -> Option<u32> {
    let (layout, numeric) = format.parts()?;
    let texel = texel_bytes(layout);
    if w3 == GFX10_CBV_WORD3 && stride == GFX10_CBV_STRIDE_BYTES {
        return gpu_va
            .is_multiple_of(u64::from(GFX10_CBV_STRIDE_BYTES))
            .then_some(texel);
    }
    if !has_dxgi_numeric(layout, numeric) || !has_valid_dst_swizzle(layout, w3) {
        return None;
    }
    let align = if stride == 0 {
        D3D12_RAW_VIEW_ALIGN_BYTES
    } else if stride == texel {
        texel.min(D3D12_RAW_VIEW_ALIGN_BYTES)
    } else {
        if stride > D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES {
            return None;
        }
        (1u32 << stride.trailing_zeros()).min(MAX_STRUCTURED_ALIGN_BYTES)
    };
    gpu_va.is_multiple_of(u64::from(align)).then_some(texel)
}

fn view_byte_size(
    oob_select: u32,
    num_records: u32,
    stride: u32,
    texel: u32,
    is_cbv: bool,
) -> Option<u64> {
    if num_records == 0 {
        return None;
    }
    if is_cbv {
        return (num_records <= GFX10_CBV_MAX_RECORDS)
            .then(|| u64::from(num_records) * u64::from(stride));
    }
    let bytes = u64::from(num_records);
    match oob_select {
        0 | 1 if stride > 0 => {
            if stride == texel {
                (num_records <= 1 << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP)
                    .then(|| bytes * u64::from(stride))
            } else {
                num_records.checked_mul(stride).map(u64::from)
            }
        }
        0 | 1 | 3 => num_records
            .is_multiple_of(D3D12_RAW_VIEW_ALIGN_BYTES)
            .then_some(bytes),
        _ => None,
    }
}

fn has_valid_gfx10_dst_sels(w3: u32) -> bool {
    [0u32, 3, 6, 9]
        .into_iter()
        .all(|shift| !matches!((w3 >> shift) & 0x7, 2 | 3))
}

pub(super) fn decode_gfx10_buffer_descriptor(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(DescriptorVaQuery) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    let [w0, w1, w2, w3] = [
        le_u32(&bytes, 0),
        le_u32(&bytes, 4),
        le_u32(&bytes, 8),
        le_u32(&bytes, 12),
    ];
    let swizzle_enable = (w1 >> GFX10_BUF_SWIZZLE_ENABLE_SHIFT) & 0x3;
    let index_stride = (w3 >> GFX10_BUF_INDEX_STRIDE_SHIFT) & 0x3;
    if w3 == 0
        || (w1 & GFX10_BUF_VA_NONCANONICAL_BIT) != 0
        || (w3 >> GFX10_BUF_TYPE_SHIFT) != 0
        || (w3 & GFX10_BUF_RESERVED_MASK) != 0
        || (w3 & GFX10_BUF_FORMAT_FIELD) == 0
        || (swizzle_enable == 0 && index_stride != 0)
        || !has_valid_gfx10_dst_sels(w3)
    {
        return None;
    }
    let gpu_va = (u64::from(w1 & GFX10_VA_HI_MASK) << 32) | u64::from(w0);
    if gpu_va < MIN_GFX10_BUFFER_VA {
        return None;
    }
    let stride = (w1 >> GFX10_STRIDE_SHIFT) & GFX10_STRIDE_MASK;
    let format = decode_gfx10_buffer_descriptor_format(w3)?;
    let texel = is_creatable_buffer_view(gpu_va, stride, w3, format)?;
    let element = BufferElement::new(stride, format)?;
    let oob_select = (w3 >> GFX10_BUF_OOB_SELECT_SHIFT) & 0x3;
    if oob_select == 2 {
        let target = resolve_va(DescriptorVaQuery::buffer(gpu_va))?;
        if target.is_image {
            return None;
        }
        let size = target.byte_size.saturating_sub(target.offset);
        if size == 0 {
            return None;
        }
        return Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: target.resource_handle,
            offset: target.offset,
            size,
            is_uav: false,
            element,
        }));
    }
    let is_cbv = w3 == GFX10_CBV_WORD3 && stride == GFX10_CBV_STRIDE_BYTES;
    let byte_size = view_byte_size(oob_select, w2, stride, texel, is_cbv)?;
    let desc = match resolve_va(DescriptorVaQuery::buffer(gpu_va)) {
        Some(target) => CbvSrvUavDescriptor::Buffer {
            resource_handle: target.resource_handle,
            offset: target.offset,
            size: byte_size,
            is_uav: false,
            element,
        },
        None => CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size: byte_size,
            is_uav: false,
            element,
        },
    };
    Some(DescriptorSlotState::Valid(desc))
}
