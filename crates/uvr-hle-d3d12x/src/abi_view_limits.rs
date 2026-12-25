// SPDX-License-Identifier: MIT

pub(crate) const D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP: u32 = 27;
pub(crate) const D3D12_REQ_CONSTANT_BUFFER_BYTES: u64 = 4096 * 16;
pub(crate) const D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES: u32 = 2048;
pub(crate) const D3D12_RAW_VIEW_ALIGN_BYTES: u32 = 4;

#[must_use]
pub(crate) fn raw_vertex_stream_bytes(size_in_bytes: u32, stride_in_bytes: u32) -> Option<u64> {
    let addressable = match stride_in_bytes {
        0 => size_in_bytes.min(D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES),
        1..=D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES => size_in_bytes,
        _ => return None,
    };
    Some(u64::from(addressable))
}
