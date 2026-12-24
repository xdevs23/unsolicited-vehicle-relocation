// SPDX-License-Identifier: MIT

use std::mem::size_of;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{GraphicsDevice, PixelFormat, RootArgumentLayout, ScissorOp};
use uvr_guest_mem::{
    arg_u32, arg_u32_at, read_com_proxy_handle, read_f32_slice, read_slice, read_u64,
    read_unaligned,
};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{D3D12IndexBufferView, D3D12VertexBufferView};
use crate::cmdlist_bind::read_rtv_handles;
use crate::cmdlist_com::{
    D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP, D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP,
    D3D12X_WRITE_VALUE_TIMESTAMP_MASK,
};
use crate::cmdlist_render::{
    D3D12_MAX_ROOT_SIGNATURE_DWORDS, read_clear_rects, read_validated_array,
};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG};
use crate::fast_cmd_ops::{CopyBufferRegionOp, DecodedVertexBuffers, PipelinedRenderTargets};
use crate::fast_views::FastTableViews;
use crate::memory_value::{MemoryWait, MemoryWaitCompare, RecordedWriteValue};
use crate::object_com::{com_err, com_ok};

pub(crate) const D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT: u32 = 32;

pub(crate) fn max_push_constant_dwords(gpu_device: Option<&Arc<dyn GraphicsDevice>>) -> u32 {
    gpu_device
        .and_then(|gpu| {
            let bytes = usize::try_from(gpu.capabilities().limits.max_push_constants_size).ok()?;
            u32::try_from(bytes / size_of::<u32>()).ok()
        })
        .unwrap_or(D3D12_MAX_ROOT_SIGNATURE_DWORDS)
}

#[derive(Clone, Copy)]
pub(crate) enum RootConstantTarget {
    Bound { flat_offset: usize },
    Deferred,
}

pub(crate) fn validate_root_constant_target(
    bound_rs: Option<u64>,
    max_deferred_dwords: u32,
    layout: Option<&RootArgumentLayout>,
    root_param_index: u32,
    dest_offset: u32,
    count: u32,
) -> Result<RootConstantTarget, ComCallOutcome> {
    if bound_rs.is_none() {
        if dest_offset
            .checked_add(count)
            .is_none_or(|end| end > max_deferred_dwords)
        {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        }
        return Ok(RootConstantTarget::Deferred);
    }
    let Some(layout) = layout else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let (Some(push_offset), Some(param_count)) = (
        layout.push_offset_dwords(root_param_index),
        layout.constant_count(root_param_index),
    ) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    if dest_offset
        .checked_add(count)
        .is_none_or(|end| end > param_count)
    {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let Some(flat_offset) = push_offset
        .checked_add(dest_offset)
        .and_then(|off| usize::try_from(off).ok())
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(RootConstantTarget::Bound { flat_offset })
}

pub(crate) fn read_root_32bit_constants(
    src_ptr: u64,
    count: u32,
) -> Result<Vec<u32>, ComCallOutcome> {
    let Some(byte_len) = usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(size_of::<u32>()))
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcData` with `count` readable 32-bit constants, bounds-checked before reading.
    let Ok(bytes) = (unsafe { read_slice(src_ptr, byte_len) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect())
}

pub(crate) fn decode_vertex_buffers(
    args: &[u64],
) -> Result<Option<DecodedVertexBuffers>, ComCallOutcome> {
    let start_slot = arg_u32_at(args, 0).unwrap_or(0);
    let Some(num_views) = arg_u32_at(args, 1) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let Some(end_slot_u32) = start_slot.checked_add(num_views) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    if end_slot_u32 > D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    if num_views == 0 {
        return Ok(None);
    }
    let (Ok(start_slot_usize), Ok(end_slot_usize)) =
        (usize::try_from(start_slot), usize::try_from(end_slot_u32))
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let views_ptr = args.get(2).copied().unwrap_or(0);
    if views_ptr == 0 {
        return Ok(Some(DecodedVertexBuffers {
            start_slot: start_slot_usize,
            end_slot: end_slot_usize,
            views: None,
        }));
    }
    let views = read_validated_array::<D3D12VertexBufferView>(num_views, views_ptr)
        .map_err(|err| com_err(&err))?;
    Ok(Some(DecodedVertexBuffers {
        start_slot: start_slot_usize,
        end_slot: end_slot_usize,
        views: Some(views),
    }))
}

pub(crate) fn decode_index_buffer_view(
    args: &[u64],
) -> Result<Option<D3D12IndexBufferView>, ComCallOutcome> {
    let view_ptr = args.first().copied().unwrap_or(0);
    if view_ptr == 0 {
        return Ok(None);
    }
    // SAFETY: Caller passed `pView` as `const D3D12_INDEX_BUFFER_VIEW *`.
    let Ok(v) = (unsafe { read_unaligned::<D3D12IndexBufferView>(view_ptr) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(Some(v))
}

pub(crate) fn decode_copy_buffer_region_args(
    args: &[u64],
) -> Result<CopyBufferRegionOp, ComCallOutcome> {
    let [dst_ptr, dst_offset, src_ptr, src_offset, num_bytes, ..] = *args else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pDstBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(CopyBufferRegionOp {
        dst_resource,
        dst_offset,
        src_resource,
        src_offset,
        num_bytes,
    })
}

pub(crate) fn decode_copy_resource_args(args: &[u64]) -> Result<(u64, u64), ComCallOutcome> {
    let [dst_ptr, src_ptr, ..] = *args else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pDstResource` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcResource` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok((dst_resource, src_resource))
}

pub(crate) fn decode_write_value_args(
    args: &[u64],
    is_64: bool,
) -> Result<(u64, RecordedWriteValue), ComCallOutcome> {
    if is_64 {
        let [address, value, _, flags_raw, ..] = *args else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        if !address.is_multiple_of(8) {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        }
        let kind = match arg_u32(flags_raw) & D3D12X_WRITE_VALUE_TIMESTAMP_MASK {
            0 => RecordedWriteValue::Value64(value),
            D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP => RecordedWriteValue::GpuTimestamp,
            D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP => RecordedWriteValue::SystemTimestamp,
            _ => return Err(com_ok(HRESULT_E_INVALIDARG)),
        };
        Ok((address, kind))
    } else {
        let [address, value_raw, ..] = *args else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        if !address.is_multiple_of(4) {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        }
        Ok((address, RecordedWriteValue::Value32(arg_u32(value_raw))))
    }
}

pub(crate) fn decode_wait_memory_args(
    args: &[u64],
    is_64bit: bool,
) -> Result<MemoryWait, ComCallOutcome> {
    let [address, compare_raw, value_raw, ..] = *args else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let (alignment, value) = if is_64bit {
        (8, value_raw)
    } else {
        (4, u64::from(arg_u32(value_raw)))
    };
    if !address.is_multiple_of(alignment) {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let compare = MemoryWaitCompare::decode(arg_u32(compare_raw)).map_err(|err| com_err(&err))?;
    Ok(MemoryWait {
        address,
        compare,
        value,
        is_64bit,
    })
}

pub(crate) fn decode_render_targets_args(
    args: &[u64],
) -> Result<(Vec<u64>, Option<u64>), ComCallOutcome> {
    let num_rtvs_u32 = arg_u32_at(args, 0).unwrap_or(0);
    let rtv_ptr = args.get(1).copied().unwrap_or(0);
    let single_range = arg_u32_at(args, 2).unwrap_or(0) != 0;
    let dsv_ptr = args.get(3).copied().unwrap_or(0);
    let rtv_handles = read_rtv_handles(num_rtvs_u32, rtv_ptr, single_range)?;
    let dsv_handle = if dsv_ptr != 0 {
        // SAFETY: Caller passed non-null `pDepthStencilDescriptor` (`const D3D12_CPU_DESCRIPTOR_HANDLE *`).
        unsafe { read_u64(dsv_ptr) }.ok()
    } else {
        None
    };
    Ok((rtv_handles, dsv_handle))
}

pub(crate) fn resolve_render_targets(
    views: &FastTableViews,
    device_handle: u64,
    rtv_handles: &[u64],
    dsv_handle: Option<u64>,
) -> PipelinedRenderTargets {
    let mut rtv_formats = Vec::with_capacity(rtv_handles.len());
    let mut rtv_resources = Vec::with_capacity(rtv_handles.len());
    let mut rtv_subresources = Vec::with_capacity(rtv_handles.len());
    for &h in rtv_handles {
        if let Some(view) = views.rtv_view(device_handle, h) {
            let fmt = if view.resource_handle.is_some() {
                view.format
            } else {
                PixelFormat::Unknown
            };
            rtv_formats.push(fmt);
            rtv_resources.push(view.resource_handle);
            rtv_subresources.push(view.subresource);
        } else {
            rtv_formats.push(PixelFormat::Unknown);
            rtv_resources.push(None);
            rtv_subresources.push(None);
        }
    }
    let (dsv_format, dsv_resource, dsv_subresource) = dsv_handle
        .and_then(|h| views.dsv_view(device_handle, h))
        .map_or((PixelFormat::Unknown, None, None), |v| {
            let fmt = if v.resource_handle.is_some() {
                v.format
            } else {
                PixelFormat::Unknown
            };
            (fmt, v.resource_handle, v.subresource)
        });
    PipelinedRenderTargets {
        rtv_formats,
        rtv_resources,
        rtv_subresources,
        dsv_format,
        dsv_resource,
        dsv_subresource,
    }
}

pub(crate) struct DecodedClearDsv {
    pub(crate) dsv_cpu_handle: u64,
    pub(crate) flags: u32,
    pub(crate) depth: f32,
    pub(crate) stencil: u8,
    pub(crate) rects: Option<Vec<ScissorOp>>,
}

pub(crate) fn decode_clear_dsv_args(args: &[u64]) -> Result<DecodedClearDsv, ComCallOutcome> {
    let dsv_cpu_handle = args.first().copied().unwrap_or(0);
    let flags = arg_u32_at(args, 1).unwrap_or(0);
    let Some(depth_bits) = arg_u32_at(args, 2) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let depth = f32::from_bits(depth_bits);
    let stencil = arg_u32_at(args, 3).unwrap_or(0).to_le_bytes()[0];
    let num_rects = arg_u32_at(args, 4).unwrap_or(0);
    let rects_ptr = args.get(5).copied().unwrap_or(0);
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(t) => t,
        Err(D3D12XError::InvalidArgument) => return Err(com_ok(HRESULT_E_INVALIDARG)),
        Err(err) => return Err(com_err(&err)),
    };
    Ok(DecodedClearDsv {
        dsv_cpu_handle,
        flags,
        depth,
        stencil,
        rects: target.into_rects(),
    })
}

pub(crate) struct DecodedClearRtv {
    pub(crate) rtv_cpu_handle: u64,
    pub(crate) color: [f32; 4],
    pub(crate) rects: Option<Vec<ScissorOp>>,
}

pub(crate) fn decode_clear_rtv_args(args: &[u64]) -> Result<DecodedClearRtv, ComCallOutcome> {
    let rtv_cpu_handle = args.first().copied().unwrap_or(0);
    let color_ptr = args.get(1).copied().unwrap_or(0);
    let num_rects = arg_u32_at(args, 2).unwrap_or(0);
    let rects_ptr = args.get(3).copied().unwrap_or(0);
    if color_ptr == 0 {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    // SAFETY: Caller passed `ColorRGBA` (`const FLOAT[4]`) for `ClearRenderTargetView`.
    let Ok(color_vec) = (unsafe { read_f32_slice(color_ptr, 4) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let [red, green, blue, alpha] = color_vec.as_slice() else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(rect_target) => rect_target,
        Err(D3D12XError::InvalidArgument) => return Err(com_ok(HRESULT_E_INVALIDARG)),
        Err(err) => return Err(com_err(&err)),
    };
    Ok(DecodedClearRtv {
        rtv_cpu_handle,
        color: [*red, *green, *blue, *alpha],
        rects: target.into_rects(),
    })
}
