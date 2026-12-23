// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{ImageSubresourceRange, ImageViewSpec, PixelFormat};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_f32_slice, read_slice};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_RESOURCE_DIMENSION_BUFFER,
};
use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_render::read_clear_rects;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::decode_dxgi_format;
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::state::{CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp};
use crate::state_services::D3D12XServices;
use crate::storage_companion::depth_storage_format;

enum ClearUavValues {
    Uint([u32; 4]),
    Float([f32; 4]),
}

impl ClearUavValues {
    fn fill_word(&self) -> u32 {
        match self {
            Self::Uint(values) => values[0],
            Self::Float(values) => values[0].to_bits(),
        }
    }

    fn into_image_color(self, view_format: PixelFormat) -> [f32; 4] {
        match self {
            Self::Float(values) => uav_float_to_clear_color(view_format, values),
            Self::Uint(values) => uav_uint_to_clear_color(view_format, values),
        }
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros().saturating_sub(21);
            let norm_mant = (mant << shift) & 0x03FF;
            let f32_exp = (127u32 - 14).saturating_sub(shift);
            sign | (f32_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn float_to_u32_clamped(v: f32) -> u32 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if v >= 4_294_967_296.0 {
        return u32::MAX;
    }
    let bits = v.to_bits();
    let exp = i32::try_from((bits >> 23) & 0xFF).unwrap_or(0) - 127;
    if exp < 0 {
        return 0;
    }
    let mant = (bits & 0x007F_FFFF) | 0x0080_0000;
    if exp >= 23 {
        let shift = u32::try_from(exp - 23).unwrap_or(0);
        mant.checked_shl(shift).unwrap_or(u32::MAX)
    } else {
        let shift = u32::try_from(23 - exp).unwrap_or(0);
        mant >> shift
    }
}

fn float_to_i32_clamped(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    if v <= -2_147_483_648.0 {
        return i32::MIN;
    }
    if v >= 2_147_483_648.0 {
        return i32::MAX;
    }
    let mag = float_to_u32_clamped(v.abs());
    if v.is_sign_negative() {
        i32::try_from(mag).map_or(i32::MIN, i32::wrapping_neg)
    } else {
        i32::try_from(mag).unwrap_or(i32::MAX)
    }
}

pub(crate) fn align_buffer_fill_range(
    offset: u64,
    size: u64,
    byte_size: u64,
) -> Option<(u64, u64)> {
    let clamped_start = offset.min(byte_size);
    let remaining = byte_size.saturating_sub(clamped_start);
    let clamped_size = if size > 0 {
        size.min(remaining)
    } else {
        remaining
    };
    let end = clamped_start.checked_add(clamped_size)?;
    let aligned_start = clamped_start.checked_next_multiple_of(4)?;
    let aligned_end = end & !3u64;
    let aligned_size = aligned_end.checked_sub(aligned_start)?;
    (aligned_size >= 4).then_some((aligned_start, aligned_size))
}

pub(crate) fn uav_uint_to_clear_color(format: PixelFormat, values: [u32; 4]) -> [f32; 4] {
    match format {
        PixelFormat::R8Unorm
        | PixelFormat::Rg8Unorm
        | PixelFormat::Rgba8Unorm
        | PixelFormat::Bgra8Unorm
        | PixelFormat::A8Unorm => {
            values.map(|v| f32::from(u8::try_from(v & 0xFF).unwrap_or(0)) / 255.0)
        }
        PixelFormat::R16Unorm | PixelFormat::Rg16Unorm | PixelFormat::Rgba16Unorm => {
            values.map(|v| f32::from(u16::try_from(v & 0xFFFF).unwrap_or(0)) / 65_535.0)
        }
        PixelFormat::R16Float | PixelFormat::Rg16Float | PixelFormat::Rgba16Float => {
            values.map(|v| f16_bits_to_f32(u16::try_from(v & 0xFFFF).unwrap_or(0)))
        }
        _ => values.map(f32::from_bits),
    }
}

pub(crate) fn uav_float_to_clear_color(format: PixelFormat, values: [f32; 4]) -> [f32; 4] {
    if format.is_uint() {
        values.map(|v| f32::from_bits(float_to_u32_clamped(v)))
    } else if format.is_sint() {
        values.map(|v| f32::from_bits(float_to_i32_clamped(v).cast_unsigned()))
    } else {
        values
    }
}

fn image_view_subresource(spec: ImageViewSpec) -> Option<ImageSubresourceRange> {
    let mip_count = spec.mip_count.max(1);
    if spec.base_mip == 0 && mip_count == 1 && spec.base_layer == 0 && spec.layer_count == 0 {
        None
    } else {
        Some(ImageSubresourceRange {
            base_mip: spec.base_mip,
            mip_count,
            base_layer: spec.base_layer,
            layer_count: spec.layer_count,
        })
    }
}

fn read_uint4(ptr: u64) -> Option<[u32; 4]> {
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller passed `Values` (`const UINT[4]`) for `ClearUnorderedAccessViewUint`.
    let bytes = unsafe { read_slice(ptr, 16) }.ok()?;
    let (chunks, _) = bytes.as_chunks::<4>();
    if chunks.len() < 4 {
        return None;
    }
    Some([
        u32::from_le_bytes(chunks[0]),
        u32::from_le_bytes(chunks[1]),
        u32::from_le_bytes(chunks[2]),
        u32::from_le_bytes(chunks[3]),
    ])
}

fn read_float4(ptr: u64) -> Option<[f32; 4]> {
    if ptr == 0 {
        return None;
    }
    // SAFETY: Caller passed `Values` (`const FLOAT[4]`) for `ClearUnorderedAccessViewFloat`.
    let vals = unsafe { read_f32_slice(ptr, 4) }.ok()?;
    let [r, g, b, a] = vals.as_slice() else {
        return None;
    };
    Some([*r, *g, *b, *a])
}

fn record_clear_uav(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    values: ClearUavValues,
) -> ComCallOutcome {
    let [_, cpu_handle, res_ptr, _, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let num_rects = arg_u32_at(args, 4).unwrap_or(0);
    let rects_ptr = args.get(5).copied().unwrap_or(0);
    // SAFETY: Caller passed `pResource` as an `ID3D12Resource *` COM proxy.
    let Ok(res_handle) = (unsafe { read_com_proxy_handle(res_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(t) => t,
        Err(D3D12XError::InvalidArgument) => return com_ok(HRESULT_E_INVALIDARG),
        Err(err) => return com_err(&err),
    };

    let (device_handle, list_type) =
        match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
            Ok(c) => (c.device_handle, c.list_type),
            Err(outcome) => return outcome,
        };
    if matches!(
        list_type,
        D3D12_COMMAND_LIST_TYPE_COPY | D3D12_COMMAND_LIST_TYPE_BUNDLE
    ) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let Some(rects) = target.into_rects() else {
        return com_ok(HRESULT_S_OK);
    };
    let Some((res_desc, res_byte_size, depth_storage)) =
        tables.resources.get(&res_handle).map(|r| {
            let depth_storage = depth_storage_format(&r.desc, r.backing_flags.used_as_dsv());
            (r.desc, r.byte_size, depth_storage)
        })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let view_desc = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.cbv_srv_uav_views.get(&cpu_handle).copied());

    let planned = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let (offset, size) = match view_desc {
            Some(CbvSrvUavDescriptor::Buffer {
                resource_handle,
                offset,
                size,
                ..
            }) if resource_handle == res_handle => (offset, size),
            _ => (0, res_byte_size),
        };
        align_buffer_fill_range(offset, size, res_byte_size).map(|(off, sz)| {
            RecordedCmdOp::FillBuffer {
                resource: res_handle,
                offset: off,
                size: sz,
                value: values.fill_word(),
            }
        })
    } else {
        let matched_view = match view_desc {
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                view,
                ..
            }) if resource_handle == res_handle => view,
            _ => None,
        };
        let view_format = depth_storage
            .or_else(|| matched_view.map(|spec| spec.format))
            .filter(|&fmt| fmt != PixelFormat::Unknown)
            .unwrap_or_else(|| decode_dxgi_format(res_desc.format));
        let subresource = matched_view.and_then(image_view_subresource);
        if !rects.is_empty() {
            mark_resource_attachment_usage(tables, res_handle, false);
        }
        Some(RecordedCmdOp::ClearColor {
            resource: res_handle,
            view_format,
            color: values.into_image_color(view_format),
            rects,
            subresource,
        })
    };

    if let Some(op) = planned
        && let Some(cmd) = tables.command_lists.get_mut(&handle)
    {
        cmd.recorded_ops.push(op);
    }
    services.record_dx_metric(DxMetricKind::Clear, 1);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_clear_unordered_access_view_uint(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let values_ptr = args.get(3).copied().unwrap_or(0);
    let Some(values) = read_uint4(values_ptr) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    record_clear_uav(services, tables, handle, args, ClearUavValues::Uint(values))
}

pub(crate) fn cmd_clear_unordered_access_view_float(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let values_ptr = args.get(3).copied().unwrap_or(0);
    let Some(values) = read_float4(values_ptr) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    record_clear_uav(
        services,
        tables,
        handle,
        args,
        ClearUavValues::Float(values),
    )
}

#[cfg(test)]
#[path = "tests_clear_uav.rs"]
mod tests;
