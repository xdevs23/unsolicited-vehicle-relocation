// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::ImageSubresourceRange;
use uvr_guest_mem::{read_com_proxy_handle, read_unaligned};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ConsoleSamplerDesc, D3D12ConstantBufferViewDesc,
    D3D12DsvDescRaw, D3D12RtvDescRaw, D3D12SamplerDesc, decode_dsv_subresource,
    decode_rtv_subresource,
};
use crate::descriptor_mem::{write_guest_descriptor, write_guest_sampler_descriptor};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::decode_dxgi_format;
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::sampler_decode::{decode_console_sampler_desc, decode_d3d12_sampler_desc};
use crate::srv_decode::{
    D3D12ShaderResourceViewDescRaw, D3D12UnorderedAccessViewDescRaw, decode_buffer_srv_range,
    decode_buffer_uav_range, decode_image_srv_view, decode_image_uav_view,
};
use crate::state::{CbvSrvUavDescriptor, DsvDescriptor, ObjectTables, RtvDescriptor};

pub(crate) fn set_tracked_view<V: Copy>(map: &mut HashMap<u64, V>, handle: u64, value: Option<V>) {
    match value {
        Some(v) => if map.insert(handle, v).is_some() {},
        None => if map.remove(&handle).is_some() {},
    }
}

pub(crate) fn decode_rtv_or_dsv_args(
    args: &[u64],
    is_dsv: bool,
) -> Option<(Option<u64>, u32, Option<ImageSubresourceRange>, u64)> {
    let res_ptr = args.first().copied().unwrap_or(0);
    let desc_ptr = args.get(1).copied().unwrap_or(0);
    let dest_cpu_handle = args.get(2).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return None;
    }
    let (desc_format, subresource) = if desc_ptr == 0 {
        (0, None)
    } else if is_dsv {
        // SAFETY: Caller passed `pDesc` as `const D3D12_DEPTH_STENCIL_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12DsvDescRaw>(desc_ptr) }
            .ok()
            .map_or((0, None), |desc| {
                (desc.format, decode_dsv_subresource(&desc))
            })
    } else {
        // SAFETY: Caller passed `pDesc` as `const D3D12_RENDER_TARGET_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12RtvDescRaw>(desc_ptr) }
            .ok()
            .map_or((0, None), |desc| {
                (desc.format, decode_rtv_subresource(&desc))
            })
    };
    // SAFETY: Caller passed optional `pResource` as an `ID3D12Resource *` COM proxy.
    let res_handle = unsafe { read_com_proxy_handle(res_ptr, ComInterfaceId::D3D12Resource) }.ok();
    Some((res_handle, desc_format, subresource, dest_cpu_handle))
}

pub fn handle_create_rtv_or_dsv(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    is_dsv: bool,
) -> ComCallOutcome {
    let Some((res_handle, desc_format, subresource, dest_cpu_handle)) =
        decode_rtv_or_dsv_args(args, is_dsv)
    else {
        return com_ok(HRESULT_S_OK);
    };
    let raw_format = if desc_format != 0 {
        desc_format
    } else {
        res_handle
            .and_then(|h| tables.resources.get(&h))
            .map_or(0, |r| r.desc.format)
    };
    let format = decode_dxgi_format(raw_format);
    if let Some(h) = res_handle {
        mark_resource_attachment_usage(tables, h, is_dsv);
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        if is_dsv {
            let view = DsvDescriptor {
                resource_handle: res_handle,
                format,
                subresource,
            };
            set_tracked_view(&mut dev.dsv_views, dest_cpu_handle, Some(view));
            tables
                .fast_views
                .set_dsv_view(device_handle, dest_cpu_handle, view);
        } else {
            let view = RtvDescriptor {
                resource_handle: res_handle,
                format,
                subresource,
            };
            set_tracked_view(&mut dev.rtv_views, dest_cpu_handle, Some(view));
            tables
                .fast_views
                .set_rtv_view(device_handle, dest_cpu_handle, view);
        }
    }
    com_ok(HRESULT_S_OK)
}

pub fn handle_create_cbv(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let desc_ptr = args.first().copied().unwrap_or(0);
    let dest_cpu_handle = args.get(1).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let cbv_desc = if desc_ptr != 0 {
        // SAFETY: Caller passed `pDesc` as `const D3D12_CONSTANT_BUFFER_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12ConstantBufferViewDesc>(desc_ptr) }.ok()
    } else {
        None
    };

    let mut wrote_view = None;
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        let view = cbv_desc.and_then(|desc| {
            if desc.buffer_location == 0 {
                return None;
            }
            if let Some((entry, offset)) = dev.va_map.resolve(desc.buffer_location) {
                Some(CbvSrvUavDescriptor::Buffer {
                    resource_handle: entry.resource_handle,
                    offset,
                    size: u64::from(desc.size_in_bytes),
                    is_uav: false,
                    stride: 0,
                })
            } else if desc.size_in_bytes > 0 {
                Some(CbvSrvUavDescriptor::RawUmaBuffer {
                    gpu_va: desc.buffer_location,
                    size: u64::from(desc.size_in_bytes),
                    stride: 0,
                })
            } else {
                None
            }
        });
        set_tracked_view(&mut dev.cbv_srv_uav_views, dest_cpu_handle, view);
        wrote_view = Some(view);
    }
    if live_guest_mem && let Some(view) = wrote_view {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 32 writable bytes of descriptor storage.
        if let Err(err) = unsafe { write_guest_descriptor(dest_cpu_handle, view) } {
            return com_err(&err);
        }
    }
    com_ok(HRESULT_S_OK)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerDescAbi {
    Pc,
    Console,
}

unsafe fn read_and_decode_sampler<T: Copy>(
    desc_ptr: u64,
    decode: fn(&T) -> Option<uvr_gfx_core::SamplerDesc>,
) -> Option<uvr_gfx_core::SamplerDesc> {
    // SAFETY: Caller upholds the COM `CreateSampler`/`CreateSamplerX` ABI contract that `desc_ptr`
    // points to `size_of::<T>()` readable bytes of guest memory for the selected descriptor layout.
    let raw = unsafe { read_unaligned::<T>(desc_ptr) }.ok()?;
    decode(&raw)
}

pub(crate) fn decode_sampler_arg(
    desc_ptr: u64,
    abi: SamplerDescAbi,
) -> Result<Option<uvr_gfx_core::SamplerDesc>, ComCallOutcome> {
    if desc_ptr == 0 {
        return Ok(None);
    }
    let decoded = match abi {
        SamplerDescAbi::Pc => {
            // SAFETY: `CreateSampler` (slot 22) ABI passes a guest `const D3D12_SAMPLER_DESC *`
            // covering 52 readable bytes; `read_unaligned` is required because guest memory is
            // passed by raw `u64` address without Rust alignment guarantees.
            unsafe {
                read_and_decode_sampler::<D3D12SamplerDesc>(desc_ptr, decode_d3d12_sampler_desc)
            }
        }
        SamplerDescAbi::Console => {
            // SAFETY: `CreateSamplerX` (slot 61) ABI passes a guest 56-byte console sampler
            // descriptor pointer; `read_unaligned` is required because guest memory is passed
            // by raw `u64` address without Rust alignment guarantees.
            unsafe {
                read_and_decode_sampler::<D3D12ConsoleSamplerDesc>(
                    desc_ptr,
                    decode_console_sampler_desc,
                )
            }
        }
    };
    decoded
        .map(Some)
        .ok_or_else(|| com_ok(HRESULT_E_INVALIDARG))
}

pub fn handle_create_sampler(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    abi: SamplerDescAbi,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let desc_ptr = args.first().copied().unwrap_or(0);
    let dest_cpu_handle = args.get(1).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let sampler = match decode_sampler_arg(desc_ptr, abi) {
        Ok(s) => s,
        Err(outcome) => return outcome,
    };

    let mut found_device = false;
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        set_tracked_view(&mut dev.sampler_views, dest_cpu_handle, sampler);
        found_device = true;
    }
    if live_guest_mem && found_device {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 16 writable bytes of sampler descriptor storage.
        unsafe { write_guest_sampler_descriptor(dest_cpu_handle, sampler) };
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn build_srv_or_uav_descriptor(
    resource_handle: u64,
    dimension: u32,
    byte_size: u64,
    is_uav: bool,
    srv_desc: Option<D3D12ShaderResourceViewDescRaw>,
    uav_desc: Option<D3D12UnorderedAccessViewDescRaw>,
) -> Result<CbvSrvUavDescriptor, ComCallOutcome> {
    if dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let (offset, size, stride) = if is_uav {
            uav_desc.map_or((0, byte_size, 0), |desc| {
                decode_buffer_uav_range(&desc, byte_size)
            })
        } else {
            srv_desc.map_or((0, byte_size, 0), |desc| {
                decode_buffer_srv_range(&desc, byte_size)
            })
        };
        Ok(CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
            is_uav,
            stride,
        })
    } else {
        let view = if is_uav {
            uav_desc.map(|desc| decode_image_uav_view(&desc))
        } else if let Some(desc) = srv_desc {
            let Some(decoded) = decode_image_srv_view(&desc) else {
                return Err(com_ok(HRESULT_E_INVALIDARG));
            };
            Some(decoded)
        } else {
            None
        };
        Ok(CbvSrvUavDescriptor::Image {
            resource_handle,
            is_uav,
            view,
        })
    }
}

pub fn handle_create_srv_or_uav(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    is_uav: bool,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let res_ptr = args.first().copied().unwrap_or(0);
    let desc_ptr = args.get(if is_uav { 2 } else { 1 }).copied().unwrap_or(0);
    let dest_cpu_handle = args.get(if is_uav { 3 } else { 2 }).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed optional `pResource` as an `ID3D12Resource *` COM proxy.
    let res_handle = unsafe { read_com_proxy_handle(res_ptr, ComInterfaceId::D3D12Resource) }.ok();
    let srv_desc = if !is_uav && desc_ptr != 0 {
        // SAFETY: Caller passed `pDesc` as `const D3D12_SHADER_RESOURCE_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12ShaderResourceViewDescRaw>(desc_ptr) }.ok()
    } else {
        None
    };
    let uav_desc = if is_uav && desc_ptr != 0 {
        // SAFETY: Caller passed `pDesc` as `const D3D12_UNORDERED_ACCESS_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12UnorderedAccessViewDescRaw>(desc_ptr) }.ok()
    } else {
        None
    };

    let view = match res_handle.and_then(|h| {
        tables
            .resources
            .get(&h)
            .map(|r| (h, r.desc.dimension, r.byte_size))
    }) {
        Some((resource_handle, dimension, byte_size)) => match build_srv_or_uav_descriptor(
            resource_handle,
            dimension,
            byte_size,
            is_uav,
            srv_desc,
            uav_desc,
        ) {
            Ok(desc) => Some(desc),
            Err(outcome) => return outcome,
        },
        None => None,
    };
    if !tables.devices.contains_key(&device_handle) {
        return com_ok(HRESULT_S_OK);
    }
    if live_guest_mem {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 32 writable bytes of descriptor storage.
        if let Err(err) = unsafe { write_guest_descriptor(dest_cpu_handle, view) } {
            return com_err(&err);
        }
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        set_tracked_view(&mut dev.cbv_srv_uav_views, dest_cpu_handle, view);
    }
    com_ok(HRESULT_S_OK)
}
