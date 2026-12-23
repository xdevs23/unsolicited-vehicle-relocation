// SPDX-License-Identifier: MIT

use uvr_guest_mem::read_unaligned;
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12ResourceDesc,
    effective_mip_levels,
};
use crate::descriptor_mem::write_guest_descriptor;
use crate::device_resources::create_placed_uma_resource;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_views::ResourceFastInfo;
use crate::object_com::{com_err, com_ok};
use crate::resource_heap_sync::track_resource_heap_storage_slots;
use crate::srv_decode::{
    BufferViewRange, D3D12PlacementSrvDescRaw, D3D12PlacementUavDescRaw, decode_buffer_srv_range,
    decode_buffer_uav_range, decode_image_srv_view, decode_image_uav_view,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess, ObjectTables};
use crate::state_services::D3D12XServices;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlacedSrvImageKey {
    pub gpu_va: u64,
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub effective_mip_levels: u32,
    pub format: u32,
    pub layout: u32,
    pub sample_count: u32,
}

impl PlacedSrvImageKey {
    #[must_use]
    pub fn from_desc(gpu_va: u64, desc: &D3D12ResourceDesc) -> Self {
        Self {
            gpu_va,
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.depth_or_array_size.max(1),
            effective_mip_levels: effective_mip_levels(desc),
            format: desc.format,
            layout: desc.layout,
            sample_count: desc.sample_desc.count.max(1),
        }
    }
}

fn commit_placed_descriptor(
    tables: &mut ObjectTables,
    device_handle: u64,
    dest_cpu_handle: u64,
    descriptor: Option<CbvSrvUavDescriptor>,
    live_guest_mem: bool,
) -> ComCallOutcome {
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        });
    }
    if live_guest_mem {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 32 writable bytes of descriptor storage.
        unsafe { write_guest_descriptor(dest_cpu_handle, descriptor) };
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        dev.set_cbv_srv_uav_view(dest_cpu_handle, descriptor, true);
    }
    com_ok(HRESULT_S_OK)
}

fn handle_buffer_placed_view(
    tables: &mut ObjectTables,
    device_handle: u64,
    gpu_va: u64,
    range: Option<BufferViewRange>,
    is_uav: bool,
    dest_cpu_handle: u64,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let Some(BufferViewRange {
        offset: view_offset,
        size: view_size,
        element,
    }) = range
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        });
    }
    let resolved_buffer = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.va_map.resolve(gpu_va))
        .and_then(|(entry, base_offset)| {
            let res = tables.resources.get(&entry.resource_handle)?;
            (res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
                .then_some((entry.resource_handle, base_offset))
        });
    let descriptor = if let Some((resource_handle, base_offset)) = resolved_buffer {
        Some(CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset: base_offset.saturating_add(view_offset),
            size: view_size,
            is_uav,
            element,
        })
    } else if view_size > 0 {
        gpu_va
            .checked_add(view_offset)
            .map(|gpu_va| CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va,
                size: view_size,
                is_uav,
                element,
            })
    } else {
        None
    };
    commit_placed_descriptor(
        tables,
        device_handle,
        dest_cpu_handle,
        descriptor,
        live_guest_mem,
    )
}

fn resolve_or_create_placed_image(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    mut res_desc: D3D12ResourceDesc,
    gpu_va: u64,
    is_uav: bool,
) -> Result<u64, D3D12XError> {
    if is_uav {
        res_desc.flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    let key = PlacedSrvImageKey::from_desc(gpu_va, &res_desc);
    let dev = tables
        .devices
        .get(&device_handle)
        .ok_or(D3D12XError::UnknownHandle {
            handle: device_handle,
        })?;
    if let Some(&existing) = dev.placed_srv_images.get(&key)
        && tables.resources.contains_key(&existing)
    {
        if is_uav && let Some(res) = tables.resources.get_mut(&existing) {
            let updated = res.desc.flags | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if res.desc.flags != updated {
                res.desc.flags = updated;
                let fast_info = ResourceFastInfo {
                    gpu_va: res.gpu_va,
                    byte_size: res.byte_size,
                    desc: res.desc,
                    heap_props: res.heap_props,
                    heap_flags: res.heap_flags,
                };
                tables.fast_views.insert_resource(existing, fast_info);
                track_resource_heap_storage_slots(tables, device_handle, existing);
            }
        }
        return Ok(existing);
    }

    let new_handle = create_placed_uma_resource(services, tables, device_handle, res_desc, gpu_va)?;
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        if let Some(old_handle) = dev.placed_srv_images.insert(key, new_handle)
            && dev.placed_srv_image_keys.remove(&old_handle).is_none()
        {
            eprintln!(
                "uvr-hle-d3d12x: replaced placed SRV handle {old_handle} missing reverse key"
            );
        }
        dev.placed_srv_image_keys.extend([(new_handle, key)]);
    }
    Ok(new_handle)
}

enum PlacedViewArgs<T> {
    Ready {
        res_desc: D3D12ResourceDesc,
        view_desc: T,
        dest_cpu_handle: u64,
    },
    EarlyReturn(ComCallOutcome),
}

fn read_placed_view_args<T: Copy>(args: &[u64]) -> PlacedViewArgs<T> {
    let res_desc_ptr = args.first().copied().unwrap_or(0);
    let view_desc_ptr = args.get(1).copied().unwrap_or(0);
    let dest_cpu_handle = args.get(2).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return PlacedViewArgs::EarlyReturn(com_ok(HRESULT_S_OK));
    }
    if res_desc_ptr == 0 || view_desc_ptr == 0 {
        return PlacedViewArgs::EarlyReturn(com_ok(HRESULT_E_INVALIDARG));
    }
    // SAFETY: Caller passed non-null `res_desc_ptr` as `const D3D12_RESOURCE_DESC *`; `read_unaligned` is required at this FFI boundary to read the guest struct without alignment assumptions.
    let Ok(res_desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(res_desc_ptr) }) else {
        return PlacedViewArgs::EarlyReturn(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed non-null `view_desc_ptr` as a guest placement view descriptor pointer; `read_unaligned` is required at this FFI boundary to read the guest struct without alignment assumptions.
    let Ok(view_desc) = (unsafe { read_unaligned::<T>(view_desc_ptr) }) else {
        return PlacedViewArgs::EarlyReturn(com_ok(HRESULT_E_INVALIDARG));
    };
    PlacedViewArgs::Ready {
        res_desc,
        view_desc,
        dest_cpu_handle,
    }
}

pub fn handle_create_placed_srv_x(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let (res_desc, placed_srv, dest_cpu_handle) =
        match read_placed_view_args::<D3D12PlacementSrvDescRaw>(args) {
            PlacedViewArgs::Ready {
                res_desc,
                view_desc,
                dest_cpu_handle,
            } => (res_desc, view_desc, dest_cpu_handle),
            PlacedViewArgs::EarlyReturn(outcome) => return outcome,
        };
    if placed_srv.gpu_va == 0 {
        return commit_placed_descriptor(
            tables,
            device_handle,
            dest_cpu_handle,
            None,
            live_guest_mem,
        );
    }
    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let range = decode_buffer_srv_range(&placed_srv.srv, res_desc.width);
        return handle_buffer_placed_view(
            tables,
            device_handle,
            placed_srv.gpu_va,
            range,
            false,
            dest_cpu_handle,
            live_guest_mem,
        );
    }
    let Some(view) = decode_image_srv_view(&placed_srv.srv) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let resource_handle = match resolve_or_create_placed_image(
        services,
        tables,
        device_handle,
        res_desc,
        placed_srv.gpu_va,
        false,
    ) {
        Ok(handle) => handle,
        Err(err) => return com_err(&err),
    };
    let descriptor = Some(CbvSrvUavDescriptor::Image {
        resource_handle,
        access: ImageDescriptorAccess::Srv,
        view: Some(view),
    });
    commit_placed_descriptor(
        tables,
        device_handle,
        dest_cpu_handle,
        descriptor,
        live_guest_mem,
    )
}

pub fn handle_create_placed_uav_x(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let (res_desc, placed_uav, dest_cpu_handle) =
        match read_placed_view_args::<D3D12PlacementUavDescRaw>(args) {
            PlacedViewArgs::Ready {
                res_desc,
                view_desc,
                dest_cpu_handle,
            } => (res_desc, view_desc, dest_cpu_handle),
            PlacedViewArgs::EarlyReturn(outcome) => return outcome,
        };
    if placed_uav.gpu_va == 0 {
        return commit_placed_descriptor(
            tables,
            device_handle,
            dest_cpu_handle,
            None,
            live_guest_mem,
        );
    }
    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let range = decode_buffer_uav_range(&placed_uav.uav, res_desc.width);
        return handle_buffer_placed_view(
            tables,
            device_handle,
            placed_uav.gpu_va,
            range,
            true,
            dest_cpu_handle,
            live_guest_mem,
        );
    }
    let view = decode_image_uav_view(&placed_uav.uav);
    let resource_handle = match resolve_or_create_placed_image(
        services,
        tables,
        device_handle,
        res_desc,
        placed_uav.gpu_va,
        true,
    ) {
        Ok(handle) => handle,
        Err(err) => return com_err(&err),
    };
    let descriptor = Some(CbvSrvUavDescriptor::Image {
        resource_handle,
        access: ImageDescriptorAccess::Uav,
        view: Some(view),
    });
    commit_placed_descriptor(
        tables,
        device_handle,
        dest_cpu_handle,
        descriptor,
        live_guest_mem,
    )
}
