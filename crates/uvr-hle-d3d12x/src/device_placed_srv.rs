// SPDX-License-Identifier: MIT

use uvr_guest_mem::read_unaligned;
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc};
use crate::descriptor_mem::write_guest_descriptor;
use crate::device_descriptors::set_tracked_view;
use crate::device_resources::create_placed_uma_resource;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::srv_decode::{D3D12PlacementSrvDescRaw, decode_buffer_srv_range, decode_image_srv_view};
use crate::state::{CbvSrvUavDescriptor, ObjectTables, PlacedSrvImageKey};
use crate::state_services::D3D12XServices;

fn commit_placed_srv_descriptor(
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
        if let Err(err) = unsafe { write_guest_descriptor(dest_cpu_handle, descriptor) } {
            return com_err(&err);
        }
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        set_tracked_view(&mut dev.cbv_srv_uav_views, dest_cpu_handle, descriptor);
    }
    com_ok(HRESULT_S_OK)
}

fn handle_buffer_placed_srv(
    tables: &mut ObjectTables,
    device_handle: u64,
    res_desc: &D3D12ResourceDesc,
    placed_srv: &D3D12PlacementSrvDescRaw,
    dest_cpu_handle: u64,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let (srv_offset, srv_size, srv_stride) =
        decode_buffer_srv_range(&placed_srv.srv, res_desc.width);
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        });
    }
    let resolved_buffer = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.va_map.resolve(placed_srv.gpu_va))
        .and_then(|(entry, base_offset)| {
            let res = tables.resources.get(&entry.resource_handle)?;
            (res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
                .then_some((entry.resource_handle, base_offset))
        });
    let descriptor = if let Some((resource_handle, base_offset)) = resolved_buffer {
        Some(CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset: base_offset.saturating_add(srv_offset),
            size: srv_size,
            is_uav: false,
            stride: srv_stride,
        })
    } else if srv_size > 0 {
        placed_srv
            .gpu_va
            .checked_add(srv_offset)
            .map(|gpu_va| CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va,
                size: srv_size,
                stride: srv_stride,
            })
    } else {
        None
    };
    if live_guest_mem {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 32 writable bytes of descriptor storage.
        if let Err(err) = unsafe { write_guest_descriptor(dest_cpu_handle, descriptor) } {
            return com_err(&err);
        }
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        set_tracked_view(&mut dev.cbv_srv_uav_views, dest_cpu_handle, descriptor);
    }
    com_ok(HRESULT_S_OK)
}

fn resolve_or_create_placed_srv_image(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    res_desc: D3D12ResourceDesc,
    gpu_va: u64,
) -> Result<u64, D3D12XError> {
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

pub fn handle_create_placed_srv_x(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let res_desc_ptr = args.first().copied().unwrap_or(0);
    let view_desc_ptr = args.get(1).copied().unwrap_or(0);
    let dest_cpu_handle = args.get(2).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    if res_desc_ptr == 0 || view_desc_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller passed non-null `res_desc_ptr` as `const D3D12_RESOURCE_DESC *`; `read_unaligned` is required at this FFI boundary to read the guest struct without alignment assumptions.
    let Ok(res_desc) = (unsafe { read_unaligned::<D3D12ResourceDesc>(res_desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed non-null `view_desc_ptr` as `const D3D12PlacementSrvDescRaw *`; `read_unaligned` is required at this FFI boundary to read the guest struct without alignment assumptions.
    let Ok(placed_srv) = (unsafe { read_unaligned::<D3D12PlacementSrvDescRaw>(view_desc_ptr) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if placed_srv.gpu_va == 0 {
        return commit_placed_srv_descriptor(
            tables,
            device_handle,
            dest_cpu_handle,
            None,
            live_guest_mem,
        );
    }
    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return handle_buffer_placed_srv(
            tables,
            device_handle,
            &res_desc,
            &placed_srv,
            dest_cpu_handle,
            live_guest_mem,
        );
    }
    let Some(view) = decode_image_srv_view(&placed_srv.srv) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let resource_handle = match resolve_or_create_placed_srv_image(
        services,
        tables,
        device_handle,
        res_desc,
        placed_srv.gpu_va,
    ) {
        Ok(handle) => handle,
        Err(err) => return com_err(&err),
    };
    let descriptor = Some(CbvSrvUavDescriptor::Image {
        resource_handle,
        is_uav: false,
        view: Some(view),
    });
    commit_placed_srv_descriptor(
        tables,
        device_handle,
        dest_cpu_handle,
        descriptor,
        live_guest_mem,
    )
}
