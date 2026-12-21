// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_u32, read_unaligned, write_u32, write_u64, write_unaligned};
use uvr_runtime_core::ComCallOutcome;

use crate::dxgi_abi::{
    DXGI_ADAPTER_IIDS, DXGI_DEVICE_IIDS, DXGI_DEVICE_QI_IIDS, DXGI_OUTPUT_IIDS, DxgiAdapterState,
    DxgiDeviceState, DxgiModeDesc, DxgiModeDescX, DxgiOutputState, build_adapter_desc,
    build_adapter_desc1, build_output_desc, display_modes_for_device,
};
use crate::error::{
    D3D12XError, HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_DXGI_ERROR_MORE_DATA,
    HRESULT_DXGI_ERROR_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER,
    HRESULT_S_OK,
};
use crate::guids::Guid;
use crate::object_com::{
    com_created, com_err, com_ok, handle_get_private_data, handle_query_interface,
    handle_set_private_data, log_trap_slot,
};
use crate::state::{ObjectMeta, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;

const DEFAULT_MAX_FRAME_LATENCY: u32 = 3;
const MIN_GPU_THREAD_PRIORITY: i32 = -7;
const MAX_GPU_THREAD_PRIORITY: i32 = 7;

pub fn try_query_dxgi_device(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> Option<ComCallOutcome> {
    let &riid_ptr = args.first()?;
    let &ppv_ptr = args.get(1)?;
    if ppv_ptr == 0 {
        return None;
    }
    // SAFETY: Caller passed `riid_ptr` as `REFIID` for `IUnknown::QueryInterface`.
    let riid = unsafe { read_unaligned::<Guid>(riid_ptr) }.ok()?;
    if !DXGI_DEVICE_QI_IIDS.contains(&riid) {
        return None;
    }
    if !tables.devices.contains_key(&device_handle) {
        return Some(com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        }));
    }
    let dxgi_handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return Some(com_err(&err)),
    };
    let state = DxgiDeviceState {
        meta: ObjectMeta::default(),
        device_handle,
        max_frame_latency: DEFAULT_MAX_FRAME_LATENCY,
        gpu_thread_priority: 0,
    };
    if let Err(err) = insert_unique(&mut tables.dxgi_devices, dxgi_handle, state) {
        return Some(com_err(&err));
    }
    Some(com_created(ComInterfaceId::DxgiDevice, dxgi_handle, 1))
}

fn handle_dxgi_object_slot(
    services: &D3D12XServices,
    meta: &mut ObjectMeta,
    iface: ComInterfaceId,
    handle: u64,
    supported_iids: &[Guid],
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    match slot {
        0 => Some(handle_query_interface(
            services,
            iface,
            handle,
            args,
            supported_iids,
        )),
        3 => Some(handle_set_private_data(meta, args)),
        4 => Some(com_ok(HRESULT_S_OK)),
        5 => Some(handle_get_private_data(meta, args)),
        _ => None,
    }
}

fn create_dxgi_adapter(
    tables: &mut ObjectTables,
    device_handle: u64,
    out_arg_idx: usize,
    args: &[u64],
) -> ComCallOutcome {
    let Some(&out_ptr) = args.get(out_arg_idx) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if out_ptr == 0 {
        return com_ok(HRESULT_E_POINTER);
    }
    let Ok(out_arg) = u16::try_from(out_arg_idx) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed a non-null writable COM out-pointer for `IDXGIAdapter *`.
    if unsafe { write_u64(out_ptr, 0) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    let adapter_handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = DxgiAdapterState {
        meta: ObjectMeta::default(),
        device_handle,
    };
    if let Err(err) = insert_unique(&mut tables.dxgi_adapters, adapter_handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::DxgiAdapter, adapter_handle, out_arg)
}

fn handle_get_adapter_parent(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(&riid_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(&ppv_ptr) = args.get(1) else {
        return com_ok(HRESULT_E_POINTER);
    };
    if ppv_ptr == 0 {
        return com_ok(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passed `riid_ptr` as `REFIID` for `IDXGIObject::GetParent`.
    let Ok(riid) = (unsafe { read_unaligned::<Guid>(riid_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if DXGI_ADAPTER_IIDS.contains(&riid) {
        create_dxgi_adapter(tables, device_handle, 1, args)
    } else {
        // SAFETY: `ppv_ptr` is non-null and writable per `IDXGIObject::GetParent`.
        if unsafe { write_u64(ppv_ptr, 0) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
        com_ok(HRESULT_E_NOINTERFACE)
    }
}

pub fn invoke_dxgi_device(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(dxgi_dev) = tables.dxgi_devices.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_dxgi_object_slot(
        services,
        &mut dxgi_dev.meta,
        ComInterfaceId::DxgiDevice,
        handle,
        DXGI_DEVICE_IIDS,
        slot,
        args,
    ) {
        return outcome;
    }
    let device_handle = dxgi_dev.device_handle;
    match slot {
        6 => handle_get_adapter_parent(tables, device_handle, args),
        7 => create_dxgi_adapter(tables, device_handle, 0, args),
        10 => {
            let Some(raw) = arg_u32_at(args, 0) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            let priority = raw.cast_signed();
            if !(MIN_GPU_THREAD_PRIORITY..=MAX_GPU_THREAD_PRIORITY).contains(&priority) {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            dxgi_dev.gpu_thread_priority = priority;
            com_ok(HRESULT_S_OK)
        }
        11 => {
            let Some(&out_ptr) = args.first() else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if out_ptr == 0 {
                return com_ok(HRESULT_E_POINTER);
            }
            // SAFETY: Caller passed a non-null writable `INT *` for `GetGPUThreadPriority`.
            if unsafe { write_u32(out_ptr, dxgi_dev.gpu_thread_priority.cast_unsigned()) }.is_err()
            {
                return com_ok(HRESULT_E_POINTER);
            }
            com_ok(HRESULT_S_OK)
        }
        12 => {
            let Some(latency) = arg_u32_at(args, 0) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if latency > 16 {
                return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
            }
            dxgi_dev.max_frame_latency = if latency == 0 {
                DEFAULT_MAX_FRAME_LATENCY
            } else {
                latency
            };
            com_ok(HRESULT_S_OK)
        }
        13 => {
            let Some(&out_ptr) = args.first() else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if out_ptr == 0 {
                return com_ok(HRESULT_E_POINTER);
            }
            // SAFETY: Caller passed a non-null writable `UINT *` for `GetMaximumFrameLatency`.
            if unsafe { write_u32(out_ptr, dxgi_dev.max_frame_latency) }.is_err() {
                return com_ok(HRESULT_E_POINTER);
            }
            com_ok(HRESULT_S_OK)
        }
        _ => log_trap_slot(services, "IDXGIDevice", slot, args),
    }
}

pub fn invoke_dxgi_adapter(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(adapter) = tables.dxgi_adapters.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_dxgi_object_slot(
        services,
        &mut adapter.meta,
        ComInterfaceId::DxgiAdapter,
        handle,
        DXGI_ADAPTER_IIDS,
        slot,
        args,
    ) {
        return outcome;
    }
    let device_handle = adapter.device_handle;
    match slot {
        7 => {
            let Some(output_idx) = arg_u32_at(args, 0) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            let Some(&out_ptr) = args.get(1) else {
                return com_ok(HRESULT_E_POINTER);
            };
            if out_ptr == 0 {
                return com_ok(HRESULT_E_POINTER);
            }
            // SAFETY: Caller passed a non-null writable `IDXGIOutput **` out-pointer.
            if unsafe { write_u64(out_ptr, 0) }.is_err() {
                return com_ok(HRESULT_E_POINTER);
            }
            if output_idx != 0 {
                return com_ok(HRESULT_DXGI_ERROR_NOT_FOUND);
            }
            let output_handle = match tables.alloc_handle() {
                Ok(h) => h,
                Err(err) => return com_err(&err),
            };
            let state = DxgiOutputState {
                meta: ObjectMeta::default(),
                device_handle,
            };
            if let Err(err) = insert_unique(&mut tables.dxgi_outputs, output_handle, state) {
                return com_err(&err);
            }
            com_created(ComInterfaceId::DxgiOutput, output_handle, 1)
        }
        8 => write_desc(args, build_adapter_desc(tables.devices.get(&device_handle))),
        10 => write_desc(
            args,
            build_adapter_desc1(tables.devices.get(&device_handle)),
        ),
        _ => log_trap_slot(services, "IDXGIAdapter", slot, args),
    }
}

pub fn invoke_dxgi_output(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(output) = tables.dxgi_outputs.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_dxgi_object_slot(
        services,
        &mut output.meta,
        ComInterfaceId::DxgiOutput,
        handle,
        DXGI_OUTPUT_IIDS,
        slot,
        args,
    ) {
        return outcome;
    }
    let device_handle = output.device_handle;
    match slot {
        6 => handle_get_adapter_parent(tables, device_handle, args),
        7 => write_desc(args, build_output_desc(tables.devices.get(&device_handle))),
        8 => handle_get_display_mode_list(tables.devices.get(&device_handle), args, false),
        10 => com_ok(HRESULT_S_OK),
        19 | 21 => handle_get_display_mode_list(tables.devices.get(&device_handle), args, true),
        _ => log_trap_slot(services, "IDXGIOutput", slot, args),
    }
}

fn write_desc<T: Copy>(args: &[u64], desc: T) -> ComCallOutcome {
    let Some(&out_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if out_ptr == 0 {
        return com_ok(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passed a non-null writable descriptor struct pointer for `GetDesc`/`GetDesc1`.
    if unsafe { write_unaligned(out_ptr, desc) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_S_OK)
}

fn handle_get_display_mode_list(
    dev: Option<&crate::state::DeviceState>,
    args: &[u64],
    extended: bool,
) -> ComCallOutcome {
    let Some(enum_format) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
    };
    let Some(&num_modes_ptr) = args.get(2) else {
        return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
    };
    if num_modes_ptr == 0 {
        return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
    }
    let desc_ptr = args.get(3).copied().unwrap_or(0);
    let modes = display_modes_for_device(dev, enum_format);
    let Ok(total_modes) = u32::try_from(modes.len()) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if desc_ptr == 0 {
        // SAFETY: Caller passed a non-null writable `UINT *` for `pNumModes`.
        if unsafe { write_u32(num_modes_ptr, total_modes) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed a non-null readable/writable `UINT *` for `pNumModes`.
    let Ok(caller_cap) = (unsafe { read_u32(num_modes_ptr) }) else {
        return com_ok(HRESULT_E_POINTER);
    };
    let write_count = usize::try_from(caller_cap.min(total_modes)).unwrap_or(0);
    let stride = if extended {
        size_of::<DxgiModeDescX>()
    } else {
        size_of::<DxgiModeDesc>()
    };
    for (idx, mode) in modes.iter().take(write_count).enumerate() {
        let Some(offset) = idx.checked_mul(stride).and_then(|v| u64::try_from(v).ok()) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        let Some(entry_ptr) = desc_ptr.checked_add(offset) else {
            return com_ok(HRESULT_E_POINTER);
        };
        let write_res = if extended {
            // SAFETY: Caller allocated at least `caller_cap` `DxgiModeDescX` entries at `desc_ptr`.
            unsafe { write_unaligned(entry_ptr, *mode) }
        } else {
            // SAFETY: Caller allocated at least `caller_cap` `DxgiModeDesc` entries at `desc_ptr`.
            unsafe { write_unaligned(entry_ptr, mode.to_base_desc()) }
        };
        if write_res.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
    }
    let written = u32::try_from(write_count).unwrap_or(0);
    // SAFETY: `num_modes_ptr` was validated above as a readable/writable `UINT *`.
    if unsafe { write_u32(num_modes_ptr, written) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    if caller_cap < total_modes {
        return com_ok(HRESULT_DXGI_ERROR_MORE_DATA);
    }
    com_ok(HRESULT_S_OK)
}
