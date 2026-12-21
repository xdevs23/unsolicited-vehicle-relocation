// SPDX-License-Identifier: MIT

#[path = "dxgi_output_com.rs"]
mod output;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_unaligned, write_u32, write_u64, write_unaligned};
use uvr_runtime_core::{ComCallOutcome, MissingApiEvent, MissingApiKind};

pub use self::output::invoke_dxgi_output;
use crate::dxgi_abi::{
    DEFAULT_MAX_FRAME_LATENCY, DXGI_ADAPTER_IIDS, DXGI_DEVICE_IIDS, DXGI_DEVICE_QI_IIDS,
    DxgiAdapterState, DxgiDeviceState, build_adapter_desc, build_adapter_desc1,
};
use crate::error::{
    D3D12XError, HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_DXGI_ERROR_NOT_FOUND,
    HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::guids::{DEVICE_IIDS, Guid};
use crate::object_com::{
    com_created, com_err, com_ok, handle_get_private_data, handle_query_interface,
    handle_set_private_data, log_trap_slot,
};
use crate::state::{DeviceState, ObjectMeta, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;

const MIN_GPU_THREAD_PRIORITY: i32 = -7;
const MAX_GPU_THREAD_PRIORITY: i32 = 7;

macro_rules! get_or_create_dxgi_handle {
    ($tables:expr, $device_handle:expr, $cache_field:ident, $map_field:ident, $init:expr) => {{
        let existing = $tables
            .devices
            .get(&$device_handle)
            .ok_or(D3D12XError::DeviceRemoved)?
            .$cache_field;
        if let Some(handle) = existing
            && let Some(state) = $tables.$map_field.get_mut(&handle)
        {
            state.ref_count = state.ref_count.saturating_add(1);
            Ok(handle)
        } else {
            let handle = $tables.alloc_handle()?;
            insert_unique(&mut $tables.$map_field, handle, $init)?;
            if let Some(dev) = $tables.devices.get_mut(&$device_handle) {
                dev.$cache_field = Some(handle);
            }
            Ok(handle)
        }
    }};
}

fn get_or_create_dxgi_device(
    tables: &mut ObjectTables,
    device_handle: u64,
) -> Result<u64, D3D12XError> {
    get_or_create_dxgi_handle!(
        tables,
        device_handle,
        dxgi_device_handle,
        dxgi_devices,
        DxgiDeviceState {
            device_handle,
            ref_count: 1,
        }
    )
}

fn get_or_create_dxgi_adapter(
    tables: &mut ObjectTables,
    device_handle: u64,
) -> Result<u64, D3D12XError> {
    get_or_create_dxgi_handle!(
        tables,
        device_handle,
        dxgi_adapter_handle,
        dxgi_adapters,
        DxgiAdapterState {
            meta: ObjectMeta::default(),
            device_handle,
            ref_count: 1,
        }
    )
}

fn read_iid_zeroing_out(args: &[u64]) -> Result<Guid, ComCallOutcome> {
    let Some(&riid_ptr) = args.first() else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let Some(&ppv_ptr) = args.get(1) else {
        return Err(com_ok(HRESULT_E_POINTER));
    };
    if ppv_ptr == 0 {
        return Err(com_ok(HRESULT_E_POINTER));
    }
    // SAFETY: Caller passed a non-null writable COM out-pointer for `QueryInterface` or `GetParent`.
    if unsafe { write_u64(ppv_ptr, 0) }.is_err() {
        return Err(com_ok(HRESULT_E_POINTER));
    }
    // SAFETY: Caller passed `riid_ptr` as `REFIID` for `QueryInterface` or `GetParent`.
    let Ok(riid) = (unsafe { read_unaligned::<Guid>(riid_ptr) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(riid)
}

fn write_u32_out(args: &[u64], value: u32) -> ComCallOutcome {
    let Some(&out_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if out_ptr == 0 {
        return com_ok(HRESULT_E_POINTER);
    }
    // SAFETY: Caller passed a non-null writable `UINT *` / `INT *` out-pointer.
    if unsafe { write_u32(out_ptr, value) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_S_OK)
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
    match get_or_create_dxgi_device(tables, device_handle) {
        Ok(dxgi_handle) => Some(com_created(ComInterfaceId::DxgiDevice, dxgi_handle, 1)),
        Err(err) => Some(com_err(&err)),
    }
}

fn handle_dxgi_device_qi(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let riid = match read_iid_zeroing_out(args) {
        Ok(riid) => riid,
        Err(outcome) => return outcome,
    };
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return com_err(&D3D12XError::DeviceRemoved);
    };
    if DEVICE_IIDS.contains(&riid) {
        dev.ref_count = dev.ref_count.saturating_add(1);
        return com_created(ComInterfaceId::D3D12Device, device_handle, 1);
    }
    if DXGI_DEVICE_IIDS.contains(&riid) {
        return com_created(ComInterfaceId::DxgiDevice, handle, 1);
    }
    if services.metrics_enabled() {
        let iid_str = riid.to_string();
        services.record_missing_api(MissingApiEvent {
            module: "uvr-hle-d3d12x",
            kind: MissingApiKind::QueryInterface,
            api_id: None,
            iid: Some(&iid_str),
            symbol: Some("DxgiDevice"),
        });
    }
    com_ok(HRESULT_E_NOINTERFACE)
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

fn write_adapter_out(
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
    match get_or_create_dxgi_adapter(tables, device_handle) {
        Ok(adapter_handle) => com_created(ComInterfaceId::DxgiAdapter, adapter_handle, out_arg),
        Err(err) => com_err(&err),
    }
}

fn handle_get_adapter_parent(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let riid = match read_iid_zeroing_out(args) {
        Ok(riid) => riid,
        Err(outcome) => return outcome,
    };
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::DeviceRemoved);
    }
    if DXGI_ADAPTER_IIDS.contains(&riid) {
        write_adapter_out(tables, device_handle, 1, args)
    } else {
        com_ok(HRESULT_E_NOINTERFACE)
    }
}

fn handle_adapter_get_parent(
    tables: &ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    if let Err(outcome) = read_iid_zeroing_out(args) {
        return outcome;
    }
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::DeviceRemoved);
    }
    com_ok(HRESULT_E_NOINTERFACE)
}

fn check_live_device_or_removed(
    tables: &ObjectTables,
    device_handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    if tables.devices.contains_key(&device_handle) {
        return None;
    }
    if slot == 0
        && let Err(outcome) = read_iid_zeroing_out(args)
    {
        return Some(outcome);
    }
    Some(com_err(&D3D12XError::DeviceRemoved))
}

pub fn invoke_dxgi_device(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(device_handle) = tables.dxgi_devices.get(&handle).map(|d| d.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    match slot {
        0 => handle_dxgi_device_qi(services, tables, handle, device_handle, args),
        6 => handle_get_adapter_parent(tables, device_handle, args),
        7 => write_adapter_out(tables, device_handle, 0, args),
        3 | 4 | 5 | 10..=13 => {
            let Some(dev) = tables.devices.get_mut(&device_handle) else {
                return com_err(&D3D12XError::DeviceRemoved);
            };
            invoke_dxgi_device_state_slot(dev, slot, args)
        }
        _ => {
            if !tables.devices.contains_key(&device_handle) {
                return com_err(&D3D12XError::DeviceRemoved);
            }
            log_trap_slot(services, "IDXGIDevice", slot, args)
        }
    }
}

fn invoke_dxgi_device_state_slot(dev: &mut DeviceState, slot: u16, args: &[u64]) -> ComCallOutcome {
    match slot {
        3 => handle_set_private_data(&mut dev.meta, args),
        4 => com_ok(HRESULT_S_OK),
        5 => handle_get_private_data(&dev.meta, args),
        10 => {
            let Some(raw) = arg_u32_at(args, 0) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            let priority = raw.cast_signed();
            if !(MIN_GPU_THREAD_PRIORITY..=MAX_GPU_THREAD_PRIORITY).contains(&priority) {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            dev.dxgi_gpu_thread_priority = priority;
            com_ok(HRESULT_S_OK)
        }
        11 => write_u32_out(args, dev.dxgi_gpu_thread_priority.cast_unsigned()),
        12 => {
            let Some(latency) = arg_u32_at(args, 0) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if latency > 16 {
                return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
            }
            dev.dxgi_max_frame_latency = if latency == 0 {
                DEFAULT_MAX_FRAME_LATENCY
            } else {
                latency
            };
            com_ok(HRESULT_S_OK)
        }
        13 => write_u32_out(args, dev.dxgi_max_frame_latency),
        _ => com_ok(HRESULT_E_INVALIDARG),
    }
}

pub fn invoke_dxgi_adapter(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(device_handle) = tables.dxgi_adapters.get(&handle).map(|a| a.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if slot == 6 {
        return handle_adapter_get_parent(tables, device_handle, args);
    }
    if slot == 7 {
        return handle_enum_outputs(tables, device_handle, args);
    }
    if let Some(err_outcome) = check_live_device_or_removed(tables, device_handle, slot, args) {
        return err_outcome;
    }
    if let Some(adapter) = tables.dxgi_adapters.get_mut(&handle)
        && let Some(outcome) = handle_dxgi_object_slot(
            services,
            &mut adapter.meta,
            ComInterfaceId::DxgiAdapter,
            handle,
            DXGI_ADAPTER_IIDS,
            slot,
            args,
        )
    {
        return outcome;
    }
    let Some(dev) = tables.devices.get(&device_handle) else {
        return com_err(&D3D12XError::DeviceRemoved);
    };
    match slot {
        8 => write_desc(args, build_adapter_desc(dev)),
        10 => write_desc(args, build_adapter_desc1(dev)),
        _ => log_trap_slot(services, "IDXGIAdapter", slot, args),
    }
}

fn handle_enum_outputs(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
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
    if !tables.devices.contains_key(&device_handle) {
        return com_err(&D3D12XError::DeviceRemoved);
    }
    if output_idx != 0 {
        return com_ok(HRESULT_DXGI_ERROR_NOT_FOUND);
    }
    match output::get_or_create_dxgi_output(tables, device_handle) {
        Ok(output_handle) => com_created(ComInterfaceId::DxgiOutput, output_handle, 1),
        Err(err) => com_err(&err),
    }
}
