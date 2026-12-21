// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_u32, write_u32, write_unaligned};
use uvr_runtime_core::ComCallOutcome;

use crate::dxgi_abi::{
    DXGI_OUTPUT_IIDS, DxgiModeDesc, DxgiModeDescX, DxgiOutputState, build_output_desc,
    display_modes_for_device,
};
use crate::dxgi_com::{
    check_live_device_or_removed, handle_dxgi_object_slot, handle_get_adapter_parent, write_desc,
};
use crate::error::{
    D3D12XError, HRESULT_DXGI_ERROR_INVALID_CALL, HRESULT_DXGI_ERROR_MORE_DATA, HRESULT_E_FAIL,
    HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::object_com::{com_err, com_ok, log_trap_slot};
use crate::state::{DeviceState, ObjectMeta, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;

pub(super) fn get_or_create_dxgi_output(
    tables: &mut ObjectTables,
    device_handle: u64,
) -> Result<u64, D3D12XError> {
    let existing = tables
        .devices
        .get(&device_handle)
        .ok_or(D3D12XError::DeviceRemoved)?
        .dxgi_output_handle;
    if let Some(handle) = existing
        && let Some(state) = tables.dxgi_outputs.get_mut(&handle)
    {
        state.ref_count = state.ref_count.saturating_add(1);
        return Ok(handle);
    }
    let handle = tables.alloc_handle()?;
    let state = DxgiOutputState {
        meta: ObjectMeta::default(),
        device_handle,
        ref_count: 1,
    };
    insert_unique(&mut tables.dxgi_outputs, handle, state)?;
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        dev.dxgi_output_handle = Some(handle);
    }
    Ok(handle)
}

pub fn invoke_dxgi_output(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(device_handle) = tables.dxgi_outputs.get(&handle).map(|o| o.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if slot == 6 {
        return handle_get_adapter_parent(tables, device_handle, args);
    }
    if let Some(err_outcome) = check_live_device_or_removed(tables, device_handle, slot, args) {
        return err_outcome;
    }
    if let Some(output) = tables.dxgi_outputs.get_mut(&handle)
        && let Some(outcome) = handle_dxgi_object_slot(
            services,
            &mut output.meta,
            ComInterfaceId::DxgiOutput,
            handle,
            DXGI_OUTPUT_IIDS,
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
        7 => match build_output_desc(dev) {
            Ok(desc) => write_desc(args, desc),
            Err(err) => com_err(&err),
        },
        8 => handle_get_display_mode_list(dev, args, false),
        10 => com_ok(HRESULT_S_OK),
        19 | 21 => handle_get_display_mode_list(dev, args, true),
        _ => log_trap_slot(services, "IDXGIOutput", slot, args),
    }
}

fn handle_get_display_mode_list(dev: &DeviceState, args: &[u64], extended: bool) -> ComCallOutcome {
    let (Some(enum_format), Some(&num_modes_ptr), Some(&desc_ptr)) =
        (arg_u32_at(args, 0), args.get(2), args.get(3))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if num_modes_ptr == 0 {
        return com_ok(HRESULT_DXGI_ERROR_INVALID_CALL);
    }
    let modes = display_modes_for_device(dev, enum_format);
    let Ok(total_modes) = u32::try_from(modes.len()) else {
        return com_ok(HRESULT_E_FAIL);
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
    let Ok(write_count) = usize::try_from(caller_cap.min(total_modes)) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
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
    let Ok(written) = u32::try_from(write_count) else {
        return com_ok(HRESULT_E_FAIL);
    };
    // SAFETY: `num_modes_ptr` was validated above as a readable/writable `UINT *`.
    if unsafe { write_u32(num_modes_ptr, written) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    if caller_cap < total_modes {
        return com_ok(HRESULT_DXGI_ERROR_MORE_DATA);
    }
    com_ok(HRESULT_S_OK)
}
