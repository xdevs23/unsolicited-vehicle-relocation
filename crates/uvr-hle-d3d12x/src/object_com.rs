// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    arg_u32_at, read_slice, read_u32, read_unaligned, read_utf16_nul, write_slice, write_u32,
    write_u64, write_unaligned,
};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, CreatedComObject, MissingApiEvent, MissingApiKind,
};

use crate::error::{
    D3D12XError, HRESULT_DXGI_ERROR_MORE_DATA, HRESULT_DXGI_ERROR_NOT_FOUND, HRESULT_E_INVALIDARG,
    HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::guids::{DEVICE_IIDS, Guid};
use crate::state::ObjectMeta;
use crate::state_services::D3D12XServices;

#[must_use]
pub const fn com_ok(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

#[must_use]
pub const fn com_created(iface: ComInterfaceId, handle: u64, out_arg_index: u16) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: Some(CreatedComObject {
            iface_id: iface.as_u32(),
            handle,
            out_arg_index,
            flags: 0,
        }),
    }
}

#[must_use]
pub fn com_err(err: &D3D12XError) -> ComCallOutcome {
    if !matches!(err, D3D12XError::NoInterface | D3D12XError::NotImplemented) {
        eprintln!("uvr-hle-d3d12x: COM error: {err}");
    }
    ComCallOutcome {
        status: err.to_api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

/// # Safety
///
/// When `ret_ptr != 0`, it must point to at least `size_of::<T>()` writable bytes provided by the MSVC x64 `sret` ABI.
#[must_use]
pub unsafe fn write_sret<T: Copy>(ret_ptr: u64, value: T) -> ComCallOutcome {
    if ret_ptr != 0 {
        // SAFETY: Caller guarantees `ret_ptr` is a writable MSVC x64 `sret` destination for `T`.
        if unsafe { write_unaligned(ret_ptr, value) }.is_err() {
            eprintln!("uvr-hle-d3d12x: sret write failed at 0x{ret_ptr:x}");
        }
    }
    com_ok(ret_ptr)
}

#[must_use]
pub const fn com_not_impl() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}

pub fn handle_query_interface(
    services: &D3D12XServices,
    iface: ComInterfaceId,
    handle: u64,
    args: &[u64],
    supported: &[Guid],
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
    // SAFETY: Caller passed `riid_ptr` as `REFIID` for `IUnknown::QueryInterface`.
    let Ok(riid) = (unsafe { read_unaligned::<Guid>(riid_ptr) }) else {
        // SAFETY: `ppv_ptr` is non-null and writable per COM `QueryInterface` contract.
        if unsafe { write_u64(ppv_ptr, 0) }.is_err() {
            return com_ok(HRESULT_E_POINTER);
        }
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if supported.contains(&riid) {
        return com_created(iface, handle, 1);
    }
    if services.metrics_enabled() {
        let iid_str = riid.to_string();
        let sym = format!("{iface:?}");
        services.record_missing_api(MissingApiEvent {
            module: "uvr-hle-d3d12x",
            kind: MissingApiKind::QueryInterface,
            api_id: None,
            iid: Some(&iid_str),
            symbol: Some(&sym),
        });
    }
    // SAFETY: `ppv_ptr` is non-null and writable per COM `QueryInterface` contract.
    if unsafe { write_u64(ppv_ptr, 0) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_E_NOINTERFACE)
}

pub struct ObjectSlotTarget<'a> {
    pub iface: ComInterfaceId,
    pub handle: u64,
    pub supported_iids: &'a [Guid],
    pub parent_device_handle: Option<u64>,
}

pub fn handle_object_slot(
    services: &D3D12XServices,
    meta: &mut ObjectMeta,
    target: &ObjectSlotTarget<'_>,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    match slot {
        0 => Some(handle_query_interface(
            services,
            target.iface,
            target.handle,
            args,
            target.supported_iids,
        )),
        3 => Some(handle_get_private_data(meta, args)),
        4 => Some(handle_set_private_data(meta, args)),
        5 => Some(com_ok(HRESULT_S_OK)),
        6 => Some(handle_set_name(meta, args)),
        7 => target
            .parent_device_handle
            .map(|dev_handle| handle_get_device(services, dev_handle, args)),
        _ => None,
    }
}

pub(crate) fn handle_get_private_data(meta: &ObjectMeta, args: &[u64]) -> ComCallOutcome {
    let Some(&guid_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(&size_ptr) = args.get(1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let data_ptr = args.get(2).copied().unwrap_or(0);
    // SAFETY: Caller passed `guid_ptr` as `REFGUID` and `size_ptr` as `UINT *`.
    let Ok(guid) = (unsafe { read_unaligned::<Guid>(guid_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `size_ptr` as `UINT *` for `GetPrivateData`.
    let Ok(caller_size) = (unsafe { read_u32(size_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(stored) = meta.private_data.get(&guid) else {
        return com_ok(HRESULT_DXGI_ERROR_NOT_FOUND);
    };
    let Ok(needed) = u32::try_from(stored.len()) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: `size_ptr` was validated above as a readable/writable `UINT *`.
    if unsafe { write_u32(size_ptr, needed) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    if data_ptr == 0 {
        return com_ok(HRESULT_S_OK);
    }
    if caller_size < needed {
        return com_ok(HRESULT_DXGI_ERROR_MORE_DATA);
    }
    // SAFETY: `data_ptr` is non-null and the caller provided at least `needed` writable bytes.
    if unsafe { write_slice(data_ptr, stored) }.is_err() {
        return com_ok(HRESULT_E_POINTER);
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn handle_set_private_data(meta: &mut ObjectMeta, args: &[u64]) -> ComCallOutcome {
    let Some(&guid_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(data_size) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let data_ptr = args.get(2).copied().unwrap_or(0);
    // SAFETY: Caller passed `guid_ptr` as `REFGUID` for `SetPrivateData`.
    let Ok(guid) = (unsafe { read_unaligned::<Guid>(guid_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if data_size == 0 || data_ptr == 0 {
        drop(meta.private_data.remove(&guid));
        return com_ok(HRESULT_S_OK);
    }
    let Ok(len) = usize::try_from(data_size) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller guarantees `data_ptr` points to `len` readable bytes for `SetPrivateData`.
    let bytes = match unsafe { read_slice(data_ptr, len) } {
        Ok(b) => b,
        Err(err) => return com_err(&D3D12XError::from(err)),
    };
    drop(meta.private_data.insert(guid, bytes));
    com_ok(HRESULT_S_OK)
}

fn handle_set_name(meta: &mut ObjectMeta, args: &[u64]) -> ComCallOutcome {
    let name_ptr = args.first().copied().unwrap_or(0);
    if name_ptr == 0 {
        meta.name.clear();
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed `name_ptr` as a NUL-terminated UTF-16 string (`LPCWSTR`).
    if let Ok(name) = unsafe { read_utf16_nul(name_ptr) } {
        meta.name = name;
    }
    com_ok(HRESULT_S_OK)
}

fn handle_get_device(
    services: &D3D12XServices,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    handle_query_interface(
        services,
        ComInterfaceId::D3D12Device,
        device_handle,
        args,
        DEVICE_IIDS,
    )
}

pub fn log_trap_slot(
    services: &D3D12XServices,
    iface_name: &'static str,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if services.should_log_trap_slot(iface_name, slot) {
        eprintln!(
            "uvr-hle-d3d12x: trap {iface_name}::slot_{slot} argc={} args={args:#x?}",
            args.len()
        );
    }
    if services.metrics_enabled() {
        let sym = format!("{iface_name}::slot_{slot}");
        services.record_missing_api(MissingApiEvent {
            module: "uvr-hle-d3d12x",
            kind: MissingApiKind::TrapSlot,
            api_id: None,
            iid: None,
            symbol: Some(&sym),
        });
    }
    com_ok(HRESULT_E_NOTIMPL)
}
