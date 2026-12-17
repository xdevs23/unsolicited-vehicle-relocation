// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_utf16_nul, validate_ptr_alignment};
use uvr_runtime_core::{ApiStatus, CallOutcome, ComCallOutcome, CreatedComObject};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::DataFlow;
use crate::wasapi_constants::{
    DEVICE_STATE_ACTIVE, HRESULT_CLASS_E_CLASSNOTAVAILABLE, HRESULT_CLASS_E_NOAGGREGATION,
    HRESULT_E_NOTFOUND, WASAPI_DEVICE_ID,
};
use crate::wasapi_guids::{
    CLSID_MMDEVICEENUMERATOR, IID_ICLASSFACTORY, IID_IMMDEVICECOLLECTION, IID_IMMDEVICEENUMERATOR,
    IID_IUNKNOWN,
};
use crate::wasapi_io::{
    call_error, call_hresult, com_created, com_error, com_hresult, com_not_impl,
    query_simple_interface, read_guid, write_u32_outcome, write_zero_u64,
};

impl WasapiModule {
    pub(crate) fn dll_get_class_object(&self, args: &[u64]) -> CallOutcome {
        let (Some(&clsid_ptr), Some(&riid_ptr), Some(&ppv_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return call_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
            return call_error(&AudioError::from(err));
        }
        // SAFETY: Unavoidable across the C/COM export boundary; guest caller supplies `REFCLSID` and `REFIID` pointers readable for this call.
        let (clsid, riid) = match unsafe { (read_guid(clsid_ptr), read_guid(riid_ptr)) } {
            (Ok(clsid), Ok(riid)) => (clsid, riid),
            (Err(err), _) | (_, Err(err)) => {
                // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
                unsafe { write_zero_u64(ppv_ptr) };
                return call_error(&err);
            }
        };
        if clsid != CLSID_MMDEVICEENUMERATOR {
            // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
            unsafe { write_zero_u64(ppv_ptr) };
            return call_hresult(HRESULT_CLASS_E_CLASSNOTAVAILABLE);
        }
        if riid != IID_IUNKNOWN && riid != IID_ICLASSFACTORY {
            // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
            unsafe { write_zero_u64(ppv_ptr) };
            return call_hresult(HRESULT_E_NOINTERFACE);
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let handle = self.inner.alloc_handle(ComInterfaceId::WasapiClassFactory);
        if !tables.class_factories.insert(handle) {
            return call_error(&AudioError::Overflow);
        }
        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::WasapiClassFactory.as_u32(),
                handle,
                out_arg_index: 2,
                flags: 0,
            }),
        }
    }

    pub(crate) fn invoke_class_factory(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.class_factories.contains(&handle),
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::WasapiClassFactory,
                        handle,
                        &[IID_ICLASSFACTORY],
                        args,
                    )
                }
            }
            3 => self.class_factory_create_instance(handle, args),
            4 => com_hresult(HRESULT_S_OK),
            _ => com_not_impl(),
        }
    }

    fn class_factory_create_instance(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&outer_ptr), Some(&riid_ptr), Some(&ppv_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
            return com_error(&AudioError::from(err));
        }
        if outer_ptr != 0 {
            // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
            unsafe { write_zero_u64(ppv_ptr) };
            return com_hresult(HRESULT_CLASS_E_NOAGGREGATION);
        }
        // SAFETY: COM `CreateInstance` caller supplies readable 16-byte `REFIID` pointer.
        let riid = match unsafe { read_guid(riid_ptr) } {
            Ok(guid) => guid,
            Err(err) => {
                // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
                unsafe { write_zero_u64(ppv_ptr) };
                return com_error(&err);
            }
        };
        if riid != IID_IUNKNOWN && riid != IID_IMMDEVICEENUMERATOR {
            // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
            unsafe { write_zero_u64(ppv_ptr) };
            return com_hresult(HRESULT_E_NOINTERFACE);
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        if !tables.class_factories.contains(&handle) {
            // SAFETY: `ppv_ptr` was validated non-null and 8-byte aligned above; caller owns `*ppv`.
            unsafe { write_zero_u64(ppv_ptr) };
            return com_error(&AudioError::InvalidHandle);
        }
        let enum_handle = self.inner.alloc_handle(ComInterfaceId::MMDeviceEnumerator);
        if !tables.enumerators.insert(enum_handle) {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::MMDeviceEnumerator, enum_handle, 2)
    }

    pub(crate) fn invoke_enumerator(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.enumerators.contains(&handle),
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::MMDeviceEnumerator,
                        handle,
                        &[IID_IMMDEVICEENUMERATOR],
                        args,
                    )
                }
            }
            3 => self.enum_audio_endpoints(handle, args),
            4 => self.get_default_audio_endpoint(handle, args),
            5 => self.get_device_by_id(handle, args),
            6 | 7 => match args.first() {
                Some(&ptr) if ptr != 0 => com_hresult(HRESULT_S_OK),
                Some(_) => com_hresult(HRESULT_E_POINTER),
                None => com_hresult(HRESULT_E_INVALIDARG),
            },
            _ => com_not_impl(),
        }
    }

    fn enum_audio_endpoints(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(raw_flow), Some(state_mask), Some(&out_ptr)) =
            (arg_u32_at(args, 0), arg_u32_at(args, 1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let Some(data_flow) = DataFlow::from_raw(raw_flow) else {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let count = u32::from(
            matches!(data_flow, DataFlow::Render | DataFlow::All)
                && (state_mask & DEVICE_STATE_ACTIVE) != 0,
        );
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        if !tables.enumerators.contains(&handle) {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_error(&AudioError::InvalidHandle);
        }
        let col_handle = self.inner.alloc_handle(ComInterfaceId::MMDeviceCollection);
        if tables.collections.insert(col_handle, count).is_some() {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::MMDeviceCollection, col_handle, 2)
    }

    fn get_default_audio_endpoint(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(raw_flow), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(2)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        match DataFlow::from_raw(raw_flow) {
            Some(DataFlow::Render) => {}
            Some(DataFlow::Capture) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(HRESULT_E_NOTFOUND);
            }
            Some(DataFlow::All) | None => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(HRESULT_E_INVALIDARG);
            }
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        if !tables.enumerators.contains(&handle) {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_error(&AudioError::InvalidHandle);
        }
        let dev_handle = self.inner.alloc_handle(ComInterfaceId::MMDevice);
        if !tables.devices.insert(dev_handle) {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::MMDevice, dev_handle, 2)
    }

    fn get_device_by_id(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&id_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        if id_ptr == 0 {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_hresult(HRESULT_E_POINTER);
        }
        // SAFETY: Unavoidable across the COM FFI boundary because `LPCWSTR pwstrId` arrives as a raw integer address; caller guarantees a valid NUL-terminated UTF-16LE string when non-null.
        let requested_id = match unsafe { read_utf16_nul(id_ptr) } {
            Ok(id) => id,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&AudioError::from(err));
            }
        };
        if !requested_id.eq_ignore_ascii_case(WASAPI_DEVICE_ID) {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_hresult(HRESULT_E_NOTFOUND);
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        if !tables.enumerators.contains(&handle) {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_error(&AudioError::InvalidHandle);
        }
        let dev_handle = self.inner.alloc_handle(ComInterfaceId::MMDevice);
        if !tables.devices.insert(dev_handle) {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::MMDevice, dev_handle, 1)
    }

    pub(crate) fn invoke_collection(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.collections.contains_key(&handle),
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::MMDeviceCollection,
                        handle,
                        &[IID_IMMDEVICECOLLECTION],
                        args,
                    )
                }
            }
            3 => {
                let Some(&out_ptr) = args.first() else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                let count = match self.inner.lock_tables() {
                    Ok(t) => match t.collections.get(&handle).copied() {
                        Some(c) => c,
                        None => return com_error(&AudioError::InvalidHandle),
                    },
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `GetCount` caller supplies writable `UINT*` output pointer.
                unsafe { write_u32_outcome(out_ptr, count) }
            }
            4 => {
                let (Some(idx), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
                    return com_error(&AudioError::from(err));
                }
                let mut tables = match self.inner.lock_tables() {
                    Ok(guard) => guard,
                    Err(err) => return com_error(&err),
                };
                let Some(&count) = tables.collections.get(&handle) else {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_error(&AudioError::InvalidHandle);
                };
                if idx >= count {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(HRESULT_E_INVALIDARG);
                }
                let dev_handle = self.inner.alloc_handle(ComInterfaceId::MMDevice);
                if !tables.devices.insert(dev_handle) {
                    return com_error(&AudioError::Overflow);
                }
                com_created(ComInterfaceId::MMDevice, dev_handle, 1)
            }
            _ => com_not_impl(),
        }
    }
}
