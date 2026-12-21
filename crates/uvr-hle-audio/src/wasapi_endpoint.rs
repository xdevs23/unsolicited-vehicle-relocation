// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_bytes, validate_ptr_alignment, validate_range};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, ComInvokeContext, ComInvokeOutcome};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{
    PKEY_AUDIO_ENDPOINT_FORM_FACTOR, PKEY_DEVICE_FRIENDLY_NAME, PROPERTY_KEY_WIRE_SIZE,
    PROPVARIANT_WIRE_SIZE, PropVariantWire, PropertyKey, encode_utf16_nul,
};
use crate::wasapi_cmd::WasapiCommand;
use crate::wasapi_constants::{
    DEVICE_STATE_ACTIVE, ENDPOINT_FORM_FACTOR_SPEAKERS, HRESULT_STG_E_ACCESSDENIED,
    WASAPI_DEVICE_ID, WASAPI_FRIENDLY_NAME,
};
use crate::wasapi_guids::{
    IID_IAUDIOCLIENT, IID_IMMDEVICE, IID_IPROPERTYSTORE, IID_ISPATIALAUDIOCLIENT,
};
use crate::wasapi_io::{
    ComTaskAllocStep, com_created, com_error, com_hresult, com_not_impl, completed,
    query_simple_interface, read_guid, step_com_task_alloc, write_bytes_outcome, write_u32_outcome,
    write_u64_outcome, write_zero_u64,
};

impl WasapiModule {
    pub(crate) fn invoke_device(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if slot == 5 {
            return self.device_get_id(handle, args, ctx);
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match slot {
            0 => {
                let exists = match self.inner.has_object(ComInterfaceId::MMDevice, handle) {
                    Ok(exists) => exists,
                    Err(err) => return completed(com_error(&err)),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::MMDevice,
                        handle,
                        &[IID_IMMDEVICE],
                        args,
                    )
                }
            }
            3 => self.device_activate(handle, args),
            4 => self.device_open_property_store(handle, args),
            6 => {
                let Some(&out_ptr) = args.first() else {
                    return completed(com_hresult(HRESULT_E_INVALIDARG));
                };
                match self.inner.has_object(ComInterfaceId::MMDevice, handle) {
                    Ok(true) => {}
                    Ok(false) => return completed(com_error(&AudioError::InvalidHandle)),
                    Err(err) => return completed(com_error(&err)),
                }
                // SAFETY: COM `GetState` caller supplies writable `DWORD*` output pointer.
                unsafe { write_u32_outcome(out_ptr, DEVICE_STATE_ACTIVE) }
            }
            _ => com_not_impl(),
        };
        completed(outcome)
    }

    fn device_get_id(&self, handle: u64, args: &[u64], ctx: ComInvokeContext) -> ComInvokeOutcome {
        let Some(&out_ptr) = args.first() else {
            return completed(com_hresult(HRESULT_E_INVALIDARG));
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return completed(com_error(&AudioError::from(err)));
        }
        match self.inner.has_object(ComInterfaceId::MMDevice, handle) {
            Ok(true) => {}
            Ok(false) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return completed(com_error(&AudioError::InvalidHandle));
            }
            Err(err) => return completed(com_error(&err)),
        }
        let id_bytes = encode_utf16_nul(WASAPI_DEVICE_ID);
        // SAFETY: When `ctx.com_alloc_result` is `Some(ptr)` and non-zero, carrier allocated `id_bytes.len()` bytes via `CoTaskMemAlloc`.
        match unsafe { step_com_task_alloc(&id_bytes, ctx) } {
            Ok(ComTaskAllocStep::Request(cb)) => cb,
            Ok(ComTaskAllocStep::OutOfMemory) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                completed(com_hresult(HRESULT_E_OUTOFMEMORY))
            }
            Ok(ComTaskAllocStep::Allocated(addr)) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                completed(unsafe { write_u64_outcome(out_ptr, addr) })
            }
            Err(err) => completed(com_error(&err)),
        }
    }

    fn device_activate(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&iid_ptr), Some(&out_ptr)) = (args.first(), args.get(3)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        // SAFETY: COM `Activate` caller supplies readable 16-byte `REFIID` pointer.
        let iid = match unsafe { read_guid(iid_ptr) } {
            Ok(guid) => guid,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        if iid == IID_ISPATIALAUDIOCLIENT {
            return match self
                .inner
                .ask(|reply| WasapiCommand::ActivateSpatialClient {
                    device_handle: handle,
                    reply,
                }) {
                Ok(Ok(client_handle)) => {
                    com_created(ComInterfaceId::SpatialAudioClient, client_handle, 3)
                }
                Ok(Err(AudioError::InvalidHandle)) => {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    com_error(&AudioError::InvalidHandle)
                }
                Ok(Err(err)) | Err(err) => com_error(&err),
            };
        }
        if iid == IID_IAUDIOCLIENT {
            return match self.inner.ask(|reply| WasapiCommand::ActivateAudioClient {
                device_handle: handle,
                reply,
            }) {
                Ok(Ok(client_handle)) => com_created(ComInterfaceId::AudioClient, client_handle, 3),
                Ok(Err(AudioError::InvalidHandle)) => {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    com_error(&AudioError::InvalidHandle)
                }
                Ok(Err(err)) | Err(err) => com_error(&err),
            };
        }
        match self.inner.has_object(ComInterfaceId::MMDevice, handle) {
            Ok(true) => {}
            Ok(false) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&AudioError::InvalidHandle);
            }
            Err(err) => return com_error(&err),
        }
        // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
        unsafe { write_zero_u64(out_ptr) };
        com_hresult(HRESULT_E_NOINTERFACE)
    }

    fn device_open_property_store(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.get(1) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        match self.inner.ask(|reply| WasapiCommand::OpenPropertyStore {
            device_handle: handle,
            reply,
        }) {
            Ok(Ok(store_handle)) => com_created(ComInterfaceId::PropertyStore, store_handle, 1),
            Ok(Err(AudioError::InvalidHandle)) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                com_error(&AudioError::InvalidHandle)
            }
            Ok(Err(err)) | Err(err) => com_error(&err),
        }
    }

    pub(crate) fn invoke_property_store(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        let exists = match self.inner.has_object(ComInterfaceId::PropertyStore, handle) {
            Ok(exists) => exists,
            Err(err) => return completed(com_error(&err)),
        };
        if slot == 5 {
            if !exists {
                return completed(com_error(&AudioError::InvalidHandle));
            }
            return property_store_get_value(args, ctx);
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        if slot == 0 {
            // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
            return completed(unsafe {
                query_simple_interface(
                    exists,
                    ComInterfaceId::PropertyStore,
                    handle,
                    &[IID_IPROPERTYSTORE],
                    args,
                )
            });
        }
        if !exists {
            return completed(com_error(&AudioError::InvalidHandle));
        }
        let outcome = match slot {
            3 => match args.first() {
                // SAFETY: COM `GetCount` caller supplies writable `DWORD*` output pointer.
                Some(&p) => unsafe { write_u32_outcome(p, 2) },
                None => com_hresult(HRESULT_E_INVALIDARG),
            },
            4 => {
                let (Some(idx), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
                    return completed(com_hresult(HRESULT_E_INVALIDARG));
                };
                let key = match idx {
                    0 => PKEY_DEVICE_FRIENDLY_NAME,
                    1 => PKEY_AUDIO_ENDPOINT_FORM_FACTOR,
                    _ => return completed(com_hresult(HRESULT_E_INVALIDARG)),
                };
                // SAFETY: COM `GetAt` caller supplies writable 20-byte `PROPERTYKEY` output buffer.
                unsafe { write_bytes_outcome(out_ptr, &key.to_le_bytes()) }
            }
            6 => com_hresult(HRESULT_STG_E_ACCESSDENIED),
            7 => com_hresult(HRESULT_S_OK),
            _ => com_not_impl(),
        };
        completed(outcome)
    }
}

fn property_store_get_value(args: &[u64], ctx: ComInvokeContext) -> ComInvokeOutcome {
    let (Some(&key_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
        return completed(com_hresult(HRESULT_E_INVALIDARG));
    };
    if let Err(err) = validate_range(out_ptr, PROPVARIANT_WIRE_SIZE) {
        return completed(com_error(&AudioError::from(err)));
    }
    // SAFETY: Unavoidable across the COM FFI boundary because `REFPROPERTYKEY` arrives as a raw
    // integer address. `read_bytes::<20>` validates non-null and non-overflowing address range,
    // and the caller guarantees 20 initialized readable bytes at `key_ptr`.
    let raw_key = match unsafe { read_bytes::<PROPERTY_KEY_WIRE_SIZE>(key_ptr) } {
        Ok(bytes) => bytes,
        Err(err) => return completed(com_error(&AudioError::from(err))),
    };
    let key = PropertyKey::from_le_bytes(raw_key);
    if key == PKEY_DEVICE_FRIENDLY_NAME {
        let name_bytes = encode_utf16_nul(WASAPI_FRIENDLY_NAME);
        // SAFETY: When `ctx.com_alloc_result` is `Some(ptr)` and non-zero, carrier allocated `name_bytes.len()` bytes via `CoTaskMemAlloc`.
        return match unsafe { step_com_task_alloc(&name_bytes, ctx) } {
            Ok(ComTaskAllocStep::Request(cb)) => cb,
            Ok(ComTaskAllocStep::OutOfMemory) => completed(com_hresult(HRESULT_E_OUTOFMEMORY)),
            Ok(ComTaskAllocStep::Allocated(addr)) => {
                let pv = PropVariantWire::encode_lpwstr(addr);
                // SAFETY: `out_ptr` range was validated above and caller owns the 24-byte `PROPVARIANT` output buffer.
                completed(unsafe { write_bytes_outcome(out_ptr, &pv) })
            }
            Err(err) => completed(com_error(&err)),
        };
    }
    if ctx.host_alloc_result.is_some() {
        return completed(ComCallOutcome {
            status: ApiStatus::InvalidArgument,
            return_value: 0,
            created_object: None,
        });
    }
    let pv = if key == PKEY_AUDIO_ENDPOINT_FORM_FACTOR {
        PropVariantWire::encode_u32(ENDPOINT_FORM_FACTOR_SPEAKERS)
    } else {
        PropVariantWire::encode_empty()
    };
    // SAFETY: `out_ptr` range was validated above and caller owns the 24-byte `PROPVARIANT` output buffer.
    completed(unsafe { write_bytes_outcome(out_ptr, &pv) })
}
