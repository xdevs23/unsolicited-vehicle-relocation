// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Weak};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestBuffer, arg_u32_at, read_bytes, validate_ptr_alignment, write_f32};
use uvr_runtime_core::{CarrierHost, CarrierVmError, ComCallOutcome};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_OUTOFMEMORY,
    HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::wasapi::{WasapiInner, WasapiModule};
use crate::wasapi_abi::{PROPVARIANT_WIRE_SIZE, PropVariantWire};
use crate::wasapi_constants::{
    AUDCLNT_E_UNSUPPORTED_FORMAT, MAX_DYNAMIC_SPATIAL_OBJECTS,
    SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE, SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE,
    WASAPI_OUTPUT_QUANTUM_FRAMES,
};
use crate::wasapi_guids::{
    IID_IAUDIOFORMATENUMERATOR, IID_ISPATIALAUDIOCLIENT, IID_ISPATIALAUDIOOBJECTRENDERSTREAM,
    IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE, IID_IUNKNOWN,
};
use crate::wasapi_io::{
    com_created, com_error, com_hresult, com_not_impl, query_simple_interface, read_guid,
    read_wave_format, write_u32_outcome, write_u64_outcome, write_zero_u64,
};
use crate::wasapi_pacer::OwnedEventHandle;
use crate::wasapi_spatial_abi::{
    AudioObjectType, SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE, SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE_U32,
    STATIC_MASK_STEREO, STATIC_MASK_SUPPORTED, SpatialActivationParams, parse_spatial_encoding,
    spatial_mono_48k_f32_bytes,
};
use crate::wasapi_spatial_mix::SpatialStreamInner;

impl WasapiModule {
    pub(crate) fn invoke_format_enumerator(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        if slot == 0 {
            let exists = match self.inner.lock_tables() {
                Ok(t) => t.format_enumerators.contains_key(&handle),
                Err(err) => return com_error(&err),
            };
            // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
            return unsafe {
                query_simple_interface(
                    exists,
                    ComInterfaceId::AudioFormatEnumerator,
                    handle,
                    &[IID_IAUDIOFORMATENUMERATOR],
                    args,
                )
            };
        }
        let fmt_addr = match self.inner.lock_tables() {
            Ok(t) => match t.format_enumerators.get(&handle) {
                Some(buf) => buf.addr(),
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        match slot {
            3 => match args.first() {
                // SAFETY: COM `GetCount` caller supplies writable `UINT32*` output pointer.
                Some(&p) => unsafe { write_u32_outcome(p, 1) },
                None => com_hresult(HRESULT_E_INVALIDARG),
            },
            4 => {
                let (Some(idx), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
                    return com_hresult(HRESULT_E_INVALIDARG);
                };
                if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
                    return com_error(&AudioError::from(err));
                }
                if idx != 0 {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(HRESULT_E_INVALIDARG);
                }
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; `fmt_addr` is owned by this enumerator per SDK contract.
                unsafe { write_u64_outcome(out_ptr, fmt_addr) }
            }
            _ => com_not_impl(),
        }
    }

    pub(crate) fn invoke_spatial_client(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        let exists = match self.inner.lock_tables() {
            Ok(t) => t.spatial_clients.contains(&handle),
            Err(err) => return com_error(&err),
        };
        if slot == 0 {
            // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
            return unsafe {
                query_simple_interface(
                    exists,
                    ComInterfaceId::SpatialAudioClient,
                    handle,
                    &[IID_ISPATIALAUDIOCLIENT],
                    args,
                )
            };
        }
        if !exists {
            return com_error(&AudioError::InvalidHandle);
        }
        match slot {
            3 => spatial_get_static_object_position(args),
            4 => match args.first() {
                // SAFETY: COM `GetNativeStaticObjectTypeMask` caller supplies writable `AudioObjectType*` output pointer.
                Some(&p) => unsafe { write_u32_outcome(p, STATIC_MASK_STEREO) },
                None => com_hresult(HRESULT_E_INVALIDARG),
            },
            5 => match args.first() {
                // SAFETY: COM `GetMaxDynamicObjectCount` caller supplies writable `UINT32*` output pointer.
                Some(&p) => unsafe { write_u32_outcome(p, MAX_DYNAMIC_SPATIAL_OBJECTS) },
                None => com_hresult(HRESULT_E_INVALIDARG),
            },
            6 => self.spatial_get_format_enumerator(args),
            7 => spatial_get_max_frame_count(args),
            8 => spatial_is_format_supported(args),
            9 => spatial_is_stream_available(args),
            10 => self.spatial_activate_stream(args),
            _ => com_not_impl(),
        }
    }

    fn spatial_get_format_enumerator(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let fmt_bytes = spatial_mono_48k_f32_bytes();
        let fmt_buf = match GuestBuffer::from_bytes(&fmt_bytes) {
            Ok(buf) => buf,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&AudioError::from(err));
            }
        };
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let enum_handle = self
            .inner
            .alloc_handle(ComInterfaceId::AudioFormatEnumerator);
        if tables
            .format_enumerators
            .insert(enum_handle, fmt_buf)
            .is_some()
        {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::AudioFormatEnumerator, enum_handle, 0)
    }

    fn spatial_activate_stream(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&pv_ptr), Some(&riid_ptr), Some(&out_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let host = match self.inner.carrier_host() {
            Ok(h) => h,
            Err(err) => return com_error(&err),
        };
        let stream_handle = self
            .inner
            .alloc_handle(ComInterfaceId::SpatialAudioObjectRenderStream);
        let stream_state = match parse_spatial_stream_activation(
            pv_ptr,
            riid_ptr,
            host,
            stream_handle,
            Arc::downgrade(&self.inner),
        ) {
            Ok(state) => state,
            Err(outcome) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return outcome;
            }
        };
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let stream_arc = Arc::new(Mutex::new(stream_state));
        if tables
            .spatial_streams
            .insert(stream_handle, stream_arc)
            .is_some()
        {
            return com_error(&AudioError::Overflow);
        }
        com_created(
            ComInterfaceId::SpatialAudioObjectRenderStream,
            stream_handle,
            2,
        )
    }
}

fn parse_spatial_stream_activation(
    pv_ptr: u64,
    riid_ptr: u64,
    host: Option<Arc<dyn CarrierHost>>,
    voice_id: u64,
    wasapi: Weak<WasapiInner>,
) -> Result<SpatialStreamInner, ComCallOutcome> {
    // SAFETY: COM `ActivateSpatialAudioStream` caller supplies readable 16-byte `REFIID` pointer.
    let riid = unsafe { read_guid(riid_ptr) }.map_err(|err| com_error(&err))?;
    if riid != IID_IUNKNOWN
        && riid != IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE
        && riid != IID_ISPATIALAUDIOOBJECTRENDERSTREAM
    {
        return Err(com_hresult(HRESULT_E_NOINTERFACE));
    }
    // SAFETY: Unavoidable across the COM FFI boundary because `PROPVARIANT*` arrives as a raw
    // integer address. `read_bytes::<24>` validates non-null and non-overflowing address range,
    // and the caller guarantees 24 initialized readable bytes at `pv_ptr`.
    let pv_bytes = unsafe { read_bytes::<PROPVARIANT_WIRE_SIZE>(pv_ptr) }
        .map_err(|err| com_error(&AudioError::from(err)))?;
    let Some((blob_size, blob_ptr)) = PropVariantWire::parse_blob(pv_bytes) else {
        return Err(com_hresult(HRESULT_E_INVALIDARG));
    };
    if blob_size < SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE_U32 || blob_ptr == 0 {
        return Err(com_hresult(HRESULT_E_INVALIDARG));
    }
    // SAFETY: Unavoidable across the COM FFI boundary; `blob_size >= 40` and `blob_ptr != 0`
    // were validated above, `read_bytes::<40>` checks non-null and non-overflowing address range,
    // and caller guarantees `blob_size` readable bytes at `blob_ptr`.
    let raw_params = unsafe { read_bytes::<SPATIAL_ACTIVATION_PARAMS_WIRE_SIZE>(blob_ptr) }
        .map_err(|err| com_error(&AudioError::from(err)))?;
    let params = SpatialActivationParams::from_le_bytes(raw_params);
    if params.object_format_ptr == 0 {
        return Err(com_hresult(HRESULT_E_POINTER));
    }
    // SAFETY: `params.object_format_ptr != 0` was validated above and caller guarantees a valid readable `WAVEFORMATEX`.
    let (wfx, sub) =
        unsafe { read_wave_format(params.object_format_ptr) }.map_err(|err| com_error(&err))?;
    let encoding = parse_spatial_encoding(wfx, sub)
        .ok_or_else(|| com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT))?;
    if (params.static_object_type_mask & !STATIC_MASK_SUPPORTED) != 0 {
        return Err(com_hresult(SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE));
    }
    if params.min_dynamic_object_count > params.max_dynamic_object_count
        || params.min_dynamic_object_count > MAX_DYNAMIC_SPATIAL_OBJECTS
    {
        return Err(com_hresult(HRESULT_E_INVALIDARG));
    }
    let event_handle = match NonZeroU64::new(params.event_handle) {
        Some(raw_ev) => match OwnedEventHandle::acquire(raw_ev, host) {
            Ok(owned) => Some(Arc::new(owned)),
            Err(CarrierVmError::OutOfMemory) => return Err(com_hresult(HRESULT_E_OUTOFMEMORY)),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to duplicate spatial audio event handle: {err}");
                return Err(com_hresult(HRESULT_E_INVALIDARG));
            }
        },
        None => None,
    };
    Ok(SpatialStreamInner {
        voice_id,
        wasapi,
        static_mask: params.static_object_type_mask,
        max_dynamic: params
            .max_dynamic_object_count
            .min(MAX_DYNAMIC_SPATIAL_OBJECTS),
        encoding,
        quantum_frames: WASAPI_OUTPUT_QUANTUM_FRAMES,
        started: false,
        updating: Arc::new(AtomicBool::new(false)),
        pacer: None,
        event_handle,
        objects: Vec::new(),
    })
}

fn spatial_get_static_object_position(args: &[u64]) -> ComCallOutcome {
    let (Some(raw_type), Some(&x_ptr), Some(&y_ptr), Some(&z_ptr)) =
        (arg_u32_at(args, 0), args.get(1), args.get(2), args.get(3))
    else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    let Some((x, y, z)) =
        AudioObjectType::from_raw(raw_type).and_then(AudioObjectType::static_position)
    else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Unavoidable across the COM FFI boundary; `write_f32` validates non-null and non-overflowing 4-byte address range and copies bytes unaligned, and caller guarantees 4 writable bytes at `x_ptr`.
    if let Err(err) = unsafe { write_f32(x_ptr, x) } {
        return com_error(&AudioError::from(err));
    }
    // SAFETY: Unavoidable across the COM FFI boundary; `write_f32` validates non-null and non-overflowing 4-byte address range and copies bytes unaligned, and caller guarantees 4 writable bytes at `y_ptr`.
    if let Err(err) = unsafe { write_f32(y_ptr, y) } {
        return com_error(&AudioError::from(err));
    }
    // SAFETY: Unavoidable across the COM FFI boundary; `write_f32` validates non-null and non-overflowing 4-byte address range and copies bytes unaligned, and caller guarantees 4 writable bytes at `z_ptr`.
    if let Err(err) = unsafe { write_f32(z_ptr, z) } {
        return com_error(&AudioError::from(err));
    }
    com_hresult(HRESULT_S_OK)
}

fn spatial_get_max_frame_count(args: &[u64]) -> ComCallOutcome {
    let (Some(&fmt_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    // SAFETY: COM `GetMaxFrameCount` caller supplies readable `WAVEFORMATEX*` pointer.
    let (wfx, sub) = match unsafe { read_wave_format(fmt_ptr) } {
        Ok(parsed) => parsed,
        Err(err) => return com_error(&err),
    };
    if parse_spatial_encoding(wfx, sub).is_none() {
        return com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT);
    }
    // SAFETY: COM `GetMaxFrameCount` caller supplies writable `UINT32*` output pointer.
    unsafe { write_u32_outcome(out_ptr, WASAPI_OUTPUT_QUANTUM_FRAMES) }
}

fn spatial_is_format_supported(args: &[u64]) -> ComCallOutcome {
    let Some(&fmt_ptr) = args.first() else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    // SAFETY: COM `IsAudioObjectFormatSupported` caller supplies readable `WAVEFORMATEX*` pointer.
    let (wfx, sub) = match unsafe { read_wave_format(fmt_ptr) } {
        Ok(parsed) => parsed,
        Err(err) => return com_error(&err),
    };
    if parse_spatial_encoding(wfx, sub).is_some() {
        com_hresult(HRESULT_S_OK)
    } else {
        com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT)
    }
}

fn spatial_is_stream_available(args: &[u64]) -> ComCallOutcome {
    let Some(&uuid_ptr) = args.first() else {
        return com_hresult(HRESULT_E_INVALIDARG);
    };
    // SAFETY: COM `IsSpatialAudioStreamAvailable` caller supplies readable 16-byte `REFIID` pointer.
    let uuid = match unsafe { read_guid(uuid_ptr) } {
        Ok(guid) => guid,
        Err(err) => return com_error(&err),
    };
    if uuid == IID_ISPATIALAUDIOOBJECTRENDERSTREAM
        || uuid == IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE
    {
        com_hresult(HRESULT_S_OK)
    } else {
        com_hresult(SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE)
    }
}
