// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestBuffer, arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_constants::{SPTLAUDCLNT_E_OUT_OF_ORDER, SPTLAUDCLNT_E_RESOURCES_INVALIDATED};
use crate::wasapi_guids::{IID_ISPATIALAUDIOOBJECT, IID_ISPATIALAUDIOOBJECTBASE};
use crate::wasapi_io::{
    com_error, com_hresult, com_not_impl, query_simple_interface, write_u32_outcome,
};
use crate::wasapi_spatial_abi::{AudioObjectType, StereoGains};

pub(crate) struct SpatialObjectInner {
    pub(crate) object_type: AudioObjectType,
    pub(crate) encoding: WaveSampleEncoding,
    pub(crate) active: bool,
    pub(crate) stream_updating: Arc<AtomicBool>,
    pub(crate) end_of_stream_frames: Option<u32>,
    pub(crate) position: (f32, f32, f32),
    pub(crate) volume: f32,
    pub(crate) last_gains: Option<StereoGains>,
    pub(crate) buffer: GuestBuffer,
}

impl WasapiModule {
    fn lookup_spatial_object(
        &self,
        handle: u64,
    ) -> Result<Arc<Mutex<SpatialObjectInner>>, AudioError> {
        let tables = self.inner.lock_tables()?;
        tables
            .spatial_objects
            .get(&handle)
            .map(Arc::clone)
            .ok_or(AudioError::InvalidHandle)
    }

    pub(crate) fn invoke_spatial_object(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.spatial_objects.contains_key(&handle),
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::SpatialAudioObject,
                        handle,
                        &[IID_ISPATIALAUDIOOBJECTBASE, IID_ISPATIALAUDIOOBJECT],
                        args,
                    )
                }
            }
            3 => self.spatial_object_get_buffer(handle, args),
            4 => self.spatial_object_set_eos(handle, args),
            5 => self.spatial_object_is_active(handle, args),
            6 => self.spatial_object_get_type(handle, args),
            7 => self.spatial_object_set_position(handle, args),
            8 => self.spatial_object_set_volume(handle, args),
            _ => com_not_impl(),
        }
    }

    fn spatial_object_get_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&buf_out_ptr), Some(&len_out_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(buf_out_ptr) {
            return com_error(&AudioError::from(err));
        }
        if let Err(err) = validate_ptr_alignment::<u32>(len_out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let (addr, byte_len) = match obj_arc.lock() {
            Ok(obj) => {
                if !obj.active {
                    return com_hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
                }
                if !obj.stream_updating.load(Ordering::Acquire) {
                    return com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER);
                }
                let Ok(len_u32) = u32::try_from(obj.buffer.len()) else {
                    return com_error(&AudioError::Overflow);
                };
                (obj.buffer.addr(), len_u32)
            }
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: Validated non-null and 8-byte aligned above; caller owns `buf_out_ptr`.
        if let Err(err) = unsafe { write_aligned::<u64>(buf_out_ptr, addr) } {
            return com_error(&AudioError::from(err));
        }
        // SAFETY: Validated non-null and 4-byte aligned above; caller owns `len_out_ptr`.
        if let Err(err) = unsafe { write_aligned::<u32>(len_out_ptr, byte_len) } {
            return com_error(&AudioError::from(err));
        }
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_object_set_eos(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(frames) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let Ok(mut obj) = obj_arc.lock() else {
            return com_error(&AudioError::StatePoisoned);
        };
        if !obj.active {
            return com_hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
        }
        if !obj.stream_updating.load(Ordering::Acquire) {
            return com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER);
        }
        obj.end_of_stream_frames = Some(frames);
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_object_is_active(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let active = match obj_arc.lock() {
            Ok(obj) => u32::from(obj.active),
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: COM `IsActive` caller supplies writable `BOOL*` output pointer.
        unsafe { write_u32_outcome(out_ptr, active) }
    }

    fn spatial_object_get_type(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let obj_type = match obj_arc.lock() {
            Ok(obj) => obj.object_type.as_u32(),
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: COM `GetAudioObjectType` caller supplies writable `AudioObjectType*` output pointer.
        unsafe { write_u32_outcome(out_ptr, obj_type) }
    }

    fn spatial_object_set_position(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(xb), Some(yb), Some(zb)) = (
            arg_u32_at(args, 0),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
        ) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let (x, y, z) = (f32::from_bits(xb), f32::from_bits(yb), f32::from_bits(zb));
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let Ok(mut obj) = obj_arc.lock() else {
            return com_error(&AudioError::StatePoisoned);
        };
        if !obj.active {
            return com_hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
        }
        if !obj.stream_updating.load(Ordering::Acquire) {
            return com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER);
        }
        obj.position = (x, y, z);
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_object_set_volume(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(vb) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let vol = f32::from_bits(vb);
        if !vol.is_finite() || vol < 0.0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let obj_arc = match self.lookup_spatial_object(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let Ok(mut obj) = obj_arc.lock() else {
            return com_error(&AudioError::StatePoisoned);
        };
        if !obj.active {
            return com_hresult(SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
        }
        if !obj.stream_updating.load(Ordering::Acquire) {
            return com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER);
        }
        obj.volume = vol.min(1.0);
        com_hresult(HRESULT_S_OK)
    }
}
