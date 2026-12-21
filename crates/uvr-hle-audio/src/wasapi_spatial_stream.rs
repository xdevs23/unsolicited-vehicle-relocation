// SPDX-License-Identifier: MIT

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestBuffer, arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome,
};

use crate::error::{
    AudioError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_constants::{
    SPTLAUDCLNT_E_NO_MORE_OBJECTS, SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE, SPTLAUDCLNT_E_OUT_OF_ORDER,
    SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE, SPTLAUDCLNT_E_STREAM_NOT_STOPPED,
};
use crate::wasapi_guids::{
    IID_ISPATIALAUDIOOBJECTRENDERSTREAM, IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE,
};
use crate::wasapi_io::{
    com_created, com_error, com_hresult, com_not_impl, completed, query_simple_interface,
    read_guid, submit_voice_stereo_48k_f32, write_u32_outcome, write_zero_u64,
};
use crate::wasapi_pacer::QuantumPacer;
use crate::wasapi_spatial_abi::AudioObjectType;
use crate::wasapi_spatial_mix::{
    SpatialStreamInner, begin_spatial_update_pass, count_active_dynamic, end_spatial_update_pass,
    has_active_static,
};
use crate::wasapi_spatial_object::SpatialObjectInner;

impl WasapiModule {
    fn lookup_spatial_stream(
        &self,
        handle: u64,
    ) -> Result<Arc<Mutex<SpatialStreamInner>>, AudioError> {
        let tables = self.inner.lock_tables()?;
        tables
            .spatial_streams
            .get(&handle)
            .map(Arc::clone)
            .ok_or(AudioError::InvalidHandle)
    }

    pub(crate) fn invoke_spatial_stream(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        if slot == 5 {
            return self.spatial_stream_start(handle);
        }
        let outcome = match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.spatial_streams.contains_key(&handle),
                    Err(err) => return completed(com_error(&err)),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::SpatialAudioObjectRenderStream,
                        handle,
                        &[
                            IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE,
                            IID_ISPATIALAUDIOOBJECTRENDERSTREAM,
                        ],
                        args,
                    )
                }
            }
            3 => self.spatial_stream_available_dynamic(handle, args),
            4 => self.spatial_stream_get_service(handle, args),
            6 => self.spatial_stream_stop(handle),
            7 => self.spatial_stream_reset(handle),
            8 => self.spatial_stream_begin_update(handle, args),
            9 => self.spatial_stream_end_update(handle),
            10 => self.spatial_stream_activate_object(handle, args),
            _ => com_not_impl(),
        };
        completed(outcome)
    }

    fn spatial_stream_available_dynamic(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let available = match stream_arc.lock() {
            Ok(mut stream) => {
                let active_dyn = match count_active_dynamic(&mut stream.objects) {
                    Ok(count) => count,
                    Err(err) => return com_error(&err),
                };
                stream.max_dynamic.saturating_sub(active_dyn)
            }
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: COM `GetAvailableDynamicObjectCount` caller supplies writable `UINT32*` output pointer.
        unsafe { write_u32_outcome(out_ptr, available) }
    }

    fn spatial_stream_get_service(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&riid_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        // SAFETY: COM `GetService` caller supplies readable 16-byte `REFIID` pointer.
        let riid = match unsafe { read_guid(riid_ptr) } {
            Ok(guid) => guid,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        if riid == IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE
            || riid == IID_ISPATIALAUDIOOBJECTRENDERSTREAM
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let alias_handle = self
                .inner
                .alloc_handle(ComInterfaceId::SpatialAudioObjectRenderStream);
            if tables
                .spatial_streams
                .insert(alias_handle, stream_arc)
                .is_some()
            {
                return com_error(&AudioError::Overflow);
            }
            return com_created(
                ComInterfaceId::SpatialAudioObjectRenderStream,
                alias_handle,
                1,
            );
        }
        // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
        unsafe { write_zero_u64(out_ptr) };
        com_hresult(HRESULT_E_NOINTERFACE)
    }

    fn spatial_stream_start(&self, handle: u64) -> ComInvokeOutcome {
        if self.inner.is_shutting_down() {
            return completed(com_hresult(HRESULT_E_FAIL));
        }
        let host = match self.inner.carrier_host() {
            Ok(h) => h,
            Err(err) => return completed(com_error(&err)),
        };
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return completed(com_error(&err)),
        };
        let (ev_opt, existing_pacer) = {
            let Ok(stream) = stream_arc.lock() else {
                return completed(com_error(&AudioError::StatePoisoned));
            };
            (
                stream.event_handle.as_ref().map(Arc::clone),
                stream.pacer.as_ref().map(Arc::clone),
            )
        };
        let spawned_pacer = match (ev_opt, existing_pacer) {
            (Some(ev), None) => match QuantumPacer::spawn(ev, host) {
                Ok(pacer) => Some(Arc::new(pacer)),
                Err(err) => {
                    eprintln!("uvr-hle-audio: {err}");
                    return completed(com_hresult(HRESULT_E_FAIL));
                }
            },
            _ => None,
        };
        let (pacer_to_start, extra_pacer) = {
            let Ok(mut stream) = stream_arc.lock() else {
                if let Some(pacer) = spawned_pacer {
                    pacer.shutdown();
                }
                return completed(com_error(&AudioError::StatePoisoned));
            };
            if self.inner.is_shutting_down() {
                drop(stream);
                if let Some(pacer) = spawned_pacer {
                    pacer.shutdown();
                }
                return completed(com_hresult(HRESULT_E_FAIL));
            }
            stream.started = true;
            let mut extra = None;
            if let Some(new_pacer) = spawned_pacer {
                if stream.pacer.is_none() {
                    stream.pacer = Some(new_pacer);
                } else {
                    extra = Some(new_pacer);
                }
            }
            let target = stream
                .event_handle
                .as_ref()
                .map(Arc::clone)
                .and_then(|ev| stream.pacer.as_ref().map(|p| (Arc::clone(p), ev)));
            (target, extra)
        };
        if let Some(pacer) = extra_pacer {
            pacer.shutdown();
        }
        if let Some((pacer, ev)) = pacer_to_start {
            if let Err(err) = pacer.start(&ev) {
                eprintln!("uvr-hle-audio: {err}");
                return completed(com_hresult(HRESULT_E_FAIL));
            }
            return ComInvokeOutcome::Callback(ComCallbackRequest::EnsureEventWorker {
                return_value: HRESULT_S_OK,
            });
        }
        completed(com_hresult(HRESULT_S_OK))
    }

    fn spatial_stream_stop(&self, handle: u64) -> ComCallOutcome {
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let pacer_to_stop = {
            let Ok(mut stream) = stream_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            stream.started = false;
            stream.pacer.as_ref().map(Arc::clone)
        };
        if let Some(pacer) = pacer_to_stop
            && let Err(err) = pacer.stop()
        {
            eprintln!("uvr-hle-audio: {err}");
            return com_hresult(HRESULT_E_FAIL);
        }
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_stream_reset(&self, handle: u64) -> ComCallOutcome {
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let voice_id = {
            let Ok(mut stream) = stream_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            if stream.started {
                return com_hresult(SPTLAUDCLNT_E_STREAM_NOT_STOPPED);
            }
            stream.updating.store(false, Ordering::Release);
            stream.objects.retain(|weak| {
                let Some(obj_arc) = weak.upgrade() else {
                    return false;
                };
                if let Ok(mut obj) = obj_arc.lock() {
                    obj.active = false;
                }
                true
            });
            stream.voice_id
        };
        if let Ok(backend) = self.inner.backend()
            && let Err(err) = backend.remove_voice(voice_id)
        {
            eprintln!("uvr-hle-audio: spatial remove_voice on reset failed: {err}");
        }
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_stream_begin_update(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&dyn_out_ptr), Some(&frames_out_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u32>(dyn_out_ptr) {
            return com_error(&AudioError::from(err));
        }
        if let Err(err) = validate_ptr_alignment::<u32>(frames_out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let (available_dyn, quantum_frames) = {
            let Ok(mut stream) = stream_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            match begin_spatial_update_pass(&mut stream) {
                Ok(pair) => pair,
                Err(outcome) => return outcome,
            }
        };
        // SAFETY: Validated non-null and 4-byte aligned above; caller owns both output slots.
        if let Err(err) = unsafe { write_aligned::<u32>(dyn_out_ptr, available_dyn) } {
            return com_error(&AudioError::from(err));
        }
        // SAFETY: Validated non-null and 4-byte aligned above; caller owns both output slots.
        if let Err(err) = unsafe { write_aligned::<u32>(frames_out_ptr, quantum_frames) } {
            return com_error(&AudioError::from(err));
        }
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_stream_end_update(&self, handle: u64) -> ComCallOutcome {
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let (voice_id, mix_stereo) = {
            let Ok(mut stream) = stream_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            match end_spatial_update_pass(&mut stream) {
                Ok(mix) => (stream.voice_id, mix),
                Err(outcome) => return outcome,
            }
        };
        let backend = match self.inner.backend() {
            Ok(b) => b,
            Err(err) => return com_error(&err),
        };
        submit_voice_stereo_48k_f32(backend.as_ref(), voice_id, &mix_stereo);
        com_hresult(HRESULT_S_OK)
    }

    fn spatial_stream_activate_object(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(raw_type), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let Some(obj_type) = AudioObjectType::from_raw(raw_type) else {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let stream_arc = match self.lookup_spatial_stream(handle) {
            Ok(arc) => arc,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        let obj_arc = {
            let Ok(mut stream) = stream_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            if obj_type == AudioObjectType::Dynamic {
                if stream.started && !stream.updating.load(Ordering::Acquire) {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(SPTLAUDCLNT_E_OUT_OF_ORDER);
                }
                let active_dyn = match count_active_dynamic(&mut stream.objects) {
                    Ok(count) => count,
                    Err(err) => return com_error(&err),
                };
                if active_dyn >= stream.max_dynamic {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(SPTLAUDCLNT_E_NO_MORE_OBJECTS);
                }
            } else {
                if (stream.static_mask & obj_type.as_u32()) == 0 {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE);
                }
                let already_active = match has_active_static(&mut stream.objects, obj_type) {
                    Ok(active) => active,
                    Err(err) => return com_error(&err),
                };
                if already_active {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_hresult(SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE);
                }
            }
            let Ok(qframes_usize) = usize::try_from(stream.quantum_frames) else {
                return com_error(&AudioError::Overflow);
            };
            let Some(buf_len) = qframes_usize.checked_mul(stream.encoding.bytes_per_sample())
            else {
                return com_error(&AudioError::Overflow);
            };
            let buffer = match GuestBuffer::new_zeroed(buf_len) {
                Ok(buf) => buf,
                Err(err) => {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    return com_error(&AudioError::from(err));
                }
            };
            let obj_arc = Arc::new(Mutex::new(SpatialObjectInner {
                object_type: obj_type,
                encoding: stream.encoding,
                active: true,
                stream_updating: Arc::clone(&stream.updating),
                end_of_stream_frames: None,
                position: obj_type.default_position(),
                volume: 1.0,
                last_gains: None,
                buffer,
            }));
            stream.objects.push(Arc::downgrade(&obj_arc));
            obj_arc
        };
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let obj_handle = self.inner.alloc_handle(ComInterfaceId::SpatialAudioObject);
        if tables.spatial_objects.insert(obj_handle, obj_arc).is_some() {
            return com_error(&AudioError::Overflow);
        }
        com_created(ComInterfaceId::SpatialAudioObject, obj_handle, 1)
    }
}
