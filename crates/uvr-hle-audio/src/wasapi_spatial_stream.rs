// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome, EventLane,
};

use crate::error::{
    AudioError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK,
    report_error,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_cmd::{StartPrep, StopPrep, WasapiCommand, WasapiSpatialCommand};
use crate::wasapi_guids::{
    IID_ISPATIALAUDIOOBJECTRENDERSTREAM, IID_ISPATIALAUDIOOBJECTRENDERSTREAMBASE,
};
use crate::wasapi_io::{
    com_created, com_error, com_hresult, com_not_impl, completed, query_simple_interface,
    read_guid, submit_voice_stereo_48k_f32, write_u32_outcome, write_zero_u64,
};
use crate::wasapi_pacer::QuantumPacer;
use crate::wasapi_spatial_abi::AudioObjectType;

impl WasapiModule {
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
                let exists = match self
                    .inner
                    .has_object(ComInterfaceId::SpatialAudioObjectRenderStream, handle)
                {
                    Ok(exists) => exists,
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
        let available = match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::AvailableDynamic { handle, reply })
        }) {
            Ok(Ok(count)) => count,
            Ok(Err(err)) | Err(err) => return com_error(&err),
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
            return match self
                .inner
                .ask(|reply| WasapiCommand::Spatial(WasapiSpatialCommand::Alias { handle, reply }))
            {
                Ok(Ok(alias_handle)) => com_created(
                    ComInterfaceId::SpatialAudioObjectRenderStream,
                    alias_handle,
                    1,
                ),
                Ok(Err(AudioError::InvalidHandle)) => {
                    // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                    unsafe { write_zero_u64(out_ptr) };
                    com_error(&AudioError::InvalidHandle)
                }
                Ok(Err(err)) | Err(err) => com_error(&err),
            };
        }
        match self
            .inner
            .has_object(ComInterfaceId::SpatialAudioObjectRenderStream, handle)
        {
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

    fn spatial_stream_start(&self, handle: u64) -> ComInvokeOutcome {
        let host = self.inner.carrier_host();
        let (voice_id, event_handle, existing_pacer) = match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::PrepareStart { handle, reply })
        }) {
            Ok(Ok(StartPrep::StartedNoEvent { voice_id })) => {
                if let Err(err) = self.inner.backend().activate_stream(voice_id) {
                    eprintln!("uvr-hle-audio: spatial stream activate failed: {err}");
                }
                return completed(com_hresult(HRESULT_S_OK));
            }
            Ok(Ok(StartPrep::NeedsPacer {
                voice_id,
                event_handle,
                existing_pacer,
            })) => (voice_id, event_handle, existing_pacer),
            Ok(Err(err)) => return completed(err.into_com_outcome()),
            Err(err) => return completed(com_error(&err)),
        };

        let (pacer, newly_spawned) = match existing_pacer {
            Some(existing) => (existing, false),
            None => match QuantumPacer::spawn(voice_id, Arc::clone(&event_handle), host) {
                Ok(spawned) => (Arc::new(spawned), true),
                Err(err) => {
                    eprintln!("uvr-hle-audio: {err}");
                    return completed(com_hresult(HRESULT_E_FAIL));
                }
            },
        };

        let commit = match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::CommitStart {
                handle,
                pacer: Arc::clone(&pacer),
                reply,
            })
        }) {
            Ok(Ok(commit)) => commit,
            Ok(Err(err)) => {
                if newly_spawned {
                    pacer.shutdown();
                }
                return completed(err.into_com_outcome());
            }
            Err(err) => {
                if newly_spawned {
                    pacer.shutdown();
                }
                return completed(com_error(&err));
            }
        };

        if let Some(extra) = commit.extra_pacer
            && newly_spawned
        {
            extra.shutdown();
        }
        drop(pacer);

        if let Err(err) = commit
            .active_pacer
            .start(&commit.event_handle, &self.inner.backend())
        {
            eprintln!("uvr-hle-audio: {err}");
            if !commit.was_started
                && let Err(rb_err) = self.inner.ask(|reply| {
                    WasapiCommand::Spatial(WasapiSpatialCommand::RollbackStart { handle, reply })
                })
            {
                report_error(&rb_err);
            }
            return completed(com_hresult(HRESULT_E_FAIL));
        }
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureEventWorker {
            lane: EventLane::Audio,
            return_value: HRESULT_S_OK,
        })
    }

    fn spatial_stream_stop(&self, handle: u64) -> ComCallOutcome {
        let pacer = match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::PrepareStop { handle, reply })
        }) {
            Ok(Ok(StopPrep::NeedsPacerStop(pacer))) => pacer,
            Ok(Ok(StopPrep::StoppedNoEvent { voice_id })) => {
                if let Err(err) = self.inner.backend().deactivate_stream(voice_id) {
                    eprintln!("uvr-hle-audio: spatial stream deactivate failed: {err}");
                }
                return com_hresult(HRESULT_S_OK);
            }
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        };
        if let Err(err) = pacer.stop() {
            eprintln!("uvr-hle-audio: {err}");
            return com_hresult(HRESULT_E_FAIL);
        }
        match self
            .inner
            .ask(|reply| WasapiCommand::Spatial(WasapiSpatialCommand::CommitStop { handle, reply }))
        {
            Ok(Ok(())) => com_hresult(HRESULT_S_OK),
            Ok(Err(err)) => err.into_com_outcome(),
            Err(err) => com_error(&err),
        }
    }

    fn spatial_stream_reset(&self, handle: u64) -> ComCallOutcome {
        let voice_id = match self
            .inner
            .ask(|reply| WasapiCommand::Spatial(WasapiSpatialCommand::Reset { handle, reply }))
        {
            Ok(Ok(id)) => id,
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        };
        if let Err(err) = self.inner.backend().remove_voice(voice_id) {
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
        let (available_dyn, quantum_frames) = match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::BeginUpdate { handle, reply })
        }) {
            Ok(Ok(pair)) => pair,
            Ok(Err(outcome)) => return outcome,
            Err(err) => return com_error(&err),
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
        let (voice_id, mix_stereo) = match self
            .inner
            .ask(|reply| WasapiCommand::Spatial(WasapiSpatialCommand::EndUpdate { handle, reply }))
        {
            Ok(Ok(pair)) => pair,
            Ok(Err(outcome)) => return outcome,
            Err(err) => return com_error(&err),
        };
        let backend = self.inner.backend();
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
        match self.inner.ask(|reply| {
            WasapiCommand::Spatial(WasapiSpatialCommand::ActivateObject {
                handle,
                obj_type,
                reply,
            })
        }) {
            Ok(Ok(obj_handle)) => com_created(ComInterfaceId::SpatialAudioObject, obj_handle, 1),
            Ok(Err(err)) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                err.into_com_outcome()
            }
            Err(err) => com_error(&err),
        }
    }
}
