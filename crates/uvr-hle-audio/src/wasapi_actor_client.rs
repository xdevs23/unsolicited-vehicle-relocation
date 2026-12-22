// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::OUTPUT_CHANNELS;

use crate::error::{AudioError, HRESULT_E_FAIL};
use crate::wasapi_actor::WasapiActor;
use crate::wasapi_client_state::AudioClientInner;
use crate::wasapi_cmd::{
    AudioClientInitSpec, EventHandleCommit, RetiredVoice, StartCommit, StartPrep, StopPrep,
    WasapiClientCommand, WasapiCmdError,
};
use crate::wasapi_constants::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_ALREADY_INITIALIZED, AUDCLNT_E_BUFFER_TOO_LARGE,
    AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED, AUDCLNT_E_EVENTHANDLE_NOT_SET, AUDCLNT_E_INVALID_SIZE,
    AUDCLNT_E_NOT_INITIALIZED, AUDCLNT_E_NOT_STOPPED, AUDCLNT_E_OUT_OF_ORDER, HRESULT_S_FALSE,
};
use crate::wasapi_pacer::{OwnedEventHandle, QuantumPacer};
use crate::wasapi_render::{decode_client_bytes_to_stereo, resample_stereo_packet};

impl WasapiActor {
    pub(crate) fn activate_audio_client(&mut self, device_handle: u64) -> Result<u64, AudioError> {
        if !self.devices.contains(&device_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let client_handle = self.alloc_handle(ComInterfaceId::AudioClient);
        if self.audio_clients.contains_key(&client_handle)
            || self.audio_client_handles.contains_key(&client_handle)
        {
            return Err(AudioError::Overflow);
        }
        self.audio_clients.extend(std::iter::once((
            client_handle,
            AudioClientInner::new(client_handle),
        )));
        self.audio_client_handles
            .extend(std::iter::once((client_handle, client_handle)));
        Ok(client_handle)
    }

    pub(crate) fn release_audio_client_handle(
        &mut self,
        handle: u64,
        is_render: bool,
    ) -> Option<RetiredVoice> {
        let client_id = if is_render {
            self.render_client_handles.remove(&handle)?
        } else {
            self.audio_client_handles.remove(&handle)?
        };
        let should_drop = match self.audio_clients.get_mut(&client_id) {
            Some(client) => {
                client.ref_count = client.ref_count.saturating_sub(1);
                client.ref_count == 0
            }
            None => false,
        };
        if !should_drop {
            return None;
        }
        let mut client = self.audio_clients.remove(&client_id)?;
        let pacer = client.pacer.take();
        let event = client.event_handle.take();
        let voice_id = client.voice_id;
        drop(client);
        Some(RetiredVoice {
            voice_id,
            pacer,
            event,
        })
    }

    fn audio_client_mut(&mut self, handle: u64) -> Result<&mut AudioClientInner, AudioError> {
        let &client_id = self
            .audio_client_handles
            .get(&handle)
            .ok_or(AudioError::InvalidHandle)?;
        self.audio_clients
            .get_mut(&client_id)
            .ok_or(AudioError::InvalidHandle)
    }

    fn render_client_mut(&mut self, handle: u64) -> Result<&mut AudioClientInner, AudioError> {
        let &client_id = self
            .render_client_handles
            .get(&handle)
            .ok_or(AudioError::InvalidHandle)?;
        self.audio_clients
            .get_mut(&client_id)
            .ok_or(AudioError::InvalidHandle)
    }

    pub(crate) fn handle_client_command(&mut self, command: WasapiClientCommand) {
        match command {
            WasapiClientCommand::Initialize {
                handle,
                spec,
                reply,
            } => reply.send(self.audio_client_initialize(handle, *spec)),
            WasapiClientCommand::BufferSize { handle, reply } => {
                let res = match self.audio_client_mut(handle) {
                    Ok(c) if c.initialized => Ok(c.buffer_frames),
                    Ok(_) => Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED)),
                    Err(err) => Err(err.into()),
                };
                reply.send(res);
            }
            WasapiClientCommand::IsInitialized { handle, reply } => {
                let res = match self.audio_client_mut(handle) {
                    Ok(c) if c.initialized => Ok(()),
                    Ok(_) => Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED)),
                    Err(err) => Err(err.into()),
                };
                reply.send(res);
            }
            WasapiClientCommand::CurrentPadding { handle, now, reply } => {
                let res = match self.audio_client_mut(handle) {
                    Ok(c) if c.initialized => Ok(c.current_padding(now)),
                    Ok(_) => Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED)),
                    Err(err) => Err(err.into()),
                };
                reply.send(res);
            }
            WasapiClientCommand::GetRenderService { handle, reply } => {
                reply.send(self.audio_client_get_render_service(handle));
            }
            WasapiClientCommand::PrepareStart { handle, now, reply } => {
                reply.send(self.audio_client_prepare_start(handle, now));
            }
            WasapiClientCommand::CommitStart {
                handle,
                now,
                pacer,
                reply,
            } => reply.send(self.audio_client_commit_start(handle, now, pacer)),
            WasapiClientCommand::RollbackStart { handle, reply } => {
                if let Ok(client) = self.audio_client_mut(handle) {
                    client.started = false;
                    client.last_drain_at = None;
                }
                reply.send(());
            }
            WasapiClientCommand::PrepareStop { handle, now, reply } => {
                reply.send(self.audio_client_prepare_stop(handle, now));
            }
            WasapiClientCommand::CommitStop { handle, now, reply } => {
                reply.send(self.audio_client_commit_stop(handle, now));
            }
            WasapiClientCommand::Reset { handle, reply } => {
                reply.send(self.audio_client_reset(handle));
            }
            WasapiClientCommand::CheckEventEligible { handle, reply } => {
                let res = match self.audio_client_mut(handle) {
                    Ok(c) if !c.initialized => {
                        Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED))
                    }
                    Ok(c) if !c.event_callback => {
                        Err(WasapiCmdError::Hresult(AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED))
                    }
                    Ok(_) => Ok(()),
                    Err(err) => Err(err.into()),
                };
                reply.send(res);
            }
            WasapiClientCommand::CommitEventHandle {
                handle,
                owned,
                updated_pacer,
                reply,
            } => reply.send(self.audio_client_commit_event_handle(
                handle,
                owned,
                updated_pacer.as_ref(),
            )),
            WasapiClientCommand::RenderGetBuffer {
                handle,
                req_frames,
                now,
                reply,
            } => reply.send(self.render_client_get_buffer(handle, req_frames, now)),
            WasapiClientCommand::RenderReleaseBuffer {
                handle,
                written_frames,
                flags,
                now,
                reply,
            } => reply.send(self.render_client_release_buffer(handle, written_frames, flags, now)),
        }
    }

    fn audio_client_initialize(
        &mut self,
        handle: u64,
        spec: AudioClientInitSpec,
    ) -> Result<(), WasapiCmdError> {
        let client = self.audio_client_mut(handle)?;
        if client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_ALREADY_INITIALIZED));
        }
        client.initialized = true;
        client.event_callback = spec.event_callback;
        client.format = spec.format;
        client.encoding = spec.encoding;
        client.block_align = spec.block_align;
        client.buffer_frames = spec.buffer_frames;
        client.resampler = spec.resampler;
        client.render_buffer = Some(spec.render_buffer);
        Ok(())
    }

    fn audio_client_get_render_service(&mut self, handle: u64) -> Result<u64, WasapiCmdError> {
        let &client_id = self
            .audio_client_handles
            .get(&handle)
            .ok_or(AudioError::InvalidHandle)?;
        let Some(client) = self.audio_clients.get(&client_id) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        let rc_handle = self.alloc_handle(ComInterfaceId::AudioRenderClient);
        let Entry::Vacant(vacant) = self.render_client_handles.entry(rc_handle) else {
            return Err(AudioError::Overflow.into());
        };
        let inserted = *vacant.insert_entry(client_id).key();
        if let Some(client) = self.audio_clients.get_mut(&client_id) {
            client.ref_count = client.ref_count.saturating_add(1);
        }
        Ok(inserted)
    }

    fn audio_client_prepare_start(
        &mut self,
        handle: u64,
        now: Instant,
    ) -> Result<StartPrep, WasapiCmdError> {
        if self.shutting_down {
            return Err(WasapiCmdError::Hresult(HRESULT_E_FAIL));
        }
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if client.started {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_STOPPED));
        }
        if client.event_callback && client.event_handle.is_none() {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_EVENTHANDLE_NOT_SET));
        }
        if let Some(ev) = client.event_handle.as_ref().map(Arc::clone) {
            return Ok(StartPrep::NeedsPacer {
                voice_id: client.voice_id,
                event_handle: ev,
                existing_pacer: client.pacer.as_ref().map(Arc::clone),
            });
        }
        client.begin_playback(now);
        Ok(StartPrep::StartedNoEvent {
            voice_id: client.voice_id,
        })
    }

    fn audio_client_commit_start(
        &mut self,
        handle: u64,
        now: Instant,
        pacer: Arc<QuantumPacer>,
    ) -> Result<StartCommit, WasapiCmdError> {
        if self.shutting_down {
            return Err(WasapiCmdError::Hresult(HRESULT_E_FAIL));
        }
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if client.started {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_STOPPED));
        }
        let Some(event_handle) = client.event_handle.as_ref().map(Arc::clone) else {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_EVENTHANDLE_NOT_SET));
        };
        let (active_pacer, extra_pacer) = if let Some(existing) = client.pacer.as_ref() {
            let extra = (!Arc::ptr_eq(existing, &pacer)).then_some(pacer);
            (Arc::clone(existing), extra)
        } else {
            let installed = Arc::clone(&pacer);
            client.pacer = Some(pacer);
            (installed, None)
        };
        client.begin_playback(now);
        Ok(StartCommit {
            active_pacer,
            event_handle,
            extra_pacer,
            was_started: false,
        })
    }

    fn audio_client_prepare_stop(
        &mut self,
        handle: u64,
        now: Instant,
    ) -> Result<StopPrep, WasapiCmdError> {
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if !client.started {
            return Err(WasapiCmdError::Hresult(HRESULT_S_FALSE));
        }
        if let Some(pacer) = client.pacer.as_ref() {
            return Ok(StopPrep::NeedsPacerStop(Arc::clone(pacer)));
        }
        client.advance_playback(now);
        client.started = false;
        client.last_drain_at = None;
        Ok(StopPrep::StoppedNoEvent {
            voice_id: client.voice_id,
        })
    }

    fn audio_client_commit_stop(
        &mut self,
        handle: u64,
        now: Instant,
    ) -> Result<(), WasapiCmdError> {
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if client.started {
            client.advance_playback(now);
            client.started = false;
            client.last_drain_at = None;
        }
        Ok(())
    }

    fn audio_client_reset(&mut self, handle: u64) -> Result<u64, WasapiCmdError> {
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if client.started {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_STOPPED));
        }
        client.locked_frames = None;
        client.buffered_frames = 0;
        client.last_drain_at = None;
        if let Some(resampler) = client.resampler.as_mut() {
            resampler.reset();
        }
        Ok(client.voice_id)
    }

    fn audio_client_commit_event_handle(
        &mut self,
        handle: u64,
        owned: Arc<OwnedEventHandle>,
        updated_pacer: Option<&Arc<QuantumPacer>>,
    ) -> Result<EventHandleCommit, WasapiCmdError> {
        let client = self.audio_client_mut(handle)?;
        if !client.initialized {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        }
        if !client.event_callback {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED));
        }
        if let Some(pacer) = client.pacer.as_ref()
            && updated_pacer.is_none_or(|updated| !Arc::ptr_eq(updated, pacer))
        {
            return Ok(EventHandleCommit::UpdatePacer(Arc::clone(pacer)));
        }
        let previous = client.event_handle.replace(owned);
        Ok(EventHandleCommit::Committed { previous })
    }

    fn render_client_get_buffer(
        &mut self,
        handle: u64,
        req_frames: u32,
        now: Instant,
    ) -> Result<u64, WasapiCmdError> {
        let client = self.render_client_mut(handle)?;
        if client.locked_frames.is_some() {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_OUT_OF_ORDER));
        }
        let Some(buf_addr) = client
            .render_buffer
            .as_ref()
            .map(uvr_guest_mem::GuestBuffer::addr)
        else {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_NOT_INITIALIZED));
        };
        if req_frames == 0 {
            return Ok(0);
        }
        let padding = client.current_padding(now);
        let available = client.buffer_frames.saturating_sub(padding);
        if req_frames > available {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_BUFFER_TOO_LARGE));
        }
        client.locked_frames = Some(req_frames);
        Ok(buf_addr)
    }

    fn render_client_release_buffer(
        &mut self,
        handle: u64,
        written_frames: u32,
        flags: u32,
        now: Instant,
    ) -> Result<Option<(u64, Vec<f32>)>, WasapiCmdError> {
        let client = self.render_client_mut(handle)?;
        let Some(requested) = client.locked_frames else {
            if written_frames == 0 {
                return Ok(None);
            }
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_OUT_OF_ORDER));
        };
        if written_frames > requested {
            return Err(WasapiCmdError::Hresult(AUDCLNT_E_INVALID_SIZE));
        }
        client.locked_frames = None;
        if written_frames == 0 {
            if client.pacer.is_some() {
                return Ok(Some((client.voice_id, Vec::new())));
            }
            return Ok(None);
        }
        let Ok(frame_count_usize) = usize::try_from(written_frames) else {
            return Err(AudioError::Overflow.into());
        };
        let stereo_at_client_rate = if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 {
            let Some(sample_count) = frame_count_usize.checked_mul(usize::from(OUTPUT_CHANNELS))
            else {
                return Err(AudioError::Overflow.into());
            };
            vec![0.0f32; sample_count]
        } else {
            let Some(byte_len) = frame_count_usize.checked_mul(usize::from(client.block_align))
            else {
                return Err(AudioError::Overflow.into());
            };
            let Some(raw) = client
                .render_buffer
                .as_ref()
                .and_then(|buf| buf.read_at(0, byte_len))
            else {
                return Err(AudioError::Overflow.into());
            };
            decode_client_bytes_to_stereo(&raw, client.format, client.encoding).map_err(|err| {
                eprintln!("uvr-hle-audio: WASAPI format conversion failed: {err}");
                WasapiCmdError::Hresult(HRESULT_E_FAIL)
            })?
        };
        let src_rate_hz = client.format.sample_rate_hz;
        let stereo_48k = match client.resampler.as_mut() {
            Some(resampler) => {
                resample_stereo_packet(resampler, &stereo_at_client_rate, src_rate_hz)
            }
            None => stereo_at_client_rate,
        };
        client.record_written_frames(now, written_frames);
        Ok(Some((client.voice_id, stereo_48k)))
    }
}
