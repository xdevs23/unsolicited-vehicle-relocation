// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::{arg_u32_at, read_bytes, read_slice, write_aligned, write_bytes};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult, com_not_impl};
use crate::xaudio2_abi::{XAUDIO2_BUFFER_WIRE_SIZE, XAudio2Buffer, XAudio2VoiceState};
use crate::xaudio2_mixer::{QueuedAudioBuffer, advance_voice_at};
use crate::xaudio2_state::SourceCodec;
use crate::xaudio2_voices::VoiceKind;

const MAX_XAUDIO2_BUFFER_BYTES: usize = 64 * 1024 * 1024;

impl XAudio2Module {
    pub(crate) fn invoke_source_voice(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0..=17 => self.invoke_voice_base(VoiceKind::Source, handle, slot, args),
            19 | 20 => self.source_set_started(handle, slot == 19),
            21 => self.submit_source_buffer(handle, args),
            22 => self.source_flush(handle),
            23 => self.source_discontinuity(handle),
            24 => self.source_exit_loop(handle),
            25 => self.source_get_state(handle, args),
            26 => self.source_set_frequency_ratio(handle, args),
            27 => self.source_get_frequency_ratio(handle, args),
            28 => self.source_set_sample_rate(handle, args),
            _ => com_not_impl(),
        }
    }

    fn source_set_frequency_ratio(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(bits) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            advance_voice_at(
                voice,
                now,
                engine_running,
                master_gain,
                master_handle,
                &mut rendered,
            );
            voice.frequency_ratio = f32::from_bits(bits);
        }
        if !rendered.is_empty() {
            self.inner.submit_rendered(&[(handle, rendered)]);
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_get_frequency_ratio(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(0);
        };
        let ratio = match self.inner.lock_tables() {
            Ok(tables) => match tables.source_voices.get(&handle) {
                Some(voice) => voice.frequency_ratio,
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        // SAFETY: `write_aligned` verifies non-null, alignment, and non-overflowing bounds; caller owns `float*`.
        match unsafe { write_aligned(out_ptr, ratio) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn source_set_started(&self, handle: u64, started: bool) -> ComCallOutcome {
        let now = Instant::now();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            voice.advance_clock(now, engine_running);
            voice.started = started;
            voice.started_at = if started && engine_running {
                Some(now)
            } else {
                None
            };
        }
        if started {
            self.inner.notify_mixer();
        } else if let Err(err) = self.inner.backend().remove_voice(handle) {
            eprintln!("uvr-hle-audio: audio backend stop failed: {err}");
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_flush(&self, handle: u64) -> ComCallOutcome {
        let now = Instant::now();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            voice.advance_clock(now, engine_running);
            voice.queued_buffers.clear();
            voice.phase_q32 = 0;
            voice.common.filter_state.reset();
            voice.common.output_filter_state.reset();
            if let SourceCodec::Xma2(decoder) = &mut voice.codec {
                decoder.reset();
            }
            if voice.started && engine_running {
                voice.started_at = Some(now);
            }
        }
        if let Err(err) = self.inner.backend().remove_voice(handle) {
            eprintln!("uvr-hle-audio: audio backend flush failed: {err}");
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_discontinuity(&self, handle: u64) -> ComCallOutcome {
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let Some(voice) = tables.source_voices.get_mut(&handle) else {
            return com_error(&AudioError::InvalidHandle);
        };
        if let Some(last) = voice.queued_buffers.back_mut() {
            last.end_of_stream = true;
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_exit_loop(&self, handle: u64) -> ComCallOutcome {
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            advance_voice_at(
                voice,
                now,
                engine_running,
                master_gain,
                master_handle,
                &mut rendered,
            );
            if let Some(front) = voice.queued_buffers.front_mut() {
                front.loops_remaining = 0;
            }
        }
        if !rendered.is_empty() {
            self.inner.submit_rendered(&[(handle, rendered)]);
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_get_state(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(0);
        };
        let now = Instant::now();
        let mut rendered = Vec::new();
        let state = match self.inner.lock_tables() {
            Ok(mut tables) => {
                let Some(engine_handle) = tables
                    .source_voices
                    .get(&handle)
                    .map(|v| v.common.engine_handle)
                else {
                    return com_error(&AudioError::InvalidHandle);
                };
                let engine_running = tables.is_engine_running(engine_handle);
                let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
                let Some(voice) = tables.source_voices.get_mut(&handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                advance_voice_at(
                    voice,
                    now,
                    engine_running,
                    master_gain,
                    master_handle,
                    &mut rendered,
                );
                let Ok(buffers_queued) = u32::try_from(voice.queued_buffers.len()) else {
                    return com_error(&AudioError::Overflow);
                };
                XAudio2VoiceState {
                    current_buffer_context: voice.queued_buffers.front().map_or(0, |b| b.context),
                    buffers_queued,
                    samples_played: voice.completed_samples,
                }
            }
            Err(err) => return com_error(&err),
        };
        if !rendered.is_empty() {
            self.inner.submit_rendered(&[(handle, rendered)]);
        }
        let bytes = state.to_le_bytes();
        // SAFETY: `write_bytes::<20>` verifies non-null and non-overflowing bounds; caller owns
        // packed 20-byte `XAUDIO2_VOICE_STATE` storage.
        match unsafe { write_bytes(out_ptr, &bytes) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn source_set_sample_rate(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(rate) = arg_u32_at(args, 0) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if rate == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            advance_voice_at(
                voice,
                now,
                engine_running,
                master_gain,
                master_handle,
                &mut rendered,
            );
            voice.common.sample_rate = rate;
            voice.format.sample_rate_hz = rate;
        }
        if !rendered.is_empty() {
            self.inner.submit_rendered(&[(handle, rendered)]);
        }
        com_hresult(HRESULT_S_OK)
    }

    fn submit_source_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&buf_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        // SAFETY: Unavoidable across the COM FFI boundary because `pBuffer` arrives as a packed
        // 44-byte `XAUDIO2_BUFFER` pointer; `read_bytes::<44>` checks non-null and non-overflowing
        // bounds, and the caller guarantees readable `XAUDIO2_BUFFER` storage.
        let raw_buf = match unsafe { read_bytes::<XAUDIO2_BUFFER_WIRE_SIZE>(buf_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let xbuf = XAudio2Buffer::from_le_bytes(raw_buf);
        let raw_audio = match read_guest_audio_bytes(xbuf) {
            Ok(bytes) => bytes,
            Err(err) => return com_error(&err),
        };

        let now = Instant::now();
        let mut rendered = Vec::new();
        let should_notify = {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine_handle) = tables
                .source_voices
                .get(&handle)
                .map(|v| v.common.engine_handle)
            else {
                return com_error(&AudioError::InvalidHandle);
            };
            let engine_running = tables.is_engine_running(engine_handle);
            let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
            let Some(voice) = tables.source_voices.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            advance_voice_at(
                voice,
                now,
                engine_running,
                master_gain,
                master_handle,
                &mut rendered,
            );
            if voice.queued_buffers.try_reserve(1).is_err() {
                return com_error(&AudioError::OutOfMemory);
            }
            let src_channels = voice.format.channels;
            let decoded = if raw_audio.is_empty() {
                Vec::new()
            } else {
                match voice.codec.decode_to_f32(&raw_audio, src_channels) {
                    Ok(samples) => samples,
                    Err(err) => return com_error(&err),
                }
            };
            let queued = QueuedAudioBuffer::from_decoded(xbuf, decoded, src_channels);
            voice.queued_buffers.push_back(queued);
            if voice.started && engine_running && voice.started_at.is_none() {
                voice.started_at = Some(now);
            }
            voice.started && engine_running
        };
        if !rendered.is_empty() {
            self.inner.submit_rendered(&[(handle, rendered)]);
        }
        if should_notify {
            self.inner.notify_mixer();
        }
        com_hresult(HRESULT_S_OK)
    }
}

fn read_guest_audio_bytes(xbuf: XAudio2Buffer) -> Result<Vec<u8>, AudioError> {
    let byte_len = match usize::try_from(xbuf.audio_bytes) {
        Ok(len) if len <= MAX_XAUDIO2_BUFFER_BYTES => len,
        Ok(_) => return Err(AudioError::InvalidArgument),
        Err(_) => return Err(AudioError::Overflow),
    };
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if xbuf.audio_data == 0 {
        return Err(AudioError::NullPointer);
    }
    // SAFETY: `xbuf.audio_data` is non-null and `byte_len <= MAX_XAUDIO2_BUFFER_BYTES`;
    // `read_slice` checks non-null, `isize::MAX`, and non-overflowing address range, and the guest
    // caller guarantees `[audio_data, audio_data + audio_bytes)` is readable per
    // `IXAudio2SourceVoice::SubmitSourceBuffer`.
    unsafe { read_slice(xbuf.audio_data, byte_len) }.map_err(AudioError::from)
}
