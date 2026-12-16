// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::{arg_u32_at, read_bytes, write_aligned, write_bytes};
use uvr_runtime_core::{AudioBackend, AudioBuffer, ComCallOutcome};

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult, com_not_impl};
use crate::xaudio2_abi::{XAUDIO2_BUFFER_WIRE_SIZE, XAudio2Buffer, XAudio2VoiceState};
use crate::xaudio2_state::QueuedAudioBuffer;
use crate::xaudio2_voices::VoiceKind;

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
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let Some(voice) = tables.source_voices.get_mut(&handle) else {
            return com_error(&AudioError::InvalidHandle);
        };
        voice.frequency_ratio = f32::from_bits(bits);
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
        // SAFETY: `write_aligned` verifies non-null, alignment, and bounds; caller owns `float*`.
        match unsafe { write_aligned(out_ptr, ratio) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn source_set_started(&self, handle: u64, started: bool) -> ComCallOutcome {
        let now = Instant::now();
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
            if voice.started && engine_running {
                voice.started_at = Some(now);
            }
        }
        if let Err(err) = self.inner.sink.flush() {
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
        if let Some(front) = voice.queued_buffers.front_mut() {
            front.loop_count = 0;
        }
        com_hresult(HRESULT_S_OK)
    }

    fn source_get_state(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(0);
        };
        let now = Instant::now();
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
                let Some(voice) = tables.source_voices.get_mut(&handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                voice.advance_clock(now, engine_running);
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
        let bytes = state.to_le_bytes();
        // SAFETY: `write_bytes::<20>` verifies non-null and bounds for packed `XAUDIO2_VOICE_STATE`
        // and writes strictly 20 bytes so guest memory past the struct is never overwritten.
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
        voice.common.sample_rate = rate;
        voice.format.sample_rate_hz = rate;
        com_hresult(HRESULT_S_OK)
    }

    fn submit_source_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&buf_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        // SAFETY: Unavoidable across the COM FFI boundary because `pBuffer` arrives as a packed
        // 44-byte `XAUDIO2_BUFFER` pointer. `read_bytes::<44>` verifies non-null and bounds.
        let raw_buf = match unsafe { read_bytes::<XAUDIO2_BUFFER_WIRE_SIZE>(buf_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let xbuf = XAudio2Buffer::from_le_bytes(raw_buf);
        let now = Instant::now();
        let (format, frames) = {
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
            if voice.queued_buffers.try_reserve(1).is_err() {
                return com_error(&AudioError::OutOfMemory);
            }
            let queued = QueuedAudioBuffer::from_xaudio2_buffer(xbuf, voice.bytes_per_frame());
            let frames = u32::try_from(queued.total_frames.min(u64::from(u32::MAX)))
                .map_err(|_| AudioError::Overflow);
            let frames = match frames {
                Ok(n) => n,
                Err(err) => return com_error(&err),
            };
            voice.queued_buffers.push_back(queued);
            if voice.started && engine_running && voice.started_at.is_none() {
                voice.started_at = Some(now);
            }
            (voice.format, frames)
        };
        if let Err(err) = self.inner.sink.submit_buffer(AudioBuffer {
            format,
            frames,
            samples: Vec::new(),
        }) {
            eprintln!("uvr-hle-audio: audio backend submit failed: {err}");
        }
        com_hresult(HRESULT_S_OK)
    }
}
