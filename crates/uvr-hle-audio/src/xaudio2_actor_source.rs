// SPDX-License-Identifier: MIT

use std::time::Instant;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2_abi::{XAUDIO2_VOICE_NOPITCH, XAudio2Buffer, XAudio2VoiceState};
use crate::xaudio2_actor::{RenderedChunks, VoiceCmdError, XAudio2Actor, XAudio2SourceCommand};
use crate::xaudio2_mixer::{QueuedAudioBuffer, pump_affected_voices};
use crate::xaudio2_state::SourceCodec;
use crate::xaudio2_voices::VoiceKind;

impl XAudio2Actor {
    pub(crate) fn handle_source_command(&mut self, command: XAudio2SourceCommand) {
        match command {
            XAudio2SourceCommand::SetFrequencyRatio {
                handle,
                ratio,
                now,
                reply,
            } => reply.send(self.source_set_frequency_ratio(handle, ratio, now)),
            XAudio2SourceCommand::GetFrequencyRatio { handle, reply } => {
                let res = self
                    .tables
                    .source_voices
                    .get(&handle)
                    .map(|v| v.frequency_ratio)
                    .ok_or(AudioError::InvalidHandle);
                reply.send(res);
            }
            XAudio2SourceCommand::SetStarted {
                handle,
                started,
                now,
                reply,
            } => reply.send(self.source_set_started(handle, started, now)),
            XAudio2SourceCommand::Flush { handle, now, reply } => {
                reply.send(self.source_flush(handle, now));
            }
            XAudio2SourceCommand::Discontinuity { handle, reply } => {
                let res = match self.tables.source_voices.get_mut(&handle) {
                    Some(voice) => {
                        if let Some(last) = voice.queued_buffers.back_mut() {
                            last.end_of_stream = true;
                        }
                        Ok(())
                    }
                    None => Err(AudioError::InvalidHandle),
                };
                reply.send(res);
            }
            XAudio2SourceCommand::ExitLoop { handle, now, reply } => {
                reply.send(self.source_exit_loop(handle, now));
            }
            XAudio2SourceCommand::GetState { handle, now, reply } => {
                reply.send(self.source_get_state(handle, now));
            }
            XAudio2SourceCommand::SetSampleRate {
                handle,
                rate,
                now,
                reply,
            } => reply.send(self.source_set_sample_rate(handle, rate, now)),
            XAudio2SourceCommand::SubmitBuffer {
                handle,
                xbuf,
                raw_audio,
                now,
                reply,
            } => reply.send(self.source_submit_buffer(handle, xbuf, &raw_audio, now)),
        }
    }

    fn source_set_frequency_ratio(
        &mut self,
        handle: u64,
        ratio: f32,
        now: Instant,
    ) -> Result<Vec<(u64, Vec<f32>)>, VoiceCmdError> {
        let Some((creation_flags, max_ratio)) = self
            .tables
            .source_voices
            .get(&handle)
            .map(|v| (v.common.creation_flags, v.max_frequency_ratio))
        else {
            return Err(AudioError::InvalidHandle.into());
        };
        if (creation_flags & XAUDIO2_VOICE_NOPITCH) != 0 {
            return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
        }
        if ratio > max_ratio {
            return Err(VoiceCmdError::Hresult(HRESULT_E_INVALIDARG));
        }
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            VoiceKind::Source,
            handle,
            now,
            &mut rendered,
        );
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle.into());
        };
        voice.frequency_ratio = ratio;
        Ok(rendered)
    }

    fn source_set_started(
        &mut self,
        handle: u64,
        started: bool,
        now: Instant,
    ) -> Result<(), AudioError> {
        let Some(engine_handle) = self
            .tables
            .source_voices
            .get(&handle)
            .map(|v| v.common.engine_handle)
        else {
            return Err(AudioError::InvalidHandle);
        };
        let engine_running = self.tables.is_engine_running(engine_handle);
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        voice.advance_clock(now, engine_running);
        voice.started = started;
        voice.started_at = if started && engine_running {
            Some(now)
        } else {
            None
        };
        Ok(())
    }

    fn source_flush(&mut self, handle: u64, now: Instant) -> Result<(), AudioError> {
        let Some(engine_handle) = self
            .tables
            .source_voices
            .get(&handle)
            .map(|v| v.common.engine_handle)
        else {
            return Err(AudioError::InvalidHandle);
        };
        let engine_running = self.tables.is_engine_running(engine_handle);
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        voice.advance_clock(now, engine_running);
        voice.queued_buffers.clear();
        voice.phase_q32 = 0;
        voice.common.filter_state.reset();
        if let Some(sends) = &mut voice.common.sends {
            for send in sends {
                send.filter_state.reset();
            }
        }
        if let SourceCodec::Xma2(decoder) = &mut voice.codec {
            decoder.reset();
        }
        if voice.started && engine_running {
            voice.started_at = Some(now);
        }
        Ok(())
    }

    fn source_exit_loop(
        &mut self,
        handle: u64,
        now: Instant,
    ) -> Result<Vec<(u64, Vec<f32>)>, AudioError> {
        if !self.tables.source_voices.contains_key(&handle) {
            return Err(AudioError::InvalidHandle);
        }
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            VoiceKind::Source,
            handle,
            now,
            &mut rendered,
        );
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        if let Some(front) = voice.queued_buffers.front_mut() {
            front.loops_remaining = 0;
        }
        Ok(rendered)
    }

    fn source_get_state(
        &mut self,
        handle: u64,
        now: Instant,
    ) -> Result<(XAudio2VoiceState, RenderedChunks), AudioError> {
        if !self.tables.source_voices.contains_key(&handle) {
            return Err(AudioError::InvalidHandle);
        }
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            VoiceKind::Source,
            handle,
            now,
            &mut rendered,
        );
        let Some(voice) = self.tables.source_voices.get(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let buffers_queued =
            u32::try_from(voice.queued_buffers.len()).map_err(|_| AudioError::Overflow)?;
        Ok((
            XAudio2VoiceState {
                current_buffer_context: voice.queued_buffers.front().map_or(0, |b| b.context),
                buffers_queued,
                samples_played: voice.completed_samples,
            },
            rendered,
        ))
    }

    fn source_set_sample_rate(
        &mut self,
        handle: u64,
        rate: u32,
        now: Instant,
    ) -> Result<Vec<(u64, Vec<f32>)>, AudioError> {
        if !self.tables.source_voices.contains_key(&handle) {
            return Err(AudioError::InvalidHandle);
        }
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            VoiceKind::Source,
            handle,
            now,
            &mut rendered,
        );
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        voice.common.sample_rate = rate;
        voice.format.sample_rate_hz = rate;
        Ok(rendered)
    }

    fn source_submit_buffer(
        &mut self,
        handle: u64,
        xbuf: XAudio2Buffer,
        raw_audio: &[u8],
        now: Instant,
    ) -> Result<(bool, RenderedChunks), AudioError> {
        let Some(engine_handle) = self
            .tables
            .source_voices
            .get(&handle)
            .map(|v| v.common.engine_handle)
        else {
            return Err(AudioError::InvalidHandle);
        };
        let engine_running = self.tables.is_engine_running(engine_handle);
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            VoiceKind::Source,
            handle,
            now,
            &mut rendered,
        );
        let Some(voice) = self.tables.source_voices.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        voice
            .queued_buffers
            .try_reserve(1)
            .map_err(|_| AudioError::OutOfMemory)?;
        let src_channels = voice.format.channels;
        let decoded = if raw_audio.is_empty() {
            Vec::new()
        } else {
            voice.codec.decode_to_f32(raw_audio, src_channels)?
        };
        let queued = QueuedAudioBuffer::from_decoded(xbuf, decoded, src_channels);
        voice.queued_buffers.push_back(queued);
        if voice.started && engine_running && voice.started_at.is_none() {
            voice.started_at = Some(now);
        }
        Ok((voice.started && engine_running, rendered))
    }
}
