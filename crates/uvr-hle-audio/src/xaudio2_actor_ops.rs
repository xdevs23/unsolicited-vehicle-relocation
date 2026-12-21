// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::AudioFormat;

use crate::error::{AudioError, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2::XAudio2Interface;
use crate::xaudio2_abi::XAudio2VoiceDetails;
use crate::xaudio2_actor::{VoiceCmdError, XAudio2Actor, XAudio2VoiceCommand};
use crate::xaudio2_graph::{has_live_sender_to, max_destination_voices, validate_and_build_sends};
use crate::xaudio2_mixer::pump_affected_voices;
use crate::xaudio2_state::{
    EngineState, MasteringVoiceState, SourceCodec, SourceVoiceState, SubmixVoiceState,
    VoiceCommonState,
};
use crate::xaudio2_submix::read_send_list;
use crate::xaudio2_voices::{VoiceKind, channel_mask_for_channels, common_mut, common_ref};

impl XAudio2Actor {
    pub(crate) fn create_engine(&mut self) -> Result<u64, AudioError> {
        let handle = self.alloc_handle(ComInterfaceId::XAudio2);
        let Entry::Vacant(vacant) = self.tables.engines.entry(handle) else {
            return Err(AudioError::Overflow);
        };
        Ok(*vacant.insert_entry(EngineState { running: true }).key())
    }

    pub(crate) fn create_mastering_voice(
        &mut self,
        engine_handle: u64,
        common: VoiceCommonState,
    ) -> Result<u64, AudioError> {
        if !self.tables.engines.contains_key(&engine_handle) {
            return Err(AudioError::InvalidHandle);
        }
        let handle = self.alloc_handle(ComInterfaceId::XAudio2MasteringVoice);
        let Entry::Vacant(vacant) = self.tables.mastering_voices.entry(handle) else {
            return Err(AudioError::Overflow);
        };
        Ok(*vacant.insert_entry(MasteringVoiceState { common }).key())
    }

    pub(crate) fn create_submix_voice(
        &mut self,
        engine_handle: u64,
        mut common: VoiceCommonState,
        processing_stage: u32,
        send_list_ptr: u64,
    ) -> Result<u64, VoiceCmdError> {
        if !self.tables.engines.contains_key(&engine_handle) {
            return Err(AudioError::InvalidHandle.into());
        }
        let max_sends = max_destination_voices(&self.tables, engine_handle);
        let raw_sends = read_send_list(send_list_ptr, max_sends).map_err(VoiceCmdError::Hresult)?;
        common.sends = validate_and_build_sends(
            &self.tables,
            engine_handle,
            None,
            Some(processing_stage),
            raw_sends,
        )
        .map_err(VoiceCmdError::Hresult)?;
        let handle = self.alloc_handle(ComInterfaceId::XAudio2SubmixVoice);
        let Entry::Vacant(vacant) = self.tables.submix_voices.entry(handle) else {
            return Err(AudioError::Overflow.into());
        };
        Ok(*vacant
            .insert_entry(SubmixVoiceState {
                common,
                processing_stage,
                last_pumped_at: None,
            })
            .key())
    }

    pub(crate) fn create_source_voice(
        &mut self,
        engine_handle: u64,
        mut common: VoiceCommonState,
        format: AudioFormat,
        codec: SourceCodec,
        max_frequency_ratio: f32,
        send_list_ptr: u64,
    ) -> Result<u64, VoiceCmdError> {
        if !self.tables.engines.contains_key(&engine_handle) {
            return Err(AudioError::InvalidHandle.into());
        }
        let max_sends = max_destination_voices(&self.tables, engine_handle);
        let raw_sends = read_send_list(send_list_ptr, max_sends).map_err(VoiceCmdError::Hresult)?;
        common.sends = validate_and_build_sends(&self.tables, engine_handle, None, None, raw_sends)
            .map_err(VoiceCmdError::Hresult)?;
        let handle = self.alloc_handle(ComInterfaceId::XAudio2SourceVoice);
        let Entry::Vacant(vacant) = self.tables.source_voices.entry(handle) else {
            return Err(AudioError::Overflow.into());
        };
        Ok(*vacant
            .insert_entry(SourceVoiceState {
                common,
                format,
                codec,
                started: false,
                started_at: None,
                completed_samples: 0,
                queued_buffers: VecDeque::new(),
                frequency_ratio: 1.0_f32.min(max_frequency_ratio),
                max_frequency_ratio,
                phase_q32: 0,
            })
            .key())
    }

    pub(crate) fn set_engine_running(
        &mut self,
        handle: u64,
        running: bool,
        now: Instant,
    ) -> Result<Vec<u64>, AudioError> {
        let Some(engine) = self.tables.engines.get_mut(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let was_running = engine.running;
        engine.running = running;
        let mut stopped_voices = Vec::new();
        for (&voice_id, voice) in &mut self.tables.source_voices {
            if voice.common.engine_handle != handle {
                continue;
            }
            if was_running && !running {
                voice.advance_clock(now, true);
                voice.started_at = None;
                stopped_voices.push(voice_id);
            } else if !was_running && running && voice.started {
                voice.started_at = Some(now);
            }
        }
        Ok(stopped_voices)
    }

    pub(crate) fn get_performance_data(&self, handle: u64) -> Result<(u32, u32, u32), AudioError> {
        let Some(engine) = self.tables.engines.get(&handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let owned_total = self
            .tables
            .source_voices
            .values()
            .filter(|v| v.common.engine_handle == handle)
            .count();
        let (owned_active, owned_submix) = if engine.running {
            let active_sources = self
                .tables
                .source_voices
                .values()
                .filter(|v| v.common.engine_handle == handle && v.started)
                .count();
            let active_submixes = self
                .tables
                .submix_voices
                .values()
                .filter(|v| v.common.engine_handle == handle)
                .count();
            (active_sources, active_submixes)
        } else {
            (0, 0)
        };
        let (Ok(total_u32), Ok(active_u32), Ok(submix_u32)) = (
            u32::try_from(owned_total),
            u32::try_from(owned_active),
            u32::try_from(owned_submix),
        ) else {
            return Err(AudioError::Overflow);
        };
        Ok((active_u32, total_u32, submix_u32))
    }

    pub(crate) fn release_com(&mut self, iface: XAudio2Interface, handle: u64) {
        match iface {
            XAudio2Interface::Engine => self.tables.engines.retain(|&id, _| id != handle),
            XAudio2Interface::MasteringVoice => {
                if has_live_sender_to(&self.tables, handle) {
                    eprintln!(
                        "uvr-hle-audio: refusing DestroyVoice on mastering voice {handle:#x} with live senders ({XAUDIO2_E_INVALID_CALL:#x})"
                    );
                    return;
                }
                self.tables.mastering_voices.retain(|&id, _| id != handle);
                self.tables.remove_dest_references(handle);
            }
            XAudio2Interface::SubmixVoice => {
                if has_live_sender_to(&self.tables, handle) {
                    eprintln!(
                        "uvr-hle-audio: refusing DestroyVoice on submix voice {handle:#x} with live senders ({XAUDIO2_E_INVALID_CALL:#x})"
                    );
                    return;
                }
                self.tables.submix_voices.retain(|&id, _| id != handle);
                self.tables.remove_dest_references(handle);
            }
            XAudio2Interface::SourceVoice => {
                self.tables.source_voices.retain(|&id, _| id != handle);
            }
        }
    }

    pub(crate) fn handle_voice_command(&mut self, command: XAudio2VoiceCommand) {
        match command {
            XAudio2VoiceCommand::Exists {
                kind,
                handle,
                reply,
            } => {
                reply.send(common_ref(&self.tables, kind, handle).is_some());
            }
            XAudio2VoiceCommand::Details {
                kind,
                handle,
                reply,
            } => {
                let res = common_ref(&self.tables, kind, handle)
                    .map(|voice| XAudio2VoiceDetails {
                        creation_flags: voice.creation_flags,
                        active_flags: 0,
                        input_channels: voice.channels,
                        input_sample_rate: voice.sample_rate,
                    })
                    .ok_or(AudioError::InvalidHandle);
                reply.send(res);
            }
            XAudio2VoiceCommand::SetVolume {
                kind,
                handle,
                volume,
                now,
                reply,
            } => {
                let mut rendered = Vec::new();
                pump_affected_voices(&mut self.tables, kind, handle, now, &mut rendered);
                let res = match common_mut(&mut self.tables, kind, handle) {
                    Some(voice) => {
                        voice.volume = volume;
                        Ok(rendered)
                    }
                    None => Err(AudioError::InvalidHandle),
                };
                reply.send(res);
            }
            XAudio2VoiceCommand::GetVolume {
                kind,
                handle,
                reply,
            } => {
                let res = common_ref(&self.tables, kind, handle)
                    .map(|v| v.volume)
                    .ok_or(AudioError::InvalidHandle);
                reply.send(res);
            }
            XAudio2VoiceCommand::SetChannelVolumes {
                kind,
                handle,
                volumes,
                now,
                reply,
            } => {
                let mut rendered = Vec::new();
                pump_affected_voices(&mut self.tables, kind, handle, now, &mut rendered);
                let res = match common_mut(&mut self.tables, kind, handle) {
                    Some(voice) => {
                        voice.channel_volumes = volumes;
                        Ok(rendered)
                    }
                    None => Err(AudioError::InvalidHandle),
                };
                reply.send(res);
            }
            XAudio2VoiceCommand::GetChannelVolumes {
                kind,
                handle,
                count,
                reply,
            } => {
                reply.send(self.voice_get_channel_volumes(kind, handle, count));
            }
            XAudio2VoiceCommand::MasteringChannelMask { handle, reply } => {
                let res = self
                    .tables
                    .mastering_voices
                    .get(&handle)
                    .map(|v| channel_mask_for_channels(v.common.channels))
                    .ok_or(AudioError::InvalidHandle);
                reply.send(res);
            }
        }
    }

    fn voice_get_channel_volumes(
        &self,
        kind: VoiceKind,
        handle: u64,
        count: usize,
    ) -> Result<Vec<f32>, AudioError> {
        let Some(voice) = common_ref(&self.tables, kind, handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| AudioError::OutOfMemory)?;
        for idx in 0..count {
            let level = voice.channel_volumes.get(idx).copied().unwrap_or(1.0);
            out.push(level);
        }
        Ok(out)
    }
}
