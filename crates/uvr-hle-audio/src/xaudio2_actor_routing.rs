// SPDX-License-Identifier: MIT

use std::time::Instant;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2_abi::{XAUDIO2_VOICE_USEFILTER, XAudio2FilterParameters};
use crate::xaudio2_actor::{VoiceCmdError, XAudio2Actor, XAudio2RoutingCommand};
use crate::xaudio2_graph::{
    apply_voice_sends, has_live_sender_to, max_destination_voices, validate_and_build_sends,
};
use crate::xaudio2_mixer::pump_affected_voices;
use crate::xaudio2_submix::read_send_list;
use crate::xaudio2_voice_filter::resolve_send_filter_index;
use crate::xaudio2_voices::{VoiceKind, common_mut, common_ref, resolve_matrix_target};

struct MatrixUpdate {
    kind: VoiceKind,
    handle: u64,
    dest_key: u64,
    src_ch: u32,
    dst_ch: u32,
    matrix: Vec<f32>,
    now: Instant,
}

impl XAudio2Actor {
    pub(crate) fn handle_routing_command(&mut self, command: XAudio2RoutingCommand) {
        match command {
            XAudio2RoutingCommand::SetOutputMatrix {
                kind,
                handle,
                dest_key,
                src_ch,
                dst_ch,
                matrix,
                now,
                reply,
            } => {
                let update = MatrixUpdate {
                    kind,
                    handle,
                    dest_key,
                    src_ch,
                    dst_ch,
                    matrix,
                    now,
                };
                reply.send(self.voice_set_output_matrix(update));
            }
            XAudio2RoutingCommand::GetOutputMatrix {
                kind,
                handle,
                dest_key,
                src_ch,
                dst_ch,
                elem_count,
                reply,
            } => {
                reply.send(
                    self.voice_get_output_matrix(
                        kind, handle, dest_key, src_ch, dst_ch, elem_count,
                    ),
                );
            }
            XAudio2RoutingCommand::SetOutputVoices {
                kind,
                handle,
                send_list_ptr,
                now,
                reply,
            } => {
                reply.send(self.voice_set_output_voices(kind, handle, send_list_ptr, now));
            }
            XAudio2RoutingCommand::SetFilter {
                kind,
                handle,
                is_output,
                dest_key,
                params,
                now,
                reply,
            } => {
                reply.send(self.voice_set_filter(kind, handle, is_output, dest_key, params, now));
            }
            XAudio2RoutingCommand::GetFilter {
                kind,
                handle,
                is_output,
                dest_key,
                reply,
            } => {
                reply.send(self.voice_get_filter(kind, handle, is_output, dest_key));
            }
            XAudio2RoutingCommand::DestroyDestVoice {
                is_mastering,
                handle,
                reply,
            } => {
                reply.send(self.destroy_dest_voice(is_mastering, handle));
            }
        }
    }

    fn voice_set_output_matrix(
        &mut self,
        update: MatrixUpdate,
    ) -> Result<Vec<(u64, Vec<f32>)>, VoiceCmdError> {
        let resolved_dest = {
            let Some(voice) = common_ref(&self.tables, update.kind, update.handle) else {
                return Err(AudioError::InvalidHandle.into());
            };
            if update.src_ch != voice.channels {
                return Err(VoiceCmdError::Hresult(HRESULT_E_INVALIDARG));
            }
            let Some((dest_handle, dest_channels)) =
                resolve_matrix_target(&self.tables, voice, update.dest_key)
            else {
                return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
            };
            if update.dst_ch != dest_channels {
                return Err(VoiceCmdError::Hresult(HRESULT_E_INVALIDARG));
            }
            dest_handle
        };
        let mut rendered = Vec::new();
        pump_affected_voices(
            &mut self.tables,
            update.kind,
            update.handle,
            update.now,
            &mut rendered,
        );
        let Some(voice) = common_mut(&mut self.tables, update.kind, update.handle) else {
            return Err(AudioError::InvalidHandle.into());
        };
        drop(
            voice
                .output_matrices
                .insert(resolved_dest, (update.src_ch, update.dst_ch, update.matrix)),
        );
        Ok(rendered)
    }

    fn voice_get_output_matrix(
        &self,
        kind: VoiceKind,
        handle: u64,
        dest_key: u64,
        src_ch: u32,
        dst_ch: u32,
        elem_count: usize,
    ) -> Result<Vec<f32>, AudioError> {
        let Some(voice) = common_ref(&self.tables, kind, handle) else {
            return Err(AudioError::InvalidHandle);
        };
        let lookup_key = if dest_key != 0 {
            dest_key
        } else {
            resolve_matrix_target(&self.tables, voice, 0).map_or(0, |(h, _)| h)
        };
        if let Some((saved_src, saved_dst, saved)) = voice.output_matrices.get(&lookup_key)
            && *saved_src == src_ch
            && *saved_dst == dst_ch
        {
            return Ok(saved.clone());
        }
        let mut identity = Vec::new();
        identity
            .try_reserve_exact(elem_count)
            .map_err(|_| AudioError::OutOfMemory)?;
        for d in 0..dst_ch {
            for s in 0..src_ch {
                identity.push(if s == d { 1.0 } else { 0.0 });
            }
        }
        Ok(identity)
    }

    fn voice_set_output_voices(
        &mut self,
        kind: VoiceKind,
        handle: u64,
        send_list_ptr: u64,
        now: Instant,
    ) -> Result<Vec<(u64, Vec<f32>)>, VoiceCmdError> {
        let is_submix = matches!(kind, VoiceKind::Submix);
        let (engine_handle, self_stage) = if is_submix {
            match self.tables.submix_voices.get(&handle) {
                Some(v) => (v.common.engine_handle, Some(v.processing_stage)),
                None => return Err(AudioError::InvalidHandle.into()),
            }
        } else {
            match self.tables.source_voices.get(&handle) {
                Some(v) => (v.common.engine_handle, None),
                None => return Err(AudioError::InvalidHandle.into()),
            }
        };
        let max_sends = max_destination_voices(&self.tables, engine_handle);
        let raw_sends = read_send_list(send_list_ptr, max_sends).map_err(VoiceCmdError::Hresult)?;
        let built_sends = validate_and_build_sends(
            &self.tables,
            engine_handle,
            Some(handle),
            self_stage,
            raw_sends,
        )
        .map_err(VoiceCmdError::Hresult)?;
        let mut rendered = Vec::new();
        pump_affected_voices(&mut self.tables, kind, handle, now, &mut rendered);
        let default_master = self.tables.mastering_for_engine(engine_handle).0;
        let common = if is_submix {
            self.tables
                .submix_voices
                .get_mut(&handle)
                .map(|v| &mut v.common)
        } else {
            self.tables
                .source_voices
                .get_mut(&handle)
                .map(|v| &mut v.common)
        };
        if let Some(voice_common) = common {
            apply_voice_sends(voice_common, built_sends, default_master);
        }
        Ok(rendered)
    }

    fn voice_set_filter(
        &mut self,
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        dest_key: u64,
        params: XAudio2FilterParameters,
        now: Instant,
    ) -> Result<Vec<(u64, Vec<f32>)>, VoiceCmdError> {
        let send_index = {
            let Some(voice) = common_ref(&self.tables, kind, handle) else {
                return Err(AudioError::InvalidHandle.into());
            };
            if is_output {
                let Some(idx) = resolve_send_filter_index(voice, dest_key) else {
                    return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
                };
                let Some(send) = voice.sends.as_deref().and_then(|s| s.get(idx)) else {
                    return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
                };
                if !send.use_filter {
                    return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
                }
                Some(idx)
            } else {
                if (voice.creation_flags & XAUDIO2_VOICE_USEFILTER) == 0 {
                    return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
                }
                None
            }
        };
        let mut rendered = Vec::new();
        pump_affected_voices(&mut self.tables, kind, handle, now, &mut rendered);
        let Some(voice) = common_mut(&mut self.tables, kind, handle) else {
            return Err(AudioError::InvalidHandle.into());
        };
        if let Some(idx) = send_index {
            let Some(send) = voice.sends.as_deref_mut().and_then(|s| s.get_mut(idx)) else {
                return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
            };
            send.filter = Some(params);
        } else {
            voice.filter = params;
        }
        Ok(rendered)
    }

    fn voice_get_filter(
        &self,
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        dest_key: u64,
    ) -> Result<XAudio2FilterParameters, VoiceCmdError> {
        match common_ref(&self.tables, kind, handle) {
            Some(voice) if is_output => {
                if voice.sends.is_none() {
                    let default_master = self.tables.mastering_for_engine(voice.engine_handle).0;
                    if dest_key == 0 || default_master == Some(dest_key) {
                        Ok(XAudio2FilterParameters::default())
                    } else {
                        Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL))
                    }
                } else if let Some(idx) = resolve_send_filter_index(voice, dest_key) {
                    Ok(voice
                        .sends
                        .as_deref()
                        .and_then(|s| s.get(idx))
                        .and_then(|s| s.filter)
                        .unwrap_or_default())
                } else {
                    Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL))
                }
            }
            Some(voice) => Ok(voice.filter),
            None => Err(AudioError::InvalidHandle.into()),
        }
    }

    fn destroy_dest_voice(&mut self, is_mastering: bool, handle: u64) -> Result<(), VoiceCmdError> {
        let exists = if is_mastering {
            self.tables.mastering_voices.contains_key(&handle)
        } else {
            self.tables.submix_voices.contains_key(&handle)
        };
        if !exists {
            return Err(AudioError::InvalidHandle.into());
        }
        if has_live_sender_to(&self.tables, handle) {
            return Err(VoiceCmdError::Hresult(XAUDIO2_E_INVALID_CALL));
        }
        if is_mastering {
            self.tables.mastering_voices.retain(|&id, _| id != handle);
        } else {
            self.tables.submix_voices.retain(|&id, _| id != handle);
        }
        self.tables.remove_dest_references(handle);
        Ok(())
    }
}
