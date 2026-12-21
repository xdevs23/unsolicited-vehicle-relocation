// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::{read_bytes, write_bytes};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult};
use crate::xaudio2_abi::{
    XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, XAUDIO2_VOICE_USEFILTER, XAudio2FilterParameters,
};
use crate::xaudio2_filter::validate_filter_parameters;
use crate::xaudio2_mixer::pump_affected_voices;
use crate::xaudio2_state::VoiceCommonState;
use crate::xaudio2_submix::resolve_optional_dest;
use crate::xaudio2_voices::{VoiceKind, common_mut, common_ref};

fn resolve_send_filter_index(common: &VoiceCommonState, dest_key: u64) -> Option<usize> {
    let sends = common.sends.as_deref()?;
    if dest_key == 0 {
        return (sends.len() == 1).then_some(0);
    }
    sends.iter().position(|s| s.dest_handle == dest_key)
}

impl XAudio2Module {
    pub(crate) fn voice_set_filter(
        &self,
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        args: &[u64],
    ) -> ComCallOutcome {
        if matches!(kind, VoiceKind::Mastering) {
            return com_hresult(XAUDIO2_E_INVALID_CALL);
        }
        let dest_key = if is_output {
            match resolve_optional_dest(args.first().copied().unwrap_or(0)) {
                Ok(h) => h,
                Err(err) => return com_error(&err),
            }
        } else {
            0
        };
        let ptr_idx = usize::from(is_output);
        let Some(&params_ptr) = args.get(ptr_idx) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        // SAFETY: `read_bytes::<12>` verifies non-null and bounds for packed `XAUDIO2_FILTER_PARAMETERS`.
        let raw = match unsafe { read_bytes::<XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE>(params_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let params = XAudio2FilterParameters::from_le_bytes(raw);
        if !validate_filter_parameters(params) {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let send_index = {
                let Some(voice) = common_ref(&tables, kind, handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                if is_output {
                    let Some(idx) = resolve_send_filter_index(voice, dest_key) else {
                        return com_hresult(XAUDIO2_E_INVALID_CALL);
                    };
                    let Some(send) = voice.sends.as_deref().and_then(|s| s.get(idx)) else {
                        return com_hresult(XAUDIO2_E_INVALID_CALL);
                    };
                    if !send.use_filter {
                        return com_hresult(XAUDIO2_E_INVALID_CALL);
                    }
                    Some(idx)
                } else {
                    if (voice.creation_flags & XAUDIO2_VOICE_USEFILTER) == 0 {
                        return com_hresult(XAUDIO2_E_INVALID_CALL);
                    }
                    None
                }
            };
            pump_affected_voices(&mut tables, kind, handle, now, &mut rendered);
            let Some(voice) = common_mut(&mut tables, kind, handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            if let Some(idx) = send_index {
                let Some(send) = voice.sends.as_deref_mut().and_then(|s| s.get_mut(idx)) else {
                    return com_hresult(XAUDIO2_E_INVALID_CALL);
                };
                send.filter = Some(params);
            } else {
                voice.filter = params;
            }
        }
        self.inner.submit_rendered(&rendered);
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn voice_get_filter(
        &self,
        kind: VoiceKind,
        handle: u64,
        is_output: bool,
        args: &[u64],
    ) -> ComCallOutcome {
        let dest_key = if is_output {
            match resolve_optional_dest(args.first().copied().unwrap_or(0)) {
                Ok(h) => h,
                Err(err) => return com_error(&err),
            }
        } else {
            0
        };
        let ptr_idx = usize::from(is_output);
        let Some(&params_ptr) = args.get(ptr_idx) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let params = match self.inner.lock_tables() {
            Ok(tables) => match common_ref(&tables, kind, handle) {
                Some(voice) if is_output => {
                    if voice.sends.is_none() {
                        let default_master = tables.mastering_for_engine(voice.engine_handle).0;
                        if dest_key == 0 || default_master == Some(dest_key) {
                            XAudio2FilterParameters::default()
                        } else {
                            return com_hresult(XAUDIO2_E_INVALID_CALL);
                        }
                    } else if let Some(idx) = resolve_send_filter_index(voice, dest_key) {
                        voice
                            .sends
                            .as_deref()
                            .and_then(|s| s.get(idx))
                            .and_then(|s| s.filter)
                            .unwrap_or_default()
                    } else {
                        return com_hresult(XAUDIO2_E_INVALID_CALL);
                    }
                }
                Some(voice) => voice.filter,
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        let bytes = params.to_le_bytes();
        // SAFETY: `write_bytes::<12>` verifies non-null and bounds for packed `XAUDIO2_FILTER_PARAMETERS`.
        match unsafe { write_bytes(params_ptr, &bytes) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }
}
