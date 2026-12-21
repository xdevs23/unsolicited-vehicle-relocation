// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::{read_bytes, write_bytes};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult, voice_cmd_error};
use crate::xaudio2_abi::{XAUDIO2_FILTER_PARAMETERS_WIRE_SIZE, XAudio2FilterParameters};
use crate::xaudio2_actor::{XAudio2Command, XAudio2RoutingCommand};
use crate::xaudio2_filter::validate_filter_parameters;
use crate::xaudio2_state::VoiceCommonState;
use crate::xaudio2_submix::resolve_optional_dest;
use crate::xaudio2_voices::VoiceKind;

pub(crate) fn resolve_send_filter_index(common: &VoiceCommonState, dest_key: u64) -> Option<usize> {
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
        let rendered = match self.inner.ask(|reply| {
            XAudio2Command::Routing(XAudio2RoutingCommand::SetFilter {
                kind,
                handle,
                is_output,
                dest_key,
                params,
                now,
                reply,
            })
        }) {
            Ok(Ok(rendered)) => rendered,
            Ok(Err(err)) => return voice_cmd_error(err),
            Err(err) => return com_error(&err),
        };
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
        let params = match self.inner.ask(|reply| {
            XAudio2Command::Routing(XAudio2RoutingCommand::GetFilter {
                kind,
                handle,
                is_output,
                dest_key,
                reply,
            })
        }) {
            Ok(Ok(params)) => params,
            Ok(Err(err)) => return voice_cmd_error(err),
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
