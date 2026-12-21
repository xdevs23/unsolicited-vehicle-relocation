// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_bytes, read_com_proxy_handle, validate_ptr_alignment};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, CreatedComObject};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL,
};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult, com_not_impl};
use crate::xaudio2_abi::{
    XAUDIO2_MAX_AUDIO_CHANNELS, XAUDIO2_MAX_SAMPLE_RATE, XAUDIO2_MIN_SAMPLE_RATE,
    XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE, XAUDIO2_SEND_USEFILTER, XAUDIO2_SUBMIX_VOICE_VALID_FLAGS,
    XAUDIO2_VOICE_SENDS_WIRE_SIZE, XAudio2SendDescriptor, XAudio2VoiceSends,
};
use crate::xaudio2_graph::{
    apply_voice_sends, has_live_sender_to, max_destination_voices, validate_and_build_sends,
};
use crate::xaudio2_mixer::pump_affected_voices;
use crate::xaudio2_state::{SubmixVoiceState, VoiceCommonState};
use crate::xaudio2_voices::VoiceKind;

pub(crate) fn resolve_dest_voice_handle(proxy_addr: u64) -> Result<u64, AudioError> {
    if proxy_addr == 0 {
        return Err(AudioError::NullPointer);
    }
    // SAFETY: Caller passes a guest `IXAudio2Voice*` COM proxy pointer; `read_com_proxy_handle`
    // validates non-null, alignment, vtable match when registered, positive atomic refs,
    // interface ID, and non-zero handle.
    let submix_probe =
        unsafe { read_com_proxy_handle(proxy_addr, ComInterfaceId::XAudio2SubmixVoice) };
    if let Ok(handle) = submix_probe {
        return Ok(handle);
    }
    // SAFETY: Same contract as above for `IXAudio2MasteringVoice*`.
    unsafe { read_com_proxy_handle(proxy_addr, ComInterfaceId::XAudio2MasteringVoice) }
        .map_err(AudioError::from)
}

pub(crate) fn resolve_optional_dest(dest_ptr: u64) -> Result<u64, AudioError> {
    if dest_ptr == 0 {
        Ok(0)
    } else {
        resolve_dest_voice_handle(dest_ptr)
    }
}

pub(crate) fn read_send_list(
    send_list_ptr: u64,
    max_sends: usize,
) -> Result<Option<Vec<(u64, bool)>>, u64> {
    if send_list_ptr == 0 {
        return Ok(None);
    }
    // SAFETY: Unavoidable across the COM FFI boundary because `pSendList` arrives as a packed
    // 12-byte `XAUDIO2_VOICE_SENDS` pointer; `read_bytes::<12>` verifies non-null and bounds.
    let Ok(raw_list) = (unsafe { read_bytes::<XAUDIO2_VOICE_SENDS_WIRE_SIZE>(send_list_ptr) })
    else {
        return Err(HRESULT_E_INVALIDARG);
    };
    let sends_hdr = XAudio2VoiceSends::from_le_bytes(raw_list);
    if sends_hdr.send_count == 0 {
        return Ok(Some(Vec::new()));
    }
    if sends_hdr.sends_ptr == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    let Ok(send_count) = usize::try_from(sends_hdr.send_count) else {
        return Err(XAUDIO2_E_INVALID_CALL);
    };
    if send_count > max_sends {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    let Ok(desc_size) = u64::try_from(XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE) else {
        return Err(HRESULT_E_INVALIDARG);
    };
    let mut parsed = Vec::new();
    if parsed.try_reserve_exact(send_count).is_err() {
        return Err(HRESULT_E_OUTOFMEMORY);
    }
    for idx in 0..sends_hdr.send_count {
        let Some(offset) = u64::from(idx).checked_mul(desc_size) else {
            return Err(HRESULT_E_INVALIDARG);
        };
        let Some(desc_ptr) = sends_hdr.sends_ptr.checked_add(offset) else {
            return Err(HRESULT_E_INVALIDARG);
        };
        // SAFETY: `read_bytes::<12>` verifies non-null and bounds for each packed 12-byte
        // `XAUDIO2_SEND_DESCRIPTOR` entry inside `pSendList->pSends`.
        let Ok(raw_desc) = (unsafe { read_bytes::<XAUDIO2_SEND_DESCRIPTOR_WIRE_SIZE>(desc_ptr) })
        else {
            return Err(HRESULT_E_INVALIDARG);
        };
        let desc = XAudio2SendDescriptor::from_le_bytes(raw_desc);
        if (desc.flags & !XAUDIO2_SEND_USEFILTER) != 0 {
            return Err(HRESULT_E_INVALIDARG);
        }
        let Ok(dest_handle) = resolve_dest_voice_handle(desc.output_voice) else {
            return Err(XAUDIO2_E_INVALID_CALL);
        };
        parsed.push((dest_handle, (desc.flags & XAUDIO2_SEND_USEFILTER) != 0));
    }
    Ok(Some(parsed))
}

impl XAudio2Module {
    pub(crate) fn create_submix_voice(&self, engine_handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&out_ptr), Some(channels), Some(sample_rate)) =
            (args.first(), arg_u32_at(args, 1), arg_u32_at(args, 2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        if channels == 0
            || channels > XAUDIO2_MAX_AUDIO_CHANNELS
            || !(XAUDIO2_MIN_SAMPLE_RATE..=XAUDIO2_MAX_SAMPLE_RATE).contains(&sample_rate)
        {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let flags = arg_u32_at(args, 3).unwrap_or(0);
        if (flags & !XAUDIO2_SUBMIX_VOICE_VALID_FLAGS) != 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let processing_stage = arg_u32_at(args, 4).unwrap_or(0);
        let send_list_ptr = args.get(5).copied().unwrap_or(0);
        let mut common = match VoiceCommonState::new(engine_handle, flags, channels, sample_rate) {
            Ok(common) => common,
            Err(err) => return com_error(&err),
        };
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        if !tables.engines.contains_key(&engine_handle) {
            return com_error(&AudioError::InvalidHandle);
        }
        let max_sends = max_destination_voices(&tables, engine_handle);
        let raw_sends = match read_send_list(send_list_ptr, max_sends) {
            Ok(parsed) => parsed,
            Err(hr) => return com_hresult(hr),
        };
        match validate_and_build_sends(
            &tables,
            engine_handle,
            None,
            Some(processing_stage),
            raw_sends,
        ) {
            Ok(sends) => common.sends = sends,
            Err(hr) => return com_hresult(hr),
        }
        let handle = self.inner.alloc_handle(ComInterfaceId::XAudio2SubmixVoice);
        let Entry::Vacant(vacant) = tables.submix_voices.entry(handle) else {
            return com_error(&AudioError::Overflow);
        };
        let created = *vacant
            .insert_entry(SubmixVoiceState {
                common,
                processing_stage,
                last_pumped_at: None,
            })
            .key();
        ComCallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::XAudio2SubmixVoice.as_u32(),
                handle: created,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }

    pub(crate) fn invoke_submix_voice(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0..=17 => self.invoke_voice_base(VoiceKind::Submix, handle, slot, args),
            18 => self.destroy_dest_voice(false, handle),
            _ => com_not_impl(),
        }
    }

    pub(crate) fn destroy_dest_voice(&self, is_mastering: bool, handle: u64) -> ComCallOutcome {
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(&err),
        };
        let exists = if is_mastering {
            tables.mastering_voices.contains_key(&handle)
        } else {
            tables.submix_voices.contains_key(&handle)
        };
        if !exists {
            return com_error(&AudioError::InvalidHandle);
        }
        if has_live_sender_to(&tables, handle) {
            return com_hresult(XAUDIO2_E_INVALID_CALL);
        }
        if is_mastering {
            tables.mastering_voices.retain(|&id, _| id != handle);
        } else {
            tables.submix_voices.retain(|&id, _| id != handle);
        }
        tables.remove_dest_references(handle);
        com_hresult(HRESULT_S_OK)
    }

    pub(crate) fn voice_set_output_voices(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let is_submix = match kind {
            VoiceKind::Source => false,
            VoiceKind::Submix => true,
            VoiceKind::Mastering => return com_hresult(XAUDIO2_E_INVALID_CALL),
        };
        let send_list_ptr = args.first().copied().unwrap_or(0);
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let (engine_handle, self_stage) = if is_submix {
                match tables.submix_voices.get(&handle) {
                    Some(v) => (v.common.engine_handle, Some(v.processing_stage)),
                    None => return com_error(&AudioError::InvalidHandle),
                }
            } else {
                match tables.source_voices.get(&handle) {
                    Some(v) => (v.common.engine_handle, None),
                    None => return com_error(&AudioError::InvalidHandle),
                }
            };
            let max_sends = max_destination_voices(&tables, engine_handle);
            let raw_sends = match read_send_list(send_list_ptr, max_sends) {
                Ok(parsed) => parsed,
                Err(hr) => return com_hresult(hr),
            };
            let built_sends = match validate_and_build_sends(
                &tables,
                engine_handle,
                Some(handle),
                self_stage,
                raw_sends,
            ) {
                Ok(sends) => sends,
                Err(hr) => return com_hresult(hr),
            };
            pump_affected_voices(&mut tables, kind, handle, now, &mut rendered);
            let default_master = tables.mastering_for_engine(engine_handle).0;
            let common = if is_submix {
                tables.submix_voices.get_mut(&handle).map(|v| &mut v.common)
            } else {
                tables.source_voices.get_mut(&handle).map(|v| &mut v.common)
            };
            if let Some(voice_common) = common {
                apply_voice_sends(voice_common, built_sends, default_master);
            }
        }
        self.inner.submit_rendered(&rendered);
        self.inner.notify_mixer();
        com_hresult(HRESULT_S_OK)
    }
}
