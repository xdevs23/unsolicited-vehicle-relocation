// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::{arg_u32_at, read_f32_slice, write_aligned, write_bytes, write_f32_slice};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK, XAUDIO2_E_INVALID_CALL};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult, com_not_impl};
use crate::xaudio2_abi::XAudio2VoiceDetails;
use crate::xaudio2_mixer::pump_affected_voices;
use crate::xaudio2_state::{VoiceCommonState, XAudio2Tables};
use crate::xaudio2_submix::resolve_optional_dest;

#[derive(Clone, Copy)]
pub(crate) enum VoiceKind {
    Mastering,
    Submix,
    Source,
}

pub(crate) fn common_ref(
    tables: &XAudio2Tables,
    kind: VoiceKind,
    handle: u64,
) -> Option<&VoiceCommonState> {
    match kind {
        VoiceKind::Mastering => tables.mastering_voices.get(&handle).map(|v| &v.common),
        VoiceKind::Submix => tables.submix_voices.get(&handle).map(|v| &v.common),
        VoiceKind::Source => tables.source_voices.get(&handle).map(|v| &v.common),
    }
}

pub(crate) fn common_mut(
    tables: &mut XAudio2Tables,
    kind: VoiceKind,
    handle: u64,
) -> Option<&mut VoiceCommonState> {
    match kind {
        VoiceKind::Mastering => tables
            .mastering_voices
            .get_mut(&handle)
            .map(|v| &mut v.common),
        VoiceKind::Submix => tables.submix_voices.get_mut(&handle).map(|v| &mut v.common),
        VoiceKind::Source => tables.source_voices.get_mut(&handle).map(|v| &mut v.common),
    }
}

fn resolve_matrix_target(
    tables: &XAudio2Tables,
    common: &VoiceCommonState,
    dest_key: u64,
) -> Option<(u64, u32)> {
    let resolved = if dest_key != 0 {
        dest_key
    } else if let Some(sends) = common.sends.as_deref() {
        (sends.len() == 1).then(|| sends[0].dest_handle)?
    } else {
        tables.mastering_for_engine(common.engine_handle).0?
    };
    let in_send_list = match common.sends.as_deref() {
        Some(sends) => sends.iter().any(|s| s.dest_handle == resolved),
        None => tables.mastering_for_engine(common.engine_handle).0 == Some(resolved),
    };
    if !in_send_list {
        return None;
    }
    let dst_channels = tables
        .mastering_voices
        .get(&resolved)
        .map(|m| m.common.channels)
        .or_else(|| {
            tables
                .submix_voices
                .get(&resolved)
                .map(|s| s.common.channels)
        })?;
    Some((resolved, dst_channels))
}

pub(crate) fn channel_mask_for_channels(channels: u32) -> u32 {
    match channels {
        1 => 0x0000_0004,
        2 => 0x0000_0003,
        4 => 0x0000_0033,
        6 => 0x0000_003F,
        8 => 0x0000_063F,
        other => (1u32 << other.min(31)).saturating_sub(1),
    }
}

impl XAudio2Module {
    pub(crate) fn invoke_voice_base(
        &self,
        kind: VoiceKind,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0 => self.voice_details(kind, handle, args),
            1 => self.voice_set_output_voices(kind, handle, args),
            2..=4 => self.voice_noop_setter(kind, handle),
            5 => self.voice_get_effect_state(kind, handle, args),
            6 => self.voice_set_effect_parameters(kind, handle, args),
            7 => self.voice_get_effect_parameters(kind, handle),
            8 => self.voice_set_filter(kind, handle, false, args),
            9 => self.voice_get_filter(kind, handle, false, args),
            10 => self.voice_set_filter(kind, handle, true, args),
            11 => self.voice_get_filter(kind, handle, true, args),
            12 => self.voice_set_volume(kind, handle, args),
            13 => self.voice_get_volume(kind, handle, args),
            14 => self.voice_set_channel_volumes(kind, handle, args),
            15 => self.voice_get_channel_volumes(kind, handle, args),
            16 => self.voice_set_output_matrix(kind, handle, args),
            17 => self.voice_get_output_matrix(kind, handle, args),
            _ => com_not_impl(),
        }
    }

    fn voice_noop_setter(&self, kind: VoiceKind, handle: u64) -> ComCallOutcome {
        match self.inner.lock_tables() {
            Ok(tables) if common_ref(&tables, kind, handle).is_some() => com_hresult(HRESULT_S_OK),
            Ok(_) => com_error(&AudioError::InvalidHandle),
            Err(err) => com_error(&err),
        }
    }

    fn voice_details(&self, kind: VoiceKind, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(0);
        };
        let details = match self.inner.lock_tables() {
            Ok(tables) => match common_ref(&tables, kind, handle) {
                Some(voice) => XAudio2VoiceDetails {
                    creation_flags: voice.creation_flags,
                    active_flags: 0,
                    input_channels: voice.channels,
                    input_sample_rate: voice.sample_rate,
                },
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        let bytes = details.to_le_bytes();
        // SAFETY: `write_bytes` verifies non-null and bounds; caller owns 16-byte details struct.
        match unsafe { write_bytes(out_ptr, &bytes) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn voice_get_effect_state(&self, kind: VoiceKind, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&enabled_ptr) = args.get(1) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        match self.inner.lock_tables() {
            Ok(tables) if common_ref(&tables, kind, handle).is_some() => {}
            Ok(_) => return com_error(&AudioError::InvalidHandle),
            Err(err) => return com_error(&err),
        }
        // SAFETY: `write_aligned` verifies non-null, 4-byte alignment, and bounds; caller owns `BOOL*`.
        match unsafe { write_aligned::<u32>(enabled_ptr, 0) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn voice_set_effect_parameters(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let Some(&params_ptr) = args.get(1) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if params_ptr == 0 {
            return com_error(&AudioError::NullPointer);
        }
        self.voice_noop_setter(kind, handle)
    }

    fn voice_get_effect_parameters(&self, kind: VoiceKind, handle: u64) -> ComCallOutcome {
        match self.inner.lock_tables() {
            Ok(tables) if common_ref(&tables, kind, handle).is_some() => {
                com_hresult(XAUDIO2_E_INVALID_CALL)
            }
            Ok(_) => com_error(&AudioError::InvalidHandle),
            Err(err) => com_error(&err),
        }
    }

    fn voice_set_volume(&self, kind: VoiceKind, handle: u64, args: &[u64]) -> ComCallOutcome {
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
            pump_affected_voices(&mut tables, kind, handle, now, &mut rendered);
            let Some(voice) = common_mut(&mut tables, kind, handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            voice.volume = f32::from_bits(bits);
        }
        self.inner.submit_rendered(&rendered);
        com_hresult(HRESULT_S_OK)
    }

    fn voice_get_volume(&self, kind: VoiceKind, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(0);
        };
        let volume = match self.inner.lock_tables() {
            Ok(tables) => match common_ref(&tables, kind, handle) {
                Some(voice) => voice.volume,
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        // SAFETY: `write_aligned` verifies non-null, alignment, and bounds; caller owns `float*`.
        match unsafe { write_aligned(out_ptr, volume) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn voice_set_channel_volumes(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let (Some(channels), Some(&vols_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if channels == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Ok(count) = usize::try_from(channels) else {
            return com_error(&AudioError::Overflow);
        };
        // SAFETY: `read_f32_slice` verifies non-null and total byte bounds; caller owns `count` floats.
        let volumes = match unsafe { read_f32_slice(vols_ptr, count) } {
            Ok(values) => values,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            pump_affected_voices(&mut tables, kind, handle, now, &mut rendered);
            let Some(voice) = common_mut(&mut tables, kind, handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            voice.channel_volumes = volumes;
        }
        self.inner.submit_rendered(&rendered);
        com_hresult(HRESULT_S_OK)
    }

    fn voice_get_channel_volumes(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let (Some(channels), Some(&vols_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if channels == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Ok(count) = usize::try_from(channels) else {
            return com_error(&AudioError::Overflow);
        };
        let mut out = Vec::new();
        if out.try_reserve_exact(count).is_err() {
            return com_error(&AudioError::OutOfMemory);
        }
        match self.inner.lock_tables() {
            Ok(tables) => {
                let Some(voice) = common_ref(&tables, kind, handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                for idx in 0..count {
                    let level = match voice.channel_volumes.get(idx) {
                        Some(&v) => v,
                        None => 1.0,
                    };
                    out.push(level);
                }
            }
            Err(err) => return com_error(&err),
        }
        // SAFETY: `write_f32_slice` verifies non-null and total byte bounds; caller owns `count` floats.
        match unsafe { write_f32_slice(vols_ptr, &out) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    fn voice_set_output_matrix(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        if matches!(kind, VoiceKind::Mastering) {
            return com_hresult(XAUDIO2_E_INVALID_CALL);
        }
        let (Some(&dest_ptr), Some(src_ch), Some(dst_ch), Some(&matrix_ptr)) = (
            args.first(),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
            args.get(3),
        ) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let dest_key = match resolve_optional_dest(dest_ptr) {
            Ok(h) => h,
            Err(err) => return com_error(&err),
        };
        if src_ch == 0 || dst_ch == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Some(elem_count_u64) = u64::from(src_ch).checked_mul(u64::from(dst_ch)) else {
            return com_error(&AudioError::Overflow);
        };
        let Ok(elem_count) = usize::try_from(elem_count_u64) else {
            return com_error(&AudioError::Overflow);
        };
        // SAFETY: `read_f32_slice` verifies non-null and total byte bounds; caller owns matrix floats.
        let matrix = match unsafe { read_f32_slice(matrix_ptr, elem_count) } {
            Ok(values) => values,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let now = Instant::now();
        let mut rendered = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let resolved_dest = {
                let Some(voice) = common_ref(&tables, kind, handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                if src_ch != voice.channels {
                    return com_hresult(HRESULT_E_INVALIDARG);
                }
                let Some((dest_handle, dest_channels)) =
                    resolve_matrix_target(&tables, voice, dest_key)
                else {
                    return com_hresult(XAUDIO2_E_INVALID_CALL);
                };
                if dst_ch != dest_channels {
                    return com_hresult(HRESULT_E_INVALIDARG);
                }
                dest_handle
            };
            pump_affected_voices(&mut tables, kind, handle, now, &mut rendered);
            let Some(voice) = common_mut(&mut tables, kind, handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            drop(
                voice
                    .output_matrices
                    .insert(resolved_dest, (src_ch, dst_ch, matrix)),
            );
        }
        self.inner.submit_rendered(&rendered);
        com_hresult(HRESULT_S_OK)
    }

    fn voice_get_output_matrix(
        &self,
        kind: VoiceKind,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let (Some(&dest_ptr), Some(src_ch), Some(dst_ch), Some(&matrix_ptr)) = (
            args.first(),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
            args.get(3),
        ) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let dest_key = match resolve_optional_dest(dest_ptr) {
            Ok(h) => h,
            Err(err) => return com_error(&err),
        };
        if src_ch == 0 || dst_ch == 0 {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        let Some(elem_count_u64) = u64::from(src_ch).checked_mul(u64::from(dst_ch)) else {
            return com_error(&AudioError::Overflow);
        };
        let Ok(elem_count) = usize::try_from(elem_count_u64) else {
            return com_error(&AudioError::Overflow);
        };
        let matrix = match self.inner.lock_tables() {
            Ok(tables) => {
                let Some(voice) = common_ref(&tables, kind, handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                let lookup_key = if dest_key != 0 {
                    dest_key
                } else {
                    resolve_matrix_target(&tables, voice, 0).map_or(0, |(h, _)| h)
                };
                if let Some((saved_src, saved_dst, saved)) = voice.output_matrices.get(&lookup_key)
                    && *saved_src == src_ch
                    && *saved_dst == dst_ch
                {
                    saved.clone()
                } else {
                    let mut identity = Vec::new();
                    if identity.try_reserve_exact(elem_count).is_err() {
                        return com_error(&AudioError::OutOfMemory);
                    }
                    for d in 0..dst_ch {
                        for s in 0..src_ch {
                            identity.push(if s == d { 1.0 } else { 0.0 });
                        }
                    }
                    identity
                }
            }
            Err(err) => return com_error(&err),
        };
        // SAFETY: `write_f32_slice` verifies non-null and total byte bounds; caller owns matrix buffer.
        match unsafe { write_f32_slice(matrix_ptr, &matrix) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }

    pub(crate) fn invoke_mastering_voice(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0..=17 => self.invoke_voice_base(VoiceKind::Mastering, handle, slot, args),
            18 => self.destroy_dest_voice(true, handle),
            19 => self.mastering_channel_mask(handle, args),
            _ => com_not_impl(),
        }
    }

    fn mastering_channel_mask(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let mask = match self.inner.lock_tables() {
            Ok(tables) => match tables.mastering_voices.get(&handle) {
                Some(voice) => channel_mask_for_channels(voice.common.channels),
                None => return com_error(&AudioError::InvalidHandle),
            },
            Err(err) => return com_error(&err),
        };
        // SAFETY: `write_aligned` verifies non-null, alignment, and non-overflowing bounds; caller owns `DWORD*`.
        match unsafe { write_aligned(out_ptr, mask) } {
            Ok(()) => com_hresult(HRESULT_S_OK),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }
}
