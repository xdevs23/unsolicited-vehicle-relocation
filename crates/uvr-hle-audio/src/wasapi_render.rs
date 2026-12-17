// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};
use std::time::Instant;

use uvr_audio_codec::{AudioCodecError, PitchResampler, decode_pcm_to_f32, remix_to_stereo_f32};
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment};
use uvr_runtime_core::{AudioFormat, ComCallOutcome, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::error::{AudioError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_client_state::AudioClientInner;
use crate::wasapi_constants::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_BUFFER_TOO_LARGE, AUDCLNT_E_INVALID_SIZE,
    AUDCLNT_E_NOT_INITIALIZED, AUDCLNT_E_OUT_OF_ORDER,
};
use crate::wasapi_guids::IID_IAUDIORENDERCLIENT;
use crate::wasapi_io::{
    com_error, com_hresult, com_not_impl, query_simple_interface, submit_voice_stereo_48k_f32,
    write_u64_outcome, write_zero_u64,
};

#[must_use]
pub(crate) fn pitch_for_sample_rate(src_rate_hz: u32) -> f32 {
    let hi = f32::from(u16::try_from(src_rate_hz >> 16).unwrap_or(u16::MAX));
    let lo = f32::from(u16::try_from(src_rate_hz & 0xFFFF).unwrap_or(0));
    let src = hi.mul_add(65_536.0, lo);
    src / f32::from(u16::try_from(OUTPUT_SAMPLE_RATE_HZ).unwrap_or(48_000))
}

fn resample_stereo_packet(
    resampler: &mut PitchResampler,
    stereo_in: &[f32],
    src_rate_hz: u32,
) -> Vec<f32> {
    resampler.push_interleaved(stereo_in);
    let pending = resampler.pending_frames();
    if pending == 0 {
        return Vec::new();
    }
    let pitch = pitch_for_sample_rate(src_rate_hz);
    let est_u128 = u128::try_from(pending)
        .unwrap_or(0)
        .saturating_mul(u128::from(OUTPUT_SAMPLE_RATE_HZ))
        / u128::from(src_rate_hz.max(1));
    let mut producible = usize::try_from(est_u128).unwrap_or(pending);
    while producible > 0 && !resampler.can_produce(producible, 0.0, pitch) {
        producible -= 1;
    }
    while resampler.can_produce(producible.saturating_add(1), 0.0, pitch) {
        producible = producible.saturating_add(1);
    }
    let mut out = Vec::with_capacity(producible.saturating_mul(usize::from(OUTPUT_CHANNELS)));
    let produced = resampler.produce(producible, 0.0, pitch, false, &mut out);
    out.truncate(produced.saturating_mul(usize::from(OUTPUT_CHANNELS)));
    out
}

impl WasapiModule {
    fn lookup_render_client(
        &self,
        handle: u64,
    ) -> Result<Arc<Mutex<AudioClientInner>>, AudioError> {
        let tables = self.inner.lock_tables()?;
        tables
            .render_clients
            .get(&handle)
            .map(Arc::clone)
            .ok_or(AudioError::InvalidHandle)
    }

    pub(crate) fn invoke_render_client(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.render_clients.contains_key(&handle),
                    Err(err) => return com_error(&err),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::AudioRenderClient,
                        handle,
                        &[IID_IAUDIORENDERCLIENT],
                        args,
                    )
                }
            }
            3 => self.render_client_get_buffer(handle, args),
            4 => self.render_client_release_buffer(handle, args),
            _ => com_not_impl(),
        }
    }

    fn render_client_get_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(req_frames), Some(&out_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let client_arc = match self.lookup_render_client(handle) {
            Ok(arc) => arc,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        let addr = {
            let Ok(mut client) = client_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            if client.locked_frames.is_some() {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(AUDCLNT_E_OUT_OF_ORDER);
            }
            let Some(buf_addr) = client
                .render_buffer
                .as_ref()
                .map(uvr_guest_mem::GuestBuffer::addr)
            else {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
            };
            if req_frames == 0 {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(HRESULT_S_OK);
            }
            let padding = client.current_padding(Instant::now());
            let available = client.buffer_frames.saturating_sub(padding);
            if req_frames > available {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(AUDCLNT_E_BUFFER_TOO_LARGE);
            }
            client.locked_frames = Some(req_frames);
            buf_addr
        };
        // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
        unsafe { write_u64_outcome(out_ptr, addr) }
    }

    fn render_client_release_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(written_frames), Some(flags)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let client_arc = match self.lookup_render_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let submission = {
            let Ok(mut client) = client_arc.lock() else {
                return com_error(&AudioError::StatePoisoned);
            };
            let Some(requested) = client.locked_frames else {
                if written_frames == 0 {
                    return com_hresult(HRESULT_S_OK);
                }
                return com_hresult(AUDCLNT_E_OUT_OF_ORDER);
            };
            if written_frames > requested {
                return com_hresult(AUDCLNT_E_INVALID_SIZE);
            }
            client.locked_frames = None;
            if written_frames == 0 {
                None
            } else {
                let Ok(frame_count_usize) = usize::try_from(written_frames) else {
                    return com_error(&AudioError::Overflow);
                };
                let stereo_at_client_rate = if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 {
                    let Some(sample_count) =
                        frame_count_usize.checked_mul(usize::from(OUTPUT_CHANNELS))
                    else {
                        return com_error(&AudioError::Overflow);
                    };
                    vec![0.0f32; sample_count]
                } else {
                    let Some(byte_len) =
                        frame_count_usize.checked_mul(usize::from(client.block_align))
                    else {
                        return com_error(&AudioError::Overflow);
                    };
                    let Some(raw) = client
                        .render_buffer
                        .as_ref()
                        .and_then(|buf| buf.read_at(0, byte_len))
                    else {
                        return com_error(&AudioError::Overflow);
                    };
                    match decode_client_bytes_to_stereo(&raw, client.format, client.encoding) {
                        Ok(stereo) => stereo,
                        Err(err) => {
                            eprintln!("uvr-hle-audio: WASAPI format conversion failed: {err}");
                            return com_hresult(HRESULT_E_FAIL);
                        }
                    }
                };
                let src_rate_hz = client.format.sample_rate_hz;
                let stereo_48k = match client.resampler.as_mut() {
                    Some(resampler) => {
                        resample_stereo_packet(resampler, &stereo_at_client_rate, src_rate_hz)
                    }
                    None => stereo_at_client_rate,
                };
                client.record_written_frames(Instant::now(), written_frames);
                Some((client.voice_id, stereo_48k))
            }
        };
        if let Some((voice_id, stereo)) = submission {
            let backend = match self.inner.backend() {
                Ok(b) => b,
                Err(err) => return com_error(&err),
            };
            submit_voice_stereo_48k_f32(backend.as_ref(), voice_id, &stereo);
        }
        com_hresult(HRESULT_S_OK)
    }
}

fn decode_client_bytes_to_stereo(
    raw: &[u8],
    format: AudioFormat,
    encoding: WaveSampleEncoding,
) -> Result<Vec<f32>, AudioCodecError> {
    if format.channels == OUTPUT_CHANNELS && encoding == WaveSampleEncoding::F32 {
        return Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| {
                let s = f32::from_le_bytes(c);
                if s.is_finite() { s } else { 0.0 }
            })
            .collect());
    }
    let decoded = decode_pcm_to_f32(raw, encoding.pcm_format(), format.channels)?;
    remix_to_stereo_f32(&decoded, format.channels, &[], 1.0)
}
