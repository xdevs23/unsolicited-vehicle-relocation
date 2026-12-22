// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_audio_codec::{AudioCodecError, PitchResampler, decode_pcm_to_f32, remix_to_stereo_f32};
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment};
use uvr_runtime_core::{AudioFormat, ComCallOutcome, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::error::{AudioError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::WaveSampleEncoding;
use crate::wasapi_cmd::{WasapiClientCommand, WasapiCommand};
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

pub(crate) fn resample_stereo_packet(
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
    pub(crate) fn invoke_render_client(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
    ) -> ComCallOutcome {
        match slot {
            0 => {
                let exists = match self
                    .inner
                    .has_object(ComInterfaceId::AudioRenderClient, handle)
                {
                    Ok(exists) => exists,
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
        let now = Instant::now();
        let addr = match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::RenderGetBuffer {
                handle,
                req_frames,
                now,
                reply,
            })
        }) {
            Ok(Ok(addr)) => addr,
            Ok(Err(err)) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return err.into_com_outcome();
            }
            Err(err) => return com_error(&err),
        };
        if addr == 0 {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return com_hresult(HRESULT_S_OK);
        }
        // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
        unsafe { write_u64_outcome(out_ptr, addr) }
    }

    fn render_client_release_buffer(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(written_frames), Some(flags)) = (arg_u32_at(args, 0), arg_u32_at(args, 1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let now = Instant::now();
        let submission = match self.inner.ask(|reply| {
            WasapiCommand::Client(WasapiClientCommand::RenderReleaseBuffer {
                handle,
                written_frames,
                flags,
                now,
                reply,
            })
        }) {
            Ok(Ok(sub)) => sub,
            Ok(Err(err)) => return err.into_com_outcome(),
            Err(err) => return com_error(&err),
        };
        if let Some((voice_id, stereo)) = submission {
            let backend = self.inner.backend();
            if stereo.is_empty() {
                if let Err(err) = backend.submit_source_quantum(voice_id, &[]) {
                    eprintln!("uvr-hle-audio: WASAPI empty quantum ack failed: {err}");
                }
            } else {
                submit_voice_stereo_48k_f32(backend.as_ref(), voice_id, &stereo);
            }
        }
        com_hresult(HRESULT_S_OK)
    }
}

pub(crate) fn decode_client_bytes_to_stereo(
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
