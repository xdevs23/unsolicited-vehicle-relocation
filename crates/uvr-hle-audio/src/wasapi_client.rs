// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_audio_codec::PitchResampler;
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestBuffer, arg_u32_at, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComInvokeContext, ComInvokeOutcome, OUTPUT_CHANNELS,
    OUTPUT_SAMPLE_RATE_HZ,
};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK,
};
use crate::wasapi::WasapiModule;
use crate::wasapi_abi::{
    AudioClientShareMode, mix_stereo_48k_f32_extensible_bytes, parse_wasapi_client_format,
};
use crate::wasapi_constants::{
    AUDCLNT_E_ALREADY_INITIALIZED, AUDCLNT_E_NOT_INITIALIZED, AUDCLNT_E_UNSUPPORTED_FORMAT,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, HRESULT_S_FALSE,
    WASAPI_QUANTUM_DURATION_100NS, frames_for_100ns, quantum_frames_for_rate,
};
use crate::wasapi_guids::{IID_IAUDIOCLIENT, IID_IAUDIORENDERCLIENT};
use crate::wasapi_io::{
    ComTaskAllocStep, com_created, com_error, com_hresult, com_not_impl, completed,
    query_simple_interface, read_guid, read_wave_format, step_com_task_alloc, write_u32_outcome,
    write_u64_outcome, write_zero_u64,
};
use crate::wasapi_render::pitch_for_sample_rate;

impl WasapiModule {
    pub(crate) fn invoke_audio_client(
        &self,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        match slot {
            7 => return self.audio_client_is_format_supported(handle, args, ctx),
            8 => return self.audio_client_get_mix_format(handle, args, ctx),
            10 if ctx.com_alloc_result.is_none() => return self.audio_client_start(handle),
            _ => {}
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        let outcome = match slot {
            0 => {
                let exists = match self.inner.lock_tables() {
                    Ok(t) => t.audio_clients.contains_key(&handle),
                    Err(err) => return completed(com_error(&err)),
                };
                // SAFETY: COM `QueryInterface` caller supplies valid `riid` and writable `ppv` pointers.
                unsafe {
                    query_simple_interface(
                        exists,
                        ComInterfaceId::AudioClient,
                        handle,
                        &[IID_IAUDIOCLIENT],
                        args,
                    )
                }
            }
            3 => self.audio_client_initialize(handle, args),
            4 => self.audio_client_get_buffer_size(handle, args),
            5 => self.audio_client_get_stream_latency(handle, args),
            6 => self.audio_client_get_current_padding(handle, args),
            9 => self.audio_client_get_device_period(handle, args),
            11 => self.audio_client_stop(handle),
            12 => self.audio_client_reset(handle),
            13 => self.audio_client_set_event_handle(handle, args),
            14 => self.audio_client_get_service(handle, args),
            _ => com_not_impl(),
        };
        completed(outcome)
    }

    fn audio_client_initialize(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(raw_share_mode), Some(stream_flags), Some(&hns_duration), Some(&fmt_ptr)) = (
            arg_u32_at(args, 0),
            arg_u32_at(args, 1),
            args.get(2),
            args.get(4),
        ) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let Some(share_mode) = AudioClientShareMode::from_raw(raw_share_mode) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let allow_resample = (stream_flags & AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM) != 0;
        if matches!(share_mode, AudioClientShareMode::Exclusive) && allow_resample {
            return com_hresult(HRESULT_E_INVALIDARG);
        }
        // SAFETY: COM `Initialize` caller supplies a valid readable `WAVEFORMATEX*` pointer.
        let (wfx, sub) = match unsafe { read_wave_format(fmt_ptr) } {
            Ok(parsed) => parsed,
            Err(err) => return com_error(&err),
        };
        let Some((format, encoding, block_align)) =
            parse_wasapi_client_format(wfx, sub, allow_resample)
        else {
            return com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT);
        };
        let min_frames = quantum_frames_for_rate(format.sample_rate_hz);
        let requested_frames = match frames_for_100ns(format.sample_rate_hz, hns_duration) {
            Ok(frames) => frames,
            Err(err) => return com_error(&err),
        };
        let buffer_frames = requested_frames.max(min_frames);
        let Ok(frame_count_usize) = usize::try_from(buffer_frames) else {
            return com_error(&AudioError::Overflow);
        };
        let Some(byte_len) = frame_count_usize.checked_mul(usize::from(block_align)) else {
            return com_error(&AudioError::Overflow);
        };
        let render_buffer = match GuestBuffer::new_zeroed(byte_len) {
            Ok(buf) => buf,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let resampler = if format.sample_rate_hz == OUTPUT_SAMPLE_RATE_HZ {
            None
        } else {
            match PitchResampler::new(
                OUTPUT_CHANNELS,
                pitch_for_sample_rate(format.sample_rate_hz),
            ) {
                Ok(resampler) => Some(resampler),
                Err(err) => {
                    eprintln!("uvr-hle-audio: WASAPI resampler init failed: {err}");
                    return com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT);
                }
            }
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let Ok(mut client) = client_arc.lock() else {
            return com_error(&AudioError::StatePoisoned);
        };
        if client.initialized {
            return com_hresult(AUDCLNT_E_ALREADY_INITIALIZED);
        }
        client.initialized = true;
        client.event_callback = (stream_flags & AUDCLNT_STREAMFLAGS_EVENTCALLBACK) != 0;
        client.format = format;
        client.encoding = encoding;
        client.block_align = block_align;
        client.buffer_frames = buffer_frames;
        client.resampler = resampler;
        client.render_buffer = Some(render_buffer);
        com_hresult(HRESULT_S_OK)
    }

    fn audio_client_get_buffer_size(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let frames = match client_arc.lock() {
            Ok(c) if c.initialized => c.buffer_frames,
            Ok(_) => return com_hresult(AUDCLNT_E_NOT_INITIALIZED),
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: COM `GetBufferSize` caller supplies writable `UINT32*` output pointer.
        unsafe { write_u32_outcome(out_ptr, frames) }
    }

    fn audio_client_get_stream_latency(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        match client_arc.lock() {
            Ok(c) if c.initialized => {}
            Ok(_) => return com_hresult(AUDCLNT_E_NOT_INITIALIZED),
            Err(_) => return com_error(&AudioError::StatePoisoned),
        }
        // SAFETY: COM `GetStreamLatency` caller supplies writable `REFERENCE_TIME*` output pointer.
        unsafe { write_u64_outcome(out_ptr, WASAPI_QUANTUM_DURATION_100NS) }
    }

    fn audio_client_get_current_padding(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => return com_error(&err),
        };
        let padding = match client_arc.lock() {
            Ok(mut c) if c.initialized => c.current_padding(Instant::now()),
            Ok(_) => return com_hresult(AUDCLNT_E_NOT_INITIALIZED),
            Err(_) => return com_error(&AudioError::StatePoisoned),
        };
        // SAFETY: COM `GetCurrentPadding` caller supplies writable `UINT32*` output pointer.
        unsafe { write_u32_outcome(out_ptr, padding) }
    }

    fn audio_client_is_format_supported(
        &self,
        handle: u64,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        let (Some(raw_mode), Some(&fmt_ptr), Some(&closest_ptr)) =
            (arg_u32_at(args, 0), args.get(1), args.get(2))
        else {
            return completed(com_hresult(HRESULT_E_INVALIDARG));
        };
        let Some(share_mode) = AudioClientShareMode::from_raw(raw_mode) else {
            return completed(com_hresult(HRESULT_E_INVALIDARG));
        };
        if let Err(err) = self.lookup_audio_client(handle) {
            return completed(com_error(&err));
        }
        if closest_ptr != 0 {
            if let Err(err) = validate_ptr_alignment::<u64>(closest_ptr) {
                return completed(com_error(&AudioError::from(err)));
            }
            // SAFETY: `closest_ptr` was validated non-null and 8-byte aligned above; caller owns `*closest_ptr`.
            unsafe { write_zero_u64(closest_ptr) };
        }
        // SAFETY: COM `IsFormatSupported` caller supplies a valid readable `WAVEFORMATEX*` pointer.
        let (wfx, sub) = match unsafe { read_wave_format(fmt_ptr) } {
            Ok(parsed) => parsed,
            Err(err) => return completed(com_error(&err)),
        };
        if parse_wasapi_client_format(wfx, sub, false).is_some() {
            if ctx.com_alloc_result.is_some() {
                return completed(ComCallOutcome {
                    status: ApiStatus::InvalidArgument,
                    return_value: 0,
                    created_object: None,
                });
            }
            return completed(com_hresult(HRESULT_S_OK));
        }
        if share_mode == AudioClientShareMode::Shared && closest_ptr != 0 {
            let mix_bytes = mix_stereo_48k_f32_extensible_bytes();
            // SAFETY: When `ctx.com_alloc_result` is `Some(ptr)` and non-zero, carrier allocated `mix_bytes.len()` bytes via `CoTaskMemAlloc`.
            return match unsafe { step_com_task_alloc(&mix_bytes, ctx) } {
                Ok(ComTaskAllocStep::Request(cb)) => cb,
                Ok(ComTaskAllocStep::OutOfMemory) => completed(com_hresult(HRESULT_E_OUTOFMEMORY)),
                Ok(ComTaskAllocStep::Allocated(addr)) => {
                    // SAFETY: `closest_ptr` was validated non-null and 8-byte aligned above; caller owns `*closest_ptr`.
                    if let Err(err) = unsafe { write_aligned::<u64>(closest_ptr, addr) } {
                        return completed(com_error(&AudioError::from(err)));
                    }
                    completed(com_hresult(HRESULT_S_FALSE))
                }
                Err(err) => completed(com_error(&err)),
            };
        }
        if ctx.com_alloc_result.is_some() {
            return completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        completed(com_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT))
    }

    fn audio_client_get_mix_format(
        &self,
        handle: u64,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        let Some(&out_ptr) = args.first() else {
            return completed(com_hresult(HRESULT_E_INVALIDARG));
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return completed(com_error(&AudioError::from(err)));
        }
        if let Err(err) = self.lookup_audio_client(handle) {
            // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
            unsafe { write_zero_u64(out_ptr) };
            return completed(com_error(&err));
        }
        let mix_bytes = mix_stereo_48k_f32_extensible_bytes();
        // SAFETY: When `ctx.com_alloc_result` is `Some(ptr)` and non-zero, carrier allocated `mix_bytes.len()` bytes via `CoTaskMemAlloc`.
        match unsafe { step_com_task_alloc(&mix_bytes, ctx) } {
            Ok(ComTaskAllocStep::Request(cb)) => cb,
            Ok(ComTaskAllocStep::OutOfMemory) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                completed(com_hresult(HRESULT_E_OUTOFMEMORY))
            }
            Ok(ComTaskAllocStep::Allocated(addr)) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                completed(unsafe { write_u64_outcome(out_ptr, addr) })
            }
            Err(err) => completed(com_error(&err)),
        }
    }

    fn audio_client_get_device_period(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&default_ptr), Some(&min_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = self.lookup_audio_client(handle) {
            return com_error(&err);
        }
        if default_ptr != 0 {
            // SAFETY: COM `GetDevicePeriod` caller supplies writable `REFERENCE_TIME*` when non-null.
            let res = unsafe { write_u64_outcome(default_ptr, WASAPI_QUANTUM_DURATION_100NS) };
            if res.return_value != HRESULT_S_OK {
                return res;
            }
        }
        if min_ptr != 0 {
            // SAFETY: COM `GetDevicePeriod` caller supplies writable `REFERENCE_TIME*` when non-null.
            return unsafe { write_u64_outcome(min_ptr, WASAPI_QUANTUM_DURATION_100NS) };
        }
        com_hresult(HRESULT_S_OK)
    }

    fn audio_client_get_service(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&riid_ptr), Some(&out_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        // SAFETY: COM `GetService` caller supplies a readable 16-byte `REFIID` pointer.
        let riid = match unsafe { read_guid(riid_ptr) } {
            Ok(guid) => guid,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        let client_arc = match self.lookup_audio_client(handle) {
            Ok(arc) => arc,
            Err(err) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_error(&err);
            }
        };
        match client_arc.lock() {
            Ok(c) if c.initialized => {}
            Ok(_) => {
                // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
                unsafe { write_zero_u64(out_ptr) };
                return com_hresult(AUDCLNT_E_NOT_INITIALIZED);
            }
            Err(_) => return com_error(&AudioError::StatePoisoned),
        }
        if riid == IID_IAUDIORENDERCLIENT {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let rc_handle = self.inner.alloc_handle(ComInterfaceId::AudioRenderClient);
            if tables
                .render_clients
                .insert(rc_handle, client_arc)
                .is_some()
            {
                return com_error(&AudioError::Overflow);
            }
            return com_created(ComInterfaceId::AudioRenderClient, rc_handle, 1);
        }
        // SAFETY: `out_ptr` was validated non-null and 8-byte aligned above; caller owns `*out_ptr`.
        unsafe { write_zero_u64(out_ptr) };
        com_hresult(HRESULT_E_NOINTERFACE)
    }
}
