// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    arg_u32_at, read_aligned, read_bytes, validate_ptr_alignment, write_aligned, write_bytes,
};
use uvr_runtime_core::{
    ApiModule, ApiStatus, AudioBackend, AudioBackendConsumer, CallOutcome, ComCallOutcome,
    ComDispatcher, CreatedComObject, SymbolKey,
};

use crate::error::{
    AudioError, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL, HRESULT_S_OK,
    report_error,
};
use crate::xaudio2_abi::{
    DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE_HZ, Guid, IID_IUNKNOWN, IID_IXAUDIO2,
    WAVE_FORMAT_EXTENSIBLE, WAVEFORMATEX_WIRE_SIZE, WAVEFORMATEXTENSIBLE_MIN_CB_SIZE,
    WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET, WaveFormatEx, XAUDIO2_CREATE_ORDINAL, XAUDIO2_DLL_NAME,
    XAudio2PerformanceData,
};
use crate::xaudio2_state::{
    EngineState, MasteringVoiceState, SourceVoiceState, VoiceCommonState, XAudio2Inner,
    validate_wave_format,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum XAudio2Interface {
    Engine,
    MasteringVoice,
    SourceVoice,
}

impl XAudio2Interface {
    fn from_raw(iface_id: u32) -> Option<Self> {
        match ComInterfaceId::from_u32(iface_id) {
            Some(ComInterfaceId::XAudio2) => Some(Self::Engine),
            Some(ComInterfaceId::XAudio2MasteringVoice) => Some(Self::MasteringVoice),
            Some(ComInterfaceId::XAudio2SourceVoice) => Some(Self::SourceVoice),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct XAudio2Module {
    pub(crate) inner: Arc<XAudio2Inner>,
}

impl XAudio2Module {
    #[must_use]
    pub(crate) fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        Self {
            inner: Arc::new(XAudio2Inner::new(fallback)),
        }
    }

    fn query_engine_interface(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
            return com_error(&AudioError::from(err));
        }
        let exists = match self.inner.lock_tables() {
            Ok(tables) => tables.engines.contains_key(&handle),
            Err(err) => return com_error(&err),
        };
        if !exists {
            // SAFETY: Validated non-null and 8-byte aligned above; caller owns `ppv_ptr`.
            if let Err(err) = unsafe { write_aligned::<u64>(ppv_ptr, 0) } {
                report_error(&AudioError::from(err));
            }
            return com_error(&AudioError::InvalidHandle);
        }
        // SAFETY: Unavoidable across the COM FFI boundary because `riid_ptr` arrives as a raw
        // integer address. `read_aligned` verifies non-null, alignment, and non-overflowing bounds;
        // caller guarantees initialized `Guid`.
        let riid = match unsafe { read_aligned::<Guid>(riid_ptr) } {
            Ok(riid) => riid,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        if riid == IID_IUNKNOWN || riid == IID_IXAUDIO2 {
            return ComCallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_S_OK,
                created_object: Some(CreatedComObject {
                    iface_id: ComInterfaceId::XAudio2.as_u32(),
                    handle,
                    out_arg_index: 1,
                    flags: 0,
                }),
            };
        }
        // SAFETY: Validated non-null and 8-byte aligned above; caller owns `ppv_ptr`.
        if let Err(err) = unsafe { write_aligned::<u64>(ppv_ptr, 0) } {
            return com_error(&AudioError::from(err));
        }
        com_hresult(HRESULT_E_NOINTERFACE)
    }

    fn create_mastering_voice(&self, engine_handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&out_ptr), Some(raw_channels), Some(raw_rate)) =
            (args.first(), arg_u32_at(args, 1), arg_u32_at(args, 2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        let channels = if raw_channels == 0 {
            u32::from(DEFAULT_CHANNELS)
        } else {
            raw_channels
        };
        let sample_rate = if raw_rate == 0 {
            DEFAULT_SAMPLE_RATE_HZ
        } else {
            raw_rate
        };
        let common = match VoiceCommonState::new(engine_handle, channels, sample_rate) {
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
        let handle = self
            .inner
            .alloc_handle(ComInterfaceId::XAudio2MasteringVoice);
        let Entry::Vacant(vacant) = tables.mastering_voices.entry(handle) else {
            return com_error(&AudioError::Overflow);
        };
        let created = *vacant.insert_entry(MasteringVoiceState { common }).key();
        ComCallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::XAudio2MasteringVoice.as_u32(),
                handle: created,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }

    fn create_source_voice(&self, engine_handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&out_ptr), Some(&fmt_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return com_error(&AudioError::from(err));
        }
        if fmt_ptr == 0 {
            return com_error(&AudioError::InvalidArgument);
        }
        // SAFETY: Unavoidable across the COM FFI boundary because `pSourceFormat` arrives as a
        // potentially unaligned packed 18-byte `WAVEFORMATEX` pointer. `read_bytes::<18>` verifies
        // non-null and non-overflowing bounds and performs an unaligned 18-byte read.
        let raw_wfx = match unsafe { read_bytes::<WAVEFORMATEX_WIRE_SIZE>(fmt_ptr) } {
            Ok(bytes) => bytes,
            Err(err) => return com_error(&AudioError::from(err)),
        };
        let wfx = WaveFormatEx::from_le_bytes(raw_wfx);
        let subformat = if wfx.format_tag == WAVE_FORMAT_EXTENSIBLE {
            if wfx.cb_size < WAVEFORMATEXTENSIBLE_MIN_CB_SIZE {
                return com_error(&AudioError::InvalidArgument);
            }
            let Some(sub_ptr) = fmt_ptr.checked_add(WAVEFORMATEXTENSIBLE_SUBFORMAT_OFFSET) else {
                return com_error(&AudioError::Overflow);
            };
            // SAFETY: For `WAVE_FORMAT_EXTENSIBLE` with `cbSize >= 22`, the caller passes a
            // 40-byte `WAVEFORMATEXTENSIBLE` structure whose `SubFormat` GUID starts at offset 24.
            match unsafe { read_bytes::<16>(sub_ptr) } {
                Ok(guid_bytes) => Some(Guid::from_le_bytes(guid_bytes)),
                Err(err) => return com_error(&AudioError::from(err)),
            }
        } else {
            None
        };
        let (format, codec) = match validate_wave_format(wfx, subformat) {
            Ok(validated) => validated,
            Err(err) => return com_error(&err),
        };
        let common = match VoiceCommonState::new(
            engine_handle,
            u32::from(format.channels),
            format.sample_rate_hz,
        ) {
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
        let handle = self.inner.alloc_handle(ComInterfaceId::XAudio2SourceVoice);
        let Entry::Vacant(vacant) = tables.source_voices.entry(handle) else {
            return com_error(&AudioError::Overflow);
        };
        let created = *vacant
            .insert_entry(SourceVoiceState {
                common,
                format,
                codec,
                started: false,
                started_at: None,
                completed_samples: 0,
                queued_buffers: VecDeque::new(),
                frequency_ratio: 1.0,
                phase_q32: 0,
            })
            .key();
        ComCallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::XAudio2SourceVoice.as_u32(),
                handle: created,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }

    fn set_engine_running(&self, handle: u64, running: bool) -> ComCallOutcome {
        let now = Instant::now();
        let mut stopped_voices = Vec::new();
        {
            let mut tables = match self.inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_error(&err),
            };
            let Some(engine) = tables.engines.get_mut(&handle) else {
                return com_error(&AudioError::InvalidHandle);
            };
            let was_running = engine.running;
            engine.running = running;
            for (&voice_id, voice) in &mut tables.source_voices {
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
        }
        if !stopped_voices.is_empty() {
            let backend = self.inner.backend();
            for voice_id in stopped_voices {
                if let Err(err) = backend.remove_voice(voice_id) {
                    eprintln!("uvr-hle-audio: audio backend voice stop failed: {err}");
                }
            }
        } else if running {
            self.inner.notify_mixer();
        }
        com_hresult(HRESULT_S_OK)
    }

    fn invoke_engine(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => self.query_engine_interface(handle, args),
            3 | 4 | 10 | 12 => com_hresult(HRESULT_S_OK),
            5 => self.create_source_voice(handle, args),
            7 => self.create_mastering_voice(handle, args),
            8 | 9 => self.set_engine_running(handle, slot == 8),
            11 => self.get_performance_data(handle, args),
            _ => com_not_impl(),
        }
    }

    fn get_performance_data(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let (active, total) = match self.inner.lock_tables() {
            Ok(tables) => {
                let Some(engine) = tables.engines.get(&handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                let owned_total = tables
                    .source_voices
                    .values()
                    .filter(|v| v.common.engine_handle == handle)
                    .count();
                let owned_active = if engine.running {
                    tables
                        .source_voices
                        .values()
                        .filter(|v| v.common.engine_handle == handle && v.started)
                        .count()
                } else {
                    0
                };
                let Ok(total_u32) = u32::try_from(owned_total) else {
                    return com_error(&AudioError::Overflow);
                };
                let Ok(active_u32) = u32::try_from(owned_active) else {
                    return com_error(&AudioError::Overflow);
                };
                (active_u32, total_u32)
            }
            Err(err) => return com_error(&err),
        };
        let perf = XAudio2PerformanceData {
            active_source_voice_count: active,
            total_source_voice_count: total,
            ..XAudio2PerformanceData::default()
        };
        let bytes = perf.to_le_bytes();
        // SAFETY: Unavoidable across the COM FFI boundary because `pPerfData` arrives as a raw
        // integer address. `write_bytes` verifies non-null and non-overflowing bounds and writes
        // the exact packed 64-byte `XAUDIO2_PERFORMANCE_DATA` layout.
        match unsafe { write_bytes(out_ptr, &bytes) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }
}

impl ApiModule for XAudio2Module {
    fn dll_name(&self) -> &'static str {
        XAUDIO2_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let is_create = match symbol {
            SymbolKey::Name(name) => name == "XAudio2Create",
            SymbolKey::Ordinal(ord) => *ord == XAUDIO2_CREATE_ORDINAL,
        };
        if !is_create {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        }
        let Some(&out_ptr) = args.first() else {
            return CallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_E_INVALIDARG,
                created_object: None,
            };
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return call_error(&AudioError::from(err));
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return call_error(&err),
        };
        let handle = self.inner.alloc_handle(ComInterfaceId::XAudio2);
        let Entry::Vacant(vacant) = tables.engines.entry(handle) else {
            return call_error(&AudioError::Overflow);
        };
        let created = *vacant.insert_entry(EngineState { running: true }).key();
        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::XAudio2.as_u32(),
                handle: created,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }
}

impl ComDispatcher for XAudio2Module {
    fn handles_interface(&self, iface_id: u32) -> bool {
        XAudio2Interface::from_raw(iface_id).is_some()
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match XAudio2Interface::from_raw(iface_id) {
            Some(XAudio2Interface::Engine) => self.invoke_engine(handle, slot, args),
            Some(XAudio2Interface::MasteringVoice) => {
                self.invoke_mastering_voice(handle, slot, args)
            }
            Some(XAudio2Interface::SourceVoice) => self.invoke_source_voice(handle, slot, args),
            None => com_not_impl(),
        }
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        let Some(iface) = XAudio2Interface::from_raw(iface_id) else {
            return;
        };
        match self.inner.lock_tables() {
            Ok(mut tables) => match iface {
                XAudio2Interface::Engine => tables.engines.retain(|&id, _| id != handle),
                XAudio2Interface::MasteringVoice => {
                    tables.mastering_voices.retain(|&id, _| id != handle);
                }
                XAudio2Interface::SourceVoice => {
                    tables.source_voices.retain(|&id, _| id != handle);
                }
            },
            Err(err) => report_error(&err),
        }
        if iface == XAudio2Interface::SourceVoice
            && let Err(err) = self.inner.backend().remove_voice(handle)
        {
            eprintln!("uvr-hle-audio: audio backend voice cleanup failed: {err}");
        }
    }

    fn shutdown(&self) {
        self.inner.detach_backend();
    }
}

impl AudioBackendConsumer for XAudio2Module {
    fn attach_audio_backend(&self, backend: Arc<dyn AudioBackend>) {
        self.inner.attach_backend(backend);
    }
}

fn call_error(err: &AudioError) -> CallOutcome {
    report_error(err);
    CallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub(crate) fn com_error(err: &AudioError) -> ComCallOutcome {
    report_error(err);
    ComCallOutcome {
        status: err.api_status(),
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub(crate) const fn com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) const fn com_not_impl() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}
