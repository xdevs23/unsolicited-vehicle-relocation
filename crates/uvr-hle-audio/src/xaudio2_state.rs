// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::Instant;

use uvr_audio_codec::{
    PcmSampleFormat, Xma2StreamDecoder, decode_console_ima_adpcm_to_f32, decode_ima_adpcm_to_f32,
    decode_ms_adpcm_to_f32, decode_pcm_to_f32,
};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{AudioBackend, AudioFormat};

use crate::error::AudioError;
use crate::xaudio2_abi::{
    Guid, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_ADPCM,
    WAVE_FORMAT_CONSOLE_IMA_ADPCM, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT,
    WAVE_FORMAT_IMA_ADPCM, WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WaveFormatEx,
    XAudio2FilterParameters,
};
use crate::xaudio2_filter::VoiceFilterState;
use crate::xaudio2_mixer::{MixerThread, QueuedAudioBuffer, advance_voice_at};

const XAUDIO2_HANDLE_PREFIX: u64 = 0x5841_0000_0000_0000;

pub(crate) struct EngineState {
    pub(crate) running: bool,
}

pub(crate) struct VoiceCommonState {
    pub(crate) engine_handle: u64,
    pub(crate) channels: u32,
    pub(crate) sample_rate: u32,
    pub(crate) volume: f32,
    pub(crate) filter: XAudio2FilterParameters,
    pub(crate) output_filter: XAudio2FilterParameters,
    pub(crate) filter_state: VoiceFilterState,
    pub(crate) output_filter_state: VoiceFilterState,
    pub(crate) channel_volumes: Vec<f32>,
    pub(crate) output_matrices: HashMap<u64, (u32, u32, Vec<f32>)>,
}

impl VoiceCommonState {
    pub(crate) fn new(
        engine_handle: u64,
        channels: u32,
        sample_rate: u32,
    ) -> Result<Self, AudioError> {
        let ch_count = usize::try_from(channels).map_err(|_| AudioError::Overflow)?;
        let mut channel_volumes = Vec::new();
        channel_volumes
            .try_reserve_exact(ch_count)
            .map_err(|_| AudioError::OutOfMemory)?;
        channel_volumes.resize(ch_count, 1.0);
        Ok(Self {
            engine_handle,
            channels,
            sample_rate,
            volume: 1.0,
            filter: XAudio2FilterParameters::default(),
            output_filter: XAudio2FilterParameters::default(),
            filter_state: VoiceFilterState::default(),
            output_filter_state: VoiceFilterState::default(),
            channel_volumes,
            output_matrices: HashMap::new(),
        })
    }
}

pub(crate) struct MasteringVoiceState {
    pub(crate) common: VoiceCommonState,
}

pub(crate) enum SourceCodec {
    Pcm(PcmSampleFormat),
    Adpcm { block_align: u16 },
    ImaAdpcm { block_align: u16 },
    ConsoleImaAdpcm,
    Xma2(Xma2StreamDecoder),
}

impl SourceCodec {
    pub(crate) fn decode_to_f32(
        &mut self,
        raw_bytes: &[u8],
        channels: u16,
    ) -> Result<Vec<f32>, AudioError> {
        match self {
            Self::Pcm(pcm_fmt) => decode_pcm_to_f32(raw_bytes, *pcm_fmt, channels)
                .map_err(|_| AudioError::InvalidArgument),
            Self::Adpcm { block_align } => {
                decode_ms_adpcm_to_f32(raw_bytes, channels, *block_align)
                    .map_err(|_| AudioError::InvalidArgument)
            }
            Self::ImaAdpcm { block_align } => {
                decode_ima_adpcm_to_f32(raw_bytes, channels, *block_align)
                    .map_err(|_| AudioError::InvalidArgument)
            }
            Self::ConsoleImaAdpcm => decode_console_ima_adpcm_to_f32(raw_bytes, channels)
                .map_err(|_| AudioError::InvalidArgument),
            Self::Xma2(decoder) => Ok(decoder.decode_packets_f32(raw_bytes)),
        }
    }
}

pub(crate) struct SourceVoiceState {
    pub(crate) common: VoiceCommonState,
    pub(crate) format: AudioFormat,
    pub(crate) codec: SourceCodec,
    pub(crate) started: bool,
    pub(crate) started_at: Option<Instant>,
    pub(crate) completed_samples: u64,
    pub(crate) queued_buffers: VecDeque<QueuedAudioBuffer>,
    pub(crate) frequency_ratio: f32,
    pub(crate) phase_q32: u64,
}

impl SourceVoiceState {
    pub(crate) fn advance_clock(&mut self, now: Instant, engine_running: bool) {
        let mut discard = Vec::new();
        advance_voice_at(self, now, engine_running, 1.0, None, &mut discard);
    }
}

pub(crate) struct XAudio2Tables {
    pub(crate) engines: HashMap<u64, EngineState>,
    pub(crate) mastering_voices: HashMap<u64, MasteringVoiceState>,
    pub(crate) source_voices: HashMap<u64, SourceVoiceState>,
}

impl XAudio2Tables {
    pub(crate) fn is_engine_running(&self, engine_handle: u64) -> bool {
        self.engines
            .get(&engine_handle)
            .is_some_and(|engine| engine.running)
    }

    pub(crate) fn mastering_for_engine(&self, engine_handle: u64) -> (Option<u64>, f32) {
        self.mastering_voices
            .iter()
            .find(|(_, v)| v.common.engine_handle == engine_handle)
            .map_or((None, 1.0), |(&handle, v)| {
                let gain = if v.common.volume.is_finite() {
                    v.common.volume
                } else {
                    1.0
                };
                (Some(handle), gain)
            })
    }
}

pub(crate) struct XAudio2Inner {
    next_handle: AtomicU64,
    tables: Mutex<XAudio2Tables>,
    backend: RwLock<Arc<dyn AudioBackend>>,
    fallback: Arc<dyn AudioBackend>,
    mixer: Mutex<Option<MixerThread>>,
}

impl XAudio2Inner {
    pub(crate) fn new(fallback: Arc<dyn AudioBackend>) -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            tables: Mutex::new(XAudio2Tables {
                engines: HashMap::new(),
                mastering_voices: HashMap::new(),
                source_voices: HashMap::new(),
            }),
            backend: RwLock::new(Arc::clone(&fallback)),
            fallback,
            mixer: Mutex::new(None),
        }
    }

    pub(crate) fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        XAUDIO2_HANDLE_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    pub(crate) fn lock_tables(&self) -> Result<MutexGuard<'_, XAudio2Tables>, AudioError> {
        self.tables.lock().map_err(|_| AudioError::StatePoisoned)
    }

    pub(crate) fn backend(&self) -> Arc<dyn AudioBackend> {
        self.backend
            .read()
            .map_or_else(|_| Arc::clone(&self.fallback), |guard| Arc::clone(&guard))
    }

    pub(crate) fn attach_backend(self: &Arc<Self>, backend: Arc<dyn AudioBackend>) {
        if let Ok(mut slot) = self.backend.write() {
            *slot = backend;
        }
        if let Ok(mut mixer_slot) = self.mixer.lock()
            && mixer_slot.is_none()
        {
            *mixer_slot = MixerThread::spawn(Arc::downgrade(self));
        }
        self.notify_mixer();
    }

    pub(crate) fn notify_mixer(&self) {
        if let Ok(mixer_slot) = self.mixer.lock()
            && let Some(mixer) = mixer_slot.as_ref()
        {
            mixer.notify();
        }
    }

    pub(crate) fn submit_rendered(&self, chunks: &[(u64, Vec<f32>)]) {
        if chunks.is_empty() {
            return;
        }
        let backend = self.backend();
        for (voice_handle, stereo) in chunks {
            if !stereo.is_empty()
                && let Err(err) = backend.submit_voice_frames(*voice_handle, stereo)
            {
                eprintln!("uvr-hle-audio: audio backend submit failed: {err}");
            }
        }
    }

    pub(crate) fn pump_active_voices(&self, now: Instant) -> bool {
        let mut rendered = Vec::new();
        let mut has_active = false;
        if let Ok(mut tables) = self.tables.lock() {
            let voice_ids: Vec<u64> = tables.source_voices.keys().copied().collect();
            for voice_id in voice_ids {
                let Some(engine_handle) = tables
                    .source_voices
                    .get(&voice_id)
                    .map(|v| v.common.engine_handle)
                else {
                    continue;
                };
                if !tables.is_engine_running(engine_handle) {
                    continue;
                }
                let (master_handle, master_gain) = tables.mastering_for_engine(engine_handle);
                let Some(voice) = tables.source_voices.get_mut(&voice_id) else {
                    continue;
                };
                if !voice.started || voice.queued_buffers.is_empty() {
                    continue;
                }
                let mut stereo = Vec::new();
                advance_voice_at(voice, now, true, master_gain, master_handle, &mut stereo);
                if !stereo.is_empty() {
                    rendered.push((voice_id, stereo));
                }
                if voice.started && !voice.queued_buffers.is_empty() {
                    has_active = true;
                }
            }
        }
        self.submit_rendered(&rendered);
        has_active
    }

    pub(crate) fn detach_backend(&self) {
        if let Ok(mut mixer_slot) = self.mixer.lock()
            && let Some(mut mixer) = mixer_slot.take()
        {
            mixer.stop_and_join();
        }
        let prev = if let Ok(mut slot) = self.backend.write() {
            Some(std::mem::replace(&mut *slot, Arc::clone(&self.fallback)))
        } else {
            None
        };
        if let Some(active) = prev
            && let Err(err) = active.flush()
        {
            eprintln!("uvr-hle-audio: audio backend flush on shutdown failed: {err}");
        }
    }
}

impl Drop for XAudio2Inner {
    fn drop(&mut self) {
        if let Ok(mut mixer_slot) = self.mixer.lock()
            && let Some(mut mixer) = mixer_slot.take()
        {
            mixer.stop_and_join();
        }
    }
}

pub(crate) fn validate_wave_format(
    wfx: WaveFormatEx,
    subformat: Option<Guid>,
) -> Result<(AudioFormat, SourceCodec), AudioError> {
    if wfx.channels == 0 || wfx.samples_per_sec == 0 {
        return Err(AudioError::InvalidArgument);
    }
    let (bits_per_sample, codec) = match wfx.format_tag {
        WAVE_FORMAT_PCM => {
            if wfx.block_align == 0 || wfx.bits_per_sample == 0 {
                return Err(AudioError::InvalidArgument);
            }
            let fmt = PcmSampleFormat::from_pcm_bits(wfx.bits_per_sample)
                .map_err(|_| AudioError::InvalidArgument)?;
            (wfx.bits_per_sample, SourceCodec::Pcm(fmt))
        }
        WAVE_FORMAT_IEEE_FLOAT => {
            if wfx.block_align == 0 || wfx.bits_per_sample == 0 {
                return Err(AudioError::InvalidArgument);
            }
            let fmt = PcmSampleFormat::from_float_bits(wfx.bits_per_sample)
                .map_err(|_| AudioError::InvalidArgument)?;
            (wfx.bits_per_sample, SourceCodec::Pcm(fmt))
        }
        WAVE_FORMAT_EXTENSIBLE => {
            if wfx.block_align == 0 || wfx.bits_per_sample == 0 {
                return Err(AudioError::InvalidArgument);
            }
            let fmt = match subformat {
                Some(KSDATAFORMAT_SUBTYPE_PCM) => {
                    PcmSampleFormat::from_pcm_bits(wfx.bits_per_sample)
                        .map_err(|_| AudioError::InvalidArgument)?
                }
                Some(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) => {
                    PcmSampleFormat::from_float_bits(wfx.bits_per_sample)
                        .map_err(|_| AudioError::InvalidArgument)?
                }
                _ => return Err(AudioError::InvalidArgument),
            };
            (wfx.bits_per_sample, SourceCodec::Pcm(fmt))
        }
        WAVE_FORMAT_ADPCM => {
            if wfx.block_align == 0 {
                return Err(AudioError::InvalidArgument);
            }
            let bits = if wfx.bits_per_sample == 0 {
                4
            } else {
                wfx.bits_per_sample
            };
            (
                bits,
                SourceCodec::Adpcm {
                    block_align: wfx.block_align,
                },
            )
        }
        WAVE_FORMAT_IMA_ADPCM => {
            if wfx.block_align == 0 || (wfx.bits_per_sample != 0 && wfx.bits_per_sample != 4) {
                return Err(AudioError::InvalidArgument);
            }
            (
                4,
                SourceCodec::ImaAdpcm {
                    block_align: wfx.block_align,
                },
            )
        }
        WAVE_FORMAT_CONSOLE_IMA_ADPCM => {
            if wfx.bits_per_sample != 0 && wfx.bits_per_sample != 4 {
                return Err(AudioError::InvalidArgument);
            }
            (4, SourceCodec::ConsoleImaAdpcm)
        }
        WAVE_FORMAT_XMA2 => {
            let bits = if wfx.bits_per_sample == 0 {
                16
            } else {
                wfx.bits_per_sample
            };
            let decoder = Xma2StreamDecoder::new(wfx.channels, wfx.samples_per_sec)
                .map_err(|_| AudioError::InvalidArgument)?;
            (bits, SourceCodec::Xma2(decoder))
        }
        _ => return Err(AudioError::InvalidArgument),
    };
    Ok((
        AudioFormat {
            sample_rate_hz: wfx.samples_per_sec,
            channels: wfx.channels,
            bits_per_sample,
        },
        codec,
    ))
}
