// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use uvr_actor::{ActorHandle, AskError, ConsistentCell, Intake, ReplySender, spawn};
use uvr_audio_codec::{
    PcmSampleFormat, Xma2StreamDecoder, decode_console_ima_adpcm_to_f32, decode_ima_adpcm_to_f32,
    decode_ms_adpcm_to_f32, decode_pcm_to_f32,
};
use uvr_runtime_core::{AudioBackend, AudioFormat};

use crate::error::{AudioActorRole, AudioError};
use crate::xaudio2_abi::{
    Guid, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_ADPCM,
    WAVE_FORMAT_CONSOLE_IMA_ADPCM, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT,
    WAVE_FORMAT_IMA_ADPCM, WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WaveFormatEx,
    XAudio2FilterParameters,
};
use crate::xaudio2_actor::{XAudio2Actor, XAudio2Command};
use crate::xaudio2_filter::VoiceFilterState;
use crate::xaudio2_graph::submix_has_filter_tail;
use crate::xaudio2_mixer::{QueuedAudioBuffer, advance_voice_at};
use crate::xaudio2_mixer_reactor::MixerReactorHandle;
use crate::xaudio2_routing::pump_engine_routed_voices;

pub(crate) struct EngineState {
    pub(crate) running: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct VoiceSend {
    pub(crate) dest_handle: u64,
    pub(crate) use_filter: bool,
    pub(crate) filter: Option<XAudio2FilterParameters>,
    pub(crate) filter_state: VoiceFilterState,
}

impl VoiceSend {
    pub(crate) fn new(dest_handle: u64, use_filter: bool) -> Self {
        Self {
            dest_handle,
            use_filter,
            filter: None,
            filter_state: VoiceFilterState::default(),
        }
    }
}

pub(crate) struct VoiceCommonState {
    pub(crate) engine_handle: u64,
    pub(crate) creation_flags: u32,
    pub(crate) channels: u32,
    pub(crate) sample_rate: u32,
    pub(crate) volume: f32,
    pub(crate) filter: XAudio2FilterParameters,
    pub(crate) filter_state: VoiceFilterState,
    pub(crate) channel_volumes: Vec<f32>,
    pub(crate) output_matrices: HashMap<u64, (u32, u32, Vec<f32>)>,
    pub(crate) sends: Option<Vec<VoiceSend>>,
}

impl VoiceCommonState {
    pub(crate) fn new(
        engine_handle: u64,
        creation_flags: u32,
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
            creation_flags,
            channels,
            sample_rate,
            volume: 1.0,
            filter: XAudio2FilterParameters::default(),
            filter_state: VoiceFilterState::default(),
            channel_volumes,
            output_matrices: HashMap::new(),
            sends: None,
        })
    }
}

pub(crate) struct MasteringVoiceState {
    pub(crate) common: VoiceCommonState,
}

pub(crate) struct SubmixVoiceState {
    pub(crate) common: VoiceCommonState,
    pub(crate) processing_stage: u32,
    pub(crate) last_pumped_at: Option<Instant>,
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
    pub(crate) max_frequency_ratio: f32,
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
    pub(crate) submix_voices: HashMap<u64, SubmixVoiceState>,
    pub(crate) source_voices: HashMap<u64, SourceVoiceState>,
}

impl XAudio2Tables {
    pub(crate) fn new() -> Self {
        Self {
            engines: HashMap::new(),
            mastering_voices: HashMap::new(),
            submix_voices: HashMap::new(),
            source_voices: HashMap::new(),
        }
    }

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

    pub(crate) fn remove_dest_references(&mut self, dest_handle: u64) {
        for voice in self.source_voices.values_mut() {
            if let Some(sends) = &mut voice.common.sends {
                sends.retain(|s| s.dest_handle != dest_handle);
            }
            drop(voice.common.output_matrices.remove(&dest_handle));
        }
        for submix in self.submix_voices.values_mut() {
            if let Some(sends) = &mut submix.common.sends {
                sends.retain(|s| s.dest_handle != dest_handle);
            }
            drop(submix.common.output_matrices.remove(&dest_handle));
        }
    }

    pub(crate) fn pump_active_voices(&mut self, now: Instant) -> (Vec<(u64, Vec<f32>)>, bool) {
        let mut rendered = Vec::new();
        let mut has_active = false;
        let running_engines: Vec<u64> = self
            .engines
            .iter()
            .filter(|(_, e)| e.running)
            .map(|(&id, _)| id)
            .collect();
        let mut routed_engines: Vec<u64> = Vec::new();
        let voice_ids: Vec<u64> = self.source_voices.keys().copied().collect();
        for voice_id in voice_ids {
            let Some((engine_handle, has_sends)) = self
                .source_voices
                .get(&voice_id)
                .map(|v| (v.common.engine_handle, v.common.sends.is_some()))
            else {
                continue;
            };
            if !running_engines.contains(&engine_handle) {
                continue;
            }
            if has_sends {
                if !routed_engines.contains(&engine_handle) {
                    routed_engines.push(engine_handle);
                }
                continue;
            }
            let (master_handle, master_gain) = self.mastering_for_engine(engine_handle);
            let Some(voice) = self.source_voices.get_mut(&voice_id) else {
                continue;
            };
            if !voice.started || voice.queued_buffers.is_empty() {
                continue;
            }
            let mut stereo = Vec::new();
            advance_voice_at(voice, now, true, master_gain, master_handle, &mut stereo);
            if master_handle.is_some() && !stereo.is_empty() {
                rendered.push((voice_id, stereo));
            }
            if voice.started && !voice.queued_buffers.is_empty() {
                has_active = true;
            }
        }
        for submix in self.submix_voices.values() {
            let eh = submix.common.engine_handle;
            if running_engines.contains(&eh)
                && !routed_engines.contains(&eh)
                && submix_has_filter_tail(submix)
            {
                routed_engines.push(eh);
            }
        }
        for engine_handle in routed_engines {
            pump_engine_routed_voices(
                self,
                engine_handle,
                now,
                &mut rendered,
                Some(&mut has_active),
            );
        }
        (rendered, has_active)
    }
}

pub(crate) fn submit_rendered_chunks(backend: &dyn AudioBackend, chunks: &[(u64, Vec<f32>)]) {
    for (voice_handle, stereo) in chunks {
        if !stereo.is_empty()
            && let Err(err) = backend.submit_voice_frames(*voice_handle, stereo)
        {
            eprintln!("uvr-hle-audio: audio backend submit failed: {err}");
        }
    }
}

pub(crate) fn pump_actor_active_voices(
    actor: &ActorHandle<XAudio2Command>,
    backend: &dyn AudioBackend,
    now: Instant,
) -> Result<bool, AskError> {
    let (rendered, has_active) =
        actor.ask(|reply| XAudio2Command::PumpActiveVoices { now, reply })?;
    submit_rendered_chunks(backend, &rendered);
    Ok(has_active)
}

pub(crate) struct XAudio2Inner {
    actor: Option<ActorHandle<XAudio2Command>>,
    backend: ConsistentCell<Arc<dyn AudioBackend>>,
    fallback: Arc<dyn AudioBackend>,
    pub(crate) mixer: ConsistentCell<Option<Arc<MixerReactorHandle>>>,
}

impl XAudio2Inner {
    pub(crate) fn new_arc(fallback: Arc<dyn AudioBackend>) -> Arc<Self> {
        let actor = match spawn("uvr-xaudio2", Intake::unbounded(), XAudio2Actor::new()) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn xaudio2 actor: {err}");
                None
            }
        };
        Arc::new(Self {
            actor,
            backend: ConsistentCell::new(Arc::clone(&fallback)),
            fallback,
            mixer: ConsistentCell::new(None),
        })
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, AudioError>
    where
        F: FnOnce(ReplySender<R>) -> XAudio2Command,
        R: Send + 'static,
    {
        let Some(actor) = &self.actor else {
            return Err(AudioError::ActorUnavailable {
                actor: AudioActorRole::XAudio2,
            });
        };
        actor
            .ask(build)
            .map_err(|source| AudioError::ActorAskFailed {
                actor: AudioActorRole::XAudio2,
                source,
            })
    }

    pub(crate) fn backend(&self) -> Arc<dyn AudioBackend> {
        Arc::clone(&self.backend.read())
    }

    pub(crate) fn attach_backend(&self, backend: Arc<dyn AudioBackend>) {
        let prev = self.backend.modify(|cur| (backend, Arc::clone(cur)));
        drop(prev);
        if self.mixer.read().is_none()
            && let Some(actor) = &self.actor
            && let Some(spawned) =
                MixerReactorHandle::spawn(actor.downgrade(), self.backend.reader())
        {
            let candidate = Arc::new(spawned);
            let extra = self.mixer.modify(|cur| match cur {
                Some(existing) => (Some(Arc::clone(existing)), Some(Arc::clone(&candidate))),
                None => (Some(Arc::clone(&candidate)), None),
            });
            if let Some(unused) = extra {
                unused.stop_and_wait();
            }
        }
        self.notify_mixer();
    }

    pub(crate) fn notify_mixer(&self) {
        if let Some(mixer) = self.mixer.read().as_ref() {
            mixer.notify();
        }
    }

    pub(crate) fn submit_rendered(&self, chunks: &[(u64, Vec<f32>)]) {
        if chunks.is_empty() {
            return;
        }
        let backend = self.backend();
        submit_rendered_chunks(backend.as_ref(), chunks);
    }

    pub(crate) fn detach_backend(&self) {
        let prev_mixer = self.mixer.modify(|cur| (None, cur.clone()));
        if let Some(mixer) = prev_mixer {
            mixer.stop_and_wait();
        }
        let prev = self
            .backend
            .modify(|cur| (Arc::clone(&self.fallback), Arc::clone(cur)));
        if let Err(err) = prev.flush() {
            eprintln!("uvr-hle-audio: audio backend flush on shutdown failed: {err}");
        }
    }
}

impl Drop for XAudio2Inner {
    fn drop(&mut self) {
        let prev_mixer = self.mixer.modify(|cur| (None, cur.clone()));
        if let Some(mixer) = prev_mixer {
            mixer.stop_and_wait();
        }
        if let Some(actor) = self.actor.take()
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-audio: xaudio2 actor stop failed: {err}");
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
