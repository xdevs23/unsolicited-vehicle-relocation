// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::AudioFormat;

use crate::error::AudioError;
use crate::sink::SilentAudioSink;
use crate::xaudio2_abi::{
    WAVE_FORMAT_ADPCM, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM,
    WAVE_FORMAT_XMA2, WaveFormatEx, XAUDIO2_END_OF_STREAM, XAUDIO2_LOOP_INFINITE, XAudio2Buffer,
    XAudio2FilterParameters,
};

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
            channel_volumes,
            output_matrices: HashMap::new(),
        })
    }
}

pub(crate) struct MasteringVoiceState {
    pub(crate) common: VoiceCommonState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QueuedAudioBuffer {
    pub(crate) total_frames: u64,
    pub(crate) played_frames: u64,
    pub(crate) loop_count: u32,
    pub(crate) context: u64,
    pub(crate) end_of_stream: bool,
}

impl QueuedAudioBuffer {
    pub(crate) fn from_xaudio2_buffer(xbuf: XAudio2Buffer, bytes_per_frame: u32) -> Self {
        let frame_bytes = bytes_per_frame.max(1);
        let raw_frames = u64::from(xbuf.audio_bytes / frame_bytes);
        let play_frames = if xbuf.play_length > 0 {
            u64::from(xbuf.play_length)
        } else {
            raw_frames.saturating_sub(u64::from(xbuf.play_begin))
        };
        let total_frames = if xbuf.loop_count == 0 || xbuf.loop_count == XAUDIO2_LOOP_INFINITE {
            play_frames
        } else {
            let loop_frames = if xbuf.loop_length > 0 {
                u64::from(xbuf.loop_length)
            } else {
                play_frames.saturating_sub(u64::from(xbuf.loop_begin))
            };
            play_frames.saturating_add(loop_frames.saturating_mul(u64::from(xbuf.loop_count)))
        };
        Self {
            total_frames,
            played_frames: 0,
            loop_count: xbuf.loop_count,
            context: xbuf.context,
            end_of_stream: (xbuf.flags & XAUDIO2_END_OF_STREAM) != 0,
        }
    }
}

pub(crate) struct SourceVoiceState {
    pub(crate) common: VoiceCommonState,
    pub(crate) format: AudioFormat,
    pub(crate) block_align: u16,
    pub(crate) started: bool,
    pub(crate) started_at: Option<Instant>,
    pub(crate) completed_samples: u64,
    pub(crate) queued_buffers: VecDeque<QueuedAudioBuffer>,
    pub(crate) frequency_ratio: f32,
}

impl SourceVoiceState {
    pub(crate) fn bytes_per_frame(&self) -> u32 {
        if self.block_align > 0 {
            u32::from(self.block_align)
        } else {
            u32::from(self.format.channels)
                .saturating_mul(u32::from(self.format.bits_per_sample).div_ceil(8))
                .max(1)
        }
    }

    pub(crate) fn advance_clock(&mut self, now: Instant, engine_running: bool) {
        if !self.started || !engine_running {
            self.started_at = None;
            return;
        }
        if self.queued_buffers.is_empty() {
            self.started_at = Some(now);
            return;
        }
        let Some(since) = self.started_at else {
            self.started_at = Some(now);
            return;
        };
        let rate = u64::from(self.common.sample_rate);
        if rate == 0 {
            self.started_at = Some(now);
            return;
        }
        let elapsed = now.saturating_duration_since(since);
        let secs_samples = elapsed.as_secs().saturating_mul(rate);
        let subsec_samples = u64::from(elapsed.subsec_nanos()).saturating_mul(rate) / 1_000_000_000;
        let mut budget = secs_samples.saturating_add(subsec_samples);
        if budget == 0 {
            return;
        }
        let mut advanced = 0u64;
        let mut eos_drained = false;
        while budget > 0 {
            let Some(front) = self.queued_buffers.front_mut() else {
                break;
            };
            if front.loop_count == XAUDIO2_LOOP_INFINITE {
                advanced = advanced.saturating_add(budget);
                break;
            }
            let remaining = front.total_frames.saturating_sub(front.played_frames);
            if budget < remaining {
                front.played_frames = front.played_frames.saturating_add(budget);
                advanced = advanced.saturating_add(budget);
                break;
            }
            budget -= remaining;
            advanced = advanced.saturating_add(remaining);
            if let Some(finished) = self.queued_buffers.pop_front()
                && finished.end_of_stream
                && self.queued_buffers.is_empty()
            {
                eos_drained = true;
            }
        }
        self.completed_samples = self.completed_samples.saturating_add(advanced);
        if self.queued_buffers.is_empty() || eos_drained {
            self.started_at = Some(now);
        } else {
            let whole_secs = advanced / rate;
            let rem_nanos = (advanced % rate).saturating_mul(1_000_000_000) / rate;
            let step =
                Duration::from_secs(whole_secs).saturating_add(Duration::from_nanos(rem_nanos));
            self.started_at = Some(match since.checked_add(step) {
                Some(t) => t.min(now),
                None => now,
            });
        }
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
}

pub(crate) struct XAudio2Inner {
    next_handle: AtomicU64,
    tables: Mutex<XAudio2Tables>,
    pub(crate) sink: SilentAudioSink,
}

impl XAudio2Inner {
    pub(crate) fn new(sink: SilentAudioSink) -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            tables: Mutex::new(XAudio2Tables {
                engines: HashMap::new(),
                mastering_voices: HashMap::new(),
                source_voices: HashMap::new(),
            }),
            sink,
        }
    }

    pub(crate) fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle.fetch_add(1, Ordering::Relaxed);
        XAUDIO2_HANDLE_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
    }

    pub(crate) fn lock_tables(&self) -> Result<MutexGuard<'_, XAudio2Tables>, AudioError> {
        self.tables.lock().map_err(|_| AudioError::StatePoisoned)
    }
}

pub(crate) fn validate_wave_format(wfx: WaveFormatEx) -> Result<(AudioFormat, u16), AudioError> {
    if wfx.channels == 0 || wfx.samples_per_sec == 0 {
        return Err(AudioError::InvalidArgument);
    }
    let bits_per_sample = match wfx.format_tag {
        WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT | WAVE_FORMAT_EXTENSIBLE => {
            if wfx.block_align == 0 || wfx.bits_per_sample == 0 {
                return Err(AudioError::InvalidArgument);
            }
            wfx.bits_per_sample
        }
        WAVE_FORMAT_ADPCM => {
            if wfx.block_align == 0 {
                return Err(AudioError::InvalidArgument);
            }
            if wfx.bits_per_sample == 0 {
                4
            } else {
                wfx.bits_per_sample
            }
        }
        WAVE_FORMAT_XMA2 => {
            if wfx.bits_per_sample == 0 {
                16
            } else {
                wfx.bits_per_sample
            }
        }
        _ => return Err(AudioError::InvalidArgument),
    };
    Ok((
        AudioFormat {
            sample_rate_hz: wfx.samples_per_sec,
            channels: wfx.channels,
            bits_per_sample,
        },
        wfx.block_align,
    ))
}
