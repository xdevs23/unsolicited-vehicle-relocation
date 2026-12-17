// SPDX-License-Identifier: MIT

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::mem;
use std::os::unix::fs::FileTypeExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use uvr_audio_codec::{
    AudioCodecError, PcmSampleFormat, convert_to_stereo_48k_f32, decode_pcm_to_f32,
};
use uvr_runtime_core::{
    AudioBackend, AudioBuffer, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ, RuntimeError,
};

use crate::error::PipeWireError;
use crate::ffi_abi::PipeWireLib;
use crate::ffi_stream::PipeWireStreamHandle;
use crate::ring::AudioMixRing;

const RETRY_INTERVAL: Duration = Duration::from_secs(1);
const SYSTEM_PIPEWIRE_RUNTIME_DIR: &str = "/run/pipewire";

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetryReason {
    SocketUnavailable,
    ConnectFailed,
    StreamFailed,
}

enum TransportState {
    Uninitialized,
    Active(PipeWireStreamHandle),
    RetryLater {
        next_retry: Instant,
        reason: RetryReason,
    },
    SilentFallback,
}

pub struct PipeWireAudioSink {
    ring: Arc<Mutex<AudioMixRing>>,
    transport: Mutex<TransportState>,
}

impl PipeWireAudioSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: Arc::new(Mutex::new(AudioMixRing::new())),
            transport: Mutex::new(TransportState::Uninitialized),
        }
    }

    pub fn try_connect(&self) -> Result<bool, PipeWireError> {
        let now = Instant::now();
        let mut stale_handle = None;
        let is_streaming = {
            let mut transport = self
                .transport
                .lock()
                .map_err(|_| PipeWireError::LockPoisoned)?;
            let prev_reason = match &*transport {
                TransportState::Active(handle) if !handle.is_failed() => {
                    return Ok(handle.is_streaming());
                }
                TransportState::Active(_) => {
                    let prev = mem::replace(
                        &mut *transport,
                        TransportState::RetryLater {
                            next_retry: now + RETRY_INTERVAL,
                            reason: RetryReason::StreamFailed,
                        },
                    );
                    if let TransportState::Active(handle) = prev {
                        stale_handle = Some(handle);
                    }
                    None
                }
                TransportState::RetryLater { next_retry, .. } if now < *next_retry => {
                    return Ok(false);
                }
                TransportState::RetryLater { reason, .. } => Some(*reason),
                TransportState::SilentFallback => return Ok(false),
                TransportState::Uninitialized => None,
            };
            if stale_handle.is_some() {
                false
            } else if !pipewire_socket_available() {
                if prev_reason != Some(RetryReason::SocketUnavailable) {
                    eprintln!(
                        "uvr-audio-pipewire: PipeWire socket not found; using silent audio drain and retrying"
                    );
                }
                *transport = TransportState::RetryLater {
                    next_retry: now + RETRY_INTERVAL,
                    reason: RetryReason::SocketUnavailable,
                };
                false
            } else {
                let suppress_error_log = prev_reason == Some(RetryReason::StreamFailed);
                match PipeWireLib::load().and_then(|lib| {
                    PipeWireStreamHandle::connect(lib, Arc::clone(&self.ring), suppress_error_log)
                }) {
                    Ok(handle) => {
                        let streaming = handle.is_streaming();
                        if !suppress_error_log {
                            eprintln!(
                                "uvr-audio-pipewire: initiated PipeWire playback stream connection ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                            );
                        }
                        *transport = TransportState::Active(handle);
                        streaming
                    }
                    Err(err) if err.is_permanent_library_error() => {
                        eprintln!(
                            "uvr-audio-pipewire: falling back permanently to silent audio drain: {err}"
                        );
                        *transport = TransportState::SilentFallback;
                        false
                    }
                    Err(err) => {
                        if prev_reason != Some(RetryReason::ConnectFailed) {
                            eprintln!(
                                "uvr-audio-pipewire: PipeWire stream connect failed ({err}); using silent audio drain and retrying"
                            );
                        }
                        *transport = TransportState::RetryLater {
                            next_retry: now + RETRY_INTERVAL,
                            reason: RetryReason::ConnectFailed,
                        };
                        false
                    }
                }
            }
        };
        drop(stale_handle);
        Ok(is_streaming)
    }

    fn lock_ring(&self) -> Result<MutexGuard<'_, AudioMixRing>, RuntimeError> {
        self.ring
            .lock()
            .map_err(|_| PipeWireError::LockPoisoned.to_runtime_error())
    }

    fn ensure_connected(&self) -> Result<bool, RuntimeError> {
        self.try_connect().map_err(|err| err.to_runtime_error())
    }

    fn push_voice_stereo_f32(&self, voice_id: u64, samples: &[f32]) -> Result<(), RuntimeError> {
        let is_streaming = self.ensure_connected()?;
        let mut ring = self.lock_ring()?;
        let now = Instant::now();
        if is_streaming {
            ring.reset_silent_clock(now);
        } else {
            ring.drain_silent_clock(now);
        }
        ring.push_sanitized_voice_stereo_f32(voice_id, samples);
        Ok(())
    }
}

impl Default for PipeWireAudioSink {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioBackend for PipeWireAudioSink {
    fn submit_buffer(&self, buffer: AudioBuffer) -> Result<(), RuntimeError> {
        if buffer.samples.is_empty() {
            return Ok(());
        }
        let stereo = decode_buffer_to_stereo_48k(&buffer).map_err(|err| err.to_runtime_error())?;
        if stereo.is_empty() {
            return Ok(());
        }
        self.push_voice_stereo_f32(0, &stereo)
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        if stereo_48k_f32.is_empty() {
            return Ok(());
        }
        let usable = stereo_48k_f32.len() - (stereo_48k_f32.len() % usize::from(OUTPUT_CHANNELS));
        if usable == 0 {
            return Ok(());
        }
        let sanitized: Vec<f32> = stereo_48k_f32[..usable]
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
        self.push_voice_stereo_f32(voice_id, &sanitized)
    }

    fn remove_voice(&self, voice_id: u64) -> Result<(), RuntimeError> {
        let mut ring = self.lock_ring()?;
        ring.remove_voice(voice_id);
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        let mut ring = self.lock_ring()?;
        ring.flush();
        Ok(())
    }
}

fn decode_buffer_to_stereo_48k(buffer: &AudioBuffer) -> Result<Vec<f32>, PipeWireError> {
    let fmt = buffer.format;
    if fmt.sample_rate_hz == OUTPUT_SAMPLE_RATE_HZ
        && fmt.channels == OUTPUT_CHANNELS
        && fmt.bits_per_sample == 32
    {
        let frame_bytes = usize::from(OUTPUT_CHANNELS) * 4;
        if !buffer.samples.len().is_multiple_of(frame_bytes) {
            return Err(PipeWireError::Codec {
                source: AudioCodecError::InvalidFrameSlice,
            });
        }
        return Ok(buffer
            .samples
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| {
                let s = f32::from_le_bytes(c);
                if s.is_finite() { s } else { 0.0 }
            })
            .collect());
    }
    let sample_fmt = if fmt.bits_per_sample == 32 {
        PcmSampleFormat::F32
    } else {
        PcmSampleFormat::from_pcm_bits(fmt.bits_per_sample)
            .map_err(|source| PipeWireError::Codec { source })?
    };
    let decoded = decode_pcm_to_f32(&buffer.samples, sample_fmt, fmt.channels)
        .map_err(|source| PipeWireError::Codec { source })?;
    convert_to_stereo_48k_f32(
        &decoded,
        fmt.channels,
        fmt.sample_rate_hz,
        OUTPUT_SAMPLE_RATE_HZ,
        &[],
        1.0,
    )
    .map_err(|source| PipeWireError::Codec { source })
}

pub(crate) fn pipewire_socket_candidates(
    remote: Option<&OsStr>,
    pw_runtime_dir: Option<&OsStr>,
    xdg_runtime_dir: Option<&OsStr>,
) -> Vec<PathBuf> {
    let remote_name = remote
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsStr::new("pipewire-0"));
    if let Some(pw_dir) = pw_runtime_dir.filter(|v| !v.is_empty()) {
        return vec![PathBuf::from(pw_dir).join(remote_name)];
    }
    let system_socket = PathBuf::from(SYSTEM_PIPEWIRE_RUNTIME_DIR).join(remote_name);
    match xdg_runtime_dir.filter(|v| !v.is_empty()) {
        Some(xdg_dir) => {
            let xdg_socket = PathBuf::from(xdg_dir).join(remote_name);
            if xdg_socket == system_socket {
                vec![xdg_socket]
            } else {
                vec![xdg_socket, system_socket]
            }
        }
        None => vec![system_socket],
    }
}

fn pipewire_socket_available() -> bool {
    let remote = env::var_os("PIPEWIRE_REMOTE");
    let pw_dir = env::var_os("PIPEWIRE_RUNTIME_DIR");
    let xdg_dir = env::var_os("XDG_RUNTIME_DIR");
    pipewire_socket_candidates(remote.as_deref(), pw_dir.as_deref(), xdg_dir.as_deref())
        .into_iter()
        .any(|path| fs::metadata(path).is_ok_and(|meta| meta.file_type().is_socket()))
}
