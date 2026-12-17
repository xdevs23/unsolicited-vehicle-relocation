// SPDX-License-Identifier: MIT

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::FileTypeExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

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

enum TransportState {
    Uninitialized,
    Active(PipeWireStreamHandle),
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

    #[must_use]
    pub fn is_live_pipewire(&self) -> bool {
        self.transport.lock().is_ok_and(|state| match &*state {
            TransportState::Active(handle) => handle.is_connected(),
            TransportState::Uninitialized | TransportState::SilentFallback => false,
        })
    }

    pub fn try_connect(&self) -> Result<bool, PipeWireError> {
        let mut transport = self
            .transport
            .lock()
            .map_err(|_| PipeWireError::LockPoisoned)?;
        match &*transport {
            TransportState::Active(handle) if handle.is_connected() => return Ok(true),
            TransportState::Active(_) => {
                *transport = TransportState::SilentFallback;
                return Ok(false);
            }
            TransportState::SilentFallback => return Ok(false),
            TransportState::Uninitialized => {}
        }
        if !pipewire_socket_available() {
            eprintln!("uvr-audio-pipewire: PipeWire socket not found; using silent audio drain");
            *transport = TransportState::SilentFallback;
            return Ok(false);
        }
        match PipeWireLib::load()
            .and_then(|lib| PipeWireStreamHandle::connect(lib, Arc::clone(&self.ring)))
        {
            Ok(handle) => {
                eprintln!(
                    "uvr-audio-pipewire: connected live PipeWire playback stream ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                );
                *transport = TransportState::Active(handle);
                Ok(true)
            }
            Err(err) => {
                eprintln!("uvr-audio-pipewire: falling back to silent audio drain: {err}");
                *transport = TransportState::SilentFallback;
                Ok(false)
            }
        }
    }

    fn lock_ring(&self) -> Result<MutexGuard<'_, AudioMixRing>, RuntimeError> {
        self.ring
            .lock()
            .map_err(|_| PipeWireError::LockPoisoned.to_runtime_error())
    }

    fn ensure_connected(&self) -> Result<bool, RuntimeError> {
        self.try_connect().map_err(|err| err.to_runtime_error())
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
        let is_live = self.ensure_connected()?;
        let mut ring = self.lock_ring()?;
        if !is_live {
            ring.drain_silent_clock(Instant::now());
        }
        ring.push_sanitized_voice_stereo_f32(0, &stereo);
        Ok(())
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        if stereo_48k_f32.is_empty() {
            return Ok(());
        }
        let is_live = self.ensure_connected()?;
        let usable = stereo_48k_f32.len() - (stereo_48k_f32.len() % usize::from(OUTPUT_CHANNELS));
        if usable == 0 {
            return Ok(());
        }
        let sanitized: Vec<f32> = stereo_48k_f32[..usable]
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
        let mut ring = self.lock_ring()?;
        if !is_live {
            ring.drain_silent_clock(Instant::now());
        }
        ring.push_sanitized_voice_stereo_f32(voice_id, &sanitized);
        Ok(())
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

    fn queued_frames(&self) -> Result<u64, RuntimeError> {
        let is_live = self.is_live_pipewire();
        let mut ring = self.lock_ring()?;
        if !is_live {
            ring.drain_silent_clock(Instant::now());
        }
        Ok(ring.queued_frames())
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

pub(crate) fn resolve_pipewire_socket_path(
    remote: Option<&OsStr>,
    pw_runtime_dir: Option<&OsStr>,
    xdg_runtime_dir: Option<&OsStr>,
) -> PathBuf {
    let remote_name = remote
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsStr::new("pipewire-0"));
    let runtime_dir = pw_runtime_dir
        .filter(|v| !v.is_empty())
        .or_else(|| xdg_runtime_dir.filter(|v| !v.is_empty()))
        .unwrap_or_else(|| OsStr::new("/run/pipewire"));
    PathBuf::from(runtime_dir).join(remote_name)
}

pub(crate) fn pipewire_socket_available() -> bool {
    let remote = env::var_os("PIPEWIRE_REMOTE");
    let pw_dir = env::var_os("PIPEWIRE_RUNTIME_DIR");
    let xdg_dir = env::var_os("XDG_RUNTIME_DIR");
    let path =
        resolve_pipewire_socket_path(remote.as_deref(), pw_dir.as_deref(), xdg_dir.as_deref());
    fs::metadata(path).is_ok_and(|meta| meta.file_type().is_socket())
}
