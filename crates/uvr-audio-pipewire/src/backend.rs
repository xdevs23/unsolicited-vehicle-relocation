// SPDX-License-Identifier: MIT

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::FileTypeExt;
use std::path::PathBuf;
use std::sync::Arc;

use rustix::event::{EventfdFlags, eventfd};
use uvr_actor::{Intake, ReactorHandle, ReplySender, spawn_reactor};
use uvr_audio_codec::{
    AudioCodecError, PcmSampleFormat, convert_to_stereo_48k_f32, decode_pcm_to_f32,
};
use uvr_runtime_core::{
    AudioBackend, AudioBuffer, AudioDemandSource, OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ,
    RuntimeError, TelemetryConsumer, TelemetrySink,
};

use crate::error::PipeWireError;
use crate::reactor::{PipeWireCommand, PipeWireReactor};
use crate::rt_process::STEREO_CHANNELS;

const SYSTEM_PIPEWIRE_RUNTIME_DIR: &str = "/run/pipewire";

pub struct PipeWireAudioSink {
    reactor: Option<ReactorHandle<PipeWireCommand>>,
}

impl PipeWireAudioSink {
    #[must_use]
    pub fn new() -> Self {
        let reactor = match eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK) {
            Ok(fd) => {
                let backend = PipeWireReactor::new(Arc::new(fd));
                match spawn_reactor("uvr-audio-pw", Intake::unbounded(), backend) {
                    Ok(handle) => Some(handle),
                    Err(err) => {
                        eprintln!("uvr-audio-pipewire: failed to spawn control reactor: {err}");
                        None
                    }
                }
            }
            Err(err) => {
                eprintln!("uvr-audio-pipewire: failed to create eventfd: {err}");
                None
            }
        };
        Self { reactor }
    }

    fn reactor(&self) -> Result<&ReactorHandle<PipeWireCommand>, PipeWireError> {
        self.reactor
            .as_ref()
            .ok_or(PipeWireError::ReactorUnavailable)
    }

    pub fn try_connect(&self) -> Result<bool, PipeWireError> {
        self.reactor()?
            .ask(|reply| PipeWireCommand::TryConnect { reply })
            .map_err(|_| PipeWireError::ReactorUnavailable)?
    }

    fn push_quantum(
        &self,
        source_id: u64,
        voices: Vec<(u64, Vec<f32>)>,
    ) -> Result<(), RuntimeError> {
        self.reactor()
            .map_err(|err| err.to_runtime_error())?
            .ask(|reply| PipeWireCommand::SubmitQuantum {
                source_id,
                voices,
                reply,
            })
            .map_err(|_| PipeWireError::ReactorUnavailable.to_runtime_error())?
    }

    fn ask_unit(
        &self,
        build: impl FnOnce(ReplySender<()>) -> PipeWireCommand,
    ) -> Result<(), RuntimeError> {
        self.reactor()
            .map_err(|err| err.to_runtime_error())?
            .ask(build)
            .map_err(|_| PipeWireError::ReactorUnavailable.to_runtime_error())
    }
}

impl Drop for PipeWireAudioSink {
    fn drop(&mut self) {
        if let Some(handle) = self.reactor.take()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-audio-pipewire: failed waiting for control reactor shutdown: {err}");
        }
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
        self.push_quantum(0, vec![(0, stereo)])
    }

    fn submit_voice_frames(
        &self,
        voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        let sanitized = sanitize_stereo_f32(stereo_48k_f32);
        if sanitized.is_empty() {
            return Ok(());
        }
        self.push_quantum(voice_id, vec![(voice_id, sanitized)])
    }

    fn submit_source_quantum(
        &self,
        source_id: u64,
        voices: &[(u64, Vec<f32>)],
    ) -> Result<(), RuntimeError> {
        let sanitized: Vec<(u64, Vec<f32>)> = voices
            .iter()
            .map(|(voice_id, stereo)| (*voice_id, sanitize_stereo_f32(stereo)))
            .filter(|(_, stereo)| !stereo.is_empty())
            .collect();
        self.push_quantum(source_id, sanitized)
    }

    fn attach_demand_source(&self, source: AudioDemandSource) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::AttachDemandSource { source, reply })
    }

    fn detach_demand_source(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::DetachDemandSource { source_id, reply })
    }

    fn activate_stream(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::ActivateStream { source_id, reply })
    }

    fn deactivate_stream(&self, source_id: u64) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::DeactivateStream { source_id, reply })
    }

    fn remove_voice(&self, voice_id: u64) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::RemoveVoice { voice_id, reply })
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        self.ask_unit(|reply| PipeWireCommand::Flush { reply })
    }
}

impl TelemetryConsumer for PipeWireAudioSink {
    fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        let attached = self.reactor().and_then(|reactor| {
            reactor
                .tell(PipeWireCommand::AttachTelemetry { sink })
                .map_err(|_| PipeWireError::ReactorUnavailable)
        });
        if let Err(err) = attached {
            eprintln!("uvr-audio-pipewire: playback telemetry unavailable: {err}");
        }
    }
}

fn sanitize_stereo_f32(stereo: &[f32]) -> Vec<f32> {
    let usable = stereo.len() - (stereo.len() % STEREO_CHANNELS);
    stereo[..usable]
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect()
}

fn decode_buffer_to_stereo_48k(buffer: &AudioBuffer) -> Result<Vec<f32>, PipeWireError> {
    let fmt = buffer.format;
    if fmt.sample_rate_hz == OUTPUT_SAMPLE_RATE_HZ
        && fmt.channels == OUTPUT_CHANNELS
        && fmt.bits_per_sample == 32
    {
        let frame_bytes = STEREO_CHANNELS * 4;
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

pub(crate) fn pipewire_socket_available() -> bool {
    let remote = env::var_os("PIPEWIRE_REMOTE");
    let pw_dir = env::var_os("PIPEWIRE_RUNTIME_DIR");
    let xdg_dir = env::var_os("XDG_RUNTIME_DIR");
    pipewire_socket_candidates(remote.as_deref(), pw_dir.as_deref(), xdg_dir.as_deref())
        .into_iter()
        .any(|path| fs::metadata(path).is_ok_and(|meta| meta.file_type().is_socket()))
}
