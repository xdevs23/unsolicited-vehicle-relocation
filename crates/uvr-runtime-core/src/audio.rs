// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_registry_core::Capability;

use crate::api::ApiStatus;
use crate::error::RuntimeError;

pub const OUTPUT_SAMPLE_RATE_HZ: u32 = 48_000;
pub const OUTPUT_CHANNELS: u16 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioBuffer {
    pub format: AudioFormat,
    pub frames: u32,
    pub samples: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioPacing {
    MonotonicFallback,
    DeviceDemand,
}

pub trait AudioDemandListener: Send + Sync {
    fn request_quantum(&self);
    fn pacing_changed(&self, pacing: AudioPacing);

    fn reissue_quantum(&self) {
        self.request_quantum();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDemandCadence {
    OnDemand,
    PeriodPaced { last_tick_at: Option<Instant> },
}

pub struct AudioDemandSource {
    pub source_id: u64,
    pub period_frames: usize,
    pub cadence: AudioDemandCadence,
    pub listener: Arc<dyn AudioDemandListener>,
}

pub trait AudioBackend: Send + Sync {
    fn submit_buffer(&self, buffer: AudioBuffer) -> Result<(), RuntimeError>;
    fn flush(&self) -> Result<(), RuntimeError>;

    fn submit_voice_frames(
        &self,
        _voice_id: u64,
        stereo_48k_f32: &[f32],
    ) -> Result<(), RuntimeError> {
        let frame_count = stereo_48k_f32.len() / usize::from(OUTPUT_CHANNELS);
        let frames = u32::try_from(frame_count).map_err(|_| RuntimeError::Api {
            module: "audio",
            status: ApiStatus::InvalidArgument,
        })?;
        let mut samples = Vec::with_capacity(stereo_48k_f32.len().saturating_mul(4));
        for &sample in stereo_48k_f32 {
            samples.extend_from_slice(&sample.to_le_bytes());
        }
        self.submit_buffer(AudioBuffer {
            format: AudioFormat {
                sample_rate_hz: OUTPUT_SAMPLE_RATE_HZ,
                channels: OUTPUT_CHANNELS,
                bits_per_sample: 32,
            },
            frames,
            samples,
        })
    }

    fn submit_source_quantum(
        &self,
        _source_id: u64,
        voices: &[(u64, Vec<f32>)],
    ) -> Result<(), RuntimeError> {
        voices
            .iter()
            .filter(|(_, stereo)| !stereo.is_empty())
            .try_for_each(|(voice_id, stereo)| self.submit_voice_frames(*voice_id, stereo))
    }

    fn attach_demand_source(&self, _source: AudioDemandSource) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn detach_demand_source(&self, _source_id: u64) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn activate_stream(&self, _source_id: u64) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn deactivate_stream(&self, _source_id: u64) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn remove_voice(&self, _voice_id: u64) -> Result<(), RuntimeError> {
        Ok(())
    }
}

pub struct AudioBackendSlot;

impl Capability for AudioBackendSlot {
    type Object = Arc<dyn AudioBackend>;
}

pub trait AudioBackendConsumer: Send + Sync {
    fn attach_audio_backend(&self, backend: Arc<dyn AudioBackend>);
}

pub struct AudioBackendConsumerSlot;

impl Capability for AudioBackendConsumerSlot {
    type Object = Box<dyn AudioBackendConsumer>;
}
