// SPDX-License-Identifier: MIT

use std::sync::Arc;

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

pub trait AudioBackend: Send + Sync {
    fn submit_buffer(&self, buffer: AudioBuffer) -> Result<(), RuntimeError>;
    fn flush(&self) -> Result<(), RuntimeError>;
    fn queued_frames(&self) -> Result<u64, RuntimeError>;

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
