// SPDX-License-Identifier: MIT

use uvr_registry_core::Capability;

use crate::error::RuntimeError;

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
}

pub struct AudioBackendSlot;

impl Capability for AudioBackendSlot {
    type Object = Box<dyn AudioBackend>;
}
