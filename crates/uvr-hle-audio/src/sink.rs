// SPDX-License-Identifier: MIT

use uvr_runtime_core::{AudioBackend, AudioBuffer, RuntimeError};

#[derive(Clone, Copy)]
pub(crate) struct SilentAudioSink;

impl SilentAudioSink {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self
    }
}

impl AudioBackend for SilentAudioSink {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        Ok(())
    }
}
