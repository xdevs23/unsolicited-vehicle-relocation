// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_runtime_core::{ApiStatus, AudioBackend, AudioBuffer, RuntimeError};

use crate::xaudio2_abi::XAUDIO2_DLL_NAME;

struct SilentSinkState {
    queued_frames: u64,
}

#[derive(Clone)]
pub(crate) struct SilentAudioSink {
    state: Arc<Mutex<SilentSinkState>>,
}

impl SilentAudioSink {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(SilentSinkState { queued_frames: 0 })),
        }
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, SilentSinkState>, RuntimeError> {
        self.state.lock().map_err(|_| RuntimeError::Api {
            module: XAUDIO2_DLL_NAME,
            status: ApiStatus::Fault,
        })
    }
}

impl AudioBackend for SilentAudioSink {
    fn submit_buffer(&self, _buffer: AudioBuffer) -> Result<(), RuntimeError> {
        let mut state = self.lock_state()?;
        state.queued_frames = 0;
        Ok(())
    }

    fn flush(&self) -> Result<(), RuntimeError> {
        let mut state = self.lock_state()?;
        state.queued_frames = 0;
        Ok(())
    }

    fn queued_frames(&self) -> Result<u64, RuntimeError> {
        let state = self.lock_state()?;
        Ok(state.queued_frames)
    }
}
