// SPDX-License-Identifier: MIT

use uvr_guest_mem::write_bytes;
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult};
use crate::xaudio2_abi::XAudio2PerformanceData;
use crate::xaudio2_actor::XAudio2Command;

impl XAudio2Module {
    pub(crate) fn get_performance_data(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let (active, total, submix_active) = match self
            .inner
            .ask(|reply| XAudio2Command::GetPerformanceData { handle, reply })
        {
            Ok(Ok(triple)) => triple,
            Ok(Err(err)) | Err(err) => return com_error(&err),
        };
        let perf = XAudio2PerformanceData {
            active_source_voice_count: active,
            total_source_voice_count: total,
            active_submix_voice_count: submix_active,
            ..XAudio2PerformanceData::default()
        };
        let bytes = perf.to_le_bytes();
        // SAFETY: Unavoidable across the COM FFI boundary because `pPerfData` arrives as a raw
        // integer address. `write_bytes` verifies non-null and non-overflowing bounds and writes
        // the exact packed 64-byte `XAUDIO2_PERFORMANCE_DATA` layout.
        match unsafe { write_bytes(out_ptr, &bytes) } {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(&AudioError::from(err)),
        }
    }
}
