// SPDX-License-Identifier: MIT

use uvr_guest_mem::write_bytes;
use uvr_runtime_core::ComCallOutcome;

use crate::error::{AudioError, HRESULT_E_INVALIDARG};
use crate::xaudio2::{XAudio2Module, com_error, com_hresult};
use crate::xaudio2_abi::XAudio2PerformanceData;

impl XAudio2Module {
    pub(crate) fn get_performance_data(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let Some(&out_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let (active, total, submix_active) = match self.inner.lock_tables() {
            Ok(tables) => {
                let Some(engine) = tables.engines.get(&handle) else {
                    return com_error(&AudioError::InvalidHandle);
                };
                let owned_total = tables
                    .source_voices
                    .values()
                    .filter(|v| v.common.engine_handle == handle)
                    .count();
                let (owned_active, owned_submix) = if engine.running {
                    let active_sources = tables
                        .source_voices
                        .values()
                        .filter(|v| v.common.engine_handle == handle && v.started)
                        .count();
                    let active_submixes = tables
                        .submix_voices
                        .values()
                        .filter(|v| v.common.engine_handle == handle)
                        .count();
                    (active_sources, active_submixes)
                } else {
                    (0, 0)
                };
                let (Ok(total_u32), Ok(active_u32), Ok(submix_u32)) = (
                    u32::try_from(owned_total),
                    u32::try_from(owned_active),
                    u32::try_from(owned_submix),
                ) else {
                    return com_error(&AudioError::Overflow);
                };
                (active_u32, total_u32, submix_u32)
            }
            Err(err) => return com_error(&err),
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
