// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::time::Duration;

use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::error::AudioError;

pub(crate) const MMDEVAPI_DLL_NAME: &str = "mmdevapi.dll";
pub(crate) const WASAPI_DEVICE_ID: &str = "{0.0.0.00000000}.{7b3d8f1a-4c2e-4a9b-9d1e-6f8a2c4b0e51}";
pub(crate) const WASAPI_FRIENDLY_NAME: &str = "UVR Audio Output";

pub(crate) const HNS_PER_SECOND: u64 = 10_000_000;
pub(crate) const WASAPI_QUANTUM_HZ: u32 = 100;
pub(crate) const WASAPI_QUANTUM_DURATION_100NS: u64 = HNS_PER_SECOND / 100;
pub(crate) const WASAPI_QUANTUM_DURATION: Duration =
    Duration::from_nanos(WASAPI_QUANTUM_DURATION_100NS * 100);
pub(crate) const WASAPI_OUTPUT_QUANTUM_FRAMES: u32 = OUTPUT_SAMPLE_RATE_HZ / WASAPI_QUANTUM_HZ;
pub(crate) const MAX_DYNAMIC_SPATIAL_OBJECTS: u32 = 128;

pub(crate) const HRESULT_S_FALSE: u64 = 0x0000_0001;
pub(crate) const HRESULT_STG_E_ACCESSDENIED: u64 = 0x8003_0005;
pub(crate) const HRESULT_CLASS_E_NOAGGREGATION: u64 = 0x8004_0110;
pub(crate) const HRESULT_CLASS_E_CLASSNOTAVAILABLE: u64 = 0x8004_0111;
pub(crate) const HRESULT_E_NOTFOUND: u64 = 0x8007_0490;

pub(crate) const AUDCLNT_E_NOT_INITIALIZED: u64 = 0x8889_0001;
pub(crate) const AUDCLNT_E_ALREADY_INITIALIZED: u64 = 0x8889_0002;
pub(crate) const AUDCLNT_E_NOT_STOPPED: u64 = 0x8889_0005;
pub(crate) const AUDCLNT_E_BUFFER_TOO_LARGE: u64 = 0x8889_0006;
pub(crate) const AUDCLNT_E_OUT_OF_ORDER: u64 = 0x8889_0007;
pub(crate) const AUDCLNT_E_UNSUPPORTED_FORMAT: u64 = 0x8889_0008;
pub(crate) const AUDCLNT_E_INVALID_SIZE: u64 = 0x8889_0009;
pub(crate) const AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED: u64 = 0x8889_0011;
pub(crate) const AUDCLNT_E_EVENTHANDLE_NOT_SET: u64 = 0x8889_0014;

pub(crate) const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
pub(crate) const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
pub(crate) const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x0000_0002;

pub(crate) const SPTLAUDCLNT_E_OUT_OF_ORDER: u64 = 0x8889_0101;
pub(crate) const SPTLAUDCLNT_E_RESOURCES_INVALIDATED: u64 = 0x8889_0102;
pub(crate) const SPTLAUDCLNT_E_NO_MORE_OBJECTS: u64 = 0x8889_0103;
pub(crate) const SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE: u64 = 0x8889_0107;
pub(crate) const SPTLAUDCLNT_E_STREAM_NOT_STOPPED: u64 = 0x8889_010A;
pub(crate) const SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE: u64 = 0x8889_010B;
pub(crate) const SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE: u64 = 0x8889_010C;

pub(crate) const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;
pub(crate) const ENDPOINT_FORM_FACTOR_SPEAKERS: u32 = 1;

#[must_use]
pub(crate) const fn quantum_frames_for_rate(sample_rate_hz: u32) -> u32 {
    let frames = sample_rate_hz / WASAPI_QUANTUM_HZ;
    if frames == 0 { 1 } else { frames }
}

pub(crate) fn frames_for_100ns(
    sample_rate_hz: u32,
    duration_100ns: u64,
) -> Result<u32, AudioError> {
    let numer = u128::from(duration_100ns)
        .checked_mul(u128::from(sample_rate_hz))
        .ok_or(AudioError::Overflow)?;
    let frames = numer / u128::from(HNS_PER_SECOND);
    u32::try_from(frames).map_err(|_| AudioError::Overflow)
}
