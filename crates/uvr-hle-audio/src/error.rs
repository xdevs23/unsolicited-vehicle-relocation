// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;

use uvr_guest_mem::GuestMemError;
use uvr_runtime_core::{ApiStatus, CarrierVmError};

pub(crate) const HRESULT_S_OK: u64 = 0x0000_0000;
pub(crate) const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub(crate) const HRESULT_E_NOINTERFACE: u64 = 0x8000_4002;
pub(crate) const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub(crate) const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub(crate) const HRESULT_E_OUTOFMEMORY: u64 = 0x8007_000E;
pub(crate) const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;
pub(crate) const XAUDIO2_E_INVALID_CALL: u64 = 0x8896_0001;

#[derive(Debug)]
pub enum AudioError {
    NullPointer,
    InvalidAlignment { alignment: u64 },
    InvalidArgument,
    InvalidHandle,
    OutOfMemory,
    Overflow,
    StatePoisoned,
    SystemPageSizeUnavailable,
    MmapFailed { source: io::Error },
    CarrierEventFailed { source: CarrierVmError },
}

impl AudioError {
    #[must_use]
    pub const fn to_hresult(&self) -> u64 {
        match self {
            Self::NullPointer => HRESULT_E_POINTER,
            Self::InvalidAlignment { .. } | Self::InvalidArgument | Self::InvalidHandle => {
                HRESULT_E_INVALIDARG
            }
            Self::OutOfMemory
            | Self::MmapFailed { .. }
            | Self::CarrierEventFailed {
                source: CarrierVmError::OutOfMemory,
            } => HRESULT_E_OUTOFMEMORY,
            Self::Overflow
            | Self::StatePoisoned
            | Self::SystemPageSizeUnavailable
            | Self::CarrierEventFailed { .. } => HRESULT_E_FAIL,
        }
    }

    #[must_use]
    pub const fn api_status(&self) -> ApiStatus {
        match self {
            Self::StatePoisoned => ApiStatus::Fault,
            Self::NullPointer
            | Self::InvalidAlignment { .. }
            | Self::InvalidArgument
            | Self::InvalidHandle
            | Self::OutOfMemory
            | Self::Overflow
            | Self::SystemPageSizeUnavailable
            | Self::MmapFailed { .. }
            | Self::CarrierEventFailed { .. } => ApiStatus::Ok,
        }
    }
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullPointer => f.write_str("null pointer passed to audio HLE API"),
            Self::InvalidAlignment { alignment } => {
                write!(f, "pointer or buffer alignment {alignment} is invalid")
            }
            Self::InvalidArgument => f.write_str("invalid argument passed to audio HLE API"),
            Self::InvalidHandle => f.write_str("unknown audio HLE handle"),
            Self::OutOfMemory => f.write_str("audio HLE heap or queue capacity exhausted"),
            Self::Overflow => f.write_str("audio HLE address or size overflow"),
            Self::StatePoisoned => f.write_str("audio HLE internal lock poisoned"),
            Self::SystemPageSizeUnavailable => {
                f.write_str("system page size query via sysconf failed")
            }
            Self::MmapFailed { source } => write!(f, "APU heap mmap failed: {source}"),
            Self::CarrierEventFailed { source } => {
                write!(f, "carrier event operation failed: {source}")
            }
        }
    }
}

impl Error for AudioError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MmapFailed { source } => Some(source),
            Self::CarrierEventFailed { source } => Some(source),
            Self::NullPointer
            | Self::InvalidAlignment { .. }
            | Self::InvalidArgument
            | Self::InvalidHandle
            | Self::OutOfMemory
            | Self::Overflow
            | Self::StatePoisoned
            | Self::SystemPageSizeUnavailable => None,
        }
    }
}

impl From<GuestMemError> for AudioError {
    fn from(err: GuestMemError) -> Self {
        match err {
            GuestMemError::NullPointer => Self::NullPointer,
            GuestMemError::UnalignedPointer { alignment } => Self::InvalidAlignment {
                alignment: u64::try_from(alignment).unwrap_or(u64::MAX),
            },
            GuestMemError::AllocationFailed => Self::OutOfMemory,
            _ => Self::Overflow,
        }
    }
}

pub(crate) fn report_error(err: &AudioError) {
    eprintln!("uvr-hle-audio: {err}");
}
