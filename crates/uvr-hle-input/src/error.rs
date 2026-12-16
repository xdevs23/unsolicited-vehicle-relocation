// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;

use uvr_guest_mem::GuestMemError;

pub const HRESULT_S_OK: u64 = 0x0000_0000;
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub const HRESULT_E_NOINTERFACE: u64 = 0x8000_4002;
pub const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;
pub const GAMEINPUT_E_DEVICE_DISCONNECTED: u64 = 0x838A_0001;
pub const GAMEINPUT_E_READING_NOT_FOUND: u64 = 0x838A_0003;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputError {
    NullPointer,
    InvalidAlignment { alignment: u64 },
    InvalidHandle,
    Overflow,
    StatePoisoned,
}

impl InputError {
    #[must_use]
    pub const fn to_hresult(self) -> u64 {
        match self {
            Self::NullPointer => HRESULT_E_POINTER,
            Self::InvalidAlignment { .. } | Self::InvalidHandle => HRESULT_E_INVALIDARG,
            Self::Overflow | Self::StatePoisoned => HRESULT_E_FAIL,
        }
    }
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullPointer => f.write_str("null pointer passed to gameinput API"),
            Self::InvalidAlignment { alignment } => {
                write!(f, "pointer alignment {alignment} is invalid")
            }
            Self::InvalidHandle => f.write_str("unknown gameinput COM handle"),
            Self::Overflow => f.write_str("gameinput address or handle overflow"),
            Self::StatePoisoned => f.write_str("gameinput internal lock poisoned"),
        }
    }
}

impl Error for InputError {}

impl From<GuestMemError> for InputError {
    fn from(err: GuestMemError) -> Self {
        match err {
            GuestMemError::NullPointer => Self::NullPointer,
            GuestMemError::UnalignedPointer { alignment } => Self::InvalidAlignment {
                alignment: u64::try_from(alignment).unwrap_or(u64::MAX),
            },
            _ => Self::Overflow,
        }
    }
}
