// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;

use uvr_guest_mem::GuestMemError;
use uvr_runtime_core::ApiStatus;

pub const HRESULT_S_OK: u64 = 0x0000_0000;
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XgError {
    UnsupportedFormat { dxgi_format: u32 },
    UnsupportedTileMode { mode: u32 },
    InvalidDimensions { width: u32, height: u32, depth: u32 },
    OutOfBounds,
    BufferTooSmall { required: usize, provided: usize },
    NullPointer,
    InvalidHandle,
    InvalidAlignment { alignment: u64 },
    Overflow,
    StatePoisoned,
}

impl XgError {
    #[must_use]
    pub const fn to_hresult(self) -> u64 {
        match self {
            Self::NullPointer => HRESULT_E_POINTER,
            Self::Overflow | Self::StatePoisoned => HRESULT_E_FAIL,
            Self::UnsupportedFormat { .. }
            | Self::UnsupportedTileMode { .. }
            | Self::InvalidDimensions { .. }
            | Self::OutOfBounds
            | Self::BufferTooSmall { .. }
            | Self::InvalidHandle
            | Self::InvalidAlignment { .. } => HRESULT_E_INVALIDARG,
        }
    }

    #[must_use]
    pub const fn api_status(self) -> ApiStatus {
        match self {
            Self::StatePoisoned => ApiStatus::Fault,
            Self::UnsupportedFormat { .. }
            | Self::UnsupportedTileMode { .. }
            | Self::InvalidDimensions { .. }
            | Self::OutOfBounds
            | Self::BufferTooSmall { .. }
            | Self::NullPointer
            | Self::InvalidHandle
            | Self::InvalidAlignment { .. }
            | Self::Overflow => ApiStatus::InvalidArgument,
        }
    }
}

impl fmt::Display for XgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFormat { dxgi_format } => {
                write!(f, "unsupported DXGI format {dxgi_format}")
            }
            Self::UnsupportedTileMode { mode } => {
                write!(f, "unsupported tile mode {mode}")
            }
            Self::InvalidDimensions {
                width,
                height,
                depth,
            } => write!(f, "invalid surface dimensions {width}x{height}x{depth}"),
            Self::OutOfBounds => f.write_str("surface coordinate or index out of bounds"),
            Self::BufferTooSmall { required, provided } => {
                write!(
                    f,
                    "buffer too small: requires {required} bytes, provided {provided}"
                )
            }
            Self::NullPointer => f.write_str("null pointer passed to xg_xs API"),
            Self::InvalidHandle => f.write_str("unknown texture computer handle"),
            Self::InvalidAlignment { alignment } => {
                write!(f, "pointer or layout alignment {alignment} is invalid")
            }
            Self::Overflow => f.write_str("surface address arithmetic overflow"),
            Self::StatePoisoned => f.write_str("xg_xs internal lock poisoned"),
        }
    }
}

impl Error for XgError {}

impl From<GuestMemError> for XgError {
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
