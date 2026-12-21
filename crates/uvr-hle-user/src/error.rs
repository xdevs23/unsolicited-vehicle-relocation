// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;

use uvr_guest_mem::GuestMemError;

pub const ERROR_SUCCESS: u64 = 0;
pub const ERROR_GEN_FAILURE: u64 = 31;
pub const ERROR_INVALID_PARAMETER: u64 = 87;
pub const HRESULT_S_OK: u64 = 0;
pub const HRESULT_E_PENDING: u64 = 0x8000_000A;
pub const HRESULT_E_ILLEGAL_METHOD_CALL: u64 = 0x8000_000E;
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub const HRESULT_E_NOINTERFACE: u64 = 0x8000_4002;
pub const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub const HRESULT_E_ABORT: u64 = 0x8000_4004;
pub const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;
pub const HRESULT_E_INSUFFICIENT_BUFFER: u64 = 0x8007_007A;
pub const HRESULT_ERROR_NOT_FOUND: u64 = 0x8007_0490;
pub const HRESULT_ERROR_NETWORK_UNREACHABLE: u64 = 0x8007_04CF;
pub const HRESULT_E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER: u64 = 0x8924_5208;
pub const HRESULT_E_GAMESTORE_NETWORK_ERROR: u64 = 0x8924_5301;

#[derive(Debug)]
pub enum UserError {
    GuestMem(GuestMemError),
    Overflow,
    StatePoisoned,
    SaveDirIo { path: PathBuf, source: io::Error },
    StorageDirIo { path: PathBuf, source: io::Error },
}

impl UserError {
    #[must_use]
    pub const fn to_win32_error(&self) -> u64 {
        match self {
            Self::GuestMem(_) | Self::Overflow => ERROR_INVALID_PARAMETER,
            Self::StatePoisoned | Self::SaveDirIo { .. } | Self::StorageDirIo { .. } => {
                ERROR_GEN_FAILURE
            }
        }
    }
}

impl fmt::Display for UserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GuestMem(err) => write!(f, "appnotify guest memory error: {err}"),
            Self::Overflow => f.write_str("appnotify address or handle overflow"),
            Self::StatePoisoned => f.write_str("appnotify internal lock poisoned"),
            Self::SaveDirIo { path, source } => {
                write!(f, "failed to prepare save dir {}: {source}", path.display())
            }
            Self::StorageDirIo { path, source } => {
                write!(
                    f,
                    "failed to prepare storage dir {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl Error for UserError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::GuestMem(err) => Some(err),
            Self::SaveDirIo { source, .. } | Self::StorageDirIo { source, .. } => Some(source),
            Self::Overflow | Self::StatePoisoned => None,
        }
    }
}
