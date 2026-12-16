// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;

use crate::api::ApiStatus;
use crate::io_stream::DecompressionCodec;

#[derive(Debug)]
pub enum RuntimeError {
    Io(io::Error),
    Api {
        module: &'static str,
        status: ApiStatus,
    },
    InvalidAddress {
        address: u64,
    },
    UnmappedRegion {
        address: u64,
        size: u64,
    },
    UnsupportedCodec {
        codec: DecompressionCodec,
    },
    InvalidSurface {
        width: u32,
        height: u32,
        depth: u32,
    },
    BackendUnavailable {
        subsystem: &'static str,
    },
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "runtime I/O error: {err}"),
            Self::Api { module, status } => {
                write!(f, "runtime API module {module} failed with {status}")
            }
            Self::InvalidAddress { address } => {
                write!(f, "invalid virtual address 0x{address:016x}")
            }
            Self::UnmappedRegion { address, size } => {
                write!(
                    f,
                    "unmapped memory region at 0x{address:016x} ({size} bytes)"
                )
            }
            Self::UnsupportedCodec { codec } => {
                write!(f, "unsupported decompression codec {codec}")
            }
            Self::InvalidSurface {
                width,
                height,
                depth,
            } => {
                write!(f, "invalid surface dimensions {width}x{height}x{depth}")
            }
            Self::BackendUnavailable { subsystem } => {
                write!(f, "runtime backend unavailable for {subsystem}")
            }
        }
    }
}

impl Error for RuntimeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Api { .. }
            | Self::InvalidAddress { .. }
            | Self::UnmappedRegion { .. }
            | Self::UnsupportedCodec { .. }
            | Self::InvalidSurface { .. }
            | Self::BackendUnavailable { .. } => None,
        }
    }
}

impl From<io::Error> for RuntimeError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
