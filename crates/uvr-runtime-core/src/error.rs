// SPDX-License-Identifier: MIT

use std::error::Error;
use std::fmt;
use std::io;

use crate::api::ApiStatus;
use crate::io_stream::DecompressionCodec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackendFailure {
    LibraryUnavailable,
    MissingSymbol {
        symbol: &'static str,
    },
    DaemonUnavailable,
    OperationFailed {
        operation: &'static str,
        code: Option<i32>,
    },
    InvalidFormat {
        sample_rate_hz: Option<u32>,
        channels: Option<u16>,
        bits_per_sample: Option<u16>,
    },
    InvalidBufferLayout,
    LockPoisoned,
}

impl fmt::Display for AudioBackendFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryUnavailable => f.write_str("native audio library unavailable"),
            Self::MissingSymbol { symbol } => write!(f, "missing required symbol {symbol}"),
            Self::DaemonUnavailable => f.write_str("audio daemon socket unavailable"),
            Self::OperationFailed {
                operation,
                code: Some(code),
            } => write!(f, "{operation} failed with code {code}"),
            Self::OperationFailed {
                operation,
                code: None,
            } => write!(f, "{operation} failed"),
            Self::InvalidFormat {
                sample_rate_hz,
                channels,
                bits_per_sample,
            } => write!(
                f,
                "invalid audio format (rate={sample_rate_hz:?}, channels={channels:?}, bits={bits_per_sample:?})"
            ),
            Self::InvalidBufferLayout => f.write_str("invalid audio buffer frame layout"),
            Self::LockPoisoned => f.write_str("audio backend lock poisoned"),
        }
    }
}

#[derive(Debug)]
pub enum RuntimeError {
    Io(io::Error),
    Api {
        module: &'static str,
        status: ApiStatus,
    },
    AudioBackend {
        backend: &'static str,
        failure: AudioBackendFailure,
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
            Self::AudioBackend { backend, failure } => {
                write!(f, "audio backend {backend} failed: {failure}")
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
            | Self::AudioBackend { .. }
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
