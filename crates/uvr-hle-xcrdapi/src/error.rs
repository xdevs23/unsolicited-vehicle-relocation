// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use uvr_guest_mem::GuestMemError;
use uvr_runtime_core::{ApiStatus, DecompressionCodec, RuntimeError};

pub const HRESULT_S_OK: u64 = 0x0000_0000;
pub const HRESULT_E_NOTIMPL: u64 = 0x8000_4001;
pub const HRESULT_E_NOINTERFACE: u64 = 0x8000_4002;
pub const HRESULT_E_POINTER: u64 = 0x8000_4003;
pub const HRESULT_E_ABORT: u64 = 0x8000_4004;
pub const HRESULT_E_FAIL: u64 = 0x8000_4005;
pub const HRESULT_E_PENDING: u64 = 0x8000_000A;
pub const HRESULT_E_OUTOFMEMORY: u64 = 0x8007_000E;
pub const HRESULT_E_INVALIDARG: u64 = 0x8007_0057;
pub const HRESULT_FILE_NOT_FOUND: u64 = 0x8007_0002;
pub const HRESULT_ACCESS_DENIED: u64 = 0x8007_0005;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecompressErrorKind {
    SizeMismatch,
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    InvalidBlockSize,
    UnsupportedFlags,
    CorruptStream,
    InvalidBackReference,
    OutputOverflow,
    TrailingBytes,
    InvalidFragmentHeader,
    TruncatedStream,
    CycleLimitExceeded,
    IllegalEndState,
    DecoderPanicked,
}

impl fmt::Display for DecompressErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::SizeMismatch => "decoded size mismatch",
            Self::TruncatedHeader => "truncated header",
            Self::InvalidMagic => "invalid stream magic",
            Self::UnsupportedVersion => "unsupported stream version",
            Self::InvalidBlockSize => "invalid block size",
            Self::UnsupportedFlags => "unsupported stream flags",
            Self::CorruptStream => "corrupt token stream",
            Self::InvalidBackReference => "invalid back-reference distance",
            Self::OutputOverflow => "output buffer overflow",
            Self::TrailingBytes => "unexpected trailing bytes",
            Self::InvalidFragmentHeader => "invalid fragment header",
            Self::TruncatedStream => "truncated compressed stream",
            Self::CycleLimitExceeded => "decoder cycle limit exceeded",
            Self::IllegalEndState => "illegal entropy decoder end state",
            Self::DecoderPanicked => "decoder panicked on malformed stream",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageTableSide {
    Source,
    Destination,
}

impl fmt::Display for PageTableSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source => f.write_str("physical source"),
            Self::Destination => f.write_str("physical destination"),
        }
    }
}

#[derive(Debug)]
pub enum XcrdError {
    Io {
        operation: &'static str,
        source: io::Error,
    },
    RingSetup {
        source: io::Error,
    },
    RingSubmit {
        source: io::Error,
    },
    WorkerExited,
    InvalidArgument,
    InvalidPath,
    OutOfBounds {
        expected: usize,
        actual: usize,
    },
    DecompressionFailed {
        codec: DecompressionCodec,
        detail: DecompressErrorKind,
    },
    ZlibDecode {
        source: io::Error,
    },
    AllocationCapacity {
        source: TryReserveError,
    },
    OutOfMemory,
    ActorStopped,
    Cancelled,
    HandleNotFound,
    PhysicalPageStoreUnavailable,
    PhysicalPageIo {
        operation: &'static str,
        source: RuntimeError,
    },
    PageOffsetOutOfRange {
        side: PageTableSide,
        first_page_offset: usize,
    },
    PageTableRead {
        side: PageTableSide,
        pfn_array_ptr: u64,
        page_count: usize,
        source: GuestMemError,
    },
}

impl XcrdError {
    #[must_use]
    pub fn to_hresult(&self) -> u64 {
        match self {
            Self::Io { source, .. } => match source.kind() {
                io::ErrorKind::NotFound => HRESULT_FILE_NOT_FOUND,
                io::ErrorKind::PermissionDenied => HRESULT_ACCESS_DENIED,
                _ => HRESULT_E_FAIL,
            },
            Self::AllocationCapacity { .. }
            | Self::OutOfMemory
            | Self::PageTableRead {
                source: GuestMemError::AllocationFailed,
                ..
            } => HRESULT_E_OUTOFMEMORY,
            Self::InvalidArgument
            | Self::InvalidPath
            | Self::PageOffsetOutOfRange { .. }
            | Self::PageTableRead { .. } => HRESULT_E_INVALIDARG,
            Self::Cancelled => HRESULT_E_ABORT,
            Self::PhysicalPageIo { source, .. } => match source {
                RuntimeError::Api {
                    status: ApiStatus::InvalidArgument,
                    ..
                }
                | RuntimeError::InvalidAddress { .. }
                | RuntimeError::UnmappedRegion { .. } => HRESULT_E_INVALIDARG,
                RuntimeError::Api {
                    status: ApiStatus::OutOfMemory,
                    ..
                } => HRESULT_E_OUTOFMEMORY,
                _ => HRESULT_E_FAIL,
            },
            Self::RingSetup { .. }
            | Self::RingSubmit { .. }
            | Self::WorkerExited
            | Self::OutOfBounds { .. }
            | Self::DecompressionFailed { .. }
            | Self::ZlibDecode { .. }
            | Self::ActorStopped
            | Self::HandleNotFound
            | Self::PhysicalPageStoreUnavailable => HRESULT_E_FAIL,
        }
    }

    #[must_use]
    pub const fn to_api_status(&self) -> ApiStatus {
        match self {
            Self::AllocationCapacity { .. }
            | Self::OutOfMemory
            | Self::PageTableRead {
                source: GuestMemError::AllocationFailed,
                ..
            } => ApiStatus::OutOfMemory,
            Self::InvalidArgument
            | Self::InvalidPath
            | Self::HandleNotFound
            | Self::PageOffsetOutOfRange { .. }
            | Self::PageTableRead { .. } => ApiStatus::InvalidArgument,
            Self::PhysicalPageIo { source, .. } => match source {
                RuntimeError::Api { status, .. } => *status,
                RuntimeError::InvalidAddress { .. } | RuntimeError::UnmappedRegion { .. } => {
                    ApiStatus::InvalidArgument
                }
                _ => ApiStatus::IoFailure,
            },
            Self::Io { .. }
            | Self::RingSetup { .. }
            | Self::RingSubmit { .. }
            | Self::WorkerExited
            | Self::OutOfBounds { .. }
            | Self::DecompressionFailed { .. }
            | Self::ZlibDecode { .. }
            | Self::Cancelled
            | Self::PhysicalPageStoreUnavailable => ApiStatus::IoFailure,
            Self::ActorStopped => ApiStatus::Fault,
        }
    }

    #[must_use]
    pub fn into_runtime_error(self) -> RuntimeError {
        match self {
            Self::Io { source, .. }
            | Self::RingSetup { source }
            | Self::RingSubmit { source }
            | Self::ZlibDecode { source } => RuntimeError::Io(source),
            Self::PhysicalPageIo { source, .. } => source,
            other => RuntimeError::Api {
                module: "xcrdapi.dll",
                status: other.to_api_status(),
            },
        }
    }
}

impl fmt::Display for XcrdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { operation, source } => write!(f, "xcrdapi {operation} failed: {source}"),
            Self::RingSetup { source } => write!(f, "io_uring setup failed: {source}"),
            Self::RingSubmit { source } => write!(f, "io_uring submit failed: {source}"),
            Self::WorkerExited => f.write_str("io_uring worker thread exited"),
            Self::InvalidArgument => f.write_str("invalid xcrdapi argument"),
            Self::InvalidPath => f.write_str("invalid storage file path"),
            Self::OutOfBounds { expected, actual } => {
                write!(f, "byte count mismatch: expected {expected}, got {actual}")
            }
            Self::DecompressionFailed { codec, detail } => {
                write!(f, "{codec} decompression failed: {detail}")
            }
            Self::ZlibDecode { source } => write!(f, "zlib decompression failed: {source}"),
            Self::AllocationCapacity { source } => {
                write!(f, "buffer allocation failed: {source}")
            }
            Self::OutOfMemory => f.write_str("buffer allocation failed"),
            Self::ActorStopped => f.write_str("xcrdapi internal actor stopped"),
            Self::Cancelled => f.write_str("storage request cancelled"),
            Self::HandleNotFound => f.write_str("unknown COM object handle"),
            Self::PhysicalPageStoreUnavailable => {
                f.write_str("physical page store is not attached")
            }
            Self::PhysicalPageIo { operation, source } => {
                write!(f, "xcrdapi {operation} failed: {source}")
            }
            Self::PageOffsetOutOfRange {
                side,
                first_page_offset,
            } => {
                write!(f, "{side} page offset {first_page_offset} is out of range")
            }
            Self::PageTableRead {
                side,
                pfn_array_ptr,
                page_count,
                source,
            } => {
                write!(
                    f,
                    "{side} page table read failed at 0x{pfn_array_ptr:x} ({page_count} pages): {source}"
                )
            }
        }
    }
}

impl Error for XcrdError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. }
            | Self::RingSetup { source }
            | Self::RingSubmit { source }
            | Self::ZlibDecode { source } => Some(source),
            Self::AllocationCapacity { source } => Some(source),
            Self::PhysicalPageIo { source, .. } => Some(source),
            Self::PageTableRead { source, .. } => Some(source),
            Self::WorkerExited
            | Self::InvalidArgument
            | Self::InvalidPath
            | Self::OutOfBounds { .. }
            | Self::DecompressionFailed { .. }
            | Self::OutOfMemory
            | Self::ActorStopped
            | Self::Cancelled
            | Self::HandleNotFound
            | Self::PhysicalPageStoreUnavailable
            | Self::PageOffsetOutOfRange { .. } => None,
        }
    }
}
