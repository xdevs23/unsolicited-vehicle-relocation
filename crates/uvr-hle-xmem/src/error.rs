// SPDX-License-Identifier: MIT

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use uvr_actor::{AskError, SpawnError};
use uvr_runtime_core::{ApiStatus, CarrierVmError, RuntimeError};

use crate::XMEM_DLL_NAME;

const ENOMEM: i32 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsOperation {
    MemfdCreate,
    Ftruncate,
    Fallocate,
    Mmap,
    Munmap,
    Mprotect,
    Madvise,
    ReadMeminfo,
    ReadPagemap,
    Pread,
    Pwrite,
    ProcessVmReadv,
}

impl fmt::Display for OsOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::MemfdCreate => "memfd_create",
            Self::Ftruncate => "ftruncate",
            Self::Fallocate => "fallocate",
            Self::Mmap => "mmap",
            Self::Munmap => "munmap",
            Self::Mprotect => "mprotect",
            Self::Madvise => "madvise",
            Self::ReadMeminfo => "read /proc/meminfo",
            Self::ReadPagemap => "read /proc/self/pagemap",
            Self::Pread => "pread",
            Self::Pwrite => "pwrite",
            Self::ProcessVmReadv => "process_vm_readv",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierOperation {
    ReserveVa,
    ReleaseVa,
}

impl fmt::Display for CarrierOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::ReserveVa => "carrier reserve VA",
            Self::ReleaseVa => "carrier release VA",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeminfoField {
    MemTotal,
    MemAvailable,
}

impl fmt::Display for MeminfoField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::MemTotal => "MemTotal",
            Self::MemAvailable => "MemAvailable",
        };
        f.write_str(label)
    }
}

#[derive(Debug)]
pub enum XmemError {
    ActorSpawnFailed {
        source: SpawnError,
    },
    ActorAskFailed {
        source: AskError,
    },
    InvalidArgument,
    OutOfMemory,
    ResetUndoDataLost,
    AllocationCapacity(TryReserveError),
    InvalidAddress {
        address: u64,
    },
    UnmappedRegion {
        address: u64,
        size: u64,
    },
    PreferredAddressUnavailable {
        address: u64,
    },
    DuplicateAddress {
        address: u64,
    },
    InvalidHostPageSize {
        raw: i64,
    },
    MeminfoMissingField {
        field: MeminfoField,
    },
    Carrier {
        operation: CarrierOperation,
        source: CarrierVmError,
    },
    Os {
        operation: OsOperation,
        source: io::Error,
    },
}

impl XmemError {
    #[must_use]
    pub fn to_api_status(&self) -> ApiStatus {
        match self {
            Self::InvalidArgument
            | Self::InvalidAddress { .. }
            | Self::UnmappedRegion { .. }
            | Self::PreferredAddressUnavailable { .. } => ApiStatus::InvalidArgument,
            Self::ResetUndoDataLost => ApiStatus::IoFailure,
            Self::OutOfMemory | Self::AllocationCapacity(_) | Self::DuplicateAddress { .. } => {
                ApiStatus::OutOfMemory
            }
            Self::Os { source, .. } => {
                if source.raw_os_error() == Some(ENOMEM)
                    || source.kind() == io::ErrorKind::OutOfMemory
                {
                    ApiStatus::OutOfMemory
                } else {
                    ApiStatus::IoFailure
                }
            }
            Self::Carrier { source, .. } => match source {
                CarrierVmError::OutOfMemory | CarrierVmError::AddressLimitExceeded => {
                    ApiStatus::OutOfMemory
                }
                CarrierVmError::InvalidAddress | CarrierVmError::InvalidSize => {
                    ApiStatus::InvalidArgument
                }
                CarrierVmError::SystemFailure { .. }
                | CarrierVmError::NotOnCarrierThread
                | CarrierVmError::Unsupported => ApiStatus::Fault,
            },
            Self::ActorSpawnFailed { .. }
            | Self::ActorAskFailed { .. }
            | Self::InvalidHostPageSize { .. }
            | Self::MeminfoMissingField { .. } => ApiStatus::Fault,
        }
    }

    #[must_use]
    pub fn into_runtime_error(self) -> RuntimeError {
        match self {
            Self::InvalidAddress { address } => RuntimeError::InvalidAddress { address },
            Self::UnmappedRegion { address, size } => {
                RuntimeError::UnmappedRegion { address, size }
            }
            Self::Os { source, .. } => RuntimeError::Io(source),
            other => RuntimeError::Api {
                module: XMEM_DLL_NAME,
                status: other.to_api_status(),
            },
        }
    }
}

impl fmt::Display for XmemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ActorSpawnFailed { source } => {
                write!(f, "xmem arena actor spawn failed: {source}")
            }
            Self::ActorAskFailed { source } => write!(f, "xmem arena actor ask failed: {source}"),
            Self::InvalidArgument => f.write_str("invalid xmem argument"),
            Self::OutOfMemory => f.write_str("xmem out of memory"),
            Self::ResetUndoDataLost => {
                f.write_str("xmem reset undo failed because pages were reclaimed")
            }
            Self::AllocationCapacity(err) => write!(f, "xmem host allocation failed: {err}"),
            Self::InvalidAddress { address } => {
                write!(f, "invalid xmem virtual address 0x{address:016x}")
            }
            Self::UnmappedRegion { address, size } => {
                write!(f, "unmapped xmem region at 0x{address:016x} ({size} bytes)")
            }
            Self::PreferredAddressUnavailable { address } => {
                write!(f, "preferred xmem address 0x{address:016x} unavailable")
            }
            Self::DuplicateAddress { address } => {
                write!(f, "duplicate xmem address 0x{address:016x}")
            }
            Self::InvalidHostPageSize { raw } => write!(f, "invalid host page size {raw}"),
            Self::MeminfoMissingField { field } => {
                write!(f, "missing {field} field in /proc/meminfo")
            }
            Self::Carrier { operation, source } => write!(f, "{operation} failed: {source}"),
            Self::Os { operation, source } => write!(f, "{operation} failed: {source}"),
        }
    }
}

impl Error for XmemError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ActorSpawnFailed { source } => Some(source),
            Self::ActorAskFailed { source } => Some(source),
            Self::AllocationCapacity(err) => Some(err),
            Self::Carrier { source, .. } => Some(source),
            Self::Os { source, .. } => Some(source),
            Self::InvalidArgument
            | Self::OutOfMemory
            | Self::ResetUndoDataLost
            | Self::InvalidAddress { .. }
            | Self::UnmappedRegion { .. }
            | Self::PreferredAddressUnavailable { .. }
            | Self::DuplicateAddress { .. }
            | Self::InvalidHostPageSize { .. }
            | Self::MeminfoMissingField { .. } => None,
        }
    }
}
