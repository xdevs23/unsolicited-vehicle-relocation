// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestMemError {
    NullPointer,
    UnalignedPointer { alignment: usize },
    AddressOverflow,
    SizeOverflow,
    BufferTooLarge,
    AllocationFailed,
    InvalidUtf16,
    InvalidAscii,
    InvalidComProxy,
    UnreadableMemory,
    UnwritableMemory,
    SyscallFailed { errno: i32 },
}

impl fmt::Display for GuestMemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NullPointer => f.write_str("null guest memory pointer"),
            Self::UnalignedPointer { alignment } => {
                write!(
                    f,
                    "guest memory pointer is not aligned to {alignment} bytes"
                )
            }
            Self::AddressOverflow => f.write_str("guest memory address overflow"),
            Self::SizeOverflow => f.write_str("guest memory byte size overflow"),
            Self::BufferTooLarge => f.write_str("guest memory buffer exceeds maximum slice size"),
            Self::AllocationFailed => f.write_str("host staging allocation failed"),
            Self::InvalidUtf16 => f.write_str("guest string contains invalid UTF-16"),
            Self::InvalidAscii => f.write_str("guest string contains non-ASCII bytes"),
            Self::InvalidComProxy => f.write_str("invalid guest COM proxy header"),
            Self::UnreadableMemory => f.write_str("guest memory range is not readable"),
            Self::UnwritableMemory => f.write_str("guest memory range is not writable"),
            Self::SyscallFailed { errno } => {
                write!(f, "guest memory syscall failed with errno {errno}")
            }
        }
    }
}

impl Error for GuestMemError {}
