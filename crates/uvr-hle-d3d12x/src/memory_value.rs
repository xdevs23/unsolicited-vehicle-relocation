// SPDX-License-Identifier: MIT

use uvr_guest_mem::{GuestMemError, try_read_into};

use crate::error::D3D12XError;
use crate::state_ops::RecordedCmdOp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordedWriteValue {
    Value32(u32),
    Value64(u64),
    GpuTimestamp,
    SystemTimestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryWaitCompare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl MemoryWaitCompare {
    pub fn decode(raw: u32) -> Result<Self, D3D12XError> {
        match raw {
            1 => Ok(Self::Never),
            2 => Ok(Self::Less),
            3 => Ok(Self::Equal),
            4 => Ok(Self::LessEqual),
            5 => Ok(Self::Greater),
            6 => Ok(Self::NotEqual),
            7 => Ok(Self::GreaterEqual),
            8 => Ok(Self::Always),
            _ => Err(D3D12XError::InvalidArgument),
        }
    }

    #[must_use]
    pub const fn evaluate(self, current: u64, target: u64) -> bool {
        match self {
            Self::Never => false,
            Self::Less => current < target,
            Self::Equal => current == target,
            Self::LessEqual => current <= target,
            Self::Greater => current > target,
            Self::NotEqual => current != target,
            Self::GreaterEqual => current >= target,
            Self::Always => true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryWait {
    pub(crate) address: u64,
    pub(crate) compare: MemoryWaitCompare,
    pub(crate) value: u64,
    pub(crate) is_64bit: bool,
}

impl MemoryWait {
    pub(crate) fn from_recorded(op: &RecordedCmdOp) -> Option<Self> {
        match *op {
            RecordedCmdOp::WaitMemory {
                address,
                compare,
                value,
                is_64bit,
            } => Some(Self {
                address,
                compare,
                value,
                is_64bit,
            }),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) fn is_satisfied_by(&self, current: u64) -> bool {
        if self.is_64bit {
            self.compare.evaluate(current, self.value)
        } else {
            let low_dword = u64::from(u32::MAX);
            self.compare
                .evaluate(current & low_dword, self.value & low_dword)
        }
    }

    pub(crate) fn read_guest_value(&self) -> Result<u64, GuestMemError> {
        let mut bytes = [0u8; size_of::<u64>()];
        let width = if self.is_64bit {
            size_of::<u64>()
        } else {
            size_of::<u32>()
        };
        // SAFETY: Unavoidable to observe a wait value at a raw UMA address; `address` was verified non-null and naturally aligned when the wait was recorded so the read never crosses a page boundary, it targets guest memory in the current process, `bytes` is a local buffer that cannot overlap it, and `try_read_into` copies through `process_vm_readv` so unmapped pages are reported instead of faulting.
        unsafe { try_read_into(self.address, &mut bytes[..width]) }?;
        Ok(u64::from_le_bytes(bytes))
    }
}
