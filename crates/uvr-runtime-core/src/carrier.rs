// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_registry_core::Capability;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierVmError {
    InvalidAddress,
    InvalidSize,
    OutOfMemory,
    SystemFailure { code: i32 },
    NotOnCarrierThread,
    Unsupported,
}

impl fmt::Display for CarrierVmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAddress => f.write_str("invalid carrier virtual address"),
            Self::InvalidSize => f.write_str("invalid carrier virtual memory size"),
            Self::OutOfMemory => f.write_str("carrier virtual memory allocation out of memory"),
            Self::SystemFailure { code } => {
                write!(
                    f,
                    "carrier host call failed with status 0x{:08x}",
                    code.cast_unsigned()
                )
            }
            Self::NotOnCarrierThread => {
                f.write_str("carrier host operation requires a carrier thread")
            }
            Self::Unsupported => f.write_str("carrier host operation is unavailable"),
        }
    }
}

impl Error for CarrierVmError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaReserveMode {
    Standard,
    Placeholder,
    ReplacePlaceholder,
}

pub trait CarrierHost: Send + Sync {
    fn reserve_va(
        &self,
        base_hint: u64,
        size: usize,
        mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError>;

    fn release_va(&self, base: u64, size: usize) -> Result<(), CarrierVmError>;

    fn signal_event(&self, event_handle: NonZeroU64) -> Result<(), CarrierVmError>;

    fn create_event(
        &self,
        _manual_reset: bool,
        _initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn duplicate_handle(&self, _handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }

    fn close_handle(&self, _handle: NonZeroU64) -> Result<(), CarrierVmError> {
        Err(CarrierVmError::Unsupported)
    }
}

pub trait CarrierHostConsumer: Send + Sync {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>);
}

pub struct CarrierHostConsumerSlot;

impl Capability for CarrierHostConsumerSlot {
    type Object = Box<dyn CarrierHostConsumer>;
}
