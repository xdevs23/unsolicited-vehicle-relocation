// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_registry_core::Capability;

pub const UMA_VA_LIMIT: u64 = 0x0000_0080_0000_0000;
pub const GPU_VA_40BIT_LIMIT: u64 = 0x0000_0100_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierVmError {
    InvalidAddress,
    InvalidSize,
    OutOfMemory,
    AddressLimitExceeded,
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
            Self::AddressLimitExceeded => {
                f.write_str("carrier virtual memory allocation exceeded address limit")
            }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventLane {
    General,
    Audio,
}

pub trait CarrierHost: Send + Sync {
    fn reserve_va(
        &self,
        base_hint: u64,
        size: usize,
        mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError>;

    fn release_va(&self, base: u64, size: usize) -> Result<(), CarrierVmError>;

    fn signal_event(&self, lane: EventLane, event_handle: NonZeroU64)
    -> Result<(), CarrierVmError>;

    fn create_event(
        &self,
        manual_reset: bool,
        initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError>;

    fn duplicate_handle(&self, handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError>;

    fn close_handle(&self, lane: EventLane, handle: NonZeroU64) -> Result<(), CarrierVmError>;
}

pub trait CarrierHostConsumer: Send + Sync {
    fn attach_carrier_host(&self, host: Arc<dyn CarrierHost>);
}

pub struct CarrierHostConsumerSlot;

impl Capability for CarrierHostConsumerSlot {
    type Object = Box<dyn CarrierHostConsumer>;
}
