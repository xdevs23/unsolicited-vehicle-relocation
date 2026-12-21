// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use uvr_registry_core::Capability;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceSignalError {
    UnknownFence { handle: u64 },
    StatePoisoned,
}

impl fmt::Display for FenceSignalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFence { handle } => write!(f, "unknown fence handle 0x{handle:x}"),
            Self::StatePoisoned => f.write_str("fence state lock poisoned"),
        }
    }
}

impl Error for FenceSignalError {}

pub trait FenceSignalSink: Send + Sync {
    fn signal_fence(&self, fence_handle: u64, value: u64) -> Result<(), FenceSignalError>;
}

pub struct FenceSignalSinkSlot;

impl Capability for FenceSignalSinkSlot {
    type Object = Arc<dyn FenceSignalSink>;
}

pub trait FenceSignalSinkConsumer: Send + Sync {
    fn attach_fence_signal_sink(&self, sink: Arc<dyn FenceSignalSink>);
}

pub struct FenceSignalSinkConsumerSlot;

impl Capability for FenceSignalSinkConsumerSlot {
    type Object = Box<dyn FenceSignalSinkConsumer>;
}
