// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_registry_core::Capability;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestClockStallReason {
    PipelineCompile,
}

pub trait GuestClock: Send + Sync {
    fn enter_stall(&self, reason: GuestClockStallReason);

    fn exit_stall(&self, reason: GuestClockStallReason);
}

#[must_use]
pub struct CompileStallGuard {
    clock: Arc<dyn GuestClock>,
    reason: GuestClockStallReason,
}

impl CompileStallGuard {
    pub fn enter(clock: Arc<dyn GuestClock>, reason: GuestClockStallReason) -> Self {
        clock.enter_stall(reason);
        Self { clock, reason }
    }
}

impl Drop for CompileStallGuard {
    fn drop(&mut self) {
        self.clock.exit_stall(self.reason);
    }
}

pub trait GuestClockConsumer: Send + Sync {
    fn attach_guest_clock(&self, clock: Arc<dyn GuestClock>);
}

pub struct GuestClockConsumerSlot;

impl Capability for GuestClockConsumerSlot {
    type Object = Box<dyn GuestClockConsumer>;
}
