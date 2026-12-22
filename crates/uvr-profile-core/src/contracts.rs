// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_registry_core::Capability;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HostHeadroom {
    pub idle_cores: usize,
    pub cpu_psi_elevated: bool,
    pub io_psi_elevated: bool,
    pub mem_psi_elevated: bool,
    pub mem_available_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProfileStream {
    pub name: &'static str,
    pub locator_version: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observation {
    pub stream: ProfileStream,
    pub key: u64,
    pub locator: Option<Box<[u8]>>,
    pub at_ns: u64,
    pub stall_cost_ns: u64,
    pub work_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileHint {
    pub key: u64,
    pub locator: Box<[u8]>,
    pub score: u64,
    pub lead_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HintBatch {
    pub hints: Vec<ProfileHint>,
    pub headroom: HostHeadroom,
}

pub trait ProfileObserver: Send + Sync {
    fn observe(&self, obs: Observation);
}

pub trait ProfileObserverConsumer: Send + Sync {
    fn attach_profile_observer(&self, observer: Arc<dyn ProfileObserver>);
}

pub struct ProfileObserverConsumerSlot;

impl Capability for ProfileObserverConsumerSlot {
    type Object = Arc<dyn ProfileObserverConsumer>;
}

pub trait ProfileActuator: Send + Sync {
    fn stream(&self) -> ProfileStream;

    fn accepts_headroom(&self, headroom: HostHeadroom) -> bool {
        headroom.idle_cores >= 1 && !headroom.mem_psi_elevated
    }

    fn apply(&self, hints: HintBatch);
}

pub struct ProfileActuatorSlot;

impl Capability for ProfileActuatorSlot {
    type Object = Arc<dyn ProfileActuator>;
}
