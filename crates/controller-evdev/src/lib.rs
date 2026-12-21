// SPDX-License-Identifier: MIT
mod ff_guest;
mod ff_host;
mod guest;
mod host;
mod host_probe;
mod protocol;
mod uapi;

#[cfg(test)]
mod tests_evdev;
#[cfg(test)]
mod tests_evdev_e2e;
#[cfg(test)]
mod tests_ff;
#[cfg(test)]
mod tests_ff_host;

use controller_core::{GuestConfig, GuestModuleFactory, HostConfig, HostModuleFactory};
use uvr_registry_core::LayerStore;

pub use guest::EvdevGuestModule;
pub use host::{EvdevHostModule, MODULE_ID, MODULE_PRIORITY};

#[must_use]
pub fn host_module(cfg: &HostConfig) -> EvdevHostModule {
    EvdevHostModule::new(cfg)
}

#[must_use]
pub fn guest_module(cfg: &GuestConfig) -> EvdevGuestModule {
    EvdevGuestModule::new(cfg)
}

pub fn register(store: &mut LayerStore) {
    store.register::<HostModuleFactory>(|cfg| Box::new(host_module(cfg)));
    store.register::<GuestModuleFactory>(|cfg| Box::new(guest_module(cfg)));
}
