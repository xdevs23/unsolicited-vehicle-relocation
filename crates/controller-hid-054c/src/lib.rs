// SPDX-License-Identifier: MIT
mod guest;
mod hid_desc;
mod host;
mod protocol;
mod uapi;

#[cfg(test)]
mod tests;

use controller_core::{GuestConfig, GuestModuleFactory, HostConfig, HostModuleFactory};
use uvr_registry_core::LayerStore;

pub use guest::Hid054cGuestModule;
pub use host::{Hid054cHostModule, MODULE_ID, MODULE_PRIORITY};

#[must_use]
pub fn host_module(cfg: &HostConfig) -> Hid054cHostModule {
    Hid054cHostModule::new(cfg)
}

#[must_use]
pub fn guest_module(cfg: &GuestConfig) -> Hid054cGuestModule {
    Hid054cGuestModule::new(cfg)
}

pub fn register(store: &mut LayerStore) {
    store.register::<HostModuleFactory>(|cfg| Box::new(host_module(cfg)));
    store.register::<GuestModuleFactory>(|cfg| Box::new(guest_module(cfg)));
}
