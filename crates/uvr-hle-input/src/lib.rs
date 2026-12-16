// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
mod com;
mod device;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod evdev;
mod evdev_ioctl;
mod evdev_map;
mod keyboard;
mod reading;
#[forbid(unsafe_code)]
mod state;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_device;
#[cfg(test)]
mod tests_keyboard;

use std::sync::Arc;

use uvr_registry_core::LayerStore;
use uvr_runtime_core::{ApiModuleSlot, ComDispatcherSlot, KeyboardInputSink, KeyboardInputSlot};

use com::GameInputModule;
pub use error::InputError;

pub fn register(store: &mut LayerStore) {
    let module = GameInputModule::new();
    store.register::<KeyboardInputSlot>(Arc::clone(&module.inner) as Arc<dyn KeyboardInputSink>);
    store.register::<ApiModuleSlot>(Box::new(module.clone()));
    store.register::<ComDispatcherSlot>(Box::new(module));
}
