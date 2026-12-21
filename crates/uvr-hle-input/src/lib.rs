// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod abi;
#[forbid(unsafe_code)]
mod actor;
#[forbid(unsafe_code)]
mod actor_cmd;
mod com;
mod device;
#[forbid(unsafe_code)]
mod error;
#[forbid(unsafe_code)]
mod evdev;
mod evdev_ff;
mod evdev_ioctl;
mod evdev_map;
mod history;
mod keyboard;
mod reading;
mod reading_query;
#[forbid(unsafe_code)]
mod state;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_device;
#[cfg(test)]
mod tests_keyboard;
#[cfg(test)]
mod tests_reading_history;
#[cfg(test)]
mod tests_rumble;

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
