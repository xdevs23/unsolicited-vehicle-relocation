// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_registry_core::Capability;

pub trait KeyboardInputSink: Send + Sync {
    fn on_key(&self, evdev_code: u32, pressed: bool);
    fn on_focus_lost(&self);
}

pub struct KeyboardInputSlot;

impl Capability for KeyboardInputSlot {
    type Object = Arc<dyn KeyboardInputSink>;
}
