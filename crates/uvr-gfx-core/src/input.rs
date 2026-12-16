// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_registry_core::Capability;

pub trait WindowKeySink: Send + Sync {
    fn on_key(&self, evdev_code: u32, pressed: bool);
    fn on_focus_lost(&self);
}

pub trait WindowKeySinkConsumer: Send + Sync {
    fn attach_window_key_sink(&self, sink: Arc<dyn WindowKeySink>);
}

pub struct WindowKeySinkConsumerSlot;

impl Capability for WindowKeySinkConsumerSlot {
    type Object = Arc<dyn WindowKeySinkConsumer>;
}
