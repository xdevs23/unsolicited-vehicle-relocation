// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_gfx_core::WindowKeySink;
use uvr_runtime_core::KeyboardInputSink;

pub(crate) struct RuntimeKeyboardBridge {
    sinks: Vec<Arc<dyn KeyboardInputSink>>,
}

impl RuntimeKeyboardBridge {
    #[must_use]
    pub(crate) const fn new(sinks: Vec<Arc<dyn KeyboardInputSink>>) -> Self {
        Self { sinks }
    }
}

impl WindowKeySink for RuntimeKeyboardBridge {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        for sink in &self.sinks {
            sink.on_key(evdev_code, pressed);
        }
    }

    fn on_focus_lost(&self) {
        for sink in &self.sinks {
            sink.on_focus_lost();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use uvr_gfx_core::WindowKeySink;
    use uvr_runtime_core::KeyboardInputSink;

    use crate::keyboard_bridge::RuntimeKeyboardBridge;

    #[derive(Default)]
    struct StubSink {
        events: Mutex<Vec<(u32, bool)>>,
        focus_losses: Mutex<u32>,
    }

    impl KeyboardInputSink for StubSink {
        fn on_key(&self, evdev_code: u32, pressed: bool) {
            if let Ok(mut guard) = self.events.lock() {
                guard.push((evdev_code, pressed));
            }
        }

        fn on_focus_lost(&self) {
            if let Ok(mut guard) = self.focus_losses.lock() {
                *guard += 1;
            }
        }
    }

    #[test]
    fn runtime_keyboard_bridge_forwards_keys_and_focus_loss() {
        let sink_a = Arc::new(StubSink::default());
        let sink_b = Arc::new(StubSink::default());
        let bridge = RuntimeKeyboardBridge::new(vec![
            Arc::clone(&sink_a) as Arc<dyn KeyboardInputSink>,
            Arc::clone(&sink_b) as Arc<dyn KeyboardInputSink>,
        ]);

        bridge.on_key(28, true);
        bridge.on_key(28, false);
        bridge.on_focus_lost();

        for sink in [&sink_a, &sink_b] {
            let events = match sink.events.lock() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            };
            let focus_losses = match sink.focus_losses.lock() {
                Ok(guard) => *guard,
                Err(poisoned) => *poisoned.into_inner(),
            };
            assert_eq!(events, vec![(28, true), (28, false)]);
            assert_eq!(focus_losses, 1);
        }
    }
}
