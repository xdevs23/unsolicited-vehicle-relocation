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
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use uvr_actor::ConsistentCell;
    use uvr_gfx_core::WindowKeySink;
    use uvr_runtime_core::KeyboardInputSink;

    use crate::keyboard_bridge::RuntimeKeyboardBridge;

    struct StubSink {
        events: ConsistentCell<Vec<(u32, bool)>>,
        focus_losses: AtomicU32,
    }

    impl Default for StubSink {
        fn default() -> Self {
            Self {
                events: ConsistentCell::new(Vec::new()),
                focus_losses: AtomicU32::new(0),
            }
        }
    }

    impl KeyboardInputSink for StubSink {
        fn on_key(&self, evdev_code: u32, pressed: bool) {
            self.events.modify(|current| {
                let mut next = current.clone();
                next.push((evdev_code, pressed));
                (next, ())
            });
        }

        fn on_focus_lost(&self) {
            let prev = self.focus_losses.fetch_add(1, Ordering::AcqRel);
            assert!(prev < u32::MAX);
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
            assert_eq!(*sink.events.read(), vec![(28, true), (28, false)]);
            assert_eq!(sink.focus_losses.load(Ordering::Acquire), 1);
        }
    }
}
