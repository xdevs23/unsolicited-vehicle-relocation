// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use uvr_gfx_core::WindowKeySink;

use crate::wayland_events::KeyboardEventRouter;

const KEY_W: u32 = 17;
const KEY_ENTER: u32 = 28;
const KEY_LEFTSHIFT: u32 = 42;
const KEY_F12: u32 = 88;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecordedEvent {
    Key(u32, bool),
    FocusLost,
}

#[derive(Default)]
struct RecordingKeySink {
    events: Mutex<Vec<RecordedEvent>>,
}

impl RecordingKeySink {
    fn snapshot(&self) -> Vec<RecordedEvent> {
        match self.events.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl WindowKeySink for RecordingKeySink {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        if let Ok(mut guard) = self.events.lock() {
            guard.push(RecordedEvent::Key(evdev_code, pressed));
        }
    }

    fn on_focus_lost(&self) {
        if let Ok(mut guard) = self.events.lock() {
            guard.push(RecordedEvent::FocusLost);
        }
    }
}

#[test]
fn keyboard_router_forwards_keys_suppresses_shift_f12_and_clears_on_focus_lost() {
    let sink = Arc::new(RecordingKeySink::default());
    let mut router = KeyboardEventRouter::new(Some(Arc::clone(&sink) as Arc<dyn WindowKeySink>));

    router.on_key(KEY_W, true);
    router.on_key(KEY_W, false);
    router.on_key(KEY_F12, true);
    router.on_key(KEY_F12, false);
    assert!(!router.take_hud_toggle());

    router.on_key(KEY_LEFTSHIFT, true);
    router.on_key(KEY_F12, true);
    assert!(router.take_hud_toggle());
    assert!(!router.take_hud_toggle());
    router.on_key(KEY_F12, false);
    router.on_key(KEY_LEFTSHIFT, false);

    router.on_modifiers(1);
    router.on_key(KEY_F12, true);
    assert!(router.take_hud_toggle());
    router.on_focus_lost();

    router.on_key(KEY_ENTER, true);

    assert_eq!(
        sink.snapshot(),
        vec![
            RecordedEvent::Key(KEY_W, true),
            RecordedEvent::Key(KEY_W, false),
            RecordedEvent::Key(KEY_F12, true),
            RecordedEvent::Key(KEY_F12, false),
            RecordedEvent::Key(KEY_LEFTSHIFT, true),
            RecordedEvent::Key(KEY_LEFTSHIFT, false),
            RecordedEvent::FocusLost,
            RecordedEvent::Key(KEY_ENTER, true),
        ]
    );
}
