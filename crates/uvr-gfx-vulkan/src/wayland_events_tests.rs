// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_actor::ConsistentCell;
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

struct RecordingKeySink {
    events: ConsistentCell<Vec<RecordedEvent>>,
}

impl Default for RecordingKeySink {
    fn default() -> Self {
        Self {
            events: ConsistentCell::new(Vec::new()),
        }
    }
}

impl RecordingKeySink {
    fn snapshot(&self) -> Vec<RecordedEvent> {
        self.events.read().to_vec()
    }
}

impl WindowKeySink for RecordingKeySink {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        self.events.modify(|current| {
            let mut next = current.clone();
            next.push(RecordedEvent::Key(evdev_code, pressed));
            (next, ())
        });
    }

    fn on_focus_lost(&self) {
        self.events.modify(|current| {
            let mut next = current.clone();
            next.push(RecordedEvent::FocusLost);
            (next, ())
        });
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
