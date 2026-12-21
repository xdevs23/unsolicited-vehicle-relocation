// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_DOWN,
    GAME_INPUT_GAMEPAD_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_RIGHT, GAME_INPUT_GAMEPAD_DPAD_UP,
    GAME_INPUT_GAMEPAD_LEFT_SHOULDER, GAME_INPUT_GAMEPAD_MENU, GAME_INPUT_GAMEPAD_RIGHT_SHOULDER,
    GAME_INPUT_GAMEPAD_VIEW, GAME_INPUT_GAMEPAD_X, GAME_INPUT_GAMEPAD_Y, GameInputKeyState,
};
use crate::evdev::InputState;

const EVDEV_STICK_DEADZONE: u16 = 2048;

struct KeyMapping {
    evdev_code: u32,
    virtual_key: u8,
    code_point: u32,
}

#[derive(Clone, Copy)]
enum MappedKey {
    Enter = 0,
    Space = 1,
    Esc = 2,
    Backspace = 3,
    X = 4,
    R = 5,
    Y = 6,
    F = 7,
    Up = 8,
    Down = 9,
    Left = 10,
    Right = 11,
    W = 12,
    S = 13,
    A = 14,
    D = 15,
    I = 16,
    K = 17,
    J = 18,
    L = 19,
    Q = 20,
    E = 21,
    LeftShift = 22,
    LeftCtrl = 23,
    Tab = 24,
    M = 25,
    P = 26,
}

const KEY_MAPPINGS: [KeyMapping; 27] = [
    KeyMapping {
        evdev_code: 28,
        virtual_key: 0x0D,
        code_point: '\r' as u32,
    },
    KeyMapping {
        evdev_code: 57,
        virtual_key: 0x20,
        code_point: ' ' as u32,
    },
    KeyMapping {
        evdev_code: 1,
        virtual_key: 0x1B,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 14,
        virtual_key: 0x08,
        code_point: 0x08,
    },
    KeyMapping {
        evdev_code: 45,
        virtual_key: b'X',
        code_point: 'x' as u32,
    },
    KeyMapping {
        evdev_code: 19,
        virtual_key: b'R',
        code_point: 'r' as u32,
    },
    KeyMapping {
        evdev_code: 21,
        virtual_key: b'Y',
        code_point: 'y' as u32,
    },
    KeyMapping {
        evdev_code: 33,
        virtual_key: b'F',
        code_point: 'f' as u32,
    },
    KeyMapping {
        evdev_code: 103,
        virtual_key: 0x26,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 108,
        virtual_key: 0x28,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 105,
        virtual_key: 0x25,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 106,
        virtual_key: 0x27,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 17,
        virtual_key: b'W',
        code_point: 'w' as u32,
    },
    KeyMapping {
        evdev_code: 31,
        virtual_key: b'S',
        code_point: 's' as u32,
    },
    KeyMapping {
        evdev_code: 30,
        virtual_key: b'A',
        code_point: 'a' as u32,
    },
    KeyMapping {
        evdev_code: 32,
        virtual_key: b'D',
        code_point: 'd' as u32,
    },
    KeyMapping {
        evdev_code: 23,
        virtual_key: b'I',
        code_point: 'i' as u32,
    },
    KeyMapping {
        evdev_code: 37,
        virtual_key: b'K',
        code_point: 'k' as u32,
    },
    KeyMapping {
        evdev_code: 36,
        virtual_key: b'J',
        code_point: 'j' as u32,
    },
    KeyMapping {
        evdev_code: 38,
        virtual_key: b'L',
        code_point: 'l' as u32,
    },
    KeyMapping {
        evdev_code: 16,
        virtual_key: b'Q',
        code_point: 'q' as u32,
    },
    KeyMapping {
        evdev_code: 18,
        virtual_key: b'E',
        code_point: 'e' as u32,
    },
    KeyMapping {
        evdev_code: 42,
        virtual_key: 0xA0,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 29,
        virtual_key: 0xA2,
        code_point: 0,
    },
    KeyMapping {
        evdev_code: 15,
        virtual_key: 0x09,
        code_point: '\t' as u32,
    },
    KeyMapping {
        evdev_code: 50,
        virtual_key: b'M',
        code_point: 'm' as u32,
    },
    KeyMapping {
        evdev_code: 25,
        virtual_key: b'P',
        code_point: 'p' as u32,
    },
];

const _: () = assert!(KEY_MAPPINGS.len() <= u32::BITS as usize);

const fn find_key_index(evdev_code: u32) -> Option<usize> {
    let mut idx = 0usize;
    while idx < KEY_MAPPINGS.len() {
        if KEY_MAPPINGS[idx].evdev_code == evdev_code {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct KeyStateSnapshot {
    mask: u32,
}

impl KeyStateSnapshot {
    #[must_use]
    pub(crate) const fn len(self) -> u32 {
        self.mask.count_ones()
    }

    pub(crate) fn active_key_states(self) -> impl Iterator<Item = GameInputKeyState> {
        KEY_MAPPINGS
            .iter()
            .enumerate()
            .filter(move |(idx, _)| (self.mask & (1u32 << idx)) != 0)
            .map(|(_, mapping)| GameInputKeyState {
                scan_code: mapping.evdev_code,
                code_point: mapping.code_point,
                virtual_key: mapping.virtual_key,
                is_dead_key: 0,
                pad: 0,
            })
    }
}

pub(crate) struct KeyboardGamepadState {
    pressed: [AtomicBool; KEY_MAPPINGS.len()],
}

impl KeyboardGamepadState {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            pressed: [const { AtomicBool::new(false) }; KEY_MAPPINGS.len()],
        }
    }

    pub(crate) fn on_key(&self, evdev_code: u32, pressed: bool) -> bool {
        if let Some(idx) = find_key_index(evdev_code) {
            return self.pressed[idx].swap(pressed, Ordering::AcqRel) != pressed;
        }
        false
    }

    pub(crate) fn on_focus_lost(&self) -> bool {
        let mut changed = false;
        for flag in &self.pressed {
            changed |= flag.swap(false, Ordering::AcqRel);
        }
        changed
    }

    fn is_pressed(&self, key: MappedKey) -> bool {
        self.pressed[key as usize].load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn active_keys(&self) -> KeyStateSnapshot {
        let mut mask = 0u32;
        for (idx, flag) in self.pressed.iter().enumerate() {
            if flag.load(Ordering::Acquire) {
                mask |= 1u32 << idx;
            }
        }
        KeyStateSnapshot { mask }
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> InputState {
        let mut buttons = 0u32;
        if self.is_pressed(MappedKey::Enter) || self.is_pressed(MappedKey::Space) {
            buttons |= GAME_INPUT_GAMEPAD_A;
        }
        if self.is_pressed(MappedKey::Esc) || self.is_pressed(MappedKey::Backspace) {
            buttons |= GAME_INPUT_GAMEPAD_B;
        }
        if self.is_pressed(MappedKey::X) || self.is_pressed(MappedKey::R) {
            buttons |= GAME_INPUT_GAMEPAD_X;
        }
        if self.is_pressed(MappedKey::Y) || self.is_pressed(MappedKey::F) {
            buttons |= GAME_INPUT_GAMEPAD_Y;
        }
        if self.is_pressed(MappedKey::Up) {
            buttons |= GAME_INPUT_GAMEPAD_DPAD_UP;
        }
        if self.is_pressed(MappedKey::Down) {
            buttons |= GAME_INPUT_GAMEPAD_DPAD_DOWN;
        }
        if self.is_pressed(MappedKey::Left) {
            buttons |= GAME_INPUT_GAMEPAD_DPAD_LEFT;
        }
        if self.is_pressed(MappedKey::Right) {
            buttons |= GAME_INPUT_GAMEPAD_DPAD_RIGHT;
        }
        if self.is_pressed(MappedKey::Q) {
            buttons |= GAME_INPUT_GAMEPAD_LEFT_SHOULDER;
        }
        if self.is_pressed(MappedKey::E) {
            buttons |= GAME_INPUT_GAMEPAD_RIGHT_SHOULDER;
        }
        if self.is_pressed(MappedKey::Tab) {
            buttons |= GAME_INPUT_GAMEPAD_VIEW;
        }
        if self.is_pressed(MappedKey::M) || self.is_pressed(MappedKey::P) {
            buttons |= GAME_INPUT_GAMEPAD_MENU;
        }

        let left_trigger = if self.is_pressed(MappedKey::LeftShift) {
            u16::MAX
        } else {
            0
        };
        let right_trigger = if self.is_pressed(MappedKey::LeftCtrl) {
            u16::MAX
        } else {
            0
        };

        InputState {
            buttons,
            left_trigger,
            right_trigger,
            left_stick_x: digital_axis(
                self.is_pressed(MappedKey::D),
                self.is_pressed(MappedKey::A),
            ),
            left_stick_y: digital_axis(
                self.is_pressed(MappedKey::W),
                self.is_pressed(MappedKey::S),
            ),
            right_stick_x: digital_axis(
                self.is_pressed(MappedKey::L),
                self.is_pressed(MappedKey::J),
            ),
            right_stick_y: digital_axis(
                self.is_pressed(MappedKey::I),
                self.is_pressed(MappedKey::K),
            ),
        }
    }
}

const fn digital_axis(positive: bool, negative: bool) -> i16 {
    match (positive, negative) {
        (true, false) => i16::MAX,
        (false, true) => -i16::MAX,
        _ => 0,
    }
}

const fn merge_axis(evdev_axis: i16, kbd_axis: i16) -> i16 {
    if evdev_axis.unsigned_abs() > EVDEV_STICK_DEADZONE {
        evdev_axis
    } else {
        kbd_axis
    }
}

#[must_use]
pub(crate) const fn merge_input_states(evdev: Option<InputState>, kbd: InputState) -> InputState {
    let Some(phys) = evdev else {
        return kbd;
    };
    let left_trigger = if phys.left_trigger >= kbd.left_trigger {
        phys.left_trigger
    } else {
        kbd.left_trigger
    };
    let right_trigger = if phys.right_trigger >= kbd.right_trigger {
        phys.right_trigger
    } else {
        kbd.right_trigger
    };
    InputState {
        buttons: phys.buttons | kbd.buttons,
        left_trigger,
        right_trigger,
        left_stick_x: merge_axis(phys.left_stick_x, kbd.left_stick_x),
        left_stick_y: merge_axis(phys.left_stick_y, kbd.left_stick_y),
        right_stick_x: merge_axis(phys.right_stick_x, kbd.right_stick_x),
        right_stick_y: merge_axis(phys.right_stick_y, kbd.right_stick_y),
    }
}
