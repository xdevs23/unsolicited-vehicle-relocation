// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_DOWN,
    GAME_INPUT_GAMEPAD_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_RIGHT, GAME_INPUT_GAMEPAD_DPAD_UP,
    GAME_INPUT_GAMEPAD_LEFT_SHOULDER, GAME_INPUT_GAMEPAD_MENU, GAME_INPUT_GAMEPAD_RIGHT_SHOULDER,
    GAME_INPUT_GAMEPAD_VIEW, GAME_INPUT_GAMEPAD_X, GAME_INPUT_GAMEPAD_Y,
};
use crate::evdev::InputState;

const KEY_ESC: u32 = 1;
const KEY_BACKSPACE: u32 = 14;
const KEY_TAB: u32 = 15;
const KEY_Q: u32 = 16;
const KEY_W: u32 = 17;
const KEY_E: u32 = 18;
const KEY_R: u32 = 19;
const KEY_Y: u32 = 21;
const KEY_I: u32 = 23;
const KEY_P: u32 = 25;
const KEY_ENTER: u32 = 28;
const KEY_LEFTCTRL: u32 = 29;
const KEY_A: u32 = 30;
const KEY_S: u32 = 31;
const KEY_D: u32 = 32;
const KEY_F: u32 = 33;
const KEY_J: u32 = 36;
const KEY_K: u32 = 37;
const KEY_L: u32 = 38;
const KEY_LEFTSHIFT: u32 = 42;
const KEY_X: u32 = 45;
const KEY_M: u32 = 50;
const KEY_SPACE: u32 = 57;
const KEY_UP: u32 = 103;
const KEY_LEFT: u32 = 105;
const KEY_RIGHT: u32 = 106;
const KEY_DOWN: u32 = 108;

const EVDEV_STICK_DEADZONE: u16 = 2048;

#[derive(Clone, Copy)]
enum MappedKey {
    Enter,
    Space,
    Esc,
    Backspace,
    X,
    R,
    Y,
    F,
    Up,
    Down,
    Left,
    Right,
    W,
    S,
    A,
    D,
    I,
    K,
    J,
    L,
    Q,
    E,
    LeftShift,
    LeftCtrl,
    Tab,
    M,
    P,
}

impl MappedKey {
    const COUNT: usize = 27;

    const fn index(self) -> usize {
        self as usize
    }

    const fn from_evdev_code(code: u32) -> Option<Self> {
        match code {
            KEY_ENTER => Some(Self::Enter),
            KEY_SPACE => Some(Self::Space),
            KEY_ESC => Some(Self::Esc),
            KEY_BACKSPACE => Some(Self::Backspace),
            KEY_X => Some(Self::X),
            KEY_R => Some(Self::R),
            KEY_Y => Some(Self::Y),
            KEY_F => Some(Self::F),
            KEY_UP => Some(Self::Up),
            KEY_DOWN => Some(Self::Down),
            KEY_LEFT => Some(Self::Left),
            KEY_RIGHT => Some(Self::Right),
            KEY_W => Some(Self::W),
            KEY_S => Some(Self::S),
            KEY_A => Some(Self::A),
            KEY_D => Some(Self::D),
            KEY_I => Some(Self::I),
            KEY_K => Some(Self::K),
            KEY_J => Some(Self::J),
            KEY_L => Some(Self::L),
            KEY_Q => Some(Self::Q),
            KEY_E => Some(Self::E),
            KEY_LEFTSHIFT => Some(Self::LeftShift),
            KEY_LEFTCTRL => Some(Self::LeftCtrl),
            KEY_TAB => Some(Self::Tab),
            KEY_M => Some(Self::M),
            KEY_P => Some(Self::P),
            _ => None,
        }
    }
}

pub(crate) struct KeyboardGamepadState {
    pressed: [AtomicBool; MappedKey::COUNT],
}

impl KeyboardGamepadState {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            pressed: [const { AtomicBool::new(false) }; MappedKey::COUNT],
        }
    }

    pub(crate) fn on_key(&self, evdev_code: u32, pressed: bool) {
        if let Some(key) = MappedKey::from_evdev_code(evdev_code) {
            self.pressed[key.index()].store(pressed, Ordering::Release);
        }
    }

    pub(crate) fn on_focus_lost(&self) {
        for flag in &self.pressed {
            flag.store(false, Ordering::Release);
        }
    }

    fn is_pressed(&self, key: MappedKey) -> bool {
        self.pressed[key.index()].load(Ordering::Acquire)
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
