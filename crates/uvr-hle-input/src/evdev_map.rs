// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_DOWN,
    GAME_INPUT_GAMEPAD_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_RIGHT, GAME_INPUT_GAMEPAD_DPAD_UP,
    GAME_INPUT_GAMEPAD_LEFT_SHOULDER, GAME_INPUT_GAMEPAD_LEFT_THUMBSTICK, GAME_INPUT_GAMEPAD_MENU,
    GAME_INPUT_GAMEPAD_RIGHT_SHOULDER, GAME_INPUT_GAMEPAD_RIGHT_THUMBSTICK,
    GAME_INPUT_GAMEPAD_VIEW, GAME_INPUT_GAMEPAD_X, GAME_INPUT_GAMEPAD_Y, GameInputGamepadState,
};

pub(crate) const INPUT_EVENT_BYTES: usize = 24;

pub(crate) const EV_SYN: u16 = 0x00;
pub(crate) const EV_KEY: u16 = 0x01;
pub(crate) const EV_ABS: u16 = 0x03;

const SYN_DROPPED: u16 = 0x03;

pub(crate) const BTN_SOUTH: u16 = 0x130;
pub(crate) const BTN_EAST: u16 = 0x131;
pub(crate) const BTN_NORTH: u16 = 0x133;
pub(crate) const BTN_WEST: u16 = 0x134;
const BTN_TL: u16 = 0x136;
const BTN_TR: u16 = 0x137;
const BTN_SELECT: u16 = 0x13A;
const BTN_START: u16 = 0x13B;
const BTN_THUMBL: u16 = 0x13D;
const BTN_THUMBR: u16 = 0x13E;
pub(crate) const BTN_TOUCH: u16 = 0x14A;
const BTN_DPAD_UP: u16 = 0x220;
const BTN_DPAD_DOWN: u16 = 0x221;
const BTN_DPAD_LEFT: u16 = 0x222;
const BTN_DPAD_RIGHT: u16 = 0x223;

pub(crate) const ABS_X: u16 = 0x00;
pub(crate) const ABS_Y: u16 = 0x01;
const ABS_Z: u16 = 0x02;
const ABS_RX: u16 = 0x03;
const ABS_RY: u16 = 0x04;
const ABS_RZ: u16 = 0x05;
const ABS_GAS: u16 = 0x09;
const ABS_BRAKE: u16 = 0x0A;
const ABS_HAT0X: u16 = 0x10;
const ABS_HAT0Y: u16 = 0x11;

pub(crate) const SYNCED_ABS_CODES: [u16; 10] = [
    ABS_X, ABS_Y, ABS_RX, ABS_RY, ABS_Z, ABS_BRAKE, ABS_RZ, ABS_GAS, ABS_HAT0X, ABS_HAT0Y,
];

const SWAPPED_FACE_VENDOR_ID: u16 = 0x057E;

const fn make_button_map(south: u32, east: u32, west: u32, north: u32) -> [(u16, u32); 14] {
    [
        (BTN_SOUTH, south),
        (BTN_EAST, east),
        (BTN_WEST, west),
        (BTN_NORTH, north),
        (BTN_TL, GAME_INPUT_GAMEPAD_LEFT_SHOULDER),
        (BTN_TR, GAME_INPUT_GAMEPAD_RIGHT_SHOULDER),
        (BTN_SELECT, GAME_INPUT_GAMEPAD_VIEW),
        (BTN_START, GAME_INPUT_GAMEPAD_MENU),
        (BTN_THUMBL, GAME_INPUT_GAMEPAD_LEFT_THUMBSTICK),
        (BTN_THUMBR, GAME_INPUT_GAMEPAD_RIGHT_THUMBSTICK),
        (BTN_DPAD_UP, GAME_INPUT_GAMEPAD_DPAD_UP),
        (BTN_DPAD_DOWN, GAME_INPUT_GAMEPAD_DPAD_DOWN),
        (BTN_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_LEFT),
        (BTN_DPAD_RIGHT, GAME_INPUT_GAMEPAD_DPAD_RIGHT),
    ]
}

const STANDARD_BUTTON_MAP: [(u16, u32); 14] = make_button_map(
    GAME_INPUT_GAMEPAD_A,
    GAME_INPUT_GAMEPAD_B,
    GAME_INPUT_GAMEPAD_X,
    GAME_INPUT_GAMEPAD_Y,
);

const SWAPPED_EAST_SOUTH_BUTTON_MAP: [(u16, u32); 14] = make_button_map(
    GAME_INPUT_GAMEPAD_B,
    GAME_INPUT_GAMEPAD_A,
    GAME_INPUT_GAMEPAD_Y,
    GAME_INPUT_GAMEPAD_X,
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum FaceButtonLayout {
    #[default]
    Standard,
    SwappedEastSouth,
}

impl FaceButtonLayout {
    #[must_use]
    pub(crate) const fn from_vendor_id(vendor: u16) -> Self {
        match vendor {
            SWAPPED_FACE_VENDOR_ID => Self::SwappedEastSouth,
            _ => Self::Standard,
        }
    }

    #[must_use]
    const fn button_map(self) -> &'static [(u16, u32); 14] {
        match self {
            Self::Standard => &STANDARD_BUTTON_MAP,
            Self::SwappedEastSouth => &SWAPPED_EAST_SOUTH_BUTTON_MAP,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct InputState {
    pub(crate) buttons: u32,
    pub(crate) left_trigger: u16,
    pub(crate) right_trigger: u16,
    pub(crate) left_stick_x: i16,
    pub(crate) left_stick_y: i16,
    pub(crate) right_stick_x: i16,
    pub(crate) right_stick_y: i16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AxisBounds {
    pub(crate) min: i32,
    pub(crate) max: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GamepadAxisBounds {
    pub(crate) left_x: AxisBounds,
    pub(crate) left_y: AxisBounds,
    pub(crate) right_x: AxisBounds,
    pub(crate) right_y: AxisBounds,
    pub(crate) left_trigger: AxisBounds,
    pub(crate) right_trigger: AxisBounds,
}

impl Default for GamepadAxisBounds {
    fn default() -> Self {
        let stick = AxisBounds {
            min: i32::from(i16::MIN),
            max: i32::from(i16::MAX),
        };
        let trigger = AxisBounds { min: 0, max: 255 };
        Self {
            left_x: stick,
            left_y: stick,
            right_x: stick,
            right_y: stick,
            left_trigger: trigger,
            right_trigger: trigger,
        }
    }
}

impl GamepadAxisBounds {
    pub(crate) fn update_axis(&mut self, code: u16, min: i32, max: i32) {
        if max <= min {
            return;
        }
        let bounds = AxisBounds { min, max };
        match code {
            ABS_X => self.left_x = bounds,
            ABS_Y => self.left_y = bounds,
            ABS_RX => self.right_x = bounds,
            ABS_RY => self.right_y = bounds,
            ABS_Z | ABS_BRAKE => self.left_trigger = bounds,
            ABS_RZ | ABS_GAS => self.right_trigger = bounds,
            _ => {}
        }
    }
}

fn bitmask_bytes_has_bit(bytes: &[u8], code: u16) -> bool {
    let bit_index = usize::from(code);
    let byte_index = bit_index / 8;
    let bit_offset = bit_index % 8;
    bytes
        .get(byte_index)
        .is_some_and(|byte| (byte & (1u8 << bit_offset)) != 0)
}

pub(crate) fn normalize_trigger(value: i32, bounds: AxisBounds) -> u16 {
    let min = i64::from(bounds.min);
    let max = i64::from(bounds.max);
    let span = max - min;
    if span <= 0 {
        return 0;
    }
    let clamped = i64::from(value).clamp(min, max);
    let offset = clamped - min;
    let scaled = (offset * i64::from(u16::MAX) + (span / 2)) / span;
    match u16::try_from(scaled) {
        Ok(val) => val,
        Err(_) => {
            if scaled < 0 {
                0
            } else {
                u16::MAX
            }
        }
    }
}

pub(crate) fn normalize_stick(value: i32, bounds: AxisBounds, invert: bool) -> i16 {
    let min = i64::from(bounds.min);
    let max = i64::from(bounds.max);
    let span = max - min;
    if span <= 0 {
        return 0;
    }
    let clamped = i64::from(value).clamp(min, max);
    let centered = 2 * (clamped - min) - span;
    let mut scaled = (centered * i64::from(i16::MAX)) / span;
    if invert {
        scaled = -scaled;
    }
    match i16::try_from(scaled) {
        Ok(val) => val,
        Err(_) => {
            if scaled < 0 {
                -i16::MAX
            } else {
                i16::MAX
            }
        }
    }
}

fn set_button_bit(buttons: &mut u32, bit: u32, pressed: bool) {
    if pressed {
        *buttons |= bit;
    } else {
        *buttons &= !bit;
    }
}

fn button_bit_for_code(layout: FaceButtonLayout, code: u16) -> Option<u32> {
    layout
        .button_map()
        .iter()
        .find_map(|&(key_code, bit)| (key_code == code).then_some(bit))
}

pub(crate) fn apply_abs_event(
    state: &mut InputState,
    bounds: &GamepadAxisBounds,
    code: u16,
    value: i32,
) {
    match code {
        ABS_X => state.left_stick_x = normalize_stick(value, bounds.left_x, false),
        ABS_Y => state.left_stick_y = normalize_stick(value, bounds.left_y, true),
        ABS_RX => state.right_stick_x = normalize_stick(value, bounds.right_x, false),
        ABS_RY => state.right_stick_y = normalize_stick(value, bounds.right_y, true),
        ABS_Z | ABS_BRAKE => {
            state.left_trigger = normalize_trigger(value, bounds.left_trigger);
        }
        ABS_RZ | ABS_GAS => {
            state.right_trigger = normalize_trigger(value, bounds.right_trigger);
        }
        ABS_HAT0X => {
            set_button_bit(&mut state.buttons, GAME_INPUT_GAMEPAD_DPAD_LEFT, value < 0);
            set_button_bit(&mut state.buttons, GAME_INPUT_GAMEPAD_DPAD_RIGHT, value > 0);
        }
        ABS_HAT0Y => {
            set_button_bit(&mut state.buttons, GAME_INPUT_GAMEPAD_DPAD_UP, value < 0);
            set_button_bit(&mut state.buttons, GAME_INPUT_GAMEPAD_DPAD_DOWN, value > 0);
        }
        _ => {}
    }
}

pub(crate) fn apply_key_bitmask(state: &mut InputState, layout: FaceButtonLayout, key_bits: &[u8]) {
    state.buttons = 0;
    for &(code, bit) in layout.button_map() {
        set_button_bit(
            &mut state.buttons,
            bit,
            bitmask_bytes_has_bit(key_bits, code),
        );
    }
}

pub(crate) fn apply_evdev_event(
    state: &mut InputState,
    bounds: &GamepadAxisBounds,
    layout: FaceButtonLayout,
    ev_type: u16,
    code: u16,
    value: i32,
) -> bool {
    match ev_type {
        EV_SYN => code == SYN_DROPPED,
        EV_KEY => {
            if let Some(mask) = button_bit_for_code(layout, code) {
                set_button_bit(&mut state.buttons, mask, value != 0);
            }
            false
        }
        EV_ABS => {
            apply_abs_event(state, bounds, code, value);
            false
        }
        _ => false,
    }
}

pub(crate) fn apply_raw_evdev_bytes(
    state: &mut InputState,
    bounds: &GamepadAxisBounds,
    layout: FaceButtonLayout,
    bytes: &[u8],
) -> bool {
    let mut dropped = false;
    let (chunks, _) = bytes.as_chunks::<INPUT_EVENT_BYTES>();
    for chunk in chunks {
        let ev_type = u16::from_ne_bytes([chunk[16], chunk[17]]);
        let code = u16::from_ne_bytes([chunk[18], chunk[19]]);
        let value = i32::from_ne_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        if apply_evdev_event(state, bounds, layout, ev_type, code, value) {
            dropped = true;
        }
    }
    dropped
}

#[must_use]
pub(crate) fn gamepad_state_from_input(input: InputState) -> GameInputGamepadState {
    let norm_axis = |v: i16| (f32::from(v) / f32::from(i16::MAX)).clamp(-1.0, 1.0);
    GameInputGamepadState {
        buttons: input.buttons,
        left_trigger: f32::from(input.left_trigger) / f32::from(u16::MAX),
        right_trigger: f32::from(input.right_trigger) / f32::from(u16::MAX),
        left_thumbstick_x: norm_axis(input.left_stick_x),
        left_thumbstick_y: norm_axis(input.left_stick_y),
        right_thumbstick_x: norm_axis(input.right_stick_x),
        right_thumbstick_y: norm_axis(input.right_stick_y),
    }
}
