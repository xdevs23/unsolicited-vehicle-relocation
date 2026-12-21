// SPDX-License-Identifier: MIT

pub(crate) const GAMEINPUT_DLL_NAME: &str = "gameinput.dll";
pub(crate) const GAMEINPUT_CREATE_ORDINAL: u16 = 1;

pub(crate) const GAME_INPUT_KIND_KEYBOARD: u32 = 0x0000_0010;
pub(crate) const GAME_INPUT_KIND_GAMEPAD: u32 = 0x0004_0000;

pub(crate) const GAME_INPUT_RUMBLE_LOW_FREQUENCY: u32 = 0x0000_0001;
pub(crate) const GAME_INPUT_RUMBLE_HIGH_FREQUENCY: u32 = 0x0000_0002;

pub(crate) const GAME_INPUT_GAMEPAD_MENU: u32 = 0x0000_0001;
pub(crate) const GAME_INPUT_GAMEPAD_VIEW: u32 = 0x0000_0002;
pub(crate) const GAME_INPUT_GAMEPAD_A: u32 = 0x0000_0004;
pub(crate) const GAME_INPUT_GAMEPAD_B: u32 = 0x0000_0008;
pub(crate) const GAME_INPUT_GAMEPAD_X: u32 = 0x0000_0010;
pub(crate) const GAME_INPUT_GAMEPAD_Y: u32 = 0x0000_0020;
pub(crate) const GAME_INPUT_GAMEPAD_DPAD_UP: u32 = 0x0000_0040;
pub(crate) const GAME_INPUT_GAMEPAD_DPAD_DOWN: u32 = 0x0000_0080;
pub(crate) const GAME_INPUT_GAMEPAD_DPAD_LEFT: u32 = 0x0000_0100;
pub(crate) const GAME_INPUT_GAMEPAD_DPAD_RIGHT: u32 = 0x0000_0200;
pub(crate) const GAME_INPUT_GAMEPAD_LEFT_SHOULDER: u32 = 0x0000_0400;
pub(crate) const GAME_INPUT_GAMEPAD_RIGHT_SHOULDER: u32 = 0x0000_0800;
pub(crate) const GAME_INPUT_GAMEPAD_LEFT_THUMBSTICK: u32 = 0x0000_1000;
pub(crate) const GAME_INPUT_GAMEPAD_RIGHT_THUMBSTICK: u32 = 0x0000_2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Guid {
    pub(crate) data1: u32,
    pub(crate) data2: u16,
    pub(crate) data3: u16,
    pub(crate) data4: [u8; 8],
}

pub(crate) const IID_IUNKNOWN: Guid = Guid {
    data1: 0x0000_0000,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

pub(crate) const IID_IGAME_INPUT: Guid = Guid {
    data1: 0x11BE_2A7E,
    data2: 0x4254,
    data3: 0x445A,
    data4: [0x9C, 0x09, 0xFF, 0xC4, 0x0F, 0x00, 0x69, 0x18],
};

pub(crate) const IID_IGAME_INPUT_READING: Guid = Guid {
    data1: 0x2156_947A,
    data2: 0xE1FA,
    data3: 0x4DE0,
    data4: [0xA3, 0x0B, 0xD8, 0x12, 0x93, 0x1D, 0xBD, 0x8D],
};

pub(crate) const IID_IGAME_INPUT_DEVICE: Guid = Guid {
    data1: 0x31DD_86FB,
    data2: 0x4C1B,
    data3: 0x408A,
    data4: [0x86, 0x8F, 0x43, 0x9B, 0x3C, 0xD4, 0x71, 0x25],
};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub(crate) struct GameInputGamepadState {
    pub(crate) buttons: u32,
    pub(crate) left_trigger: f32,
    pub(crate) right_trigger: f32,
    pub(crate) left_thumbstick_x: f32,
    pub(crate) left_thumbstick_y: f32,
    pub(crate) right_thumbstick_x: f32,
    pub(crate) right_thumbstick_y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub(crate) struct GameInputKeyState {
    pub(crate) scan_code: u32,
    pub(crate) code_point: u32,
    pub(crate) virtual_key: u8,
    pub(crate) is_dead_key: u8,
    pub(crate) pad: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub(crate) struct GameInputRumbleParams {
    pub(crate) low_frequency: f32,
    pub(crate) high_frequency: f32,
    pub(crate) left_trigger: f32,
    pub(crate) right_trigger: f32,
}

const _: () = {
    assert!(core::mem::size_of::<GameInputKeyState>() == 12);
    assert!(core::mem::offset_of!(GameInputKeyState, scan_code) == 0);
    assert!(core::mem::offset_of!(GameInputKeyState, code_point) == 4);
    assert!(core::mem::offset_of!(GameInputKeyState, virtual_key) == 8);
    assert!(core::mem::offset_of!(GameInputKeyState, is_dead_key) == 9);
    assert!(core::mem::offset_of!(GameInputKeyState, pad) == 10);
    assert!(core::mem::size_of::<GameInputRumbleParams>() == 16);
};
