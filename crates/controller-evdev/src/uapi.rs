// SPDX-License-Identifier: MIT
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("controller bridge requires x86_64 Linux");

use std::collections::BTreeSet;
use std::ffi::c_ulong;
use std::io;
use std::mem::{align_of, offset_of, size_of};
use std::os::fd::{AsRawFd, BorrowedFd, RawFd};

use controller_core::sys::{
    ioctl_int, ioctl_none, ioctl_ptr, linux_io, linux_ior, linux_iow, linux_iowr, truncate_utf8,
    write_fd,
};

pub const UINPUT_MAX_NAME_SIZE: usize = 80;
pub const MAX_DEVICE_NAME_BYTES: usize = UINPUT_MAX_NAME_SIZE - 1;

pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_ABS: u16 = 0x03;
pub const EV_FF: u16 = 0x15;
pub const EV_MAX: usize = 0x1F;
pub const EV_UINPUT: u16 = 0x0101;

pub const UI_FF_UPLOAD: u16 = 1;
pub const UI_FF_ERASE: u16 = 2;

pub const FF_RUMBLE: u16 = 0x50;
pub const FF_CONSTANT: u16 = 0x52;
pub const FF_GAIN: u16 = 0x60;
pub const FF_MAX_EFFECTS: u16 = FF_GAIN;
pub const FF_MAX: usize = 0x7F;

pub const SYN_REPORT: u16 = 0x00;
pub const SYN_DROPPED: u16 = 0x03;

pub const BTN_SOUTH: u16 = 0x130;
pub const BTN_EAST: u16 = 0x131;
pub const BTN_C: u16 = 0x132;
pub const BTN_NORTH: u16 = 0x133;
pub const BTN_WEST: u16 = 0x134;
pub const BTN_Z: u16 = 0x135;
pub const BTN_TL: u16 = 0x136;
pub const BTN_TR: u16 = 0x137;
pub const BTN_TL2: u16 = 0x138;
pub const BTN_TR2: u16 = 0x139;
pub const BTN_SELECT: u16 = 0x13A;
pub const BTN_START: u16 = 0x13B;
pub const BTN_MODE: u16 = 0x13C;
pub const BTN_THUMBL: u16 = 0x13D;
pub const BTN_THUMBR: u16 = 0x13E;
pub const BTN_TOOL_PEN: u16 = 0x140;
pub const BTN_TOUCH: u16 = 0x14A;
pub const BTN_DPAD_UP: u16 = 0x220;
pub const BTN_DPAD_DOWN: u16 = 0x221;
pub const BTN_DPAD_LEFT: u16 = 0x222;
pub const BTN_DPAD_RIGHT: u16 = 0x223;
pub const BTN_TRIGGER_HAPPY1: u16 = 0x2C0;
pub const BTN_TRIGGER_HAPPY2: u16 = 0x2C1;
pub const BTN_TRIGGER_HAPPY3: u16 = 0x2C2;
pub const BTN_TRIGGER_HAPPY4: u16 = 0x2C3;
pub const KEY_MAX: usize = 0x2FF;

pub const ABS_X: u16 = 0x00;
pub const ABS_Y: u16 = 0x01;
pub const ABS_Z: u16 = 0x02;
pub const ABS_RX: u16 = 0x03;
pub const ABS_RY: u16 = 0x04;
pub const ABS_RZ: u16 = 0x05;
pub const ABS_GAS: u16 = 0x09;
pub const ABS_BRAKE: u16 = 0x0A;
pub const ABS_HAT0X: u16 = 0x10;
pub const ABS_HAT0Y: u16 = 0x11;
pub const ABS_HAT1X: u16 = 0x12;
pub const ABS_HAT1Y: u16 = 0x13;
pub const ABS_HAT2X: u16 = 0x14;
pub const ABS_HAT2Y: u16 = 0x15;
pub const ABS_HAT3X: u16 = 0x16;
pub const ABS_HAT3Y: u16 = 0x17;
pub const ABS_MAX: usize = 0x3F;

pub const ALLOWED_KEY_CODES: [u16; 23] = [
    BTN_SOUTH,
    BTN_EAST,
    BTN_C,
    BTN_NORTH,
    BTN_WEST,
    BTN_Z,
    BTN_TL,
    BTN_TR,
    BTN_TL2,
    BTN_TR2,
    BTN_SELECT,
    BTN_START,
    BTN_MODE,
    BTN_THUMBL,
    BTN_THUMBR,
    BTN_DPAD_UP,
    BTN_DPAD_DOWN,
    BTN_DPAD_LEFT,
    BTN_DPAD_RIGHT,
    BTN_TRIGGER_HAPPY1,
    BTN_TRIGGER_HAPPY2,
    BTN_TRIGGER_HAPPY3,
    BTN_TRIGGER_HAPPY4,
];

pub const ALLOWED_ABS_CODES: [u16; 16] = [
    ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, ABS_GAS, ABS_BRAKE, ABS_HAT0X, ABS_HAT0Y,
    ABS_HAT1X, ABS_HAT1Y, ABS_HAT2X, ABS_HAT2Y, ABS_HAT3X, ABS_HAT3Y,
];

pub const EV_BIT_BYTES: usize = (EV_MAX / 8) + 1;
pub const KEY_BIT_BYTES: usize = (KEY_MAX / 8) + 1;
pub const ABS_BIT_BYTES: usize = (ABS_MAX / 8) + 1;
pub const FF_BIT_BYTES: usize = (FF_MAX / 8) + 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InputEvent {
    pub tv_sec: i64,
    pub tv_usec: i64,
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

pub const INPUT_EVENT_SIZE: usize = size_of::<InputEvent>();

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputId {
    pub bustype: u16,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputAbsInfo {
    pub value: i32,
    pub minimum: i32,
    pub maximum: i32,
    pub fuzz: i32,
    pub flat: i32,
    pub resolution: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UinputSetup {
    pub id: InputId,
    pub name: [u8; UINPUT_MAX_NAME_SIZE],
    pub ff_effects_max: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UinputAbsSetup {
    pub code: u16,
    pub absinfo: InputAbsInfo,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FfRumbleEffect {
    pub strong_magnitude: u16,
    pub weak_magnitude: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FfTrigger {
    pub button: u16,
    pub interval: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FfReplay {
    pub length: u16,
    pub delay: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FfEffect {
    pub effect_type: u16,
    pub id: i16,
    pub direction: u16,
    pub trigger: FfTrigger,
    pub replay: FfReplay,
    pub u: [u64; 4],
}

impl FfEffect {
    #[must_use]
    pub fn from_rumble(id: i16, rumble: FfRumbleEffect, replay: FfReplay) -> Self {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&rumble.strong_magnitude.to_ne_bytes());
        payload[2..4].copy_from_slice(&rumble.weak_magnitude.to_ne_bytes());
        Self {
            effect_type: FF_RUMBLE,
            id,
            direction: 0,
            trigger: FfTrigger::default(),
            replay,
            u: [u64::from_ne_bytes(payload), 0, 0, 0],
        }
    }

    #[must_use]
    pub fn rumble(&self) -> FfRumbleEffect {
        let payload = self.u[0].to_ne_bytes();
        FfRumbleEffect {
            strong_magnitude: u16::from_ne_bytes([payload[0], payload[1]]),
            weak_magnitude: u16::from_ne_bytes([payload[2], payload[3]]),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UinputFfUpload {
    pub request_id: u32,
    pub retval: i32,
    pub effect: FfEffect,
    pub old: FfEffect,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UinputFfErase {
    pub request_id: u32,
    pub retval: i32,
    pub effect_id: u32,
}

const _: () = {
    assert!(FF_RUMBLE < FF_CONSTANT && FF_CONSTANT < FF_GAIN);
    assert!(INPUT_EVENT_SIZE == 24);
    assert!(offset_of!(InputEvent, ev_type) == 16);
    assert!(offset_of!(InputEvent, code) == 18);
    assert!(offset_of!(InputEvent, value) == 20);
    assert!(size_of::<InputId>() == 8);
    assert!(size_of::<InputAbsInfo>() == 24);
    assert!(size_of::<UinputSetup>() == 92);
    assert!(size_of::<UinputAbsSetup>() == 28);
    assert!(size_of::<FfRumbleEffect>() == 4);
    assert!(align_of::<FfRumbleEffect>() == 2);
    assert!(offset_of!(FfRumbleEffect, strong_magnitude) == 0);
    assert!(offset_of!(FfRumbleEffect, weak_magnitude) == 2);
    assert!(size_of::<FfTrigger>() == 4);
    assert!(align_of::<FfTrigger>() == 2);
    assert!(offset_of!(FfTrigger, button) == 0);
    assert!(offset_of!(FfTrigger, interval) == 2);
    assert!(size_of::<FfReplay>() == 4);
    assert!(align_of::<FfReplay>() == 2);
    assert!(offset_of!(FfReplay, length) == 0);
    assert!(offset_of!(FfReplay, delay) == 2);
    assert!(size_of::<FfEffect>() == 48);
    assert!(align_of::<FfEffect>() == 8);
    assert!(offset_of!(FfEffect, effect_type) == 0);
    assert!(offset_of!(FfEffect, id) == 2);
    assert!(offset_of!(FfEffect, direction) == 4);
    assert!(offset_of!(FfEffect, trigger) == 6);
    assert!(offset_of!(FfEffect, replay) == 10);
    assert!(offset_of!(FfEffect, u) == 16);
    assert!(size_of::<UinputFfUpload>() == 104);
    assert!(align_of::<UinputFfUpload>() == 8);
    assert!(offset_of!(UinputFfUpload, request_id) == 0);
    assert!(offset_of!(UinputFfUpload, retval) == 4);
    assert!(offset_of!(UinputFfUpload, effect) == 8);
    assert!(offset_of!(UinputFfUpload, old) == 56);
    assert!(size_of::<UinputFfErase>() == 12);
    assert!(align_of::<UinputFfErase>() == 4);
    assert!(offset_of!(UinputFfErase, request_id) == 0);
    assert!(offset_of!(UinputFfErase, retval) == 4);
    assert!(offset_of!(UinputFfErase, effect_id) == 8);
};

pub const UI_DEV_CREATE: u64 = linux_io(b'U', 1);
pub const UI_DEV_DESTROY: u64 = linux_io(b'U', 2);
pub const UI_DEV_SETUP: u64 = linux_iow(b'U', 3, 92);
pub const UI_ABS_SETUP: u64 = linux_iow(b'U', 4, 28);
pub const UI_SET_EVBIT: u64 = linux_iow(b'U', 100, 4);
pub const UI_SET_KEYBIT: u64 = linux_iow(b'U', 101, 4);
pub const UI_SET_ABSBIT: u64 = linux_iow(b'U', 103, 4);
pub const UI_SET_FFBIT: u64 = linux_iow(b'U', 107, 4);
pub const UI_BEGIN_FF_UPLOAD: u64 = linux_iowr(b'U', 200, 104);
pub const UI_END_FF_UPLOAD: u64 = linux_iow(b'U', 201, 104);
pub const UI_BEGIN_FF_ERASE: u64 = linux_iowr(b'U', 202, 12);
pub const UI_END_FF_ERASE: u64 = linux_iow(b'U', 203, 12);
pub const EVIOCGID: u64 = linux_ior(b'E', 0x02, 8);
pub const EVIOCSFF: u64 = linux_iow(b'E', 0x80, 48);
pub const EVIOCRMFF: u64 = linux_iow(b'E', 0x81, 4);
pub const EVIOCGEFFECTS: u64 = linux_ior(b'E', 0x84, 4);

const _: () = {
    assert!(UI_DEV_SETUP == 0x405C_5503);
    assert!(UI_ABS_SETUP == 0x401C_5504);
    assert!(UI_SET_FFBIT == 0x4004_556B);
    assert!(UI_BEGIN_FF_UPLOAD == 0xC068_55C8);
    assert!(UI_END_FF_UPLOAD == 0x4068_55C9);
    assert!(UI_BEGIN_FF_ERASE == 0xC00C_55CA);
    assert!(UI_END_FF_ERASE == 0x400C_55CB);
    assert!(EVIOCGID == 0x8008_4502);
    assert!(EVIOCSFF == 0x4030_4580);
    assert!(EVIOCRMFF == 0x4004_4581);
    assert!(EVIOCGEFFECTS == 0x8004_4584);
};

#[must_use]
pub const fn eviocgname(size: u32) -> u64 {
    linux_ior(b'E', 0x06, size)
}

#[must_use]
pub const fn eviocgkey(size: u32) -> u64 {
    linux_ior(b'E', 0x18, size)
}

#[must_use]
pub const fn eviocgbit(ev_type: u8, size: u32) -> u64 {
    linux_ior(b'E', 0x20 + ev_type, size)
}

#[must_use]
pub const fn eviocgabs(abs_code: u8) -> u64 {
    linux_ior(b'E', 0x40 + abs_code, 24)
}

pub fn uinput_set_evbit(fd: RawFd, ev_type: u16) -> io::Result<()> {
    // SAFETY: UI_SET_EVBIT expects a single c_ulong event type; raw uinput ioctl is unavoidable on Linux.
    unsafe { ioctl_int(fd, UI_SET_EVBIT, c_ulong::from(ev_type)) }
}

pub fn uinput_set_keybit(fd: RawFd, key_code: u16) -> io::Result<()> {
    // SAFETY: UI_SET_KEYBIT expects a single c_ulong key code; raw uinput ioctl is unavoidable on Linux.
    unsafe { ioctl_int(fd, UI_SET_KEYBIT, c_ulong::from(key_code)) }
}

pub fn uinput_set_absbit(fd: RawFd, abs_code: u16) -> io::Result<()> {
    // SAFETY: UI_SET_ABSBIT expects a single c_ulong abs code; raw uinput ioctl is unavoidable on Linux.
    unsafe { ioctl_int(fd, UI_SET_ABSBIT, c_ulong::from(abs_code)) }
}

pub fn uinput_dev_create(fd: RawFd) -> io::Result<()> {
    // SAFETY: UI_DEV_CREATE takes no extra arguments; raw uinput ioctl is unavoidable on Linux.
    unsafe { ioctl_none(fd, UI_DEV_CREATE) }
}

pub fn uinput_dev_destroy(fd: RawFd) -> io::Result<()> {
    // SAFETY: UI_DEV_DESTROY takes no extra arguments; raw uinput ioctl is unavoidable on Linux.
    unsafe { ioctl_none(fd, UI_DEV_DESTROY) }
}

pub fn setup_uinput_abs(fd: RawFd, setup: &mut UinputAbsSetup) -> io::Result<()> {
    // SAFETY: setup points to an initialized repr(C) UinputAbsSetup matching Linux UI_ABS_SETUP (28 bytes).
    unsafe { ioctl_ptr(fd, UI_ABS_SETUP, (&raw mut *setup).cast::<u8>()) }
}

pub fn setup_uinput_dev(fd: RawFd, setup: &mut UinputSetup) -> io::Result<()> {
    // SAFETY: setup points to an initialized repr(C) UinputSetup matching Linux UI_DEV_SETUP (92 bytes).
    unsafe { ioctl_ptr(fd, UI_DEV_SETUP, (&raw mut *setup).cast::<u8>()) }
}

#[must_use]
pub fn decode_bitmask(raw: &[u8]) -> BTreeSet<u16> {
    let mut bits = BTreeSet::new();
    for (byte_idx, &byte_val) in raw.iter().enumerate() {
        if byte_val == 0 {
            continue;
        }
        for bit in 0u16..8 {
            if (byte_val & (1u8 << bit)) != 0
                && let Ok(code) = u16::try_from(byte_idx * 8 + usize::from(bit))
            {
                bits.extend(std::iter::once(code));
            }
        }
    }
    bits
}

pub fn query_ev_bits(fd: RawFd) -> io::Result<BTreeSet<u16>> {
    let mut buf = [0u8; EV_BIT_BYTES];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid ev bitmask size"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into eviocgbit(0, len).
    unsafe { ioctl_ptr(fd, eviocgbit(0, len), buf.as_mut_ptr()) }?;
    Ok(decode_bitmask(&buf))
}

pub fn query_key_bits(fd: RawFd) -> io::Result<BTreeSet<u16>> {
    let mut buf = [0u8; KEY_BIT_BYTES];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid key bitmask size"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into eviocgbit(1, len).
    unsafe { ioctl_ptr(fd, eviocgbit(1, len), buf.as_mut_ptr()) }?;
    Ok(decode_bitmask(&buf))
}

pub fn query_abs_bits(fd: RawFd) -> io::Result<BTreeSet<u16>> {
    let mut buf = [0u8; ABS_BIT_BYTES];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid abs bitmask size"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into eviocgbit(3, len).
    unsafe { ioctl_ptr(fd, eviocgbit(3, len), buf.as_mut_ptr()) }?;
    Ok(decode_bitmask(&buf))
}

pub fn query_input_id(fd: RawFd) -> io::Result<InputId> {
    let mut id = InputId {
        bustype: 0,
        vendor: 0,
        product: 0,
        version: 0,
    };
    // SAFETY: id is valid writable repr(C) InputId storage matching EVIOCGID (8 bytes).
    unsafe { ioctl_ptr(fd, EVIOCGID, (&raw mut id).cast::<u8>()) }?;
    Ok(id)
}

pub fn query_name(fd: RawFd) -> io::Result<String> {
    let mut buf = [0u8; UINPUT_MAX_NAME_SIZE];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid name buffer size"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into eviocgname(len).
    unsafe { ioctl_ptr(fd, eviocgname(len), buf.as_mut_ptr()) }?;
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let decoded = String::from_utf8_lossy(&buf[..end]);
    Ok(truncate_utf8(&decoded, MAX_DEVICE_NAME_BYTES))
}

pub fn query_key_state(fd: RawFd) -> io::Result<BTreeSet<u16>> {
    let mut buf = [0u8; KEY_BIT_BYTES];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid key state size"))?;
    // SAFETY: buf is valid writable memory of exact length len encoded into eviocgkey(len).
    unsafe { ioctl_ptr(fd, eviocgkey(len), buf.as_mut_ptr()) }?;
    Ok(decode_bitmask(&buf))
}

pub fn query_abs_state(fd: RawFd, code: u16) -> io::Result<InputAbsInfo> {
    let code_u8 = u8::try_from(code)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "abs code out of u8 range"))?;
    let mut info = InputAbsInfo {
        value: 0,
        minimum: 0,
        maximum: 0,
        fuzz: 0,
        flat: 0,
        resolution: 0,
    };
    // SAFETY: info is valid writable repr(C) InputAbsInfo storage matching eviocgabs (24 bytes).
    unsafe { ioctl_ptr(fd, eviocgabs(code_u8), (&raw mut info).cast::<u8>()) }?;
    Ok(info)
}

#[must_use]
pub fn encode_input_event_bytes(ev_type: u16, code: u16, value: i32) -> [u8; INPUT_EVENT_SIZE] {
    let mut out = [0u8; INPUT_EVENT_SIZE];
    out[16..18].copy_from_slice(&ev_type.to_ne_bytes());
    out[18..20].copy_from_slice(&code.to_ne_bytes());
    out[20..24].copy_from_slice(&value.to_ne_bytes());
    out
}

#[must_use]
pub fn decode_input_event_bytes(raw: &[u8; INPUT_EVENT_SIZE]) -> (u16, u16, i32) {
    let ev_type = u16::from_ne_bytes([raw[16], raw[17]]);
    let code = u16::from_ne_bytes([raw[18], raw[19]]);
    let value = i32::from_ne_bytes([raw[20], raw[21], raw[22], raw[23]]);
    (ev_type, code, value)
}

pub fn write_input_event(
    fd: BorrowedFd<'_>,
    ev_type: u16,
    code: u16,
    value: i32,
) -> io::Result<()> {
    let bytes = encode_input_event_bytes(ev_type, code, value);
    let written = write_fd(fd.as_raw_fd(), &bytes)?;
    if written != bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "short write for input event",
        ));
    }
    Ok(())
}
