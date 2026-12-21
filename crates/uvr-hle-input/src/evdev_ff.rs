// SPDX-License-Identifier: MIT

use std::ffi::c_ulong;
use std::fs::File;
use std::io::{self, Write};
use std::mem::{align_of, offset_of, size_of};
use std::os::fd::{AsRawFd, RawFd};

use crate::abi::GameInputRumbleParams;
use crate::evdev_ioctl::{ioctl_int, ioctl_ptr, linux_ior, linux_iow};
use crate::evdev_map::INPUT_EVENT_BYTES;

pub(crate) const EV_FF: u16 = 0x15;
pub(crate) const FF_RUMBLE: u16 = 0x50;
pub(crate) const EV_BIT_BYTES: usize = (0x1F / 8) + 1;
pub(crate) const FF_BIT_BYTES: usize = (0x7F / 8) + 1;
const ENODEV_LINUX: i32 = 19;

pub(crate) const EVIOCSFF: u64 = linux_iow(b'E', 0x80, 48);
pub(crate) const EVIOCRMFF: u64 = linux_iow(b'E', 0x81, 4);
pub(crate) const EVIOCGEFFECTS: u64 = linux_ior(b'E', 0x84, 4);

const fn eviocgbit(ev_type: u8, size: u32) -> u64 {
    linux_ior(b'E', 0x20 + ev_type, size)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FfTrigger {
    pub(crate) button: u16,
    pub(crate) interval: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FfReplay {
    pub(crate) length: u16,
    pub(crate) delay: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FfEffect {
    pub(crate) effect_type: u16,
    pub(crate) id: i16,
    pub(crate) direction: u16,
    pub(crate) trigger: FfTrigger,
    pub(crate) replay: FfReplay,
    pub(crate) u: [u64; 4],
}

const _: () = {
    assert!(EVIOCSFF == 0x4030_4580);
    assert!(EVIOCRMFF == 0x4004_4581);
    assert!(EVIOCGEFFECTS == 0x8004_4584);
    assert!(size_of::<FfTrigger>() == 4);
    assert!(size_of::<FfReplay>() == 4);
    assert!(size_of::<FfEffect>() == 48);
    assert!(align_of::<FfEffect>() == 8);
    assert!(offset_of!(FfEffect, effect_type) == 0);
    assert!(offset_of!(FfEffect, id) == 2);
    assert!(offset_of!(FfEffect, direction) == 4);
    assert!(offset_of!(FfEffect, trigger) == 6);
    assert!(offset_of!(FfEffect, replay) == 10);
    assert!(offset_of!(FfEffect, u) == 16);
};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct RumbleState {
    pub(crate) low_frequency: f32,
    pub(crate) high_frequency: f32,
    pub(crate) left_trigger: f32,
    pub(crate) right_trigger: f32,
}

#[must_use]
pub(crate) const fn sanitize_rumble_axis(value: f32) -> f32 {
    if !value.is_finite() || value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else {
        value
    }
}

#[must_use]
pub(crate) fn rumble_axis_to_u16(value: f32) -> u16 {
    let clamped = sanitize_rumble_axis(value);
    if clamped <= 0.0 {
        return 0;
    }
    if clamped >= 1.0 {
        return u16::MAX;
    }
    let bits = clamped.to_bits();
    let biased_exp = (bits >> 23) & 0xFF;
    if biased_exp == 0 {
        return 0;
    }
    let exp = biased_exp.cast_signed() - 127;
    let mantissa = (bits & 0x007F_FFFF) | 0x0080_0000;
    let shift = 23 - exp;
    if shift >= 64 {
        return 0;
    }
    let shift_u32 = shift.cast_unsigned();
    let scaled = u64::from(mantissa) * u64::from(u16::MAX);
    let rounded = (scaled + (1u64 << (shift_u32 - 1))) >> shift_u32;
    if rounded >= u64::from(u16::MAX) {
        u16::MAX
    } else {
        let low = rounded & 0xFFFF;
        let Ok(value_u16) = u16::try_from(low) else {
            return u16::MAX;
        };
        value_u16
    }
}

impl RumbleState {
    pub(crate) const ZERO: Self = Self {
        low_frequency: 0.0,
        high_frequency: 0.0,
        left_trigger: 0.0,
        right_trigger: 0.0,
    };

    #[must_use]
    pub(crate) const fn from_params(params: GameInputRumbleParams) -> Self {
        Self {
            low_frequency: sanitize_rumble_axis(params.low_frequency),
            high_frequency: sanitize_rumble_axis(params.high_frequency),
            left_trigger: sanitize_rumble_axis(params.left_trigger),
            right_trigger: sanitize_rumble_axis(params.right_trigger),
        }
    }

    #[must_use]
    pub(crate) const fn sanitize(self) -> Self {
        Self {
            low_frequency: sanitize_rumble_axis(self.low_frequency),
            high_frequency: sanitize_rumble_axis(self.high_frequency),
            left_trigger: sanitize_rumble_axis(self.left_trigger),
            right_trigger: sanitize_rumble_axis(self.right_trigger),
        }
    }

    #[must_use]
    pub(crate) fn to_motor_magnitudes(self) -> (u16, u16) {
        (
            rumble_axis_to_u16(self.low_frequency),
            rumble_axis_to_u16(self.high_frequency),
        )
    }

    #[must_use]
    pub(crate) fn to_ff_effect(self, effect_id: i16) -> FfEffect {
        let (strong_magnitude, weak_magnitude) = self.to_motor_magnitudes();
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&strong_magnitude.to_ne_bytes());
        payload[2..4].copy_from_slice(&weak_magnitude.to_ne_bytes());
        FfEffect {
            effect_type: FF_RUMBLE,
            id: effect_id,
            direction: 0,
            trigger: FfTrigger::default(),
            replay: FfReplay {
                length: 0,
                delay: 0,
            },
            u: [u64::from_ne_bytes(payload), 0, 0, 0],
        }
    }
}

#[must_use]
pub(crate) fn encode_ff_play_event(effect_id: u16, play: bool) -> [u8; INPUT_EVENT_BYTES] {
    let mut raw = [0u8; INPUT_EVENT_BYTES];
    raw[16..18].copy_from_slice(&EV_FF.to_ne_bytes());
    raw[18..20].copy_from_slice(&effect_id.to_ne_bytes());
    raw[20..24].copy_from_slice(&i32::from(play).to_ne_bytes());
    raw
}

fn bitmask_has_bit(bytes: &[u8], code: u16) -> bool {
    let bit_index = usize::from(code);
    bytes
        .get(bit_index / 8)
        .is_some_and(|byte| (byte & (1u8 << (bit_index % 8))) != 0)
}

fn query_supports_rumble(fd: RawFd) -> bool {
    let mut ev_bits = [0u8; EV_BIT_BYTES];
    let Ok(ev_len) = u32::try_from(ev_bits.len()) else {
        return false;
    };
    // SAFETY: `ev_bits` is valid writable memory of exact length `ev_len` matching `eviocgbit(0, ev_len)`.
    if unsafe { ioctl_ptr(fd, eviocgbit(0, ev_len), ev_bits.as_mut_ptr()) }.is_err() {
        return false;
    }
    if !bitmask_has_bit(&ev_bits, EV_FF) {
        return false;
    }
    let mut ff_bits = [0u8; FF_BIT_BYTES];
    let Ok(ev_ff_u8) = u8::try_from(EV_FF) else {
        return false;
    };
    let Ok(ff_len) = u32::try_from(ff_bits.len()) else {
        return false;
    };
    // SAFETY: `ff_bits` is valid writable memory of exact length `ff_len` matching `eviocgbit(EV_FF, ff_len)`.
    if unsafe { ioctl_ptr(fd, eviocgbit(ev_ff_u8, ff_len), ff_bits.as_mut_ptr()) }.is_err() {
        return false;
    }
    if !bitmask_has_bit(&ff_bits, FF_RUMBLE) {
        return false;
    }
    let mut max_effects: i32 = 0;
    // SAFETY: `max_effects` is valid writable `i32` storage matching Linux `EVIOCGEFFECTS` (4 bytes).
    if unsafe { ioctl_ptr(fd, EVIOCGEFFECTS, (&raw mut max_effects).cast::<u8>()) }.is_err() {
        return false;
    }
    max_effects > 0
}

fn upload_ff_effect(fd: RawFd, effect: &mut FfEffect) -> io::Result<()> {
    // SAFETY: `effect` is valid initialized `repr(C)` `FfEffect` storage matching Linux `EVIOCSFF` (48 bytes).
    unsafe { ioctl_ptr(fd, EVIOCSFF, (&raw mut *effect).cast::<u8>()) }
}

fn remove_ff_effect(fd: RawFd, effect_id: i16) -> io::Result<()> {
    let Ok(id_u16) = u16::try_from(effect_id) else {
        return Ok(());
    };
    // SAFETY: Linux `EVIOCRMFF` takes the non-negative force-feedback effect ID by value as `c_ulong`.
    unsafe { ioctl_int(fd, EVIOCRMFF, c_ulong::from(id_u16)) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum FfChannel {
    #[default]
    Unavailable,
    Ready,
    Uploaded {
        effect_id: i16,
        playing: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct FfRumbleState {
    channel: FfChannel,
    last_state: RumbleState,
}

impl FfRumbleState {
    pub(crate) fn on_open(&mut self, fd: RawFd, writable: bool) {
        self.channel = if writable && query_supports_rumble(fd) {
            FfChannel::Ready
        } else {
            FfChannel::Unavailable
        };
        self.last_state = RumbleState::ZERO;
    }

    pub(crate) const fn supports_rumble(&self) -> bool {
        !matches!(self.channel, FfChannel::Unavailable)
    }

    pub(crate) const fn last_state(&self) -> RumbleState {
        self.last_state
    }

    pub(crate) fn apply(&mut self, file: Option<&mut File>, state: RumbleState) -> io::Result<()> {
        let clean = state.sanitize();
        if clean == self.last_state {
            return Ok(());
        }
        let Some(dev) = file else {
            self.last_state = clean;
            return Ok(());
        };
        if matches!(self.channel, FfChannel::Unavailable) {
            self.last_state = clean;
            return Ok(());
        }
        let (strong, weak) = clean.to_motor_magnitudes();
        if strong == 0 && weak == 0 {
            if let FfChannel::Uploaded {
                effect_id,
                playing: true,
            } = self.channel
                && let Ok(code) = u16::try_from(effect_id)
            {
                let bytes = encode_ff_play_event(code, false);
                let written = dev.write(&bytes)?;
                if written != bytes.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "short write stopping ff effect",
                    ));
                }
                self.channel = FfChannel::Uploaded {
                    effect_id,
                    playing: false,
                };
            }
            self.last_state = clean;
            return Ok(());
        }
        let existing_id = match self.channel {
            FfChannel::Uploaded { effect_id, .. } => effect_id,
            FfChannel::Ready | FfChannel::Unavailable => -1,
        };
        let mut effect = clean.to_ff_effect(existing_id);
        upload_ff_effect(dev.as_raw_fd(), &mut effect)?;
        self.channel = FfChannel::Uploaded {
            effect_id: effect.id,
            playing: false,
        };
        let code = u16::try_from(effect.id).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "negative ff effect id returned")
        })?;
        let bytes = encode_ff_play_event(code, true);
        let written = dev.write(&bytes)?;
        if written != bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write playing ff effect",
            ));
        }
        self.channel = FfChannel::Uploaded {
            effect_id: effect.id,
            playing: true,
        };
        self.last_state = clean;
        Ok(())
    }

    pub(crate) fn remove(&mut self, fd: RawFd) {
        if let FfChannel::Uploaded { effect_id, .. } = self.channel
            && let Err(err) = remove_ff_effect(fd, effect_id)
            && err.raw_os_error() != Some(ENODEV_LINUX)
        {
            eprintln!("uvr-hle-input: EVIOCRMFF failed for effect {effect_id}: {err}");
        }
        self.channel = FfChannel::Unavailable;
        self.last_state = RumbleState::ZERO;
    }
}
