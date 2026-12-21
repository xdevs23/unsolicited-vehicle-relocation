// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_ulong;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::{AsRawFd, BorrowedFd};

use controller_core::sys::{
    EINVAL, ENOENT, EOPNOTSUPP, ioctl_int, ioctl_ptr, is_device_gone_error,
};

use crate::protocol::{EffectId, EvdevGuestMsg};
use crate::uapi::{
    EV_FF, EVIOCGEFFECTS, EVIOCRMFF, EVIOCSFF, FF_BIT_BYTES, FF_MAX_EFFECTS, FF_RUMBLE, FfEffect,
    FfReplay, FfRumbleEffect, decode_bitmask, eviocgbit, write_input_event,
};

fn is_ff_unsupported_error(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(EOPNOTSUPP | EINVAL))
}

fn is_effect_missing_error(err: &io::Error) -> bool {
    err.raw_os_error() == Some(ENOENT)
}

fn query_ff_bits(fd: BorrowedFd<'_>) -> io::Result<BTreeSet<u16>> {
    let mut buf = [0u8; FF_BIT_BYTES];
    let ev_ff_u8 = u8::try_from(EV_FF)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "EV_FF out of u8 range"))?;
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid ff bitmask size"))?;
    // SAFETY: `fd` is guaranteed open and valid by `BorrowedFd<'_>`; `buf` is initialized writable
    // stack memory of exact length `len` matching `eviocgbit(ev_ff_u8, len)`. Raw libc ioctl is
    // unavoidable because std has no evdev ioctl API.
    unsafe { ioctl_ptr(fd.as_raw_fd(), eviocgbit(ev_ff_u8, len), buf.as_mut_ptr()) }?;
    Ok(decode_bitmask(&buf))
}

fn query_ff_effects_max(fd: BorrowedFd<'_>) -> io::Result<i32> {
    let mut max_effects: i32 = 0;
    // SAFETY: `fd` is guaranteed open and valid by `BorrowedFd<'_>`; `max_effects` is initialized
    // writable `i32` storage (4 bytes) matching Linux `EVIOCGEFFECTS`. Raw libc ioctl is
    // unavoidable because std has no evdev ioctl API.
    unsafe {
        ioctl_ptr(
            fd.as_raw_fd(),
            EVIOCGEFFECTS,
            (&raw mut max_effects).cast::<u8>(),
        )
    }?;
    Ok(max_effects)
}

pub(crate) fn query_ff_capability(fd: BorrowedFd<'_>) -> io::Result<Option<NonZeroU32>> {
    let ff_bits = match query_ff_bits(fd) {
        Ok(bits) => bits,
        Err(err) if is_ff_unsupported_error(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    if !ff_bits.contains(&FF_RUMBLE) {
        return Ok(None);
    }
    let raw_max = match query_ff_effects_max(fd) {
        Ok(max) => max,
        Err(err) if is_ff_unsupported_error(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Ok(max_effects) = u32::try_from(raw_max) else {
        return Ok(None);
    };
    Ok(NonZeroU32::new(max_effects.min(u32::from(FF_MAX_EFFECTS))))
}

pub(crate) enum HostFfCommand<'a> {
    Upload(&'a mut FfEffect),
    Remove(EffectId),
    Play { effect_id: EffectId, repeat: u16 },
}

pub(crate) trait HostFfIo {
    fn execute(&mut self, command: HostFfCommand<'_>) -> io::Result<()>;
}

pub(crate) struct FdHostFfIo<'a>(pub(crate) BorrowedFd<'a>);

impl HostFfIo for FdHostFfIo<'_> {
    fn execute(&mut self, command: HostFfCommand<'_>) -> io::Result<()> {
        match command {
            HostFfCommand::Upload(effect) => {
                // SAFETY: `self.0` is guaranteed open and valid by `BorrowedFd<'_>`; `effect`
                // points to an initialized `repr(C)` `FfEffect` whose size, alignment, and field
                // offsets match Linux `EVIOCSFF` (48 bytes), verified by compile-time assertions
                // in `uapi.rs`. Raw libc ioctl is unavoidable because std has no evdev API.
                unsafe {
                    ioctl_ptr(
                        self.0.as_raw_fd(),
                        EVIOCSFF,
                        (&raw mut *effect).cast::<u8>(),
                    )
                }
            }
            HostFfCommand::Remove(effect_id) => {
                // SAFETY: `self.0` is guaranteed open and valid by `BorrowedFd<'_>`; `effect_id`
                // is validated in `0..FF_MAX_EFFECTS` and passed by value as `c_ulong` matching
                // Linux `EVIOCRMFF`. Raw libc ioctl is unavoidable because std has no evdev API.
                unsafe {
                    ioctl_int(
                        self.0.as_raw_fd(),
                        EVIOCRMFF,
                        c_ulong::from(effect_id.as_u16()),
                    )
                }
            }
            HostFfCommand::Play { effect_id, repeat } => {
                write_input_event(self.0, EV_FF, effect_id.as_u16(), i32::from(repeat))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RumbleParams {
    strong_magnitude: u16,
    weak_magnitude: u16,
    length_ms: u16,
    delay_ms: u16,
}

#[derive(Debug, Clone, Copy)]
struct EffectSlot {
    host_id: EffectId,
    last_rumble: RumbleParams,
    is_playing: bool,
}

pub(crate) struct HostFfState {
    max_effects: NonZeroU32,
    effect_map: BTreeMap<EffectId, EffectSlot>,
}

impl HostFfState {
    #[must_use]
    pub(crate) fn new(max_effects: NonZeroU32) -> Self {
        Self {
            max_effects,
            effect_map: BTreeMap::new(),
        }
    }

    pub(crate) fn apply_msg<I: HostFfIo>(
        &mut self,
        io: &mut I,
        msg: EvdevGuestMsg,
    ) -> io::Result<()> {
        match msg {
            EvdevGuestMsg::UploadRumble {
                guest_effect_id,
                strong_magnitude,
                weak_magnitude,
                length_ms,
                delay_ms,
            } => {
                if guest_effect_id.as_u32() >= self.max_effects.get() {
                    return Ok(());
                }
                let params = RumbleParams {
                    strong_magnitude,
                    weak_magnitude,
                    length_ms,
                    delay_ms,
                };
                let existing = self.effect_map.get(&guest_effect_id).copied();
                if let Some(slot) = existing
                    && slot.last_rumble == params
                {
                    return Ok(());
                }
                let mut effect = FfEffect::from_rumble(
                    existing.map_or(-1, |slot| slot.host_id.as_i16()),
                    FfRumbleEffect {
                        strong_magnitude,
                        weak_magnitude,
                    },
                    FfReplay {
                        length: length_ms,
                        delay: delay_ms,
                    },
                );
                io.execute(HostFfCommand::Upload(&mut effect))?;
                let Some(host_id) = EffectId::from_i16(effect.id) else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "host ff effect id out of range",
                    ));
                };
                let next_slot = EffectSlot {
                    host_id,
                    last_rumble: params,
                    is_playing: existing.is_some_and(|slot| slot.is_playing),
                };
                if let Some(replaced) = self.effect_map.insert(guest_effect_id, next_slot)
                    && replaced.host_id != host_id
                    && let Err(err) = io.execute(HostFfCommand::Remove(replaced.host_id))
                    && !is_effect_missing_error(&err)
                {
                    return Err(err);
                }
                Ok(())
            }
            EvdevGuestMsg::Erase { guest_effect_id } => {
                let Some(&slot) = self.effect_map.get(&guest_effect_id) else {
                    return Ok(());
                };
                match io.execute(HostFfCommand::Remove(slot.host_id)) {
                    Ok(()) => {
                        self.effect_map.retain(|&id, _| id != guest_effect_id);
                        Ok(())
                    }
                    Err(err) if is_effect_missing_error(&err) => {
                        self.effect_map.retain(|&id, _| id != guest_effect_id);
                        Ok(())
                    }
                    Err(err) if is_device_gone_error(&err) => {
                        self.effect_map.retain(|&id, _| id != guest_effect_id);
                        Err(err)
                    }
                    Err(err) => Err(err),
                }
            }
            EvdevGuestMsg::Play {
                guest_effect_id,
                repeat,
            } => {
                let Some(slot) = self.effect_map.get_mut(&guest_effect_id) else {
                    return Ok(());
                };
                if repeat == 0 && !slot.is_playing {
                    return Ok(());
                }
                match io.execute(HostFfCommand::Play {
                    effect_id: slot.host_id,
                    repeat,
                }) {
                    Ok(()) => {
                        slot.is_playing = repeat > 0;
                        Ok(())
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => Ok(()),
                    Err(err) => Err(err),
                }
            }
        }
    }

    pub(crate) fn erase_all<I: HostFfIo>(&mut self, io: &mut I) {
        for slot in std::mem::take(&mut self.effect_map).into_values() {
            if let Err(err) = io.execute(HostFfCommand::Remove(slot.host_id))
                && !is_device_gone_error(&err)
                && !is_effect_missing_error(&err)
            {
                eprintln!(
                    "evdev: EVIOCRMFF failed for host effect {}: {err}",
                    slot.host_id.as_u8()
                );
            }
        }
    }
}
