// SPDX-License-Identifier: MIT
use std::ffi::c_ulong;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::{AsRawFd, BorrowedFd};

use controller_core::ModuleError;
use controller_core::sys::{EINVAL, ioctl_int, ioctl_ptr, is_device_gone_error};

use crate::protocol::{EffectId, EvdevGuestMsg};
use crate::uapi::{
    EV_FF, EV_UINPUT, FF_RUMBLE, FfEffect, UI_BEGIN_FF_ERASE, UI_BEGIN_FF_UPLOAD, UI_END_FF_ERASE,
    UI_END_FF_UPLOAD, UI_FF_ERASE, UI_FF_UPLOAD, UI_SET_FFBIT, UinputFfErase, UinputFfUpload,
};

pub(crate) fn uinput_set_ffbit(fd: BorrowedFd<'_>, ff_code: u16) -> io::Result<()> {
    // SAFETY: `fd` is guaranteed open and valid for the call by `BorrowedFd<'_>`; Linux
    // `UI_SET_FFBIT` accepts a single `c_ulong` effect code with no pointer dereference.
    // Raw libc ioctl is unavoidable because std has no uinput wrapper.
    unsafe { ioctl_int(fd.as_raw_fd(), UI_SET_FFBIT, c_ulong::from(ff_code)) }
}

pub(crate) enum UinputFfCommand<'a> {
    BeginUpload(&'a mut UinputFfUpload),
    EndUpload(&'a mut UinputFfUpload),
    BeginErase(&'a mut UinputFfErase),
    EndErase(&'a mut UinputFfErase),
}

pub(crate) trait UinputFfIo {
    fn execute(&mut self, command: UinputFfCommand<'_>) -> io::Result<()>;
}

pub(crate) struct FdUinputFfIo<'a>(pub(crate) BorrowedFd<'a>);

impl UinputFfIo for FdUinputFfIo<'_> {
    fn execute(&mut self, command: UinputFfCommand<'_>) -> io::Result<()> {
        let (request, ptr) = match command {
            UinputFfCommand::BeginUpload(upload) => {
                (UI_BEGIN_FF_UPLOAD, (&raw mut *upload).cast::<u8>())
            }
            UinputFfCommand::EndUpload(upload) => {
                (UI_END_FF_UPLOAD, (&raw mut *upload).cast::<u8>())
            }
            UinputFfCommand::BeginErase(erase) => {
                (UI_BEGIN_FF_ERASE, (&raw mut *erase).cast::<u8>())
            }
            UinputFfCommand::EndErase(erase) => (UI_END_FF_ERASE, (&raw mut *erase).cast::<u8>()),
        };
        // SAFETY: `self.0` is guaranteed open and valid by `BorrowedFd<'_>`. Each match arm pairs
        // its Linux uinput ioctl number with an initialized `repr(C)` struct pointer whose size,
        // alignment, and field offsets are verified by compile-time assertions in `uapi.rs`.
        // Raw libc ioctl is unavoidable because std has no uinput force-feedback API.
        unsafe { ioctl_ptr(self.0.as_raw_fd(), request, ptr) }
    }
}

fn is_stale_request_error(err: &io::Error) -> bool {
    err.raw_os_error() == Some(EINVAL)
}

fn handle_ff_upload<I: UinputFfIo>(
    io: &mut I,
    request_id: u32,
    ff_effects_max: NonZeroU32,
) -> Result<Option<EvdevGuestMsg>, ModuleError> {
    let mut upload = UinputFfUpload {
        request_id,
        retval: -EINVAL,
        effect: FfEffect::default(),
        old: FfEffect::default(),
    };
    if let Err(err) = io.execute(UinputFfCommand::BeginUpload(&mut upload)) {
        if is_device_gone_error(&err) {
            return Err(ModuleError::io("UI_BEGIN_FF_UPLOAD", err));
        }
        if !is_stale_request_error(&err) {
            eprintln!("evdev: UI_BEGIN_FF_UPLOAD failed for request {request_id}: {err}");
        }
        return Ok(None);
    }

    let msg = if upload.effect.effect_type == FF_RUMBLE
        && let Some(guest_effect_id) = EffectId::from_i16(upload.effect.id)
        && guest_effect_id.as_u32() < ff_effects_max.get()
    {
        let rumble = upload.effect.rumble();
        upload.retval = 0;
        Some(EvdevGuestMsg::UploadRumble {
            guest_effect_id,
            strong_magnitude: rumble.strong_magnitude,
            weak_magnitude: rumble.weak_magnitude,
            length_ms: upload.effect.replay.length,
            delay_ms: upload.effect.replay.delay,
        })
    } else {
        upload.retval = -EINVAL;
        None
    };

    if let Err(err) = io.execute(UinputFfCommand::EndUpload(&mut upload)) {
        if is_stale_request_error(&err) {
            return Ok(None);
        }
        return Err(ModuleError::io("UI_END_FF_UPLOAD", err));
    }
    Ok(msg)
}

fn handle_ff_erase<I: UinputFfIo>(
    io: &mut I,
    request_id: u32,
    ff_effects_max: NonZeroU32,
) -> Result<Option<EvdevGuestMsg>, ModuleError> {
    let mut erase = UinputFfErase {
        request_id,
        retval: -EINVAL,
        effect_id: 0,
    };
    if let Err(err) = io.execute(UinputFfCommand::BeginErase(&mut erase)) {
        if is_device_gone_error(&err) {
            return Err(ModuleError::io("UI_BEGIN_FF_ERASE", err));
        }
        if !is_stale_request_error(&err) {
            eprintln!("evdev: UI_BEGIN_FF_ERASE failed for request {request_id}: {err}");
        }
        return Ok(None);
    }

    let msg = if let Some(guest_effect_id) = EffectId::from_u32(erase.effect_id)
        && guest_effect_id.as_u32() < ff_effects_max.get()
    {
        erase.retval = 0;
        Some(EvdevGuestMsg::Erase { guest_effect_id })
    } else {
        erase.retval = -EINVAL;
        None
    };

    if let Err(err) = io.execute(UinputFfCommand::EndErase(&mut erase)) {
        if is_stale_request_error(&err) {
            return Ok(None);
        }
        return Err(ModuleError::io("UI_END_FF_ERASE", err));
    }
    Ok(msg)
}

pub(crate) fn handle_uinput_event<I: UinputFfIo>(
    io: &mut I,
    ff_effects_max: NonZeroU32,
    ev_type: u16,
    code: u16,
    value: i32,
) -> Result<Option<EvdevGuestMsg>, ModuleError> {
    if ev_type == EV_UINPUT {
        let request_id = value.cast_unsigned();
        return match code {
            UI_FF_UPLOAD => handle_ff_upload(io, request_id, ff_effects_max),
            UI_FF_ERASE => handle_ff_erase(io, request_id, ff_effects_max),
            _ => Ok(None),
        };
    }
    if ev_type == EV_FF
        && let Some(guest_effect_id) = EffectId::from_u16(code)
        && guest_effect_id.as_u32() < ff_effects_max.get()
        && let Ok(repeat) = u16::try_from(value)
    {
        return Ok(Some(EvdevGuestMsg::Play {
            guest_effect_id,
            repeat,
        }));
    }
    Ok(None)
}
