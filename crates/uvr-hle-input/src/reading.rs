// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, validate_ptr_alignment, validate_range, write_aligned};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, CreatedComObject};

use crate::abi::{
    GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GameInputGamepadState, GameInputKeyState,
};
use crate::com::{
    GameInputModule, InputInterface, com_error, com_hresult, com_not_impl, report_error,
};
use crate::error::InputError;
use crate::keyboard::KeyStateSnapshot;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ReadingPayload {
    Gamepad(GameInputGamepadState),
    Keyboard(KeyStateSnapshot),
}

#[derive(Clone, Copy)]
pub(crate) struct ReadingSnapshot {
    pub(crate) order: u64,
    pub(crate) sequence: u64,
    pub(crate) timestamp_us: u64,
    pub(crate) device_handle: u64,
    pub(crate) payload: ReadingPayload,
}

impl ReadingSnapshot {
    #[must_use]
    pub(crate) const fn kind(&self) -> u32 {
        match self.payload {
            ReadingPayload::Gamepad(_) => GAME_INPUT_KIND_GAMEPAD,
            ReadingPayload::Keyboard(_) => GAME_INPUT_KIND_KEYBOARD,
        }
    }

    #[must_use]
    pub(crate) const fn gamepad(device_handle: u64, state: GameInputGamepadState) -> Self {
        Self {
            order: 0,
            sequence: 0,
            timestamp_us: 0,
            device_handle,
            payload: ReadingPayload::Gamepad(state),
        }
    }

    #[must_use]
    pub(crate) const fn keyboard(device_handle: u64, keys: KeyStateSnapshot) -> Self {
        Self {
            order: 0,
            sequence: 0,
            timestamp_us: 0,
            device_handle,
            payload: ReadingPayload::Keyboard(keys),
        }
    }
}

fn write_key_states(snapshot: &ReadingSnapshot, args: &[u64]) -> ComCallOutcome {
    let ReadingPayload::Keyboard(keys) = snapshot.payload else {
        return com_hresult(0);
    };
    let (Some(max_count), Some(&array_ptr)) = (arg_u32_at(args, 0), args.get(1)) else {
        return com_hresult(0);
    };
    let active_len = usize::try_from(keys.len()).unwrap_or(0);
    let max_len = usize::try_from(max_count).unwrap_or(usize::MAX);
    let write_count = active_len.min(max_len);
    if write_count == 0 {
        return com_hresult(0);
    }
    if let Err(err) = validate_ptr_alignment::<GameInputKeyState>(array_ptr) {
        report_error(&InputError::from(err));
        return com_hresult(0);
    }
    let Some(byte_len) = write_count.checked_mul(size_of::<GameInputKeyState>()) else {
        report_error(&InputError::Overflow);
        return com_hresult(0);
    };
    let base = match validate_range(array_ptr, byte_len) {
        Ok(start) => start,
        Err(err) => {
            report_error(&InputError::from(err));
            return com_hresult(0);
        }
    };
    for (idx, key_state) in keys.active_key_states().take(write_count).enumerate() {
        let Ok(written_so_far) = u64::try_from(idx) else {
            return com_hresult(0);
        };
        let Some(offset) = idx.checked_mul(size_of::<GameInputKeyState>()) else {
            report_error(&InputError::Overflow);
            return com_hresult(written_so_far);
        };
        let Some(elem_raw) = base.checked_add(offset) else {
            report_error(&InputError::Overflow);
            return com_hresult(written_so_far);
        };
        let Ok(elem_addr) = u64::try_from(elem_raw) else {
            report_error(&InputError::Overflow);
            return com_hresult(written_so_far);
        };
        // SAFETY: Unavoidable across the COM FFI boundary because the guest
        // `GameInputKeyState*` array arrives as a raw integer address. Alignment and total
        // non-overflowing bounds were verified above, and the caller guarantees writable storage
        // for `max_count` `GameInputKeyState` elements.
        if let Err(err) = unsafe { write_aligned(elem_addr, key_state) } {
            report_error(&InputError::from(err));
            return com_hresult(written_so_far);
        }
    }
    match u64::try_from(write_count) {
        Ok(count) => com_hresult(count),
        Err(_) => com_hresult(0),
    }
}

fn write_gamepad_state(snapshot: &ReadingSnapshot, args: &[u64]) -> ComCallOutcome {
    let ReadingPayload::Gamepad(gamepad) = snapshot.payload else {
        return com_hresult(0);
    };
    let Some(&state_ptr) = args.first() else {
        return com_hresult(0);
    };
    // SAFETY: Unavoidable across the COM FFI boundary because the guest
    // `GameInputGamepadState*` arrives as a raw integer address. `write_aligned`
    // verifies non-null, alignment, and non-overflowing bounds; the caller guarantees
    // writable `GameInputGamepadState` storage for this call.
    match unsafe { write_aligned(state_ptr, gamepad) } {
        Ok(()) => com_hresult(1),
        Err(err) => {
            report_error(&InputError::from(err));
            com_hresult(0)
        }
    }
}

impl GameInputModule {
    pub(crate) fn invoke_reading(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        if slot == 0 {
            return self.query_interface(InputInterface::Reading, handle, args);
        }
        let snapshot = match self.inner.lock_tables() {
            Ok(tables) => match tables.readings.get(&handle).copied() {
                Some(snap) => snap,
                None => return com_error(InputError::InvalidHandle),
            },
            Err(err) => return com_error(err),
        };
        match slot {
            3 => com_hresult(u64::from(snapshot.kind())),
            4 => {
                let kind_filter = arg_u32_at(args, 0).unwrap_or(0);
                if (snapshot.kind() & kind_filter) != 0 {
                    com_hresult(snapshot.sequence)
                } else {
                    com_hresult(0)
                }
            }
            5 => com_hresult(snapshot.timestamp_us),
            6 => {
                let Some(&out_ptr) = args.first() else {
                    return com_hresult(0);
                };
                if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
                    return com_error(err.into());
                }
                ComCallOutcome {
                    status: ApiStatus::Ok,
                    return_value: 0,
                    created_object: Some(CreatedComObject {
                        iface_id: ComInterfaceId::GameInputDevice.as_u32(),
                        handle: snapshot.device_handle,
                        out_arg_index: 0,
                        flags: 0,
                    }),
                }
            }
            7 => {
                if let Some(&out_ptr) = args.first()
                    && out_ptr != 0
                    && let Err(err) = Self::zero_ptr_slot(out_ptr)
                {
                    return com_error(err);
                }
                com_hresult(0)
            }
            8..=13 | 16..=21 | 23 | 24 => com_hresult(0),
            14 => match snapshot.payload {
                ReadingPayload::Keyboard(keys) => com_hresult(u64::from(keys.len())),
                ReadingPayload::Gamepad(_) => com_hresult(0),
            },
            15 => write_key_states(&snapshot, args),
            22 => write_gamepad_state(&snapshot, args),
            _ => com_not_impl(),
        }
    }
}
