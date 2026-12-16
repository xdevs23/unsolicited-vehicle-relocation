// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, CreatedComObject};

use crate::abi::GameInputGamepadState;
use crate::com::{
    GameInputModule, InputInterface, com_error, com_hresult, com_not_impl, report_error,
};
use crate::error::InputError;

#[derive(Clone, Copy)]
pub(crate) struct ReadingSnapshot {
    pub(crate) kind: u32,
    pub(crate) sequence: u64,
    pub(crate) timestamp_us: u64,
    pub(crate) device_handle: u64,
    pub(crate) gamepad: GameInputGamepadState,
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
            3 => com_hresult(u64::from(snapshot.kind)),
            4 => com_hresult(snapshot.sequence),
            5 => com_hresult(snapshot.timestamp_us),
            6 => {
                let Some(&out_ptr) = args.first() else {
                    return com_hresult(0);
                };
                if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
                    return com_error(err.into());
                }
                if snapshot.device_handle == 0 {
                    if let Err(err) = Self::zero_ptr_slot(out_ptr) {
                        return com_error(err);
                    }
                    return com_hresult(0);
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
            8..=21 | 23 | 24 => com_hresult(0),
            22 => {
                let Some(&state_ptr) = args.first() else {
                    return com_hresult(0);
                };
                // SAFETY: Unavoidable across the COM FFI boundary because the guest
                // `GameInputGamepadState*` arrives as a raw integer address. `write_aligned`
                // verifies non-null, alignment, and non-overflowing bounds; the caller guarantees
                // writable `GameInputGamepadState` storage for this call.
                match unsafe { write_aligned(state_ptr, snapshot.gamepad) } {
                    Ok(()) => com_hresult(1),
                    Err(err) => {
                        report_error(&InputError::from(err));
                        com_hresult(0)
                    }
                }
            }
            _ => com_not_impl(),
        }
    }
}
