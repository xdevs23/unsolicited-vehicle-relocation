// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, validate_ptr_alignment};
use uvr_runtime_core::{ApiStatus, ComCallOutcome, CreatedComObject};

use crate::abi::{GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD};
use crate::com::{GameInputModule, com_error, com_hresult, report_error};
use crate::error::{GAMEINPUT_E_READING_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_S_OK, InputError};
use crate::reading::ReadingSnapshot;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadingStep {
    Next,
    Previous,
}

fn created_reading_outcome(reading_handle: u64, out_arg_index: u16) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value: HRESULT_S_OK,
        created_object: Some(CreatedComObject {
            iface_id: ComInterfaceId::GameInputReading.as_u32(),
            handle: reading_handle,
            out_arg_index,
            flags: 0,
        }),
    }
}

fn zero_and_invalid_arg(out_reading_ptr: u64) -> ComCallOutcome {
    if let Err(err) = GameInputModule::zero_ptr_slot(out_reading_ptr) {
        return com_error(err);
    }
    com_hresult(HRESULT_E_INVALIDARG)
}

fn zero_and_not_found(out_reading_ptr: u64) -> ComCallOutcome {
    if let Err(err) = GameInputModule::zero_ptr_slot(out_reading_ptr) {
        return com_error(err);
    }
    com_hresult(GAMEINPUT_E_READING_NOT_FOUND)
}

fn decode_optional_device(
    module: &GameInputModule,
    device_ptr: u64,
) -> Result<Option<u64>, InputError> {
    if device_ptr == 0 {
        return Ok(None);
    }
    // SAFETY: Unavoidable across the COM FFI boundary because the optional guest
    // `IGameInputDevice*` arrives as a raw integer address. `read_com_proxy_handle`
    // validates non-null, alignment, vtable match, positive atomic refs, interface ID, and handle.
    let dev_handle = unsafe { read_com_proxy_handle(device_ptr, ComInterfaceId::GameInputDevice) }
        .map_err(|_| InputError::InvalidHandle)?;
    if module.inner.is_known_device_handle(dev_handle) {
        Ok(Some(dev_handle))
    } else {
        Err(InputError::InvalidHandle)
    }
}

fn decode_required_proxy(proxy_ptr: u64, expected: ComInterfaceId) -> Result<u64, InputError> {
    if proxy_ptr == 0 {
        return Err(InputError::NullPointer);
    }
    // SAFETY: Unavoidable across the COM FFI boundary because the guest COM interface
    // pointer arrives as a raw integer address. `read_com_proxy_handle` validates non-null,
    // alignment, vtable match, positive atomic refs, interface ID, and handle.
    unsafe { read_com_proxy_handle(proxy_ptr, expected) }.map_err(|_| InputError::InvalidHandle)
}

impl GameInputModule {
    fn issue_reading_outcome(
        &self,
        snapshot: Option<ReadingSnapshot>,
        out_reading_ptr: u64,
        out_arg_index: u16,
    ) -> ComCallOutcome {
        let Some(snap) = snapshot else {
            return zero_and_not_found(out_reading_ptr);
        };
        match self.inner.insert_reading(&snap) {
            Ok(reading_handle) => created_reading_outcome(reading_handle, out_arg_index),
            Err(err) => {
                if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                    report_error(&write_err);
                }
                com_error(err)
            }
        }
    }

    pub(crate) fn get_current_reading(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(input_kind), Some(&device_ptr), Some(&out_reading_ptr)) =
            (arg_u32_at(args, 0), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_reading_ptr) {
            return com_error(err.into());
        }
        let device_filter = match decode_optional_device(self, device_ptr) {
            Ok(filter) => filter,
            Err(err) => {
                if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                    report_error(&write_err);
                }
                return com_error(err);
            }
        };
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(err),
        };
        if !tables.instances.contains(&handle) {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        }
        let supported = GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_KEYBOARD;
        if (input_kind & supported) == 0 {
            drop(tables);
            return zero_and_not_found(out_reading_ptr);
        }
        if let Err(err) = self
            .inner
            .refresh_history(&mut tables, input_kind, device_filter)
        {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(err);
        }
        let snapshot = tables.history.latest(input_kind, device_filter);
        drop(tables);
        self.issue_reading_outcome(snapshot, out_reading_ptr, 2)
    }

    pub(crate) fn get_relative_reading(
        &self,
        handle: u64,
        args: &[u64],
        step: ReadingStep,
    ) -> ComCallOutcome {
        let (Some(&ref_ptr), Some(input_kind), Some(&device_ptr), Some(&out_reading_ptr)) =
            (args.first(), arg_u32_at(args, 1), args.get(2), args.get(3))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_reading_ptr) {
            return com_error(err.into());
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(err),
        };
        if !tables.instances.contains(&handle) {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        }
        let Ok(ref_handle) = decode_required_proxy(ref_ptr, ComInterfaceId::GameInputReading)
        else {
            drop(tables);
            return zero_and_invalid_arg(out_reading_ptr);
        };
        let Some(reference) = tables.readings.get(&ref_handle).copied() else {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        };
        let device_filter = match decode_optional_device(self, device_ptr) {
            Ok(filter) => filter,
            Err(err) => {
                drop(tables);
                if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                    report_error(&write_err);
                }
                return com_error(err);
            }
        };
        if step == ReadingStep::Next
            && let Err(err) = self
                .inner
                .refresh_history(&mut tables, input_kind, device_filter)
        {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(err);
        }
        let snapshot = match step {
            ReadingStep::Next => tables
                .history
                .next_after(&reference, input_kind, device_filter),
            ReadingStep::Previous => {
                tables
                    .history
                    .previous_before(&reference, input_kind, device_filter)
            }
        };
        drop(tables);
        self.issue_reading_outcome(snapshot, out_reading_ptr, 3)
    }

    pub(crate) fn get_temporal_reading(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&timestamp_us), Some(&device_ptr), Some(&out_reading_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_reading_ptr) {
            return com_error(err.into());
        }
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(err),
        };
        if !tables.instances.contains(&handle) {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        }
        let Ok(dev_handle) = decode_required_proxy(device_ptr, ComInterfaceId::GameInputDevice)
        else {
            drop(tables);
            return zero_and_invalid_arg(out_reading_ptr);
        };
        if !self.inner.is_known_device_handle(dev_handle) {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        }
        let supported = GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_KEYBOARD;
        if let Err(err) = self
            .inner
            .refresh_history(&mut tables, supported, Some(dev_handle))
        {
            drop(tables);
            if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                report_error(&write_err);
            }
            return com_error(err);
        }
        let snapshot = tables.history.at_timestamp(timestamp_us, dev_handle);
        drop(tables);
        self.issue_reading_outcome(snapshot, out_reading_ptr, 2)
    }
}
