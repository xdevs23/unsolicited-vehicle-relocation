// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{
    arg_u32_at, read_aligned, read_unaligned, validate_ptr_alignment, write_aligned,
};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, CreatedComObject,
};

use crate::abi::{
    GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GAME_INPUT_RUMBLE_HIGH_FREQUENCY,
    GAME_INPUT_RUMBLE_LOW_FREQUENCY, GameInputRumbleParams,
};
use crate::com::{
    GameInputModule, InputInterface, com_error, com_hresult, com_not_impl, report_error,
};
use crate::error::{
    GAMEINPUT_E_DEVICE_DISCONNECTED, HRESULT_E_INVALIDARG, HRESULT_S_OK, InputError,
};
use crate::evdev_ff::RumbleState;

pub(crate) const GAME_INPUT_DEVICE_CONNECTED: u64 = 1;
pub(crate) const GAME_INPUT_FAMILY_CONSOLE: u32 = 1;
pub(crate) const APP_LOCAL_DEVICE_ID_BYTES: usize = 32;
pub(crate) const PRIMARY_GAMEPAD_DEVICE_ID: [u8; APP_LOCAL_DEVICE_ID_BYTES] = [
    0x55, 0x56, 0x52, 0x01, 0x47, 0x41, 0x4D, 0x45, 0x50, 0x41, 0x44, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x04, 0x5E, 0x02, 0xEA, 0x00, 0x01, 0x00, 0x00, 0x55, 0x56, 0x52, 0x49, 0x4E, 0x50, 0x55, 0x54,
];
pub(crate) const PRIMARY_KEYBOARD_DEVICE_ID: [u8; APP_LOCAL_DEVICE_ID_BYTES] = [
    0x55, 0x56, 0x52, 0x01, 0x4B, 0x45, 0x59, 0x42, 0x4F, 0x41, 0x52, 0x44, 0x00, 0x00, 0x00, 0x02,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x55, 0x56, 0x52, 0x49, 0x4E, 0x50, 0x55, 0x54,
];

const GAME_INPUT_DEVICE_INFO_SIZE: u32 = 0x140;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct GameInputDeviceInfo {
    pub(crate) info_size: u32,
    pub(crate) vendor_id: u16,
    pub(crate) product_id: u16,
    pub(crate) revision_number: u16,
    pub(crate) interface_number: u8,
    pub(crate) collection_number: u8,
    pub(crate) usage_page: u16,
    pub(crate) usage_id: u16,
    pub(crate) hardware_version: [u16; 4],
    pub(crate) firmware_version: [u16; 4],
    pub(crate) device_id: [u8; APP_LOCAL_DEVICE_ID_BYTES],
    pub(crate) device_root_id: [u8; APP_LOCAL_DEVICE_ID_BYTES],
    pub(crate) device_family: u32,
    pub(crate) capabilities: u32,
    pub(crate) supported_input: u32,
    pub(crate) supported_rumble_motors: u32,
    pub(crate) trailing: [u64; 26],
}

impl GameInputDeviceInfo {
    #[must_use]
    pub(crate) const fn primary_gamepad() -> Self {
        Self::primary_gamepad_with_rumble(false)
    }

    #[must_use]
    pub(crate) const fn primary_gamepad_with_rumble(supports_rumble: bool) -> Self {
        let supported_rumble_motors = if supports_rumble {
            GAME_INPUT_RUMBLE_LOW_FREQUENCY | GAME_INPUT_RUMBLE_HIGH_FREQUENCY
        } else {
            0
        };
        Self {
            info_size: GAME_INPUT_DEVICE_INFO_SIZE,
            vendor_id: 0x045E,
            product_id: 0x02EA,
            revision_number: 1,
            interface_number: 0,
            collection_number: 0,
            usage_page: 0x0001,
            usage_id: 0x0005,
            hardware_version: [1, 0, 0, 0],
            firmware_version: [1, 0, 0, 0],
            device_id: PRIMARY_GAMEPAD_DEVICE_ID,
            device_root_id: PRIMARY_GAMEPAD_DEVICE_ID,
            device_family: GAME_INPUT_FAMILY_CONSOLE,
            capabilities: 0,
            supported_input: GAME_INPUT_KIND_GAMEPAD,
            supported_rumble_motors,
            trailing: [0; 26],
        }
    }

    #[must_use]
    pub(crate) const fn primary_keyboard() -> Self {
        Self {
            info_size: GAME_INPUT_DEVICE_INFO_SIZE,
            vendor_id: 0,
            product_id: 1,
            revision_number: 1,
            interface_number: 0,
            collection_number: 0,
            usage_page: 0x0001,
            usage_id: 0x0006,
            hardware_version: [1, 0, 0, 0],
            firmware_version: [1, 0, 0, 0],
            device_id: PRIMARY_KEYBOARD_DEVICE_ID,
            device_root_id: PRIMARY_KEYBOARD_DEVICE_ID,
            device_family: GAME_INPUT_FAMILY_CONSOLE,
            capabilities: 0,
            supported_input: GAME_INPUT_KIND_KEYBOARD,
            supported_rumble_motors: 0,
            trailing: [0; 26],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub(crate) struct GameInputBatteryState {
    pub(crate) charge_rate: f32,
    pub(crate) max_charge_rate: f32,
    pub(crate) remaining_capacity: f32,
    pub(crate) full_charge_capacity: f32,
    pub(crate) status: u32,
}

const _: () = {
    assert!(size_of::<GameInputDeviceInfo>() == GAME_INPUT_DEVICE_INFO_SIZE as usize);
    assert!(offset_of!(GameInputDeviceInfo, info_size) == 0x00);
    assert!(offset_of!(GameInputDeviceInfo, vendor_id) == 0x04);
    assert!(offset_of!(GameInputDeviceInfo, product_id) == 0x06);
    assert!(offset_of!(GameInputDeviceInfo, revision_number) == 0x08);
    assert!(offset_of!(GameInputDeviceInfo, interface_number) == 0x0A);
    assert!(offset_of!(GameInputDeviceInfo, collection_number) == 0x0B);
    assert!(offset_of!(GameInputDeviceInfo, usage_page) == 0x0C);
    assert!(offset_of!(GameInputDeviceInfo, usage_id) == 0x0E);
    assert!(offset_of!(GameInputDeviceInfo, hardware_version) == 0x10);
    assert!(offset_of!(GameInputDeviceInfo, firmware_version) == 0x18);
    assert!(offset_of!(GameInputDeviceInfo, device_id) == 0x20);
    assert!(offset_of!(GameInputDeviceInfo, device_root_id) == 0x40);
    assert!(offset_of!(GameInputDeviceInfo, device_family) == 0x60);
    assert!(offset_of!(GameInputDeviceInfo, capabilities) == 0x64);
    assert!(offset_of!(GameInputDeviceInfo, supported_input) == 0x68);
    assert!(offset_of!(GameInputDeviceInfo, supported_rumble_motors) == 0x6C);
    assert!(offset_of!(GameInputDeviceInfo, trailing) == 0x70);
    assert!(size_of::<GameInputBatteryState>() == 20);
};

impl GameInputModule {
    pub(crate) fn invoke_device(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        if slot == 0 {
            return self.query_interface(InputInterface::Device, handle, args);
        }
        let is_gamepad = handle == self.inner.device_handle;
        let is_keyboard = handle == self.inner.keyboard_device_handle;
        if !is_gamepad && !is_keyboard {
            return com_error(InputError::InvalidHandle);
        }
        match slot {
            3 => {
                if is_keyboard {
                    com_hresult(self.inner.keyboard_device_info_addr())
                } else {
                    match self.inner.device_info_addr() {
                        Ok(addr) => com_hresult(addr),
                        Err(err) => com_error(err),
                    }
                }
            }
            4 => {
                if is_keyboard {
                    com_hresult(GAME_INPUT_DEVICE_CONNECTED)
                } else {
                    match self.inner.is_gamepad_connected() {
                        Ok(true) => com_hresult(GAME_INPUT_DEVICE_CONNECTED),
                        Ok(false) => com_hresult(0),
                        Err(err) => com_error(err),
                    }
                }
            }
            5 => {
                if let Some(&out_ptr) = args.first()
                    && out_ptr != 0
                {
                    let battery = GameInputBatteryState::default();
                    // SAFETY: Unavoidable across the COM FFI boundary because the guest
                    // `GameInputBatteryState*` arrives as a raw integer address. `write_aligned`
                    // verifies non-null, alignment, and non-overflowing bounds; the caller
                    // guarantees writable `GameInputBatteryState` storage for this call.
                    if let Err(err) = unsafe { write_aligned(out_ptr, battery) } {
                        report_error(&InputError::from(err));
                    }
                }
                com_hresult(0)
            }
            10 => {
                if is_gamepad {
                    self.set_rumble_state(args)
                } else {
                    com_hresult(0)
                }
            }
            6..=9 | 11..=18 => com_hresult(0),
            _ => com_not_impl(),
        }
    }

    fn set_rumble_state(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&params_ptr) = args.first() else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        let state = if params_ptr == 0 {
            RumbleState::ZERO
        } else {
            // SAFETY: Unavoidable across the COM FFI boundary because the guest
            // `const GameInputRumbleParams*` arrives as a raw integer address. `read_aligned`
            // verifies non-null, alignment, and non-overflowing bounds; the caller guarantees
            // readable `GameInputRumbleParams` storage for this call.
            match unsafe { read_aligned::<GameInputRumbleParams>(params_ptr) } {
                Ok(params) => RumbleState::from_params(params),
                Err(err) => return com_error(err.into()),
            }
        };
        match self.inner.set_rumble(state) {
            Ok(()) => com_hresult(0),
            Err(err) => com_error(err),
        }
    }

    pub(crate) fn register_device_callback(&self, handle: u64, args: &[u64]) -> ComInvokeOutcome {
        let token = match self.register_callback_token(handle, args.get(5), args.get(6)) {
            Ok(token) => token,
            Err(outcome) => return ComInvokeOutcome::Completed(outcome),
        };
        let input_filter = arg_u32_at(args, 1).unwrap_or(0);
        let status_filter = arg_u32_at(args, 2).unwrap_or(0);
        let enumeration_kind = arg_u32_at(args, 3).unwrap_or(0);
        let context = args.get(4).copied().unwrap_or(0);
        let callback_fn = args.get(5).copied().unwrap_or(0);
        if (input_filter & GAME_INPUT_KIND_GAMEPAD) != 0
            && (status_filter & 1) != 0
            && enumeration_kind != 0
        {
            return match self.inner.is_gamepad_connected() {
                Ok(true) => ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallback {
                    fn_ptr: callback_fn,
                    args: [
                        token,
                        context,
                        0,
                        self.inner.timestamp_us(),
                        GAME_INPUT_DEVICE_CONNECTED,
                        0,
                    ],
                    com_arg: Some(CreatedComObject {
                        iface_id: ComInterfaceId::GameInputDevice.as_u32(),
                        handle: self.inner.device_handle,
                        out_arg_index: 2,
                        flags: 0,
                    }),
                    return_value: HRESULT_S_OK,
                }),
                Ok(false) => ComInvokeOutcome::Completed(com_hresult(HRESULT_S_OK)),
                Err(err) => ComInvokeOutcome::Completed(com_error(err)),
            };
        }
        ComInvokeOutcome::Completed(com_hresult(HRESULT_S_OK))
    }

    pub(crate) fn find_device_from_id(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(&value_ptr), Some(&out_device_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_device_ptr) {
            return com_error(err.into());
        }
        match self.inner.has_instance(handle) {
            Ok(true) => {}
            Ok(false) => {
                if let Err(write_err) = Self::zero_ptr_slot(out_device_ptr) {
                    report_error(&write_err);
                }
                return com_error(InputError::InvalidHandle);
            }
            Err(err) => return com_error(err),
        }
        // SAFETY: Unavoidable across the COM FFI boundary because the guest
        // `const APP_LOCAL_DEVICE_ID*` arrives as a raw integer address. `read_unaligned`
        // verifies non-null and non-overflowing bounds; the caller guarantees 32 readable bytes.
        let requested_id =
            match unsafe { read_unaligned::<[u8; APP_LOCAL_DEVICE_ID_BYTES]>(value_ptr) } {
                Ok(id) => id,
                Err(err) => {
                    if let Err(write_err) = Self::zero_ptr_slot(out_device_ptr) {
                        report_error(&write_err);
                    }
                    return com_error(err.into());
                }
            };
        if requested_id == self.inner.keyboard_device_info.device_id {
            return ComCallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_S_OK,
                created_object: Some(CreatedComObject {
                    iface_id: ComInterfaceId::GameInputDevice.as_u32(),
                    handle: self.inner.keyboard_device_handle,
                    out_arg_index: 1,
                    flags: 0,
                }),
            };
        }
        if requested_id == self.inner.device_info.device_id {
            match self.inner.is_gamepad_connected() {
                Ok(true) => {
                    return ComCallOutcome {
                        status: ApiStatus::Ok,
                        return_value: HRESULT_S_OK,
                        created_object: Some(CreatedComObject {
                            iface_id: ComInterfaceId::GameInputDevice.as_u32(),
                            handle: self.inner.device_handle,
                            out_arg_index: 1,
                            flags: 0,
                        }),
                    };
                }
                Ok(false) => {}
                Err(err) => {
                    if let Err(write_err) = Self::zero_ptr_slot(out_device_ptr) {
                        report_error(&write_err);
                    }
                    return com_error(err);
                }
            }
        }
        if let Err(err) = Self::zero_ptr_slot(out_device_ptr) {
            return com_error(err);
        }
        com_hresult(GAMEINPUT_E_DEVICE_DISCONNECTED)
    }
}
