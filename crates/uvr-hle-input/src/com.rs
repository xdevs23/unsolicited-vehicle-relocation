// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_aligned, validate_ptr_alignment, write_aligned};
use uvr_runtime_core::{
    ApiModule, ApiStatus, CallOutcome, ComCallOutcome, ComDispatcher, ComInvokeContext,
    ComInvokeOutcome, CreatedComObject, SymbolKey,
};

use crate::abi::{
    GAME_INPUT_KIND_GAMEPAD, GAMEINPUT_CREATE_ORDINAL, GAMEINPUT_DLL_NAME, Guid, IID_IGAME_INPUT,
    IID_IGAME_INPUT_DEVICE, IID_IGAME_INPUT_READING, IID_IUNKNOWN,
};
use crate::error::{
    GAMEINPUT_E_READING_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_NOTIMPL,
    HRESULT_S_OK, InputError,
};
use crate::evdev::{EvdevInputBackend, gamepad_state_from_input};
use crate::reading::ReadingSnapshot;
pub(crate) use crate::state::CallbackState;
use crate::state::GameInputInner;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputInterface {
    Root,
    Reading,
    Device,
}

impl InputInterface {
    fn from_raw(iface_id: u32) -> Option<Self> {
        match ComInterfaceId::from_u32(iface_id) {
            Some(ComInterfaceId::GameInput) => Some(Self::Root),
            Some(ComInterfaceId::GameInputReading) => Some(Self::Reading),
            Some(ComInterfaceId::GameInputDevice) => Some(Self::Device),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct GameInputModule {
    pub(crate) inner: Arc<GameInputInner>,
}

impl GameInputModule {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_backend(EvdevInputBackend::new())
    }

    #[must_use]
    pub(crate) fn with_backend(backend: EvdevInputBackend) -> Self {
        Self {
            inner: Arc::new(GameInputInner::with_backend(backend)),
        }
    }

    pub(crate) fn zero_ptr_slot(ptr_addr: u64) -> Result<(), InputError> {
        // SAFETY: Unavoidable across the C/COM FFI boundary because the guest output pointer
        // arrives as a raw integer address. `write_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees `ptr_addr` points to writable `u64` storage.
        unsafe { write_aligned::<u64>(ptr_addr, 0) }.map_err(InputError::from)
    }

    pub(crate) fn query_interface(
        &self,
        iface: InputInterface,
        handle: u64,
        args: &[u64],
    ) -> ComCallOutcome {
        let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(ppv_ptr) {
            return com_error(err.into());
        }
        let valid_handle = match iface {
            InputInterface::Device => handle == self.inner.device_handle,
            InputInterface::Root | InputInterface::Reading => match self.inner.lock_tables() {
                Ok(tables) => match iface {
                    InputInterface::Root => tables.instances.contains(&handle),
                    InputInterface::Reading => tables.readings.contains_key(&handle),
                    InputInterface::Device => false,
                },
                Err(err) => return com_error(err),
            },
        };
        if !valid_handle {
            if let Err(write_err) = Self::zero_ptr_slot(ppv_ptr) {
                report_error(&write_err);
            }
            return com_error(InputError::InvalidHandle);
        }
        // SAFETY: Unavoidable across the COM FFI boundary because the guest `REFIID` pointer
        // arrives as a raw integer address. `read_aligned` verifies non-null, alignment, and
        // non-overflowing bounds; the caller guarantees `riid_ptr` points to an initialized `Guid`.
        let riid = match unsafe { read_aligned::<Guid>(riid_ptr) } {
            Ok(riid) => riid,
            Err(err) => {
                if let Err(write_err) = Self::zero_ptr_slot(ppv_ptr) {
                    report_error(&write_err);
                }
                return com_error(err.into());
            }
        };
        let (expected_iid, com_id) = match iface {
            InputInterface::Root => (IID_IGAME_INPUT, ComInterfaceId::GameInput),
            InputInterface::Reading => (IID_IGAME_INPUT_READING, ComInterfaceId::GameInputReading),
            InputInterface::Device => (IID_IGAME_INPUT_DEVICE, ComInterfaceId::GameInputDevice),
        };
        if riid == IID_IUNKNOWN || riid == expected_iid {
            return ComCallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_S_OK,
                created_object: Some(CreatedComObject {
                    iface_id: com_id.as_u32(),
                    handle,
                    out_arg_index: 1,
                    flags: 0,
                }),
            };
        }
        if let Err(err) = Self::zero_ptr_slot(ppv_ptr) {
            return com_error(err);
        }
        com_hresult(HRESULT_E_NOINTERFACE)
    }

    fn get_current_reading(&self, handle: u64, args: &[u64]) -> ComCallOutcome {
        let (Some(input_kind), Some(&out_reading_ptr)) = (arg_u32_at(args, 0), args.get(2)) else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_reading_ptr) {
            return com_error(err.into());
        }
        match self.inner.lock_tables() {
            Ok(tables) if tables.instances.contains(&handle) => {}
            Ok(_) => return com_error(InputError::InvalidHandle),
            Err(err) => return com_error(err),
        }
        if (input_kind & GAME_INPUT_KIND_GAMEPAD) == 0 {
            return Self::reading_not_found(Some(&out_reading_ptr));
        }
        let polled = match self.inner.poll_gamepad() {
            Ok(Some(state)) => state,
            Ok(None) => return Self::reading_not_found(Some(&out_reading_ptr)),
            Err(err) => {
                if let Err(write_err) = Self::zero_ptr_slot(out_reading_ptr) {
                    report_error(&write_err);
                }
                return com_error(err);
            }
        };
        let snapshot = ReadingSnapshot {
            kind: GAME_INPUT_KIND_GAMEPAD,
            sequence: self.inner.next_sequence(),
            timestamp_us: self.inner.timestamp_us(),
            device_handle: self.inner.device_handle,
            gamepad: gamepad_state_from_input(polled),
        };
        let reading_handle = match self.inner.insert_reading(snapshot) {
            Ok(id) => id,
            Err(err) => return com_error(err),
        };
        ComCallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::GameInputReading.as_u32(),
                handle: reading_handle,
                out_arg_index: 2,
                flags: 0,
            }),
        }
    }

    fn reading_not_found(out_reading_ptr: Option<&u64>) -> ComCallOutcome {
        let Some(&ptr_addr) = out_reading_ptr else {
            return com_hresult(HRESULT_E_INVALIDARG);
        };
        if let Err(err) = Self::zero_ptr_slot(ptr_addr) {
            return com_error(err);
        }
        com_hresult(GAMEINPUT_E_READING_NOT_FOUND)
    }

    pub(crate) fn register_callback_token(
        &self,
        handle: u64,
        callback_ptr: Option<&u64>,
        token_ptr: Option<&u64>,
    ) -> Result<u64, ComCallOutcome> {
        let Some(&cb) = callback_ptr else {
            return Err(com_hresult(HRESULT_E_INVALIDARG));
        };
        if cb == 0 {
            return Err(com_hresult(HRESULT_E_INVALIDARG));
        }
        if let Some(&ptr_addr) = token_ptr
            && ptr_addr != 0
            && let Err(err) = validate_ptr_alignment::<u64>(ptr_addr)
        {
            return Err(com_error(err.into()));
        }
        let exists = match self.inner.lock_tables() {
            Ok(tables) => tables.instances.contains(&handle),
            Err(err) => return Err(com_error(err)),
        };
        if !exists {
            return Err(com_error(InputError::InvalidHandle));
        }
        let token = match self.inner.insert_callback() {
            Ok(token) => token,
            Err(err) => return Err(com_error(err)),
        };
        if let Some(&ptr_addr) = token_ptr
            && ptr_addr != 0
        {
            // SAFETY: Unavoidable across the COM FFI boundary because the guest callback token
            // out-pointer arrives as a raw integer address. `write_aligned` verifies non-null,
            // alignment, and non-overflowing bounds; the caller guarantees writable `u64` storage.
            if let Err(err) = unsafe { write_aligned::<u64>(ptr_addr, token) } {
                if let Ok(mut tables) = self.inner.lock_tables() {
                    tables.callbacks.retain(|&id, _| id != token);
                }
                return Err(com_error(err.into()));
            }
        }
        Ok(token)
    }

    fn register_callback(
        &self,
        handle: u64,
        callback_ptr: Option<&u64>,
        token_ptr: Option<&u64>,
    ) -> ComCallOutcome {
        match self.register_callback_token(handle, callback_ptr, token_ptr) {
            Ok(_) => com_hresult(HRESULT_S_OK),
            Err(outcome) => outcome,
        }
    }

    fn stop_callback(&self, args: &[u64]) -> ComCallOutcome {
        let mut tables = match self.inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return com_error(err),
        };
        if let Some(&token) = args.first()
            && let Some(state) = tables.callbacks.get_mut(&token)
        {
            *state = CallbackState::Stopped;
        }
        com_hresult(0)
    }

    fn invoke_game_input(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => self.query_interface(InputInterface::Root, handle, args),
            3 => com_hresult(self.inner.timestamp_us()),
            4 => self.get_current_reading(handle, args),
            5 | 6 => Self::reading_not_found(args.get(3)),
            7 => Self::reading_not_found(args.get(2)),
            8 => self.register_callback(handle, args.get(4), args.get(5)),
            9 => self.register_callback(handle, args.get(5), args.get(6)),
            10 => self.register_callback(handle, args.get(3), args.get(4)),
            11 => self.register_callback(handle, args.get(2), args.get(3)),
            12 => self.stop_callback(args),
            13 => {
                let removed = if let Some(&token) = args.first() {
                    match self.inner.lock_tables() {
                        Ok(mut tables) => tables.callbacks.remove(&token).is_some(),
                        Err(err) => return com_error(err),
                    }
                } else {
                    false
                };
                com_hresult(u64::from(removed))
            }
            16 => self.find_device_from_id(handle, args),
            21 => com_hresult(0),
            _ => com_not_impl(),
        }
    }
}

impl ApiModule for GameInputModule {
    fn dll_name(&self) -> &'static str {
        GAMEINPUT_DLL_NAME
    }

    fn invoke(&self, symbol: &SymbolKey, args: &[u64]) -> CallOutcome {
        let is_create = match symbol {
            SymbolKey::Name(name) => name == "GameInputCreate",
            SymbolKey::Ordinal(ord) => *ord == GAMEINPUT_CREATE_ORDINAL,
        };
        if !is_create {
            return CallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: HRESULT_E_NOTIMPL,
                created_object: None,
            };
        }
        let Some(&out_ptr) = args.first() else {
            return CallOutcome {
                status: ApiStatus::Ok,
                return_value: HRESULT_E_INVALIDARG,
                created_object: None,
            };
        };
        if let Err(err) = validate_ptr_alignment::<u64>(out_ptr) {
            return call_error(err.into());
        }
        let handle = match self.inner.insert_instance() {
            Ok(id) => id,
            Err(err) => return call_error(err),
        };
        CallOutcome {
            status: ApiStatus::Ok,
            return_value: HRESULT_S_OK,
            created_object: Some(CreatedComObject {
                iface_id: ComInterfaceId::GameInput.as_u32(),
                handle,
                out_arg_index: 0,
                flags: 0,
            }),
        }
    }
}

impl ComDispatcher for GameInputModule {
    fn handles_interface(&self, iface_id: u32) -> bool {
        InputInterface::from_raw(iface_id).is_some()
    }

    fn invoke_com(&self, iface_id: u32, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match InputInterface::from_raw(iface_id) {
            Some(InputInterface::Root) => self.invoke_game_input(handle, slot, args),
            Some(InputInterface::Reading) => self.invoke_reading(handle, slot, args),
            Some(InputInterface::Device) => self.invoke_device(handle, slot, args),
            None => com_not_impl(),
        }
    }

    fn invoke_com_with_context(
        &self,
        iface_id: u32,
        handle: u64,
        slot: u16,
        args: &[u64],
        ctx: ComInvokeContext,
    ) -> ComInvokeOutcome {
        if ctx.host_alloc_result.is_some() || ctx.guest_callback_result.is_some() {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        }
        if InputInterface::from_raw(iface_id) == Some(InputInterface::Root) && slot == 9 {
            return self.register_device_callback(handle, args);
        }
        ComInvokeOutcome::Completed(self.invoke_com(iface_id, handle, slot, args))
    }

    fn release_com(&self, iface_id: u32, handle: u64) {
        let Some(iface) = InputInterface::from_raw(iface_id) else {
            return;
        };
        if iface == InputInterface::Device {
            return;
        }
        match self.inner.lock_tables() {
            Ok(mut tables) => match iface {
                InputInterface::Root => {
                    tables.instances.retain(|&id| id != handle);
                }
                InputInterface::Reading => {
                    tables.readings.retain(|&id, _| id != handle);
                }
                InputInterface::Device => {}
            },
            Err(err) => report_error(&err),
        }
    }
}

pub(crate) fn report_error(err: &InputError) {
    eprintln!("uvr-hle-input: {err}");
}

fn call_error(err: InputError) -> CallOutcome {
    report_error(&err);
    let status = if err == InputError::StatePoisoned {
        ApiStatus::Fault
    } else {
        ApiStatus::Ok
    };
    CallOutcome {
        status,
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub(crate) fn com_error(err: InputError) -> ComCallOutcome {
    report_error(&err);
    let status = if err == InputError::StatePoisoned {
        ApiStatus::Fault
    } else {
        ApiStatus::Ok
    };
    ComCallOutcome {
        status,
        return_value: err.to_hresult(),
        created_object: None,
    }
}

pub(crate) const fn com_hresult(return_value: u64) -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Ok,
        return_value,
        created_object: None,
    }
}

pub(crate) const fn com_not_impl() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::NotImplemented,
        return_value: HRESULT_E_NOTIMPL,
        created_object: None,
    }
}
