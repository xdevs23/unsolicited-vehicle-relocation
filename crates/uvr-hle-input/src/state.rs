// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::KeyboardInputSink;

use crate::device::GameInputDeviceInfo;
use crate::error::InputError;
use crate::evdev::{EvdevInputBackend, InputState};
use crate::keyboard::{KeyboardGamepadState, merge_input_states};
use crate::reading::ReadingSnapshot;

const HANDLE_TAG_PREFIX: u64 = 0x4749_0000_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallbackState {
    Active,
    Stopped,
}

pub(crate) struct InputTables {
    pub(crate) instances: HashSet<u64>,
    pub(crate) readings: HashMap<u64, ReadingSnapshot>,
    pub(crate) callbacks: HashMap<u64, CallbackState>,
}

pub(crate) struct GameInputInner {
    epoch: Instant,
    next_handle: AtomicU64,
    next_sequence: AtomicU64,
    next_callback_token: AtomicU64,
    tables: Mutex<InputTables>,
    backend: EvdevInputBackend,
    keyboard: KeyboardGamepadState,
    pub(crate) device_handle: u64,
    pub(crate) device_info: Pin<Box<GameInputDeviceInfo>>,
}

fn make_handle(iface: ComInterfaceId, seq: u64) -> u64 {
    HANDLE_TAG_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
}

impl GameInputInner {
    #[must_use]
    pub(crate) fn with_backend(backend: EvdevInputBackend) -> Self {
        Self {
            epoch: Instant::now(),
            next_handle: AtomicU64::new(2),
            next_sequence: AtomicU64::new(1),
            next_callback_token: AtomicU64::new(1),
            tables: Mutex::new(InputTables {
                instances: HashSet::new(),
                readings: HashMap::new(),
                callbacks: HashMap::new(),
            }),
            backend,
            keyboard: KeyboardGamepadState::new(),
            device_handle: make_handle(ComInterfaceId::GameInputDevice, 1),
            device_info: Box::pin(GameInputDeviceInfo::primary_gamepad()),
        }
    }

    fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        make_handle(iface, self.next_handle.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) fn next_sequence(&self) -> u64 {
        self.next_sequence.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn timestamp_us(&self) -> u64 {
        let elapsed = self.epoch.elapsed();
        elapsed
            .as_secs()
            .saturating_mul(1_000_000)
            .saturating_add(u64::from(elapsed.subsec_micros()))
            .saturating_add(1)
    }

    pub(crate) fn device_info_addr(&self) -> u64 {
        let ptr: *const GameInputDeviceInfo = &raw const *self.device_info;
        u64::try_from(ptr.addr()).unwrap_or(0)
    }

    pub(crate) fn poll_gamepad(&self) -> Result<Option<InputState>, InputError> {
        let evdev = self.backend.poll_state(0)?;
        let kbd = self.keyboard.snapshot();
        Ok(Some(merge_input_states(evdev, kbd)))
    }

    pub(crate) fn is_gamepad_connected(&self) -> Result<bool, InputError> {
        if self.tables.is_poisoned() {
            return Err(InputError::StatePoisoned);
        }
        self.poll_gamepad().map(|state| state.is_some())
    }

    pub(crate) fn lock_tables(&self) -> Result<MutexGuard<'_, InputTables>, InputError> {
        self.tables.lock().map_err(|_| InputError::StatePoisoned)
    }

    pub(crate) fn insert_instance(&self) -> Result<u64, InputError> {
        let mut tables = self.lock_tables()?;
        let max_attempts = tables.instances.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle(ComInterfaceId::GameInput);
            if tables.instances.insert(handle) {
                return Ok(handle);
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }

    pub(crate) fn insert_reading(&self, snapshot: ReadingSnapshot) -> Result<u64, InputError> {
        let mut tables = self.lock_tables()?;
        let max_attempts = tables.readings.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle(ComInterfaceId::GameInputReading);
            if let Entry::Vacant(vacant) = tables.readings.entry(handle) {
                return Ok(*vacant.insert_entry(snapshot).key());
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }

    pub(crate) fn insert_callback(&self) -> Result<u64, InputError> {
        let mut tables = self.lock_tables()?;
        let max_attempts = tables.callbacks.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let token = self.next_callback_token.fetch_add(1, Ordering::Relaxed);
            if token == 0 {
                attempts += 1;
                continue;
            }
            if let Entry::Vacant(vacant) = tables.callbacks.entry(token) {
                return Ok(*vacant.insert_entry(CallbackState::Active).key());
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }
}

impl KeyboardInputSink for GameInputInner {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        self.keyboard.on_key(evdev_code, pressed);
    }

    fn on_focus_lost(&self) {
        self.keyboard.on_focus_lost();
    }
}
