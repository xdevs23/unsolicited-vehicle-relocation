// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::KeyboardInputSink;

use crate::abi::{GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GameInputGamepadState};
use crate::device::GameInputDeviceInfo;
use crate::error::InputError;
use crate::evdev::{EvdevInputBackend, InputState, gamepad_state_from_input};
use crate::evdev_ff::RumbleState;
use crate::history::ReadingHistory;
use crate::keyboard::{KeyStateSnapshot, KeyboardGamepadState, merge_input_states};
use crate::reading::ReadingSnapshot;

const HANDLE_TAG_PREFIX: u64 = 0x4749_0000_0000_0000;
const READING_HISTORY_CAPACITY: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallbackState {
    Active,
    Stopped,
}

pub(crate) struct InputTables {
    pub(crate) instances: HashSet<u64>,
    pub(crate) readings: HashMap<u64, ReadingSnapshot>,
    pub(crate) callbacks: HashMap<u64, CallbackState>,
    pub(crate) history: ReadingHistory,
    next_order: u64,
    next_gamepad_seq: u64,
    next_keyboard_seq: u64,
    last_timestamp_us: u64,
    last_gamepad: Option<GameInputGamepadState>,
    last_keyboard: Option<KeyStateSnapshot>,
}

impl InputTables {
    fn stamp_order(&mut self) -> u64 {
        let order = self.next_order;
        self.next_order = self.next_order.saturating_add(1);
        order
    }

    fn stamp_timestamp(&mut self, now_us: u64) -> u64 {
        let ts = now_us.max(self.last_timestamp_us);
        self.last_timestamp_us = ts;
        ts
    }

    pub(crate) fn record_gamepad(
        &mut self,
        device_handle: u64,
        state: GameInputGamepadState,
        now_us: u64,
    ) {
        if self.last_gamepad == Some(state) {
            return;
        }
        self.last_gamepad = Some(state);
        let seq = self.next_gamepad_seq;
        self.next_gamepad_seq = self.next_gamepad_seq.saturating_add(1);
        let mut snapshot = ReadingSnapshot::gamepad(device_handle, state);
        snapshot.order = self.stamp_order();
        snapshot.sequence = seq;
        snapshot.timestamp_us = self.stamp_timestamp(now_us);
        self.history.push(&snapshot);
    }

    pub(crate) fn record_keyboard(
        &mut self,
        device_handle: u64,
        keys: KeyStateSnapshot,
        now_us: u64,
    ) {
        if self.last_keyboard == Some(keys) {
            return;
        }
        self.last_keyboard = Some(keys);
        let seq = self.next_keyboard_seq;
        self.next_keyboard_seq = self.next_keyboard_seq.saturating_add(1);
        let mut snapshot = ReadingSnapshot::keyboard(device_handle, keys);
        snapshot.order = self.stamp_order();
        snapshot.sequence = seq;
        snapshot.timestamp_us = self.stamp_timestamp(now_us);
        self.history.push(&snapshot);
    }
}

pub(crate) struct GameInputInner {
    epoch: Instant,
    next_handle: AtomicU64,
    next_callback_token: AtomicU64,
    tables: Mutex<InputTables>,
    backend: EvdevInputBackend,
    keyboard: KeyboardGamepadState,
    pub(crate) device_handle: u64,
    pub(crate) keyboard_device_handle: u64,
    pub(crate) device_info: Pin<Box<GameInputDeviceInfo>>,
    device_info_rumble: Pin<Box<GameInputDeviceInfo>>,
    pub(crate) keyboard_device_info: Pin<Box<GameInputDeviceInfo>>,
}

fn make_handle(iface: ComInterfaceId, seq: u64) -> u64 {
    HANDLE_TAG_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
}

impl GameInputInner {
    #[must_use]
    pub(crate) fn with_backend(backend: EvdevInputBackend) -> Self {
        Self {
            epoch: Instant::now(),
            next_handle: AtomicU64::new(3),
            next_callback_token: AtomicU64::new(1),
            tables: Mutex::new(InputTables {
                instances: HashSet::new(),
                readings: HashMap::new(),
                callbacks: HashMap::new(),
                history: ReadingHistory::new(READING_HISTORY_CAPACITY),
                next_order: 1,
                next_gamepad_seq: 1,
                next_keyboard_seq: 1,
                last_timestamp_us: 1,
                last_gamepad: None,
                last_keyboard: None,
            }),
            backend,
            keyboard: KeyboardGamepadState::new(),
            device_handle: make_handle(ComInterfaceId::GameInputDevice, 1),
            keyboard_device_handle: make_handle(ComInterfaceId::GameInputDevice, 2),
            device_info: Box::pin(GameInputDeviceInfo::primary_gamepad()),
            device_info_rumble: Box::pin(GameInputDeviceInfo::primary_gamepad_with_rumble(true)),
            keyboard_device_info: Box::pin(GameInputDeviceInfo::primary_keyboard()),
        }
    }

    fn alloc_handle(&self, iface: ComInterfaceId) -> u64 {
        make_handle(iface, self.next_handle.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) const fn is_known_device_handle(&self, handle: u64) -> bool {
        handle == self.device_handle || handle == self.keyboard_device_handle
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
        let info = if self.backend.supports_rumble().unwrap_or(false) {
            &*self.device_info_rumble
        } else {
            &*self.device_info
        };
        let ptr: *const GameInputDeviceInfo = &raw const *info;
        u64::try_from(ptr.addr()).unwrap_or(0)
    }

    pub(crate) fn keyboard_device_info_addr(&self) -> u64 {
        let ptr: *const GameInputDeviceInfo = &raw const *self.keyboard_device_info;
        u64::try_from(ptr.addr()).unwrap_or(0)
    }

    pub(crate) fn set_rumble(&self, state: RumbleState) -> Result<(), InputError> {
        self.backend.set_rumble(state)
    }

    pub(crate) fn last_rumble(&self) -> Result<RumbleState, InputError> {
        self.backend.last_rumble()
    }

    pub(crate) fn poll_gamepad(&self) -> Result<Option<InputState>, InputError> {
        let evdev = self.backend.poll_state(0)?;
        let kbd = self.keyboard.snapshot();
        Ok(Some(merge_input_states(evdev, kbd)))
    }

    pub(crate) fn refresh_history(
        &self,
        tables: &mut InputTables,
        input_kind: u32,
        device_filter: Option<u64>,
    ) -> Result<(), InputError> {
        let wants_gamepad = (input_kind & GAME_INPUT_KIND_GAMEPAD) != 0
            && (device_filter.is_none() || device_filter == Some(self.device_handle));
        if wants_gamepad && let Some(polled) = self.poll_gamepad()? {
            let now_us = self.timestamp_us();
            tables.record_gamepad(self.device_handle, gamepad_state_from_input(polled), now_us);
        }
        let wants_keyboard = (input_kind & GAME_INPUT_KIND_KEYBOARD) != 0
            && (device_filter.is_none() || device_filter == Some(self.keyboard_device_handle));
        if wants_keyboard {
            let keys = self.keyboard.active_keys();
            if keys.len() > 0 || tables.last_keyboard.is_some() {
                let now_us = self.timestamp_us();
                tables.record_keyboard(self.keyboard_device_handle, keys, now_us);
            }
        }
        Ok(())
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

    pub(crate) fn insert_reading(&self, snapshot: &ReadingSnapshot) -> Result<u64, InputError> {
        let mut tables = self.lock_tables()?;
        let max_attempts = tables.readings.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle(ComInterfaceId::GameInputReading);
            if let Entry::Vacant(vacant) = tables.readings.entry(handle) {
                return Ok(*vacant.insert_entry(*snapshot).key());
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

    fn record_keyboard_transition(&self, tables: &mut InputTables) {
        let now_us = self.timestamp_us();
        if let Ok(Some(polled)) = self.poll_gamepad() {
            tables.record_gamepad(self.device_handle, gamepad_state_from_input(polled), now_us);
        }
        let keys = self.keyboard.active_keys();
        tables.record_keyboard(self.keyboard_device_handle, keys, now_us);
    }
}

impl KeyboardInputSink for GameInputInner {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        if let Ok(mut tables) = self.lock_tables()
            && self.keyboard.on_key(evdev_code, pressed)
        {
            self.record_keyboard_transition(&mut tables);
        }
    }

    fn on_focus_lost(&self) {
        if let Ok(mut tables) = self.lock_tables()
            && self.keyboard.on_focus_lost()
        {
            self.record_keyboard_transition(&mut tables);
        }
    }
}
