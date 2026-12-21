// SPDX-License-Identifier: MIT

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use uvr_actor::{Actor, Flow};
use uvr_bridge_abi::ComInterfaceId;

use crate::abi::{GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GameInputGamepadState};
pub(crate) use crate::actor_cmd::{
    GameInputCommand, GameInputDeviceCommand, GameInputQueryCommand, GameInputTableCommand,
};
use crate::error::InputError;
use crate::evdev::{EvdevInputBackend, InputState, gamepad_state_from_input};
use crate::evdev_ff::RumbleState;
use crate::history::ReadingHistory;
use crate::keyboard::{KeyStateSnapshot, KeyboardGamepadState, merge_input_states};
use crate::reading::ReadingSnapshot;
use crate::reading_query::ReadingStep;
use crate::state::{CallbackState, elapsed_timestamp_us, make_handle};

const READING_HISTORY_CAPACITY: usize = 256;

struct InputTables {
    instances: HashSet<u64>,
    readings: HashMap<u64, ReadingSnapshot>,
    callbacks: HashMap<u64, CallbackState>,
    history: ReadingHistory,
    next_order: u64,
    next_gamepad_seq: u64,
    next_keyboard_seq: u64,
    last_timestamp_us: u64,
    last_gamepad: Option<GameInputGamepadState>,
    last_keyboard: Option<KeyStateSnapshot>,
}

impl InputTables {
    fn new() -> Self {
        Self {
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
        }
    }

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

    fn record_gamepad(&mut self, device_handle: u64, state: GameInputGamepadState, now_us: u64) {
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

    fn record_keyboard(&mut self, device_handle: u64, keys: KeyStateSnapshot, now_us: u64) {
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

pub(crate) struct GameInputActor {
    epoch: Instant,
    next_handle: u64,
    next_callback_token: u64,
    tables: InputTables,
    backend: EvdevInputBackend,
    keyboard: KeyboardGamepadState,
    device_handle: u64,
    keyboard_device_handle: u64,
}

impl GameInputActor {
    pub(crate) fn new(
        epoch: Instant,
        backend: EvdevInputBackend,
        device_handle: u64,
        keyboard_device_handle: u64,
    ) -> Self {
        Self {
            epoch,
            next_handle: 3,
            next_callback_token: 1,
            tables: InputTables::new(),
            backend,
            keyboard: KeyboardGamepadState::new(),
            device_handle,
            keyboard_device_handle,
        }
    }

    fn alloc_handle(&mut self, iface: ComInterfaceId) -> u64 {
        let seq = self.next_handle;
        self.next_handle = seq.wrapping_add(1);
        make_handle(iface, seq)
    }

    fn timestamp_us(&self) -> u64 {
        elapsed_timestamp_us(self.epoch)
    }

    fn poll_gamepad(&mut self) -> InputState {
        let evdev = self.backend.poll_state(0);
        let kbd = self.keyboard.snapshot();
        merge_input_states(evdev, kbd)
    }

    fn poll_gamepad_without_discovery(&mut self) -> InputState {
        let evdev = self.backend.poll_open_state(0);
        let kbd = self.keyboard.snapshot();
        merge_input_states(evdev, kbd)
    }

    fn refresh_history(&mut self, input_kind: u32, device_filter: Option<u64>) {
        let wants_gamepad = (input_kind & GAME_INPUT_KIND_GAMEPAD) != 0
            && (device_filter.is_none() || device_filter == Some(self.device_handle));
        if wants_gamepad {
            let polled = self.poll_gamepad();
            let now_us = self.timestamp_us();
            self.tables.record_gamepad(
                self.device_handle,
                gamepad_state_from_input(polled),
                now_us,
            );
        }
        let wants_keyboard = (input_kind & GAME_INPUT_KIND_KEYBOARD) != 0
            && (device_filter.is_none() || device_filter == Some(self.keyboard_device_handle));
        if wants_keyboard {
            let keys = self.keyboard.active_keys();
            if keys.len() > 0 || self.tables.last_keyboard.is_some() {
                let now_us = self.timestamp_us();
                self.tables
                    .record_keyboard(self.keyboard_device_handle, keys, now_us);
            }
        }
    }

    fn insert_instance(&mut self) -> Result<u64, InputError> {
        let max_attempts = self.tables.instances.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle(ComInterfaceId::GameInput);
            if self.tables.instances.insert(handle) {
                return Ok(handle);
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }

    fn insert_reading(&mut self, snapshot: &ReadingSnapshot) -> Result<u64, InputError> {
        let max_attempts = self.tables.readings.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let handle = self.alloc_handle(ComInterfaceId::GameInputReading);
            if let Entry::Vacant(vacant) = self.tables.readings.entry(handle) {
                return Ok(*vacant.insert_entry(*snapshot).key());
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }

    fn insert_callback(&mut self, instance_handle: u64) -> Result<u64, InputError> {
        if !self.tables.instances.contains(&instance_handle) {
            return Err(InputError::InvalidHandle);
        }
        let max_attempts = self.tables.callbacks.len().saturating_add(1);
        let mut attempts = 0usize;
        while attempts < max_attempts {
            let token = self.next_callback_token;
            self.next_callback_token = token.wrapping_add(1);
            if token == 0 {
                attempts += 1;
                continue;
            }
            if let Entry::Vacant(vacant) = self.tables.callbacks.entry(token) {
                return Ok(*vacant.insert_entry(CallbackState::Active).key());
            }
            attempts += 1;
        }
        Err(InputError::Overflow)
    }

    fn record_keyboard_transition(&mut self) {
        let now_us = self.timestamp_us();
        let polled = self.poll_gamepad_without_discovery();
        self.tables
            .record_gamepad(self.device_handle, gamepad_state_from_input(polled), now_us);
        let keys = self.keyboard.active_keys();
        self.tables
            .record_keyboard(self.keyboard_device_handle, keys, now_us);
    }

    fn clear_active_rumble(&mut self) {
        if self.backend.last_rumble() != RumbleState::ZERO {
            self.backend.set_rumble(RumbleState::ZERO);
        }
    }

    fn query_current_reading(
        &mut self,
        instance_handle: u64,
        input_kind: u32,
        device_filter: Option<u64>,
    ) -> Result<Option<ReadingSnapshot>, InputError> {
        if !self.tables.instances.contains(&instance_handle) {
            return Err(InputError::InvalidHandle);
        }
        let supported = GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_KEYBOARD;
        if (input_kind & supported) == 0 {
            return Ok(None);
        }
        self.refresh_history(input_kind, device_filter);
        Ok(self.tables.history.latest(input_kind, device_filter))
    }

    fn query_relative_reading(
        &mut self,
        instance_handle: u64,
        reference_handle: u64,
        input_kind: u32,
        device_filter: Option<u64>,
        step: ReadingStep,
    ) -> Result<Option<ReadingSnapshot>, InputError> {
        if !self.tables.instances.contains(&instance_handle) {
            return Err(InputError::InvalidHandle);
        }
        let reference = *self
            .tables
            .readings
            .get(&reference_handle)
            .ok_or(InputError::InvalidHandle)?;
        if step == ReadingStep::Next {
            self.refresh_history(input_kind, device_filter);
        }
        let found = match step {
            ReadingStep::Next => {
                self.tables
                    .history
                    .next_after(&reference, input_kind, device_filter)
            }
            ReadingStep::Previous => {
                self.tables
                    .history
                    .previous_before(&reference, input_kind, device_filter)
            }
        };
        Ok(found)
    }

    fn query_temporal_reading(
        &mut self,
        instance_handle: u64,
        timestamp_us: u64,
        device_handle: u64,
    ) -> Result<Option<ReadingSnapshot>, InputError> {
        if !self.tables.instances.contains(&instance_handle) {
            return Err(InputError::InvalidHandle);
        }
        let supported = GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_KEYBOARD;
        self.refresh_history(supported, Some(device_handle));
        Ok(self
            .tables
            .history
            .at_timestamp(timestamp_us, device_handle))
    }

    fn handle_table_command(&mut self, command: GameInputTableCommand) {
        match command {
            GameInputTableCommand::InsertInstance { reply } => reply.send(self.insert_instance()),
            GameInputTableCommand::HasInstance { handle, reply } => {
                reply.send(self.tables.instances.contains(&handle));
            }
            GameInputTableCommand::HasReading { handle, reply } => {
                reply.send(self.tables.readings.contains_key(&handle));
            }
            GameInputTableCommand::GetReading { handle, reply } => {
                reply.send(self.tables.readings.get(&handle).copied());
            }
            GameInputTableCommand::InsertReading { snapshot, reply } => {
                reply.send(self.insert_reading(&snapshot));
            }
            GameInputTableCommand::InsertCallback {
                instance_handle,
                reply,
            } => reply.send(self.insert_callback(instance_handle)),
            GameInputTableCommand::RollbackCallback { token } => {
                self.tables.callbacks.retain(|&id, _| id != token);
            }
            GameInputTableCommand::StopCallback { token, reply } => {
                let state = self.tables.callbacks.get_mut(&token).map(|entry| {
                    *entry = CallbackState::Stopped;
                    *entry
                });
                reply.send(state);
            }
            GameInputTableCommand::UnregisterCallback { token, reply } => {
                reply.send(self.tables.callbacks.remove(&token).is_some());
            }
            GameInputTableCommand::ReleaseInstance { handle, reply } => {
                self.tables.instances.retain(|&id| id != handle);
                if self.tables.instances.is_empty() {
                    self.clear_active_rumble();
                }
                reply.send(());
            }
            GameInputTableCommand::ReleaseReading { handle, reply } => {
                self.tables.readings.retain(|&id, _| id != handle);
                reply.send(());
            }
        }
    }

    fn handle_query_command(&mut self, command: GameInputQueryCommand) {
        match command {
            GameInputQueryCommand::Current {
                instance_handle,
                input_kind,
                device_filter,
                reply,
            } => reply.send(self.query_current_reading(instance_handle, input_kind, device_filter)),
            GameInputQueryCommand::Relative {
                instance_handle,
                reference_handle,
                input_kind,
                device_filter,
                step,
                reply,
            } => reply.send(self.query_relative_reading(
                instance_handle,
                reference_handle,
                input_kind,
                device_filter,
                step,
            )),
            GameInputQueryCommand::Temporal {
                instance_handle,
                timestamp_us,
                device_handle,
                reply,
            } => reply.send(self.query_temporal_reading(
                instance_handle,
                timestamp_us,
                device_handle,
            )),
        }
    }

    fn handle_device_command(&mut self, command: GameInputDeviceCommand) {
        match command {
            GameInputDeviceCommand::SupportsRumble { reply } => {
                reply.send(self.backend.supports_rumble());
            }
            GameInputDeviceCommand::SetRumble { state, reply } => {
                self.backend.set_rumble(state);
                reply.send(());
            }
            GameInputDeviceCommand::LastRumble { reply } => {
                reply.send(self.backend.last_rumble());
            }
            GameInputDeviceCommand::PollGamepad { reply } => {
                reply.send(self.poll_gamepad());
            }
            GameInputDeviceCommand::OnKey {
                evdev_code,
                pressed,
            } => {
                if self.keyboard.on_key(evdev_code, pressed) {
                    self.record_keyboard_transition();
                }
            }
            GameInputDeviceCommand::OnFocusLost => {
                if self.keyboard.on_focus_lost() {
                    self.record_keyboard_transition();
                }
            }
        }
    }
}

impl Actor for GameInputActor {
    type Message = GameInputCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            GameInputCommand::Table(cmd) => self.handle_table_command(cmd),
            GameInputCommand::Query(cmd) => self.handle_query_command(cmd),
            GameInputCommand::Device(cmd) => self.handle_device_command(cmd),
        }
        Flow::Continue
    }
}
