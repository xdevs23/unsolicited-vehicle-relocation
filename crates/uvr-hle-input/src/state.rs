// SPDX-License-Identifier: MIT

use std::path::PathBuf;
use std::pin::Pin;
use std::time::Instant;

use uvr_actor::{ActorHandle, ConsistentCell, Intake, ReplySender, spawn};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::KeyboardInputSink;

use crate::actor::{
    GameInputActor, GameInputCommand, GameInputDeviceCommand, GameInputTableCommand,
};
use crate::device::GameInputDeviceInfo;
use crate::error::InputError;
use crate::evdev::{EvdevInputBackend, InputState};
use crate::evdev_ff::RumbleState;
use crate::reading::ReadingSnapshot;

const HANDLE_TAG_PREFIX: u64 = 0x4749_0000_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallbackState {
    Active,
    Stopped,
}

pub(crate) fn make_handle(iface: ComInterfaceId, seq: u64) -> u64 {
    HANDLE_TAG_PREFIX | (u64::from(iface.as_u32()) << 40) | (seq & 0x00FF_FFFF_FFFF)
}

pub(crate) fn elapsed_timestamp_us(epoch: Instant) -> u64 {
    u64::try_from(epoch.elapsed().as_micros())
        .unwrap_or(u64::MAX)
        .saturating_add(1)
}

fn spawn_gameinput_actor(
    epoch: Instant,
    backend: EvdevInputBackend,
    device_handle: u64,
    keyboard_device_handle: u64,
) -> Option<ActorHandle<GameInputCommand>> {
    match spawn(
        "uvr-gameinput",
        Intake::unbounded(),
        GameInputActor::new(epoch, backend, device_handle, keyboard_device_handle),
    ) {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("uvr-hle-input: failed to spawn gameinput actor: {err}");
            None
        }
    }
}

pub(crate) struct GameInputInner {
    epoch: Instant,
    dev_input_dir: PathBuf,
    sysfs_input_dir: PathBuf,
    actor: ConsistentCell<Option<ActorHandle<GameInputCommand>>>,
    pub(crate) device_handle: u64,
    pub(crate) keyboard_device_handle: u64,
    pub(crate) device_info: Pin<Box<GameInputDeviceInfo>>,
    device_info_rumble: Pin<Box<GameInputDeviceInfo>>,
    pub(crate) keyboard_device_info: Pin<Box<GameInputDeviceInfo>>,
}

impl GameInputInner {
    #[must_use]
    pub(crate) fn with_backend(backend: EvdevInputBackend) -> Self {
        let epoch = Instant::now();
        let (dev_input_dir, sysfs_input_dir) = backend.paths();
        let device_handle = make_handle(ComInterfaceId::GameInputDevice, 1);
        let keyboard_device_handle = make_handle(ComInterfaceId::GameInputDevice, 2);
        let actor = spawn_gameinput_actor(epoch, backend, device_handle, keyboard_device_handle);
        Self {
            epoch,
            dev_input_dir,
            sysfs_input_dir,
            actor: ConsistentCell::new(actor),
            device_handle,
            keyboard_device_handle,
            device_info: Box::pin(GameInputDeviceInfo::primary_gamepad()),
            device_info_rumble: Box::pin(GameInputDeviceInfo::primary_gamepad_with_rumble(true)),
            keyboard_device_info: Box::pin(GameInputDeviceInfo::primary_keyboard()),
        }
    }

    fn ensure_actor(&self) -> Result<ActorHandle<GameInputCommand>, InputError> {
        if let Some(handle) = self.actor.read().as_ref() {
            return Ok(handle.clone());
        }
        self.actor.modify(|current| {
            if let Some(handle) = current {
                return (Some(handle.clone()), Ok(handle.clone()));
            }
            let backend = EvdevInputBackend::with_paths(
                self.dev_input_dir.clone(),
                self.sysfs_input_dir.clone(),
            );
            match spawn_gameinput_actor(
                self.epoch,
                backend,
                self.device_handle,
                self.keyboard_device_handle,
            ) {
                Some(handle) => (Some(handle.clone()), Ok(handle)),
                None => (None, Err(InputError::ActorUnavailable)),
            }
        })
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, InputError>
    where
        F: FnOnce(ReplySender<R>) -> GameInputCommand,
        R: Send + 'static,
    {
        let actor = self.ensure_actor()?;
        actor
            .ask(build)
            .map_err(|source| InputError::ActorAskFailed { source })
    }

    pub(crate) fn tell(&self, command: GameInputCommand) {
        match self.ensure_actor() {
            Ok(actor) => {
                if let Err(err) = actor.tell(command) {
                    eprintln!("uvr-hle-input: gameinput actor tell failed: {err}");
                }
            }
            Err(err) => {
                eprintln!("uvr-hle-input: gameinput actor unavailable for tell: {err}");
            }
        }
    }

    pub(crate) const fn is_known_device_handle(&self, handle: u64) -> bool {
        handle == self.device_handle || handle == self.keyboard_device_handle
    }

    pub(crate) fn timestamp_us(&self) -> u64 {
        elapsed_timestamp_us(self.epoch)
    }

    pub(crate) fn device_info_addr(&self) -> Result<u64, InputError> {
        let supports_rumble = self.ask(|reply| {
            GameInputCommand::Device(GameInputDeviceCommand::SupportsRumble { reply })
        })?;
        let info = if supports_rumble {
            &*self.device_info_rumble
        } else {
            &*self.device_info
        };
        let ptr: *const GameInputDeviceInfo = &raw const *info;
        u64::try_from(ptr.addr()).map_err(|_| InputError::Overflow)
    }

    pub(crate) fn keyboard_device_info_addr(&self) -> u64 {
        let ptr: *const GameInputDeviceInfo = &raw const *self.keyboard_device_info;
        u64::try_from(ptr.addr()).unwrap_or(0)
    }

    pub(crate) fn set_rumble(&self, state: RumbleState) -> Result<(), InputError> {
        self.ask(|reply| {
            GameInputCommand::Device(GameInputDeviceCommand::SetRumble { state, reply })
        })
    }

    pub(crate) fn last_rumble(&self) -> Result<RumbleState, InputError> {
        self.ask(|reply| GameInputCommand::Device(GameInputDeviceCommand::LastRumble { reply }))
    }

    pub(crate) fn poll_gamepad(&self) -> Result<Option<InputState>, InputError> {
        self.ask(|reply| GameInputCommand::Device(GameInputDeviceCommand::PollGamepad { reply }))
            .map(Some)
    }

    pub(crate) fn is_gamepad_connected(&self) -> Result<bool, InputError> {
        self.poll_gamepad().map(|state| state.is_some())
    }

    pub(crate) fn has_instance(&self, handle: u64) -> Result<bool, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::HasInstance { handle, reply })
        })
    }

    pub(crate) fn has_reading(&self, handle: u64) -> Result<bool, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::HasReading { handle, reply })
        })
    }

    pub(crate) fn get_reading(&self, handle: u64) -> Result<Option<ReadingSnapshot>, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::GetReading { handle, reply })
        })
    }

    pub(crate) fn insert_instance(&self) -> Result<u64, InputError> {
        self.ask(|reply| GameInputCommand::Table(GameInputTableCommand::InsertInstance { reply }))?
    }

    pub(crate) fn insert_reading(&self, snapshot: &ReadingSnapshot) -> Result<u64, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::InsertReading {
                snapshot: *snapshot,
                reply,
            })
        })?
    }

    pub(crate) fn insert_callback(&self, instance_handle: u64) -> Result<u64, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::InsertCallback {
                instance_handle,
                reply,
            })
        })?
    }

    pub(crate) fn stop_callback(&self, token: u64) -> Result<Option<CallbackState>, InputError> {
        self.ask(|reply| {
            GameInputCommand::Table(GameInputTableCommand::StopCallback { token, reply })
        })
    }
}

impl Drop for GameInputInner {
    fn drop(&mut self) {
        if let Some(actor) = self.actor.read().as_ref()
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-hle-input: gameinput actor stop failed: {err}");
        }
    }
}

impl KeyboardInputSink for GameInputInner {
    fn on_key(&self, evdev_code: u32, pressed: bool) {
        self.tell(GameInputCommand::Device(GameInputDeviceCommand::OnKey {
            evdev_code,
            pressed,
        }));
    }

    fn on_focus_lost(&self) {
        self.tell(GameInputCommand::Device(
            GameInputDeviceCommand::OnFocusLost,
        ));
    }
}
