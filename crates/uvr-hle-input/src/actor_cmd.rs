// SPDX-License-Identifier: MIT

use uvr_actor::ReplySender;

use crate::error::InputError;
use crate::evdev::InputState;
use crate::evdev_ff::RumbleState;
use crate::reading::ReadingSnapshot;
use crate::reading_query::ReadingStep;
use crate::state::CallbackState;

pub(crate) enum GameInputTableCommand {
    InsertInstance {
        reply: ReplySender<Result<u64, InputError>>,
    },
    HasInstance {
        handle: u64,
        reply: ReplySender<bool>,
    },
    HasReading {
        handle: u64,
        reply: ReplySender<bool>,
    },
    GetReading {
        handle: u64,
        reply: ReplySender<Option<ReadingSnapshot>>,
    },
    InsertReading {
        snapshot: ReadingSnapshot,
        reply: ReplySender<Result<u64, InputError>>,
    },
    InsertCallback {
        instance_handle: u64,
        reply: ReplySender<Result<u64, InputError>>,
    },
    RollbackCallback {
        token: u64,
    },
    StopCallback {
        token: u64,
        reply: ReplySender<Option<CallbackState>>,
    },
    UnregisterCallback {
        token: u64,
        reply: ReplySender<bool>,
    },
    ReleaseInstance {
        handle: u64,
        reply: ReplySender<()>,
    },
    ReleaseReading {
        handle: u64,
        reply: ReplySender<()>,
    },
}

pub(crate) enum GameInputQueryCommand {
    Current {
        instance_handle: u64,
        input_kind: u32,
        device_filter: Option<u64>,
        reply: ReplySender<Result<Option<ReadingSnapshot>, InputError>>,
    },
    Relative {
        instance_handle: u64,
        reference_handle: u64,
        input_kind: u32,
        device_filter: Option<u64>,
        step: ReadingStep,
        reply: ReplySender<Result<Option<ReadingSnapshot>, InputError>>,
    },
    Temporal {
        instance_handle: u64,
        timestamp_us: u64,
        device_handle: u64,
        reply: ReplySender<Result<Option<ReadingSnapshot>, InputError>>,
    },
}

pub(crate) enum GameInputDeviceCommand {
    SupportsRumble {
        reply: ReplySender<bool>,
    },
    SetRumble {
        state: RumbleState,
        reply: ReplySender<()>,
    },
    LastRumble {
        reply: ReplySender<RumbleState>,
    },
    PollGamepad {
        reply: ReplySender<InputState>,
    },
    OnKey {
        evdev_code: u32,
        pressed: bool,
    },
    OnFocusLost,
}

pub(crate) enum GameInputCommand {
    Table(GameInputTableCommand),
    Query(GameInputQueryCommand),
    Device(GameInputDeviceCommand),
}
