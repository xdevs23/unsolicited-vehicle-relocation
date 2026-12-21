// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    CreatedComObject, KeyboardInputSink, SymbolKey,
};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_DOWN,
    GAME_INPUT_GAMEPAD_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_RIGHT, GAME_INPUT_GAMEPAD_DPAD_UP,
    GAME_INPUT_GAMEPAD_LEFT_SHOULDER, GAME_INPUT_GAMEPAD_MENU, GAME_INPUT_GAMEPAD_RIGHT_SHOULDER,
    GAME_INPUT_GAMEPAD_VIEW, GAME_INPUT_GAMEPAD_X, GAME_INPUT_GAMEPAD_Y, GAME_INPUT_KIND_GAMEPAD,
    GameInputGamepadState,
};
use crate::com::GameInputModule;
use crate::device::{GAME_INPUT_DEVICE_CONNECTED, PRIMARY_GAMEPAD_DEVICE_ID};
use crate::error::HRESULT_S_OK;
use crate::evdev::{EvdevInputBackend, InputState};
use crate::keyboard::{KeyboardGamepadState, merge_input_states};

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn create_gameinput(module: &GameInputModule) -> u64 {
    let mut out_gi: u64 = 0;
    let res = module.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out_gi)]);
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(created) = res.created_object else {
        panic!("expected CreatedComObject for GameInput");
    };
    created.handle
}

static KBD_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = KBD_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "uvr-hle-input-kbd-{label}-{}-{seq}",
            std::process::id()
        ));
        if let Err(err) = fs::create_dir_all(&path) {
            panic!("failed to create {}: {err}", path.display());
        }
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(err) = fs::remove_dir_all(&self.path)
        {
            eprintln!("failed to remove {}: {err}", self.path.display());
        }
    }
}

fn write_gamepad_caps(sysfs_dir: &Path, event_name: &str) {
    let caps_dir = sysfs_dir
        .join(event_name)
        .join("device")
        .join("capabilities");
    if let Err(err) = fs::create_dir_all(&caps_dir) {
        panic!("failed to create {}: {err}", caps_dir.display());
    }
    if let Err(err) = fs::write(caps_dir.join("key"), "1000000000000 0 0 0 0\n") {
        panic!("failed to write key caps: {err}");
    }
    if let Err(err) = fs::write(caps_dir.join("abs"), "3\n") {
        panic!("failed to write abs caps: {err}");
    }
}

#[test]
fn keyboard_maps_all_gamepad_controls_handles_dual_keys_and_clears_on_focus_lost() {
    let kbd = KeyboardGamepadState::new();
    assert_eq!(kbd.snapshot(), InputState::default());

    for (code, expected_bit) in [
        (28, GAME_INPUT_GAMEPAD_A),
        (57, GAME_INPUT_GAMEPAD_A),
        (1, GAME_INPUT_GAMEPAD_B),
        (14, GAME_INPUT_GAMEPAD_B),
        (45, GAME_INPUT_GAMEPAD_X),
        (19, GAME_INPUT_GAMEPAD_X),
        (21, GAME_INPUT_GAMEPAD_Y),
        (33, GAME_INPUT_GAMEPAD_Y),
        (103, GAME_INPUT_GAMEPAD_DPAD_UP),
        (108, GAME_INPUT_GAMEPAD_DPAD_DOWN),
        (105, GAME_INPUT_GAMEPAD_DPAD_LEFT),
        (106, GAME_INPUT_GAMEPAD_DPAD_RIGHT),
        (16, GAME_INPUT_GAMEPAD_LEFT_SHOULDER),
        (18, GAME_INPUT_GAMEPAD_RIGHT_SHOULDER),
        (15, GAME_INPUT_GAMEPAD_VIEW),
        (50, GAME_INPUT_GAMEPAD_MENU),
        (25, GAME_INPUT_GAMEPAD_MENU),
    ] {
        assert!(kbd.on_key(code, true));
        assert_eq!(kbd.snapshot().buttons, expected_bit, "key {code}");
        assert!(kbd.on_key(code, false));
        assert_eq!(kbd.snapshot().buttons, 0, "release key {code}");
    }

    assert!(kbd.on_key(28, true));
    assert!(kbd.on_key(57, true));
    assert!(kbd.on_key(28, false));
    assert_eq!(kbd.snapshot().buttons, GAME_INPUT_GAMEPAD_A);
    assert!(kbd.on_key(57, false));
    assert_eq!(kbd.snapshot().buttons, 0);

    assert!(kbd.on_key(17, true));
    assert!(kbd.on_key(32, true));
    assert!(kbd.on_key(23, true));
    assert!(kbd.on_key(36, true));
    assert!(kbd.on_key(42, true));
    assert!(kbd.on_key(29, true));
    let snap = kbd.snapshot();
    assert_eq!(snap.left_stick_y, i16::MAX);
    assert_eq!(snap.left_stick_x, i16::MAX);
    assert_eq!(snap.right_stick_y, i16::MAX);
    assert_eq!(snap.right_stick_x, -i16::MAX);
    assert_eq!(snap.left_trigger, u16::MAX);
    assert_eq!(snap.right_trigger, u16::MAX);

    assert!(kbd.on_key(31, true));
    assert!(kbd.on_key(30, true));
    assert!(kbd.on_key(37, true));
    assert!(kbd.on_key(38, true));
    let canceled = kbd.snapshot();
    assert_eq!(canceled.left_stick_y, 0);
    assert_eq!(canceled.left_stick_x, 0);
    assert_eq!(canceled.right_stick_y, 0);
    assert_eq!(canceled.right_stick_x, 0);

    assert!(!kbd.on_key(999, true));
    assert!(kbd.on_focus_lost());
    assert_eq!(kbd.snapshot(), InputState::default());
}

#[test]
fn merge_input_states_combines_evdev_and_keyboard_with_deadzone() {
    let kbd = InputState {
        buttons: GAME_INPUT_GAMEPAD_B | GAME_INPUT_GAMEPAD_MENU,
        left_trigger: u16::MAX,
        right_trigger: 100,
        left_stick_x: -i16::MAX,
        left_stick_y: i16::MAX,
        right_stick_x: i16::MAX,
        right_stick_y: -i16::MAX,
    };
    assert_eq!(merge_input_states(None, kbd), kbd);

    let phys = InputState {
        buttons: GAME_INPUT_GAMEPAD_A,
        left_trigger: 500,
        right_trigger: 40_000,
        left_stick_x: 2048,
        left_stick_y: 2049,
        right_stick_x: -2048,
        right_stick_y: i16::MIN,
    };
    let merged = merge_input_states(Some(phys), kbd);
    assert_eq!(
        merged.buttons,
        GAME_INPUT_GAMEPAD_A | GAME_INPUT_GAMEPAD_B | GAME_INPUT_GAMEPAD_MENU
    );
    assert_eq!(merged.left_trigger, u16::MAX);
    assert_eq!(merged.right_trigger, 40_000);
    assert_eq!(merged.left_stick_x, -i16::MAX);
    assert_eq!(merged.left_stick_y, 2049);
    assert_eq!(merged.right_stick_x, i16::MAX);
    assert_eq!(merged.right_stick_y, i16::MIN);
}

#[test]
fn evdev_skips_unopenable_candidate_and_merges_working_gamepad_with_keyboard() {
    let dir = TempDirGuard::new("multi");
    let dev_dir = dir.path.join("dev");
    let sysfs_dir = dir.path.join("sysfs");
    if let Err(err) = fs::create_dir_all(&dev_dir) {
        panic!("failed to create {}: {err}", dev_dir.display());
    }
    if let Err(err) = fs::create_dir_all(&sysfs_dir) {
        panic!("failed to create {}: {err}", sysfs_dir.display());
    }

    write_gamepad_caps(&sysfs_dir, "event0");
    if let Err(err) = symlink(dir.path.join("missing-node"), dev_dir.join("event0")) {
        panic!("failed to create dangling symlink: {err}");
    }

    write_gamepad_caps(&sysfs_dir, "event1");
    let fifo_path = dev_dir.join("event1");
    let status = match Command::new("mkfifo").arg(&fifo_path).status() {
        Ok(st) => st,
        Err(err) => panic!("failed to run mkfifo: {err}"),
    };
    assert!(status.success());
    let mut writer = match OpenOptions::new().read(true).write(true).open(&fifo_path) {
        Ok(file) => file,
        Err(err) => panic!("failed to open fifo: {err}"),
    };

    let backend = EvdevInputBackend::with_paths(dev_dir, sysfs_dir);
    let module = GameInputModule::with_backend(backend);

    let mut raw = [0u8; 24];
    raw[16..18].copy_from_slice(&0x01u16.to_ne_bytes());
    raw[18..20].copy_from_slice(&0x130u16.to_ne_bytes());
    raw[20..24].copy_from_slice(&1i32.to_ne_bytes());
    if let Err(err) = writer.write_all(&raw) {
        panic!("failed writing evdev event: {err}");
    }

    module.inner.on_key(1, true);
    module.inner.on_key(32, true);

    let polled = match module.inner.poll_gamepad() {
        Ok(Some(state)) => state,
        other => panic!("expected merged gamepad state, got {other:?}"),
    };
    assert_eq!(polled.buttons, GAME_INPUT_GAMEPAD_A | GAME_INPUT_GAMEPAD_B);
    assert_eq!(polled.left_stick_x, i16::MAX);
}

fn poll_current_gamepad_state(module: &GameInputModule, gi_handle: u64) -> GameInputGamepadState {
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let reading_id = ComInterfaceId::GameInputReading.as_u32();
    let mut reading_out: u64 = 0;
    let current = module.invoke_com(
        gi_id,
        gi_handle,
        4,
        &[
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            0,
            ptr_u64(&raw mut reading_out),
        ],
    );
    assert_eq!(current.return_value, HRESULT_S_OK);
    let Some(created_reading) = current.created_object else {
        panic!("expected CreatedComObject for GameInputReading");
    };
    let mut gp_state = GameInputGamepadState::default();
    assert_eq!(
        module
            .invoke_com(
                reading_id,
                created_reading.handle,
                22,
                &[ptr_u64(&raw mut gp_state)],
            )
            .return_value,
        1
    );
    module.release_com(reading_id, created_reading.handle);
    gp_state
}

#[test]
fn empty_evdev_keeps_virtual_gamepad_connected_with_keyboard_fallback() {
    let dir = TempDirGuard::new("empty");
    let dev_dir = dir.path.join("dev");
    let sysfs_dir = dir.path.join("sysfs");
    if let Err(err) = fs::create_dir_all(&dev_dir) {
        panic!("failed to create {}: {err}", dev_dir.display());
    }
    if let Err(err) = fs::create_dir_all(&sysfs_dir) {
        panic!("failed to create {}: {err}", sysfs_dir.display());
    }
    let module = GameInputModule::with_backend(EvdevInputBackend::with_paths(dev_dir, sysfs_dir));
    let gi_handle = create_gameinput(&module);
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();

    assert_eq!(
        module
            .invoke_com(dev_id, module.inner.device_handle, 4, &[])
            .return_value,
        GAME_INPUT_DEVICE_CONNECTED
    );

    let mut token: u64 = 0;
    let reg = module.invoke_com_with_context(
        gi_id,
        gi_handle,
        9,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            GAME_INPUT_DEVICE_CONNECTED,
            2,
            0x1111,
            0x0000_7FFF_2222_0000,
            ptr_u64(&raw mut token),
        ],
        ComInvokeContext::default(),
    );
    assert_ne!(token, 0);
    assert!(matches!(
        reg,
        ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallback {
            return_value: HRESULT_S_OK,
            ..
        })
    ));

    let mut found_out: u64 = 0;
    let find_res = module.invoke_com(
        gi_id,
        gi_handle,
        16,
        &[
            ptr_u64(PRIMARY_GAMEPAD_DEVICE_ID.as_ptr()),
            ptr_u64(&raw mut found_out),
        ],
    );
    assert_eq!(find_res.return_value, HRESULT_S_OK);
    assert_eq!(
        find_res.created_object,
        Some(CreatedComObject {
            iface_id: dev_id,
            handle: module.inner.device_handle,
            out_arg_index: 1,
            flags: 0,
        })
    );

    module.inner.on_key(28, true);
    module.inner.on_key(17, true);
    let active = poll_current_gamepad_state(&module, gi_handle);
    assert_eq!(active.buttons, GAME_INPUT_GAMEPAD_A);
    assert!((active.left_thumbstick_y - 1.0).abs() < 0.001);

    module.inner.on_focus_lost();
    assert_eq!(
        poll_current_gamepad_state(&module, gi_handle),
        GameInputGamepadState::default()
    );

    module.release_com(gi_id, gi_handle);
}
