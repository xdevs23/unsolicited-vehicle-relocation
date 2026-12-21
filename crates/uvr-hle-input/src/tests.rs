// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiModule, ApiStatus, ComDispatcher, SymbolKey};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_UP, GAME_INPUT_GAMEPAD_X,
    GAME_INPUT_GAMEPAD_Y, GAME_INPUT_KIND_GAMEPAD, GAMEINPUT_DLL_NAME, GameInputGamepadState,
    IID_IGAME_INPUT, IID_IGAME_INPUT_READING, IID_IUNKNOWN,
};
use crate::com::{CallbackState, GameInputModule};
use crate::error::{
    GAMEINPUT_E_READING_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::evdev::sysfs_bitmask_has_bit;
use crate::evdev_ioctl::KEY_BIT_BYTES;
use crate::evdev_map::{
    AxisBounds, BTN_EAST, BTN_NORTH, BTN_SOUTH, BTN_WEST, EV_KEY, FaceButtonLayout,
    GamepadAxisBounds, InputState, apply_evdev_event, apply_key_bitmask, apply_raw_evdev_bytes,
    gamepad_state_from_input, normalize_stick, normalize_trigger,
};
use crate::reading::{ReadingPayload, ReadingSnapshot};

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn create_gameinput(module: &GameInputModule) -> u64 {
    let mut out_gi: u64 = 0;
    let create_res = module.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out_gi)]);
    assert_eq!(create_res.status, ApiStatus::Ok);
    assert_eq!(create_res.return_value, HRESULT_S_OK);
    let Some(created) = create_res.created_object else {
        panic!("expected CreatedComObject for GameInput");
    };
    assert_eq!(created.iface_id, ComInterfaceId::GameInput.as_u32());
    assert_eq!(created.out_arg_index, 0);
    created.handle
}

#[test]
fn gameinput_create_filters_input_kind_and_reads_snapshot_state() {
    assert_eq!(size_of::<GameInputGamepadState>(), 28);
    let module = GameInputModule::new();
    assert_eq!(module.dll_name(), GAMEINPUT_DLL_NAME);
    assert!(module.handles_interface(ComInterfaceId::GameInput.as_u32()));
    assert!(module.handles_interface(ComInterfaceId::GameInputReading.as_u32()));
    assert!(!module.handles_interface(ComInterfaceId::DStorageFactory.as_u32()));

    let gi_handle = create_gameinput(&module);
    let mut qi_out: u64 = 0;
    let iid_gi = IID_IGAME_INPUT;
    let qi = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        0,
        &[ptr_u64(&raw const iid_gi), ptr_u64(&raw mut qi_out)],
    );
    assert_eq!(qi.return_value, HRESULT_S_OK);
    assert!(qi.created_object.is_some());

    let ts1 = module.invoke_com(ComInterfaceId::GameInput.as_u32(), gi_handle, 3, &[]);
    let ts2 = module.invoke_com(ComInterfaceId::GameInput.as_u32(), gi_handle, 3, &[]);
    assert!(ts1.return_value >= 1 && ts2.return_value >= ts1.return_value);

    let mut non_gamepad_out: u64 = 0xDEAD;
    let non_gamepad_res = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        4,
        &[0x0000_0002, 0, ptr_u64(&raw mut non_gamepad_out)],
    );
    assert_eq!(non_gamepad_res.return_value, GAMEINPUT_E_READING_NOT_FOUND);
    assert_eq!(non_gamepad_out, 0);

    let snapshot = ReadingSnapshot {
        order: 1,
        sequence: 7,
        timestamp_us: 1234,
        device_handle: module.inner.device_handle,
        payload: ReadingPayload::Gamepad(GameInputGamepadState {
            buttons: GAME_INPUT_GAMEPAD_A,
            left_trigger: 0.5,
            right_trigger: 1.0,
            left_thumbstick_x: -0.5,
            left_thumbstick_y: 0.75,
            right_thumbstick_x: 0.25,
            right_thumbstick_y: -1.0,
        }),
    };
    let r_handle = match module.inner.insert_reading(&snapshot) {
        Ok(id) => id,
        Err(err) => panic!("failed to insert reading snapshot: {err}"),
    };
    let r_id = ComInterfaceId::GameInputReading.as_u32();
    assert_eq!(
        module.invoke_com(r_id, r_handle, 3, &[]).return_value,
        u64::from(GAME_INPUT_KIND_GAMEPAD)
    );
    assert_eq!(
        module
            .invoke_com(r_id, r_handle, 4, &[u64::from(GAME_INPUT_KIND_GAMEPAD)])
            .return_value,
        7
    );
    assert_eq!(module.invoke_com(r_id, r_handle, 5, &[]).return_value, 1234);

    let mut state = GameInputGamepadState::default();
    assert_eq!(
        module
            .invoke_com(r_id, r_handle, 22, &[ptr_u64(&raw mut state)])
            .return_value,
        1
    );
    assert_eq!(state.buttons, GAME_INPUT_GAMEPAD_A);
    assert!((state.left_trigger - 0.5).abs() < 0.001);

    let mut r_qi_out: u64 = 0;
    for iid in [IID_IGAME_INPUT_READING, IID_IUNKNOWN] {
        assert_eq!(
            module
                .invoke_com(
                    r_id,
                    r_handle,
                    0,
                    &[ptr_u64(&raw const iid), ptr_u64(&raw mut r_qi_out)],
                )
                .return_value,
            HRESULT_S_OK
        );
    }

    module.release_com(r_id, r_handle);
    module.release_com(ComInterfaceId::GameInput.as_u32(), gi_handle);
}

#[test]
fn gameinput_callbacks_validate_callback_pointer_and_track_stopped_state() {
    let module = GameInputModule::new();
    let gi_handle = create_gameinput(&module);

    let mut next_out: u64 = 0xBEEF;
    let next_res = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        5,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            0,
            ptr_u64(&raw mut next_out),
        ],
    );
    assert_eq!(next_res.return_value, HRESULT_E_INVALIDARG);
    assert_eq!(next_out, 0);

    let mut cb_token: u64 = 0;
    let null_cb = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        8,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            u64::from(0.25f32.to_bits()),
            0,
            0,
            ptr_u64(&raw mut cb_token),
        ],
    );
    assert_eq!(null_cb.return_value, HRESULT_E_INVALIDARG);
    assert_eq!(cb_token, 0);

    let reg_cb = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        8,
        &[
            0,
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            u64::from(0.25f32.to_bits()),
            0,
            0x4000,
            ptr_u64(&raw mut cb_token),
        ],
    );
    assert_eq!(reg_cb.return_value, HRESULT_S_OK);
    assert_ne!(cb_token, 0);

    let stop_cb = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        12,
        &[cb_token],
    );
    assert_eq!(stop_cb.status, ApiStatus::Ok);
    match module.inner.lock_tables() {
        Ok(tables) => assert_eq!(
            tables.callbacks.get(&cb_token),
            Some(&CallbackState::Stopped)
        ),
        Err(err) => panic!("failed to lock input tables: {err}"),
    }

    let unreg_cb = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        13,
        &[cb_token, 0],
    );
    assert_eq!(unreg_cb.return_value, 1);

    let null_create = module.invoke(&SymbolKey::Name(String::from("GameInputCreate")), &[0]);
    assert_eq!(null_create.return_value, HRESULT_E_POINTER);
    module.release_com(ComInterfaceId::GameInput.as_u32(), gi_handle);
}

#[test]
fn evdev_axis_bounds_normalization_and_syn_dropped_detection() {
    assert!(sysfs_bitmask_has_bit("1000000000000 0 0 0 0", 304));
    assert!(!sysfs_bitmask_has_bit("0 0 0 0 0", 304));

    let trig_10bit = AxisBounds { min: 0, max: 1023 };
    let t_low = normalize_trigger(255, trig_10bit);
    let t_mid = normalize_trigger(256, trig_10bit);
    let t_hi = normalize_trigger(1023, trig_10bit);
    assert!(t_low < t_mid);
    assert_eq!(t_hi, u16::MAX);

    let unsigned_stick = AxisBounds { min: 0, max: 255 };
    assert_eq!(normalize_stick(0, unsigned_stick, false), -i16::MAX);
    assert_eq!(normalize_stick(255, unsigned_stick, false), i16::MAX);
    assert_eq!(normalize_stick(0, unsigned_stick, true), i16::MAX);
    assert_eq!(normalize_stick(255, unsigned_stick, true), -i16::MAX);

    let bounds = GamepadAxisBounds {
        left_trigger: trig_10bit,
        ..GamepadAxisBounds::default()
    };
    let mut raw = Vec::new();
    for (ev_type, code, value) in [
        (0x01u16, 0x130u16, 1i32),
        (0x03u16, 0x11u16, -1i32),
        (0x03u16, 0x02u16, 1023i32),
        (0x03u16, 0x00u16, 32767i32),
        (0x03u16, 0x01u16, -32768i32),
        (0x00u16, 0x03u16, 0i32),
    ] {
        let mut ev = [0u8; 24];
        ev[16..18].copy_from_slice(&ev_type.to_ne_bytes());
        ev[18..20].copy_from_slice(&code.to_ne_bytes());
        ev[20..24].copy_from_slice(&value.to_ne_bytes());
        raw.extend_from_slice(&ev);
    }
    let mut input = InputState::default();
    assert!(apply_raw_evdev_bytes(
        &mut input,
        &bounds,
        FaceButtonLayout::Standard,
        &raw
    ));
    let gp = gamepad_state_from_input(input);
    assert_eq!(
        gp.buttons,
        GAME_INPUT_GAMEPAD_A | GAME_INPUT_GAMEPAD_DPAD_UP
    );
    assert!((gp.left_trigger - 1.0).abs() < 0.001);
    assert!((gp.left_thumbstick_x - 1.0).abs() < 0.001);
    assert!((gp.left_thumbstick_y - 1.0).abs() < 0.001);
}

#[test]
fn face_button_layout_detects_vendor_and_maps_events_and_bitmask() {
    assert_eq!(
        FaceButtonLayout::from_vendor_id(0x057E),
        FaceButtonLayout::SwappedEastSouth
    );
    assert_eq!(
        FaceButtonLayout::from_vendor_id(0x045E),
        FaceButtonLayout::Standard
    );
    assert_eq!(
        FaceButtonLayout::from_vendor_id(0x054C),
        FaceButtonLayout::Standard
    );

    let bounds = GamepadAxisBounds::default();
    let cases = [
        (
            FaceButtonLayout::Standard,
            [
                (BTN_SOUTH, GAME_INPUT_GAMEPAD_A),
                (BTN_EAST, GAME_INPUT_GAMEPAD_B),
                (BTN_WEST, GAME_INPUT_GAMEPAD_X),
                (BTN_NORTH, GAME_INPUT_GAMEPAD_Y),
            ],
        ),
        (
            FaceButtonLayout::SwappedEastSouth,
            [
                (BTN_EAST, GAME_INPUT_GAMEPAD_A),
                (BTN_SOUTH, GAME_INPUT_GAMEPAD_B),
                (BTN_NORTH, GAME_INPUT_GAMEPAD_X),
                (BTN_WEST, GAME_INPUT_GAMEPAD_Y),
            ],
        ),
    ];

    for (layout, expected) in cases {
        for (code, bit) in expected {
            let mut state = InputState::default();
            assert!(!apply_evdev_event(
                &mut state, &bounds, layout, EV_KEY, code, 1
            ));
            assert_eq!(state.buttons, bit);
            assert!(!apply_evdev_event(
                &mut state, &bounds, layout, EV_KEY, code, 0
            ));
            assert_eq!(state.buttons, 0);

            let mut key_bits = [0u8; KEY_BIT_BYTES];
            let bit_index = usize::from(code);
            key_bits[bit_index / 8] |= 1u8 << (bit_index % 8);
            apply_key_bitmask(&mut state, layout, &key_bits);
            assert_eq!(state.buttons, bit);
        }
    }
}
