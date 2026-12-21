// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader};
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComDispatcher, CreatedComObject, KeyboardInputSink, SymbolKey,
};

use crate::abi::{
    GAME_INPUT_GAMEPAD_A, GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD, GameInputGamepadState,
    GameInputKeyState,
};
use crate::com::GameInputModule;
use crate::device::{GAME_INPUT_DEVICE_CONNECTED, PRIMARY_KEYBOARD_DEVICE_ID};
use crate::error::{GAMEINPUT_E_READING_NOT_FOUND, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::evdev::EvdevInputBackend;

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn make_proxy(iface: ComInterfaceId, handle: u64) -> ComProxyHeader {
    ComProxyHeader {
        vtbl: 0,
        refs: 1,
        iface_id: iface.as_u32(),
        handle,
    }
}

fn create_isolated_module() -> (GameInputModule, u64) {
    let empty_dir = std::env::temp_dir().join(format!(
        "uvr-hle-input-history-missing-{}",
        std::process::id()
    ));
    let module =
        GameInputModule::with_backend(EvdevInputBackend::with_paths(empty_dir.clone(), empty_dir));
    let mut out_gi: u64 = 0;
    let res = module.invoke(&SymbolKey::Ordinal(1), &[ptr_u64(&raw mut out_gi)]);
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(created) = res.created_object else {
        panic!("expected GameInput object");
    };
    (module, created.handle)
}

fn current_reading(
    module: &GameInputModule,
    gi_handle: u64,
    input_kind: u32,
    device_ptr: u64,
) -> Result<u64, u64> {
    let mut out_reading: u64 = 0xDEAD;
    let outcome = module.invoke_com(
        ComInterfaceId::GameInput.as_u32(),
        gi_handle,
        4,
        &[
            u64::from(input_kind),
            device_ptr,
            ptr_u64(&raw mut out_reading),
        ],
    );
    if outcome.return_value == HRESULT_S_OK {
        let Some(created) = outcome.created_object else {
            panic!("expected CreatedComObject on S_OK");
        };
        assert_eq!(created.iface_id, ComInterfaceId::GameInputReading.as_u32());
        Ok(created.handle)
    } else {
        assert_eq!(out_reading, 0);
        Err(outcome.return_value)
    }
}

fn assert_keyboard_reading_details(module: &GameInputModule, r_id: u32, kbd_latest: u64) {
    assert_eq!(
        module.invoke_com(r_id, kbd_latest, 3, &[]).return_value,
        u64::from(GAME_INPUT_KIND_KEYBOARD)
    );
    assert_eq!(
        module
            .invoke_com(r_id, kbd_latest, 4, &[u64::from(GAME_INPUT_KIND_KEYBOARD)])
            .return_value,
        2
    );
    assert_eq!(
        module
            .invoke_com(r_id, kbd_latest, 4, &[u64::from(GAME_INPUT_KIND_GAMEPAD)])
            .return_value,
        0
    );
    assert_eq!(module.invoke_com(r_id, kbd_latest, 14, &[]).return_value, 2);

    let mut key_buf = [GameInputKeyState::default(); 4];
    let key_count = module
        .invoke_com(r_id, kbd_latest, 15, &[4, ptr_u64(key_buf.as_mut_ptr())])
        .return_value;
    assert_eq!(key_count, 2);
    assert_eq!(key_buf[0].scan_code, 28);
    assert_eq!(key_buf[0].virtual_key, 0x0D);
    assert_eq!(key_buf[1].scan_code, 57);
    assert_eq!(key_buf[1].virtual_key, 0x20);

    let mut dev_out: u64 = 0;
    let get_dev = module.invoke_com(r_id, kbd_latest, 6, &[ptr_u64(&raw mut dev_out)]);
    assert_eq!(
        get_dev.created_object,
        Some(CreatedComObject {
            iface_id: ComInterfaceId::GameInputDevice.as_u32(),
            handle: module.inner.keyboard_device_handle,
            out_arg_index: 0,
            flags: 0,
        })
    );
}

#[test]
fn keyboard_and_gamepad_history_traverse_next_previous_and_preserve_per_kind_sequences() {
    let (module, gi_handle) = create_isolated_module();
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let r_id = ComInterfaceId::GameInputReading.as_u32();

    assert_eq!(
        current_reading(&module, gi_handle, GAME_INPUT_KIND_KEYBOARD, 0),
        Err(GAMEINPUT_E_READING_NOT_FOUND)
    );

    let gp_initial = match current_reading(&module, gi_handle, GAME_INPUT_KIND_GAMEPAD, 0) {
        Ok(h) => h,
        Err(hr) => panic!("expected initial gamepad reading, got {hr:#x}"),
    };
    let gp_seq = module
        .invoke_com(r_id, gp_initial, 4, &[u64::from(GAME_INPUT_KIND_GAMEPAD)])
        .return_value;
    let kbd_seq_on_gp = module
        .invoke_com(r_id, gp_initial, 4, &[u64::from(GAME_INPUT_KIND_KEYBOARD)])
        .return_value;
    assert_eq!((gp_seq, kbd_seq_on_gp), (1, 0));

    module.inner.on_key(28, true);
    module.inner.on_key(57, true);

    let kbd_latest = match current_reading(
        &module,
        gi_handle,
        GAME_INPUT_KIND_GAMEPAD | GAME_INPUT_KIND_KEYBOARD,
        0,
    ) {
        Ok(h) => h,
        Err(hr) => panic!("expected combined reading, got {hr:#x}"),
    };
    assert_keyboard_reading_details(&module, r_id, kbd_latest);

    let kbd_latest_proxy = make_proxy(ComInterfaceId::GameInputReading, kbd_latest);
    let mut prev_out: u64 = 0;
    let prev_res = module.invoke_com(
        gi_id,
        gi_handle,
        6,
        &[
            ptr_u64(&raw const kbd_latest_proxy),
            u64::from(GAME_INPUT_KIND_KEYBOARD),
            0,
            ptr_u64(&raw mut prev_out),
        ],
    );
    assert_eq!(prev_res.return_value, HRESULT_S_OK);
    let Some(kbd_prev) = prev_res.created_object else {
        panic!("expected previous keyboard reading");
    };
    assert_eq!(
        module
            .invoke_com(r_id, kbd_prev.handle, 14, &[])
            .return_value,
        1
    );

    let gp_initial_proxy = make_proxy(ComInterfaceId::GameInputReading, gp_initial);
    let mut next_out: u64 = 0;
    let next_gp = module.invoke_com(
        gi_id,
        gi_handle,
        5,
        &[
            ptr_u64(&raw const gp_initial_proxy),
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            0,
            ptr_u64(&raw mut next_out),
        ],
    );
    assert_eq!(next_gp.return_value, HRESULT_S_OK);
    let Some(gp_next) = next_gp.created_object else {
        panic!("expected next gamepad reading");
    };
    let mut gp_state = GameInputGamepadState::default();
    assert_eq!(
        module
            .invoke_com(r_id, gp_next.handle, 22, &[ptr_u64(&raw mut gp_state)])
            .return_value,
        1
    );
    assert_eq!(gp_state.buttons, GAME_INPUT_GAMEPAD_A);

    let gp_next_proxy = make_proxy(ComInterfaceId::GameInputReading, gp_next.handle);
    let mut no_more_out: u64 = 0xBEEF;
    let no_more = module.invoke_com(
        gi_id,
        gi_handle,
        5,
        &[
            ptr_u64(&raw const gp_next_proxy),
            u64::from(GAME_INPUT_KIND_GAMEPAD),
            0,
            ptr_u64(&raw mut no_more_out),
        ],
    );
    assert_eq!(no_more.return_value, GAMEINPUT_E_READING_NOT_FOUND);
    assert_eq!(no_more_out, 0);

    module.release_com(r_id, gp_initial);
    module.release_com(r_id, gp_next.handle);
    module.release_com(r_id, kbd_prev.handle);
    module.release_com(r_id, kbd_latest);
    module.release_com(gi_id, gi_handle);
}

#[test]
fn reading_queries_validate_handles_and_support_temporal_and_keyboard_device_lookup() {
    let (module, gi_handle) = create_isolated_module();
    let gi_id = ComInterfaceId::GameInput.as_u32();
    let r_id = ComInterfaceId::GameInputReading.as_u32();
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();

    let mut found_out: u64 = 0;
    let find_kbd = module.invoke_com(
        gi_id,
        gi_handle,
        16,
        &[
            ptr_u64(PRIMARY_KEYBOARD_DEVICE_ID.as_ptr()),
            ptr_u64(&raw mut found_out),
        ],
    );
    assert_eq!(find_kbd.return_value, HRESULT_S_OK);
    assert_eq!(
        find_kbd.created_object,
        Some(CreatedComObject {
            iface_id: dev_id,
            handle: module.inner.keyboard_device_handle,
            out_arg_index: 1,
            flags: 0,
        })
    );
    assert_eq!(
        module
            .invoke_com(dev_id, module.inner.keyboard_device_handle, 4, &[])
            .return_value,
        GAME_INPUT_DEVICE_CONNECTED
    );
    assert_ne!(
        module
            .invoke_com(dev_id, module.inner.keyboard_device_handle, 3, &[])
            .return_value,
        0
    );

    module.inner.on_key(17, true);
    let kbd_reading = match current_reading(&module, gi_handle, GAME_INPUT_KIND_KEYBOARD, 0) {
        Ok(h) => h,
        Err(hr) => panic!("expected keyboard reading, got {hr:#x}"),
    };
    let kbd_ts = module.invoke_com(r_id, kbd_reading, 5, &[]).return_value;

    let mut temporal_null_out: u64 = 0xCAFE;
    let temporal_null = module.invoke_com(
        gi_id,
        gi_handle,
        7,
        &[kbd_ts, 0, ptr_u64(&raw mut temporal_null_out)],
    );
    assert_eq!(temporal_null.return_value, HRESULT_E_INVALIDARG);
    assert_eq!(temporal_null_out, 0);

    let kbd_dev_proxy = make_proxy(
        ComInterfaceId::GameInputDevice,
        module.inner.keyboard_device_handle,
    );
    let mut temporal_out: u64 = 0;
    let temporal_ok = module.invoke_com(
        gi_id,
        gi_handle,
        7,
        &[
            kbd_ts,
            ptr_u64(&raw const kbd_dev_proxy),
            ptr_u64(&raw mut temporal_out),
        ],
    );
    assert_eq!(temporal_ok.return_value, HRESULT_S_OK);
    let Some(temporal_created) = temporal_ok.created_object else {
        panic!("expected temporal reading");
    };
    assert_eq!(
        module
            .invoke_com(r_id, temporal_created.handle, 5, &[])
            .return_value,
        kbd_ts
    );

    module.release_com(r_id, kbd_reading);
    let released_proxy = make_proxy(ComInterfaceId::GameInputReading, kbd_reading);
    let mut stale_out: u64 = 0xF00D;
    let stale_res = module.invoke_com(
        gi_id,
        gi_handle,
        5,
        &[
            ptr_u64(&raw const released_proxy),
            u64::from(GAME_INPUT_KIND_KEYBOARD),
            0,
            ptr_u64(&raw mut stale_out),
        ],
    );
    assert_eq!(stale_res.return_value, HRESULT_E_INVALIDARG);
    assert_eq!(stale_out, 0);

    module.release_com(r_id, temporal_created.handle);
    module.release_com(gi_id, gi_handle);
}
