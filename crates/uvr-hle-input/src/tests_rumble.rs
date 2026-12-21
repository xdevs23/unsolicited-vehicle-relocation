// SPDX-License-Identifier: MIT

use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ApiStatus, ComDispatcher};

use crate::abi::{
    GAME_INPUT_RUMBLE_HIGH_FREQUENCY, GAME_INPUT_RUMBLE_LOW_FREQUENCY, GameInputRumbleParams,
};
use crate::com::GameInputModule;
use crate::device::GameInputDeviceInfo;
use crate::error::HRESULT_E_INVALIDARG;
use crate::evdev::EvdevInputBackend;
use crate::evdev_ff::{
    EV_FF, EVIOCGEFFECTS, EVIOCRMFF, EVIOCSFF, FF_BIT_BYTES, FF_RUMBLE, FfEffect, FfReplay,
    FfTrigger, RumbleState, encode_ff_play_event, rumble_axis_to_u16, sanitize_rumble_axis,
};

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

#[test]
fn rumble_params_and_ff_effect_layouts_match_abi() {
    assert_eq!(size_of::<GameInputRumbleParams>(), 16);
    assert_eq!(align_of::<GameInputRumbleParams>(), 4);
    assert_eq!(offset_of!(GameInputRumbleParams, low_frequency), 0);
    assert_eq!(offset_of!(GameInputRumbleParams, high_frequency), 4);
    assert_eq!(offset_of!(GameInputRumbleParams, left_trigger), 8);
    assert_eq!(offset_of!(GameInputRumbleParams, right_trigger), 12);

    assert_eq!(EV_FF, 0x15);
    assert_eq!(FF_RUMBLE, 0x50);
    assert_eq!(FF_BIT_BYTES, 16);
    assert_eq!(EVIOCSFF, 0x4030_4580);
    assert_eq!(EVIOCRMFF, 0x4004_4581);
    assert_eq!(EVIOCGEFFECTS, 0x8004_4584);
    assert_eq!(size_of::<FfTrigger>(), 4);
    assert_eq!(size_of::<FfReplay>(), 4);
    assert_eq!(size_of::<FfEffect>(), 48);
    assert_eq!(align_of::<FfEffect>(), 8);
    assert_eq!(offset_of!(FfEffect, effect_type), 0);
    assert_eq!(offset_of!(FfEffect, id), 2);
    assert_eq!(offset_of!(FfEffect, direction), 4);
    assert_eq!(offset_of!(FfEffect, trigger), 6);
    assert_eq!(offset_of!(FfEffect, replay), 10);
    assert_eq!(offset_of!(FfEffect, u), 16);
}

#[test]
fn rumble_sanitization_and_ff_effect_encoding() {
    assert_eq!(sanitize_rumble_axis(f32::NAN).to_bits(), 0);
    assert_eq!(sanitize_rumble_axis(f32::NEG_INFINITY).to_bits(), 0);
    assert_eq!(sanitize_rumble_axis(f32::INFINITY).to_bits(), 0);
    assert_eq!(sanitize_rumble_axis(-0.25).to_bits(), 0);
    assert_eq!(sanitize_rumble_axis(1.5).to_bits(), 1.0f32.to_bits());
    assert_eq!(sanitize_rumble_axis(0.4).to_bits(), 0.4f32.to_bits());

    assert_eq!(rumble_axis_to_u16(0.0), 0);
    assert_eq!(rumble_axis_to_u16(0.5), 0x8000);
    assert_eq!(rumble_axis_to_u16(1.0), 0xFFFF);
    assert_eq!(rumble_axis_to_u16(f32::NAN), 0);
    assert_eq!(rumble_axis_to_u16(2.0), 0xFFFF);

    let state = RumbleState::from_params(GameInputRumbleParams {
        low_frequency: 1.5,
        high_frequency: 0.5,
        left_trigger: f32::NAN,
        right_trigger: -1.0,
    });
    assert_eq!(
        state,
        RumbleState {
            low_frequency: 1.0,
            high_frequency: 0.5,
            left_trigger: 0.0,
            right_trigger: 0.0,
        }
    );

    let effect = state.to_ff_effect(-1);
    assert_eq!(effect.effect_type, FF_RUMBLE);
    assert_eq!(effect.id, -1);
    assert_eq!(effect.replay.length, 0);
    assert_eq!(effect.replay.delay, 0);
    let raw_u = effect.u[0].to_ne_bytes();
    assert_eq!(u16::from_ne_bytes([raw_u[0], raw_u[1]]), 0xFFFF);
    assert_eq!(u16::from_ne_bytes([raw_u[2], raw_u[3]]), 0x8000);
    assert_eq!(&raw_u[4..8], &[0, 0, 0, 0]);
    assert_eq!(&effect.u[1..4], &[0, 0, 0]);

    let play = encode_ff_play_event(5, true);
    assert_eq!(u16::from_ne_bytes([play[16], play[17]]), EV_FF);
    assert_eq!(u16::from_ne_bytes([play[18], play[19]]), 5);
    assert_eq!(
        i32::from_ne_bytes([play[20], play[21], play[22], play[23]]),
        1
    );

    let stop = encode_ff_play_event(5, false);
    assert_eq!(u16::from_ne_bytes([stop[16], stop[17]]), EV_FF);
    assert_eq!(u16::from_ne_bytes([stop[18], stop[19]]), 5);
    assert_eq!(
        i32::from_ne_bytes([stop[20], stop[21], stop[22], stop[23]]),
        0
    );
}

#[test]
fn supported_rumble_motors_reflects_rumble_capability() {
    let without_rumble = GameInputDeviceInfo::primary_gamepad_with_rumble(false);
    assert_eq!(without_rumble.supported_rumble_motors, 0);

    let with_rumble = GameInputDeviceInfo::primary_gamepad_with_rumble(true);
    assert_eq!(
        with_rumble.supported_rumble_motors,
        GAME_INPUT_RUMBLE_LOW_FREQUENCY | GAME_INPUT_RUMBLE_HIGH_FREQUENCY
    );
    assert_eq!(with_rumble.supported_rumble_motors, 0x3);
}

#[test]
fn set_rumble_state_sanitizes_params_and_stops_on_null() {
    let backend = EvdevInputBackend::with_paths(
        PathBuf::from("/nonexistent-uvr-dev"),
        PathBuf::from("/nonexistent-uvr-sys"),
    );
    let module = GameInputModule::with_backend(backend);
    let dev_id = ComInterfaceId::GameInputDevice.as_u32();
    let dev_handle = module.inner.device_handle;

    let params = GameInputRumbleParams {
        low_frequency: 0.75,
        high_frequency: 2.0,
        left_trigger: f32::NAN,
        right_trigger: -0.5,
    };
    let res = module.invoke_com(dev_id, dev_handle, 10, &[ptr_u64(&raw const params)]);
    assert_eq!(res.status, ApiStatus::Ok);
    assert_eq!(res.return_value, 0);
    assert_eq!(
        module.inner.last_rumble().ok(),
        Some(RumbleState {
            low_frequency: 0.75,
            high_frequency: 1.0,
            left_trigger: 0.0,
            right_trigger: 0.0,
        })
    );

    let null_res = module.invoke_com(dev_id, dev_handle, 10, &[0]);
    assert_eq!(null_res.status, ApiStatus::Ok);
    assert_eq!(null_res.return_value, 0);
    assert_eq!(module.inner.last_rumble().ok(), Some(RumbleState::ZERO));

    let missing_arg = module.invoke_com(dev_id, dev_handle, 10, &[]);
    assert_eq!(missing_arg.return_value, HRESULT_E_INVALIDARG);

    let bad_align = module.invoke_com(dev_id, dev_handle, 10, &[ptr_u64(&raw const params) + 1]);
    assert_eq!(bad_align.return_value, HRESULT_E_INVALIDARG);

    let bad_handle = module.invoke_com(dev_id, 0x9999, 10, &[0]);
    assert_eq!(bad_handle.return_value, HRESULT_E_INVALIDARG);
}
