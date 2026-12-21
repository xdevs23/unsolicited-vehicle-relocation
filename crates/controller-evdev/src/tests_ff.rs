// SPDX-License-Identifier: MIT
use std::io;
use std::num::NonZeroU32;

use controller_core::sys::{EINVAL, ENODEV};

use crate::ff_guest::{UinputFfCommand, UinputFfIo, handle_uinput_event};
use crate::protocol::{
    AbsAxisSpec, EffectId, EvdevDescriptor, EvdevGuestMsg, decode_descriptor, decode_guest_msg,
    encode_descriptor, encode_guest_msg,
};
use crate::uapi::{
    ABS_X, ABS_Y, BTN_SOUTH, EV_FF, EV_UINPUT, FF_CONSTANT, FF_GAIN, FF_MAX_EFFECTS, FF_RUMBLE,
    FfEffect, FfReplay, FfRumbleEffect, UI_FF_ERASE, UI_FF_UPLOAD,
};

fn effect_id(raw: u8) -> EffectId {
    match EffectId::new(raw) {
        Some(id) => id,
        None => panic!("test effect id {raw} out of range"),
    }
}

fn max_effects(raw: u32) -> NonZeroU32 {
    match NonZeroU32::new(raw) {
        Some(n) => n,
        None => panic!("test max_effects must be nonzero"),
    }
}

fn sample_ff_descriptor(ff_effects_max: Option<NonZeroU32>) -> EvdevDescriptor {
    EvdevDescriptor {
        bustype: 0x0003,
        vendor: 0x0001,
        product: 0x0002,
        version: 0x0100,
        name: "Rumble Gamepad".to_owned(),
        key_codes: vec![BTN_SOUTH],
        abs_axes: vec![
            AbsAxisSpec {
                code: ABS_X,
                value: 0,
                minimum: -32768,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_Y,
                value: 0,
                minimum: -32768,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
        ],
        ff_effects_max,
    }
}

fn upload_msg(
    guest_effect_id: u8,
    strong_magnitude: u16,
    weak_magnitude: u16,
    length_ms: u16,
    delay_ms: u16,
) -> EvdevGuestMsg {
    EvdevGuestMsg::UploadRumble {
        guest_effect_id: effect_id(guest_effect_id),
        strong_magnitude,
        weak_magnitude,
        length_ms,
        delay_ms,
    }
}

fn play_msg(guest_effect_id: u8, repeat: u16) -> EvdevGuestMsg {
    EvdevGuestMsg::Play {
        guest_effect_id: effect_id(guest_effect_id),
        repeat,
    }
}

#[test]
fn rumble_effect_encoding_roundtrips() {
    let rumble = FfRumbleEffect {
        strong_magnitude: 0x1234,
        weak_magnitude: 0xABCD,
    };
    let replay = FfReplay {
        length: 500,
        delay: 25,
    };
    let effect = FfEffect::from_rumble(3, rumble, replay);
    assert_eq!(effect.effect_type, FF_RUMBLE);
    assert_eq!(effect.id, 3);
    assert_eq!(effect.replay, replay);
    assert_eq!(effect.rumble(), rumble);
    assert_eq!(&effect.u[0].to_ne_bytes()[..4], &[0x34, 0x12, 0xCD, 0xAB]);
}

#[test]
fn descriptor_ff_fields_roundtrip_and_validation() {
    let desc = sample_ff_descriptor(Some(max_effects(u32::from(FF_MAX_EFFECTS))));
    let encoded = encode_descriptor(&desc);
    assert!(encoded.is_ok());
    if let Ok(bytes) = encoded {
        assert_eq!(decode_descriptor(&bytes).ok(), Some(desc));
        assert!(decode_descriptor(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_descriptor(&trailing).is_err());

        let mut too_large = bytes;
        let len = too_large.len();
        too_large[len - 4..].copy_from_slice(&(u32::from(FF_MAX_EFFECTS) + 1).to_be_bytes());
        assert!(decode_descriptor(&too_large).is_err());
    }

    let none_desc = sample_ff_descriptor(None);
    let none_encoded = encode_descriptor(&none_desc);
    assert!(none_encoded.is_ok());
    if let Ok(bytes) = none_encoded {
        assert_eq!(decode_descriptor(&bytes).ok(), Some(none_desc));
    }

    assert!(
        encode_descriptor(&sample_ff_descriptor(Some(max_effects(
            u32::from(FF_MAX_EFFECTS) + 1
        ))))
        .is_err()
    );
}

#[test]
fn guest_msg_roundtrip_and_malformed_rejection() {
    let samples = [
        upload_msg(0, 0xFFFF, 0x4000, 1000, 50),
        EvdevGuestMsg::Erase {
            guest_effect_id: effect_id(5),
        },
        play_msg(12, u16::MAX),
    ];
    for msg in samples {
        let bytes = encode_guest_msg(msg);
        assert_eq!(decode_guest_msg(&bytes).ok(), Some(msg));
        assert!(decode_guest_msg(&bytes[..bytes.len() - 1]).is_err());
        let mut extra = bytes;
        extra.push(0);
        assert!(decode_guest_msg(&extra).is_err());
    }

    let max_u8 = u8::try_from(FF_MAX_EFFECTS);
    assert!(max_u8.is_ok());
    if let Ok(oob) = max_u8 {
        assert!(EffectId::new(oob).is_none());
        assert!(decode_guest_msg(&[2, oob]).is_err());
        assert!(decode_guest_msg(&[3, oob, 0, 1]).is_err());
    }
    assert!(decode_guest_msg(&[]).is_err());
    assert!(decode_guest_msg(&[9, 0]).is_err());
}

struct FakeUinputFfIo {
    next_upload: Option<FfEffect>,
    next_erase_id: u32,
    begin_upload_err: Option<i32>,
    end_upload_err: Option<i32>,
    end_erase_err: Option<i32>,
    begin_upload_requests: Vec<u32>,
    end_upload_retvals: Vec<(u32, i32)>,
    begin_erase_requests: Vec<u32>,
    end_erase_retvals: Vec<(u32, i32)>,
}

impl FakeUinputFfIo {
    fn new() -> Self {
        Self {
            next_upload: None,
            next_erase_id: 0,
            begin_upload_err: None,
            end_upload_err: None,
            end_erase_err: None,
            begin_upload_requests: Vec::new(),
            end_upload_retvals: Vec::new(),
            begin_erase_requests: Vec::new(),
            end_erase_retvals: Vec::new(),
        }
    }
}

impl UinputFfIo for FakeUinputFfIo {
    fn execute(&mut self, command: UinputFfCommand<'_>) -> io::Result<()> {
        match command {
            UinputFfCommand::BeginUpload(upload) => {
                self.begin_upload_requests.push(upload.request_id);
                if let Some(code) = self.begin_upload_err.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }
                let Some(effect) = self.next_upload.take() else {
                    return Err(io::Error::from_raw_os_error(EINVAL));
                };
                upload.effect = effect;
                Ok(())
            }
            UinputFfCommand::EndUpload(upload) => {
                self.end_upload_retvals
                    .push((upload.request_id, upload.retval));
                if let Some(code) = self.end_upload_err.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }
                Ok(())
            }
            UinputFfCommand::BeginErase(erase) => {
                self.begin_erase_requests.push(erase.request_id);
                erase.effect_id = self.next_erase_id;
                Ok(())
            }
            UinputFfCommand::EndErase(erase) => {
                self.end_erase_retvals
                    .push((erase.request_id, erase.retval));
                if let Some(code) = self.end_erase_err.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }
                Ok(())
            }
        }
    }
}

#[test]
fn guest_uinput_ff_upload_erase_play_and_stale_einval() {
    let mut io = FakeUinputFfIo::new();
    let max = max_effects(16);
    let rumble = FfRumbleEffect {
        strong_magnitude: 40000,
        weak_magnitude: 15000,
    };
    let replay = FfReplay {
        length: 250,
        delay: 10,
    };
    io.next_upload = Some(FfEffect::from_rumble(2, rumble, replay));
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_UPLOAD, 42).ok(),
        Some(Some(upload_msg(2, 40000, 15000, 250, 10)))
    );

    io.next_upload = Some(FfEffect {
        effect_type: FF_CONSTANT,
        id: 3,
        ..FfEffect::default()
    });
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_UPLOAD, 43).ok(),
        Some(None)
    );
    io.next_upload = Some(FfEffect::from_rumble(
        16,
        FfRumbleEffect::default(),
        FfReplay::default(),
    ));
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_UPLOAD, 44).ok(),
        Some(None)
    );
    assert_eq!(
        io.end_upload_retvals,
        vec![(42, 0), (43, -EINVAL), (44, -EINVAL)]
    );

    io.next_upload = Some(FfEffect::from_rumble(1, rumble, replay));
    io.end_upload_err = Some(EINVAL);
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_UPLOAD, 50).ok(),
        Some(None)
    );

    io.begin_upload_err = Some(ENODEV);
    assert!(handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_UPLOAD, 51).is_err());

    io.next_erase_id = 2;
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_ERASE, 45).ok(),
        Some(Some(EvdevGuestMsg::Erase {
            guest_effect_id: effect_id(2),
        }))
    );
    io.next_erase_id = 2;
    io.end_erase_err = Some(EINVAL);
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_UINPUT, UI_FF_ERASE, 47).ok(),
        Some(None)
    );

    assert_eq!(
        handle_uinput_event(&mut io, max, EV_FF, 2, 500).ok(),
        Some(Some(play_msg(2, 500)))
    );
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_FF, 2, -1).ok(),
        Some(None)
    );
    assert_eq!(
        handle_uinput_event(&mut io, max, EV_FF, FF_GAIN, 32767).ok(),
        Some(None)
    );
}
