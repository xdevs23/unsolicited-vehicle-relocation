// SPDX-License-Identifier: MIT
use std::io;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;

use controller_core::HostConfig;
use controller_core::sys::{EINVAL, ENODEV, ENOENT};

use crate::ff_host::{HostFfCommand, HostFfIo, HostFfState};
use crate::host::{EvdevHostModule, PayloadOutcome, TrackedEvdev, apply_tracked_guest_payload};
use crate::host_probe::{EvdevAccess, upgrade_to_rw_for_ff};
use crate::protocol::{AbsAxisSpec, EffectId, EvdevDescriptor, EvdevGuestMsg, encode_guest_msg};
use crate::uapi::{ABS_X, ABS_Y, BTN_SOUTH};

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

struct FakeHostFfIo {
    next_host_id: i16,
    override_upload_id: Option<i16>,
    fail_remove_err: Option<i32>,
    fail_play_err: Option<i32>,
    uploads: Vec<(i16, u16, u16, u16, u16)>,
    removes: Vec<u8>,
    plays: Vec<(u8, u16)>,
}

impl FakeHostFfIo {
    fn new() -> Self {
        Self {
            next_host_id: 10,
            override_upload_id: None,
            fail_remove_err: None,
            fail_play_err: None,
            uploads: Vec::new(),
            removes: Vec::new(),
            plays: Vec::new(),
        }
    }
}

impl HostFfIo for FakeHostFfIo {
    fn execute(&mut self, command: HostFfCommand<'_>) -> io::Result<()> {
        match command {
            HostFfCommand::Upload(effect) => {
                let rumble = effect.rumble();
                self.uploads.push((
                    effect.id,
                    rumble.strong_magnitude,
                    rumble.weak_magnitude,
                    effect.replay.length,
                    effect.replay.delay,
                ));
                if let Some(forced) = self.override_upload_id.take() {
                    effect.id = forced;
                } else if effect.id == -1 {
                    effect.id = self.next_host_id;
                    self.next_host_id += 1;
                }
                Ok(())
            }
            HostFfCommand::Remove(id) => {
                self.removes.push(id.as_u8());
                if let Some(code) = self.fail_remove_err.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }
                Ok(())
            }
            HostFfCommand::Play { effect_id, repeat } => {
                self.plays.push((effect_id.as_u8(), repeat));
                if let Some(code) = self.fail_play_err.take() {
                    return Err(io::Error::from_raw_os_error(code));
                }
                Ok(())
            }
        }
    }
}

#[test]
fn host_ff_coalesces_updates_forwards_exact_repeat_and_handles_replace() {
    let mut state = HostFfState::new(max_effects(2));
    let mut io = FakeHostFfIo::new();

    assert!(
        state
            .apply_msg(&mut io, upload_msg(0, 1000, 2000, 100, 5))
            .is_ok()
    );
    assert!(
        state
            .apply_msg(&mut io, upload_msg(0, 1000, 2000, 100, 5))
            .is_ok()
    );
    io.override_upload_id = Some(25);
    assert!(
        state
            .apply_msg(&mut io, upload_msg(0, 3000, 4000, 200, 0))
            .is_ok()
    );
    assert!(
        state
            .apply_msg(&mut io, upload_msg(1, 500, 600, 50, 0))
            .is_ok()
    );
    assert!(
        state
            .apply_msg(&mut io, upload_msg(2, 999, 999, 50, 0))
            .is_ok()
    );
    assert_eq!(
        io.uploads,
        vec![
            (-1, 1000, 2000, 100, 5),
            (10, 3000, 4000, 200, 0),
            (-1, 500, 600, 50, 0),
        ]
    );
    assert_eq!(io.removes, vec![10]);

    assert!(state.apply_msg(&mut io, play_msg(0, 0)).is_ok());
    assert!(state.apply_msg(&mut io, play_msg(0, 500)).is_ok());
    assert!(state.apply_msg(&mut io, play_msg(0, 0)).is_ok());
    assert!(state.apply_msg(&mut io, play_msg(0, 0)).is_ok());
    assert_eq!(io.plays, vec![(25, 500), (25, 0)]);

    io.fail_remove_err = Some(EINVAL);
    let erase_0 = EvdevGuestMsg::Erase {
        guest_effect_id: effect_id(0),
    };
    assert!(state.apply_msg(&mut io, erase_0).is_err());

    io.fail_remove_err = Some(ENOENT);
    assert!(state.apply_msg(&mut io, erase_0).is_ok());

    state.erase_all(&mut io);
    assert_eq!(io.removes, vec![10, 25, 25, 11]);
}

#[test]
fn host_ff_rejects_out_of_range_host_id() {
    let mut state = HostFfState::new(max_effects(4));
    let mut io = FakeHostFfIo::new();
    io.override_upload_id = Some(-1);
    let err = state.apply_msg(&mut io, upload_msg(1, 2000, 1000, 80, 0));
    assert!(matches!(err, Err(e) if e.kind() == io::ErrorKind::InvalidData));
}

#[test]
fn host_on_guest_payload_removes_device_on_enodev() {
    let Ok((read_end, write_end)) = io::pipe() else {
        panic!("pipe failed");
    };
    drop(write_end);
    let mut host = EvdevHostModule::new(&HostConfig::default());
    let tracked = TrackedEvdev {
        node: "event0".to_owned(),
        fd: OwnedFd::from(read_end),
        descriptor: sample_ff_descriptor(Some(max_effects(4))),
        pending_syn: false,
        ff: Some(HostFfState::new(max_effects(4))),
        logged_payload_error: false,
        logged_ff_error: false,
    };
    assert!(host.nodes.insert("event0".to_owned()));
    assert!(host.devices.insert(3, tracked).is_none());

    let mut io = FakeHostFfIo::new();
    let Some(tracked) = host.devices.get_mut(&3) else {
        panic!("device missing");
    };
    assert_eq!(
        apply_tracked_guest_payload(
            tracked.ff.as_mut(),
            &mut tracked.logged_payload_error,
            &mut tracked.logged_ff_error,
            3,
            &[99, 0],
            &mut io,
        ),
        PayloadOutcome::Handled
    );
    assert!(tracked.logged_payload_error);

    let upload_bytes = encode_guest_msg(upload_msg(0, 1000, 500, 100, 0));
    assert_eq!(
        apply_tracked_guest_payload(
            tracked.ff.as_mut(),
            &mut tracked.logged_payload_error,
            &mut tracked.logged_ff_error,
            3,
            &upload_bytes,
            &mut io,
        ),
        PayloadOutcome::Handled
    );
    assert!(!tracked.logged_payload_error);

    io.fail_play_err = Some(ENODEV);
    let play_bytes = encode_guest_msg(play_msg(0, 1));
    let outcome = apply_tracked_guest_payload(
        tracked.ff.as_mut(),
        &mut tracked.logged_payload_error,
        &mut tracked.logged_ff_error,
        3,
        &play_bytes,
        &mut io,
    );
    assert_eq!(outcome, PayloadOutcome::DeviceGone);
    host.remove_tracked(3);
    assert!(!host.devices.contains_key(&3));
    assert!(!host.nodes.contains("event0"));
}

#[test]
fn upgrade_to_rw_falls_back_to_read_only_on_permission_denied() {
    let Ok((read_end, write_end)) = io::pipe() else {
        panic!("pipe failed");
    };
    drop(write_end);
    let ro_fd = OwnedFd::from(read_end);
    let result = upgrade_to_rw_for_ff(ro_fd, || {
        Err(io::Error::from(io::ErrorKind::PermissionDenied))
    });
    assert!(matches!(result, Ok(EvdevAccess::ReadOnly(_))));

    let Ok((read_end2, write_end2)) = io::pipe() else {
        panic!("pipe failed");
    };
    drop(write_end2);
    let ro_fd2 = OwnedFd::from(read_end2);
    let gone = upgrade_to_rw_for_ff(ro_fd2, || Err(io::Error::from_raw_os_error(ENODEV)));
    assert!(gone.is_err());
}
