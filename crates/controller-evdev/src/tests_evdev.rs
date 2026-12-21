// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet};

use crate::host::{build_resync_events_from_state, filter_raw_events};
use crate::host_probe::parse_event_node_index;
use crate::protocol::{
    AbsAxisSpec, EvdevDescriptor, EvdevEvent, decode_descriptor, decode_events, encode_descriptor,
    encode_events, is_allowed_event, is_gamepad_device,
};
use crate::uapi::{
    ABS_BRAKE, ABS_GAS, ABS_HAT0X, ABS_HAT0Y, ABS_HAT3Y, ABS_RX, ABS_RY, ABS_X, ABS_Y, BTN_EAST,
    BTN_MODE, BTN_NORTH, BTN_SELECT, BTN_SOUTH, BTN_START, BTN_THUMBL, BTN_THUMBR, BTN_TL, BTN_TL2,
    BTN_TOOL_PEN, BTN_TOUCH, BTN_TR, BTN_TR2, BTN_TRIGGER_HAPPY1, BTN_TRIGGER_HAPPY4, BTN_WEST,
    BTN_Z, EV_ABS, EV_KEY, EV_SYN, SYN_DROPPED, SYN_REPORT, encode_input_event_bytes,
};

const KEY_ENTER: u16 = 28;
const KEY_A: u16 = 30;
const EV_REL: u16 = 0x02;
const EV_MSC: u16 = 0x04;
const REL_X: u16 = 0x00;
const MSC_SCAN: u16 = 0x04;
const BTN_LEFT: u16 = 0x110;

fn sample_gamepad_descriptor() -> EvdevDescriptor {
    EvdevDescriptor {
        bustype: 0x0003,
        vendor: 0x0001,
        product: 0x0002,
        version: 0x0100,
        name: "Standard Gamepad".to_owned(),
        key_codes: vec![
            BTN_SOUTH, BTN_EAST, BTN_NORTH, BTN_WEST, BTN_Z, BTN_TL, BTN_TR, BTN_TL2, BTN_TR2,
            BTN_SELECT, BTN_START, BTN_MODE, BTN_THUMBL, BTN_THUMBR,
        ],
        abs_axes: vec![
            AbsAxisSpec {
                code: ABS_X,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 250,
                flat: 500,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_Y,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 250,
                flat: 500,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_RX,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 250,
                flat: 500,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_RY,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 250,
                flat: 500,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_HAT0X,
                value: 0,
                minimum: -1,
                maximum: 1,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_HAT0Y,
                value: 0,
                minimum: -1,
                maximum: 1,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
        ],
        ff_effects_max: None,
    }
}

#[test]
fn capability_filtering_and_tablet_rejection() {
    assert!(!is_gamepad_device(
        &BTreeSet::from([KEY_A, KEY_ENTER]),
        &BTreeSet::new()
    ));
    assert!(!is_gamepad_device(
        &BTreeSet::from([BTN_LEFT]),
        &BTreeSet::new()
    ));
    assert!(!is_gamepad_device(
        &BTreeSet::from([BTN_TOUCH]),
        &BTreeSet::from([ABS_X, ABS_Y])
    ));
    assert!(!is_gamepad_device(
        &BTreeSet::from([BTN_SOUTH, BTN_TOUCH]),
        &BTreeSet::from([ABS_X, ABS_Y])
    ));
    assert!(!is_gamepad_device(
        &BTreeSet::from([BTN_SOUTH, BTN_TOOL_PEN]),
        &BTreeSet::from([ABS_X, ABS_Y])
    ));
    assert!(!is_gamepad_device(
        &BTreeSet::from([BTN_SOUTH]),
        &BTreeSet::from([ABS_X])
    ));
    assert!(is_gamepad_device(
        &BTreeSet::from([BTN_SOUTH]),
        &BTreeSet::from([ABS_X, ABS_Y])
    ));

    assert!(!is_allowed_event(EV_KEY, KEY_A));
    assert!(!is_allowed_event(EV_KEY, KEY_ENTER));
    assert!(!is_allowed_event(EV_REL, REL_X));
    assert!(!is_allowed_event(EV_MSC, MSC_SCAN));
    assert!(is_allowed_event(EV_KEY, BTN_TRIGGER_HAPPY1));
    assert!(is_allowed_event(EV_KEY, BTN_TRIGGER_HAPPY4));
    assert!(is_allowed_event(EV_ABS, ABS_GAS));
    assert!(is_allowed_event(EV_ABS, ABS_BRAKE));
    assert!(is_allowed_event(EV_ABS, ABS_HAT3Y));
    assert!(is_allowed_event(EV_SYN, SYN_REPORT));

    assert_eq!(parse_event_node_index("event0"), Some(0));
    assert_eq!(parse_event_node_index("event42"), Some(42));
    assert_eq!(parse_event_node_index("event"), None);
    assert_eq!(parse_event_node_index("hidraw0"), None);
}

#[test]
fn descriptor_and_event_roundtrip_and_rejection() {
    let desc = sample_gamepad_descriptor();
    let encoded = encode_descriptor(&desc);
    assert!(encoded.is_ok());
    if let Ok(bytes) = encoded {
        assert_eq!(decode_descriptor(&bytes).ok(), Some(desc.clone()));
        for cut in [0usize, 5, 9, 15, bytes.len() - 1] {
            assert!(decode_descriptor(&bytes[..cut]).is_err());
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode_descriptor(&trailing).is_err());
    }

    let mut dup_keys = desc.clone();
    dup_keys.key_codes = vec![BTN_SOUTH, BTN_SOUTH];
    assert!(encode_descriptor(&dup_keys).is_err());

    let mut dup_axes = desc;
    dup_axes.abs_axes.push(dup_axes.abs_axes[0]);
    assert!(encode_descriptor(&dup_axes).is_err());

    assert!(
        encode_events(&[EvdevEvent {
            ev_type: EV_KEY,
            code: KEY_A,
            value: 1,
        }])
        .is_err()
    );
    assert!(
        encode_events(&[EvdevEvent {
            ev_type: EV_REL,
            code: REL_X,
            value: 5,
        }])
        .is_err()
    );
}

#[test]
fn raw_event_filtering() {
    let mut raw = Vec::new();
    for (t, c, v) in [
        (EV_MSC, MSC_SCAN, 42),
        (EV_KEY, KEY_A, 1),
        (EV_REL, REL_X, 12),
        (EV_SYN, SYN_REPORT, 0),
        (EV_KEY, BTN_SOUTH, 1),
        (EV_ABS, ABS_X, 12345),
        (EV_SYN, SYN_REPORT, 0),
        (EV_SYN, SYN_REPORT, 0),
    ] {
        raw.extend_from_slice(&encode_input_event_bytes(t, c, v));
    }

    let (events, pending_syn, dropped) = filter_raw_events(&raw, false);
    assert!(!pending_syn);
    assert!(!dropped);
    assert_eq!(
        events,
        vec![
            EvdevEvent {
                ev_type: EV_KEY,
                code: BTN_SOUTH,
                value: 1,
            },
            EvdevEvent {
                ev_type: EV_ABS,
                code: ABS_X,
                value: 12345,
            },
            EvdevEvent {
                ev_type: EV_SYN,
                code: SYN_REPORT,
                value: 0,
            },
        ]
    );

    let dropped_raw = encode_input_event_bytes(EV_SYN, SYN_DROPPED, 0);
    let (dropped_events, pending_after, is_dropped) = filter_raw_events(&dropped_raw, true);
    assert_eq!(dropped_events, Vec::new());
    assert!(!pending_after);
    assert!(is_dropped);
}

#[test]
fn syn_dropped_resync_events() {
    let desc = EvdevDescriptor {
        bustype: 3,
        vendor: 1,
        product: 2,
        version: 1,
        name: "Pad".to_owned(),
        key_codes: vec![BTN_SOUTH, BTN_EAST],
        abs_axes: vec![
            AbsAxisSpec {
                code: ABS_X,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
            AbsAxisSpec {
                code: ABS_Y,
                value: 0,
                minimum: -32767,
                maximum: 32767,
                fuzz: 0,
                flat: 0,
                resolution: 0,
            },
        ],
        ff_effects_max: None,
    };
    let resync = build_resync_events_from_state(
        &desc,
        &BTreeSet::from([BTN_EAST]),
        &BTreeMap::from([(ABS_X, -500), (ABS_Y, 1200)]),
    );
    assert_eq!(
        resync,
        vec![
            EvdevEvent {
                ev_type: EV_KEY,
                code: BTN_SOUTH,
                value: 0,
            },
            EvdevEvent {
                ev_type: EV_KEY,
                code: BTN_EAST,
                value: 1,
            },
            EvdevEvent {
                ev_type: EV_ABS,
                code: ABS_X,
                value: -500,
            },
            EvdevEvent {
                ev_type: EV_ABS,
                code: ABS_Y,
                value: 1200,
            },
            EvdevEvent {
                ev_type: EV_SYN,
                code: SYN_REPORT,
                value: 0,
            },
        ]
    );
    let encoded = encode_events(&resync);
    assert!(encoded.is_ok());
    if let Ok(bytes) = encoded {
        assert_eq!(decode_events(&bytes).ok(), Some(resync));
    }
}

#[test]
fn evdev_resolves_canonical_sysfs_physical_key() {
    use std::fmt::Write as _;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use controller_core::sys::fill_random;

    use crate::host_probe::resolve_physical_key;

    let mut nonce = [0u8; 8];
    assert!(fill_random(&mut nonce).is_ok());
    let mut hex = String::with_capacity(16);
    for b in nonce {
        assert!(write!(hex, "{b:02x}").is_ok());
    }
    let root = std::env::temp_dir().join(format!("uvr-evdev-physkey-{hex}"));
    let hid_dev = root.join("devices/pci0/usb1/0003:0001:0002.0001");
    let input_dev = hid_dev.join("input/input9");
    let input_class = root.join("class/input/event7");
    assert!(fs::create_dir_all(&input_dev).is_ok());
    assert!(fs::create_dir_all(&input_class).is_ok());
    assert!(symlink(&hid_dev, input_dev.join("device")).is_ok());
    assert!(symlink(&input_dev, input_class.join("device")).is_ok());

    let key = resolve_physical_key(&root, "event7");
    let expected: Option<PathBuf> = fs::canonicalize(&hid_dev).ok();
    assert!(key.is_some());
    assert_eq!(
        key.as_deref(),
        expected.as_ref().map(|p| p.to_string_lossy()).as_deref()
    );

    let fallback_dev = root.join("devices/virtual/input/input10");
    let fallback_class = root.join("class/input/event8");
    assert!(fs::create_dir_all(&fallback_dev).is_ok());
    assert!(fs::create_dir_all(&fallback_class).is_ok());
    assert!(symlink(&fallback_dev, fallback_class.join("device")).is_ok());
    let fallback_key = resolve_physical_key(&root, "event8");
    let expected_fallback: Option<PathBuf> = fs::canonicalize(&fallback_dev).ok();
    assert_eq!(
        fallback_key.as_deref(),
        expected_fallback
            .as_ref()
            .map(|p| p.to_string_lossy())
            .as_deref()
    );

    assert!(resolve_physical_key(&root, "event99").is_none());
    assert!(fs::remove_dir_all(&root).is_ok());
}
