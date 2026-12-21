// SPDX-License-Identifier: MIT

mod session_e2e;

use crate::hid_desc::{feature_report_len, parse_feature_report_sizes};
use crate::host::parse_hidraw_node_index;
use crate::protocol::{
    HidDescriptor, HidGuestMsg, HidHostMsg, decode_descriptor, decode_guest_msg, decode_host_msg,
    encode_descriptor, encode_guest_msg, encode_host_msg,
};
use crate::uapi::{UHID_FEATURE_REPORT, UHID_OUTPUT_REPORT, VENDOR_ID, is_supported_device};

pub(super) const BUS_USB: u16 = 0x0003;
const BUS_BLUETOOTH: u16 = 0x0005;

const SAMPLE_USB_HID_DESC: &[u8] = &[
    0x05, 0x01, 0x09, 0x05, 0xA1, 0x01, 0x85, 0x01, 0x75, 0x08, 0x95, 0x3F, 0x81, 0x02, 0x85, 0x02,
    0x75, 0x08, 0x95, 0x2F, 0x91, 0x02, 0x85, 0x05, 0x75, 0x08, 0x95, 0x28, 0xB1, 0x02, 0x85, 0x09,
    0x75, 0x08, 0x95, 0x13, 0xB1, 0x02, 0x85, 0x20, 0x75, 0x08, 0x95, 0x3F, 0xB1, 0x02, 0xC0,
];

const SAMPLE_BT_HID_DESC: &[u8] = &[
    0x05, 0x01, 0x09, 0x05, 0xA1, 0x01, 0x85, 0x31, 0x75, 0x08, 0x95, 0x4D, 0x81, 0x02, 0x85, 0x05,
    0x75, 0x08, 0x95, 0x28, 0xB1, 0x02, 0x85, 0x09, 0x75, 0x08, 0x95, 0x13, 0xB1, 0x02, 0x85, 0x20,
    0x75, 0x08, 0x95, 0x3F, 0xB1, 0x02, 0xC0,
];

fn sample_descriptor() -> HidDescriptor {
    HidDescriptor {
        bustype: BUS_USB,
        vendor: VENDOR_ID,
        product: 0x0CE6,
        version: 0x0111,
        country: 0,
        name: "Wireless Controller".to_owned(),
        phys: "usb-0000:00:14.0-1/input3".to_owned(),
        uniq: "11:22:33:44:55:66".to_owned(),
        report_descriptor: SAMPLE_USB_HID_DESC.to_vec(),
    }
}

#[test]
fn device_allowlist_and_node_parsing() {
    assert!(is_supported_device(BUS_USB, VENDOR_ID, 0x0CE6));
    assert!(is_supported_device(BUS_BLUETOOTH, VENDOR_ID, 0x0DF2));
    assert!(is_supported_device(BUS_USB, VENDOR_ID, 0x05C4));
    assert!(is_supported_device(BUS_BLUETOOTH, VENDOR_ID, 0x09CC));
    assert!(is_supported_device(BUS_USB, VENDOR_ID, 0x0BA0));
    assert!(!is_supported_device(BUS_USB, 0x046D, 0x0CE6));
    assert!(!is_supported_device(BUS_USB, VENDOR_ID, 0x9999));
    assert!(!is_supported_device(0x0018, VENDOR_ID, 0x0CE6));

    assert_eq!(parse_hidraw_node_index("hidraw0"), Some(0));
    assert_eq!(parse_hidraw_node_index("hidraw12"), Some(12));
    assert_eq!(parse_hidraw_node_index("hidraw"), None);
    assert_eq!(parse_hidraw_node_index("event0"), None);
    assert_eq!(parse_hidraw_node_index("hidraw1a"), None);
}

#[test]
fn feature_report_descriptor_parser() {
    let usb_sizes = parse_feature_report_sizes(SAMPLE_USB_HID_DESC);
    assert_eq!(feature_report_len(&usb_sizes, 0x05), 41);
    assert_eq!(feature_report_len(&usb_sizes, 0x09), 20);
    assert_eq!(feature_report_len(&usb_sizes, 0x20), 64);
    assert_eq!(feature_report_len(&usb_sizes, 0xFE), 64);

    let bt_sizes = parse_feature_report_sizes(SAMPLE_BT_HID_DESC);
    assert_eq!(feature_report_len(&bt_sizes, 0x05), 41);
    assert_eq!(feature_report_len(&bt_sizes, 0x09), 20);
    assert_eq!(feature_report_len(&bt_sizes, 0x20), 64);
}

#[test]
fn descriptor_and_message_roundtrip_and_rejection() {
    let desc = sample_descriptor();
    let encoded = encode_descriptor(&desc);
    assert!(encoded.is_ok());
    if let Ok(bytes) = encoded {
        let decoded = decode_descriptor(&bytes);
        assert_eq!(decoded.ok(), Some(desc.clone()));
        assert!(decode_descriptor(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode_descriptor(&trailing).is_err());
    }

    let mut bad_vendor = desc.clone();
    bad_vendor.vendor = 0x1234;
    assert!(encode_descriptor(&bad_vendor).is_err());

    let mut empty_rd = desc;
    empty_rd.report_descriptor.clear();
    assert!(encode_descriptor(&empty_rd).is_err());

    let host_msgs = [
        HidHostMsg::Input(vec![0x01, 0x80, 0x80]),
        HidHostMsg::GetReportReply {
            id: 42,
            err: 0,
            data: vec![0x05, 0xAA, 0xBB],
        },
        HidHostMsg::SetReportReply { id: 7, err: 5 },
    ];
    for msg in &host_msgs {
        let wire = encode_host_msg(msg);
        assert!(wire.is_ok());
        if let Ok(bytes) = wire {
            assert_eq!(decode_host_msg(&bytes).ok().as_ref(), Some(msg));
        }
    }
    assert!(decode_host_msg(&[]).is_err());
    assert!(decode_host_msg(&[1]).is_err());
    assert!(decode_host_msg(&[99, 0]).is_err());

    let guest_msgs = [
        HidGuestMsg::Output {
            rtype: UHID_OUTPUT_REPORT,
            data: vec![0x02, 0xFF, 0x10],
        },
        HidGuestMsg::GetReport {
            id: 9,
            rnum: 0x05,
            rtype: UHID_FEATURE_REPORT,
        },
        HidGuestMsg::SetReport {
            id: 10,
            rnum: 0x08,
            rtype: UHID_FEATURE_REPORT,
            data: vec![0x08, 0x01],
        },
    ];
    for msg in &guest_msgs {
        let wire = encode_guest_msg(msg);
        assert!(wire.is_ok());
        if let Ok(bytes) = wire {
            assert_eq!(decode_guest_msg(&bytes).ok().as_ref(), Some(msg));
        }
    }
    assert!(decode_guest_msg(&[]).is_err());
    assert!(decode_guest_msg(&[2, 0, 1]).is_err());
}
