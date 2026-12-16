// SPDX-License-Identifier: MIT
use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::PathBuf;

use controller_core::sys::{O_CLOEXEC, O_NONBLOCK, O_RDWR, open_fd};
use controller_core::{GuestConfig, GuestModule, ModuleError};

use crate::host::MODULE_ID;
use crate::protocol::{
    HidDescriptor, HidGuestMsg, HidHostMsg, decode_descriptor, decode_host_msg, encode_guest_msg,
    validate_descriptor,
};
use crate::uapi::{
    UHID_DATA_MAX, UHID_GET_REPORT, UHID_OUTPUT, UHID_SET_REPORT, UhidCreate2Req, UhidEvent,
    UhidGetReportReplyReq, UhidInput2Req, UhidSetReportReplyReq, copy_cstr_field, read_uhid_event,
    write_uhid_event,
};

const MAX_UHID_EVENTS_PER_WAKE: usize = 32;

pub(crate) fn build_create2_event(desc: &HidDescriptor) -> Result<UhidEvent, ModuleError> {
    validate_descriptor(desc)?;
    let rd_size = u16::try_from(desc.report_descriptor.len())
        .map_err(|_| ModuleError::InvalidDescriptor("report descriptor length overflow"))?;
    let mut create2 = UhidCreate2Req {
        name: [0u8; 128],
        phys: [0u8; 64],
        uniq: [0u8; 64],
        rd_size,
        bus: desc.bustype,
        vendor: u32::from(desc.vendor),
        product: u32::from(desc.product),
        version: desc.version,
        country: desc.country,
        rd_data: [0u8; 4096],
    };
    copy_cstr_field(&mut create2.name, &desc.name);
    copy_cstr_field(&mut create2.phys, &desc.phys);
    copy_cstr_field(&mut create2.uniq, &desc.uniq);
    create2.rd_data[..desc.report_descriptor.len()].copy_from_slice(&desc.report_descriptor);
    Ok(UhidEvent::create2(&create2))
}

pub(crate) fn build_host_uhid_event(msg: &HidHostMsg) -> Result<UhidEvent, ModuleError> {
    match msg {
        HidHostMsg::Input(data) => {
            if data.is_empty() || data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "input report size out of range",
                ));
            }
            let size = u16::try_from(data.len())
                .map_err(|_| ModuleError::InvalidPayload("input report size overflow"))?;
            let mut input2 = UhidInput2Req {
                size,
                data: [0u8; UHID_DATA_MAX],
            };
            input2.data[..data.len()].copy_from_slice(data);
            Ok(UhidEvent::input2(&input2))
        }
        HidHostMsg::GetReportReply { id, err, data } => {
            if data.len() > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload(
                    "get_report_reply exceeds uhid limit",
                ));
            }
            let size = u16::try_from(data.len())
                .map_err(|_| ModuleError::InvalidPayload("get_report_reply size overflow"))?;
            let mut reply = UhidGetReportReplyReq {
                id: *id,
                err: *err,
                size,
                data: [0u8; UHID_DATA_MAX],
            };
            reply.data[..data.len()].copy_from_slice(data);
            Ok(UhidEvent::get_report_reply(&reply))
        }
        HidHostMsg::SetReportReply { id, err } => {
            Ok(UhidEvent::set_report_reply(UhidSetReportReplyReq {
                id: *id,
                err: *err,
            }))
        }
    }
}

pub(crate) fn decode_uhid_event(ev: &UhidEvent) -> Result<Option<HidGuestMsg>, ModuleError> {
    match ev.event_type() {
        UHID_OUTPUT => {
            let Some(output) = ev.as_output() else {
                return Ok(None);
            };
            let size = usize::from(output.size);
            if size > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("uhid output exceeds limit"));
            }
            Ok(Some(HidGuestMsg::Output {
                rtype: output.rtype,
                data: output.data[..size].to_vec(),
            }))
        }
        UHID_GET_REPORT => {
            let Some(req) = ev.as_get_report() else {
                return Ok(None);
            };
            Ok(Some(HidGuestMsg::GetReport {
                id: req.id,
                rnum: req.rnum,
                rtype: req.rtype,
            }))
        }
        UHID_SET_REPORT => {
            let Some(req) = ev.as_set_report() else {
                return Ok(None);
            };
            let size = usize::from(req.size);
            if size > UHID_DATA_MAX {
                return Err(ModuleError::InvalidPayload("uhid set_report exceeds limit"));
            }
            Ok(Some(HidGuestMsg::SetReport {
                id: req.id,
                rnum: req.rnum,
                rtype: req.rtype,
                data: req.data[..size].to_vec(),
            }))
        }
        _ => Ok(None),
    }
}

pub struct Hid054cGuestModule {
    uhid_path: PathBuf,
    devices: BTreeMap<u32, OwnedFd>,
}

impl Hid054cGuestModule {
    #[must_use]
    pub fn new(cfg: &GuestConfig) -> Self {
        Self {
            uhid_path: cfg.dev_root.join("uhid"),
            devices: BTreeMap::new(),
        }
    }
}

impl GuestModule for Hid054cGuestModule {
    fn id(&self) -> &'static str {
        MODULE_ID
    }

    fn is_available(&self) -> bool {
        open_fd(&self.uhid_path, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0).is_ok()
    }

    fn add_device(
        &mut self,
        device_id: u32,
        descriptor: &[u8],
    ) -> Result<Option<RawFd>, ModuleError> {
        let desc = decode_descriptor(descriptor)?;
        let create_ev = build_create2_event(&desc)?;
        let fd = open_fd(&self.uhid_path, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0)
            .map_err(|err| ModuleError::io("open uhid", err))?;
        write_uhid_event(fd.as_raw_fd(), &create_ev)
            .map_err(|err| ModuleError::io("write UHID_CREATE2", err))?;
        let raw_fd = fd.as_raw_fd();
        let replaced = self.devices.insert(device_id, fd);
        drop(replaced);
        Ok(Some(raw_fd))
    }

    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
        let Some(fd) = self.devices.get(&device_id) else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        let msg = decode_host_msg(payload)?;
        let ev = build_host_uhid_event(&msg)?;
        write_uhid_event(fd.as_raw_fd(), &ev)
            .map_err(|err| ModuleError::io("write uhid event", err))
    }

    fn on_readable(&mut self, device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        let Some(fd) = self.devices.get(&device_id) else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        let raw_fd = fd.as_raw_fd();
        let mut out = Vec::new();
        for _ in 0..MAX_UHID_EVENTS_PER_WAKE {
            let Some(ev) =
                read_uhid_event(raw_fd).map_err(|err| ModuleError::io("read uhid event", err))?
            else {
                break;
            };
            if let Some(msg) = decode_uhid_event(&ev)? {
                out.push(encode_guest_msg(&msg)?);
            }
        }
        Ok(out)
    }

    fn remove_device(&mut self, device_id: u32) {
        if let Some(fd) = self.devices.remove(&device_id) {
            let destroy_ev = UhidEvent::destroy();
            if let Err(err) = write_uhid_event(fd.as_raw_fd(), &destroy_ev) {
                eprintln!("hid-054c: UHID_DESTROY failed for device {device_id}: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io;
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;

    use controller_core::sys::{fill_random, write_all_fd};
    use controller_core::{GuestConfig, GuestModule};

    use super::{
        Hid054cGuestModule, build_create2_event, build_host_uhid_event, decode_uhid_event,
    };
    use crate::protocol::{
        HidDescriptor, HidGuestMsg, HidHostMsg, decode_guest_msg, encode_descriptor,
        encode_host_msg,
    };
    use crate::uapi::{
        UHID_CREATE2, UHID_DESTROY, UHID_EVENT_SIZE, UHID_FEATURE_REPORT, UHID_GET_REPORT,
        UHID_GET_REPORT_REPLY, UHID_INPUT2, UHID_OUTPUT, UHID_OUTPUT_REPORT, UHID_SET_REPORT,
        UHID_SET_REPORT_REPLY, VENDOR_ID, read_uhid_event, write_uhid_event,
    };

    const BUS_USB: u16 = 0x0003;
    const UHID_START: u32 = 2;

    fn unix_socketpair() -> io::Result<(OwnedFd, OwnedFd)> {
        let (left, right) = UnixStream::pair()?;
        left.set_nonblocking(true)?;
        right.set_nonblocking(true)?;
        Ok((OwnedFd::from(left), OwnedFd::from(right)))
    }

    const SAMPLE_USB_HID_DESC: &[u8] = &[
        0x05, 0x01, 0x09, 0x05, 0xA1, 0x01, 0x85, 0x01, 0x75, 0x08, 0x95, 0x3F, 0x81, 0x02, 0xC0,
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

    fn raw_kernel_start() -> [u8; UHID_EVENT_SIZE] {
        let mut raw = [0u8; UHID_EVENT_SIZE];
        raw[0..4].copy_from_slice(&UHID_START.to_ne_bytes());
        raw
    }

    fn raw_kernel_output(rtype: u8, data: &[u8]) -> [u8; UHID_EVENT_SIZE] {
        let mut raw = [0u8; UHID_EVENT_SIZE];
        raw[0..4].copy_from_slice(&UHID_OUTPUT.to_ne_bytes());
        raw[4..4 + data.len()].copy_from_slice(data);
        let size = u16::try_from(data.len()).unwrap_or(0);
        raw[4 + 4096..4 + 4098].copy_from_slice(&size.to_ne_bytes());
        raw[4 + 4098] = rtype;
        raw
    }

    fn raw_kernel_get_report(id: u32, rnum: u8, rtype: u8) -> [u8; UHID_EVENT_SIZE] {
        let mut raw = [0u8; UHID_EVENT_SIZE];
        raw[0..4].copy_from_slice(&UHID_GET_REPORT.to_ne_bytes());
        raw[4..8].copy_from_slice(&id.to_ne_bytes());
        raw[8] = rnum;
        raw[9] = rtype;
        raw
    }

    fn raw_kernel_set_report(id: u32, rnum: u8, rtype: u8, data: &[u8]) -> [u8; UHID_EVENT_SIZE] {
        let mut raw = [0u8; UHID_EVENT_SIZE];
        raw[0..4].copy_from_slice(&UHID_SET_REPORT.to_ne_bytes());
        raw[4..8].copy_from_slice(&id.to_ne_bytes());
        raw[8] = rnum;
        raw[9] = rtype;
        let size = u16::try_from(data.len()).unwrap_or(0);
        raw[10..12].copy_from_slice(&size.to_ne_bytes());
        raw[12..12 + data.len()].copy_from_slice(data);
        raw
    }

    #[test]
    fn uhid_guest_add_device_and_availability_against_dev_root() {
        use std::fmt::Write as _;
        let mut nonce = [0u8; 8];
        assert!(fill_random(&mut nonce).is_ok());
        let mut hex = String::with_capacity(16);
        for b in nonce {
            assert!(write!(hex, "{b:02x}").is_ok());
        }
        let dev_root = std::env::temp_dir().join(format!("uvr-uhid-guest-{hex}"));
        assert!(fs::create_dir_all(&dev_root).is_ok());

        let mut guest = Hid054cGuestModule::new(&GuestConfig {
            dev_root: dev_root.clone(),
        });
        assert!(!guest.is_available());

        let uhid_file = dev_root.join("uhid");
        assert!(fs::write(&uhid_file, b"").is_ok());
        assert!(guest.is_available());

        let desc = sample_descriptor();
        let encoded_desc = encode_descriptor(&desc);
        assert!(encoded_desc.is_ok());
        if let Ok(desc_bytes) = encoded_desc {
            assert!(matches!(guest.add_device(1, &desc_bytes), Ok(Some(_))));
            guest.remove_device(1);
        }

        let written = fs::read(&uhid_file);
        assert!(written.is_ok());
        if let Ok(bytes) = written {
            assert_eq!(bytes.len(), UHID_EVENT_SIZE * 2);
            let first_type = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let second_type = u32::from_ne_bytes([
                bytes[UHID_EVENT_SIZE],
                bytes[UHID_EVENT_SIZE + 1],
                bytes[UHID_EVENT_SIZE + 2],
                bytes[UHID_EVENT_SIZE + 3],
            ]);
            assert_eq!(first_type, UHID_CREATE2);
            assert_eq!(second_type, UHID_DESTROY);
        }

        assert!(fs::remove_dir_all(&dev_root).is_ok());
    }

    #[test]
    fn uhid_guest_host_to_kernel_roundtrip() {
        let Ok((kernel_side, guest_side)) = unix_socketpair() else {
            panic!("socketpair failed");
        };
        let desc = sample_descriptor();
        if let Ok(ev) = build_create2_event(&desc) {
            assert!(write_uhid_event(guest_side.as_raw_fd(), &ev).is_ok());
        }
        let mut guest = Hid054cGuestModule::new(&GuestConfig::default());
        drop(guest.devices.insert(1, guest_side));

        if let Ok(Some(ev)) = read_uhid_event(kernel_side.as_raw_fd()) {
            assert_eq!(ev.event_type(), UHID_CREATE2);
            let bytes = ev.as_bytes();
            let rd_size = u16::from_ne_bytes([bytes[4 + 256], bytes[4 + 257]]);
            let bus = u16::from_ne_bytes([bytes[4 + 258], bytes[4 + 259]]);
            let vendor = u32::from_ne_bytes([
                bytes[4 + 260],
                bytes[4 + 261],
                bytes[4 + 262],
                bytes[4 + 263],
            ]);
            let product = u32::from_ne_bytes([
                bytes[4 + 264],
                bytes[4 + 265],
                bytes[4 + 266],
                bytes[4 + 267],
            ]);
            assert_eq!(
                (bus, vendor, product),
                (BUS_USB, u32::from(VENDOR_ID), 0x0CE6)
            );
            assert_eq!(
                &bytes[4 + 276..4 + 276 + usize::from(rd_size)],
                SAMPLE_USB_HID_DESC
            );
        }

        if let Ok(bytes) = encode_host_msg(&HidHostMsg::Input(vec![0x01, 0x11, 0x22])) {
            assert!(guest.on_host_payload(1, &bytes).is_ok());
        }
        if let Ok(Some(ev)) = read_uhid_event(kernel_side.as_raw_fd()) {
            assert_eq!(ev.event_type(), UHID_INPUT2);
            assert_eq!(u16::from_ne_bytes([ev.as_bytes()[4], ev.as_bytes()[5]]), 3);
            assert_eq!(&ev.as_bytes()[6..9], &[0x01, 0x11, 0x22]);
        }

        if let Ok(bytes) = encode_host_msg(&HidHostMsg::GetReportReply {
            id: 55,
            err: 0,
            data: vec![0x05, 0x10, 0x20],
        }) {
            assert!(guest.on_host_payload(1, &bytes).is_ok());
        }
        if let Ok(Some(ev)) = read_uhid_event(kernel_side.as_raw_fd()) {
            assert_eq!(ev.event_type(), UHID_GET_REPORT_REPLY);
            let b = ev.as_bytes();
            let id = u32::from_ne_bytes([b[4], b[5], b[6], b[7]]);
            let err = u16::from_ne_bytes([b[8], b[9]]);
            let size = u16::from_ne_bytes([b[10], b[11]]);
            assert_eq!((id, err, size), (55, 0, 3));
            assert_eq!(&b[12..15], &[0x05, 0x10, 0x20]);
        }

        if let Ok(bytes) = encode_host_msg(&HidHostMsg::SetReportReply { id: 56, err: 0 }) {
            assert!(guest.on_host_payload(1, &bytes).is_ok());
        }
        if let Ok(Some(ev)) = read_uhid_event(kernel_side.as_raw_fd()) {
            assert_eq!(ev.event_type(), UHID_SET_REPORT_REPLY);
            let b = ev.as_bytes();
            assert_eq!(
                (
                    u32::from_ne_bytes([b[4], b[5], b[6], b[7]]),
                    u16::from_ne_bytes([b[8], b[9]])
                ),
                (56, 0)
            );
        }

        guest.remove_device(1);
        if let Ok(Some(ev)) = read_uhid_event(kernel_side.as_raw_fd()) {
            assert_eq!(ev.event_type(), UHID_DESTROY);
        }
    }

    #[test]
    fn uhid_guest_kernel_to_host_roundtrip() {
        let Ok((kernel_side, guest_side)) = unix_socketpair() else {
            panic!("socketpair failed");
        };
        let mut guest = Hid054cGuestModule::new(&GuestConfig::default());
        drop(guest.devices.insert(1, guest_side));

        assert!(write_all_fd(kernel_side.as_raw_fd(), &raw_kernel_start()).is_ok());
        assert!(
            write_all_fd(
                kernel_side.as_raw_fd(),
                &raw_kernel_output(UHID_OUTPUT_REPORT, &[0x02, 0x01, 0x02, 0x03]),
            )
            .is_ok()
        );
        assert!(
            write_all_fd(
                kernel_side.as_raw_fd(),
                &raw_kernel_get_report(55, 0x05, UHID_FEATURE_REPORT),
            )
            .is_ok()
        );
        assert!(
            write_all_fd(
                kernel_side.as_raw_fd(),
                &raw_kernel_set_report(56, 0x09, UHID_FEATURE_REPORT, &[0x09, 0xFF]),
            )
            .is_ok()
        );

        let payloads = guest.on_readable(1);
        assert!(payloads.is_ok());
        if let Ok(items) = payloads {
            assert_eq!(items.len(), 3);
            assert_eq!(
                decode_guest_msg(&items[0]).ok(),
                Some(HidGuestMsg::Output {
                    rtype: UHID_OUTPUT_REPORT,
                    data: vec![0x02, 0x01, 0x02, 0x03],
                })
            );
            assert_eq!(
                decode_guest_msg(&items[1]).ok(),
                Some(HidGuestMsg::GetReport {
                    id: 55,
                    rnum: 0x05,
                    rtype: UHID_FEATURE_REPORT,
                })
            );
            assert_eq!(
                decode_guest_msg(&items[2]).ok(),
                Some(HidGuestMsg::SetReport {
                    id: 56,
                    rnum: 0x09,
                    rtype: UHID_FEATURE_REPORT,
                    data: vec![0x09, 0xFF],
                })
            );
        }

        assert!(build_host_uhid_event(&HidHostMsg::SetReportReply { id: 1, err: 0 }).is_ok());
        assert!(matches!(
            decode_uhid_event(&crate::uapi::UhidEvent::destroy()),
            Ok(None)
        ));
    }
}
