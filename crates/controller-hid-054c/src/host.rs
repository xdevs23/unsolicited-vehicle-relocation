// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::{Path, PathBuf};

use controller_core::sys::{
    EIO, EIO_U16, ENOTDIR, EOPNOTSUPP_U16, O_CLOEXEC, O_NONBLOCK, O_RDWR, is_device_gone_error,
    open_fd, read_fd, write_fd,
};
use controller_core::{HostConfig, HostEvent, HostModule};

use crate::hid_desc::{
    DEFAULT_FEATURE_REPORT_BYTES, feature_report_len, parse_feature_report_sizes,
};
use crate::protocol::{
    HidDescriptor, HidGuestMsg, HidHostMsg, decode_guest_msg, encode_descriptor, encode_host_msg,
};
use crate::uapi::{
    UHID_DATA_MAX, UHID_FEATURE_REPORT, UHID_OUTPUT_REPORT, get_feature_report,
    is_supported_device, query_devinfo, query_raw_name, query_raw_phys, query_raw_uniq,
    query_report_descriptor,
};

pub const MODULE_ID: &str = "hid-054c";
pub const MODULE_PRIORITY: u32 = 100;
const MAX_READS_PER_WAKE: usize = 32;

const ALLOWED_OUTPUT_REPORT_IDS: [u8; 4] = [0x02, 0x31, 0x05, 0x11];
const ALLOWED_FEATURE_GET_REPORT_IDS: [u8; 7] = [0x02, 0x05, 0x09, 0x12, 0x20, 0x81, 0xA3];

#[must_use]
fn is_allowed_output_report(rtype: u8, data: &[u8]) -> bool {
    rtype == UHID_OUTPUT_REPORT
        && data
            .first()
            .is_some_and(|report_id| ALLOWED_OUTPUT_REPORT_IDS.contains(report_id))
}

#[must_use]
fn is_allowed_get_report(rtype: u8, rnum: u8) -> bool {
    rtype == UHID_FEATURE_REPORT && ALLOWED_FEATURE_GET_REPORT_IDS.contains(&rnum)
}

#[must_use]
fn is_allowed_set_report(rtype: u8, rnum: u8, data: &[u8]) -> bool {
    if rtype != UHID_OUTPUT_REPORT {
        return false;
    }
    let Some(&report_id) = data.first() else {
        return false;
    };
    ALLOWED_OUTPUT_REPORT_IDS.contains(&report_id) && (rnum == 0 || rnum == report_id)
}

fn is_missing_path_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::NotFound || err.raw_os_error() == Some(ENOTDIR)
}

struct TrackedHidraw {
    node: String,
    fd: OwnedFd,
    feature_sizes: BTreeMap<u8, usize>,
    logged_disallowed_outputs: HashSet<(u8, Option<u8>)>,
}

pub struct Hid054cHostModule {
    dev_root: PathBuf,
    sys_root: PathBuf,
    devices: BTreeMap<u32, TrackedHidraw>,
    nodes: HashSet<String>,
    logged_probe_errors: HashSet<String>,
}

impl Hid054cHostModule {
    #[must_use]
    pub fn new(cfg: &HostConfig) -> Self {
        Self {
            dev_root: cfg.dev_root.clone(),
            sys_root: cfg.sys_root.clone(),
            devices: BTreeMap::new(),
            nodes: HashSet::new(),
            logged_probe_errors: HashSet::new(),
        }
    }

    fn log_probe_error(&mut self, node: &str, path: &Path, err: &io::Error) {
        if !is_missing_path_error(err) && self.logged_probe_errors.insert(node.to_owned()) {
            eprintln!("hid-054c: unable to probe {}: {err}", path.display());
        }
    }

    fn probe_node(&mut self, node: &str) -> Option<(OwnedFd, HidDescriptor, BTreeMap<u8, usize>)> {
        let path = self.dev_root.join(node);
        let fd = match open_fd(&path, O_RDWR | O_NONBLOCK | O_CLOEXEC, 0) {
            Ok(fd) => fd,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        let (bustype, vendor, product) = match query_devinfo(fd.as_raw_fd()) {
            Ok(info) => info,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        if !is_supported_device(bustype, vendor, product) {
            return None;
        }
        let report_descriptor = match query_report_descriptor(fd.as_raw_fd()) {
            Ok(rd) => rd,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        self.logged_probe_errors.retain(|n| n != node);
        let feature_sizes = parse_feature_report_sizes(&report_descriptor);
        let name = match query_raw_name(fd.as_raw_fd()) {
            Ok(name) if !name.is_empty() => name,
            Ok(_) => node.to_owned(),
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!("hid-054c: failed to query name for {node}: {err}");
                }
                node.to_owned()
            }
        };
        let phys = match query_raw_phys(fd.as_raw_fd()) {
            Ok(phys) => phys,
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!("hid-054c: failed to query phys for {node}: {err}");
                }
                String::new()
            }
        };
        let uniq = match query_raw_uniq(fd.as_raw_fd()) {
            Ok(uniq) => uniq,
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!("hid-054c: failed to query uniq for {node}: {err}");
                }
                String::new()
            }
        };

        let descriptor = HidDescriptor {
            bustype,
            vendor,
            product,
            version: 0,
            country: 0,
            name,
            phys,
            uniq,
            report_descriptor,
        };
        Some((fd, descriptor, feature_sizes))
    }

    fn remove_tracked(&mut self, device_id: u32) {
        if let Some(tracked) = self.devices.remove(&device_id) {
            let removed = self.nodes.remove(&tracked.node);
            if !removed {
                eprintln!("hid-054c: node '{}' missing from tracked set", tracked.node);
            }
        }
    }

    fn handle_guest_output(
        &mut self,
        device_id: u32,
        fd: i32,
        rtype: u8,
        data: &[u8],
    ) -> Vec<HostEvent> {
        if !is_allowed_output_report(rtype, data) {
            let key = (rtype, data.first().copied());
            if let Some(tracked) = self.devices.get_mut(&device_id)
                && tracked.logged_disallowed_outputs.insert(key)
            {
                eprintln!(
                    "hid-054c: rejected disallowed output report (rtype={rtype}, id={:?}) for device {device_id}",
                    key.1
                );
            }
            return Vec::new();
        }
        if let Err(err) = write_fd(fd, data)
            && err.kind() != io::ErrorKind::WouldBlock
        {
            if is_device_gone_error(&err) {
                self.remove_tracked(device_id);
                return vec![HostEvent::DeviceRemoved { device_id }];
            }
            eprintln!("hid-054c: output write failed on device {device_id}: {err}");
        }
        Vec::new()
    }

    fn handle_guest_get_report(
        &mut self,
        device_id: u32,
        fd: i32,
        id: u32,
        rnum: u8,
        rtype: u8,
    ) -> Vec<HostEvent> {
        if !is_allowed_get_report(rtype, rnum) {
            return encode_host_payload(
                device_id,
                &HidHostMsg::GetReportReply {
                    id,
                    err: EOPNOTSUPP_U16,
                    data: Vec::new(),
                },
            );
        }
        let expected = self
            .devices
            .get(&device_id)
            .map_or(DEFAULT_FEATURE_REPORT_BYTES, |t| {
                feature_report_len(&t.feature_sizes, rnum)
            });
        match get_feature_report(fd, rnum, expected) {
            Ok(data) => {
                encode_host_payload(device_id, &HidHostMsg::GetReportReply { id, err: 0, data })
            }
            Err(err) => {
                let gone = is_device_gone_error(&err);
                let mut out = encode_host_payload(
                    device_id,
                    &HidHostMsg::GetReportReply {
                        id,
                        err: errno_to_u16(&err),
                        data: Vec::new(),
                    },
                );
                if gone {
                    self.remove_tracked(device_id);
                    out.push(HostEvent::DeviceRemoved { device_id });
                }
                out
            }
        }
    }

    fn handle_guest_set_report(
        &mut self,
        device_id: u32,
        fd: i32,
        id: u32,
        rnum: u8,
        rtype: u8,
        data: &[u8],
    ) -> Vec<HostEvent> {
        if !is_allowed_set_report(rtype, rnum, data) {
            return encode_host_payload(
                device_id,
                &HidHostMsg::SetReportReply {
                    id,
                    err: EOPNOTSUPP_U16,
                },
            );
        }
        match write_fd(fd, data) {
            Ok(_) => encode_host_payload(device_id, &HidHostMsg::SetReportReply { id, err: 0 }),
            Err(err) => {
                let gone = is_device_gone_error(&err);
                let mut out = encode_host_payload(
                    device_id,
                    &HidHostMsg::SetReportReply {
                        id,
                        err: errno_to_u16(&err),
                    },
                );
                if gone {
                    self.remove_tracked(device_id);
                    out.push(HostEvent::DeviceRemoved { device_id });
                }
                out
            }
        }
    }
}

#[must_use]
pub(crate) fn parse_hidraw_node_index(name: &str) -> Option<u32> {
    let suffix = name.strip_prefix("hidraw")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<u32>().ok()
}

#[must_use]
fn resolve_physical_key(sys_root: &Path, node: &str) -> Option<String> {
    let link = sys_root.join("class/hidraw").join(node).join("device");
    match fs::canonicalize(&link) {
        Ok(path) => Some(path.to_string_lossy().into_owned()),
        Err(err) => {
            if !is_missing_path_error(&err) {
                eprintln!(
                    "hid-054c: failed to resolve physical key {}: {err}",
                    link.display()
                );
            }
            None
        }
    }
}

fn errno_to_u16(err: &io::Error) -> u16 {
    let raw = err.raw_os_error().unwrap_or(EIO);
    u16::try_from(raw).unwrap_or(EIO_U16)
}

fn encode_host_payload(device_id: u32, msg: &HidHostMsg) -> Vec<HostEvent> {
    match encode_host_msg(msg) {
        Ok(payload) => vec![HostEvent::Payload { device_id, payload }],
        Err(err) => {
            eprintln!("hid-054c: failed to encode reply for device {device_id}: {err}");
            Vec::new()
        }
    }
}

impl HostModule for Hid054cHostModule {
    fn id(&self) -> &'static str {
        MODULE_ID
    }

    fn priority(&self) -> u32 {
        MODULE_PRIORITY
    }

    fn watch_dirs(&self) -> Vec<PathBuf> {
        vec![self.dev_root.clone()]
    }

    fn sync_devices(
        &mut self,
        claimed_keys: &HashSet<String>,
        alloc_id: &mut dyn FnMut() -> u32,
    ) -> Vec<HostEvent> {
        let mut events = Vec::new();

        let gone_ids: Vec<u32> = self
            .devices
            .iter()
            .filter(|(_, tracked)| !self.dev_root.join(&tracked.node).exists())
            .map(|(&id, _)| id)
            .collect();
        for id in gone_ids {
            self.remove_tracked(id);
            events.push(HostEvent::DeviceRemoved { device_id: id });
        }

        let entries = match fs::read_dir(&self.dev_root) {
            Ok(entries) => entries,
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!(
                        "hid-054c: failed to read directory {}: {err}",
                        self.dev_root.display()
                    );
                }
                return events;
            }
        };
        let mut candidates: Vec<(u32, String)> = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) => {
                    if let Some(name) = entry.file_name().to_str()
                        && let Some(index) = parse_hidraw_node_index(name)
                    {
                        candidates.push((index, name.to_owned()));
                    }
                }
                Err(err) => {
                    if !is_missing_path_error(&err) {
                        eprintln!(
                            "hid-054c: failed to read entry in {}: {err}",
                            self.dev_root.display()
                        );
                    }
                }
            }
        }
        candidates.sort_by_key(|(idx, _)| *idx);
        let present: HashSet<&str> = candidates.iter().map(|(_, n)| n.as_str()).collect();
        self.logged_probe_errors
            .retain(|node| present.contains(node.as_str()));

        for (_, node) in candidates {
            if self.nodes.contains(&node) {
                continue;
            }
            let physical_key = resolve_physical_key(&self.sys_root, &node);
            if let Some(ref key) = physical_key
                && claimed_keys.contains(key)
            {
                continue;
            }
            let Some((fd, descriptor, feature_sizes)) = self.probe_node(&node) else {
                continue;
            };
            let encoded = match encode_descriptor(&descriptor) {
                Ok(encoded) => encoded,
                Err(err) => {
                    eprintln!("hid-054c: invalid descriptor for {node}: {err}");
                    continue;
                }
            };
            let device_id = alloc_id();
            let raw_fd = fd.as_raw_fd();
            self.nodes.extend(std::iter::once(node.clone()));
            let replaced = self.devices.insert(
                device_id,
                TrackedHidraw {
                    node,
                    fd,
                    feature_sizes,
                    logged_disallowed_outputs: HashSet::new(),
                },
            );
            drop(replaced);
            events.push(HostEvent::DeviceAdded {
                device_id,
                fd: raw_fd,
                physical_key,
                descriptor: encoded,
            });
        }

        events
    }

    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent> {
        let Some(fd) = self.devices.get(&device_id).map(|t| t.fd.as_raw_fd()) else {
            return Vec::new();
        };

        let mut events = Vec::new();
        let mut buf = [0u8; UHID_DATA_MAX];
        for _ in 0..MAX_READS_PER_WAKE {
            match read_fd(fd, &mut buf) {
                Ok(0) => {
                    self.remove_tracked(device_id);
                    events.push(HostEvent::DeviceRemoved { device_id });
                    break;
                }
                Ok(count) => {
                    let msg = HidHostMsg::Input(buf[..count].to_vec());
                    match encode_host_msg(&msg) {
                        Ok(payload) => events.push(HostEvent::Payload { device_id, payload }),
                        Err(err) => {
                            eprintln!(
                                "hid-054c: failed to encode input for device {device_id}: {err}"
                            );
                        }
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => {
                    if !is_device_gone_error(&err) {
                        eprintln!("hid-054c: read failed on device {device_id}: {err}");
                    }
                    self.remove_tracked(device_id);
                    events.push(HostEvent::DeviceRemoved { device_id });
                    break;
                }
            }
        }
        events
    }

    fn on_guest_payload(&mut self, device_id: u32, payload: &[u8]) -> Vec<HostEvent> {
        let msg = match decode_guest_msg(payload) {
            Ok(msg) => msg,
            Err(err) => {
                eprintln!("hid-054c: malformed guest payload for device {device_id}: {err}");
                return Vec::new();
            }
        };
        let Some(fd) = self.devices.get(&device_id).map(|t| t.fd.as_raw_fd()) else {
            return Vec::new();
        };

        match msg {
            HidGuestMsg::Output { rtype, data } => {
                self.handle_guest_output(device_id, fd, rtype, &data)
            }
            HidGuestMsg::GetReport { id, rnum, rtype } => {
                self.handle_guest_get_report(device_id, fd, id, rnum, rtype)
            }
            HidGuestMsg::SetReport {
                id,
                rnum,
                rtype,
                data,
            } => self.handle_guest_set_report(device_id, fd, id, rnum, rtype, &data),
        }
    }

    fn remove_device(&mut self, device_id: u32) {
        self.remove_tracked(device_id);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::fmt::Write as _;
    use std::fs;
    use std::io;
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use controller_core::sys::{EOPNOTSUPP_U16, fill_random, read_fd, set_nonblocking};
    use controller_core::{HostConfig, HostEvent, HostModule};

    use super::{
        Hid054cHostModule, TrackedHidraw, is_allowed_get_report, is_allowed_output_report,
        is_allowed_set_report, resolve_physical_key,
    };
    use crate::protocol::{HidGuestMsg, HidHostMsg, decode_host_msg, encode_guest_msg};
    use crate::uapi::{UHID_FEATURE_REPORT, UHID_OUTPUT_REPORT};

    const UHID_INPUT_REPORT: u8 = 2;

    fn pipe_nonblocking() -> io::Result<(OwnedFd, OwnedFd)> {
        let (read_end, write_end) = io::pipe()?;
        let read_fd = OwnedFd::from(read_end);
        let write_fd = OwnedFd::from(write_end);
        set_nonblocking(read_fd.as_raw_fd(), true)?;
        set_nonblocking(write_fd.as_raw_fd(), true)?;
        Ok((read_fd, write_fd))
    }

    #[test]
    fn hidraw_resolves_canonical_sysfs_physical_key() {
        let mut nonce = [0u8; 8];
        assert!(fill_random(&mut nonce).is_ok());
        let mut hex = String::with_capacity(16);
        for b in nonce {
            assert!(write!(hex, "{b:02x}").is_ok());
        }
        let root = std::env::temp_dir().join(format!("uvr-hid-physkey-{hex}"));
        let hid_dev = root.join("devices/pci0/usb1/0003:054C:0CE6.0001");
        let hidraw_class = root.join("class/hidraw/hidraw3");
        assert!(fs::create_dir_all(&hid_dev).is_ok());
        assert!(fs::create_dir_all(&hidraw_class).is_ok());
        assert!(symlink(&hid_dev, hidraw_class.join("device")).is_ok());

        let key = resolve_physical_key(&root, "hidraw3");
        let expected: Option<PathBuf> = fs::canonicalize(&hid_dev).ok();
        assert!(key.is_some());
        assert_eq!(
            key.as_deref(),
            expected.as_ref().map(|p| p.to_string_lossy()).as_deref()
        );
        assert!(resolve_physical_key(&root, "hidraw99").is_none());
        assert!(fs::remove_dir_all(&root).is_ok());
    }

    #[test]
    fn hid_report_allowlist_predicates() {
        for id in [0x02u8, 0x31, 0x05, 0x11] {
            assert!(is_allowed_output_report(UHID_OUTPUT_REPORT, &[id, 0x01]));
            assert!(is_allowed_set_report(UHID_OUTPUT_REPORT, id, &[id, 0x01]));
            assert!(is_allowed_set_report(UHID_OUTPUT_REPORT, 0, &[id, 0x01]));
            assert!(!is_allowed_output_report(UHID_FEATURE_REPORT, &[id, 0x01]));
            assert!(!is_allowed_set_report(UHID_FEATURE_REPORT, id, &[id, 0x01]));
        }
        assert!(!is_allowed_output_report(UHID_OUTPUT_REPORT, &[]));
        assert!(!is_allowed_output_report(UHID_OUTPUT_REPORT, &[0x99, 0x01]));
        assert!(!is_allowed_output_report(UHID_INPUT_REPORT, &[0x02, 0x01]));
        assert!(!is_allowed_set_report(
            UHID_OUTPUT_REPORT,
            0x02,
            &[0x31, 0x01]
        ));
        assert!(!is_allowed_set_report(
            UHID_OUTPUT_REPORT,
            0x99,
            &[0x99, 0x01]
        ));

        for id in [0x02u8, 0x05, 0x09, 0x12, 0x20, 0x81, 0xA3] {
            assert!(is_allowed_get_report(UHID_FEATURE_REPORT, id));
            assert!(!is_allowed_get_report(UHID_OUTPUT_REPORT, id));
        }
        assert!(!is_allowed_get_report(UHID_FEATURE_REPORT, 0x00));
        assert!(!is_allowed_get_report(UHID_FEATURE_REPORT, 0x08));
        assert!(!is_allowed_get_report(UHID_FEATURE_REPORT, 0xFF));
    }

    fn pipe_backed_host_module() -> (std::os::fd::OwnedFd, Hid054cHostModule) {
        let Ok((read_end, write_end)) = pipe_nonblocking() else {
            panic!("pipe failed");
        };
        let mut module = Hid054cHostModule::new(&HostConfig::default());
        module.nodes.extend(std::iter::once("hidraw0".to_owned()));
        let replaced = module.devices.insert(
            1,
            TrackedHidraw {
                node: "hidraw0".to_owned(),
                fd: write_end,
                feature_sizes: BTreeMap::new(),
                logged_disallowed_outputs: HashSet::new(),
            },
        );
        drop(replaced);
        (read_end, module)
    }

    fn assert_single_host_reply(events: &[HostEvent], expected: &HidHostMsg) {
        assert_eq!(events.len(), 1);
        if let HostEvent::Payload { device_id, payload } = &events[0] {
            assert_eq!(*device_id, 1);
            assert_eq!(decode_host_msg(payload).ok().as_ref(), Some(expected));
        } else {
            panic!("expected payload reply");
        }
    }

    #[test]
    fn host_module_enforces_output_allowlist() {
        let (read_end, mut module) = pipe_backed_host_module();
        for disallowed in [
            HidGuestMsg::Output {
                rtype: UHID_OUTPUT_REPORT,
                data: vec![0x99, 0x01, 0x02],
            },
            HidGuestMsg::Output {
                rtype: UHID_FEATURE_REPORT,
                data: vec![0x02, 0x01],
            },
            HidGuestMsg::Output {
                rtype: UHID_OUTPUT_REPORT,
                data: Vec::new(),
            },
        ] {
            if let Ok(bytes) = encode_guest_msg(&disallowed) {
                assert_eq!(module.on_guest_payload(1, &bytes), Vec::new());
            }
        }
        let mut probe = [0u8; 64];
        assert!(matches!(
            read_fd(read_end.as_raw_fd(), &mut probe),
            Err(ref err) if err.kind() == io::ErrorKind::WouldBlock
        ));

        let allowed_out = encode_guest_msg(&HidGuestMsg::Output {
            rtype: UHID_OUTPUT_REPORT,
            data: vec![0x02, 0x10, 0x20],
        });
        assert!(allowed_out.is_ok());
        if let Ok(bytes) = allowed_out {
            assert_eq!(module.on_guest_payload(1, &bytes), Vec::new());
        }
        assert_eq!(read_fd(read_end.as_raw_fd(), &mut probe).ok(), Some(3));
        assert_eq!(&probe[..3], &[0x02, 0x10, 0x20]);
    }

    #[test]
    fn host_module_enforces_get_and_set_report_allowlists() {
        let (read_end, mut module) = pipe_backed_host_module();
        for (id, rnum, rtype) in [
            (10u32, 0xFEu8, UHID_FEATURE_REPORT),
            (11, 0x05, UHID_OUTPUT_REPORT),
        ] {
            if let Ok(bytes) = encode_guest_msg(&HidGuestMsg::GetReport { id, rnum, rtype }) {
                let events = module.on_guest_payload(1, &bytes);
                assert_single_host_reply(
                    &events,
                    &HidHostMsg::GetReportReply {
                        id,
                        err: EOPNOTSUPP_U16,
                        data: Vec::new(),
                    },
                );
            }
        }

        for (id, rnum, rtype, data) in [
            (20u32, 0x05u8, UHID_FEATURE_REPORT, vec![0x05, 0x01]),
            (21, 0x02, UHID_FEATURE_REPORT, vec![0x02, 0x01]),
            (22, 0x99, UHID_OUTPUT_REPORT, vec![0x99, 0x01]),
            (23, 0x02, UHID_OUTPUT_REPORT, vec![0x31, 0x01]),
        ] {
            if let Ok(bytes) = encode_guest_msg(&HidGuestMsg::SetReport {
                id,
                rnum,
                rtype,
                data,
            }) {
                let events = module.on_guest_payload(1, &bytes);
                assert_single_host_reply(
                    &events,
                    &HidHostMsg::SetReportReply {
                        id,
                        err: EOPNOTSUPP_U16,
                    },
                );
            }
        }
        let mut probe = [0u8; 64];
        assert!(matches!(
            read_fd(read_end.as_raw_fd(), &mut probe),
            Err(ref err) if err.kind() == io::ErrorKind::WouldBlock
        ));

        if let Ok(bytes) = encode_guest_msg(&HidGuestMsg::SetReport {
            id: 24,
            rnum: 0x31,
            rtype: UHID_OUTPUT_REPORT,
            data: vec![0x31, 0xAA, 0xBB],
        }) {
            let events = module.on_guest_payload(1, &bytes);
            assert_single_host_reply(&events, &HidHostMsg::SetReportReply { id: 24, err: 0 });
        }
        assert_eq!(read_fd(read_end.as_raw_fd(), &mut probe).ok(), Some(3));
        assert_eq!(&probe[..3], &[0x31, 0xAA, 0xBB]);
    }
}
