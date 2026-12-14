// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};

use controller_core::sys::{
    ENOTDIR, O_CLOEXEC, O_NONBLOCK, O_RDONLY, is_device_gone_error, open_fd, read_fd,
    truncate_utf8,
};
use controller_core::{HostConfig, HostEvent, HostModule};

use crate::protocol::{
    AbsAxisSpec, EvdevDescriptor, EvdevEvent, encode_descriptor, encode_events, is_allowed_event,
    is_gamepad_device,
};
use crate::uapi::{
    ALLOWED_ABS_CODES, ALLOWED_KEY_CODES, EV_ABS, EV_KEY, EV_SYN, MAX_DEVICE_NAME_BYTES,
    SYN_DROPPED, SYN_REPORT, decode_input_event_bytes, query_abs_bits, query_abs_state,
    query_ev_bits, query_input_id, query_key_bits, query_key_state, query_name,
};

pub const MODULE_ID: &str = "evdev";
pub const MODULE_PRIORITY: u32 = 10;
const EVDEV_READ_BATCH: usize = 24 * 64;

struct TrackedEvdev {
    node: String,
    fd: OwnedFd,
    descriptor: EvdevDescriptor,
    pending_syn: bool,
}

pub struct EvdevHostModule {
    input_dir: PathBuf,
    sys_root: PathBuf,
    devices: BTreeMap<u32, TrackedEvdev>,
    nodes: HashSet<String>,
    logged_probe_errors: HashSet<String>,
}

fn is_missing_path_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::NotFound || err.raw_os_error() == Some(ENOTDIR)
}

impl EvdevHostModule {
    #[must_use]
    pub fn new(cfg: &HostConfig) -> Self {
        Self {
            input_dir: cfg.dev_root.join("input"),
            sys_root: cfg.sys_root.clone(),
            devices: BTreeMap::new(),
            nodes: HashSet::new(),
            logged_probe_errors: HashSet::new(),
        }
    }

    fn log_probe_error(&mut self, node: &str, path: &Path, err: &io::Error) {
        if !is_missing_path_error(err) && self.logged_probe_errors.insert(node.to_owned()) {
            eprintln!("evdev: unable to probe {}: {err}", path.display());
        }
    }

    fn probe_node(&mut self, node: &str) -> Option<(OwnedFd, EvdevDescriptor)> {
        let path = self.input_dir.join(node);
        let fd = match open_fd(&path, O_RDONLY | O_NONBLOCK | O_CLOEXEC, 0) {
            Ok(fd) => fd,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        let ev_bits = match query_ev_bits(fd.as_raw_fd()) {
            Ok(bits) => bits,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        if !ev_bits.contains(&EV_KEY) || !ev_bits.contains(&EV_ABS) {
            return None;
        }
        let key_bits = match query_key_bits(fd.as_raw_fd()) {
            Ok(bits) => bits,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        let abs_bits = match query_abs_bits(fd.as_raw_fd()) {
            Ok(bits) => bits,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        if !is_gamepad_device(&key_bits, &abs_bits) {
            return None;
        }
        let input_id = match query_input_id(fd.as_raw_fd()) {
            Ok(id) => id,
            Err(err) => {
                self.log_probe_error(node, &path, &err);
                return None;
            }
        };
        let name = match query_name(fd.as_raw_fd()) {
            Ok(name) if !name.is_empty() => name,
            Ok(_) => truncate_utf8(node, MAX_DEVICE_NAME_BYTES),
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!("evdev: failed to query name for {node}: {err}");
                }
                truncate_utf8(node, MAX_DEVICE_NAME_BYTES)
            }
        };
        let key_codes: Vec<u16> = ALLOWED_KEY_CODES
            .iter()
            .copied()
            .filter(|code| key_bits.contains(code))
            .collect();
        let mut abs_axes = Vec::new();
        for &code in &ALLOWED_ABS_CODES {
            if abs_bits.contains(&code) {
                let info = match query_abs_state(fd.as_raw_fd(), code) {
                    Ok(info) => info,
                    Err(err) => {
                        self.log_probe_error(node, &path, &err);
                        return None;
                    }
                };
                abs_axes.push(AbsAxisSpec {
                    code,
                    value: info.value,
                    minimum: info.minimum,
                    maximum: info.maximum,
                    fuzz: info.fuzz,
                    flat: info.flat,
                    resolution: info.resolution,
                });
            }
        }
        self.logged_probe_errors.retain(|n| n != node);
        let descriptor = EvdevDescriptor {
            bustype: input_id.bustype,
            vendor: input_id.vendor,
            product: input_id.product,
            version: input_id.version,
            name,
            key_codes,
            abs_axes,
        };
        Some((fd, descriptor))
    }

    fn remove_tracked(&mut self, device_id: u32) {
        if let Some(tracked) = self.devices.remove(&device_id) {
            let removed = self.nodes.remove(&tracked.node);
            if !removed {
                eprintln!("evdev: node '{}' missing from tracked set", tracked.node);
            }
        }
    }
}

#[must_use]
pub(crate) fn parse_event_node_index(name: &str) -> Option<u32> {
    let suffix = name.strip_prefix("event")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<u32>().ok()
}

#[must_use]
fn resolve_physical_key(sys_root: &Path, node: &str) -> Option<String> {
    let base = sys_root.join("class/input").join(node);
    let parent_link = base.join("device/device");
    match fs::canonicalize(&parent_link) {
        Ok(path) => return Some(path.to_string_lossy().into_owned()),
        Err(err) if !is_missing_path_error(&err) => {
            eprintln!(
                "evdev: failed to resolve physical key {}: {err}",
                parent_link.display()
            );
        }
        Err(_) => {}
    }
    let device_link = base.join("device");
    match fs::canonicalize(&device_link) {
        Ok(path) => Some(path.to_string_lossy().into_owned()),
        Err(err) => {
            if !is_missing_path_error(&err) {
                eprintln!(
                    "evdev: failed to resolve physical key {}: {err}",
                    device_link.display()
                );
            }
            None
        }
    }
}

#[must_use]
pub(crate) fn filter_raw_events(
    raw_bytes: &[u8],
    mut pending_syn: bool,
) -> (Vec<EvdevEvent>, bool, bool) {
    let mut forwarded = Vec::new();
    for chunk in raw_bytes.as_chunks::<24>().0 {
        let (ev_type, code, value) = decode_input_event_bytes(chunk);
        if ev_type == EV_SYN {
            if code == SYN_DROPPED {
                return (Vec::new(), false, true);
            }
            if code == SYN_REPORT && pending_syn {
                forwarded.push(EvdevEvent {
                    ev_type: EV_SYN,
                    code: SYN_REPORT,
                    value: 0,
                });
                pending_syn = false;
            }
        } else if is_allowed_event(ev_type, code) {
            forwarded.push(EvdevEvent {
                ev_type,
                code,
                value,
            });
            pending_syn = true;
        }
    }
    (forwarded, pending_syn, false)
}

#[must_use]
pub(crate) fn build_resync_events_from_state(
    descriptor: &EvdevDescriptor,
    pressed: &BTreeSet<u16>,
    axis_values: &BTreeMap<u16, i32>,
) -> Vec<EvdevEvent> {
    let mut events = Vec::with_capacity(descriptor.key_codes.len() + descriptor.abs_axes.len() + 1);
    for &code in &descriptor.key_codes {
        events.push(EvdevEvent {
            ev_type: EV_KEY,
            code,
            value: i32::from(pressed.contains(&code)),
        });
    }
    for axis in &descriptor.abs_axes {
        let value = axis_values.get(&axis.code).copied().unwrap_or(axis.value);
        events.push(EvdevEvent {
            ev_type: EV_ABS,
            code: axis.code,
            value,
        });
    }
    events.push(EvdevEvent {
        ev_type: EV_SYN,
        code: SYN_REPORT,
        value: 0,
    });
    events
}

fn build_resync_events(fd: RawFd, descriptor: &EvdevDescriptor) -> io::Result<Vec<EvdevEvent>> {
    let pressed = query_key_state(fd)?;
    let mut axis_values = BTreeMap::new();
    for axis in &descriptor.abs_axes {
        let info = query_abs_state(fd, axis.code)?;
        axis_values.extend(std::iter::once((axis.code, info.value)));
    }
    Ok(build_resync_events_from_state(
        descriptor,
        &pressed,
        &axis_values,
    ))
}

fn build_initial_key_events(
    fd: RawFd,
    node: &str,
    descriptor: &EvdevDescriptor,
) -> Vec<EvdevEvent> {
    let pressed = match query_key_state(fd) {
        Ok(pressed) => pressed,
        Err(err) => {
            if !is_missing_path_error(&err) {
                eprintln!("evdev: failed to query initial key state for {node}: {err}");
            }
            return Vec::new();
        }
    };
    let mut events = Vec::new();
    for &code in &descriptor.key_codes {
        if pressed.contains(&code) {
            events.push(EvdevEvent {
                ev_type: EV_KEY,
                code,
                value: 1,
            });
        }
    }
    if !events.is_empty() {
        events.push(EvdevEvent {
            ev_type: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        });
    }
    events
}

impl HostModule for EvdevHostModule {
    fn id(&self) -> &'static str {
        MODULE_ID
    }

    fn priority(&self) -> u32 {
        MODULE_PRIORITY
    }

    fn watch_dirs(&self) -> Vec<PathBuf> {
        vec![self.input_dir.clone()]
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
            .filter(|(_, tracked)| !self.input_dir.join(&tracked.node).exists())
            .map(|(&id, _)| id)
            .collect();
        for id in gone_ids {
            self.remove_tracked(id);
            events.push(HostEvent::DeviceRemoved { device_id: id });
        }

        let entries = match fs::read_dir(&self.input_dir) {
            Ok(entries) => entries,
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!(
                        "evdev: failed to read directory {}: {err}",
                        self.input_dir.display()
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
                        && let Some(index) = parse_event_node_index(name)
                    {
                        candidates.push((index, name.to_owned()));
                    }
                }
                Err(err) => {
                    if !is_missing_path_error(&err) {
                        eprintln!(
                            "evdev: failed to read entry in {}: {err}",
                            self.input_dir.display()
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
            let Some((fd, descriptor)) = self.probe_node(&node) else {
                continue;
            };
            let encoded = match encode_descriptor(&descriptor) {
                Ok(encoded) => encoded,
                Err(err) => {
                    eprintln!("evdev: invalid descriptor for {node}: {err}");
                    continue;
                }
            };
            let device_id = alloc_id();
            let raw_fd = fd.as_raw_fd();
            let initial_events = build_initial_key_events(raw_fd, &node, &descriptor);
            self.nodes.extend(std::iter::once(node.clone()));
            let replaced = self.devices.insert(
                device_id,
                TrackedEvdev {
                    node,
                    fd,
                    descriptor,
                    pending_syn: false,
                },
            );
            drop(replaced);
            events.push(HostEvent::DeviceAdded {
                device_id,
                fd: raw_fd,
                physical_key,
                descriptor: encoded,
            });
            if !initial_events.is_empty() {
                match encode_events(&initial_events) {
                    Ok(payload) => events.push(HostEvent::Payload { device_id, payload }),
                    Err(err) => {
                        eprintln!("evdev: failed to encode initial events for {device_id}: {err}");
                    }
                }
            }
        }

        events
    }

    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent> {
        let Some((raw_fd, pending_syn)) = self
            .devices
            .get(&device_id)
            .map(|t| (t.fd.as_raw_fd(), t.pending_syn))
        else {
            return Vec::new();
        };

        let mut buf = [0u8; EVDEV_READ_BATCH];
        let count = match read_fd(raw_fd, &mut buf) {
            Ok(0) => {
                self.remove_tracked(device_id);
                return vec![HostEvent::DeviceRemoved { device_id }];
            }
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Vec::new(),
            Err(err) => {
                if !is_device_gone_error(&err) {
                    eprintln!("evdev: read failed on device {device_id}: {err}");
                }
                self.remove_tracked(device_id);
                return vec![HostEvent::DeviceRemoved { device_id }];
            }
        };

        let (mut events, next_pending_syn, dropped) = filter_raw_events(&buf[..count], pending_syn);
        if let Some(tracked) = self.devices.get_mut(&device_id) {
            tracked.pending_syn = next_pending_syn;
        }

        if dropped {
            let resync = self
                .devices
                .get(&device_id)
                .map(|tracked| build_resync_events(tracked.fd.as_raw_fd(), &tracked.descriptor));
            match resync {
                Some(Ok(resync_events)) => {
                    events = resync_events;
                }
                Some(Err(err)) => {
                    if !is_device_gone_error(&err) {
                        eprintln!("evdev: resync failed on device {device_id}: {err}");
                    }
                    self.remove_tracked(device_id);
                    return vec![HostEvent::DeviceRemoved { device_id }];
                }
                None => return Vec::new(),
            }
        }

        if events.is_empty() {
            return Vec::new();
        }
        match encode_events(&events) {
            Ok(payload) => vec![HostEvent::Payload { device_id, payload }],
            Err(err) => {
                eprintln!("evdev: failed to encode events for device {device_id}: {err}");
                Vec::new()
            }
        }
    }

    fn on_guest_payload(&mut self, _device_id: u32, _payload: &[u8]) -> Vec<HostEvent> {
        Vec::new()
    }

    fn remove_device(&mut self, device_id: u32) {
        self.remove_tracked(device_id);
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use controller_core::sys::fill_random;

    use super::resolve_physical_key;

    #[test]
    fn evdev_resolves_canonical_sysfs_physical_key() {
        let mut nonce = [0u8; 8];
        assert!(fill_random(&mut nonce).is_ok());
        let mut hex = String::with_capacity(16);
        for b in nonce {
            assert!(write!(hex, "{b:02x}").is_ok());
        }
        let root = std::env::temp_dir().join(format!("uvr-evdev-physkey-{hex}"));
        let hid_dev = root.join("devices/pci0/usb1/0003:054C:0CE6.0001");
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
}
