// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io;
use std::os::fd::{AsFd, AsRawFd, OwnedFd, RawFd};
use std::path::PathBuf;

use controller_core::sys::{is_device_gone_error, read_fd};
use controller_core::{HostConfig, HostEvent, HostModule};

use crate::ff_host::{FdHostFfIo, HostFfIo, HostFfState};
use crate::host_probe::{
    is_missing_path_error, parse_event_node_index, probe_evdev_node, resolve_physical_key,
};
use crate::protocol::{
    EvdevDescriptor, EvdevEvent, decode_guest_msg, encode_descriptor, encode_events,
    is_allowed_event,
};
use crate::uapi::{
    EV_ABS, EV_KEY, EV_SYN, INPUT_EVENT_SIZE, SYN_DROPPED, SYN_REPORT, decode_input_event_bytes,
    query_abs_state, query_key_state,
};

pub const MODULE_ID: &str = "evdev";
pub const MODULE_PRIORITY: u32 = 10;
const EVDEV_READ_MAX_EVENTS: usize = 64;
const EVDEV_READ_BATCH: usize = INPUT_EVENT_SIZE * EVDEV_READ_MAX_EVENTS;

pub(crate) struct TrackedEvdev {
    pub(crate) node: String,
    pub(crate) fd: OwnedFd,
    pub(crate) descriptor: EvdevDescriptor,
    pub(crate) pending_syn: bool,
    pub(crate) ff: Option<HostFfState>,
    pub(crate) logged_payload_error: bool,
    pub(crate) logged_ff_error: bool,
}

impl Drop for TrackedEvdev {
    fn drop(&mut self) {
        if let Some(ref mut ff) = self.ff {
            let mut ff_io = FdHostFfIo(self.fd.as_fd());
            ff.erase_all(&mut ff_io);
        }
    }
}

pub struct EvdevHostModule {
    input_dir: PathBuf,
    sys_root: PathBuf,
    pub(crate) devices: BTreeMap<u32, TrackedEvdev>,
    pub(crate) nodes: HashSet<String>,
    logged_probe_errors: HashSet<String>,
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

    pub(crate) fn remove_tracked(&mut self, device_id: u32) {
        if let Some(tracked) = self.devices.remove(&device_id) {
            let removed = self.nodes.remove(&tracked.node);
            if !removed {
                eprintln!("evdev: node '{}' missing from tracked set", tracked.node);
            }
        }
    }

    fn list_event_nodes(&self) -> Option<Vec<(u32, String)>> {
        let entries = match fs::read_dir(&self.input_dir) {
            Ok(entries) => entries,
            Err(err) => {
                if !is_missing_path_error(&err) {
                    eprintln!(
                        "evdev: failed to read directory {}: {err}",
                        self.input_dir.display()
                    );
                }
                return None;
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
        Some(candidates)
    }
}

#[must_use]
pub(crate) fn filter_raw_events(
    raw_bytes: &[u8],
    mut pending_syn: bool,
) -> (Vec<EvdevEvent>, bool, bool) {
    let mut forwarded = Vec::new();
    for chunk in raw_bytes.as_chunks::<INPUT_EVENT_SIZE>().0 {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PayloadOutcome {
    Handled,
    DeviceGone,
}

pub(crate) fn apply_tracked_guest_payload<I: HostFfIo>(
    ff: Option<&mut HostFfState>,
    logged_payload_error: &mut bool,
    logged_ff_error: &mut bool,
    device_id: u32,
    payload: &[u8],
    ff_io: &mut I,
) -> PayloadOutcome {
    let msg = match decode_guest_msg(payload) {
        Ok(msg) => msg,
        Err(err) => {
            if !*logged_payload_error {
                *logged_payload_error = true;
                eprintln!("evdev: invalid guest payload for device {device_id}: {err}");
            }
            return PayloadOutcome::Handled;
        }
    };
    *logged_payload_error = false;
    let Some(ff) = ff else {
        return PayloadOutcome::Handled;
    };
    match ff.apply_msg(ff_io, msg) {
        Ok(()) => {
            *logged_ff_error = false;
            PayloadOutcome::Handled
        }
        Err(err) if is_device_gone_error(&err) => PayloadOutcome::DeviceGone,
        Err(err) => {
            if !*logged_ff_error {
                *logged_ff_error = true;
                eprintln!("evdev: force feedback failed for device {device_id}: {err}");
            }
            PayloadOutcome::Handled
        }
    }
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

        let Some(candidates) = self.list_event_nodes() else {
            return events;
        };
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
            let Some((fd, descriptor)) =
                probe_evdev_node(&self.input_dir, &node, &mut self.logged_probe_errors)
            else {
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
            let ff = descriptor.ff_effects_max.map(HostFfState::new);
            self.nodes.extend(std::iter::once(node.clone()));
            if let Some(replaced) = self.devices.insert(
                device_id,
                TrackedEvdev {
                    node,
                    fd,
                    descriptor,
                    pending_syn: false,
                    ff,
                    logged_payload_error: false,
                    logged_ff_error: false,
                },
            ) {
                drop(replaced);
            }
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

    fn on_guest_payload(&mut self, device_id: u32, payload: &[u8]) -> Vec<HostEvent> {
        let Some(tracked) = self.devices.get_mut(&device_id) else {
            return Vec::new();
        };
        let mut ff_io = FdHostFfIo(tracked.fd.as_fd());
        if apply_tracked_guest_payload(
            tracked.ff.as_mut(),
            &mut tracked.logged_payload_error,
            &mut tracked.logged_ff_error,
            device_id,
            payload,
            &mut ff_io,
        ) == PayloadOutcome::DeviceGone
        {
            self.remove_tracked(device_id);
            return vec![HostEvent::DeviceRemoved { device_id }];
        }
        Vec::new()
    }

    fn remove_device(&mut self, device_id: u32) {
        self.remove_tracked(device_id);
    }
}
