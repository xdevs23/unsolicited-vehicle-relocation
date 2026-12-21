// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use uvr_actor::ConsistentCell;

use crate::module::{HostEvent, HostModule};
use crate::sys::read_fd;

use super::{pipe_nonblocking, push_log};

pub(super) struct MockHostModule {
    pub(super) id: &'static str,
    pub(super) priority: u32,
    pub(super) watch_dir: PathBuf,
    pub(super) marker_file: String,
    pub(super) physical_key: String,
    pub(super) active: Option<(u32, OwnedFd, OwnedFd)>,
    pub(super) synced: Arc<AtomicBool>,
    pub(super) removed_log: ConsistentCell<Vec<(&'static str, u32)>>,
    pub(super) guest_payloads: ConsistentCell<Vec<Vec<u8>>>,
}

impl HostModule for MockHostModule {
    fn id(&self) -> &'static str {
        self.id
    }

    fn priority(&self) -> u32 {
        self.priority
    }

    fn watch_dirs(&self) -> Vec<PathBuf> {
        vec![self.watch_dir.clone()]
    }

    fn sync_devices(
        &mut self,
        claimed_keys: &HashSet<String>,
        alloc_id: &mut dyn FnMut() -> u32,
    ) -> Vec<HostEvent> {
        self.synced.store(true, Ordering::SeqCst);
        let exists = self.watch_dir.join(&self.marker_file).exists();
        if let Some((device_id, _, _)) = &self.active {
            if !exists || claimed_keys.contains(&self.physical_key) {
                let id = *device_id;
                self.active = None;
                return vec![HostEvent::DeviceRemoved { device_id: id }];
            }
            return Vec::new();
        }
        if !exists || claimed_keys.contains(&self.physical_key) {
            return Vec::new();
        }
        let Ok((read_end, write_end)) = pipe_nonblocking() else {
            return Vec::new();
        };
        let fd = read_end.as_raw_fd();
        let device_id = alloc_id();
        self.active = Some((device_id, read_end, write_end));
        vec![HostEvent::DeviceAdded {
            device_id,
            fd,
            physical_key: Some(self.physical_key.clone()),
            descriptor: self.id.as_bytes().to_vec(),
        }]
    }

    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent> {
        let Some((active_id, read_end, _)) = &self.active else {
            return Vec::new();
        };
        if *active_id != device_id {
            return Vec::new();
        }
        let mut buf = [0u8; 64];
        match read_fd(read_end.as_raw_fd(), &mut buf) {
            Ok(0) => {
                self.active = None;
                vec![HostEvent::DeviceRemoved { device_id }]
            }
            Ok(n) => vec![HostEvent::Payload {
                device_id,
                payload: buf[..n].to_vec(),
            }],
            Err(_) => Vec::new(),
        }
    }

    fn on_guest_payload(&mut self, device_id: u32, payload: &[u8]) -> Vec<HostEvent> {
        push_log(&self.guest_payloads, payload.to_vec());
        vec![HostEvent::Payload {
            device_id,
            payload: vec![0xAA, 0xBB],
        }]
    }

    fn remove_device(&mut self, device_id: u32) {
        if let Some((active_id, _, _)) = &self.active
            && *active_id == device_id
        {
            self.active = None;
        }
        push_log(&self.removed_log, (self.id, device_id));
    }
}

pub(super) fn make_mock_host(
    id: &'static str,
    priority: u32,
    watch_dir: PathBuf,
    marker_file: &str,
    synced: Arc<AtomicBool>,
    removed_log: ConsistentCell<Vec<(&'static str, u32)>>,
    guest_payloads: ConsistentCell<Vec<Vec<u8>>>,
) -> MockHostModule {
    MockHostModule {
        id,
        priority,
        watch_dir,
        marker_file: marker_file.to_owned(),
        physical_key: "/sys/devices/shared-phys-1".to_owned(),
        active: None,
        synced,
        removed_log,
        guest_payloads,
    }
}
