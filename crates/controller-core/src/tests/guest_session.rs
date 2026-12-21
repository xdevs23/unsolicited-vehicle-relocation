// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::thread;

use uvr_actor::ConsistentCell;

use crate::error::ModuleError;
use crate::guest_session::serve_guest_session;
use crate::host_session::MAX_OUTBOUND_BYTES;
use crate::module::GuestModule;
use crate::protocol::{Frame, FrameDecoder, PROTOCOL_VERSION, TOKEN_LENGTH};
use crate::sys::{read_fd, write_all_fd};

use super::{pipe_nonblocking, push_log, read_frames, send_frame, unix_socketpair};

type ReceivedLog = ConsistentCell<Vec<(u32, Vec<u8>)>>;

struct MockGuestModule {
    id: &'static str,
    available: bool,
    devices: BTreeMap<u32, (OwnedFd, OwnedFd)>,
    received: ReceivedLog,
    removed: ConsistentCell<Vec<u32>>,
}

impl GuestModule for MockGuestModule {
    fn id(&self) -> &'static str {
        self.id
    }

    fn is_available(&self) -> bool {
        self.available
    }

    fn add_device(
        &mut self,
        device_id: u32,
        descriptor: &[u8],
    ) -> Result<Option<RawFd>, ModuleError> {
        if descriptor == b"fail" {
            return Err(ModuleError::InvalidDescriptor("forced failure"));
        }
        let (read_end, write_end) =
            pipe_nonblocking().map_err(|err| ModuleError::io("pipe", err))?;
        let fd = read_end.as_raw_fd();
        if descriptor == b"reply-on-add" {
            write_all_fd(write_end.as_raw_fd(), b"pong")
                .map_err(|err| ModuleError::io("write pipe", err))?;
        }
        assert!(
            self.devices
                .insert(device_id, (read_end, write_end))
                .is_none(),
            "duplicate mock guest device {device_id}"
        );
        Ok(Some(fd))
    }

    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
        if payload == b"boom" {
            return Err(ModuleError::InvalidPayload("forced payload failure"));
        }
        push_log(&self.received, (device_id, payload.to_vec()));
        Ok(())
    }

    fn on_readable(&mut self, device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        let Some((read_end, _)) = self.devices.get(&device_id) else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        let mut buf = [0u8; 64];
        let n = read_fd(read_end.as_raw_fd(), &mut buf)
            .map_err(|err| ModuleError::io("read pipe", err))?;
        if n == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![buf[..n].to_vec()])
    }

    fn remove_device(&mut self, device_id: u32) {
        assert!(
            self.devices.remove(&device_id).is_some(),
            "missing mock guest device {device_id}"
        );
        push_log(&self.removed, device_id);
    }
}

fn guest_session_test_frames() -> [Frame; 6] {
    [
        Frame::DeviceAdd {
            device_id: 1,
            module_id: "unavailable".to_owned(),
            descriptor: b"ok".to_vec(),
        },
        Frame::DeviceAdd {
            device_id: 2,
            module_id: "mock".to_owned(),
            descriptor: b"fail".to_vec(),
        },
        Frame::DeviceAdd {
            device_id: 3,
            module_id: "mock".to_owned(),
            descriptor: b"reply-on-add".to_vec(),
        },
        Frame::HostToGuest {
            device_id: 3,
            payload: vec![9, 8, 7],
        },
        Frame::DeviceAdd {
            device_id: 4,
            module_id: "mock".to_owned(),
            descriptor: b"ok".to_vec(),
        },
        Frame::HostToGuest {
            device_id: 4,
            payload: b"boom".to_vec(),
        },
    ]
}

#[test]
fn guest_session_dispatches_and_isolates_failures() {
    let pair = unix_socketpair();
    assert!(pair.is_ok());
    let Ok((host_fd, guest_fd)) = pair else {
        return;
    };

    let received = ConsistentCell::new(Vec::new());
    let removed = ConsistentCell::new(Vec::new());
    let token = [0x33u8; TOKEN_LENGTH];

    let mod_unavail = MockGuestModule {
        id: "unavailable",
        available: false,
        devices: BTreeMap::new(),
        received: received.clone(),
        removed: removed.clone(),
    };
    let mod_ok = MockGuestModule {
        id: "mock",
        available: true,
        devices: BTreeMap::new(),
        received: received.clone(),
        removed: removed.clone(),
    };

    let handle = thread::spawn(move || {
        let mut modules: Vec<Box<dyn GuestModule>> = vec![Box::new(mod_unavail), Box::new(mod_ok)];
        let guest_owned = OwnedFd::from(guest_fd);
        serve_guest_session(&guest_owned, &token, &mut modules, None, MAX_OUTBOUND_BYTES)
    });

    let mut decoder = FrameDecoder::new();
    let mut queue = Vec::new();

    let handshake = read_frames(host_fd.as_raw_fd(), &mut decoder, &mut queue, 2);
    assert_eq!(
        handshake,
        vec![
            Frame::Hello {
                version: PROTOCOL_VERSION,
                token,
            },
            Frame::Capabilities {
                module_ids: vec!["mock".to_owned()],
            },
        ]
    );

    for frame in &guest_session_test_frames() {
        send_frame(host_fd.as_raw_fd(), frame);
    }

    let replies = read_frames(host_fd.as_raw_fd(), &mut decoder, &mut queue, 4);
    assert_eq!(
        replies,
        vec![
            Frame::DeviceRejected { device_id: 1 },
            Frame::DeviceRejected { device_id: 2 },
            Frame::DeviceRejected { device_id: 4 },
            Frame::GuestToHost {
                device_id: 3,
                payload: b"pong".to_vec(),
            },
        ]
    );

    send_frame(host_fd.as_raw_fd(), &Frame::DeviceRemove { device_id: 3 });
    assert!(host_fd.shutdown(Shutdown::Write).is_ok());

    let joined = handle.join();
    assert!(joined.is_ok());
    if let Ok(inner) = joined {
        assert!(inner.is_ok());
    }
    assert_eq!(*received.read(), vec![(3, vec![9, 8, 7])]);
    assert_eq!(*removed.read(), vec![4, 3]);
}
