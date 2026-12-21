// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread;

use controller_core::sys::{
    POLLIN, PollFd, fill_random, poll_fds, read_fd, set_nonblocking, write_all_fd,
};
use controller_core::{
    Frame, FrameDecoder, GuestModule, HELLO_FRAME_BYTES, HostEvent, HostModule, MAX_OUTBOUND_BYTES,
    ModuleError, PROTOCOL_VERSION, TOKEN_LENGTH, open_vm_dir_watch, serve_guest_session,
    serve_host_session,
};

use crate::host::{build_resync_events_from_state, filter_raw_events};
use crate::protocol::{
    AbsAxisSpec, EvdevDescriptor, EvdevEvent, decode_descriptor, decode_events, encode_descriptor,
    encode_events,
};
use crate::uapi::{
    ABS_X, ABS_Y, BTN_EAST, BTN_SOUTH, EV_ABS, EV_KEY, EV_SYN, INPUT_EVENT_SIZE, SYN_DROPPED,
    SYN_REPORT, decode_input_event_bytes, encode_input_event_bytes,
};

struct PipeEvdevHost {
    pipe_r: Option<OwnedFd>,
    desc: EvdevDescriptor,
    initial_events: Vec<EvdevEvent>,
    pending_syn: bool,
    added: bool,
}

impl HostModule for PipeEvdevHost {
    fn id(&self) -> &'static str {
        crate::MODULE_ID
    }

    fn priority(&self) -> u32 {
        crate::MODULE_PRIORITY
    }

    fn watch_dirs(&self) -> Vec<PathBuf> {
        Vec::new()
    }

    fn sync_devices(
        &mut self,
        _claimed_keys: &HashSet<String>,
        alloc_id: &mut dyn FnMut() -> u32,
    ) -> Vec<HostEvent> {
        if self.added {
            return Vec::new();
        }
        let Some(ref fd) = self.pipe_r else {
            return Vec::new();
        };
        self.added = true;
        let Ok(encoded) = encode_descriptor(&self.desc) else {
            return Vec::new();
        };
        let id = alloc_id();
        let mut out = vec![HostEvent::DeviceAdded {
            device_id: id,
            fd: fd.as_raw_fd(),
            physical_key: Some("phys-evdev".to_owned()),
            descriptor: encoded,
        }];
        if !self.initial_events.is_empty()
            && let Ok(payload) = encode_events(&self.initial_events)
        {
            out.push(HostEvent::Payload {
                device_id: id,
                payload,
            });
        }
        out
    }

    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent> {
        let Some(ref fd) = self.pipe_r else {
            return Vec::new();
        };
        let mut buf = [0u8; INPUT_EVENT_SIZE * 16];
        let Ok(count) = read_fd(fd.as_raw_fd(), &mut buf) else {
            return Vec::new();
        };
        if count == 0 {
            return Vec::new();
        }
        let (mut events, next_pending, dropped) =
            filter_raw_events(&buf[..count], self.pending_syn);
        self.pending_syn = next_pending;
        if dropped {
            events = build_resync_events_from_state(
                &self.desc,
                &BTreeSet::from([BTN_EAST]),
                &BTreeMap::from([(ABS_X, -500), (ABS_Y, 1200)]),
            );
        }
        if events.is_empty() {
            return Vec::new();
        }
        encode_events(&events)
            .map(|payload| vec![HostEvent::Payload { device_id, payload }])
            .unwrap_or_default()
    }

    fn on_guest_payload(&mut self, _device_id: u32, _payload: &[u8]) -> Vec<HostEvent> {
        Vec::new()
    }

    fn remove_device(&mut self, _device_id: u32) {
        self.pipe_r = None;
    }
}

struct PipeEvdevGuest {
    sink_fd: Option<OwnedFd>,
    active: Option<(u32, OwnedFd)>,
}

impl GuestModule for PipeEvdevGuest {
    fn id(&self) -> &'static str {
        crate::MODULE_ID
    }

    fn is_available(&self) -> bool {
        true
    }

    fn add_device(
        &mut self,
        device_id: u32,
        descriptor: &[u8],
    ) -> Result<Option<RawFd>, ModuleError> {
        let validated = decode_descriptor(descriptor)?;
        assert_eq!(validated.name, "Virtual Pad");
        let fd = self
            .sink_fd
            .take()
            .ok_or(ModuleError::InvalidDescriptor("no test uinput sink"))?;
        self.active = Some((device_id, fd));
        Ok(None)
    }

    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
        let Some((active_id, fd)) = &self.active else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        if *active_id != device_id {
            return Err(ModuleError::DeviceNotFound(device_id));
        }
        let events = decode_events(payload)?;
        for event in events {
            let raw = encode_input_event_bytes(event.ev_type, event.code, event.value);
            write_all_fd(fd.as_raw_fd(), &raw)
                .map_err(|err| ModuleError::io("write test uinput", err))?;
        }
        Ok(())
    }

    fn on_readable(&mut self, _device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        Ok(Vec::new())
    }

    fn remove_device(&mut self, device_id: u32) {
        if let Some((active_id, _)) = &self.active
            && *active_id == device_id
        {
            self.active = None;
        }
    }
}

fn read_uinput_events(fd: RawFd, count: usize) -> Vec<(u16, u16, i32)> {
    let mut raw_out = vec![0u8; count * INPUT_EVENT_SIZE];
    let mut offset = 0usize;
    while offset < raw_out.len() {
        let mut p = [PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        }];
        assert!(poll_fds(&mut p, 5000).is_ok());
        if let Ok(n) = read_fd(fd, &mut raw_out[offset..]) {
            assert!(n > 0);
            offset += n;
        }
    }
    raw_out
        .as_chunks::<INPUT_EVENT_SIZE>()
        .0
        .iter()
        .map(decode_input_event_bytes)
        .collect()
}

fn read_evdev_hello(fd: RawFd, token: [u8; TOKEN_LENGTH]) {
    let mut hello_buf = [0u8; HELLO_FRAME_BYTES];
    let mut offset = 0usize;
    while offset < HELLO_FRAME_BYTES {
        let mut pfd = [PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        }];
        assert!(poll_fds(&mut pfd, 5000).is_ok());
        if let Ok(n) = read_fd(fd, &mut hello_buf[offset..]) {
            assert!(n > 0);
            offset += n;
        }
    }
    let mut frame_decoder = FrameDecoder::new();
    assert_eq!(
        frame_decoder.feed(&hello_buf).ok(),
        Some(vec![Frame::Hello {
            version: PROTOCOL_VERSION,
            token,
        }])
    );
}

fn sample_evdev_descriptor() -> EvdevDescriptor {
    EvdevDescriptor {
        bustype: 3,
        vendor: 0x0001,
        product: 0x0002,
        version: 1,
        name: "Virtual Pad".to_owned(),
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
    }
}

fn make_nonblocking_pipe() -> (OwnedFd, OwnedFd) {
    let Ok((read_end, write_end)) = std::io::pipe() else {
        panic!("pipe failed");
    };
    let r = OwnedFd::from(read_end);
    let w = OwnedFd::from(write_end);
    assert!(set_nonblocking(r.as_raw_fd(), true).is_ok());
    assert!(set_nonblocking(w.as_raw_fd(), true).is_ok());
    (r, w)
}

fn make_temp_vm_dir(prefix: &str) -> (PathBuf, PathBuf) {
    let mut nonce = [0u8; 8];
    assert!(fill_random(&mut nonce).is_ok());
    let mut hex = String::with_capacity(16);
    for b in nonce {
        assert!(write!(hex, "{b:02x}").is_ok());
    }
    let parent = std::env::temp_dir().join(format!("{prefix}-{hex}"));
    let vm_dir = parent.join("vm");
    assert!(fs::create_dir_all(&vm_dir).is_ok());
    (parent, vm_dir)
}

#[test]
fn evdev_end_to_end_session_and_syn_dropped_resync() {
    let Ok((host_stream, guest_stream)) = UnixStream::pair() else {
        panic!("socketpair failed");
    };
    assert!(host_stream.set_nonblocking(true).is_ok());
    assert!(guest_stream.set_nonblocking(true).is_ok());
    let host_sock = OwnedFd::from(host_stream);
    let guest_sock = OwnedFd::from(guest_stream);

    let (evdev_r, evdev_w) = make_nonblocking_pipe();
    let (uinput_r, uinput_w) = make_nonblocking_pipe();
    let (vm_parent, vm_dir) = make_temp_vm_dir("uvr-evdev-e2e");
    let Ok(Some(vm_watch)) = open_vm_dir_watch(&vm_dir) else {
        panic!("vm_dir watch failed");
    };

    let token = [0x91u8; TOKEN_LENGTH];
    let guest_handle = thread::spawn(move || {
        let mut modules: Vec<Box<dyn GuestModule>> = vec![Box::new(PipeEvdevGuest {
            sink_fd: Some(uinput_w),
            active: None,
        })];
        serve_guest_session(&guest_sock, &token, &mut modules, None, MAX_OUTBOUND_BYTES)
    });

    read_evdev_hello(host_sock.as_raw_fd(), token);

    let desc = sample_evdev_descriptor();
    let initial_events = vec![
        EvdevEvent {
            ev_type: EV_KEY,
            code: BTN_SOUTH,
            value: 1,
        },
        EvdevEvent {
            ev_type: EV_ABS,
            code: ABS_X,
            value: 1234,
        },
        EvdevEvent {
            ev_type: EV_SYN,
            code: SYN_REPORT,
            value: 0,
        },
    ];

    let host_handle = thread::spawn(move || {
        let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(PipeEvdevHost {
            pipe_r: Some(evdev_r),
            desc,
            initial_events,
            pending_syn: false,
            added: false,
        })];
        serve_host_session(
            host_sock,
            &mut modules,
            None,
            Some(&vm_watch),
            None,
            MAX_OUTBOUND_BYTES,
        )
    });

    assert_eq!(
        read_uinput_events(uinput_r.as_raw_fd(), 3),
        vec![
            (EV_KEY, BTN_SOUTH, 1),
            (EV_ABS, ABS_X, 1234),
            (EV_SYN, SYN_REPORT, 0),
        ]
    );

    let mut drop_batch = Vec::new();
    drop_batch.extend_from_slice(&encode_input_event_bytes(EV_KEY, BTN_SOUTH, 1));
    drop_batch.extend_from_slice(&encode_input_event_bytes(EV_SYN, SYN_DROPPED, 0));
    assert!(write_all_fd(evdev_w.as_raw_fd(), &drop_batch).is_ok());

    assert_eq!(
        read_uinput_events(uinput_r.as_raw_fd(), 5),
        vec![
            (EV_KEY, BTN_SOUTH, 0),
            (EV_KEY, BTN_EAST, 1),
            (EV_ABS, ABS_X, -500),
            (EV_ABS, ABS_Y, 1200),
            (EV_SYN, SYN_REPORT, 0),
        ]
    );

    assert!(fs::remove_dir(&vm_dir).is_ok());
    drop(evdev_w);
    drop(uinput_r);
    assert!(matches!(host_handle.join(), Ok(Ok(()))));
    assert!(matches!(guest_handle.join(), Ok(Ok(()))));
    assert!(fs::remove_dir_all(&vm_parent).is_ok());
}
