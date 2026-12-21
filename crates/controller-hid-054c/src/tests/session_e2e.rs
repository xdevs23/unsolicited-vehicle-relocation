// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread;

use controller_core::sys::{POLLIN, PollFd, poll_fds, read_fd, set_nonblocking, write_all_fd};
use controller_core::{
    Frame, FrameDecoder, GuestModule, HELLO_FRAME_BYTES, HostEvent, HostModule, InotifyWatcher,
    MAX_OUTBOUND_BYTES, ModuleError, PROTOCOL_VERSION, TOKEN_LENGTH, open_vm_dir_watch,
    serve_guest_session, serve_host_session,
};
use uvr_actor::ConsistentCell;

use crate::protocol::{
    HidDescriptor, HidGuestMsg, HidHostMsg, decode_descriptor, decode_guest_msg, decode_host_msg,
    encode_descriptor, encode_guest_msg, encode_host_msg,
};
use crate::uapi::{
    UHID_CREATE2, UHID_DESTROY, UHID_EVENT_SIZE, UHID_FEATURE_REPORT, UHID_GET_REPORT,
    UHID_GET_REPORT_REPLY, UHID_INPUT2, UHID_OUTPUT, UHID_OUTPUT_REPORT, UhidEvent, VENDOR_ID,
};

use super::BUS_USB;

struct PipeHidHost {
    pipe_r: Option<OwnedFd>,
    outputs: ConsistentCell<Vec<Vec<u8>>>,
    added: bool,
}

impl HostModule for PipeHidHost {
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
        let desc = HidDescriptor {
            bustype: BUS_USB,
            vendor: VENDOR_ID,
            product: 0x0CE6,
            version: 1,
            country: 0,
            name: "Virtual HID".to_owned(),
            phys: "usb-1".to_owned(),
            uniq: "00:11:22:33:44:55".to_owned(),
            report_descriptor: vec![0x05, 0x01, 0x09, 0x05, 0xA1, 0x01, 0xC0],
        };
        let Ok(encoded) = encode_descriptor(&desc) else {
            return Vec::new();
        };
        vec![HostEvent::DeviceAdded {
            device_id: alloc_id(),
            fd: fd.as_raw_fd(),
            physical_key: Some("phys-hid".to_owned()),
            descriptor: encoded,
        }]
    }

    fn on_readable(&mut self, device_id: u32) -> Vec<HostEvent> {
        let Some(ref fd) = self.pipe_r else {
            return Vec::new();
        };
        let mut buf = [0u8; 64];
        match read_fd(fd.as_raw_fd(), &mut buf) {
            Ok(n) if n > 0 => encode_host_msg(&HidHostMsg::Input(buf[..n].to_vec()))
                .map(|payload| vec![HostEvent::Payload { device_id, payload }])
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn on_guest_payload(&mut self, device_id: u32, payload: &[u8]) -> Vec<HostEvent> {
        match decode_guest_msg(payload) {
            Ok(HidGuestMsg::Output { data, .. }) => {
                self.outputs.modify(|current| {
                    let mut next = current.clone();
                    next.push(data);
                    (next, ())
                });
                Vec::new()
            }
            Ok(HidGuestMsg::GetReport { id, rnum, .. }) => {
                encode_host_msg(&HidHostMsg::GetReportReply {
                    id,
                    err: 0,
                    data: vec![rnum, 0xDE, 0xAD],
                })
                .map(|p| {
                    vec![HostEvent::Payload {
                        device_id,
                        payload: p,
                    }]
                })
                .unwrap_or_default()
            }
            _ => Vec::new(),
        }
    }

    fn remove_device(&mut self, _device_id: u32) {
        self.pipe_r = None;
    }
}

struct PipeHidGuest {
    uhid_fd: Option<OwnedFd>,
    active: Option<(u32, OwnedFd)>,
}

impl GuestModule for PipeHidGuest {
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
        let desc = decode_descriptor(descriptor)?;
        let create_ev = crate::guest::build_create2_event(&desc)?;
        let fd = self
            .uhid_fd
            .take()
            .ok_or(ModuleError::InvalidDescriptor("no test uhid fd"))?;
        crate::uapi::write_uhid_event(fd.as_raw_fd(), &create_ev)
            .map_err(|err| ModuleError::io("write UHID_CREATE2", err))?;
        let raw = fd.as_raw_fd();
        self.active = Some((device_id, fd));
        Ok(Some(raw))
    }

    fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
        let Some((active_id, fd)) = &self.active else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        if *active_id != device_id {
            return Err(ModuleError::DeviceNotFound(device_id));
        }
        let msg = decode_host_msg(payload)?;
        let ev = crate::guest::build_host_uhid_event(&msg)?;
        crate::uapi::write_uhid_event(fd.as_raw_fd(), &ev)
            .map_err(|err| ModuleError::io("write uhid event", err))
    }

    fn on_readable(&mut self, device_id: u32) -> Result<Vec<Vec<u8>>, ModuleError> {
        let Some((active_id, fd)) = &self.active else {
            return Err(ModuleError::DeviceNotFound(device_id));
        };
        if *active_id != device_id {
            return Err(ModuleError::DeviceNotFound(device_id));
        }
        let mut out = Vec::new();
        while let Some(ev) = crate::uapi::read_uhid_event(fd.as_raw_fd())
            .map_err(|err| ModuleError::io("read uhid event", err))?
        {
            if let Some(msg) = crate::guest::decode_uhid_event(&ev)? {
                out.push(encode_guest_msg(&msg)?);
            }
        }
        Ok(out)
    }

    fn remove_device(&mut self, device_id: u32) {
        if let Some((active_id, fd)) = self.active.take()
            && active_id == device_id
        {
            let destroy_ev = UhidEvent::destroy();
            if let Err(err) = crate::uapi::write_uhid_event(fd.as_raw_fd(), &destroy_ev) {
                eprintln!("test uhid destroy failed: {err}");
            }
        }
    }
}

fn wait_uhid(fd: RawFd) -> UhidEvent {
    let mut p = [PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    }];
    assert!(poll_fds(&mut p, 5000).is_ok());
    match crate::uapi::read_uhid_event(fd) {
        Ok(Some(ev)) => ev,
        _ => panic!("expected uhid event"),
    }
}

fn read_hid_hello(fd: RawFd, token: [u8; TOKEN_LENGTH]) {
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

fn make_temp_hid_vm_dir() -> (PathBuf, PathBuf) {
    let mut nonce = [0u8; 8];
    assert!(controller_core::sys::fill_random(&mut nonce).is_ok());
    let mut hex = String::with_capacity(16);
    for b in nonce {
        assert!(write!(hex, "{b:02x}").is_ok());
    }
    let parent = std::env::temp_dir().join(format!("uvr-hid-e2e-{hex}"));
    let vm_dir = parent.join("vm");
    assert!(fs::create_dir_all(&vm_dir).is_ok());
    (parent, vm_dir)
}

fn make_nonblocking_socketpair() -> (UnixStream, UnixStream) {
    let Ok((a, b)) = UnixStream::pair() else {
        panic!("socketpair failed");
    };
    assert!(a.set_nonblocking(true).is_ok());
    assert!(b.set_nonblocking(true).is_ok());
    (a, b)
}

#[test]
fn hid_end_to_end_session_over_controller_core() {
    let (host_stream, guest_stream) = make_nonblocking_socketpair();
    let host_sock = OwnedFd::from(host_stream);
    let guest_sock = OwnedFd::from(guest_stream);

    let Ok((hid_r, hid_w)) = io::pipe() else {
        panic!("hid pipe failed");
    };
    let hid_pipe_r = OwnedFd::from(hid_r);
    let hid_pipe_w = OwnedFd::from(hid_w);
    assert!(set_nonblocking(hid_pipe_r.as_raw_fd(), true).is_ok());
    assert!(set_nonblocking(hid_pipe_w.as_raw_fd(), true).is_ok());

    let (uhid_kernel, uhid_guest_stream) = make_nonblocking_socketpair();
    let uhid_guest = OwnedFd::from(uhid_guest_stream);

    let (vm_parent, vm_dir) = make_temp_hid_vm_dir();
    let Ok(dev_watcher) = InotifyWatcher::new() else {
        panic!("inotify failed");
    };
    let Ok(Some(vm_watch)) = open_vm_dir_watch(&vm_dir) else {
        panic!("vm_dir watch failed");
    };

    let token = [0x42u8; TOKEN_LENGTH];
    let outputs = ConsistentCell::new(Vec::new());
    let outputs_host = outputs.clone();

    let guest_handle = thread::spawn(move || {
        let mut modules: Vec<Box<dyn GuestModule>> = vec![Box::new(PipeHidGuest {
            uhid_fd: Some(uhid_guest),
            active: None,
        })];
        serve_guest_session(&guest_sock, &token, &mut modules, None, MAX_OUTBOUND_BYTES)
    });

    read_hid_hello(host_sock.as_raw_fd(), token);

    let host_handle = thread::spawn(move || {
        let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(PipeHidHost {
            pipe_r: Some(hid_pipe_r),
            outputs: outputs_host,
            added: false,
        })];
        serve_host_session(
            host_sock,
            &mut modules,
            Some(&dev_watcher),
            Some(&vm_watch),
            None,
            MAX_OUTBOUND_BYTES,
        )
    });

    assert_eq!(
        wait_uhid(uhid_kernel.as_raw_fd()).event_type(),
        UHID_CREATE2
    );
    assert!(write_all_fd(hid_pipe_w.as_raw_fd(), &[0x01, 0x7F, 0x80]).is_ok());
    assert_eq!(wait_uhid(uhid_kernel.as_raw_fd()).event_type(), UHID_INPUT2);

    let mut out_bytes = [0u8; UHID_EVENT_SIZE];
    out_bytes[0..4].copy_from_slice(&UHID_OUTPUT.to_ne_bytes());
    out_bytes[4..7].copy_from_slice(&[0x02, 0x10, 0x20]);
    out_bytes[4 + 4096..4 + 4098].copy_from_slice(&3u16.to_ne_bytes());
    out_bytes[4 + 4098] = UHID_OUTPUT_REPORT;

    let mut get_bytes = [0u8; UHID_EVENT_SIZE];
    get_bytes[0..4].copy_from_slice(&UHID_GET_REPORT.to_ne_bytes());
    get_bytes[4..8].copy_from_slice(&77u32.to_ne_bytes());
    get_bytes[8] = 0x05;
    get_bytes[9] = UHID_FEATURE_REPORT;

    assert!(write_all_fd(uhid_kernel.as_raw_fd(), &out_bytes).is_ok());
    assert!(write_all_fd(uhid_kernel.as_raw_fd(), &get_bytes).is_ok());
    assert_eq!(
        wait_uhid(uhid_kernel.as_raw_fd()).event_type(),
        UHID_GET_REPORT_REPLY
    );
    assert_eq!(*outputs.read(), vec![vec![0x02, 0x10, 0x20]]);

    assert!(fs::remove_dir(&vm_dir).is_ok());
    assert_eq!(
        wait_uhid(uhid_kernel.as_raw_fd()).event_type(),
        UHID_DESTROY
    );
    assert!(uhid_kernel.shutdown(Shutdown::Both).is_ok());
    drop(hid_pipe_w);
    assert!(matches!(host_handle.join(), Ok(Ok(()))));
    assert!(matches!(guest_handle.join(), Ok(Ok(()))));
    assert!(fs::remove_dir_all(&vm_parent).is_ok());
}
