// SPDX-License-Identifier: MIT
mod guest;
mod host;
mod protocol;
mod uapi;

use controller_core::{GuestConfig, GuestModuleFactory, HostConfig, HostModuleFactory};
use uvr_registry_core::LayerStore;

pub use guest::EvdevGuestModule;
pub use host::{EvdevHostModule, MODULE_ID, MODULE_PRIORITY};

#[must_use]
pub fn host_module(cfg: &HostConfig) -> EvdevHostModule {
    EvdevHostModule::new(cfg)
}

#[must_use]
pub fn guest_module(cfg: &GuestConfig) -> EvdevGuestModule {
    EvdevGuestModule::new(cfg)
}

pub fn register(store: &mut LayerStore) {
    store.register::<HostModuleFactory>(|cfg| Box::new(host_module(cfg)));
    store.register::<GuestModuleFactory>(|cfg| Box::new(guest_module(cfg)));
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::host::{build_resync_events_from_state, filter_raw_events, parse_event_node_index};
    use crate::protocol::{
        AbsAxisSpec, EvdevDescriptor, EvdevEvent, decode_descriptor, decode_events,
        encode_descriptor, encode_events, is_allowed_event, is_gamepad_device,
    };
    use crate::uapi::{
        ABS_BRAKE, ABS_GAS, ABS_HAT0X, ABS_HAT0Y, ABS_HAT3Y, ABS_RX, ABS_RY, ABS_X, ABS_Y,
        BTN_EAST, BTN_MODE, BTN_NORTH, BTN_SELECT, BTN_SOUTH, BTN_START, BTN_THUMBL, BTN_THUMBR,
        BTN_TL, BTN_TL2, BTN_TOOL_PEN, BTN_TOUCH, BTN_TR, BTN_TR2, BTN_TRIGGER_HAPPY1,
        BTN_TRIGGER_HAPPY4, BTN_WEST, BTN_Z, EV_ABS, EV_KEY, EV_SYN, SYN_DROPPED, SYN_REPORT,
        encode_input_event_bytes,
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
            vendor: 0x057E,
            product: 0x2009,
            version: 0x8111,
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

    struct PipeEvdevHost {
        pipe_r: Option<std::os::fd::OwnedFd>,
        desc: EvdevDescriptor,
        initial_events: Vec<EvdevEvent>,
        pending_syn: bool,
        added: bool,
    }

    impl controller_core::HostModule for PipeEvdevHost {
        fn id(&self) -> &'static str {
            crate::MODULE_ID
        }

        fn priority(&self) -> u32 {
            crate::MODULE_PRIORITY
        }

        fn watch_dirs(&self) -> Vec<std::path::PathBuf> {
            Vec::new()
        }

        fn sync_devices(
            &mut self,
            _claimed_keys: &std::collections::HashSet<String>,
            alloc_id: &mut dyn FnMut() -> u32,
        ) -> Vec<controller_core::HostEvent> {
            use std::os::fd::AsRawFd;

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
            let mut out = vec![controller_core::HostEvent::DeviceAdded {
                device_id: id,
                fd: fd.as_raw_fd(),
                physical_key: Some("phys-evdev".to_owned()),
                descriptor: encoded,
            }];
            if !self.initial_events.is_empty()
                && let Ok(payload) = encode_events(&self.initial_events)
            {
                out.push(controller_core::HostEvent::Payload {
                    device_id: id,
                    payload,
                });
            }
            out
        }

        fn on_readable(&mut self, device_id: u32) -> Vec<controller_core::HostEvent> {
            use std::os::fd::AsRawFd;

            let Some(ref fd) = self.pipe_r else {
                return Vec::new();
            };
            let mut buf = [0u8; 24 * 16];
            let Ok(count) = controller_core::sys::read_fd(fd.as_raw_fd(), &mut buf) else {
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
                .map(|payload| vec![controller_core::HostEvent::Payload { device_id, payload }])
                .unwrap_or_default()
        }

        fn on_guest_payload(
            &mut self,
            _device_id: u32,
            _payload: &[u8],
        ) -> Vec<controller_core::HostEvent> {
            Vec::new()
        }

        fn remove_device(&mut self, _device_id: u32) {
            self.pipe_r = None;
        }
    }

    struct PipeEvdevGuest {
        sink_fd: Option<std::os::fd::OwnedFd>,
        active: Option<(u32, std::os::fd::OwnedFd)>,
    }

    impl controller_core::GuestModule for PipeEvdevGuest {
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
        ) -> Result<Option<std::os::fd::RawFd>, controller_core::ModuleError> {
            let validated = decode_descriptor(descriptor)?;
            assert_eq!(validated.name, "Virtual Pad");
            let fd = self
                .sink_fd
                .take()
                .ok_or(controller_core::ModuleError::InvalidDescriptor(
                    "no test uinput sink",
                ))?;
            self.active = Some((device_id, fd));
            Ok(None)
        }

        fn on_host_payload(
            &mut self,
            device_id: u32,
            payload: &[u8],
        ) -> Result<(), controller_core::ModuleError> {
            use std::os::fd::AsRawFd;

            let Some((active_id, fd)) = &self.active else {
                return Err(controller_core::ModuleError::DeviceNotFound(device_id));
            };
            if *active_id != device_id {
                return Err(controller_core::ModuleError::DeviceNotFound(device_id));
            }
            let events = decode_events(payload)?;
            for event in events {
                let raw = encode_input_event_bytes(event.ev_type, event.code, event.value);
                controller_core::sys::write_all_fd(fd.as_raw_fd(), &raw)
                    .map_err(|err| controller_core::ModuleError::io("write test uinput", err))?;
            }
            Ok(())
        }

        fn on_readable(
            &mut self,
            _device_id: u32,
        ) -> Result<Vec<Vec<u8>>, controller_core::ModuleError> {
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

    fn read_uinput_events(fd: std::os::fd::RawFd, count: usize) -> Vec<(u16, u16, i32)> {
        use controller_core::sys::{POLLIN, PollFd, poll_fds, read_fd};

        let mut raw_out = vec![0u8; count * 24];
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
            .as_chunks::<24>()
            .0
            .iter()
            .map(crate::uapi::decode_input_event_bytes)
            .collect()
    }

    fn read_evdev_hello(fd: std::os::fd::RawFd, token: [u8; controller_core::TOKEN_LENGTH]) {
        use controller_core::sys::{POLLIN, PollFd, poll_fds, read_fd};
        use controller_core::{Frame, FrameDecoder, HELLO_FRAME_BYTES, PROTOCOL_VERSION};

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
            vendor: 0x057E,
            product: 0x2009,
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
        }
    }

    fn make_nonblocking_pipe() -> (std::os::fd::OwnedFd, std::os::fd::OwnedFd) {
        use std::os::fd::{AsRawFd, OwnedFd};

        let Ok((read_end, write_end)) = std::io::pipe() else {
            panic!("pipe failed");
        };
        let r = OwnedFd::from(read_end);
        let w = OwnedFd::from(write_end);
        assert!(controller_core::sys::set_nonblocking(r.as_raw_fd(), true).is_ok());
        assert!(controller_core::sys::set_nonblocking(w.as_raw_fd(), true).is_ok());
        (r, w)
    }

    fn make_temp_vm_dir(prefix: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        use std::fmt::Write as _;

        let mut nonce = [0u8; 8];
        assert!(controller_core::sys::fill_random(&mut nonce).is_ok());
        let mut hex = String::with_capacity(16);
        for b in nonce {
            assert!(write!(hex, "{b:02x}").is_ok());
        }
        let parent = std::env::temp_dir().join(format!("{prefix}-{hex}"));
        let vm_dir = parent.join("vm");
        assert!(std::fs::create_dir_all(&vm_dir).is_ok());
        (parent, vm_dir)
    }

    #[test]
    fn evdev_end_to_end_session_and_syn_dropped_resync() {
        use std::fs;
        use std::os::fd::{AsRawFd, OwnedFd};
        use std::os::unix::net::UnixStream;
        use std::thread;

        use controller_core::sys::write_all_fd;
        use controller_core::{
            GuestModule, HostModule, MAX_OUTBOUND_BYTES, TOKEN_LENGTH, open_vm_dir_watch,
            serve_guest_session, serve_host_session,
        };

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
}
