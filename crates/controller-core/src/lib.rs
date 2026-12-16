// SPDX-License-Identifier: MIT
pub mod cli;
pub mod error;
pub mod guest_session;
pub mod host_session;
pub mod module;
pub mod protocol;
pub mod sys;
pub mod token;
pub mod vm_dir;

pub use error::{CoreError, ModuleError, ProtocolError};
pub use guest_session::serve_guest_session;
pub use host_session::{
    MAX_OUTBOUND_BYTES, MAX_PENDING_CLIENTS, accept_authenticated_client, serve_host_session,
};
pub use module::{
    GuestConfig, GuestModule, GuestModuleBuilder, GuestModuleFactory, HostConfig, HostEvent,
    HostModule, HostModuleBuilder, HostModuleFactory,
};
pub use protocol::{
    FRAME_HEADER_BYTES, Frame, FrameDecoder, HELLO_FRAME_BYTES, MAX_PAYLOAD_BYTES, MessageType,
    PROTOCOL_VERSION, TOKEN_LENGTH, constant_time_eq, decode_frame, decode_hello_frame,
    encode_frame,
};
pub use sys::{InotifyEvent, InotifyWatcher, SignalWatcher};
pub use token::{create_token_file, read_token_file};
pub use vm_dir::{VmDirWatch, open_vm_dir_watch};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::fs;
    use std::io;
    use std::net::Shutdown;
    use std::os::fd::{AsRawFd, OwnedFd, RawFd};
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use crate::error::{ModuleError, ProtocolError};
    use crate::guest_session::serve_guest_session;
    use crate::host_session::{
        MAX_OUTBOUND_BYTES, accept_authenticated_client, serve_host_session, verify_hello_frame,
    };
    use crate::module::{GuestModule, HostEvent, HostModule};
    use crate::protocol::{
        Frame, FrameDecoder, MAX_PAYLOAD_BYTES, PROTOCOL_VERSION, TOKEN_LENGTH, constant_time_eq,
        decode_frame, decode_hello_frame, encode_frame,
    };
    use crate::sys::{
        InotifyWatcher, SIGTERM, SignalWatcher, read_fd, recv_nonblocking, set_nonblocking,
        test_signals, write_all_fd,
    };
    use crate::token::{create_token_file, read_token_file};
    use crate::vm_dir::open_vm_dir_watch;

    type ReceivedLog = Arc<Mutex<Vec<(u32, Vec<u8>)>>>;

    fn pipe_nonblocking() -> io::Result<(OwnedFd, OwnedFd)> {
        let (read_end, write_end) = io::pipe()?;
        let read_fd = OwnedFd::from(read_end);
        let write_fd = OwnedFd::from(write_end);
        set_nonblocking(read_fd.as_raw_fd(), true)?;
        set_nonblocking(write_fd.as_raw_fd(), true)?;
        Ok((read_fd, write_fd))
    }

    fn unix_socketpair() -> io::Result<(UnixStream, UnixStream)> {
        let (left, right) = UnixStream::pair()?;
        left.set_nonblocking(true)?;
        right.set_nonblocking(true)?;
        Ok((left, right))
    }

    fn unix_listen(path: &Path) -> io::Result<UnixListener> {
        let listener = UnixListener::bind(path)?;
        listener.set_nonblocking(true)?;
        Ok(listener)
    }

    fn unix_connect(path: &Path) -> io::Result<UnixStream> {
        UnixStream::connect(path)
    }

    fn read_frames(
        fd: RawFd,
        decoder: &mut FrameDecoder,
        queue: &mut Vec<Frame>,
        count: usize,
    ) -> Vec<Frame> {
        while queue.len() < count {
            let mut pfd = [crate::sys::PollFd {
                fd,
                events: crate::sys::POLLIN,
                revents: 0,
            }];
            assert!(crate::sys::poll_fds(&mut pfd, 5000).is_ok());
            let mut buf = [0u8; 512];
            let n = recv_nonblocking(fd, &mut buf);
            assert!(n.is_ok());
            if let Ok(got) = n {
                assert!(got > 0);
                let batch = decoder.feed(&buf[..got]);
                assert!(batch.is_ok());
                if let Ok(mut frames) = batch {
                    queue.append(&mut frames);
                }
            }
        }
        let remaining = queue.split_off(count);
        std::mem::replace(queue, remaining)
    }

    fn send_frame(fd: RawFd, frame: &Frame) {
        let encoded = encode_frame(frame);
        assert!(encoded.is_ok());
        if let Ok(bytes) = encoded {
            assert!(write_all_fd(fd, &bytes).is_ok());
        }
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        use std::fmt::Write as _;
        let mut nonce = [0u8; 8];
        assert!(crate::sys::fill_random(&mut nonce).is_ok());
        let mut hex = String::with_capacity(16);
        for b in nonce {
            assert!(write!(hex, "{b:02x}").is_ok());
        }
        let path = std::env::temp_dir().join(format!("uvr-core-{label}-{hex}"));
        assert!(fs::create_dir_all(&path).is_ok());
        path
    }

    #[test]
    fn frame_roundtrip_and_limits() {
        let token = [0xABu8; TOKEN_LENGTH];
        let frames = vec![
            Frame::Hello {
                version: PROTOCOL_VERSION,
                token,
            },
            Frame::Capabilities {
                module_ids: vec!["mod-high".to_owned(), "mod-low".to_owned()],
            },
            Frame::Capabilities {
                module_ids: Vec::new(),
            },
            Frame::DeviceAdd {
                device_id: 1,
                module_id: "mod-a".to_owned(),
                descriptor: vec![1, 2, 3, 4],
            },
            Frame::HostToGuest {
                device_id: 1,
                payload: vec![0xDE, 0xAD, 0xBE, 0xEF],
            },
            Frame::GuestToHost {
                device_id: 1,
                payload: vec![0xCA, 0xFE],
            },
            Frame::DeviceRemove { device_id: 1 },
            Frame::DeviceRejected { device_id: 9 },
        ];

        let mut wire = Vec::new();
        for frame in &frames {
            let encoded = encode_frame(frame);
            assert!(encoded.is_ok());
            if let Ok(bytes) = encoded {
                wire.extend_from_slice(&bytes);
            }
        }

        let mut decoder = FrameDecoder::new();
        let mut parsed_frames = Vec::new();
        for byte in &wire {
            let batch = decoder.feed(&[*byte]);
            assert!(batch.is_ok());
            if let Ok(mut items) = batch {
                parsed_frames.append(&mut items);
            }
        }
        assert!(!decoder.has_partial_frame());
        assert_eq!(parsed_frames, frames);

        let oversized_len = u16::try_from(MAX_PAYLOAD_BYTES + 1).ok();
        assert!(oversized_len.is_some());
        if let Some(len) = oversized_len {
            let mut bad_header = vec![2u8];
            bad_header.extend_from_slice(&len.to_be_bytes());
            let mut bad_decoder = FrameDecoder::new();
            assert!(bad_decoder.feed(&bad_header).is_err());
        }

        assert!(decode_frame(99, &[]).is_err());
        assert!(decode_frame(2, &[0, 0, 0, 1, 0]).is_err());
        assert!(decode_frame(3, &[0, 0, 1]).is_err());
        assert!(decode_frame(6, &[0, 0, 1]).is_err());
        assert!(decode_frame(7, &[]).is_err());
        assert!(decode_frame(7, &[1, 0]).is_err());
        assert!(decode_frame(7, &[0, 0]).is_err());
        assert!(decode_hello_frame(&[0u8; 5]).is_err());
        assert!(constant_time_eq(&token, &token));
        let mut other = token;
        other[31] ^= 1;
        assert!(!constant_time_eq(&token, &other));
    }

    #[test]
    fn token_file_permissions_and_symlink_rejection() {
        let dir = unique_temp_dir("token");
        let token_path = dir.join("token");
        let created = create_token_file(&token_path);
        assert!(created.is_ok());
        if let Ok(token) = created {
            let read_back = read_token_file(&token_path);
            assert!(read_back.is_ok());
            assert_eq!(read_back.ok(), Some(token));
            let meta = fs::metadata(&token_path);
            assert!(meta.is_ok());
            if let Ok(m) = meta {
                assert_eq!(m.permissions().mode() & 0o777, 0o600);
            }
            assert!(create_token_file(&token_path).is_err());
        }

        let target = dir.join("target");
        assert!(fs::write(&target, b"keep").is_ok());
        let link = dir.join("link");
        assert!(symlink(&target, &link).is_ok());
        assert!(create_token_file(&link).is_err());
        assert_eq!(fs::read(&target).ok(), Some(b"keep".to_vec()));

        let dangling = dir.join("dangling");
        assert!(symlink(dir.join("missing"), &dangling).is_ok());
        assert!(create_token_file(&dangling).is_err());
        assert!(!dir.join("missing").exists());

        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn auth_rejects_bad_and_evicts_flood() {
        let dir = unique_temp_dir("auth");
        let sock_path = dir.join("bridge.sock");
        let server = unix_listen(&sock_path);
        assert!(server.is_ok());
        let Ok(server_fd) = server else {
            return;
        };

        let expected = [0x5Au8; TOKEN_LENGTH];
        let mut wrong = expected;
        wrong[0] ^= 0xFF;

        let handle = thread::spawn(move || {
            accept_authenticated_client(server_fd.as_raw_fd(), &expected, None, None, 3)
        });

        let wrong_version_wire = encode_frame(&Frame::Hello {
            version: PROTOCOL_VERSION + 1,
            token: expected,
        });
        assert!(wrong_version_wire.is_ok());
        if let Ok(raw) = wrong_version_wire {
            assert!(matches!(
                verify_hello_frame(&raw, &expected),
                Err(ProtocolError::UnsupportedVersion(ver)) if ver == PROTOCOL_VERSION + 1
            ));
        }

        let bad_ver = unix_connect(&sock_path);
        assert!(bad_ver.is_ok());
        if let Ok(bad_ver_fd) = bad_ver {
            send_frame(
                bad_ver_fd.as_raw_fd(),
                &Frame::Hello {
                    version: PROTOCOL_VERSION + 1,
                    token: expected,
                },
            );
            let mut probe = [0u8; 1];
            assert_eq!(read_fd(bad_ver_fd.as_raw_fd(), &mut probe).ok(), Some(0));
        }

        let bad = unix_connect(&sock_path);
        assert!(bad.is_ok());
        if let Ok(bad_fd) = bad {
            send_frame(
                bad_fd.as_raw_fd(),
                &Frame::Hello {
                    version: PROTOCOL_VERSION,
                    token: wrong,
                },
            );
            let mut probe = [0u8; 1];
            assert_eq!(read_fd(bad_fd.as_raw_fd(), &mut probe).ok(), Some(0));
        }

        let mut stalled = Vec::new();
        for _ in 0..5 {
            let client = unix_connect(&sock_path);
            assert!(client.is_ok());
            if let Ok(fd) = client {
                assert!(write_all_fd(fd.as_raw_fd(), &[1u8]).is_ok());
                stalled.push(fd);
            }
        }
        let mut probe = [0u8; 1];
        assert_eq!(read_fd(stalled[0].as_raw_fd(), &mut probe).ok(), Some(0));
        assert_eq!(read_fd(stalled[1].as_raw_fd(), &mut probe).ok(), Some(0));

        let good = unix_connect(&sock_path);
        assert!(good.is_ok());
        if let Ok(good_fd) = good {
            send_frame(
                good_fd.as_raw_fd(),
                &Frame::Hello {
                    version: PROTOCOL_VERSION,
                    token: expected,
                },
            );
            let accepted = handle.join();
            assert!(accepted.is_ok());
            if let Ok(res) = accepted {
                assert!(matches!(res, Ok(Some(_))));
            }
        }
        drop(stalled);
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn vm_dir_actual_deletion_unblocks_accept() {
        let dir = unique_temp_dir("vmdir-rmdir");
        let vm_dir = dir.join("vm");
        assert!(fs::create_dir_all(&vm_dir).is_ok());
        let sock_path = dir.join("bridge.sock");
        let server = unix_listen(&sock_path);
        assert!(server.is_ok());

        if let Ok(server_fd) = server {
            let vm_watch = open_vm_dir_watch(&vm_dir);
            assert!(matches!(vm_watch, Ok(Some(_))));
            if let Ok(Some(vw)) = vm_watch {
                let expected = [0x12u8; TOKEN_LENGTH];
                let handle = thread::spawn(move || {
                    accept_authenticated_client(
                        server_fd.as_raw_fd(),
                        &expected,
                        Some(&vw),
                        None,
                        4,
                    )
                });
                assert!(fs::remove_dir(&vm_dir).is_ok());
                let res = handle.join();
                assert!(res.is_ok());
                if let Ok(inner) = res {
                    assert!(matches!(inner, Ok(None)));
                }
            }
        }
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn vm_dir_parent_move_unblocks_accept() {
        let dir = unique_temp_dir("vmdir-move");
        let parent = dir.join("parent");
        let vm_dir = parent.join("vm");
        assert!(fs::create_dir_all(&vm_dir).is_ok());
        let sock_path = dir.join("bridge.sock");
        let server = unix_listen(&sock_path);
        assert!(server.is_ok());

        if let Ok(server_fd) = server {
            let vm_watch = open_vm_dir_watch(&vm_dir);
            assert!(matches!(vm_watch, Ok(Some(_))));
            if let Ok(Some(vw)) = vm_watch {
                let expected = [0x11u8; TOKEN_LENGTH];
                let handle = thread::spawn(move || {
                    accept_authenticated_client(
                        server_fd.as_raw_fd(),
                        &expected,
                        Some(&vw),
                        None,
                        4,
                    )
                });
                assert!(fs::rename(&parent, dir.join("parent-moved")).is_ok());
                let res = handle.join();
                assert!(res.is_ok());
                if let Ok(inner) = res {
                    assert!(matches!(inner, Ok(None)));
                }
            }
        }
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn sigterm_clean_exit_for_accept_host_and_guest_sessions() {
        let dir = unique_temp_dir("sigterm");
        let sock_path = dir.join("bridge.sock");
        let server = unix_listen(&sock_path);
        assert!(server.is_ok());
        let Ok(server_fd) = server else {
            return;
        };

        let expected = [0x77u8; TOKEN_LENGTH];

        let accept_handle = thread::spawn(move || {
            let sig = SignalWatcher::new();
            assert!(sig.is_ok());
            let Ok(watcher) = sig else {
                return false;
            };
            assert!(test_signals::send_to_current_thread(SIGTERM).is_ok());
            matches!(
                accept_authenticated_client(
                    server_fd.as_raw_fd(),
                    &expected,
                    None,
                    Some(&watcher),
                    4,
                ),
                Ok(None)
            )
        });
        assert!(matches!(accept_handle.join(), Ok(true)));

        let pair = unix_socketpair();
        assert!(pair.is_ok());
        if let Ok((host_fd, guest_fd)) = pair {
            let host_handle = thread::spawn(move || {
                let sig = SignalWatcher::new();
                assert!(sig.is_ok());
                let Ok(watcher) = sig else {
                    return false;
                };
                assert!(test_signals::send_to_current_thread(SIGTERM).is_ok());
                let mut modules: Vec<Box<dyn HostModule>> = Vec::new();
                serve_host_session(
                    OwnedFd::from(host_fd),
                    &mut modules,
                    None,
                    None,
                    Some(&watcher),
                    MAX_OUTBOUND_BYTES,
                )
                .is_ok()
            });
            assert!(matches!(host_handle.join(), Ok(true)));
            drop(guest_fd);
        }

        let pair2 = unix_socketpair();
        assert!(pair2.is_ok());
        if let Ok((host_fd, guest_fd)) = pair2 {
            let guest_handle = thread::spawn(move || {
                let sig = SignalWatcher::new();
                assert!(sig.is_ok());
                let Ok(watcher) = sig else {
                    return false;
                };
                assert!(test_signals::send_to_current_thread(SIGTERM).is_ok());
                let mut modules: Vec<Box<dyn GuestModule>> = Vec::new();
                let guest_owned = OwnedFd::from(guest_fd);
                serve_guest_session(
                    &guest_owned,
                    &expected,
                    &mut modules,
                    Some(&watcher),
                    MAX_OUTBOUND_BYTES,
                )
                .is_ok()
            });
            assert!(matches!(guest_handle.join(), Ok(true)));
            drop(host_fd);
        }

        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    struct MockHostModule {
        id: &'static str,
        priority: u32,
        watch_dir: PathBuf,
        marker_file: String,
        physical_key: String,
        active: Option<(u32, OwnedFd, OwnedFd)>,
        synced: Arc<AtomicBool>,
        removed_log: Arc<Mutex<Vec<(&'static str, u32)>>>,
        guest_payloads: Arc<Mutex<Vec<Vec<u8>>>>,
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
            if let Ok(mut guard) = self.guest_payloads.lock() {
                guard.push(payload.to_vec());
            }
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
            if let Ok(mut guard) = self.removed_log.lock() {
                guard.push((self.id, device_id));
            }
        }
    }

    fn make_mock_host(
        id: &'static str,
        priority: u32,
        watch_dir: PathBuf,
        marker_file: &str,
        synced: Arc<AtomicBool>,
        removed_log: Arc<Mutex<Vec<(&'static str, u32)>>>,
        guest_payloads: Arc<Mutex<Vec<Vec<u8>>>>,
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

    #[test]
    fn priority_deduplication_and_hotplug_preemption() {
        let dir = unique_temp_dir("preempt");
        assert!(fs::write(dir.join("low-node"), b"").is_ok());

        let removed_log = Arc::new(Mutex::new(Vec::new()));
        let guest_payloads = Arc::new(Mutex::new(Vec::new()));
        let low = make_mock_host(
            "low",
            10,
            dir.clone(),
            "low-node",
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&removed_log),
            Arc::clone(&guest_payloads),
        );
        let high = make_mock_host(
            "high",
            100,
            dir.clone(),
            "high-node",
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&removed_log),
            Arc::clone(&guest_payloads),
        );

        let Ok((host_fd, guest_fd)) = unix_socketpair() else {
            panic!("socketpair failed");
        };
        let Ok(w) = InotifyWatcher::new() else {
            panic!("inotify failed");
        };

        let handle = thread::spawn(move || {
            let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(low), Box::new(high)];
            serve_host_session(
                OwnedFd::from(host_fd),
                &mut modules,
                Some(&w),
                None,
                None,
                MAX_OUTBOUND_BYTES,
            )
        });

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::Capabilities {
                module_ids: vec!["low".to_owned(), "high".to_owned()],
            },
        );
        let mut decoder = FrameDecoder::new();
        let mut queue = Vec::new();
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::DeviceAdd {
                device_id: 1,
                module_id: "low".to_owned(),
                descriptor: b"low".to_vec(),
            }]
        );

        assert!(fs::write(dir.join("high-node"), b"").is_ok());
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 2),
            vec![
                Frame::DeviceRemove { device_id: 1 },
                Frame::DeviceAdd {
                    device_id: 2,
                    module_id: "high".to_owned(),
                    descriptor: b"high".to_vec(),
                },
            ]
        );

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::GuestToHost {
                device_id: 2,
                payload: vec![1, 2, 3],
            },
        );
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::HostToGuest {
                device_id: 2,
                payload: vec![0xAA, 0xBB],
            }]
        );
        assert_eq!(
            guest_payloads.lock().ok().map(|g| g.clone()),
            Some(vec![vec![1, 2, 3]])
        );

        assert!(fs::remove_file(dir.join("high-node")).is_ok());
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 2),
            vec![
                Frame::DeviceRemove { device_id: 2 },
                Frame::DeviceAdd {
                    device_id: 3,
                    module_id: "low".to_owned(),
                    descriptor: b"low".to_vec(),
                },
            ]
        );

        assert!(guest_fd.shutdown(Shutdown::Both).is_ok());
        assert!(matches!(handle.join(), Ok(Ok(()))));
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn device_rejected_falls_back_to_lower_priority_module_and_retries_on_replug() {
        let dir = unique_temp_dir("reject-fallback");
        let phys_dir = dir.join("phys-1");
        assert!(fs::create_dir_all(&phys_dir).is_ok());
        assert!(fs::write(dir.join("high-node"), b"").is_ok());
        assert!(fs::write(dir.join("low-node"), b"").is_ok());

        let removed_log = Arc::new(Mutex::new(Vec::new()));
        let guest_payloads = Arc::new(Mutex::new(Vec::new()));
        let phys_key = phys_dir.to_string_lossy().into_owned();

        let low = MockHostModule {
            id: "low",
            priority: 10,
            watch_dir: dir.clone(),
            marker_file: "low-node".to_owned(),
            physical_key: phys_key.clone(),
            active: None,
            synced: Arc::new(AtomicBool::new(false)),
            removed_log: Arc::clone(&removed_log),
            guest_payloads: Arc::clone(&guest_payloads),
        };
        let high = MockHostModule {
            id: "high",
            priority: 100,
            watch_dir: dir.clone(),
            marker_file: "high-node".to_owned(),
            physical_key: phys_key,
            active: None,
            synced: Arc::new(AtomicBool::new(false)),
            removed_log: Arc::clone(&removed_log),
            guest_payloads: Arc::clone(&guest_payloads),
        };

        let Ok((host_fd, guest_fd)) = unix_socketpair() else {
            panic!("socketpair failed");
        };
        let Ok(w) = InotifyWatcher::new() else {
            panic!("inotify failed");
        };

        let handle = thread::spawn(move || {
            let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(low), Box::new(high)];
            serve_host_session(
                OwnedFd::from(host_fd),
                &mut modules,
                Some(&w),
                None,
                None,
                MAX_OUTBOUND_BYTES,
            )
        });

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::Capabilities {
                module_ids: vec!["low".to_owned(), "high".to_owned()],
            },
        );
        let mut decoder = FrameDecoder::new();
        let mut queue = Vec::new();
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::DeviceAdd {
                device_id: 1,
                module_id: "high".to_owned(),
                descriptor: b"high".to_vec(),
            }]
        );

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::DeviceRejected { device_id: 1 },
        );
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::DeviceAdd {
                device_id: 2,
                module_id: "low".to_owned(),
                descriptor: b"low".to_vec(),
            }]
        );

        assert!(fs::remove_file(dir.join("high-node")).is_ok());
        assert!(fs::remove_file(dir.join("low-node")).is_ok());
        assert!(fs::remove_dir(&phys_dir).is_ok());
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::DeviceRemove { device_id: 2 }]
        );

        assert!(fs::create_dir_all(&phys_dir).is_ok());
        assert!(fs::write(dir.join("high-node"), b"").is_ok());
        assert!(fs::write(dir.join("low-node"), b"").is_ok());
        assert_eq!(
            read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1),
            vec![Frame::DeviceAdd {
                device_id: 3,
                module_id: "high".to_owned(),
                descriptor: b"high".to_vec(),
            }]
        );

        assert!(guest_fd.shutdown(Shutdown::Both).is_ok());
        assert!(matches!(handle.join(), Ok(Ok(()))));
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn capability_negotiation_falls_back_to_lower_priority_module() {
        let dir = unique_temp_dir("cap-fallback");
        assert!(fs::write(dir.join("low-node"), b"").is_ok());
        assert!(fs::write(dir.join("high-node"), b"").is_ok());

        let high_synced = Arc::new(AtomicBool::new(false));
        let low_synced = Arc::new(AtomicBool::new(false));
        let removed_log = Arc::new(Mutex::new(Vec::new()));
        let guest_payloads = Arc::new(Mutex::new(Vec::new()));

        let low = MockHostModule {
            id: "low",
            priority: 10,
            watch_dir: dir.clone(),
            marker_file: "low-node".to_owned(),
            physical_key: "/sys/devices/shared-phys-1".to_owned(),
            active: None,
            synced: Arc::clone(&low_synced),
            removed_log: Arc::clone(&removed_log),
            guest_payloads: Arc::clone(&guest_payloads),
        };
        let high = MockHostModule {
            id: "high",
            priority: 100,
            watch_dir: dir.clone(),
            marker_file: "high-node".to_owned(),
            physical_key: "/sys/devices/shared-phys-1".to_owned(),
            active: None,
            synced: Arc::clone(&high_synced),
            removed_log: Arc::clone(&removed_log),
            guest_payloads: Arc::clone(&guest_payloads),
        };

        let pair = unix_socketpair();
        assert!(pair.is_ok());
        let Ok((host_fd, guest_fd)) = pair else {
            return;
        };

        let handle = thread::spawn(move || {
            let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(low), Box::new(high)];
            serve_host_session(
                OwnedFd::from(host_fd),
                &mut modules,
                None,
                None,
                None,
                MAX_OUTBOUND_BYTES,
            )
        });

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::Capabilities {
                module_ids: vec!["low".to_owned()],
            },
        );

        let mut decoder = FrameDecoder::new();
        let mut queue = Vec::new();
        let frames = read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1);
        assert_eq!(
            frames,
            vec![Frame::DeviceAdd {
                device_id: 1,
                module_id: "low".to_owned(),
                descriptor: b"low".to_vec(),
            }]
        );
        assert!(low_synced.load(Ordering::SeqCst));
        assert!(!high_synced.load(Ordering::SeqCst));

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::DeviceRejected { device_id: 1 },
        );
        assert!(guest_fd.shutdown(Shutdown::Write).is_ok());

        let res = handle.join();
        assert!(res.is_ok());
        if let Ok(inner) = res {
            assert!(inner.is_ok());
        }
        assert_eq!(
            removed_log.lock().ok().map(|g| g.clone()),
            Some(vec![("low", 1)])
        );
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    #[test]
    fn module_watching_vm_dir_parent_does_not_clobber_vm_dir_watch() {
        let dir = unique_temp_dir("inotify-iso");
        let parent = dir.join("parent");
        let vm_dir = parent.join("vm");
        assert!(fs::create_dir_all(&vm_dir).is_ok());
        assert!(fs::write(parent.join("dev-node"), b"").is_ok());

        let vm_watch = open_vm_dir_watch(&vm_dir);
        assert!(matches!(vm_watch, Ok(Some(_))));
        let Ok(Some(vw)) = vm_watch else {
            return;
        };
        let dev_watcher = InotifyWatcher::new();
        assert!(dev_watcher.is_ok());
        let Ok(dw) = dev_watcher else {
            return;
        };

        let module = MockHostModule {
            id: "mod",
            priority: 10,
            watch_dir: parent.clone(),
            marker_file: "dev-node".to_owned(),
            physical_key: "k1".to_owned(),
            active: None,
            synced: Arc::new(AtomicBool::new(false)),
            removed_log: Arc::new(Mutex::new(Vec::new())),
            guest_payloads: Arc::new(Mutex::new(Vec::new())),
        };

        let pair = unix_socketpair();
        assert!(pair.is_ok());
        let Ok((host_fd, guest_fd)) = pair else {
            return;
        };

        let handle = thread::spawn(move || {
            let mut modules: Vec<Box<dyn HostModule>> = vec![Box::new(module)];
            serve_host_session(
                OwnedFd::from(host_fd),
                &mut modules,
                Some(&dw),
                Some(&vw),
                None,
                MAX_OUTBOUND_BYTES,
            )
        });

        send_frame(
            guest_fd.as_raw_fd(),
            &Frame::Capabilities {
                module_ids: vec!["mod".to_owned()],
            },
        );
        let mut decoder = FrameDecoder::new();
        let mut queue = Vec::new();
        let added = read_frames(guest_fd.as_raw_fd(), &mut decoder, &mut queue, 1);
        assert_eq!(added.len(), 1);

        assert!(fs::rename(&parent, dir.join("parent-moved")).is_ok());
        let res = handle.join();
        assert!(res.is_ok());
        if let Ok(inner) = res {
            assert!(inner.is_ok());
        }
        drop(guest_fd);
        assert!(fs::remove_dir_all(&dir).is_ok());
    }

    struct MockGuestModule {
        id: &'static str,
        available: bool,
        devices: BTreeMap<u32, (OwnedFd, OwnedFd)>,
        received: ReceivedLog,
        removed: Arc<Mutex<Vec<u32>>>,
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
            let previous = self.devices.insert(device_id, (read_end, write_end));
            drop(previous);
            Ok(Some(fd))
        }

        fn on_host_payload(&mut self, device_id: u32, payload: &[u8]) -> Result<(), ModuleError> {
            if payload == b"boom" {
                return Err(ModuleError::InvalidPayload("forced payload failure"));
            }
            if let Ok(mut guard) = self.received.lock() {
                guard.push((device_id, payload.to_vec()));
            }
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
            let removed = self.devices.remove(&device_id);
            drop(removed);
            if let Ok(mut guard) = self.removed.lock() {
                guard.push(device_id);
            }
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

        let received = Arc::new(Mutex::new(Vec::new()));
        let removed = Arc::new(Mutex::new(Vec::new()));
        let token = [0x33u8; TOKEN_LENGTH];

        let mod_unavail = MockGuestModule {
            id: "unavailable",
            available: false,
            devices: BTreeMap::new(),
            received: Arc::clone(&received),
            removed: Arc::clone(&removed),
        };
        let mod_ok = MockGuestModule {
            id: "mock",
            available: true,
            devices: BTreeMap::new(),
            received: Arc::clone(&received),
            removed: Arc::clone(&removed),
        };

        let handle = thread::spawn(move || {
            let mut modules: Vec<Box<dyn GuestModule>> =
                vec![Box::new(mod_unavail), Box::new(mod_ok)];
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
        assert_eq!(
            received.lock().ok().map(|g| g.clone()),
            Some(vec![(3, vec![9, 8, 7])])
        );
        assert_eq!(removed.lock().ok().map(|g| g.clone()), Some(vec![4, 3]));
    }
}
