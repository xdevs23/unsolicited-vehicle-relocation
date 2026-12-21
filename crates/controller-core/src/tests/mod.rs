// SPDX-License-Identifier: MIT

mod guest_session;
mod host_mock;
mod host_session;

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::thread;

use uvr_actor::ConsistentCell;

use crate::error::ProtocolError;
use crate::guest_session::serve_guest_session;
use crate::host_session::{
    MAX_OUTBOUND_BYTES, accept_authenticated_client, serve_host_session, verify_hello_frame,
};
use crate::module::{GuestModule, HostModule};
use crate::protocol::{
    Frame, FrameDecoder, MAX_PAYLOAD_BYTES, PROTOCOL_VERSION, TOKEN_LENGTH, constant_time_eq,
    decode_frame, decode_hello_frame, encode_frame,
};
use crate::sys::{
    SIGTERM, SignalWatcher, read_fd, recv_nonblocking, set_nonblocking, test_signals, write_all_fd,
};
use crate::token::{create_token_file, read_token_file};
use crate::vm_dir::open_vm_dir_watch;

pub(super) fn push_log<T: Clone>(cell: &ConsistentCell<Vec<T>>, item: T) {
    cell.modify(|current| {
        let mut next = current.clone();
        next.push(item);
        (next, ())
    });
}

pub(super) fn pipe_nonblocking() -> io::Result<(OwnedFd, OwnedFd)> {
    let (read_end, write_end) = io::pipe()?;
    let read_fd = OwnedFd::from(read_end);
    let write_fd = OwnedFd::from(write_end);
    set_nonblocking(read_fd.as_raw_fd(), true)?;
    set_nonblocking(write_fd.as_raw_fd(), true)?;
    Ok((read_fd, write_fd))
}

pub(super) fn unix_socketpair() -> io::Result<(UnixStream, UnixStream)> {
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

pub(super) fn read_frames(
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

pub(super) fn send_frame(fd: RawFd, frame: &Frame) {
    let encoded = encode_frame(frame);
    assert!(encoded.is_ok());
    if let Ok(bytes) = encoded {
        assert!(write_all_fd(fd, &bytes).is_ok());
    }
}

pub(super) fn unique_temp_dir(label: &str) -> PathBuf {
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
                accept_authenticated_client(server_fd.as_raw_fd(), &expected, Some(&vw), None, 4)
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
                accept_authenticated_client(server_fd.as_raw_fd(), &expected, Some(&vw), None, 4)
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
            accept_authenticated_client(server_fd.as_raw_fd(), &expected, None, Some(&watcher), 4,),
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
