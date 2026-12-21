// SPDX-License-Identifier: MIT

use std::fs;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use uvr_actor::ConsistentCell;

use crate::host_session::{MAX_OUTBOUND_BYTES, serve_host_session};
use crate::module::HostModule;
use crate::protocol::{Frame, FrameDecoder};
use crate::sys::InotifyWatcher;
use crate::vm_dir::open_vm_dir_watch;

use super::host_mock::{MockHostModule, make_mock_host};
use super::{read_frames, send_frame, unique_temp_dir, unix_socketpair};

#[test]
fn priority_deduplication_and_hotplug_preemption() {
    let dir = unique_temp_dir("preempt");
    assert!(fs::write(dir.join("low-node"), b"").is_ok());

    let removed_log = ConsistentCell::new(Vec::new());
    let guest_payloads = ConsistentCell::new(Vec::new());
    let low = make_mock_host(
        "low",
        10,
        dir.clone(),
        "low-node",
        Arc::new(AtomicBool::new(false)),
        removed_log.clone(),
        guest_payloads.clone(),
    );
    let high = make_mock_host(
        "high",
        100,
        dir.clone(),
        "high-node",
        Arc::new(AtomicBool::new(false)),
        removed_log,
        guest_payloads.clone(),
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
    assert_eq!(*guest_payloads.read(), vec![vec![1, 2, 3]]);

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

    let removed_log = ConsistentCell::new(Vec::new());
    let guest_payloads = ConsistentCell::new(Vec::new());
    let phys_key = phys_dir.to_string_lossy().into_owned();

    let low = MockHostModule {
        id: "low",
        priority: 10,
        watch_dir: dir.clone(),
        marker_file: "low-node".to_owned(),
        physical_key: phys_key.clone(),
        active: None,
        synced: Arc::new(AtomicBool::new(false)),
        removed_log: removed_log.clone(),
        guest_payloads: guest_payloads.clone(),
    };
    let high = MockHostModule {
        id: "high",
        priority: 100,
        watch_dir: dir.clone(),
        marker_file: "high-node".to_owned(),
        physical_key: phys_key,
        active: None,
        synced: Arc::new(AtomicBool::new(false)),
        removed_log,
        guest_payloads,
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
    let removed_log = ConsistentCell::new(Vec::new());
    let guest_payloads = ConsistentCell::new(Vec::new());

    let low = MockHostModule {
        id: "low",
        priority: 10,
        watch_dir: dir.clone(),
        marker_file: "low-node".to_owned(),
        physical_key: "/sys/devices/shared-phys-1".to_owned(),
        active: None,
        synced: Arc::clone(&low_synced),
        removed_log: removed_log.clone(),
        guest_payloads: guest_payloads.clone(),
    };
    let high = MockHostModule {
        id: "high",
        priority: 100,
        watch_dir: dir.clone(),
        marker_file: "high-node".to_owned(),
        physical_key: "/sys/devices/shared-phys-1".to_owned(),
        active: None,
        synced: Arc::clone(&high_synced),
        removed_log: removed_log.clone(),
        guest_payloads,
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
    assert_eq!(*removed_log.read(), vec![("low", 1)]);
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
        removed_log: ConsistentCell::new(Vec::new()),
        guest_payloads: ConsistentCell::new(Vec::new()),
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
