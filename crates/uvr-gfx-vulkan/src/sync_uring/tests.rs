// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::os::fd::OwnedFd;
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};

use rustix::event::{EventfdFlags, eventfd};
use rustix::io::{Errno, write};
use uvr_gfx_core::{GfxError, QueueRole, TimelinePoint};

use super::{UringCompletionActor, initial_sq_entries};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

fn make_signal_pair() -> (OwnedFd, OwnedFd) {
    let Ok(fd) = eventfd(0, EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC) else {
        panic!("eventfd must succeed in test");
    };
    let Ok(dup) = fd.try_clone() else {
        panic!("eventfd dup must succeed in test");
    };
    (fd, dup)
}

fn signal_raw(fd: &OwnedFd) {
    let val = 1u64.to_ne_bytes();
    loop {
        match write(fd, &val) {
            Ok(_) | Err(Errno::AGAIN) => return,
            Err(Errno::INTR) => {}
            Err(err) => panic!("eventfd write failed: {err}"),
        }
    }
}

fn point(n: u64) -> TimelinePoint {
    let Some(nz) = NonZeroU64::new(n) else {
        panic!("timeline point must be non-zero");
    };
    TimelinePoint::new(nz)
}

#[test]
fn initial_sq_entries_derives_smallest_power_of_two_from_active_queues() {
    assert_eq!(initial_sq_entries(0), 2);
    assert_eq!(initial_sq_entries(1), 2);
    assert_eq!(initial_sq_entries(2), 4);
    assert_eq!(initial_sq_entries(3), 4);
    assert_eq!(initial_sq_entries(4), 8);
}

#[test]
fn uring_actor_sizes_from_queue_count_and_grows_ring_preserving_inflight_polls() {
    let Ok(tracker_two) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker_two = Arc::new(tracker_two);
    let Ok(actor_two) = UringCompletionActor::spawn(Arc::clone(&tracker_two), 2, |_, pt| Some(pt))
    else {
        panic!("io_uring actor must spawn for 2 queues");
    };
    assert_eq!(actor_two.ring_sq_entries.load(Ordering::Acquire), 4);
    actor_two.shutdown();

    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let Ok(actor) = UringCompletionActor::spawn(Arc::clone(&tracker), 1, |_, pt| Some(pt)) else {
        panic!("io_uring actor must spawn for 1 queue");
    };
    let initial_one = actor.ring_sq_entries.load(Ordering::Acquire);
    assert_eq!(initial_one, 2);
    let enqueuer = actor.enqueue_handle();

    let mut graphics_signalers = Vec::new();
    for idx in 1..=7u64 {
        let (poll_fd, sig_fd) = make_signal_pair();
        if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(idx), poll_fd) {
            panic!("enqueue graphics {idx} failed: {err}");
        }
        graphics_signalers.push(sig_fd);
    }

    let (overflow_poll_fd, overflow_sig_fd) = make_signal_pair();
    if let Err(err) = enqueuer.enqueue(QueueRole::Transfer, point(1), overflow_poll_fd) {
        panic!("enqueue transfer overflow failed: {err}");
    }

    signal_raw(&overflow_sig_fd);
    if let Err(err) = tracker.wait_until(QueueRole::Transfer, point(1)) {
        panic!(
            "overflow poll must complete after ring growth while earlier polls stay pending: {err}"
        );
    }

    let grown_sq = actor.ring_sq_entries.load(Ordering::Acquire);
    assert!(
        grown_sq > initial_one,
        "expected ring SQ entries to grow beyond {initial_one}, got {grown_sq}"
    );

    for sig_fd in &graphics_signalers {
        signal_raw(sig_fd);
    }
    if let Err(err) = tracker.wait_until(QueueRole::Graphics, point(7)) {
        panic!("migrated in-flight polls must still complete: {err}");
    }

    actor.shutdown();
}

#[test]
fn uring_actor_marks_tracker_failed_when_timeline_confirmation_fails() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let Ok(actor) = UringCompletionActor::spawn(Arc::clone(&tracker), 1, |_, _| None) else {
        panic!("io_uring actor must spawn");
    };
    let enqueuer = actor.enqueue_handle();

    let (poll_fd, sig_fd) = make_signal_pair();
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(1), poll_fd) {
        panic!("enqueue failed: {err}");
    }
    signal_raw(&sig_fd);

    assert!(matches!(
        tracker.wait_until(QueueRole::Graphics, point(1)),
        Err(VulkanError::Domain(GfxError::CompletionActorStopped))
    ));
    assert!(matches!(
        tracker.is_completed(QueueRole::Graphics, point(1)),
        Err(VulkanError::Domain(GfxError::CompletionActorStopped))
    ));

    actor.shutdown();
}

#[test]
fn uring_actor_drains_remaining_batch_cqes_before_shutdown_on_confirmation_failure() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let Ok(actor) = UringCompletionActor::spawn(Arc::clone(&tracker), 2, move |_, pt| {
        if pt == point(1) {
            if entered_tx.send(()).is_err() || release_rx.recv().is_err() {
                return None;
            }
            Some(pt)
        } else {
            None
        }
    }) else {
        panic!("io_uring actor must spawn");
    };
    let enqueuer = actor.enqueue_handle();

    let (gate_poll_fd, gate_sig_fd) = make_signal_pair();
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(1), gate_poll_fd) {
        panic!("enqueue gate poll failed: {err}");
    }
    signal_raw(&gate_sig_fd);
    if let Err(err) = entered_rx.recv() {
        panic!("worker failed to enter confirm callback: {err}");
    }

    let (poll_first, sig_first) = make_signal_pair();
    let (poll_second, sig_second) = make_signal_pair();
    signal_raw(&sig_first);
    signal_raw(&sig_second);
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(2), poll_first) {
        panic!("enqueue first batch poll failed: {err}");
    }
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(3), poll_second) {
        panic!("enqueue second batch poll failed: {err}");
    }

    if let Err(err) = release_tx.send(()) {
        panic!("failed to release confirm callback: {err}");
    }

    assert!(matches!(
        tracker.wait_until(QueueRole::Graphics, point(2)),
        Err(VulkanError::Domain(GfxError::CompletionActorStopped))
    ));

    actor.shutdown();
}

#[test]
fn uring_actor_fails_mailbox_queued_polls_on_shutdown_without_hanging() {
    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    let tracker = Arc::new(tracker);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let Ok(actor) = UringCompletionActor::spawn(Arc::clone(&tracker), 1, move |_, pt| {
        if pt == point(1) && (entered_tx.send(()).is_err() || release_rx.recv().is_err()) {
            return None;
        }
        Some(pt)
    }) else {
        panic!("io_uring actor must spawn");
    };
    let enqueuer = actor.enqueue_handle();

    let (gate_poll_fd, gate_sig_fd) = make_signal_pair();
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(1), gate_poll_fd) {
        panic!("enqueue gate poll failed: {err}");
    }
    signal_raw(&gate_sig_fd);
    if let Err(err) = entered_rx.recv() {
        panic!("worker failed to enter confirm callback: {err}");
    }

    let (queued_poll_fd, queued_sig_fd) = make_signal_pair();
    if let Err(err) = enqueuer.enqueue(QueueRole::Graphics, point(2), queued_poll_fd) {
        panic!("enqueue queued poll failed: {err}");
    }
    drop(queued_sig_fd);

    actor.handle.stop();
    if let Err(err) = release_tx.send(()) {
        panic!("failed to release confirm callback: {err}");
    }
    assert_eq!(actor.handle.wait_stopped(), Ok(()));

    assert!(matches!(
        tracker.wait_until(QueueRole::Graphics, point(2)),
        Err(VulkanError::Domain(GfxError::CompletionActorStopped))
    ));
}
