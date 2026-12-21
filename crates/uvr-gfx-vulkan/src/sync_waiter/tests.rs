// SPDX-License-Identifier: MIT

use std::error::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use ash::vk;
use uvr_actor::{Flow, Intake, ReactorBackend, ReactorWaker, spawn_reactor};
use uvr_gfx_core::QueueRole;

use super::{GuardedWaker, TimelineWaiterError};

struct SyntheticWaiterBackend {
    closed: Arc<AtomicBool>,
    count: Arc<AtomicUsize>,
    tx: mpsc::Sender<()>,
    rx: mpsc::Receiver<()>,
}

impl ReactorBackend for SyntheticWaiterBackend {
    type Command = ();
    type Event = ();
    type Error = TimelineWaiterError;
    type Waker = GuardedWaker<Box<dyn Fn() + Send + Sync>>;

    fn waker(&self) -> Self::Waker {
        let count = Arc::clone(&self.count);
        let tx = self.tx.clone();
        GuardedWaker {
            closed: Arc::clone(&self.closed),
            signal: Box::new(move || {
                let prev = count.fetch_add(1, Ordering::AcqRel);
                assert!(prev < usize::MAX);
                if tx.send(()).is_err() {
                    assert!(count.load(Ordering::Acquire) > 0);
                }
            }),
        }
    }

    fn handle_command(&mut self, (): Self::Command) -> Flow {
        Flow::Continue
    }

    fn wait_events(&mut self, _events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        if self.rx.recv().is_err() {
            return Err(TimelineWaiterError::WaitSemaphores(
                vk::Result::ERROR_DEVICE_LOST,
            ));
        }
        Ok(())
    }

    fn handle_event(&mut self, (): Self::Event) -> Flow {
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        assert!(error.source().is_some());
        Flow::Stop
    }
}

#[test]
fn guarded_waker_stops_signaling_before_handle_drop_after_shutdown() {
    let closed = Arc::new(AtomicBool::new(false));
    let count = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel();

    let waker = GuardedWaker {
        closed: Arc::clone(&closed),
        signal: {
            let count = Arc::clone(&count);
            move || {
                let prev = count.fetch_add(1, Ordering::AcqRel);
                assert!(prev < usize::MAX);
            }
        },
    };
    waker.wake();
    assert_eq!(count.load(Ordering::Acquire), 1);

    let Ok(handle) = spawn_reactor(
        "uvr-test-waiter",
        Intake::unbounded(),
        SyntheticWaiterBackend {
            closed: Arc::clone(&closed),
            count: Arc::clone(&count),
            tx,
            rx,
        },
    ) else {
        panic!("synthetic waiter reactor must spawn");
    };

    assert_eq!(handle.stop_and_wait(), Ok(()));
    closed.store(true, Ordering::Release);
    let wakes_before_drop = count.load(Ordering::Acquire);
    drop(handle);
    assert_eq!(count.load(Ordering::Acquire), wakes_before_drop);
}

#[test]
fn timeline_waiter_error_preserves_vk_result_as_source() {
    let err = TimelineWaiterError::GetQueueCounter {
        role: QueueRole::Transfer,
        result: vk::Result::ERROR_DEVICE_LOST,
    };
    assert!(err.source().is_some());
    assert!(err.to_string().contains("Transfer"));
}
